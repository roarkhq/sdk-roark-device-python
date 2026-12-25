"""Real WebRTC on this machine: an aiortc offerer plays the hosted agent, the device answers it.

The offerer does what Roark's agent runtime does: adds one sendrecv audio
transceiver, opens the ``chat`` data channel, offers (non-trickle) and sends agent
events on the channel. The device side is the real code path: the five-call
handshake against the fake API, pipecat's SmallWebRTCConnection as the answerer,
the microphone track, playback and the end of the call. ICE uses host candidates
on localhost only, so nothing leaves the machine.
"""

from __future__ import annotations

import asyncio
import fractions
import json
import time

import numpy as np
import pytest

aiortc = pytest.importorskip("aiortc")
pytest.importorskip("pipecat.transports.smallwebrtc.connection")

from aiortc import RTCConfiguration, RTCPeerConnection, RTCSessionDescription  # noqa: E402
from aiortc.mediastreams import MediaStreamTrack  # noqa: E402
from handshake import AGENT, API_KEY  # noqa: E402

from roark_device import RoarkDevice  # noqa: E402
from roark_device.audio.memory import MemoryAudio  # noqa: E402
from roark_device.call import EndReason  # noqa: E402
from roark_device.signaling import pipecat_connection  # noqa: E402


class ToneTrack(MediaStreamTrack):
    """The agent's voice: a 300 Hz tone at 48 kHz, paced in real time."""

    kind = "audio"

    def __init__(self) -> None:
        super().__init__()
        self._ts = 0
        self._start: float | None = None

    async def recv(self):
        import av

        if self._start is None:
            self._start = time.monotonic()
        else:
            self._ts += 960
            wait = self._start + self._ts / 48_000 - time.monotonic()
            if wait > 0:
                await asyncio.sleep(wait)
        t = (np.arange(960) + self._ts) / 48_000
        pcm = (np.sin(2 * np.pi * 300 * t) * 8000).astype(np.int16).reshape(1, -1)
        frame = av.AudioFrame.from_ndarray(pcm, format="s16", layout="mono")
        frame.sample_rate = 48_000
        frame.pts = self._ts
        frame.time_base = fractions.Fraction(1, 48_000)
        return frame


class FakeAgentPeer:
    def __init__(self) -> None:
        self.pc = RTCPeerConnection(RTCConfiguration(iceServers=[]))
        self.pc.addTransceiver(ToneTrack(), direction="sendrecv")
        self.channel = self.pc.createDataChannel("chat")
        self.pings = 0
        self.heard: list[float] = []
        self.received_track = asyncio.Event()
        self.channel_open = asyncio.Event()
        self._listeners: set[asyncio.Task] = set()

        @self.channel.on("open")
        def on_open() -> None:
            self.channel_open.set()

        @self.channel.on("message")
        def on_message(message) -> None:
            if message == "ping":
                self.pings += 1

        @self.pc.on("track")
        def on_track(track) -> None:
            self.received_track.set()
            task = asyncio.ensure_future(self._listen(track))
            self._listeners.add(task)
            task.add_done_callback(self._listeners.discard)

    async def _listen(self, track) -> None:
        while True:
            try:
                frame = await track.recv()
            except Exception:
                return
            self.heard.append(float(np.abs(frame.to_ndarray()).max()))

    async def offer(self) -> dict[str, str]:
        await self.pc.setLocalDescription(await self.pc.createOffer())
        return {"type": "offer", "sdp": self.pc.localDescription.sdp}

    async def apply_answer(self, answer: dict[str, str]) -> None:
        await self.pc.setRemoteDescription(RTCSessionDescription(answer["sdp"], answer["type"]))

    def send(self, event: dict) -> None:
        self.channel.send(json.dumps(event))


def speech(secs: float) -> np.ndarray:
    t = np.arange(int(secs * 16_000)) / 16_000
    return (np.sin(2 * np.pi * 220 * t) * 9000).astype(np.int16)


async def test_a_real_webrtc_call_through_the_device_path(api):
    agent = FakeAgentPeer()
    api.offer = await agent.offer()
    api.on_answer = agent.apply_answer

    events = []
    audio = MemoryAudio(speech(3.0), realtime=True)
    device = RoarkDevice(
        api_key=API_KEY,
        agent_id=AGENT,
        base_url=api.base_url,
        audio=audio,
        half_duplex=False,  # the tone never stops, so half-duplex would mute the microphone
        connection_factory=lambda ice: pipecat_connection([]),  # host candidates only
        on_event=events.append,
    )

    async def agent_script() -> None:
        await asyncio.wait_for(agent.channel_open.wait(), 10)
        agent.send(
            {
                "type": "connected",
                "v": 1,
                "sampleRate": 16000,
                "transport": "small_webrtc",
                "transcripts": [],
                "flowSteps": [],
                "checkpoints": [],
            }
        )
        await asyncio.sleep(1.5)
        agent.send({"type": "transcript", "role": "assistant", "text": "Hello!", "final": True})
        await asyncio.sleep(0.2)
        agent.send({"type": "ended", "reason": "completed"})

    script = asyncio.create_task(agent_script())
    try:
        result = await asyncio.wait_for(device.talk(), 25)
    finally:
        script.cancel()
        await agent.pc.close()

    assert result.reason == EndReason.AGENT_ENDED
    assert result.connected
    assert api.ended == 1
    assert [e.type for e in events] == ["connected", "transcript", "ended"]
    # The agent's tone reached the speaker...
    played = np.concatenate(audio.played)
    assert played.size > 16_000 * 0.5
    assert int(np.abs(played).max()) > 2000
    # ...the microphone reached the agent...
    assert agent.received_track.is_set()
    assert max(agent.heard) > 2000
    # ...and the device kept the offerer's liveness check fed.
    assert agent.pings >= 1
