"""Persistent mode against a fake device edge: real WebRTC on localhost, the contract's frames.

The fake edge does what Roark's device-edge service does for one device: the WSS handshake
(hello, welcome, offer, answer), an answering aiortc peer with the ``roark`` data channel, and
per wake whatever the test scripts (wake_ack, conversation_started, agent audio, frames,
conversation_ended). ICE uses host candidates only, so nothing leaves the machine.
"""

from __future__ import annotations

import asyncio
import fractions
import json
import time
from typing import Any

import numpy as np
import pytest

aiortc = pytest.importorskip("aiortc")

from aiohttp import web  # noqa: E402
from aiortc import RTCConfiguration, RTCPeerConnection, RTCSessionDescription  # noqa: E402
from aiortc.mediastreams import MediaStreamTrack  # noqa: E402

from roark_device import RoarkDevice  # noqa: E402
from roark_device.audio.memory import MemoryAudio  # noqa: E402
from roark_device.call import EndReason  # noqa: E402
from roark_device.edge import (  # noqa: E402
    EdgeConversation,
    EdgeFallbackError,
    EdgeLink,
    EdgeRefusedError,
    EdgeTicket,
    default_device_id,
)
from roark_device.tools import ToolRegistry  # noqa: E402


class AgentVoice(MediaStreamTrack):
    """The edge's track to the device: no RTP until ``speak()``, then a 300 Hz tone, paced."""

    kind = "audio"

    def __init__(self) -> None:
        super().__init__()
        self._on = asyncio.Event()
        self._ts = 0
        self._start: float | None = None

    def speak(self) -> None:
        self._on.set()

    async def recv(self) -> Any:
        import av

        await self._on.wait()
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


class FakeEdge:
    def __init__(self) -> None:
        self.hellos: list[dict[str, Any]] = []
        self.frames: list[dict[str, Any]] = []
        self.heard: list[tuple[float, float]] = []  # (time, peak) of mic frames the edge got
        self.channel: Any = None
        self.channel_open = asyncio.Event()
        self.voice: AgentVoice | None = None
        self.pcs: list[RTCPeerConnection] = []
        self.on_frame: Any = None  # async (edge, frame) -> None
        self.connects = 0
        self._tasks: set[asyncio.Task[Any]] = set()
        self.runner: web.AppRunner | None = None
        self.url = ""

    async def start(self) -> None:
        app = web.Application()
        app.router.add_get("/v1/device/connect", self._ws)
        self.runner = web.AppRunner(app)
        await self.runner.setup()
        site = web.TCPSite(self.runner, "127.0.0.1", 0)
        await site.start()
        port = site._server.sockets[0].getsockname()[1]  # type: ignore[union-attr]
        self.url = f"ws://127.0.0.1:{port}/v1/device/connect"

    async def close(self) -> None:
        for task in self._tasks:
            task.cancel()
        for pc in self.pcs:
            await pc.close()
        if self.runner is not None:
            await self.runner.cleanup()

    def send(self, frame: dict[str, Any]) -> None:
        self.channel.send(json.dumps({"v": 1, **frame}))

    def frames_of(self, kind: str) -> list[dict[str, Any]]:
        return [f for f in self.frames if f.get("type") == kind]

    def _spawn(self, coro: Any) -> None:
        task = asyncio.ensure_future(coro)
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    async def _ws(self, request: web.Request) -> web.WebSocketResponse:
        ws = web.WebSocketResponse()
        await ws.prepare(request)
        hello = json.loads((await ws.receive()).data)
        self.hellos.append(hello)
        self.connects += 1
        await ws.send_json({"type": "welcome", "v": 1, "deviceConnectionId": f"dc_{self.connects}"})
        offer = json.loads((await ws.receive()).data)
        pc = RTCPeerConnection(RTCConfiguration(iceServers=[]))
        self.pcs.append(pc)
        self.channel_open.clear()

        @pc.on("datachannel")
        def on_channel(channel: Any) -> None:
            self.channel = channel
            self.channel_open.set()

            @channel.on("message")
            def on_message(raw: str) -> None:
                data = json.loads(raw)
                self.frames.append(data)
                if data.get("type") == "ping":
                    channel.send(json.dumps({"v": 1, "type": "pong", "ts": data.get("ts")}))
                elif self.on_frame is not None:
                    self._spawn(self.on_frame(self, data))

        @pc.on("track")
        def on_track(track: Any) -> None:
            self._spawn(self._listen(track))

        await pc.setRemoteDescription(RTCSessionDescription(offer["sdp"], "offer"))
        self.voice = AgentVoice()
        for transceiver in pc.getTransceivers():
            if transceiver.kind == "audio":
                transceiver.sender.replaceTrack(self.voice)
                transceiver.direction = "sendrecv"
        await pc.setLocalDescription(await pc.createAnswer())
        await ws.send_json({"type": "answer", "sdp": pc.localDescription.sdp})
        # The device closes the signalling socket once its data channel is open.
        try:
            await asyncio.wait_for(ws.receive(), 15)
        except TimeoutError:
            pass
        await ws.close()
        return ws

    async def _listen(self, track: Any) -> None:
        while True:
            try:
                frame = await track.recv()
            except Exception:
                return
            self.heard.append((time.monotonic(), float(np.abs(frame.to_ndarray()).max())))


def speech(secs: float) -> np.ndarray:
    t = np.arange(int(secs * 16_000)) / 16_000
    return (np.sin(2 * np.pi * 220 * t) * 9000).astype(np.int16)


@pytest.fixture(autouse=True)
def _uncapped_ice():
    """EdgeLink caps aioice's gather for the whole process; undo it so later tests see aioice."""
    yield
    from roark_device import signaling

    signaling._uncap_ice_gather()


@pytest.fixture
async def edge():
    fake = FakeEdge()
    await fake.start()
    yield fake
    await fake.close()


async def connected_link(
    edge: FakeEdge, tickets: list[str] | None = None
) -> tuple[EdgeLink, asyncio.Task[None]]:
    issued = tickets if tickets is not None else []

    def ticket() -> EdgeTicket:
        issued.append(f"tok-{len(issued) + 1}")
        return EdgeTicket(issued[-1], edge.url, [])

    link = EdgeLink(ticket, device_id="dev-1")
    task = asyncio.create_task(link.run())
    for _ in range(200):
        if link.connected:
            break
        await asyncio.sleep(0.05)
    assert link.connected, link.status
    return link, task


async def stop_link(link: EdgeLink, task: asyncio.Task[None]) -> None:
    link.stop()
    await asyncio.wait_for(task, 10)


def conversation(
    link: EdgeLink, audio: MemoryAudio, registry: ToolRegistry | None = None, events=None
):
    return EdgeConversation(
        link,
        audio,
        tools=registry or ToolRegistry(),
        on_event=(events.append if events is not None else None),
        half_duplex=False,
        silence_timeout_secs=30,
        max_call_secs=60,
        stop_phrases=["goodbye"],
    )


async def test_a_wake_on_the_edge_runs_the_whole_conversation(edge):
    registry = ToolRegistry()

    @registry.tool
    def set_light(on: bool) -> str:
        """Turn the light on or off."""
        return "on" if on else "off"

    async def script(e: FakeEdge, frame: dict[str, Any]) -> None:
        if frame["type"] != "wake":
            return
        wake_id = frame["wakeId"]
        e.send(
            {
                "type": "wake_ack",
                "wakeId": wake_id,
                "conversationId": "conv-1",
                "sessionId": "sess-1",
            }
        )
        await asyncio.sleep(0.3)
        e.send(
            {
                "type": "conversation_started",
                "wakeId": wake_id,
                "conversationId": "conv-1",
                "sessionId": "sess-1",
            }
        )
        e.send({"type": "transcript", "role": "user", "text": "lights on", "final": True})
        e.send(
            {
                "type": "tool_call_request",
                "id": "call-1",
                "name": "set_light",
                "arguments": {"on": True},
            }
        )
        assert e.voice is not None
        e.voice.speak()
        await asyncio.sleep(1.0)
        e.send(
            {
                "type": "conversation_ended",
                "wakeId": wake_id,
                "conversationId": "conv-1",
                "reason": "agent_ended",
            }
        )

    edge.on_frame = script
    link, task = await connected_link(edge)
    assert edge.hellos[0]["connectionToken"] == "tok-1"
    assert edge.hellos[0]["deviceId"] == "dev-1"
    # Idle: the device's track sends nothing at all.
    await asyncio.sleep(0.5)
    assert edge.heard == []

    audio = MemoryAudio(speech(2.0), realtime=True)
    await audio.start()
    events: list[Any] = []
    call = conversation(link, audio, registry, events)
    pre = [speech(0.02)] * 10
    try:
        result = await asyncio.wait_for(
            call.run(
                pre,
                context="the lamp is off",
                tools=[{"name": "set_light"}],
                timezone="Europe/Malta",
            ),
            20,
        )
    finally:
        await stop_link(link, task)

    assert result.reason == EndReason.AGENT_ENDED
    assert result.connected
    assert result.conversation_id == "conv-1"
    wake = edge.frames_of("wake")[0]
    assert (
        wake["v"] == 1
        and wake["context"] == "the lamp is off"
        and wake["timezone"] == "Europe/Malta"
    )
    assert wake["tools"] == [{"name": "set_light"}]
    # The mic reached the edge, and the tool answered with the request's id.
    assert edge.heard and max(peak for _, peak in edge.heard) > 2000
    results = edge.frames_of("tool_call_result")
    assert results and results[0]["id"] == "call-1"
    # The agent's voice played, and the events went to on_event.
    played = np.concatenate(audio.played)
    assert played.size > 16_000 * 0.3 and int(np.abs(played).max()) > 2000
    assert [e.type for e in events][:2] == ["connected", "transcript"]
    assert call.t_first_audio is not None


async def test_no_wake_ack_ends_the_wake_and_falls_back_with_what_was_heard(edge):
    link, task = await connected_link(edge)
    audio = MemoryAudio(speech(3.0), realtime=True)
    await audio.start()
    call = conversation(link, audio)
    try:
        with pytest.raises(EdgeFallbackError) as caught:
            await asyncio.wait_for(call.run([speech(0.02)] * 10), 10)
        await asyncio.sleep(0.2)
    finally:
        await stop_link(link, task)
    assert caught.value.reason == "wake_timeout"
    # The pre-wake frames and ~1.5 s of mic: the fallback call sends them first.
    assert len(caught.value.heard) >= 10 + 50
    wake_id = edge.frames_of("wake")[0]["wakeId"]
    assert any(f.get("wakeId") == wake_id for f in edge.frames_of("end"))


@pytest.mark.parametrize(
    ("reason", "outcome"), [("unavailable", "wake_rejected:unavailable"), ("slot_limit", None)]
)
async def test_a_rejected_wake_falls_back_unless_the_fallback_cannot_help(edge, reason, outcome):
    async def script(e: FakeEdge, frame: dict[str, Any]) -> None:
        if frame["type"] == "wake":
            e.send({"type": "wake_rejected", "wakeId": frame["wakeId"], "reason": reason})

    edge.on_frame = script
    link, task = await connected_link(edge)
    audio = MemoryAudio(speech(1.0), realtime=True)
    await audio.start()
    try:
        if outcome is None:
            with pytest.raises(EdgeRefusedError):
                await asyncio.wait_for(conversation(link, audio).run(), 10)
        else:
            with pytest.raises(EdgeFallbackError) as caught:
                await asyncio.wait_for(conversation(link, audio).run(), 10)
            assert caught.value.reason == outcome
    finally:
        await stop_link(link, task)


async def test_the_device_ends_the_conversation(edge):
    async def script(e: FakeEdge, frame: dict[str, Any]) -> None:
        if frame["type"] == "wake":
            e.send(
                {
                    "type": "wake_ack",
                    "wakeId": frame["wakeId"],
                    "conversationId": "c",
                    "sessionId": "s",
                }
            )
        elif frame["type"] == "end":
            e.send(
                {"type": "conversation_ended", "wakeId": frame["wakeId"], "reason": "device_end"}
            )

    edge.on_frame = script
    link, task = await connected_link(edge)
    audio = MemoryAudio(speech(5.0), realtime=True)
    await audio.start()
    call = conversation(link, audio)
    run = asyncio.create_task(call.run())
    try:
        await asyncio.sleep(1.0)
        call.stop(EndReason.ENDED_BY_DEVICE)
        result = await asyncio.wait_for(run, 5)
    finally:
        await stop_link(link, task)
    assert result.reason == EndReason.ENDED_BY_DEVICE
    assert edge.frames_of("end")[0]["reason"] == "user_end"


async def test_a_reconnect_frame_reconnects_with_a_fresh_token(edge):
    issued: list[str] = []
    link, task = await connected_link(edge, issued)
    first = edge.connects
    edge.send({"type": "reconnect", "after_ms": 0, "reason": "turn_refresh"})
    try:
        for _ in range(200):
            if edge.connects > first and link.connected:
                break
            await asyncio.sleep(0.05)
        assert edge.connects == first + 1 and link.connected
        assert [h["connectionToken"] for h in edge.hellos] == ["tok-1", "tok-2"]
    finally:
        await stop_link(link, task)


async def test_a_replaced_connection_does_not_reconnect(edge):
    link, task = await connected_link(edge)
    edge.send({"type": "close", "reason": "replaced"})
    await asyncio.wait_for(task, 10)
    assert link.status == "closed:replaced"
    assert not link.connected
    assert link.fallback_reason == "edge_not_connected"


async def test_a_wake_while_the_link_is_down_uses_the_usual_path():
    device = RoarkDevice("key", "agent", audio=MemoryAudio(speech(0.1)), persistent=True)
    used: list[str] = []

    async def usual(audio: Any = None) -> Any:
        used.append("usual")
        return "result"

    class DownLink:
        connected = False
        fallback_reason = "edge_reconnecting:drain"

    device.talk = usual  # type: ignore[method-assign]
    device._edge = DownLink()  # type: ignore[assignment]
    assert await device._talk_any(device._require_audio()) == "result"
    assert used == ["usual"]
    assert device.fallback_reason == "edge_reconnecting:drain"


def test_the_device_id_is_generated_once_and_kept(tmp_path, monkeypatch):
    monkeypatch.delenv("ROARK_DEVICE_ID", raising=False)
    path = tmp_path / "device-id"
    first = default_device_id(path)
    assert default_device_id(path) == first
    monkeypatch.setenv("ROARK_DEVICE_ID", "fixed")
    assert default_device_id(path) == "fixed"
