"""Stand-ins for the WebRTC connection, so calls run without aiortc doing any networking."""

from __future__ import annotations

import asyncio
import json
from fractions import Fraction
from typing import Any

import av
import numpy as np

ANSWER_SDP = "v=0\r\no=- 1 2 IN IP4 127.0.0.1\r\ns=-\r\nt=0 0\r\na=fake-answer\r\n"
OFFER_SDP = "v=0\r\no=- 3 4 IN IP4 127.0.0.1\r\ns=-\r\nt=0 0\r\na=fake-offer\r\n"


class FakeChannel:
    def __init__(self) -> None:
        self.readyState = "open"
        self.sent: list[str] = []

    def send(self, message: str) -> None:
        self.sent.append(message)


class FakeAgentTrack:
    """The agent's audio: 48 kHz stereo frames from a queue, as aiortc's Opus decoder hands out."""

    def __init__(self) -> None:
        self.queue: asyncio.Queue[Any] = asyncio.Queue()
        self._pts = 0

    def say(self, pcm: np.ndarray) -> None:
        for i in range(0, pcm.size, 960):
            chunk = np.zeros(960, dtype=np.int16)
            part = pcm[i : i + 960]
            chunk[: part.size] = part
            stereo = np.repeat(chunk, 2).reshape(1, -1)
            frame = av.AudioFrame.from_ndarray(stereo, format="s16", layout="stereo")
            frame.sample_rate = 48_000
            frame.pts = self._pts
            frame.time_base = Fraction(1, 48_000)
            self._pts += 960
            self.queue.put_nowait(frame)

    def end(self) -> None:
        self.queue.put_nowait(None)

    async def recv(self) -> Any:
        frame = await self.queue.get()
        if frame is None:
            raise RuntimeError("track ended")
        return frame


class FakeConnection:
    """What the SDK uses of pipecat's SmallWebRTCConnection."""

    def __init__(self, ice_servers: list[Any] | None = None) -> None:
        self.ice_servers = ice_servers or []
        self.offer: dict[str, str] | None = None
        self.handlers: dict[str, list[Any]] = {}
        self._data_channel = FakeChannel()
        self.agent_track = FakeAgentTrack()
        self.sent_app_messages: list[Any] = []
        self.audio_track: Any = None
        self.connected = False
        self.disconnected = False
        self.signalling: list[Any] = []

    # signalling
    async def initialize(self, sdp: str, type: str) -> None:
        self.offer = {"sdp": sdp, "type": type}

    def get_answer(self) -> dict[str, str] | None:
        return {"sdp": ANSWER_SDP, "type": "answer", "pc_id": "fake"}

    async def _handle_signalling_message(self, message: Any) -> None:
        """pipecat's handler for ``{"type": "signalling"}`` data-channel messages."""
        self.signalling.append(message)

    async def signal(self, message: Any) -> None:
        """A signalling message from the agent, as pipecat's data channel hands it on."""
        await self._handle_signalling_message(message)

    # call
    def add_event_handler(self, name: str, handler: Any) -> None:
        self.handlers.setdefault(name, []).append(handler)

    async def emit(self, name: str, *args: Any) -> None:
        for handler in self.handlers.get(name, []):
            await handler(self, *args)

    async def connect(self) -> None:
        self.connected = True

    def replace_audio_track(self, track: Any) -> None:
        self.audio_track = track

    def audio_input_track(self) -> Any:
        return self.agent_track

    def send_app_message(self, message: Any) -> None:
        self.sent_app_messages.append(json.loads(json.dumps(message)))

    async def disconnect(self) -> None:
        self.disconnected = True
        self.agent_track.end()


class FakeMicTrack:
    """Collects what the call would send to the agent."""

    def __init__(self) -> None:
        self.frames: list[np.ndarray] = []
        self.stopped = False

    def push(self, frame: np.ndarray) -> None:
        self.frames.append(frame.copy())

    def stop(self) -> None:
        self.stopped = True
