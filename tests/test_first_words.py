"""What is said right after the wake word reaches the agent, and the wake tone does not.

``RoarkDevice.run()`` in a small "room": the microphone hears the person and, a little later,
whatever the speaker plays. The person is a 300 Hz tone, so it can be told from the wake tone's
660 and 990 Hz in what is sent. The normal path's session and the edge are stand-ins.
"""

from __future__ import annotations

import asyncio
from typing import Any

import numpy as np
import pytest
from fakes import FakeConnection, FakeMicTrack

from roark_device import RoarkDevice
from roark_device import call as call_module
from roark_device.audio.memory import MemoryAudio
from roark_device.signaling import DeviceSession

FRAME = 320
PERSON = 300.0
WAKE_FRAME = 25  # the wake word is detected in this frame (0.5 s in)
AFTER = 60  # frames looked at from the wake on: past the tone and its echo tail (0.61 s)


def person(secs: float) -> np.ndarray:
    return (np.sin(2 * np.pi * PERSON * np.arange(int(secs * 16_000)) / 16_000) * 5000).astype(
        np.int16
    )


def quiet(secs: float) -> np.ndarray:
    return np.zeros(int(secs * 16_000), dtype=np.int16)


def strength(frame: np.ndarray, freq: float) -> float:
    """How strong ``freq`` is in a frame, as the amplitude of a sine."""
    turn = np.exp(-2j * np.pi * freq * np.arange(frame.size) / 16_000)
    return float(2 * abs(np.mean(frame * turn)))


class Room(MemoryAudio):
    """The microphone also hears the speaker: 40 ms later, at half its level."""

    def __init__(self, mic: np.ndarray) -> None:
        super().__init__(mic, realtime=True, echo_tail_secs=0.35)
        self._reads = 0
        self._echo = np.zeros(16_000 * 10)

    def play(self, pcm: np.ndarray, sample_rate: int) -> None:
        super().play(pcm, sample_rate)
        pcm = pcm[:: sample_rate // 16_000]
        at = self._reads * FRAME + 640
        self._echo[at : at + pcm.size] += pcm * 0.5

    async def read(self) -> np.ndarray:
        frame = await super().read()
        at = self._reads * FRAME
        self._reads += 1
        return (frame + self._echo[at : at + FRAME]).astype(np.int16)


class WakesAt:
    name = "scripted"

    def __init__(self, frame: int) -> None:
        self.left = frame

    def reset(self) -> None:
        pass

    def feed(self, frame: np.ndarray) -> bool:
        self.left -= 1
        return self.left == 0


class Sent(FakeMicTrack):
    """The outgoing track of either path: what is sent, in order."""

    def preload(self, frames: Any) -> None:
        self.frames[:0] = [f.copy() for f in frames]

    def open(self, pre_wake: Any = ()) -> None:
        self.preload(pre_wake)

    def close(self) -> None:
        pass


class AckingEdge:
    """An edge link that is up and takes every wake at once."""

    connected = True
    unresponsive = False
    conversation: Any = None

    def __init__(self, mic: Sent) -> None:
        self.mic = mic

    def send(self, frame: dict[str, Any]) -> bool:
        if frame["type"] == "wake":
            ack = {"type": "wake_ack", "wakeId": frame["wakeId"], "conversationId": "c"}
            asyncio.get_running_loop().call_soon(self.conversation.on_frame, ack)
        return True

    def stop(self) -> None:
        pass


async def run(
    path: str,
    monkeypatch: pytest.MonkeyPatch,
    mic: np.ndarray,
    *,
    agent_speaks_at: int | None = None,
    **options: Any,
) -> tuple[RoarkDevice, list[np.ndarray]]:
    """The device from idle, through a wake, to AFTER frames past it; what it sent.

    ``agent_speaks_at``: how many frames after the wake the agent starts 1 s of speech.
    """
    sent = Sent()
    conn = FakeConnection()
    room = Room(mic)
    device = RoarkDevice("key", "agent", audio=room, wake_word=WakesAt(WAKE_FRAME), **options)
    if path == "edge":
        device._edge = AckingEdge(sent)  # type: ignore[assignment]
    else:
        monkeypatch.setattr(call_module, "_mic_track_class", lambda: lambda: sent)

        async def status() -> str:
            return "CONNECTED"

        async def end() -> None:
            pass

        async def connect() -> DeviceSession:
            await asyncio.sleep(0.2)  # the tone still plays when the call takes over
            return DeviceSession(
                connection=conn, session_id="s", ice_servers=[], status=status, end=end
            )

        device.connect_with_retry = connect  # type: ignore[method-assign]
    running = asyncio.create_task(device.run(once=True))
    while room._reads < WAKE_FRAME + AFTER + 5:
        assert not running.done(), running
        if agent_speaks_at is not None and room._reads >= WAKE_FRAME + agent_speaks_at:
            agent_speaks_at = None
            conn.agent_track.say((np.sin(np.arange(48_000) * 0.05) * 9000).astype(np.int16))
            if device._edge_call is not None:  # the edge's audio comes over its link
                for _ in range(50):
                    device._edge_call.on_agent_audio(await conn.agent_track.recv())
        await asyncio.sleep(0.02)
    device.stop()
    await asyncio.wait_for(running, 5)
    return device, sent.frames


@pytest.mark.parametrize("path", ["normal", "edge"])
async def test_what_is_said_in_one_breath_with_the_wake_word_is_sent_whole(path, monkeypatch):
    _, frames = await run(path, monkeypatch, person(5.0))
    # From 200 ms before the detection, with no gap under the tone or after it.
    assert len(frames) >= 10 + AFTER
    heard = [strength(f, PERSON) for f in frames[: 10 + AFTER]]
    assert min(heard) > 3500, [round(h) for h in heard]


@pytest.mark.parametrize("path", ["normal", "edge"])
async def test_the_wake_tone_is_taken_out_of_what_is_sent(path, monkeypatch):
    _, frames = await run(path, monkeypatch, person(5.0))
    # The microphone hears each note at an amplitude of about 4900.
    assert max(strength(f, note) for f in frames for note in (660, 990)) < 1000


@pytest.mark.parametrize("path", ["normal", "edge"])
async def test_the_agents_voice_is_muted_even_while_the_wake_tone_is_let_go(path, monkeypatch):
    _, frames = await run(path, monkeypatch, person(5.0), agent_speaks_at=20)
    levels = [int(np.abs(f).max()) for f in frames]
    assert min(levels[:25]) > 3000  # the person, until the agent speaks 0.4 s after the wake
    assert not any(levels[40 : 10 + AFTER])  # then nothing, though the tone's window is open


async def test_words_after_a_short_pause_are_sent_from_their_start(monkeypatch):
    # The person waits 0.3 s: they speak as the tone ends, inside its echo tail.
    said = np.concatenate((person(0.4), quiet(0.1 + 0.3), person(5.0)))
    _, frames = await run("normal", monkeypatch, said)
    first = next(i for i, f in enumerate(frames) if strength(f, PERSON) > 3500)
    assert first <= 10  # the 200 ms lead, then the words
    assert all(strength(f, PERSON) > 3500 for f in frames[first : first + 40])


async def test_a_buffer_too_short_for_the_audio_before_the_wake_still_sends_speech(monkeypatch):
    ahead: list[int] = []
    preload = Sent.preload
    monkeypatch.setattr(Sent, "preload", lambda s, f: (ahead.append(len(f)), preload(s, f))[1])
    await run("normal", monkeypatch, person(5.0), preroll_secs=0.1)
    assert ahead == [5]  # the newest 0.1 s, all of it from after the wake


async def test_the_wake_tone_alone_starts_nothing_on_the_normal_path(monkeypatch):
    # The wake word, then nobody speaks: neither its end nor the tone is sent ahead as speech.
    said = np.concatenate((person(0.5), quiet(5.0)))
    _, frames = await run("normal", monkeypatch, said)
    assert max(strength(f, PERSON) for f in frames) < 100
    assert len(frames) < AFTER  # only what the call itself heard: no pre-roll


async def test_full_duplex_still_sends_everything_from_the_wake_on(monkeypatch):
    device, frames = await run("normal", monkeypatch, person(5.0), half_duplex=False)
    assert max(strength(f, 990) for f in frames) > 4000  # its tone is the echo canceller's job
    room = device._audio
    assert isinstance(room, Room)
    assert AFTER <= len(frames) <= room._reads - WAKE_FRAME  # nothing from before the wake
