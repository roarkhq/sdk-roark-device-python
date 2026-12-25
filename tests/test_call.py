from __future__ import annotations

import asyncio
import json

import numpy as np
import pytest
from fakes import FakeConnection, FakeMicTrack

from roark_device.audio.memory import MemoryAudio
from roark_device.call import Call, EndReason, matches_stop_phrase
from roark_device.signaling import DeviceSession
from roark_device.tools import ToolRegistry


def tone(secs: float, rate: int = 16_000, level: float = 0.3) -> np.ndarray:
    t = np.arange(int(secs * rate)) / rate
    return (np.sin(2 * np.pi * 440 * t) * level * 32767).astype(np.int16)


class Harness:
    def __init__(self, *, status: str = "CONNECTED", mic: np.ndarray | None = None) -> None:
        self.conn = FakeConnection()
        self.status_value = status
        self.ended = 0
        self.audio = MemoryAudio(mic, realtime=True)
        self.mic = FakeMicTrack()

        async def status():
            return self.status_value

        async def end():
            self.ended += 1

        self.session = DeviceSession(
            connection=self.conn, session_id="s1", ice_servers=[], status=status, end=end
        )

    def call(self, **kwargs) -> Call:
        kwargs.setdefault("silence_timeout_secs", 5)
        kwargs.setdefault("connect_timeout_secs", 2)
        kwargs.setdefault("status_poll_secs", 0.05)
        return Call(self.session, self.audio, mic_track_factory=lambda: self.mic, **kwargs)

    async def connected(self) -> None:
        await asyncio.sleep(0.02)
        await self.conn.emit("connected")

    async def message(self, data) -> None:
        await self.conn.emit("app-message", data)


async def run_with(h: Harness, call: Call, script) -> object:
    async def drive():
        await h.connected()
        await script()

    driver = asyncio.create_task(drive())
    result = await asyncio.wait_for(call.run(), 5)
    driver.cancel()
    return result


async def test_the_agent_ending_the_call_lets_its_last_words_play():
    h = Harness()
    events = []
    call = h.call(on_event=events.append)

    async def script():
        h.conn.agent_track.say(tone(0.2, 48_000))
        await asyncio.sleep(0.05)
        await h.message({"type": "transcript", "role": "assistant", "text": "Bye!", "final": True})
        await h.message({"type": "ended", "reason": "completed"})

    result = await run_with(h, call, script)
    assert result.reason == EndReason.AGENT_ENDED
    assert result.detail == "completed"
    assert result.connected
    assert h.conn.connected and h.conn.disconnected
    assert h.mic.stopped
    assert h.conn.audio_track is h.mic
    # The agent's audio reached the speaker, as 16 kHz mono.
    played = np.concatenate(h.audio.played)
    assert played.size == pytest.approx(0.2 * 16_000, rel=0.1)
    assert [e.type for e in events] == ["transcript", "ended"]


async def test_a_stop_phrase_ends_the_call():
    h = Harness()

    async def script():
        await h.message(
            {"type": "transcript", "role": "user", "text": "Okay, goodbye.", "final": True}
        )

    result = await run_with(h, h.call(stop_phrases=["goodbye"]), script)
    assert result.reason == EndReason.STOP_PHRASE


async def test_silence_ends_the_call():
    h = Harness()

    async def script():
        await asyncio.sleep(10)

    result = await run_with(h, h.call(silence_timeout_secs=0.3), script)
    assert result.reason == EndReason.SILENCE_TIMEOUT
    assert 0.3 <= result.duration_secs < 1.5


async def test_speaking_keeps_the_call_open():
    h = Harness(mic=tone(1.0))

    async def script():
        await asyncio.sleep(10)

    result = await run_with(h, h.call(silence_timeout_secs=0.4), script)
    assert result.reason == EndReason.SILENCE_TIMEOUT
    assert result.duration_secs >= 1.0  # the second of speech held it open


async def test_ice_failing_mid_call_ends_it_without_resuming():
    h = Harness()

    async def script():
        await asyncio.sleep(0.1)
        await h.conn.emit("failed")

    result = await run_with(h, h.call(), script)
    assert result.reason == EndReason.CONNECTION_LOST
    assert h.conn.disconnected


async def test_no_connection_in_time():
    h = Harness()
    call = h.call(connect_timeout_secs=0.3)
    result = await asyncio.wait_for(call.run(), 5)  # "connected" never fires
    assert result.reason == EndReason.CONNECT_TIMEOUT
    assert not result.connected


async def test_the_session_ending_on_roarks_side_ends_the_call():
    h = Harness()

    async def script():
        await asyncio.sleep(0.1)
        h.status_value = "ENDED"

    result = await run_with(h, h.call(), script)
    assert result.reason == EndReason.SESSION_ENDED


async def test_max_duration():
    h = Harness(mic=tone(5.0))

    async def script():
        await asyncio.sleep(10)

    result = await run_with(h, h.call(max_call_secs=0.4), script)
    assert result.reason == EndReason.MAX_DURATION


async def test_stop():
    h = Harness()
    call = h.call()

    async def script():
        await asyncio.sleep(0.1)
        call.stop()

    result = await run_with(h, call, script)
    assert result.reason == EndReason.STOPPED


async def test_tool_requests_are_answered_on_the_data_channel():
    h = Harness()
    tools = ToolRegistry()

    @tools.tool
    def get_state(entity_id: str) -> str:
        """Read an entity."""
        return f"{entity_id}: on"

    async def script():
        await h.message(
            {
                "type": "tool_call_request",
                "id": "t1",
                "name": "get_state",
                "arguments": {"entity_id": "light.k"},
            }
        )
        for _ in range(100):
            if h.conn.sent_app_messages:
                break
            await asyncio.sleep(0.01)
        await h.message({"type": "ended", "reason": "completed"})

    await run_with(h, h.call(tools=tools), script)
    assert h.conn.sent_app_messages == [
        {"type": "tool_call_result", "id": "t1", "result": "light.k: on"}
    ]


async def test_half_duplex_sends_silence_while_the_agent_speaks():
    h = Harness(mic=tone(2.0))

    async def script():
        await asyncio.sleep(0.2)
        h.conn.agent_track.say(tone(0.5, 48_000))
        await asyncio.sleep(0.4)
        await h.message({"type": "ended", "reason": "completed"})

    await run_with(h, h.call(half_duplex=True), script)
    levels = [int(np.abs(f).max()) for f in h.mic.frames]
    assert max(levels[:5]) > 1000  # the person, before the agent spoke
    # While the agent spoke (0.5 s, 25 frames), nothing from the microphone.
    longest = run = 0
    for level in levels:
        run = run + 1 if level == 0 else 0
        longest = max(longest, run)
    assert longest >= 20


async def test_full_duplex_keeps_the_microphone_open():
    h = Harness(mic=tone(2.0))

    async def script():
        await asyncio.sleep(0.2)
        h.conn.agent_track.say(tone(0.5, 48_000))
        await asyncio.sleep(0.4)
        await h.message({"type": "ended", "reason": "completed"})

    await run_with(h, h.call(half_duplex=False), script)
    assert all(int(np.abs(f).max()) > 1000 for f in h.mic.frames[2:])


async def test_the_offerer_gets_a_raw_ping_each_second():
    h = Harness()

    async def script():
        await asyncio.sleep(1.2)
        await h.message({"type": "ended", "reason": "completed"})

    await run_with(h, h.call(), script)
    sent = h.conn._data_channel.sent
    assert sent[:2] == ["ping", "ping"]
    assert all(s == "ping" for s in sent)
    assert not any(isinstance(json.loads(m), dict) for m in sent if m.startswith("{"))


@pytest.mark.parametrize(
    ("text", "hit"),
    [
        ("goodbye", True),
        ("Okay, goodbye!", True),
        ("STOP LISTENING", True),
        ("say goodbye to my mother for me", False),
        ("goodbyes are hard", False),
        ("", False),
    ],
)
def test_stop_phrase_matching(text, hit):
    assert matches_stop_phrase(text, ["goodbye", "stop listening"]) is hit


async def test_the_mic_track_paces_48k_frames():
    from roark_device.call import _mic_track_class

    track = _mic_track_class()()
    track.push(tone(0.02))
    track.push(tone(0.02))
    loop = asyncio.get_running_loop()
    start = loop.time()
    frames = [await track.recv() for _ in range(5)]
    elapsed = loop.time() - start
    assert all(f.sample_rate == 48_000 and f.samples == 960 for f in frames)
    assert [f.pts for f in frames] == [0, 960, 1920, 2880, 3840]
    assert 0.06 <= elapsed < 0.2  # real time: 4 waits of 20 ms
    track.stop()
