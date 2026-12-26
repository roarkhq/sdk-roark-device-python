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
    for _ in range(6):  # one more than is read: the resampler starts a little short
        track.push(tone(0.02))
    loop = asyncio.get_running_loop()
    start = loop.time()
    frames = [await track.recv() for _ in range(5)]
    elapsed = loop.time() - start
    assert all(f.sample_rate == 48_000 and f.samples == 960 for f in frames)
    assert [f.pts for f in frames] == [0, 960, 1920, 2880, 3840]
    assert 0.06 <= elapsed < 0.2  # real time: 4 waits of 20 ms
    track.stop()


async def test_the_mic_track_takes_bursts_without_gaps_or_drops():
    # bedroom-2's ReSpeaker under PipeWire: about 6.4 frames of 20 ms every 128 ms. The old
    # track (5 frames of room, silence the moment it ran dry) cut ~20% of the speech.
    from roark_device.call import _mic_track_class

    track = _mic_track_class()()
    speech = tone(2.0)
    frames = [speech[i * 320 : (i + 1) * 320] for i in range(100)]

    async def mic() -> None:
        sent = 0.0
        while frames:
            sent += 6.4
            while frames and len(frames) > 100 - int(sent):
                track.push(frames.pop(0))
            await asyncio.sleep(0.128)

    feeder = asyncio.create_task(mic())
    out = [await track.recv() for _ in range(90)]
    await feeder
    track.stop()
    pcm = [f.to_ndarray().reshape(-1) for f in out]
    first = next(i for i, p in enumerate(pcm) if np.abs(p).max() > 0)
    assert first <= 1
    assert all(np.abs(p).max() > 0 for p in pcm[first + 1 :])  # no silent frame mid-speech
    assert track.dropped == 0 and track.underruns == 0


async def test_the_mic_track_sends_silence_on_time_once_the_microphone_stops():
    from roark_device.call import MIC_LATE_SECS, _mic_track_class

    track = _mic_track_class()()
    for _ in range(4):
        track.push(tone(0.02))
    loop = asyncio.get_running_loop()
    start = loop.time()
    out = [await track.recv() for _ in range(13)]
    elapsed = loop.time() - start
    track.stop()
    loud = [bool(np.abs(f.to_ndarray()).max()) for f in out]
    # The microphone's 80 ms come out whole (less the resampler's start), then only silence.
    n = loud.index(False)
    assert n >= 3 and not any(loud[n:])
    assert [f.pts for f in out] == [i * 960 for i in range(13)]
    # One wait for late audio, then silence on the 20 ms clock (no burst to catch up).
    assert MIC_LATE_SECS + 0.2 <= elapsed < MIC_LATE_SECS + 0.35
    assert track.underruns == 1


async def _stream_agent(h: Harness, speech: np.ndarray, *, lead_secs: float, secs: float) -> None:
    """The agent's track as it really is: a frame every 20 ms, silent between utterances."""
    frame = 960  # 20 ms at 48 kHz
    quiet = np.zeros(frame, dtype=np.int16)
    start = int(lead_secs * 1000 / 20)
    for i in range(int(secs * 1000 / 20)):
        k = i - start
        chunk = speech[k * frame : (k + 1) * frame] if k >= 0 else quiet
        h.conn.agent_track.say(chunk if chunk.size else quiet)
        await asyncio.sleep(0.02)


async def test_half_duplex_reopens_the_microphone_while_the_agent_sends_silence():
    # The bug in 0.1.0: silence frames counted as the agent speaking, so the microphone
    # stayed muted for the whole call.
    h = Harness(mic=tone(3.0))
    h.audio.echo_tail_secs = 0.15  # as a real speaker has; frames arrive one at a time

    async def script():
        await _stream_agent(h, tone(0.4, 48_000), lead_secs=0.2, secs=1.6)
        await h.message({"type": "ended", "reason": "completed"})

    await run_with(h, h.call(half_duplex=True), script)
    levels = [int(np.abs(f).max()) for f in h.mic.frames]
    muted = [level == 0 for level in levels]
    assert any(muted)  # the agent's 0.4 s of speech (and its echo tail) muted the microphone
    assert sum(muted) < 0.6 * len(muted)  # ...but its silence did not
    assert not any(muted[-15:])  # open again once the agent stopped talking


async def test_the_agents_silence_does_not_hold_the_call_open():
    h = Harness()

    async def script():
        await _stream_agent(h, np.zeros(0, dtype=np.int16), lead_secs=0, secs=5)

    result = await run_with(h, h.call(silence_timeout_secs=0.5), script)
    assert result.reason == EndReason.SILENCE_TIMEOUT
    assert result.duration_secs < 2


async def test_the_agent_leaving_is_the_agent_ending_the_call():
    h = Harness()

    async def script():
        h.conn.agent_track.say(tone(0.2, 48_000))
        await asyncio.sleep(0.05)
        await h.conn.signal({"type": "peerLeft"})
        h.conn.agent_track.end()  # the track ends right after, as it does for real

    result = await run_with(h, h.call(), script)
    assert result.reason == EndReason.AGENT_ENDED
    assert result.detail == "the agent left the call"
    assert result.ok
    assert h.conn.signalling == []  # pipecat's own handler never saw it


async def test_other_signalling_still_reaches_pipecat():
    h = Harness()
    status = {"type": "trackStatus", "receiver_index": 0, "enabled": False}

    async def script():
        await h.conn.signal(status)
        await h.message({"type": "ended", "reason": "completed"})

    await run_with(h, h.call(), script)
    assert h.conn.signalling == [status]


async def test_peer_left_on_a_real_pipecat_connection_logs_no_error():
    from loguru import logger as loguru_logger
    from pipecat.transports.smallwebrtc.connection import SmallWebRTCConnection

    errors: list[str] = []
    sink = loguru_logger.add(lambda m: errors.append(str(m)), level="ERROR")
    try:
        conn = SmallWebRTCConnection(ice_servers=[])
        h = Harness()
        call = h.call()
        call._watch_peer_left(conn)
        await conn._handle_signalling_message({"type": "peerLeft"})
    finally:
        loguru_logger.remove(sink)
    assert call._reason == EndReason.AGENT_ENDED
    assert errors == []
