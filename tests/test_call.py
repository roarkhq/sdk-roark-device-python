from __future__ import annotations

import asyncio
import itertools
import json
from typing import Any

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


class FakeClock:
    """Time that moves only when the track sleeps; scheduled pushes land at their time."""

    def __init__(self) -> None:
        self.now = 0.0
        self._events: list[tuple[float, int, Any]] = []

    def __call__(self) -> float:
        return self.now

    def at(self, t: float, fn: Any) -> None:
        self._events.append((t, len(self._events), fn))
        self._events.sort(key=lambda e: (e[0], e[1]))

    def run_due(self) -> None:
        while self._events and self._events[0][0] <= self.now + 1e-9:
            _, _, fn = self._events.pop(0)
            fn()

    async def sleep(self, secs: float) -> None:
        target = self.now + max(secs, 0.0)
        while self._events and self._events[0][0] <= target + 1e-9:
            t, _, fn = self._events.pop(0)
            self.now = max(self.now, t)
            fn()
        self.now = target
        await asyncio.sleep(0)


def fake_mic_track() -> tuple[Any, FakeClock]:
    from roark_device.call import _mic_track_class

    clock = FakeClock()
    return _mic_track_class()(clock=clock, sleep=clock.sleep), clock


def depth(track: Any) -> float:
    """Audio the track holds, in 20 ms frames."""
    return len(track._queue) + track._pending.size / 960


def bursts(
    clock: FakeClock,
    track: Any,
    frames: list,
    *,
    every: float = 0.128,
    per: float = 6.4,
    late: dict[int, float] | None = None,
) -> None:
    """Deliver frames as a block-based microphone does: `per` frames every `every` seconds."""
    late = late or {}
    sent, k, last = 0, 0, 0.0
    while sent < len(frames):
        upto = min(len(frames), int(per * (k + 1)))
        block = frames[sent:upto]
        # In order, as a pipe delivers them: a late block holds up the ones behind it.
        last = max(last, every * k + late.get(k, 0.0))
        clock.at(last, lambda b=block: [track.push(f) for f in b])
        sent, k = upto, k + 1


async def test_the_mic_track_paces_48k_frames():
    track, clock = fake_mic_track()
    for i in range(7):  # one more than is read: the resampler starts a little short
        clock.at(i * 0.02, lambda: track.push(tone(0.02)))
    clock.run_due()
    frames = [await track.recv() for _ in range(5)]
    assert all(f.sample_rate == 48_000 and f.samples == 960 for f in frames)
    assert [f.pts for f in frames] == [0, 960, 1920, 2880, 3840]
    assert clock.now == pytest.approx(0.08)  # real time: 4 waits of 20 ms
    track.stop()


async def test_the_mic_track_takes_bursts_without_gaps_or_drops():
    # bedroom-2's ReSpeaker under PipeWire: about 6.4 frames of 20 ms every 128 ms. The old
    # track (5 frames of room, silence the moment it ran dry) cut ~20% of the speech.
    track, clock = fake_mic_track()
    speech = tone(2.0)
    bursts(clock, track, [speech[i * 320 : (i + 1) * 320] for i in range(100)])
    clock.run_due()
    out, most = [], 0.0
    for _ in range(90):
        out.append(await track.recv())
        most = max(most, depth(track))
    track.stop()
    pcm = [f.to_ndarray().reshape(-1) for f in out]
    assert all(np.abs(p).max() > 0 for p in pcm[1:])  # no silent frame mid-speech
    assert track.dropped == 0 and track.underruns == 0
    assert most <= 8  # about one block buffered, no more


async def test_the_mic_track_catches_up_a_late_block_instead_of_keeping_the_delay():
    # One block 150 ms late (an xrun, a GC pause; within the 200 ms wait, so no silence):
    # the delay must be caught up, not kept for the rest of the call.
    track, clock = fake_mic_track()
    speech = tone(4.0)
    await track.recv()  # WebRTC is already asking for audio
    bursts(clock, track, [speech[i * 320 : (i + 1) * 320] for i in range(200)], late={8: 0.15})
    clock.run_due()
    seen: list[tuple[float, float, int]] = []
    for _ in range(190):
        await track.recv()
        seen.append((clock.now, depth(track), track._behind()))
    track.stop()
    before = max(d for t, d, _ in seen if 0.3 <= t < 1.0)
    after = max(d for t, d, _ in seen if 2.5 <= t < 3.5)
    assert max(b for t, _, b in seen if 1.0 <= t < 1.5) >= 5  # the late block put it behind
    assert after <= before + 0.5  # and the delay went away again
    assert all(b <= 1 for t, _, b in seen if t >= 2.0)  # 6.4-frame blocks: a frame of jitter
    assert track.dropped == 0 and track.underruns == 0


async def test_the_mic_track_sends_silence_200_ms_after_the_microphone_stops():
    track, clock = fake_mic_track()
    for i in range(4):
        clock.at(i * 0.02, lambda: track.push(tone(0.02)))
    clock.run_due()
    out, when = [], []
    for _ in range(40):
        out.append(await track.recv())
        when.append(clock.now)
    track.stop()
    loud = [bool(np.abs(f.to_ndarray()).max()) for f in out]
    first = loud.index(True)  # the resampler may start a frame short
    n = loud.index(False, first)
    assert first <= 1 and n - first >= 2 and not any(loud[n:])
    assert [f.pts for f in out] == [i * 960 for i in range(40)]
    # The first silent frame waited 200 ms for audio past its slot...
    assert when[n] - n * 0.02 == pytest.approx(0.2, abs=0.006)
    # ...and the track then caught up with its schedule (no delay kept).
    assert when[-1] == pytest.approx(39 * 0.02)
    assert track.underruns == 1


async def test_a_full_mic_buffer_drops_the_oldest_audio_and_warns_once(caplog):
    from roark_device.call import MIC_BUFFER_FRAMES, _mic_track_class

    clock = FakeClock()
    track = _mic_track_class()(clock=clock, sleep=clock.sleep)
    await track.recv()  # sending: from here a full buffer drops
    with caplog.at_level("WARNING", logger="roark_device.call"):
        for i in range(MIC_BUFFER_FRAMES + 5):
            track.push(np.full(320, i + 1, dtype=np.int16))
    assert [int(f[0]) for f in track._queue] == list(range(6, MIC_BUFFER_FRAMES + 6))
    assert track.dropped == 5
    assert len([r for r in caplog.records if "dropped" in r.getMessage()]) == 1
    track.stop()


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


async def stall_then_catch_up(
    track: Any, clock: FakeClock, *, stall: float, frames: int, cost: float = 0.0
) -> list[float]:
    """Live 20 ms frames throughout; the consumer stalls, then reads `frames` frames,
    spending `cost` seconds on each. Returns when each frame went out."""
    for i in range(int((stall + frames * 0.05 + 2) / 0.02)):
        clock.at(i * 0.02, lambda: track.push(tone(0.02)))
    clock.run_due()
    await track.recv()
    await clock.sleep(stall)
    when = []
    for _ in range(frames):
        await track.recv()
        when.append(clock.now)
        if cost:
            await clock.sleep(cost)
    return when


async def test_the_mic_track_catches_up_at_4x_real_time():
    track, clock = fake_mic_track()
    when = await stall_then_catch_up(track, clock, stall=0.25, frames=10)
    track.stop()
    gaps = [b - a for a, b in itertools.pairwise(when[1:])]
    assert all(g == pytest.approx(0.005) for g in gaps)  # 20 ms / 4, not back to back


async def test_a_stall_shorter_than_the_owed_credit_loses_nothing():
    # 400 ms stalled: 20 frames queued, more than MIC_BUFFER_FRAMES, but all of it is owed.
    track, clock = fake_mic_track()
    await stall_then_catch_up(track, clock, stall=0.4, frames=60)
    track.stop()
    assert track.dropped == 0 and track._behind() <= 1


async def test_a_consumer_slower_than_the_catch_up_cannot_grow_the_delay_without_end():
    from roark_device.call import MIC_BUFFER_FRAMES

    # 16 ms of work per frame: 4x catch-up cannot be met, so the owed frames only grow.
    track, clock = fake_mic_track()
    await stall_then_catch_up(track, clock, stall=0.4, frames=600, cost=0.016)
    track.stop()
    assert len(track._queue) <= 2 * MIC_BUFFER_FRAMES + 1
    assert track.dropped > 0


def test_trim_preroll_keeps_200_ms_before_the_first_speech():
    from roark_device.call import trim_preroll

    quiet, loud = np.zeros(320, dtype=np.int16), np.full(320, 5000, dtype=np.int16)
    assert trim_preroll([quiet] * 50) == []
    frames = [quiet] * 30 + [loud] * 5 + [quiet] * 5
    kept = trim_preroll(frames)
    assert len(kept) == 10 + 5 + 5 and kept[10] is loud
    assert trim_preroll([loud] + [quiet] * 3) == [loud] + [quiet] * 3


async def test_preloaded_audio_goes_out_first_at_4x_then_the_track_is_on_time():
    from roark_device.call import MIC_CATCH_UP

    track, clock = fake_mic_track()
    before = [np.full(320, 3000, dtype=np.int16)] * 200  # 4 s said while the call connected
    track.preload(before)
    live = [np.full(320, -3000, dtype=np.int16)] * 300  # then speech as it is said
    for i, f in enumerate(live):
        clock.at(i * 0.02, lambda f=f: track.push(f))
    clock.run_due()
    out, when = [], []
    for _ in range(330):
        out.append(int(np.median((await track.recv()).to_ndarray())))
        when.append(clock.now)
    track.stop()
    signs = [v > 0 for v in out if v != 0]
    first_live = signs.index(False)
    assert all(signs[:first_live]) and not any(signs[first_live:])  # in order, none lost
    assert 197 <= first_live <= 200
    # The backlog went out at 4x: 200 frames in about 200 * 20 ms / 4.
    assert when[first_live] == pytest.approx(200 * 0.02 / MIC_CATCH_UP, abs=0.12)
    assert track._behind() == 0 and track.dropped == 0
    assert when[-1] == pytest.approx((330 - 1 - 200) * 0.02, abs=0.03)  # back on schedule
    # On time again, the usual cap holds: a flood is dropped, not kept.
    for _ in range(60):
        track.push(np.zeros(320, dtype=np.int16))
    assert track.dropped > 0


def test_preloaded_audio_goes_ahead_of_audio_already_pushed():
    track, _ = fake_mic_track()
    track.push(np.full(320, 9, dtype=np.int16))
    track.preload([np.full(320, i, dtype=np.int16) for i in (1, 2, 3)])
    assert [int(f[0]) for f in track._queue] == [1, 2, 3, 9]
    track.stop()


async def test_audio_queued_before_the_first_frame_is_caught_up_not_kept_as_delay():
    # The call's microphone loop starts pushing before WebRTC asks for the first frame
    # (0.3 to 0.6 s on bedroom-2): that audio is owed, not extra latency for the call.
    track, clock = fake_mic_track()
    for i in range(400):
        clock.at(i * 0.02, lambda: track.push(tone(0.02)))
    clock.run_due()
    await clock.sleep(0.5)  # 26 frames queued, none sent yet
    seen = []
    for _ in range(120):
        await track.recv()
        seen.append((clock.now, depth(track)))
    track.stop()
    assert track.dropped == 0
    assert max(d for t, d in seen if t >= 1.5) <= 2  # caught up: about a frame buffered


def numbered(n: int, start: int = 0) -> list:
    return [np.full(320, start + i, dtype=np.int16) for i in range(n)]


async def test_before_the_track_sends_it_keeps_the_newest_ten_seconds_without_a_preroll():
    from roark_device.call import _PREROLL_FRAMES

    track, _ = fake_mic_track()
    for f in numbered(_PREROLL_FRAMES + 30, start=1):
        track.push(f)
    kept = [int(f[0]) for f in track._queue]
    assert kept == list(range(31, _PREROLL_FRAMES + 31))  # the oldest went, in order
    assert track.dropped == 30
    track.stop()


async def test_without_a_preroll_seconds_of_audio_before_the_first_frame_are_kept():
    # Speech that starts after the answer, with media 2.9 s late (a TURN timeout).
    track, _ = fake_mic_track()
    for f in numbered(200, start=1):
        track.push(f)
    assert [int(f[0]) for f in track._queue] == list(range(1, 201))
    assert track.dropped == 0
    track.stop()


async def test_a_long_preroll_and_live_audio_before_the_first_frame_are_all_kept():
    # A 10 s pre-roll plus the live audio that came before WebRTC asked for audio.
    track, _ = fake_mic_track()
    track.preload(numbered(500, start=1))
    for f in numbered(20, start=1001):
        track.push(f)
    kept = [int(f[0]) for f in track._queue]
    assert kept == list(range(1, 501)) + list(range(1001, 1021))
    assert track.dropped == 0
    track.stop()


async def test_a_short_preroll_survives_seconds_of_live_audio_before_the_first_frame():
    # bedroom-2: the TURN allocation timed out, media started 2.9 s after the answer, and
    # the 1 s room after a 1.9 s pre-roll dropped its oldest frames: "What's" was lost.
    track, _ = fake_mic_track()
    track.preload(numbered(100, start=1))
    for f in numbered(200, start=1001):
        track.push(f)
    kept = [int(f[0]) for f in track._queue]
    assert kept == list(range(1, 101)) + list(range(1001, 1201))
    assert track.dropped == 0
    track.stop()


async def test_past_the_preroll_bound_only_the_oldest_beyond_it_are_dropped():
    from roark_device.call import _PREROLL_FRAMES

    track, _ = fake_mic_track()
    track.preload(numbered(100, start=1))
    for f in numbered(600, start=1001):
        track.push(f)
    kept = [int(f[0]) for f in track._queue]
    assert len(kept) == _PREROLL_FRAMES and track.dropped == 700 - _PREROLL_FRAMES
    assert kept == (list(range(1, 101)) + list(range(1001, 1601)))[-_PREROLL_FRAMES:]
    track.stop()


@pytest.mark.parametrize(("live", "dropped"), [(400, 0), (401, 1)])
async def test_the_bound_before_the_first_frame_is_exact(live, dropped, caplog):
    from roark_device.call import _PREROLL_FRAMES

    track, _ = fake_mic_track()
    track.preload(numbered(100, start=1))
    with caplog.at_level("WARNING", logger="roark_device.call"):
        for f in numbered(live, start=1001):
            track.push(f)
    assert track.dropped == dropped
    warned = [r.getMessage() for r in caplog.records if "audio dropped" in r.getMessage()]
    if dropped:
        assert warned and f"more than {_PREROLL_FRAMES * 20} ms" in warned[0]
    else:
        assert not warned
    track.stop()


async def test_a_preroll_longer_than_the_bound_keeps_it_plus_a_second():
    from roark_device.call import _MIC_PRESTART_FRAMES

    track, _ = fake_mic_track()
    track.preload(numbered(500, start=1))
    for f in numbered(_MIC_PRESTART_FRAMES + 10, start=1001):
        track.push(f)
    assert len(track._queue) == 500 + _MIC_PRESTART_FRAMES and track.dropped == 10
    assert int(track._queue[0][0]) == 11  # the oldest went first
    track.stop()


async def test_after_the_first_frame_the_catch_up_bound_is_not_the_preroll_bound():
    from roark_device.call import _MIC_PRESTART_FRAMES, _PREROLL_FRAMES

    track, _ = fake_mic_track()
    track.preload(numbered(100, start=1))
    await track.recv()  # started: catching up on 99 owed frames
    assert track._catching_up
    for f in numbered(_PREROLL_FRAMES, start=1001):  # a stalled consumer
        track.push(f)
    # The catch-up's bound (the pre-roll plus a second), not the 10 s one.
    assert len(track._queue) == 100 + _MIC_PRESTART_FRAMES < _PREROLL_FRAMES
    track.stop()


async def test_a_consumer_too_slow_for_the_catch_up_gets_the_usual_cap_in_time():
    from roark_device.call import _CATCH_UP_BUDGET, MIC_BUFFER_FRAMES

    track, clock = fake_mic_track()
    track.preload([tone(0.02)] * 150)  # 3 s said while connecting
    for i in range(3000):
        clock.at(i * 0.02, lambda: track.push(tone(0.02)))
    clock.run_due()
    ended_at = None
    for n in range(1, 1200):
        await track.recv()
        await clock.sleep(0.016)  # 16 ms of work per frame: 4x cannot be kept up
        if ended_at is None and not track._catching_up:
            ended_at = n
    track.stop()
    assert ended_at is not None and ended_at <= _CATCH_UP_BUDGET * 151  # 150 owed + 1
    assert len(track._queue) <= 2 * MIC_BUFFER_FRAMES + 1  # the delay stays bounded
    assert track.dropped > 0


async def test_a_preload_after_the_track_started_is_caught_up_at_4x():
    track, clock = fake_mic_track()
    for i in range(400):
        clock.at(i * 0.02, lambda: track.push(tone(0.02)))
    clock.run_due()
    for _ in range(5):
        await track.recv()
    track.preload([tone(0.02)] * 40)
    when = []
    for _ in range(12):
        await track.recv()
        when.append(clock.now)
    track.stop()
    gaps = [b - a for a, b in itertools.pairwise(when)]
    assert all(g == pytest.approx(0.005) for g in gaps)  # behind by 40 frames: 4x


class _ScriptedAudio:
    """A microphone that hears a numbered frame each read; the speaker plays when told."""

    def __init__(self, *, fail_after: int | None = None) -> None:
        self.n = 0
        self.is_playing = False
        self.fail_after = fail_after

    def drain_input(self) -> None:
        pass

    async def read(self):
        await asyncio.sleep(0)
        self.n += 1
        if self.fail_after is not None and self.n > self.fail_after:
            raise OSError("the microphone went away")
        return np.full(320, self.n, dtype=np.int16)


async def until(predicate) -> None:
    for _ in range(10_000):
        if predicate():
            return
        await asyncio.sleep(0)
    raise AssertionError("timed out")


async def test_the_speech_buffer_keeps_the_newest_max_secs():
    from roark_device.call import SpeechBuffer

    audio = _ScriptedAudio()
    buffer = SpeechBuffer(audio, max_secs=1.0)  # 50 frames
    buffer.start()
    await until(lambda: audio.n >= 80)
    frames = await buffer.take()
    assert len(frames) == 50
    values = [int(f[0]) for f in frames]
    assert values == list(range(values[0], values[0] + 50)) and values[0] > 20


async def test_with_half_duplex_what_the_speaker_plays_is_kept_as_silence():
    from roark_device.call import SpeechBuffer

    audio = _ScriptedAudio()
    buffer = SpeechBuffer(audio, half_duplex=True)
    audio.is_playing = True
    buffer.start()
    await until(lambda: audio.n >= 5)
    audio.is_playing = False
    await until(lambda: audio.n >= 10)
    frames = await buffer.take()
    loud = [bool(np.abs(f).max()) for f in frames]
    assert not any(loud[:4]) and all(loud[-3:])


async def test_a_microphone_failing_while_connecting_does_not_raise_from_take(caplog):
    from roark_device.call import SpeechBuffer

    audio = _ScriptedAudio(fail_after=5)
    buffer = SpeechBuffer(audio)
    buffer.start()
    await until(lambda: audio.n > 5)
    await asyncio.sleep(0)
    frames = await buffer.take()
    assert len(frames) == 5
    assert "while the call connected failed" in caplog.text


def test_the_mic_track_constants_are_what_the_docs_say():
    from roark_device.call import _MIC_PRESTART_FRAMES

    assert _MIC_PRESTART_FRAMES == 50  # 1 s before the track sends


async def test_a_slow_first_frame_after_a_preroll_keeps_the_start_of_the_sentence():
    # The first recv a second after the pre-roll went in: 150 frames said while connecting,
    # then 50 live ones. None of the sentence's start may go.
    track, _ = fake_mic_track()
    track.preload(numbered(150, start=1))
    for f in numbered(50, start=1001):
        track.push(f)
    kept = [int(f[0]) for f in track._queue]
    assert kept == list(range(1, 151)) + list(range(1001, 1051))
    assert track.dropped == 0
    track.stop()


async def test_a_catch_up_raises_the_bound_and_trims_to_the_usual_cap_when_it_ends():
    from roark_device.call import _MIC_PRESTART_FRAMES, MIC_BUFFER_FRAMES

    track, clock = fake_mic_track()
    for _ in range(_MIC_PRESTART_FRAMES):  # a full second queued before the first frame
        track.push(tone(0.02))
    await track.recv()  # owed: a catch-up, and the bound raised at its start
    assert track._catching_up
    for _ in range(25):  # more than the 1 s pre-start bound, within the raised one
        track.push(tone(0.02))
    assert track.dropped == 0
    for i in range(1, 2000):  # live audio keeps coming meanwhile
        clock.at(i * 0.02, lambda: track.push(tone(0.02)))
    while track._catching_up:
        await track.recv()
        if track._catching_up:
            await clock.sleep(0.016)  # too slow for 4x: it ends out of budget, still behind
    # It ended and trimmed to the usual cap at once.
    assert len(track._queue) <= MIC_BUFFER_FRAMES + min(track._behind(), MIC_BUFFER_FRAMES)
    track.stop()


# --- the microphone's gate --------------------------------------------------------------------


def _speaking(mic_level: int = 5000) -> np.ndarray:
    return (np.sin(2 * np.pi * 300 * np.arange(320) / 16_000) * mic_level).astype(np.int16)


def test_the_gate_keeps_the_person_during_the_wake_tone_then_mutes_what_plays():
    from roark_device.call import MicGate

    audio = _ScriptedAudio()
    audio.is_playing = True
    gate = MicGate(audio, True, tone_secs=0.1)
    out = [gate(_speaking()) for _ in range(10)]
    assert all(np.abs(f).max() > 3000 for f in out[:5]) and not any(f.any() for f in out[5:])
    audio.is_playing = False
    assert np.array_equal(gate(_speaking()), _speaking())


def test_the_agents_voice_closes_the_gate_at_once_even_during_the_wake_tone():
    from roark_device.call import MicGate

    audio = _ScriptedAudio()
    audio.is_playing = True
    gate = MicGate(audio, True, tone_secs=1.0)
    gate.agent_audio(np.zeros(960, dtype=np.int16))  # its track is silent between utterances
    assert gate(_speaking()).any()
    gate.agent_audio(tone(0.02, 48_000))
    assert not gate(_speaking()).any()


def test_without_a_wake_tone_the_gate_mutes_whatever_plays():
    from roark_device.call import MicGate

    audio = _ScriptedAudio()
    audio.is_playing = True
    assert not MicGate(audio, True)(_speaking()).any()
    assert np.array_equal(MicGate(audio, False, tone_secs=1.0)(_speaking()), _speaking())


async def test_the_agent_speaking_during_the_wake_tone_is_muted_in_a_call():
    from roark_device.call import MicGate

    h = Harness(mic=tone(2.0))

    async def script():
        await asyncio.sleep(0.2)
        h.conn.agent_track.say(tone(0.5, 48_000))
        await asyncio.sleep(0.4)
        await h.message({"type": "ended", "reason": "completed"})

    await run_with(h, h.call(gate=MicGate(h.audio, True, tone_secs=5.0)), script)
    levels = [int(np.abs(f).max()) for f in h.mic.frames]
    assert max(levels[:5]) > 1000 and levels.count(0) >= 20


def test_trim_preroll_leads_into_the_audio_from_before_the_wake():
    from roark_device.call import trim_preroll

    quiet, loud = np.zeros(320, dtype=np.int16), _speaking()
    before = [loud] * 10  # the end of the wake word
    assert trim_preroll(before + [quiet] * 50, pre_wake=10) == []
    assert len(trim_preroll(before + [loud] * 5, pre_wake=10)) == 15
    assert len(trim_preroll([*before, *[quiet] * 4, loud], pre_wake=10)) == 11


def test_trim_preroll_does_not_take_what_is_left_of_the_wake_tone_for_speech():
    from roark_device.call import trim_preroll

    quiet, left = np.zeros(320, dtype=np.int16), _speaking(500)  # about -39 dBFS
    frames = [quiet] * 10 + [left] * 3 + [quiet] * 47
    tone_heard = {"pre_wake": 10, "tone_frames": 40, "tone_dbfs": -15.0}
    assert trim_preroll(frames, **tone_heard) == []
    assert len(trim_preroll([*frames, left], **tone_heard)) == 11  # after the tone it is speech
    assert trim_preroll([*frames[:20], _speaking(), *frames], **tone_heard)  # louder than that
