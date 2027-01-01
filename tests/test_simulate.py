"""The virtual audio seam, the simulator's scenario format, and the offline wake loop."""

from __future__ import annotations

import asyncio
import itertools
import json
import shutil
import sys

import numpy as np
import pytest
from conftest import load_wav
from test_wakeword import LoudnessRuntime

from roark_device.audio.base import FRAME_SAMPLES, SAMPLE_RATE, is_audible
from roark_device.audio.virtual import (
    Clip,
    Gate,
    Silence,
    Timeline,
    VirtualAudio,
    last_audible_secs,
    read_wav,
    write_wav,
)
from roark_device.config import DeviceConfig, load_config
from roark_device.errors import ConfigError
from roark_device.simulate.runner import run_simulation
from roark_device.simulate.scenario import ClipStep, SilenceStep, WaitStep, load_scenario
from roark_device.wakeword.openwakeword import OpenWakeWordEngine


def tone(secs: float, rate: int = SAMPLE_RATE, level: float = 8000) -> np.ndarray:
    t = np.arange(int(secs * rate)) / rate
    return (np.sin(2 * np.pi * 440 * t) * level).astype(np.int16)


# --- the timeline -------------------------------------------------------------------------------


def test_timeline_plays_clips_and_silences_in_order_then_silence():
    clip = tone(0.04)
    timeline = Timeline([Silence(0.02), Clip(clip, "wake", "w")])
    first = timeline.read(FRAME_SAMPLES, 0.0)
    second = timeline.read(FRAME_SAMPLES, 0.02)
    third = timeline.read(FRAME_SAMPLES, 0.04)
    after = timeline.read(FRAME_SAMPLES, 0.06)
    assert not first.any()
    assert np.array_equal(np.concatenate((second, third)), clip)
    assert timeline.done and not after.any()
    assert [(s.kind, s.started_at, s.ended_at) for s in timeline.log] == [
        ("silence", 0.0, 0.02),
        ("wake", 0.02, 0.06),
    ]


def test_a_gate_holds_the_microphone_silent_until_ready():
    ready = False
    timeline = Timeline([Gate("edge", lambda: ready), Clip(tone(0.02), "audio")])
    assert not timeline.read(FRAME_SAMPLES, 0.0).any()
    assert not timeline.read(FRAME_SAMPLES, 0.02).any()
    ready = True
    assert timeline.read(FRAME_SAMPLES, 0.04).any()
    assert timeline.log[0].ended_at == 0.04


def test_a_gate_gives_up_after_its_timeout():
    timeline = Timeline([Gate("in_call", lambda: False, timeout_secs=0.04), Clip(tone(0.02))])
    for i in range(3):
        timeline.read(FRAME_SAMPLES, i * 0.02)
    assert timeline.log[0].timed_out
    assert timeline.read(FRAME_SAMPLES, 0.06).any() or timeline.done


def test_the_noise_bed_goes_under_everything():
    timeline = Timeline([Silence(0.02)], noise=tone(0.01, level=1000), noise_gain_db=-6)
    frame = timeline.read(FRAME_SAMPLES, 0.0)
    assert 400 < np.abs(frame).max() < 600


def test_last_audible_ignores_trailing_silence():
    pcm = np.concatenate((tone(0.5), np.zeros(SAMPLE_RATE // 2, dtype=np.int16)))
    assert last_audible_secs(pcm, SAMPLE_RATE) == pytest.approx(0.5, abs=0.021)


# --- the virtual devices -----------------------------------------------------------------------


async def test_virtual_audio_streams_the_mic_in_real_time_and_records_the_speaker():
    clip = tone(0.2)
    audio = VirtualAudio(Timeline([Clip(clip)]), output_rate=48_000)
    await audio.start()
    started = asyncio.get_running_loop().time()
    frames = [await audio.read() for _ in range(10)]
    elapsed = asyncio.get_running_loop().time() - started
    agent = tone(0.1, rate=24_000)
    audio.play(agent, 24_000)
    assert audio.is_playing
    await asyncio.sleep(0.3)
    await audio.stop()
    assert all(f.size == FRAME_SAMPLES and f.dtype == np.int16 for f in frames)
    assert np.array_equal(np.concatenate(frames), clip)
    assert elapsed >= 0.15  # paced, not as fast as possible
    speaker = audio.speaker_pcm()
    audible = [is_audible(speaker[i : i + 960]) for i in range(0, speaker.size - 959, 960)]
    assert 4 <= sum(audible) <= 6  # 100 ms at 48 kHz, in 20 ms blocks
    assert audio.plays[0].sample_rate == 24_000 and audio.plays[0].audible


async def test_virtual_audio_resamples_a_48k_microphone(tmp_path):
    clip = tone(0.2, rate=48_000)
    audio = VirtualAudio(Timeline([Clip(clip)], rate=48_000), input_rate=48_000)
    await audio.start()
    frames = [await audio.read() for _ in range(10)]
    await audio.stop()
    assert all(f.size == FRAME_SAMPLES for f in frames)
    assert np.concatenate(frames)[100:3000].any()
    files = audio.save(tmp_path)
    assert read_wav(files["mic"], 48_000).size >= clip.size


@pytest.mark.parametrize("input_rate", [16_000, 44_100, 48_000])
async def test_a_16k_timeline_keeps_its_pitch_and_length_on_any_microphone(input_rate):
    # A 48 kHz microphone used to play the 16 kHz timeline three times too fast.
    timeline = Timeline([Clip(tone(0.4))])
    audio = VirtualAudio(timeline, input_rate=input_rate)
    await audio.start()
    try:
        heard = np.concatenate([await audio.read() for _ in range(30)])
    finally:
        await audio.stop()
    audible = np.flatnonzero(np.abs(heard) > 1000)
    assert (audible[-1] - audible[0]) / SAMPLE_RATE == pytest.approx(0.4, abs=0.01)
    middle = heard[audible[0] + 800 : audible[0] + 4800].astype(float)
    peak_hz = np.abs(np.fft.rfft(middle)).argmax() * SAMPLE_RATE / middle.size
    assert peak_hz == pytest.approx(440, abs=5)
    assert timeline.log[0].ended_at == pytest.approx(0.4)
    assert audio.mic_pcm().size % (input_rate // 50) == 0


def test_virtual_is_an_audio_backend_in_the_config(tmp_path):
    path = tmp_path / "roark-device.toml"
    path.write_text('audio_backend = "virtual"\n')
    assert load_config(path).audio_backend == "virtual"
    path.write_text('audio_backend = "alsa"\n')
    with pytest.raises(ConfigError, match="audio_backend"):
        load_config(path)


def test_build_audio_makes_a_virtual_backend(tmp_path):
    from roark_device.cli import build_audio

    wav = tmp_path / "mic.wav"
    write_wav(wav, tone(0.1), SAMPLE_RATE)
    audio = build_audio(DeviceConfig(audio_backend="virtual", virtual_mic=str(wav)))
    assert isinstance(audio, VirtualAudio)


# --- scenarios --------------------------------------------------------------------------------


def test_a_json_scenario_loads(tmp_path):
    wav = tmp_path / "wake.wav"
    write_wav(wav, tone(0.1), SAMPLE_RATE)
    path = tmp_path / "s.json"
    path.write_text(
        json.dumps(
            {
                "name": "s",
                "timeline": [
                    {"wait": "edge", "timeout_secs": 5},
                    {"silence": 0.5},
                    {"wake": "wake.wav"},
                    {"utterance": {"say": "hello", "voice": "Samantha", "rate": 150}},
                ],
                "expect": {"wake": True, "session": False},
            }
        )
    )
    scenario = load_scenario(path)
    assert isinstance(scenario.timeline[0], WaitStep) and scenario.needs_edge
    assert isinstance(scenario.timeline[1], SilenceStep)
    wake = scenario.timeline[2]
    assert isinstance(wake, ClipStep) and wake.path == wav.resolve()
    utterance = scenario.timeline[3]
    assert isinstance(utterance, ClipStep) and utterance.say and utterance.say.rate == 150
    assert scenario.expect.wake is True and scenario.expect.agent_audio is None


@pytest.mark.parametrize(
    ("body", "match"),
    [
        ({"timeline": [{"silence": 1}], "expect": {"wakes": True}}, "unknown key"),
        ({"timeline": [{"wait": "forever"}]}, "wait is one of"),
        ({"timeline": [{"silence": 1, "wake": "x.wav"}]}, "exactly one"),
        ({"timeline": []}, "timeline"),
    ],
)
def test_a_bad_scenario_is_refused(tmp_path, body, match):
    path = tmp_path / "bad.json"
    path.write_text(json.dumps(body))
    with pytest.raises(ConfigError, match=match):
        load_scenario(path)


def test_the_shipped_scenarios_load():
    pytest.importorskip("yaml")
    from pathlib import Path

    for path in (Path(__file__).parent.parent / "sim" / "scenarios").glob("*.yaml"):
        assert load_scenario(path).timeline


# --- the offline wake loop ---------------------------------------------------------------------


def _scenario(tmp_path, wake_pcm, *, wake: bool):
    wav = tmp_path / "clip.wav"
    write_wav(wav, wake_pcm, SAMPLE_RATE)
    path = tmp_path / "s.json"
    kind = "wake" if wake else "audio"
    path.write_text(
        json.dumps(
            {
                "name": "offline",
                "timeline": [{"silence": 0.5}, {kind: "clip.wav"}, {"silence": 0.5}],
                "expect": {"wake": wake, "session": wake},
                "timeout_secs": 20,
            }
        )
    )
    return load_scenario(path)


async def test_offline_the_run_loop_wakes_on_the_wake_clip(tmp_path):
    engine = OpenWakeWordEngine("hey_jarvis", runtime=LoudnessRuntime())
    scenario = _scenario(tmp_path, load_wav("wake_fixture.wav"), wake=True)
    outcome = await run_simulation(
        scenario,
        DeviceConfig(),
        tmp_path / "out",
        offline=True,
        wake_word=engine,
        echo=lambda _: None,
    )
    s = outcome.summary
    assert outcome.passed, s
    assert s["checks"]["wake"]["actual"] is True
    assert s["checks"]["session"]["skipped"] == "offline"
    assert s["timings_secs"]["wake_detected"] > 0.5
    assert [st["state"] for st in s["states"]][:2] == ["idle", "connecting"]
    assert (tmp_path / "out" / "summary.json").exists()
    assert (tmp_path / "out" / "mic.wav").exists() and (tmp_path / "out" / "speaker.wav").exists()


async def test_offline_quiet_audio_does_not_wake(tmp_path):
    engine = OpenWakeWordEngine("hey_jarvis", runtime=LoudnessRuntime())
    quiet = np.zeros(SAMPLE_RATE, dtype=np.int16)
    scenario = _scenario(tmp_path, quiet, wake=False)
    outcome = await run_simulation(
        scenario,
        DeviceConfig(),
        tmp_path / "out",
        offline=True,
        wake_word=engine,
        echo=lambda _: None,
    )
    assert outcome.passed, outcome.summary
    assert outcome.summary["checks"]["wake"]["actual"] is False
    assert outcome.summary["states"][-1]["state"] == "stopped"


@pytest.mark.skipif(sys.platform != "darwin" or shutil.which("say") is None, reason="macOS say")
def test_the_real_model_fires_on_a_say_fixture_and_not_on_another_phrase(tmp_path):
    pytest.importorskip("pymicro_wakeword")
    from roark_device.simulate.fixtures import score_clip
    from roark_device.simulate.scenario import SayAudio
    from roark_device.wakeword.microwakeword import MicroWakeWordEngine

    engine = MicroWakeWordEngine("hey_jarvis")
    wake = read_wav(SayAudio("Hey Jarvis", "Samantha", 140).render(tmp_path))
    other = read_wav(SayAudio("What is the weather like today", "Samantha", 140).render(tmp_path))
    assert score_clip(engine, wake)[1]
    assert not score_clip(engine, other)[1]


# --- streams, the speaker tap, programmatic runs -----------------------------------------------


class QueueSource:
    """A StreamSource fed from the test: queued chunks, then done once closed and drained."""

    def __init__(self) -> None:
        self.chunks: list[np.ndarray] = []
        self.closed = False
        self.reads: list[tuple[int, float]] = []

    def push(self, pcm: np.ndarray) -> None:
        self.chunks.append(pcm)

    def read(self, samples: int, now: float) -> np.ndarray:
        self.reads.append((samples, now))
        out = np.zeros(samples, dtype=np.int16)
        filled = 0
        while self.chunks and filled < samples:
            chunk = self.chunks[0]
            take = min(samples - filled, chunk.size)
            out[filled : filled + take] = chunk[:take]
            filled += take
            if take == chunk.size:
                self.chunks.pop(0)
            else:
                self.chunks[0] = chunk[take:]
        return out

    @property
    def done(self) -> bool:
        return self.closed and not self.chunks


def test_a_stream_zero_fills_until_audio_comes_and_ends_when_done():
    from roark_device.audio.virtual import Stream

    source = QueueSource()
    after = tone(0.02)
    timeline = Timeline([Silence(0.02), Stream(source, name="persona"), Clip(after, "audio", "a")])
    assert not timeline.read(FRAME_SAMPLES, 0.0).any()  # the silence
    assert not timeline.read(FRAME_SAMPLES, 0.02).any()  # the stream, nothing queued
    assert not timeline.done and timeline.log[-1].kind == "stream"
    spoken = tone(0.02)
    source.push(spoken)
    assert np.array_equal(timeline.read(FRAME_SAMPLES, 0.04), spoken)
    assert not timeline.read(FRAME_SAMPLES, 0.06).any()  # drained, not done: zeros
    source.closed = True
    assert np.array_equal(timeline.read(FRAME_SAMPLES, 0.08), after)  # next step at once
    assert timeline.done
    stream = timeline.log[1]
    assert (stream.kind, stream.name, stream.started_at, stream.ended_at) == (
        "stream",
        "persona",
        0.02,
        0.08,
    )
    assert stream.last_audible_at == pytest.approx(0.06)
    assert source.reads[0] == (FRAME_SAMPLES, 0.02)


def test_a_stream_short_or_long_read_is_padded_or_cut():
    from roark_device.audio.virtual import Stream

    class Odd:
        done = False

        def __init__(self, size: int) -> None:
            self.size = size

        def read(self, samples: int, now: float) -> np.ndarray:
            return np.full(self.size, 1000, dtype=np.int16)

    short = Timeline([Stream(Odd(100))]).read(FRAME_SAMPLES, 0.0)
    assert short[:100].all() and not short[100:].any()
    long = Timeline([Stream(Odd(1000))]).read(FRAME_SAMPLES, 0.0)
    assert long.size == FRAME_SAMPLES and long.all()


async def test_speaker_sink_gets_every_block_and_its_errors_are_swallowed(caplog):
    blocks: list[tuple[int, int, float]] = []
    calls = 0

    def sink(pcm: np.ndarray, rate: int, now: float) -> None:
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("sink broke")
        blocks.append((pcm.size, rate, now))
        assert pcm.dtype == np.int16

    audio = VirtualAudio(Timeline([]), output_rate=48_000, speaker_sink=sink)
    await audio.start()
    audio.play(tone(0.1, rate=48_000), 48_000)
    for _ in range(10):
        await audio.read()
    await audio.stop()
    assert calls >= 9
    assert all(size == 960 and rate == 48_000 for size, rate, _ in blocks)  # silence included
    times = [now for _, _, now in blocks]
    assert times[0] == 0.0
    steps = [round(b - a, 3) for a, b in itertools.pairwise(times)]
    assert set(steps) <= {0.02, 0.04}  # every 20 ms; 0.04 where the failing call was dropped
    assert "speaker_sink failed" in caplog.text
    # The capture is unaffected by the sink.
    assert audio.speaker_pcm().size == calls * 960


async def test_run_simulation_with_steps_replaces_the_timeline(tmp_path):
    from roark_device.audio.virtual import Stream
    from roark_device.simulate import Expect, SimScenario

    source = QueueSource()
    source.push(load_wav("wake_fixture.wav"))
    source.closed = True
    sunk: list[float] = []
    scenario = SimScenario.of(
        "programmatic", expect=Expect(wake=True), timeout_secs=20, wake_word="hey_jarvis"
    )
    assert scenario.path is None and scenario.timeline == []
    engine = OpenWakeWordEngine("hey_jarvis", runtime=LoudnessRuntime())
    outcome = await run_simulation(
        scenario,
        DeviceConfig(),
        tmp_path / "out",
        offline=True,
        wake_word=engine,
        echo=lambda _: None,
        steps=[Silence(0.3), Stream(source, name="persona")],
        speaker_sink=lambda pcm, rate, now: sunk.append(now),
    )
    s = outcome.summary
    assert outcome.passed, s
    assert s["scenario"] == "programmatic" and s["scenario_file"] is None
    assert [next(iter(step)) for step in s["timeline"]] == ["silence", "stream"]
    assert s["timeline"][1]["stream"] == "persona"
    assert s["timings_secs"]["wake_detected"] > 0.3
    assert sunk and sunk[0] == 0.0


def test_named_waits_in_steps_are_bound_and_the_callers_steps_left_alone():
    from roark_device.audio.virtual import Wait
    from roark_device.simulate import SimScenario
    from roark_device.simulate.runner import timeline_of

    asked: list[tuple[int, str]] = []
    ready = {"edge": False}

    def waiter(i: int, until: str):
        asked.append((i, until))
        return lambda: ready[until]

    wait = Wait("edge", timeout_secs=30)
    gate = Gate("edge", ready=None)
    assert (wait.name, wait.ready, wait.timeout_secs) == ("edge", None, 30)
    timeline, described = timeline_of(
        [wait, Clip(tone(0.02)), gate], SimScenario.of("x"), waiter=waiter
    )
    assert asked == [(0, "edge"), (2, "edge")]
    assert wait.ready is None and gate.ready is None  # bound copies, not the caller's steps
    assert described[0] == {"wait": "edge"} and described[2] == {"wait": "edge"}
    assert not timeline.read(FRAME_SAMPLES, 0.0).any()  # held by the bound edge wait
    ready["edge"] = True
    assert timeline.read(FRAME_SAMPLES, 0.02).any()
    timeline.read(FRAME_SAMPLES, 0.04)
    assert timeline.done and not timeline.log[0].timed_out


def test_an_unknown_named_wait_is_refused():
    from roark_device.audio.virtual import Wait
    from roark_device.simulate import SimScenario
    from roark_device.simulate.runner import timeline_of

    with pytest.raises(ConfigError, match="a wait is one of"):
        timeline_of([Wait("forever")], SimScenario.of("x"), waiter=lambda i, u: lambda: True)


def test_an_unbound_named_wait_holds_until_its_timeout():
    from roark_device.audio.virtual import Wait

    timeline = Timeline([Wait("edge", timeout_secs=0.04), Clip(tone(0.02))])
    for i in range(3):
        timeline.read(FRAME_SAMPLES, i * 0.02)
    assert timeline.log[0].timed_out


async def test_run_simulation_binds_the_bridges_planned_steps(tmp_path):
    """The bridge's planned steps; offline, the edge wait opens at once."""
    from roark_device.audio.virtual import Stream, Wait
    from roark_device.simulate import Expect, SimScenario

    source = QueueSource()
    source.push(tone(0.2))
    source.closed = True
    engine = OpenWakeWordEngine("hey_jarvis", runtime=LoudnessRuntime())
    outcome = await run_simulation(
        SimScenario.of("bridge", expect=Expect(wake=True), timeout_secs=20),
        DeviceConfig(),
        tmp_path / "out",
        offline=True,
        wake_word=engine,
        echo=lambda _: None,
        steps=[
            Wait("edge", timeout_secs=5),
            Silence(0.3),
            Clip(load_wav("wake_fixture.wav"), kind="wake", name="wake recording"),
            Silence(0.15),
            Stream(source, name="persona"),
        ],
    )
    s = outcome.summary
    assert outcome.passed, s
    assert s["timeline"][0]["wait"] == "edge" and "timed_out" not in s["timeline"][0]
    assert s["timeline"][0]["ended_at"] == 0.0
    assert s["timeline"][2]["wake"] == "wake recording"


def test_fixture_phrase_is_what_the_wake_clips_say(tmp_path, monkeypatch):
    from roark_device.simulate import fixtures

    def render(self, cache):
        return cache / f"{self.text}-{self.voice}-{self.rate}.wav"

    monkeypatch.setattr(fixtures.SayAudio, "render", render)
    clips = fixtures.make_fixtures(tmp_path, "Hey Roark")
    wakes = [label for _, positive, label in clips if positive]
    assert len(wakes) == len(fixtures.VOICES) * len(fixtures.RATES)
    assert all(label.startswith("'Hey Roark'") for label in wakes)
    assert sum(not positive for _, positive, _ in clips) == len(fixtures.NEGATIVE_PHRASES)
