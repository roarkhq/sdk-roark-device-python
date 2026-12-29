"""The virtual audio seam, the simulator's scenario format, and the offline wake loop."""

from __future__ import annotations

import asyncio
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
from roark_device.wakeword import models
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


_HAVE_MODELS = all(
    (models.model_dir() / n).exists()
    for n in (*models.FEATURE_MODELS, models.WAKE_WORDS[models.DEFAULT_WAKE_WORD])
)


@pytest.mark.skipif(sys.platform != "darwin" or shutil.which("say") is None, reason="macOS say")
@pytest.mark.skipif(not _HAVE_MODELS, reason="openWakeWord models not downloaded")
def test_the_real_model_fires_on_a_say_fixture_and_not_on_another_phrase(tmp_path):
    pytest.importorskip("onnxruntime")
    from roark_device.simulate.fixtures import score_clip
    from roark_device.simulate.scenario import SayAudio

    engine = OpenWakeWordEngine("hey_jarvis", download=False)
    wake = read_wav(SayAudio("Hey Jarvis", "Samantha", 140).render(tmp_path))
    other = read_wav(SayAudio("What is the weather like today", "Samantha", 140).render(tmp_path))
    assert score_clip(engine, wake)[1]
    assert not score_clip(engine, other)[1]
