"""Rooms in the simulator: impulse responses per source, levels in dB SPL, the presets."""

from __future__ import annotations

import json

import numpy as np
import pytest
from test_simulate import tone
from test_simulate_echo import NeverWakes, heard_and_played

from roark_device.audio.base import FRAME_SAMPLES, SAMPLE_RATE
from roark_device.audio.rooms import (
    CALLER_DISTANCES,
    ROOMS,
    Reverb,
    level_gain_db,
    room_impulse_response,
    speech_dbfs,
    unit_energy,
)
from roark_device.audio.virtual import Clip, EchoPath, Gate, Silence, Stream, Timeline, read_wav
from roark_device.config import DeviceConfig
from roark_device.errors import ConfigError
from roark_device.simulate import Expect, SimScenario, run_simulation
from roark_device.simulate.runner import timeline_of
from roark_device.simulate.scenario import load_scenario

RNG = np.random.default_rng(7)
IR = (RNG.standard_normal(1500) * np.exp(-np.arange(1500) / 300) * 0.2).astype(np.float32)


def noise(samples: int, level: float = 2000) -> np.ndarray:
    return (RNG.standard_normal(samples) * level).clip(-32000, 32000).astype(np.int16)


def play(timeline: Timeline, blocks: int, block: int = FRAME_SAMPLES) -> np.ndarray:
    return np.concatenate([timeline.read(block, i * block / SAMPLE_RATE) for i in range(blocks)])


class Live:
    def __init__(self, pcm):
        self.pcm, self.at = pcm, 0

    def read(self, samples, now):
        out = self.pcm[self.at : self.at + samples]
        self.at += samples
        return out

    @property
    def done(self):
        return self.at >= self.pcm.size


# --- an impulse response on a source ----------------------------------------------------------


@pytest.mark.parametrize("block", [320, 441])
@pytest.mark.parametrize("live", [False, True])
def test_a_source_goes_through_its_response_block_by_block_as_in_one_go(live, block):
    dry = noise(block * 7)
    step = Stream(Live(dry), impulse_response=IR) if live else Clip(dry, impulse_response=IR)
    heard = play(Timeline([step]), 20, block)
    expected = np.convolve(dry.astype(float), IR.astype(float))
    assert np.abs(heard[: expected.size] - expected).max() < 2
    assert not heard[expected.size + 1 :].any()


def test_the_room_rings_on_under_the_next_step_and_the_times_are_the_dry_ones():
    dry = tone(0.1)
    wet = Timeline([Silence(0.02), Clip(dry, "wake", impulse_response=IR), Gate("edge")])
    plain = Timeline([Silence(0.02), Clip(dry, "wake"), Gate("edge")])
    heard, as_recorded = play(wet, 12), play(plain, 12)
    end = round(0.12 * SAMPLE_RATE)
    assert heard[end : end + 500].any() and not as_recorded[end:].any()
    assert wet.log == plain.log


def test_a_step_without_a_room_or_a_level_plays_its_own_samples():
    dry = noise(3200, 9000)
    heard = play(Timeline([Clip(dry)], mic_sensitivity_dbfs=-10.0), 10)
    assert np.array_equal(heard, dry)


def test_the_noise_bed_in_a_room_keeps_its_level_and_its_loop():
    bed = noise(8000)
    heard = play(Timeline([], noise=bed, noise_impulse_response=IR), 50)
    assert speech_dbfs(heard) == pytest.approx(speech_dbfs(bed), abs=1.0)
    assert np.abs(heard[:8000].astype(int) - heard[8000:16000]).max() <= 1


async def test_the_echo_path_in_a_room_keeps_its_level_and_rings():
    h = room_impulse_response("kitchen", "speaker")
    dry, _ = await heard_and_played(EchoPath(-10.0))
    wet, _ = await heard_and_played(EchoPath(-10.0, impulse_response=h))
    assert np.flatnonzero(np.abs(wet) > 1).max() > np.flatnonzero(np.abs(dry) > 1).max() + 800
    assert 10 * np.log10(np.sum(wet**2) / np.sum(dry**2)) == pytest.approx(0, abs=3)


def test_an_empty_reverb_is_silent():
    reverb = Reverb()
    reverb.add(0, np.zeros(320, dtype=np.float32), IR)
    assert reverb.take(320) is None


# --- levels ---------------------------------------------------------------------------------------


@pytest.mark.parametrize("recorded", [300, 8000])
@pytest.mark.parametrize(("sensitivity", "level"), [(0.0, 65.0), (-10.0, 65.0), (-26.0, 80.0)])
def test_a_level_in_db_spl_comes_out_through_the_microphones_sensitivity(
    recorded, sensitivity, level
):
    clip = Clip(tone(0.2, level=recorded), level_db_spl=level)
    heard = play(Timeline([clip], mic_sensitivity_dbfs=sensitivity), 10)
    assert speech_dbfs(heard) == pytest.approx(level - 94 + sensitivity, abs=0.3)


def test_a_streams_level_is_set_from_the_level_it_says_it_has():
    voice = tone(0.2, level=3000)
    step = Stream(Live(voice), level_db_spl=65.0, source_dbfs=speech_dbfs(voice))
    heard = play(Timeline([step], mic_sensitivity_dbfs=0.0), 10)
    assert speech_dbfs(heard) == pytest.approx(-29, abs=0.3)


def test_a_level_needs_a_microphone_and_silence_has_none():
    with pytest.raises(ValueError, match="level_db_spl"):
        Timeline([Clip(tone(0.1), level_db_spl=65.0)])
    silent = Clip(np.zeros(640, dtype=np.int16), level_db_spl=65.0)
    assert not play(Timeline([silent], mic_sensitivity_dbfs=0.0), 3).any()


def test_speech_level_leaves_the_pauses_out():
    voice = tone(0.5)
    padded = np.concatenate((np.zeros(SAMPLE_RATE, dtype=np.int16), voice))
    assert speech_dbfs(padded) == pytest.approx(speech_dbfs(voice), abs=0.1)
    assert speech_dbfs(np.zeros(0, dtype=np.int16)) == -96.0
    assert level_gain_db(94.0, -20.0, -26.0) == -6.0


# --- the shipped rooms ----------------------------------------------------------------------------


@pytest.mark.parametrize("room", ROOMS)
def test_each_room_has_a_near_and_a_far_caller_and_the_speaker(room):
    near, far, speaker = (
        room_impulse_response(room, s) for s in ("near", "across-room", "speaker")
    )
    # Further off: later, and quieter.
    assert np.flatnonzero(near)[0] < np.flatnonzero(np.abs(far) > 0.05)[0]
    assert np.sum(near**2) > np.sum(far**2)
    assert np.sum(speaker**2) > 5 * np.sum(near**2)
    assert all(h.dtype == np.float32 and np.isfinite(h).all() for h in (near, far, speaker))
    assert np.sum(unit_energy(near) ** 2) == pytest.approx(1, abs=1e-3)
    with pytest.raises(ValueError):
        near[0] = 1.0  # shared: nobody may change it


def test_an_unknown_room_is_refused(tmp_path):
    with pytest.raises(ValueError, match="small-bedroom"):
        room_impulse_response("cellar", "near")
    with pytest.raises(ConfigError, match="room is one of"):
        SimScenario.of("s", room="cellar")
    with pytest.raises(ConfigError, match="caller_distance is one of"):
        SimScenario.of("s", room="kitchen", caller_distance="next door")
    with pytest.raises(ConfigError, match="needs a room"):
        SimScenario.of("s", caller_distance="near")
    path = tmp_path / "s.json"
    path.write_text(json.dumps({"timeline": [{"silence": 1}], "room": "kitchen"}))
    assert load_scenario(path).room == "kitchen"


@pytest.mark.parametrize("distance", [None, *CALLER_DISTANCES])
def test_a_scenarios_room_goes_on_every_source_but_what_a_step_sets_stays(distance):
    scenario = SimScenario.of("s", room="living-room", caller_distance=distance)
    steps = [Clip(tone(0.1)), Stream(Live(tone(0.1)), impulse_response=IR, level_db_spl=50.0)]
    timeline, _ = timeline_of(steps, scenario)
    clip, stream = timeline.steps
    assert isinstance(clip, Clip) and isinstance(stream, Stream)
    assert clip.impulse_response is room_impulse_response("living-room", distance or "near")
    assert clip.level_db_spl == 65.0
    assert stream.impulse_response is IR and stream.level_db_spl == 50.0
    assert steps[0].impulse_response is None  # the caller's own steps are left alone


@pytest.mark.parametrize(
    "profile", ["raspberry-pi-usb-mic", "mele-n150-respeaker-xvf3800-aec", None]
)
async def test_a_run_in_a_room_says_so_and_its_microphone_hears_it(tmp_path, profile):
    scenario = SimScenario.of(
        "room", expect=Expect(wake=False), room="kitchen", caller_distance="across-room"
    )
    outcome = await run_simulation(
        scenario,
        DeviceConfig(),
        tmp_path,
        offline=True,
        wake_word=NeverWakes(),
        echo=lambda _: None,
        steps=[Clip(tone(0.2))],
        profile=profile,
    )
    assert outcome.passed
    assert outcome.summary["room"] == {"name": "kitchen", "caller_distance": "across-room"}
    # 65 dB SPL at 1 m, through the kitchen: near -29 dBFS with 0 dBFS at 94 dB SPL.
    sensitivity = outcome.summary["device"]["mic_sensitivity_dbfs"]
    heard = speech_dbfs(read_wav(tmp_path / "mic.wav"))
    assert heard == pytest.approx(-29 + sensitivity, abs=8)
