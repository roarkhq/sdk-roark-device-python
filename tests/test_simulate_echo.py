"""The simulator's echo path (the speaker heard by the microphone) and its device profiles."""

from __future__ import annotations

import asyncio
import json

import numpy as np
import pytest
from test_simulate import _scenario, tone

from roark_device.audio.base import SAMPLE_RATE, dbfs
from roark_device.audio.virtual import Clip, EchoPath, Timeline, VirtualAudio
from roark_device.config import DeviceConfig
from roark_device.errors import ConfigError
from roark_device.simulate import PROFILES, Expect, SimScenario, get_profile, run_simulation
from roark_device.simulate.scenario import load_scenario

AEC = "mele-n150-respeaker-xvf3800-aec"


async def heard_and_played(echo_path, *, input_rate=SAMPLE_RATE, mic=None, secs=0.6):
    """Plays a 0.2 s, 48 kHz tone; what the microphone heard and the speaker played."""
    audio = VirtualAudio(mic, input_rate=input_rate, echo_path=echo_path)
    await audio.start()
    try:
        audio.play(tone(0.2, 48_000), 48_000)
        await asyncio.sleep(secs)
    finally:
        await audio.stop()
    return audio.mic_pcm().astype(float), audio.speaker_pcm().astype(float)


def onset(pcm, rate):
    return np.flatnonzero(np.abs(pcm) > 0.3 * np.abs(pcm).max())[0] / rate


@pytest.mark.parametrize("input_rate", [16_000, 48_000])
@pytest.mark.parametrize(("level_db", "delay_ms"), [(-25.0, 60.0), (-6.0, 20.0), (-12.0, 133.0)])
async def test_the_microphone_hears_the_speaker_at_the_level_and_delay(
    input_rate, level_db, delay_ms
):
    mic, speaker = await heard_and_played(EchoPath(level_db, delay_ms), input_rate=input_rate)
    assert 20 * np.log10(np.abs(mic).max() / np.abs(speaker).max()) == pytest.approx(
        level_db, abs=0.5
    )
    # Within 3 ms: the resamplers' own filters are a part of it.
    assert onset(mic, input_rate) - onset(speaker, 48_000) == pytest.approx(
        delay_ms / 1000, abs=0.003
    )


async def test_without_an_echo_path_nothing_of_the_speaker_reaches_the_microphone():
    mic, speaker = await heard_and_played(None)
    assert speaker.any() and not mic.any()


async def test_the_echo_is_added_to_what_the_caller_says_and_clips():
    loud = Timeline([Clip(np.full(SAMPLE_RATE, 32_000, dtype=np.int16))])
    mic, _ = await heard_and_played(EchoPath(0.0, 20.0), mic=loud)
    assert mic.max() == 32_767  # clipped, not wrapped round
    assert mic.min() > 20_000


def test_a_delay_shorter_than_a_block_is_refused():
    with pytest.raises(ValueError, match="20 ms"):
        EchoPath(-25.0, 10.0)


# --- profiles -------------------------------------------------------------------------------------


def test_the_half_duplex_profiles_have_no_echo_and_only_the_aec_one_takes_barge_in():
    half = {"mele-n150-respeaker-xvf3800", "raspberry-pi-usb-mic"}
    assert set(PROFILES) == half | {AEC}
    for name in half:
        assert PROFILES[name].half_duplex and PROFILES[name].echo is None
        assert not PROFILES[name].barge_in
    aec = get_profile(AEC)
    assert aec.barge_in and aec.echo_cancellation == "on-chip"
    assert aec.echo is not None and aec.echo.level_db == -25.0
    with pytest.raises(ConfigError, match="one of mele-n150"):
        get_profile("toaster")


def test_a_profile_sets_the_hardware_on_the_config():
    config = get_profile("raspberry-pi-usb-mic").apply(DeviceConfig(half_duplex=False))
    assert (config.input_rate, config.output_rate, config.half_duplex) == (48_000, 48_000, True)
    config = get_profile(AEC).apply(DeviceConfig())
    # The chip cancels, so the SDK's own canceller (the [aec] extra) stays off.
    assert config.half_duplex is False and config.echo_cancellation is False


@pytest.mark.parametrize("profile", [None, "mele-n150-respeaker-xvf3800", "raspberry-pi-usb-mic"])
async def test_barge_in_is_refused_on_a_half_duplex_device(tmp_path, profile):
    scenario = SimScenario.of("cut-in", expect=Expect(wake=True), barge_in=True)
    with pytest.raises(ConfigError, match="half duplex"):
        await run_simulation(
            scenario, DeviceConfig(), tmp_path, offline=True, steps=[], profile=profile
        )


def test_barge_in_loads_from_a_file(tmp_path):
    path = tmp_path / "s.json"
    path.write_text(json.dumps({"timeline": [{"silence": 1}], "barge_in": True}))
    assert load_scenario(path).barge_in is True
    path.write_text(json.dumps({"timeline": [{"silence": 1}], "barge_in": "yes"}))
    with pytest.raises(ConfigError, match="barge_in"):
        load_scenario(path)


class NeverWakes:
    name = "never"

    def feed(self, frame):
        return False

    def reset(self):
        pass


@pytest.mark.parametrize("profile", sorted(PROFILES))
async def test_a_run_on_each_profile_says_what_it_simulated(tmp_path, profile):
    scenario = _scenario(tmp_path, tone(0.2), wake=False)
    outcome = await run_simulation(
        scenario,
        DeviceConfig(),
        tmp_path / "out",
        offline=True,
        wake_word=NeverWakes(),
        echo=lambda _: None,
        profile=profile,
    )
    assert outcome.passed
    device = outcome.summary["device"]
    assert device["profile"] == profile
    if profile == AEC:
        assert device == {
            "profile": AEC,
            "half_duplex": False,
            "echo_cancellation": "on-chip",
            "echo_path": {"level_db": -25.0, "delay_ms": 60.0},
            "mic_sensitivity_dbfs": 0.0,
        }
    else:
        assert device["half_duplex"] is True and device["echo_path"] is None


def test_the_residual_echo_of_a_normal_voice_stays_under_what_counts_as_the_caller():
    # An agent's voice plays at about -25 dBFS, so the chip leaves about -50: audible in
    # mic.wav, and under the -45 dBFS the SDK takes for the caller speaking.
    from roark_device.call import SPEECH_DBFS

    voice = tone(0.02, level=32_768 * 10 ** (-25 / 20) * np.sqrt(2))
    echo = get_profile(AEC).echo
    assert echo is not None
    assert -60 < dbfs(voice) + echo.level_db < SPEECH_DBFS
