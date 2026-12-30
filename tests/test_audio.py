from __future__ import annotations

from fractions import Fraction

import av
import numpy as np
import pytest

from roark_device.audio import earcon
from roark_device.audio.base import FRAME_SAMPLES, AudioIO, dbfs, rms
from roark_device.audio.memory import MemoryAudio
from roark_device.audio.resample import Resampler, frame_to_mono


def sine(freq: float, secs: float, rate: int) -> np.ndarray:
    t = np.arange(int(secs * rate)) / rate
    return (np.sin(2 * np.pi * freq * t) * 10_000).astype(np.int16)


def dominant_freq(pcm: np.ndarray, rate: int) -> float:
    spectrum = np.abs(np.fft.rfft(pcm.astype(np.float64)))
    return float(np.fft.rfftfreq(pcm.size, 1 / rate)[np.argmax(spectrum)])


@pytest.mark.parametrize(("src", "dst"), [(48_000, 16_000), (16_000, 48_000), (44_100, 16_000)])
def test_streaming_resample_keeps_length_and_pitch(src, dst):
    resampler = Resampler(src, dst)
    signal = sine(440, 1.0, src)
    chunk = src // 50  # 20 ms
    out = np.concatenate([resampler(signal[i : i + chunk]) for i in range(0, signal.size, chunk)])
    assert out.size == pytest.approx(dst, abs=dst * 0.03)
    assert dominant_freq(out, dst) == pytest.approx(440, abs=5)


def test_same_rate_is_a_pass_through():
    pcm = sine(440, 0.02, 16_000)
    assert Resampler(16_000, 16_000)(pcm) is pcm


def test_aiortc_stereo_frames_become_mono():
    mono = sine(300, 0.02, 48_000)
    stereo = np.repeat(mono, 2).reshape(1, -1)
    frame = av.AudioFrame.from_ndarray(stereo, format="s16", layout="stereo")
    frame.sample_rate = 48_000
    frame.time_base = Fraction(1, 48_000)
    pcm, rate = frame_to_mono(frame)
    assert rate == 48_000
    assert np.array_equal(pcm, mono)


def test_levels():
    assert rms(np.zeros(320, dtype=np.int16)) == 0
    assert dbfs(np.zeros(320, dtype=np.int16)) == -96.0
    full = np.full(320, 32767, dtype=np.int16)
    assert dbfs(full) == pytest.approx(0.0, abs=0.01)


def test_earcons_are_short_and_distinct():
    for make in (earcon.wake, earcon.end, earcon.error):
        tone = make()
        assert tone.dtype == np.int16
        assert 0.1 < tone.size / earcon.EARCON_RATE < 0.5
        assert int(np.abs(tone).max()) <= 32767 * 0.31
    assert not np.array_equal(earcon.wake(), earcon.end())


async def test_memory_audio_is_an_audio_io():
    audio = MemoryAudio(sine(440, 0.05, 16_000))
    assert isinstance(audio, AudioIO)
    await audio.start()
    frames = [await audio.read() for _ in range(4)]
    assert all(f.size == FRAME_SAMPLES for f in frames)
    assert audio.exhausted
    assert not frames[3].any()  # silence after the script runs out
    assert not audio.is_playing
    audio.play(sine(440, 0.5, 48_000), 48_000)
    assert audio.is_playing
    assert audio.played[0].size == pytest.approx(8_000, abs=200)
    audio.clear_playback()
    assert not audio.is_playing


def test_sounddevice_audio_imports_without_portaudio():
    # The module must import on a machine without libportaudio2 (CI); only start() needs it.
    from roark_device.audio.sounddevice_io import SoundDeviceAudio

    audio = SoundDeviceAudio(input_device="USB", output_device=1)
    assert isinstance(audio, AudioIO)
    assert not audio.is_playing


async def test_memory_audio_is_not_playing_through_silence():
    audio = MemoryAudio()
    audio.play(np.zeros(1600, dtype=np.int16), 16_000)  # 100 ms of the agent's silence
    assert not audio.is_playing
    loud = (np.sin(np.arange(1600) / 3) * 8000).astype(np.int16)
    audio.play(loud, 16_000)
    assert audio.is_playing


def test_sounddevice_audio_counts_only_audible_playback():
    from roark_device.audio.sounddevice_io import SoundDeviceAudio

    audio = SoundDeviceAudio(output_rate=16_000, echo_tail_secs=0.0)
    audio.play(np.zeros(320, dtype=np.int16), 16_000)
    assert not audio.is_playing  # silence queued is not the agent speaking
    loud = (np.sin(np.arange(320) / 3) * 8000).astype(np.int16)
    audio.play(loud, 16_000)
    audio.play(np.zeros(640, dtype=np.int16), 16_000)
    assert audio.is_playing
    out = bytearray(640)  # one 20 ms block of the output stream
    audio._on_output(out, 320, None, None)  # the leading silence
    assert audio.is_playing
    audio._on_output(out, 320, None, None)  # the speech
    assert not audio.is_playing  # only silence left in the buffer
    audio.play(loud, 16_000)
    audio.clear_playback()
    assert not audio.is_playing


def _through(filter_: earcon.WakeToneFilter, pcm: np.ndarray) -> np.ndarray:
    return np.concatenate([filter_(pcm[i : i + 320]) for i in range(0, pcm.size - 319, 320)])


@pytest.mark.parametrize("delay", [0, 70, 160, 250])  # where in a frame the tone starts
@pytest.mark.parametrize("drive", [0.0, 3.0])  # a clean speaker, and one that distorts
def test_the_wake_tone_filter_takes_out_at_least_what_it_promises(delay, drive):
    heard = earcon.wake().astype(np.float64)
    if drive:
        x = heard / 32768 * drive
        heard = np.tanh(x + 0.1 * x**2) / drive * 32768
    pcm = np.concatenate((np.zeros(320 + delay), heard, np.zeros(3200))).astype(np.int16)
    left = _through(earcon.WakeToneFilter(), pcm)
    removed = pcm[: left.size] - left
    loudest = [max(dbfs(x[i : i + 320]) for i in range(0, x.size, 320)) for x in (removed, left)]
    assert loudest[0] - loudest[1] >= earcon.WAKE_TONE_CUT_DB


@pytest.mark.parametrize("freq", [150, 300, 450, 2400, 3500, 6000])
def test_the_wake_tone_filter_leaves_the_rest_of_the_voice(freq):
    pcm = (np.sin(2 * np.pi * freq * np.arange(16_000) / 16_000) * 8000).astype(np.int16)
    left = _through(earcon.WakeToneFilter(), pcm)
    assert dbfs(left[3200:]) == pytest.approx(dbfs(pcm), abs=3.0)
