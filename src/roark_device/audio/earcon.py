"""Short tones that tell the person what the device is doing. Generated, so no audio files ship."""

from __future__ import annotations

import functools

import numpy as np

from roark_device.audio.base import SAMPLE_RATE, Pcm

EARCON_RATE = 16_000
WAKE_NOTES = (660.0, 990.0)
# WakeToneFilter: how wide it cuts at each note and harmonic, and how long its response is.
_NOTCH_HZ = 250.0
# What the filter leaves of the tone (its starts and stops) is at least this far below the
# tone it took out, measured with and without a room's echo and a small speaker's distortion.
WAKE_TONE_CUT_DB = 20.0
_FILTER_TAPS = 512


def _tone(freq: float, secs: float, volume: float, rate: int) -> Pcm:
    t = np.arange(int(secs * rate)) / rate
    wave = np.sin(2 * np.pi * freq * t)
    # 8 ms fades, so the tone starts and stops without a click.
    fade = min(int(0.008 * rate), wave.size // 2)
    if fade:
        ramp = np.linspace(0.0, 1.0, fade)
        wave[:fade] *= ramp
        wave[-fade:] *= ramp[::-1]
    return np.asarray(wave * volume * 32767, dtype=np.int16)


def _chain(*parts: tuple[float, float], volume: float, rate: int) -> Pcm:
    gap = np.zeros(int(0.03 * rate), dtype=np.int16)
    out: list[Pcm] = []
    for freq, secs in parts:
        out.extend([_tone(freq, secs, volume, rate), gap])
    return np.concatenate(out)


def wake(volume: float = 0.3, rate: int = EARCON_RATE) -> Pcm:
    """Rising: heard you, connecting."""
    low, high = WAKE_NOTES
    return _chain((low, 0.08), (high, 0.12), volume=volume, rate=rate)


def end(volume: float = 0.3, rate: int = EARCON_RATE) -> Pcm:
    """Falling: the call is over, back to listening for the wake word."""
    return _chain((880.0, 0.08), (587.0, 0.12), volume=volume, rate=rate)


def error(volume: float = 0.3, rate: int = EARCON_RATE) -> Pcm:
    """Low double buzz: could not start the call."""
    return _chain((220.0, 0.12), (220.0, 0.12), volume=volume, rate=rate)


@functools.lru_cache(maxsize=1)
def _wake_notches() -> np.ndarray[tuple[int], np.dtype[np.float64]]:
    """The impulse response of a notch at each wake note and its 2nd and 3rd harmonics.

    A small speaker distorts: with only the two notes cut, their harmonics still sound like
    a beep. Each notch is the usual second-order one, 3 dB down at its edges.
    """
    size = 2 * _FILTER_TAPS
    z = np.exp(-2j * np.pi * np.arange(size // 2 + 1) / size)  # one sample's delay
    gain = 1 / (1 + np.tan(np.pi * _NOTCH_HZ / SAMPLE_RATE))
    response = np.ones(z.size, dtype=np.complex128)
    for freq in sorted({note * n for note in WAKE_NOTES for n in (1, 2, 3)}):
        turn = 2 * np.cos(2 * np.pi * freq / SAMPLE_RATE)
        response *= gain * (1 - turn * z + z**2)
        response /= 1 - gain * turn * z + (2 * gain - 1) * z**2
    return np.asarray(np.fft.irfft(response, size)[:_FILTER_TAPS], dtype=np.float64)


class WakeToneFilter:
    """Takes the wake tone out of 16 kHz microphone audio and leaves the speech around it.

    It cuts the tone's notes rather than subtracting the tone, so it does not need to know
    when the tone reaches the microphone, how loud, or what the room adds.
    """

    def __init__(self) -> None:
        self._past = np.zeros(_FILTER_TAPS - 1, dtype=np.float64)

    def __call__(self, frame: Pcm) -> Pcm:
        audio = np.concatenate((self._past, frame))
        self._past = audio[-self._past.size :]
        out = np.convolve(audio, _wake_notches(), mode="valid")
        return np.asarray(np.clip(np.rint(out), -32768, 32767), dtype=np.int16)
