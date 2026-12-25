"""Short tones that tell the person what the device is doing. Generated, so no audio files ship."""

from __future__ import annotations

import numpy as np

from roark_device.audio.base import Pcm

EARCON_RATE = 16_000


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
    return _chain((660.0, 0.08), (990.0, 0.12), volume=volume, rate=rate)


def end(volume: float = 0.3, rate: int = EARCON_RATE) -> Pcm:
    """Falling: the call is over, back to listening for the wake word."""
    return _chain((880.0, 0.08), (587.0, 0.12), volume=volume, rate=rate)


def error(volume: float = 0.3, rate: int = EARCON_RATE) -> Pcm:
    """Low double buzz: could not start the call."""
    return _chain((220.0, 0.12), (220.0, 0.12), volume=volume, rate=rate)
