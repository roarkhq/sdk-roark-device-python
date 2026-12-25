"""Regenerates the prerecorded audio fixtures. Deterministic: python tests/fixtures/make_fixtures.py

wake_fixture.wav (16 kHz mono int16, 4 s):
    0.0-1.0 s  room noise (-60 dBFS)
    1.0-1.6 s  a loud chirp, 400 → 1200 Hz at -12 dBFS (the "wake word" for the fake runtime)
    1.6-4.0 s  room noise
"""

from __future__ import annotations

import wave
from pathlib import Path

import numpy as np

RATE = 16_000
HERE = Path(__file__).parent


def wake_fixture() -> np.ndarray:
    rng = np.random.default_rng(1234)
    audio = rng.normal(0, 32768 * 10 ** (-60 / 20), RATE * 4)
    t = np.arange(int(0.6 * RATE)) / RATE
    freq = 400 + (1200 - 400) * t / t[-1]
    chirp = np.sin(2 * np.pi * np.cumsum(freq) / RATE) * 32768 * 10 ** (-12 / 20)
    start = RATE
    audio[start : start + chirp.size] += chirp
    return np.clip(audio, -32768, 32767).astype(np.int16)


def write(path: Path, pcm: np.ndarray) -> None:
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(RATE)
        w.writeframes(pcm.tobytes())


if __name__ == "__main__":
    write(HERE / "wake_fixture.wav", wake_fixture())
