"""The audio contract the rest of the SDK relies on.

Everything above this layer works in one format: 16 kHz, mono, signed 16-bit PCM in
20 ms frames (320 samples), as numpy ``int16`` arrays. The implementation converts
from and to whatever the hardware runs at (often 48 kHz on a USB device, 16 kHz on a
ReSpeaker HAT).
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

import numpy as np
import numpy.typing as npt

SAMPLE_RATE = 16_000
FRAME_MS = 20
FRAME_SAMPLES = SAMPLE_RATE * FRAME_MS // 1000

Pcm = npt.NDArray[np.int16]


@runtime_checkable
class AudioIO(Protocol):
    """A microphone and a speaker.

    ``read`` hands out the microphone in 16 kHz mono frames of ``FRAME_SAMPLES``.
    ``play`` queues mono audio at any rate for the speaker and returns at once.
    """

    async def start(self) -> None:
        """Open the devices. Safe to call twice."""
        ...

    async def stop(self) -> None:
        """Close the devices. Safe to call twice."""
        ...

    async def read(self) -> Pcm:
        """The next microphone frame (16 kHz mono int16, ``FRAME_SAMPLES`` long)."""
        ...

    def drain_input(self) -> None:
        """Drop microphone audio captured but not read yet."""
        ...

    def play(self, pcm: Pcm, sample_rate: int) -> None:
        """Queue mono int16 audio for the speaker."""
        ...

    def clear_playback(self) -> None:
        """Drop audio queued for the speaker but not played yet."""
        ...

    @property
    def is_playing(self) -> bool:
        """Whether the speaker is playing sound, or stopped too recently for its echo to die out.

        Silence does not count: the agent's track keeps sending frames between
        utterances, and half-duplex must not mute the microphone for those. See
        ``is_audible``.
        """
        ...


def rms(frame: Pcm) -> float:
    """Root-mean-square level of a frame, 0 to 32768."""
    if frame.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(np.square(frame.astype(np.float32)))))


def dbfs(frame: Pcm) -> float:
    """Level in dB relative to full scale; -96 for digital silence."""
    level = rms(frame)
    return -96.0 if level < 1 else float(20 * np.log10(level / 32768.0))


# Quieter than this is silence. The agent's WebRTC track sends a frame every 20 ms
# whether or not the agent is talking; only audible frames mean it is.
AUDIBLE_DBFS = -60.0


def is_audible(frame: Pcm) -> bool:
    return dbfs(frame) > AUDIBLE_DBFS


def silence(samples: int = FRAME_SAMPLES) -> Pcm:
    return np.zeros(samples, dtype=np.int16)
