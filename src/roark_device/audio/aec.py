"""Acoustic echo cancellation, opt-in.

Without it the SDK runs half-duplex: the microphone sends silence while the speaker
plays, so the agent never hears itself, at the cost of not being able to talk over
it. With an echo canceller the microphone stays open (barge-in works) and the
speaker's sound is subtracted from it.

The SpeexDSP canceller needs ``pip install 'roark-device[aec]'``, which builds from
source against the system's SpeexDSP: ``sudo apt install libspeexdsp-dev swig``.
How well it works depends on the room, the speaker and how far it sits from the
microphone; it needs tuning on the real hardware.
"""

from __future__ import annotations

from typing import Any, Protocol

import numpy as np

from roark_device.audio.base import FRAME_SAMPLES, SAMPLE_RATE, Pcm


class EchoCanceller(Protocol):
    def process(self, mic: Pcm, reference: Pcm) -> Pcm:
        """The microphone frame with the speaker's sound (``reference``) removed."""
        ...


class SpeexEchoCanceller:
    """SpeexDSP's echo canceller on 20 ms frames at 16 kHz."""

    def __init__(self, *, filter_ms: int = 200) -> None:
        try:
            from speexdsp import EchoCanceller as _Speex
        except ImportError as e:
            raise RuntimeError(
                "Echo cancellation needs the [aec] extra: "
                "sudo apt install libspeexdsp-dev swig && pip install 'roark-device[aec]'"
            ) from e
        self._ec: Any = _Speex.create(FRAME_SAMPLES, SAMPLE_RATE * filter_ms // 1000, SAMPLE_RATE)

    def process(self, mic: Pcm, reference: Pcm) -> Pcm:
        out = self._ec.process(mic.astype(np.int16).tobytes(), reference.astype(np.int16).tobytes())
        return np.frombuffer(out, dtype=np.int16).copy()
