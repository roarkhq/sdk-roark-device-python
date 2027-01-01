"""Rooms for the virtual microphone: impulse responses, and levels in dB SPL.

An impulse response is what a room does to a sound on its way to the microphone: the distance,
and the reverberation. The ones here are synthesised (``sim/rooms/make_impulse_responses.py``,
pyroomacoustics), 16 kHz, and scaled so that a source 1 m away arrives at its own level by the
direct path. Any other 16 kHz response, scaled the same way, can be given to a ``Clip`` or a
``Stream``.
"""

from __future__ import annotations

from functools import cache
from pathlib import Path

import numpy as np
import numpy.typing as npt

from roark_device.audio.base import SAMPLE_RATE, Pcm, rms

ROOMS = ("small-bedroom", "living-room", "kitchen")
CALLER_DISTANCES = ("near", "across-room")

# A person talking to a device across some distance, 1 m from their mouth: between normal
# (60) and raised (68) conversational speech.
SPEECH_DB_SPL = 65.0
# 1 pascal, the level microphone sensitivities are quoted at.
_SENSITIVITY_DB_SPL = 94.0

ImpulseResponse = npt.NDArray[np.float32]


@cache
def _shipped() -> dict[str, ImpulseResponse]:
    with np.load(Path(__file__).with_name("rooms.npz")) as data:
        out = {name: data[name] for name in data.files}
    for h in out.values():
        h.setflags(write=False)  # shared by every caller
    return out


def room_impulse_response(room: str, source: str) -> ImpulseResponse:
    """From ``source`` to the device's microphone in ``room`` (one of ``ROOMS``). ``source`` is a
    caller ``near`` the device or ``across-room``, or the device's own ``speaker``."""
    try:
        return _shipped()[f"{room}/{source}"]
    except KeyError:
        raise ValueError(
            f"No room response for {source!r} in {room!r}: rooms are {', '.join(ROOMS)}; "
            f"sources are {', '.join(CALLER_DISTANCES)} and speaker"
        ) from None


def speech_dbfs(pcm: Pcm, rate: int = SAMPLE_RATE) -> float:
    """The level of the speech in ``pcm``, pauses left out: the RMS of the 20 ms frames within
    25 dB of the loudest one. -96 for silence."""
    n = rate // 50
    levels = np.array([rms(pcm[i : i + n]) for i in range(0, pcm.size, n)], dtype=np.float64)
    loudest = float(np.max(levels, initial=0.0))
    if loudest < 1:
        return -96.0
    spoken = levels[levels > loudest * 10 ** (-25 / 20)]
    return float(20 * np.log10(np.sqrt(np.mean(spoken**2)) / 32768))


def level_gain_db(level_db_spl: float, source_dbfs: float, mic_sensitivity_dbfs: float) -> float:
    """The gain that puts a source recorded at ``source_dbfs`` at ``level_db_spl``, on a
    microphone that gives ``mic_sensitivity_dbfs`` for 94 dB SPL."""
    return level_db_spl - _SENSITIVITY_DB_SPL + mic_sensitivity_dbfs - source_dbfs


class Reverb:
    """Adds sounds through their impulse responses, block after block (overlap-add). What is
    still ringing when a sound ends goes on into the blocks after it."""

    def __init__(self) -> None:
        self._ringing = np.zeros(0, dtype=np.float32)

    def add(self, at: int, dry: npt.NDArray[np.float32], response: ImpulseResponse | None) -> None:
        """``dry`` starts ``at`` samples into the current block."""
        if not dry.any():
            return
        wet = dry
        if response is not None and response.size:
            size = dry.size + response.size - 1
            n = 1 << (size - 1).bit_length()
            spectrum = np.fft.rfft(dry, n) * np.fft.rfft(response, n)
            wet = np.fft.irfft(spectrum, n)[:size].astype(np.float32)
        end = at + wet.size
        if self._ringing.size < end:
            self._ringing = np.pad(self._ringing, (0, end - self._ringing.size))
        self._ringing[at:end] += wet

    def take(self, samples: int) -> npt.NDArray[np.float32] | None:
        """The current block, and on to the next. None when nothing is ringing."""
        if not self._ringing.size:
            return None
        out, self._ringing = self._ringing[:samples], self._ringing[samples:]
        return np.pad(out, (0, samples - out.size)) if out.size < samples else out


def unit_energy(response: ImpulseResponse) -> ImpulseResponse:
    """``response`` scaled to keep a sound's level, and change only its character."""
    energy = float(np.sqrt(np.sum(np.square(response, dtype=np.float64))))
    return response if energy == 0 else (response / energy).astype(np.float32)
