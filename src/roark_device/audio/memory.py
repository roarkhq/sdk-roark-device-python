"""An AudioIO with no hardware: a scripted microphone and a recording speaker.

For tests and for trying the run loop on a machine without a microphone. The
microphone plays ``mic`` (16 kHz mono int16), then silence; everything sent to the
speaker is kept in ``played``.
"""

from __future__ import annotations

import asyncio

import numpy as np

from roark_device.audio.base import FRAME_MS, FRAME_SAMPLES, SAMPLE_RATE, Pcm, is_audible
from roark_device.audio.resample import Resampler


class MemoryAudio:
    def __init__(
        self, mic: Pcm | None = None, *, realtime: bool = False, echo_tail_secs: float = 0.0
    ) -> None:
        self._mic = np.zeros(0, dtype=np.int16) if mic is None else mic.astype(np.int16)
        self._pos = 0
        self.realtime = realtime
        # Like SoundDeviceAudio's: how long "playing" lasts after the last audible sound.
        self.echo_tail_secs = echo_tail_secs
        self.played: list[Pcm] = []
        self._queued_until = 0.0  # the end of everything queued for the speaker
        self._playing_until = 0.0  # the end of its last audible chunk
        self.started = False

    def feed(self, pcm: Pcm) -> None:
        """Append audio to what the microphone will hear."""
        self._mic = np.concatenate((self._mic[self._pos :], pcm.astype(np.int16)))
        self._pos = 0

    async def start(self) -> None:
        self.started = True

    async def stop(self) -> None:
        self.started = False

    async def read(self) -> Pcm:
        if self.realtime:
            await asyncio.sleep(FRAME_MS / 1000)
        else:
            await asyncio.sleep(0)
        frame = np.zeros(FRAME_SAMPLES, dtype=np.int16)
        chunk = self._mic[self._pos : self._pos + FRAME_SAMPLES]
        frame[: chunk.size] = chunk
        self._pos += chunk.size
        return frame

    def drain_input(self) -> None:
        pass

    @property
    def exhausted(self) -> bool:
        return self._pos >= self._mic.size

    def play(self, pcm: Pcm, sample_rate: int) -> None:
        if sample_rate != SAMPLE_RATE:
            pcm = Resampler(sample_rate, SAMPLE_RATE)(pcm)
        self.played.append(pcm)
        loop = asyncio.get_event_loop()
        start = max(loop.time(), self._queued_until)
        self._queued_until = start + pcm.size / SAMPLE_RATE
        if is_audible(pcm):
            self._playing_until = self._queued_until

    def clear_playback(self) -> None:
        self._queued_until = 0.0
        self._playing_until = 0.0

    @property
    def is_playing(self) -> bool:
        try:
            now = asyncio.get_running_loop().time()
        except RuntimeError:
            return False
        return now < self._playing_until + self.echo_tail_secs
