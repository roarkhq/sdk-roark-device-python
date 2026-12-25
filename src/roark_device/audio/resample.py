"""Streaming sample-rate conversion (48 kHz ↔ 16 kHz and anything else) through libswresample.

PyAV arrives with aiortc, so this costs no extra dependency.
"""

from __future__ import annotations

from typing import Any

import av
import numpy as np

from roark_device.audio.base import Pcm


class Resampler:
    """Converts a stream of mono int16 chunks from one rate to another, keeping filter state.

    Output length tracks the input over time; the first call can come back a little
    short while the filter fills.
    """

    def __init__(self, from_rate: int, to_rate: int, *, channels_in: int = 1) -> None:
        self.from_rate = from_rate
        self.to_rate = to_rate
        self.channels_in = channels_in
        self._layout = "mono" if channels_in == 1 else "stereo"
        self._resampler: Any = None
        if from_rate != to_rate or channels_in != 1:
            self._resampler = av.AudioResampler(format="s16", layout="mono", rate=to_rate)

    def __call__(self, pcm: Pcm) -> Pcm:
        if self._resampler is None:
            return pcm
        if pcm.size == 0:
            return pcm
        frame = av.AudioFrame.from_ndarray(
            np.ascontiguousarray(pcm, dtype=np.int16).reshape(1, -1),
            format="s16",
            layout=self._layout,
        )
        frame.sample_rate = self.from_rate
        chunks = [out.to_ndarray().reshape(-1) for out in self._resampler.resample(frame)]
        if not chunks:
            return np.zeros(0, dtype=np.int16)
        return np.concatenate(chunks).astype(np.int16, copy=False)


def frame_to_mono(frame: Any) -> tuple[Pcm, int]:
    """An aiortc/PyAV audio frame as mono int16 and its rate.

    aiortc's Opus decoder hands out 48 kHz packed stereo s16; anything else is
    converted through PyAV.
    """
    rate = int(frame.sample_rate)
    name = frame.format.name
    channels = len(frame.layout.channels)
    if name == "s16" and channels in (1, 2):
        data = frame.to_ndarray().reshape(-1).astype(np.int16, copy=False)
        if channels == 2:
            data = ((data[0::2].astype(np.int32) + data[1::2].astype(np.int32)) // 2).astype(
                np.int16
            )
        return data, rate
    converted = av.AudioResampler(format="s16", layout="mono", rate=rate).resample(frame)
    if not converted:
        return np.zeros(0, dtype=np.int16), rate
    return np.concatenate([c.to_ndarray().reshape(-1) for c in converted]).astype(np.int16), rate
