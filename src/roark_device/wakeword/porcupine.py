"""Picovoice Porcupine as the wake-word engine.

Needs ``pip install 'roark-device[porcupine]'`` and a Picovoice access key (free for
personal use, from the Picovoice console). Porcupine takes 512-sample frames at
16 kHz; this adapter regroups the SDK's 320-sample frames.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from roark_device.audio.base import SAMPLE_RATE, Pcm


class PorcupineEngine:
    def __init__(
        self,
        access_key: str,
        *,
        keywords: list[str] | None = None,
        keyword_paths: list[str] | None = None,
        sensitivity: float = 0.5,
        handle: Any = None,
    ) -> None:
        if handle is None:
            try:
                import pvporcupine
            except ImportError as e:
                raise RuntimeError(
                    "The Porcupine engine needs: pip install 'roark-device[porcupine]'"
                ) from e
            if not keywords and not keyword_paths:
                keywords = ["porcupine"]
            count = len(keyword_paths or keywords or [])
            handle = pvporcupine.create(
                access_key=access_key,
                keywords=None if keyword_paths else keywords,
                keyword_paths=keyword_paths,
                sensitivities=[sensitivity] * count,
            )
        if int(handle.sample_rate) != SAMPLE_RATE:
            raise RuntimeError(
                f"Porcupine runs at {handle.sample_rate} Hz; this SDK feeds 16000 Hz"
            )
        self._handle = handle
        self._frame_length = int(handle.frame_length)
        self._pending = np.zeros(0, dtype=np.int16)
        self.name = f"porcupine:{','.join(keywords or keyword_paths or [])}"

    def feed(self, frame: Pcm) -> bool:
        self._pending = np.concatenate((self._pending, frame.astype(np.int16)))
        detected = False
        while self._pending.size >= self._frame_length:
            chunk = self._pending[: self._frame_length]
            self._pending = self._pending[self._frame_length :]
            if self._handle.process(chunk.tolist()) >= 0:
                detected = True
        return detected

    def reset(self) -> None:
        self._pending = np.zeros(0, dtype=np.int16)

    def close(self) -> None:
        self._handle.delete()
