"""The wake-word contract: feed it microphone frames, it says when to start a call."""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from roark_device.audio.base import Pcm


@runtime_checkable
class WakeWordEngine(Protocol):
    """Anything that can listen for the moment to start a call.

    ``feed`` takes one 16 kHz mono int16 frame (20 ms, 320 samples) and returns True
    once per detection. The run loop stops feeding it during a call (so the agent's
    voice cannot wake it) and calls ``reset`` before it listens again.
    """

    name: str

    def feed(self, frame: Pcm) -> bool: ...

    def reset(self) -> None: ...
