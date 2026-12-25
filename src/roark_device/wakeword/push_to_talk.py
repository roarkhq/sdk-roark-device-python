"""Push-to-talk: a key press or a button instead of a spoken wake word.

Fits the same slot as a wake-word engine: ``feed`` returns True once after each
press. Press from anywhere with ``press()``. It is thread-safe, so a GPIO callback
or a keyboard thread can call it.
"""

from __future__ import annotations

import logging
import sys
import threading
from typing import Any

from roark_device.audio.base import Pcm

logger = logging.getLogger(__name__)


class PushToTalk:
    name = "push-to-talk"

    def __init__(self) -> None:
        self._pressed = threading.Event()
        self._threads: list[threading.Thread] = []
        self._button: Any = None

    def press(self) -> None:
        """Start a call at the next frame."""
        self._pressed.set()

    def feed(self, frame: Pcm) -> bool:
        if self._pressed.is_set():
            self._pressed.clear()
            return True
        return False

    def reset(self) -> None:
        # A press while a call was running is not a request for another call.
        self._pressed.clear()

    def listen_keyboard(self, prompt: str = "Press Enter to talk to your agent.") -> PushToTalk:
        """Press on every Enter on standard input (a terminal session, not under systemd)."""

        def run() -> None:
            print(prompt, file=sys.stderr, flush=True)
            for _ in sys.stdin:
                self.press()

        thread = threading.Thread(target=run, name="roark-push-to-talk", daemon=True)
        thread.start()
        self._threads.append(thread)
        return self

    def listen_gpio(
        self, pin: int, *, pull_up: bool = True, bounce_secs: float = 0.05
    ) -> PushToTalk:
        """Press when a button on a Raspberry Pi GPIO pin (BCM numbering) is pushed.

        Needs ``pip install 'roark-device[gpio]'``.
        """
        try:
            from gpiozero import Button
        except ImportError as e:
            raise RuntimeError("GPIO push-to-talk needs: pip install 'roark-device[gpio]'") from e
        self._button = Button(pin, pull_up=pull_up, bounce_time=bounce_secs)
        self._button.when_pressed = self.press
        logger.info("Push-to-talk on GPIO %d", pin)
        return self
