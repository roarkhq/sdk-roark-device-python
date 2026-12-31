"""microWakeWord, through pymicro-wakeword: the default wake-word engine.

One small quantized TFLite streaming model per wake word, fed 10 ms audio features
(the TFLite micro frontend). pymicro-wakeword bundles the TFLite C library and four
models: ``hey_jarvis`` (the default), ``alexa``, ``hey_mycroft`` and ``okay_nabu``.
Nothing is downloaded.

Licenses: pymicro-wakeword (Open Home Foundation) is Apache-2.0. Its bundled models are
the ESPHome micro-wake-word-models collection (``models/v2``), Apache-2.0 including
the trained weights. See THIRD_PARTY_NOTICES.md.

A model of your own is the path to its microWakeWord ``.json`` manifest, with the
``.tflite`` next to it.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from roark_device.audio.base import Pcm
from roark_device.errors import WakeWordError

# The models pymicro-wakeword ships (pymicro_wakeword.Model), by short name.
BUILTIN_WAKE_WORDS = ("hey_jarvis", "alexa", "hey_mycroft", "okay_nabu")
DEFAULT_WAKE_WORD = "hey_jarvis"


class MicroModel(Protocol):
    """The part of pymicro_wakeword.MicroWakeWord this engine uses."""

    probability_cutoff: float

    def process_streaming_prob(self, features: Any) -> float | None: ...

    def reset(self) -> None: ...


class MicroFeatures(Protocol):
    def process_streaming(self, audio_bytes: bytes) -> Iterable[Any]: ...


def is_micro_wake_word(name_or_path: str) -> bool:
    """A built-in microWakeWord name or a path to a microWakeWord .json manifest."""
    return name_or_path in BUILTIN_WAKE_WORDS or name_or_path.endswith(".json")


def check_micro_wake_word(name_or_path: str) -> None:
    if name_or_path in BUILTIN_WAKE_WORDS:
        return
    if not Path(name_or_path).expanduser().exists():
        raise WakeWordError(f"microWakeWord manifest {name_or_path} not found")


def _load(name_or_path: str) -> tuple[MicroModel, Callable[[], MicroFeatures]]:
    try:
        from pymicro_wakeword import MicroWakeWord, MicroWakeWordFeatures, Model
    except ImportError as e:
        raise RuntimeError(
            "The microWakeWord engine needs: pip install 'roark-device[wakeword]'"
        ) from e
    if name_or_path in BUILTIN_WAKE_WORDS:
        model = MicroWakeWord.from_builtin(Model(name_or_path))
    else:
        check_micro_wake_word(name_or_path)
        model = MicroWakeWord.from_config(Path(name_or_path).expanduser())
    return model, MicroWakeWordFeatures


class MicroWakeWordEngine:
    """Detects a wake word with a microWakeWord model.

    The score is the model's own: the mean of its last few probabilities (its
    ``sliding_window_size``, 5 for the bundled models), updated every 30 ms. A detection
    is a score above ``threshold``, by default the model's ``probability_cutoff`` (0.97
    for ``hey_jarvis``). After one, the engine stays quiet for ``cooldown_secs`` so a
    single utterance cannot trigger twice.
    """

    def __init__(
        self,
        wake_word: str = DEFAULT_WAKE_WORD,
        *,
        threshold: float | None = None,
        cooldown_secs: float = 2.0,
        model: MicroModel | None = None,
        features: Callable[[], MicroFeatures] | None = None,
    ) -> None:
        if threshold is not None and not 0 < threshold < 1:
            raise ValueError("threshold must be between 0 and 1")
        if model is None or features is None:
            model, features = _load(wake_word)
        self.name = Path(wake_word).stem if wake_word.endswith(".json") else wake_word
        self._model = model
        self._new_features = features
        self.threshold = float(model.probability_cutoff) if threshold is None else threshold
        self._cooldown_samples = round(cooldown_secs * 16_000)
        self.last_score = 0.0
        self.reset()

    def reset(self) -> None:
        self._model.reset()
        self._features = self._new_features()
        self._quiet = 0
        self.last_score = 0.0

    def feed(self, frame: Pcm) -> bool:
        detected = False
        self._quiet = max(0, self._quiet - frame.size)
        for features in self._features.process_streaming(frame.astype(np.int16).tobytes()):
            score = self._model.process_streaming_prob(features)
            if score is None:
                continue
            self.last_score = float(score)
            if self._quiet == 0 and self.last_score > self.threshold:
                detected = True
                self._quiet = self._cooldown_samples
        return detected
