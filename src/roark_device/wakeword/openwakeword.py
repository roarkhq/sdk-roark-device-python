"""openWakeWord, run directly on onnxruntime: the engine for an .onnx model of your own.

openWakeWord's pre-trained models are CC BY-NC-SA 4.0 (non-commercial), so this
package neither downloads nor names them; the default engine is microWakeWord.

openWakeWord scores audio in three ONNX models: a mel spectrogram, a shared speech
embedding, then a small per-wake-word classifier over the last 16 embeddings
(about 1.3 s). This module runs that same streaming pipeline with only numpy and
onnxruntime. The ``openwakeword`` package itself requires ``tflite-runtime`` on
Linux, which has no wheels for Python 3.12 and later, so it cannot be installed on
current Raspberry Pi OS.

Audio is scored in 80 ms blocks (1280 samples at 16 kHz), as openWakeWord does.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import numpy.typing as npt

from roark_device.audio.base import Pcm
from roark_device.wakeword import models

logger = logging.getLogger(__name__)

BLOCK_SAMPLES = 1280  # 80 ms at 16 kHz
# Samples of context ahead of each block for the mel spectrogram's first window.
_MEL_CONTEXT = 160 * 3
_MEL_WINDOW_FRAMES = 76  # mel frames per embedding window
_MEL_STEP_FRAMES = 8  # mel frames per 80 ms block
_MEL_BINS = 32
_MAX_MEL_FRAMES = 10 * 97
_MAX_FEATURES = 120
# openWakeWord discards its first few scores while the buffers fill with real audio.
_WARMUP_BLOCKS = 5

Floats = npt.NDArray[np.float32]


class OpenWakeWordRuntime(Protocol):
    """The three models. Swappable, so the streaming logic can be tested without them."""

    feature_frames: int

    def melspectrogram(self, audio: Pcm) -> Floats:
        """(frames, 32) for int16 audio, already scaled as openWakeWord scales it."""
        ...

    def embed(self, window: Floats) -> Floats:
        """(96,) for one (76, 32) mel window."""
        ...

    def score(self, features: Floats) -> float:
        """The wake word's score, 0 to 1, for the last ``feature_frames`` embeddings."""
        ...


class OnnxRuntime:
    """The three models on onnxruntime's CPU provider."""

    def __init__(
        self,
        wake_word_model: Path,
        *,
        model_dir: Path | None = None,
        download: bool = True,
        threads: int = 1,
    ) -> None:
        try:
            import onnxruntime as ort
        except ImportError as e:
            raise RuntimeError(
                "The openWakeWord engine needs onnxruntime: pip install 'roark-device[wakeword]'"
            ) from e
        options = ort.SessionOptions()
        options.inter_op_num_threads = threads
        options.intra_op_num_threads = threads
        providers = ["CPUExecutionProvider"]

        def session(path: Path) -> Any:
            return ort.InferenceSession(str(path), sess_options=options, providers=providers)

        self._mel = session(
            models.ensure_model("melspectrogram.onnx", model_dir, download=download)
        )
        self._embed = session(
            models.ensure_model("embedding_model.onnx", model_dir, download=download)
        )
        self._model = session(wake_word_model)
        self._mel_input = self._mel.get_inputs()[0].name
        self._embed_input = self._embed.get_inputs()[0].name
        model_input = self._model.get_inputs()[0]
        self._model_input = model_input.name
        frames = model_input.shape[1]
        self.feature_frames = int(frames) if isinstance(frames, int) else 16

    def melspectrogram(self, audio: Pcm) -> Floats:
        x = audio.astype(np.float32)[None, :]
        spec = np.squeeze(self._mel.run(None, {self._mel_input: x})[0])
        return np.asarray(spec / 10 + 2, dtype=np.float32)

    def embed(self, window: Floats) -> Floats:
        x = window.astype(np.float32)[None, :, :, None]
        return np.asarray(np.squeeze(self._embed.run(None, {self._embed_input: x})[0]), np.float32)

    def score(self, features: Floats) -> float:
        out = self._model.run(None, {self._model_input: features.astype(np.float32)[None, :, :]})
        return float(np.asarray(out[0]).reshape(-1)[0])


class OpenWakeWordEngine:
    """Detects a wake word with an openWakeWord model.

    ``wake_word`` is the path to your own .onnx model, trained with openWakeWord. A
    detection needs ``patience`` consecutive 80 ms blocks at or above ``threshold``;
    after one, the engine stays quiet for ``cooldown_secs``, so a single utterance
    cannot trigger twice.
    """

    def __init__(
        self,
        wake_word: str,
        *,
        threshold: float = 0.5,
        patience: int = 1,
        cooldown_secs: float = 2.0,
        model_dir: Path | None = None,
        download: bool = True,
        runtime: OpenWakeWordRuntime | None = None,
    ) -> None:
        if not 0 < threshold < 1:
            raise ValueError("threshold must be between 0 and 1")
        self.name = Path(wake_word).stem if wake_word.endswith(".onnx") else wake_word
        self.threshold = threshold
        self.patience = max(1, patience)
        self._cooldown_blocks = round(cooldown_secs * 16_000 / BLOCK_SAMPLES)
        self._runtime: OpenWakeWordRuntime = runtime or OnnxRuntime(
            models.resolve_wake_word(wake_word, model_dir, download=download),
            model_dir=model_dir,
            download=download,
        )
        self.last_score = 0.0
        self.reset()

    def reset(self) -> None:
        self._raw = np.zeros(0, dtype=np.int16)
        self._unscored = 0
        self._mel = np.ones((_MEL_WINDOW_FRAMES, _MEL_BINS), dtype=np.float32)
        # openWakeWord starts its embedding history from low-level noise, not zeros.
        noise = np.random.default_rng(0).integers(-1000, 1000, 16_000 * 4).astype(np.int16)
        self._features = self._embed_clip(noise)
        self._blocks = 0
        self._hits = 0
        self._quiet = 0
        self.last_score = 0.0

    def _embed_clip(self, clip: Pcm) -> Floats:
        mel = self._runtime.melspectrogram(clip)
        windows = [
            self._runtime.embed(mel[i : i + _MEL_WINDOW_FRAMES])
            for i in range(0, mel.shape[0] - _MEL_WINDOW_FRAMES + 1, _MEL_STEP_FRAMES)
        ]
        return np.vstack(windows).astype(np.float32)

    def feed(self, frame: Pcm) -> bool:
        detected = False
        for score in self.scores(frame):
            if self._quiet > 0:
                self._quiet -= 1
                self._hits = 0
                continue
            self._hits = self._hits + 1 if score >= self.threshold else 0
            if self._hits >= self.patience:
                detected = True
                self._hits = 0
                self._quiet = self._cooldown_blocks
        return detected

    def scores(self, frame: Pcm) -> list[float]:
        """Add audio; the score of every 80 ms block it completes (none for most 20 ms frames)."""
        self._raw = np.concatenate((self._raw, frame.astype(np.int16)))
        self._unscored += frame.size
        if self._unscored < BLOCK_SAMPLES:
            return []
        blocks = self._unscored // BLOCK_SAMPLES
        n = blocks * BLOCK_SAMPLES
        # The mel spectrogram of the new blocks, with context from before them.
        end = self._raw.size - (self._unscored - n)
        chunk = self._raw[max(0, end - n - _MEL_CONTEXT) : end]
        self._mel = np.vstack((self._mel, self._runtime.melspectrogram(chunk)))[-_MAX_MEL_FRAMES:]
        for i in range(blocks - 1, -1, -1):
            stop = self._mel.shape[0] - _MEL_STEP_FRAMES * i
            window = self._mel[stop - _MEL_WINDOW_FRAMES : stop]
            if window.shape[0] == _MEL_WINDOW_FRAMES:
                self._features = np.vstack((self._features, self._runtime.embed(window)))
        self._features = self._features[-_MAX_FEATURES:]
        self._unscored -= n
        # Keep just enough raw audio for the next block's context.
        self._raw = self._raw[-(self._unscored + _MEL_CONTEXT + BLOCK_SAMPLES) :]

        frames = self._runtime.feature_frames
        out: list[float] = []
        for i in range(blocks - 1, -1, -1):
            stop = self._features.shape[0] - i
            score = self._runtime.score(self._features[stop - frames : stop])
            self._blocks += 1
            if self._blocks <= _WARMUP_BLOCKS:
                score = 0.0
            out.append(score)
        if out:
            self.last_score = out[-1]
        return out
