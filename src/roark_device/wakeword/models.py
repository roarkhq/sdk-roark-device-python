"""Which wake word a name means, and openWakeWord's feature models for an .onnx of your own.

The default engine is microWakeWord (wakeword/microwakeword.py), whose models are
bundled with pymicro-wakeword under Apache-2.0: nothing is downloaded for them.

openWakeWord's engine runs only a model you bring (a path to an .onnx). It needs
openWakeWord's two shared feature models, downloaded on first use from its public
release. Those are not wake words: the embedding is Google's speech_embedding
(Apache-2.0), and the mel spectrogram is torch's, exported to ONNX by openWakeWord
(whose code is Apache-2.0; its README gives this file no license of its own).
openWakeWord's pre-trained wake models (hey_jarvis_v0.1 and the rest) are CC BY-NC-SA
4.0, non-commercial, and this package no longer downloads them.
"""

from __future__ import annotations

import hashlib
import logging
import os
import tempfile
import urllib.request
from pathlib import Path

from roark_device.errors import WakeWordError
from roark_device.wakeword.microwakeword import (
    BUILTIN_WAKE_WORDS,
    DEFAULT_WAKE_WORD,
    check_micro_wake_word,
    is_micro_wake_word,
)

__all__ = ["DEFAULT_WAKE_WORD", "FEATURE_MODELS", "WAKE_WORDS", "download_all", "ensure_model"]

logger = logging.getLogger(__name__)

RELEASE_URL = "https://github.com/dscripka/openWakeWord/releases/download/v0.5.1"

# File name → SHA-256, so a changed or truncated download is refused.
CHECKSUMS: dict[str, str] = {
    "melspectrogram.onnx": "ba2b0e0f8b7b875369a2c89cb13360ff53bac436f2895cced9f479fa65eb176f",
    "embedding_model.onnx": "70d164290c1d095d1d4ee149bc5e00543250a7316b59f31d056cff7bd3075c1f",
}

FEATURE_MODELS = ("melspectrogram.onnx", "embedding_model.onnx")

# The built-in wake words: microWakeWord's, bundled (Apache-2.0).
WAKE_WORDS: tuple[str, ...] = BUILTIN_WAKE_WORDS

# openWakeWord's non-commercial wake model this package used to download, and has no
# Apache-2.0 equivalent for.
_REMOVED = {"hey_rhasspy": "hey_rhasspy_v0.1.onnx"}


def model_dir() -> Path:
    """``$ROARK_DEVICE_MODEL_DIR``, else ``$XDG_CACHE_HOME/roark-device/openwakeword``."""
    explicit = os.environ.get("ROARK_DEVICE_MODEL_DIR")
    if explicit:
        return Path(explicit).expanduser()
    cache = os.environ.get("XDG_CACHE_HOME") or str(Path.home() / ".cache")
    return Path(cache) / "roark-device" / "openwakeword"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 16), b""):
            digest.update(block)
    return digest.hexdigest()


def ensure_model(filename: str, directory: Path | None = None, *, download: bool = True) -> Path:
    """The local path of one of openWakeWord's models, downloading and verifying it if missing."""
    directory = directory or model_dir()
    path = directory / filename
    expected = CHECKSUMS.get(filename)
    if path.exists():
        if expected and _sha256(path) != expected:
            raise RuntimeError(f"{path} does not match its checksum; delete it to download again")
        return path
    if expected is None:
        raise WakeWordError(f"{path} not found, and it is not a model this package can download")
    if not download:
        raise WakeWordError(f"{path} not found; run: roark-device download-models")
    directory.mkdir(parents=True, exist_ok=True)
    url = f"{RELEASE_URL}/{filename}"
    logger.info("Downloading %s", url)
    fd, tmp_name = tempfile.mkstemp(dir=directory, prefix=f".{filename}.")
    tmp = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as out, urllib.request.urlopen(url, timeout=60) as resp:
            while block := resp.read(1 << 16):
                out.write(block)
        actual = _sha256(tmp)
        if actual != expected:
            raise RuntimeError(f"{url} downloaded with checksum {actual}, expected {expected}")
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)
    return path


def resolve_wake_word(
    name_or_path: str, directory: Path | None = None, *, download: bool = True
) -> Path:
    """An openWakeWord model of your own: the path to its .onnx, checked to exist."""
    path = Path(name_or_path).expanduser()
    if path.suffix == ".onnx" and path.exists():
        return path
    raise WakeWordError(unknown_wake_word(name_or_path))


def unknown_wake_word(name: str) -> str:
    known = ", ".join(sorted(WAKE_WORDS))
    if name in _REMOVED:
        return (
            f"wake word {name!r} was openWakeWord's {_REMOVED[name]}, licensed CC BY-NC-SA 4.0 "
            "(non-commercial), which this package no longer downloads. Use one of "
            f"{known}, or the path to an .onnx model you may use"
        )
    return (
        f"wake word {name!r} is neither one of {known}, nor an existing .onnx "
        "(openWakeWord) or .json (microWakeWord) model"
    )


def check_wake_word(name_or_path: str) -> None:
    """Refuse a wake word no engine would load, without downloading anything."""
    if is_micro_wake_word(name_or_path):
        if name_or_path not in BUILTIN_WAKE_WORDS:
            check_micro_wake_word(name_or_path)
        return
    path = Path(name_or_path).expanduser()
    if path.suffix == ".onnx" and path.exists():
        return
    raise WakeWordError(unknown_wake_word(name_or_path))


def download_all(directory: Path | None = None) -> list[Path]:
    """Fetch openWakeWord's feature models, which an .onnx model of your own needs."""
    return [ensure_model(name, directory) for name in FEATURE_MODELS]
