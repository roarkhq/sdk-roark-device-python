"""openWakeWord's pre-trained ONNX models: where they come from and where they are kept.

The models are downloaded on first use from openWakeWord's public GitHub release,
not shipped in this package. They are licensed by their author under CC BY-NC-SA
4.0 (non-commercial); the openWakeWord code is Apache 2.0. For a commercial
product, train your own model (openWakeWord documents how) and pass its path.
"""

from __future__ import annotations

import hashlib
import logging
import os
import tempfile
import urllib.request
from pathlib import Path

from roark_device.errors import WakeWordError

logger = logging.getLogger(__name__)

RELEASE_URL = "https://github.com/dscripka/openWakeWord/releases/download/v0.5.1"

# File name → SHA-256, so a changed or truncated download is refused.
CHECKSUMS: dict[str, str] = {
    "melspectrogram.onnx": "ba2b0e0f8b7b875369a2c89cb13360ff53bac436f2895cced9f479fa65eb176f",
    "embedding_model.onnx": "70d164290c1d095d1d4ee149bc5e00543250a7316b59f31d056cff7bd3075c1f",
    "hey_jarvis_v0.1.onnx": "94a13cfe60075b132f6a472e7e462e8123ee70861bc3fb58434a73712ee0d2cb",
    "alexa_v0.1.onnx": "6ff566a01d12670e8d9e3c59da32651db1575d17272a601b7f8a39283dfbae3e",
    "hey_mycroft_v0.1.onnx": "c2a311e8fa1338de89c31b3b46dc4dffd4af2f9a8d6ddead48893c2d301b1f18",
    "hey_rhasspy_v0.1.onnx": "5a9b3ed3be2910e35780e097905aa9f35a9c10038df47914cf2b3ec4d670f6ea",
}

FEATURE_MODELS = ("melspectrogram.onnx", "embedding_model.onnx")

# Short names for the pre-trained wake words.
WAKE_WORDS: dict[str, str] = {
    "hey_jarvis": "hey_jarvis_v0.1.onnx",
    "alexa": "alexa_v0.1.onnx",
    "hey_mycroft": "hey_mycroft_v0.1.onnx",
    "hey_rhasspy": "hey_rhasspy_v0.1.onnx",
}

DEFAULT_WAKE_WORD = "hey_jarvis"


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
    """A wake word's model file: a pre-trained name (``hey_jarvis``) or a path to your own .onnx."""
    if name_or_path in WAKE_WORDS:
        return ensure_model(WAKE_WORDS[name_or_path], directory, download=download)
    path = Path(name_or_path).expanduser()
    if path.suffix == ".onnx" and path.exists():
        return path
    raise WakeWordError(unknown_wake_word(name_or_path))


def unknown_wake_word(name: str) -> str:
    known = ", ".join(sorted(WAKE_WORDS))
    return f"wake word {name!r} is neither one of {known} nor an existing .onnx file"


def check_wake_word(name_or_path: str) -> None:
    """Refuse a wake word that resolve_wake_word would refuse, without downloading anything."""
    if name_or_path in WAKE_WORDS:
        return
    path = Path(name_or_path).expanduser()
    if path.suffix == ".onnx" and path.exists():
        return
    raise WakeWordError(unknown_wake_word(name_or_path))


def download_all(wake_words: list[str] | None = None, directory: Path | None = None) -> list[Path]:
    """Fetch the feature models and the given wake words (default: the default wake word)."""
    paths = [ensure_model(name, directory) for name in FEATURE_MODELS]
    for word in wake_words or [DEFAULT_WAKE_WORD]:
        paths.append(resolve_wake_word(word, directory))
    return paths
