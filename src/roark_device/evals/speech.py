"""The user's side of a scenario as audio: WAV files, and text through a local TTS.

Pre-rendered WAVs always work and are what CI should use. For text, a local
command renders it, with no cloud service involved:

- ``say`` on macOS;
- ``espeak-ng`` (or ``espeak``) on Linux: ``sudo apt install espeak-ng``;
- any command, with ``--tts-command``: ``{out}`` is replaced by the WAV to write and
  ``{text}`` by the text, which also arrives on stdin (``piper -m voice.onnx -f {out}``).

Renders are cached by backend, voice and text under
``~/.cache/roark-device/tts`` (``$XDG_CACHE_HOME``), so a suite renders once.
Synthetic voices are clear but flat; the agent's speech recognition hears them fine,
but record real voices for anything that depends on accent or noise.
"""

from __future__ import annotations

import hashlib
import os
import shlex
import shutil
import subprocess
import sys
import tempfile
import wave
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from roark_device.audio.base import SAMPLE_RATE, Pcm
from roark_device.audio.resample import Resampler
from roark_device.errors import ConfigError

BACKENDS = ("auto", "say", "espeak-ng", "espeak", "off")
TTS_TIMEOUT_SECS = 60.0


def read_wav(path: Path) -> Pcm:
    """A WAV file as 16 kHz mono int16 (16-bit PCM in; any rate; the first channel of several)."""
    try:
        with wave.open(str(path)) as w:
            if w.getsampwidth() != 2:
                raise ConfigError(
                    f"{path}: needs 16-bit PCM, not {w.getsampwidth() * 8}-bit "
                    "(convert it: ffmpeg -i in.wav -ac 1 -ar 16000 -sample_fmt s16 out.wav)"
                )
            pcm = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)
            channels, rate = w.getnchannels(), w.getframerate()
    except (OSError, EOFError, wave.Error) as e:
        raise ConfigError(f"{path}: not a readable WAV file ({e})") from e
    if channels > 1:
        pcm = pcm.reshape(-1, channels)[:, 0]
    if rate != SAMPLE_RATE:
        resample = Resampler(rate, SAMPLE_RATE)
        # A second of silence flushes the filter, then is cut back off.
        out = np.concatenate((resample(pcm.copy()), resample(np.zeros(rate, dtype=np.int16))))
        pcm = out[: round(pcm.size * SAMPLE_RATE / rate)]
    return np.ascontiguousarray(pcm, dtype=np.int16)


def write_wav(path: Path, pcm: Pcm, rate: int = SAMPLE_RATE) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(np.ascontiguousarray(pcm, dtype=np.int16).tobytes())


def cache_dir() -> Path:
    cache = os.environ.get("XDG_CACHE_HOME") or str(Path.home() / ".cache")
    return Path(cache) / "roark-device" / "tts"


@dataclass(frozen=True)
class Speaker:
    """Renders text to speech with one local backend, caching each render."""

    backend: str = "auto"
    voice: str | None = None
    command: str | None = None
    directory: Path | None = None

    def resolved(self) -> str:
        """The backend that will run, or raise ConfigError saying how to get one."""
        if self.command:
            return "command"
        if self.backend == "off":
            raise ConfigError(
                "A turn has text (say) but no audio, and TTS is off: render it to a WAV "
                "and set audio, or drop --tts off"
            )
        if self.backend != "auto":
            if shutil.which(self.backend) is None:
                raise ConfigError(f"TTS backend {self.backend!r} is not installed")
            return self.backend
        for candidate in ("say", "espeak-ng", "espeak"):
            if candidate == "say" and sys.platform != "darwin":
                continue
            if shutil.which(candidate):
                return candidate
        raise ConfigError(
            "A turn has text (say) but no audio, and no local TTS was found: install "
            "espeak-ng (sudo apt install espeak-ng), pass --tts-command, or record the "
            "turn to a WAV and set audio"
        )

    def _argv(self, backend: str, text: str, out: Path) -> list[str]:
        if backend == "command":
            assert self.command is not None
            return [
                part.replace("{out}", str(out)).replace("{text}", text)
                for part in shlex.split(self.command)
            ]
        voice = ["-v", self.voice] if self.voice else []
        if backend == "say":
            return [
                "say",
                *voice,
                "-o",
                str(out),
                "--file-format=WAVE",
                f"--data-format=LEI16@{SAMPLE_RATE}",
                text,
            ]
        return [backend, *voice, "-w", str(out), text]

    def path_for(self, text: str) -> Path:
        backend = self.resolved()
        key = "\0".join((backend, self.command or "", self.voice or "", text))
        digest = hashlib.sha256(key.encode()).hexdigest()[:24]
        return (self.directory or cache_dir()) / f"{digest}.wav"

    def render(self, text: str) -> Path:
        """The WAV of ``text``, rendering it unless it is already cached."""
        out = self.path_for(text)
        if out.is_file():
            return out
        backend = self.resolved()
        out.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
            partial = Path(tmp) / "render.wav"
            argv = self._argv(backend, text, partial)
            try:
                done = subprocess.run(
                    argv,
                    input=text,
                    capture_output=True,
                    text=True,
                    timeout=TTS_TIMEOUT_SECS,
                    check=False,
                )
            except (OSError, subprocess.TimeoutExpired) as e:
                raise ConfigError(f"TTS ({backend}) failed for {text!r}: {e}") from e
            if done.returncode != 0 or not partial.is_file():
                detail = (done.stderr or done.stdout or "").strip().splitlines()
                raise ConfigError(
                    f"TTS ({backend}) failed for {text!r}: exit {done.returncode}"
                    + (f": {detail[-1]}" if detail else "")
                )
            # Normalised once, so a cached render is 16 kHz mono like every other turn.
            write_wav(partial, read_wav(partial))
            partial.replace(out)
        return out
