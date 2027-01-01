"""Simulator scenarios, format v0: a timed sequence of microphone audio, and what should happen.

YAML (when PyYAML is installed) or JSON, with the same keys::

    name: hey-jarvis-positive
    wake_word: hey_jarvis          # optional, else the config's
    noise:                         # optional: a looped bed under everything
      file: audio/cafe.wav
      gain_db: -20
    timeline:
      - wait: edge                 # hold the mic silent until the edge link is up
      - silence: 1.0
      - wake: {say: "Hey Jarvis", voice: Samantha, rate: 140}   # macOS `say`, cached
      - silence: 0.6
      - utterance: /tmp/device-sim-kit/utterance.wav            # or a WAV
      - wait: agent_done           # until the agent spoke and went quiet again
    expect:
      wake: true                   # the wake word fires (false: it must not)
      session: true                # a session opens (false: none may)
      agent_audio: true            # the agent's voice comes back, not silent
    timeout_secs: 90
    room: living-room              # optional: small-bedroom, living-room or kitchen
    caller_distance: across-room   # in a room: near (the default) or across-room
    barge_in: true                 # optional: the caller talks over the agent (full duplex only)

Steps: ``silence: <secs>``; ``wake``, ``utterance`` or ``audio`` with a WAV path or a ``say``
table (``text``/``say``, ``voice``, ``rate``); ``wait: edge | in_call | agent_done | idle`` with
an optional ``timeout_secs``. Paths are relative to the scenario file. Unknown keys are refused.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from roark_device.audio.rooms import CALLER_DISTANCES, ROOMS
from roark_device.errors import ConfigError

CLIP_KINDS = ("wake", "utterance", "audio")
WAITS = ("edge", "in_call", "agent_done", "idle")
DEFAULT_TIMEOUT_SECS = 90.0
DEFAULT_WAIT_SECS = 60.0


@dataclass
class SayAudio:
    text: str
    voice: str | None = None
    rate: int | None = None

    def render(self, cache: Path) -> Path:
        """The phrase as a 16 kHz mono s16 WAV, made once with macOS ``say`` and kept."""
        key = hashlib.sha256(f"{self.text}|{self.voice}|{self.rate}".encode()).hexdigest()[:16]
        out = cache / f"say-{key}.wav"
        if out.exists():
            return out
        if shutil.which("say") is None:
            raise ConfigError(
                f"Step says {self.text!r} with macOS `say`, which this machine lacks: "
                "give a WAV path instead"
            )
        cache.mkdir(parents=True, exist_ok=True)
        cmd = ["say", "-o", str(out), "--file-format=WAVE", "--data-format=LEI16@16000"]
        if self.voice:
            cmd += ["-v", self.voice]
        if self.rate:
            cmd += ["-r", str(self.rate)]
        subprocess.run([*cmd, self.text], check=True, capture_output=True)
        return out


@dataclass
class ClipStep:
    kind: str  # wake, utterance, audio
    path: Path | None = None
    say: SayAudio | None = None

    @property
    def label(self) -> str:
        if self.path is not None:
            return self.path.name
        assert self.say is not None
        voice = f" ({self.say.voice}, {self.say.rate or 'default'} wpm)" if self.say.voice else ""
        return f"say {self.say.text!r}{voice}"

    def resolve(self, cache: Path) -> Path:
        if self.path is not None:
            return self.path
        assert self.say is not None
        return self.say.render(cache)


@dataclass
class SilenceStep:
    secs: float


@dataclass
class WaitStep:
    until: str
    timeout_secs: float = DEFAULT_WAIT_SECS


ScenarioStep = ClipStep | SilenceStep | WaitStep


@dataclass
class Expect:
    wake: bool | None = None
    session: bool | None = None
    agent_audio: bool | None = None


@dataclass
class Noise:
    path: Path
    gain_db: float = 0.0


@dataclass
class SimScenario:
    name: str
    path: Path | None  # None for a scenario built in code (SimScenario.of)
    timeline: list[ScenarioStep]
    expect: Expect = field(default_factory=Expect)
    wake_word: str | None = None
    noise: Noise | None = None
    timeout_secs: float = DEFAULT_TIMEOUT_SECS
    # The caller talks over the agent. Refused on a half-duplex device, whose microphone is
    # muted while the agent speaks: the agent would never hear it.
    barge_in: bool = False
    # Every sound of the timeline comes from a caller in this room (``rooms.ROOMS``), at this
    # distance (``rooms.CALLER_DISTANCES``, default near). None: as recorded, no room.
    room: str | None = None
    caller_distance: str | None = None

    def __post_init__(self) -> None:
        if self.room is not None and self.room not in ROOMS:
            raise ConfigError(f"room is one of {', '.join(ROOMS)}, not {self.room!r}")
        if self.caller_distance is not None:
            if self.caller_distance not in CALLER_DISTANCES:
                raise ConfigError(
                    f"caller_distance is one of {', '.join(CALLER_DISTANCES)}, "
                    f"not {self.caller_distance!r}"
                )
            if self.room is None:
                raise ConfigError("caller_distance needs a room")

    @classmethod
    def of(
        cls,
        name: str,
        *,
        expect: Expect | None = None,
        timeout_secs: float = DEFAULT_TIMEOUT_SECS,
        wake_word: str | None = None,
        noise: Noise | None = None,
        timeline: list[ScenarioStep] | None = None,
        barge_in: bool = False,
        room: str | None = None,
        caller_distance: str | None = None,
    ) -> SimScenario:
        """A scenario built in code, with no file. Pair it with ``run_simulation(steps=...)``
        to give the microphone's steps directly (``roark_device.audio.virtual`` steps)."""
        return cls(
            name=name,
            path=None,
            timeline=list(timeline or []),
            expect=expect or Expect(),
            wake_word=wake_word,
            noise=noise,
            timeout_secs=timeout_secs,
            barge_in=barge_in,
            room=room,
            caller_distance=caller_distance,
        )

    @property
    def needs_edge(self) -> bool:
        return any(isinstance(s, WaitStep) and s.until == "edge" for s in self.timeline)


def _fail(path: Path, message: str) -> ConfigError:
    return ConfigError(f"{path}: {message}")


def _keys(path: Path, where: str, table: dict[str, Any], allowed: set[str]) -> None:
    unknown = sorted(set(table) - allowed)
    if unknown:
        raise _fail(path, f"{where}: unknown key(s) {', '.join(unknown)}")


def _parse_text(path: Path) -> dict[str, Any]:
    text = path.read_text()
    if path.suffix in (".yaml", ".yml"):
        try:
            import yaml
        except ImportError as e:
            raise _fail(path, "YAML scenarios need PyYAML (pip install pyyaml), or use JSON") from e
        raw = yaml.safe_load(text)
    else:
        raw = json.loads(text)
    if not isinstance(raw, dict):
        raise _fail(path, "a scenario is a mapping at the top level")
    return raw


def _clip(path: Path, kind: str, value: Any) -> ClipStep:
    if isinstance(value, str):
        return ClipStep(kind, path=(path.parent / value).expanduser().resolve())
    if isinstance(value, dict):
        _keys(path, kind, value, {"say", "text", "voice", "rate", "file"})
        if "file" in value:
            return ClipStep(kind, path=(path.parent / str(value["file"])).expanduser().resolve())
        text = value.get("say") or value.get("text")
        if not isinstance(text, str) or not text:
            raise _fail(path, f"{kind}: give a WAV path, or a table with `say`")
        rate = value.get("rate")
        return ClipStep(kind, say=SayAudio(text, value.get("voice"), int(rate) if rate else None))
    raise _fail(path, f"{kind}: give a WAV path, or a table with `say`")


def _step(path: Path, i: int, raw: Any) -> ScenarioStep:
    if not isinstance(raw, dict):
        raise _fail(path, f"timeline[{i}] is not a mapping")
    kinds = [k for k in raw if k in (*CLIP_KINDS, "silence", "wait")]
    if len(kinds) != 1:
        raise _fail(path, f"timeline[{i}]: exactly one of wake, utterance, audio, silence, wait")
    kind = kinds[0]
    if kind == "silence":
        _keys(path, f"timeline[{i}]", raw, {"silence"})
        return SilenceStep(float(raw["silence"]))
    if kind == "wait":
        _keys(path, f"timeline[{i}]", raw, {"wait", "timeout_secs"})
        until = raw["wait"]
        if until not in WAITS:
            raise _fail(path, f"timeline[{i}]: wait is one of {', '.join(WAITS)}")
        return WaitStep(until, float(raw.get("timeout_secs", DEFAULT_WAIT_SECS)))
    _keys(path, f"timeline[{i}]", raw, {kind})
    return _clip(path, kind, raw[kind])


def load_scenario(path: str | Path) -> SimScenario:
    path = Path(path).expanduser().resolve()
    if not path.exists():
        raise ConfigError(f"Scenario {path} not found")
    raw = _parse_text(path)
    _keys(
        path,
        "scenario",
        raw,
        {
            "name",
            "wake_word",
            "noise",
            "timeline",
            "expect",
            "timeout_secs",
            "barge_in",
            "room",
            "caller_distance",
        },
    )
    if not isinstance(raw.get("barge_in", False), bool):
        raise _fail(path, "barge_in is true or false")
    steps = raw.get("timeline")
    if not isinstance(steps, list) or not steps:
        raise _fail(path, "timeline: a list of steps is required")
    expect_raw = raw.get("expect") or {}
    _keys(path, "expect", expect_raw, {"wake", "session", "agent_audio"})
    noise = None
    if raw.get("noise"):
        n = raw["noise"]
        _keys(path, "noise", n, {"file", "gain_db"})
        noise = Noise(
            (path.parent / str(n["file"])).expanduser().resolve(), float(n.get("gain_db", 0))
        )
    return SimScenario(
        name=str(raw.get("name") or path.stem),
        path=path,
        timeline=[_step(path, i, s) for i, s in enumerate(steps)],
        expect=Expect(**{k: bool(v) for k, v in expect_raw.items()}),
        wake_word=raw.get("wake_word"),
        noise=noise,
        timeout_secs=float(raw.get("timeout_secs", DEFAULT_TIMEOUT_SECS)),
        barge_in=raw.get("barge_in", False),
        room=raw.get("room"),
        caller_distance=raw.get("caller_distance"),
    )
