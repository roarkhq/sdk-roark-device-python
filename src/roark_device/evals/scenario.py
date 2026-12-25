"""Eval scenarios: one TOML file per scripted conversation, with what it should produce.

    name = "Weather in Valletta"
    wake_audio = "audio/hey_jarvis.wav"   # optional: say the real wake word first

    [[turns]]
    say = "What's the weather like in Valletta?"     # rendered by a local TTS

    [[turns]]
    audio = "audio/goodbye.wav"                      # or a recording (16-bit PCM WAV)
    say = "Thanks, goodbye."                         # the text, for the report

    [expect]
    max_duration_secs = 90
    agent_says = ["Valletta"]
    agent_matches = ['\\d+ ?(degrees|°)']

    [[expect.tools]]
    name = "get_weather"
    args = { location = "Valletta" }

Paths are relative to the scenario file. Unknown keys are refused, so a typo in an
expectation cannot silently pass.
"""

from __future__ import annotations

import re
import tomllib
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, NoReturn

from roark_device.errors import ConfigError

# What the eval counts as a normal end unless a scenario says otherwise: the agent
# ended the call, the session ended, the user said a stop phrase, or the eval hung up
# once the agent had answered the last turn.
HUNG_UP = "hung_up"
DEFAULT_END_REASONS: tuple[str, ...] = ("agent_ended", "session_ended", "stop_phrase", HUNG_UP)
END_REASONS: frozenset[str] = frozenset(
    {
        *DEFAULT_END_REASONS,
        "silence_timeout",
        "max_duration",
        "connection_lost",
        "connect_timeout",
        "error",
    }
)

# Pacing defaults; each can be set per scenario.
DEFAULT_TIMEOUT_SECS = 180.0  # the call is ended after this long, whatever is happening
DEFAULT_FIRST_TURN_WAIT_SECS = 8.0  # the user speaks first if the agent has not greeted by then
DEFAULT_AGENT_QUIET_SECS = 1.5  # the agent's turn is over after this long without its voice
DEFAULT_REPLY_TIMEOUT_SECS = (
    20.0  # a turn the agent has not started answering by then is unanswered
)


@dataclass(frozen=True)
class Turn:
    """One thing the user says: a recording, a text to render, or both (the recording wins)."""

    index: int
    audio: Path | None = None
    say: str | None = None
    agent_says: tuple[str, ...] = ()

    @property
    def label(self) -> str:
        if self.say:
            return self.say
        return self.audio.name if self.audio else f"turn {self.index}"


@dataclass(frozen=True)
class ToolExpectation:
    """A device tool the agent should call: by name, with arguments that include ``args``."""

    name: str
    args: dict[str, Any] = field(default_factory=dict)
    times: int | None = None  # exactly this many matching calls; None means at least one
    ok: bool = True  # the matching calls answered without an error (False: with one)

    def describe(self) -> str:
        args = f" with {self.args}" if self.args else ""
        return f"{self.name}{args}"


@dataclass(frozen=True)
class Expectations:
    end_reasons: tuple[str, ...] = DEFAULT_END_REASONS
    max_duration_secs: float | None = None
    agent_says: tuple[str, ...] = ()
    agent_matches: tuple[re.Pattern[str], ...] = ()
    agent_never_says: tuple[str, ...] = ()
    every_turn_answered: bool = True
    tools: tuple[ToolExpectation, ...] = ()
    forbid_tools: tuple[str, ...] = ()
    only_listed_tools: bool = False


@dataclass(frozen=True)
class Scenario:
    name: str
    path: Path
    turns: tuple[Turn, ...]
    expect: Expectations = field(default_factory=Expectations)
    description: str | None = None
    wake_audio: Path | None = None
    hang_up: bool = True
    timeout_secs: float = DEFAULT_TIMEOUT_SECS
    first_turn_wait_secs: float = DEFAULT_FIRST_TURN_WAIT_SECS
    agent_quiet_secs: float = DEFAULT_AGENT_QUIET_SECS
    reply_timeout_secs: float = DEFAULT_REPLY_TIMEOUT_SECS


_TOP = {
    "name",
    "description",
    "wake_audio",
    "hang_up",
    "timeout_secs",
    "first_turn_wait_secs",
    "agent_quiet_secs",
    "reply_timeout_secs",
    "turns",
    "expect",
}
_TURN = {"audio", "say", "agent_says"}
_EXPECT = {
    "end_reason",
    "max_duration_secs",
    "agent_says",
    "agent_matches",
    "agent_never_says",
    "every_turn_answered",
    "tools",
    "forbid_tools",
    "only_listed_tools",
}
_TOOL = {"name", "args", "times", "ok"}


class _Reader:
    """Typed reads from one table, each error naming the file and the key."""

    def __init__(self, path: Path, where: str, table: Any, allowed: set[str]) -> None:
        self.path = path
        self.where = where
        if not isinstance(table, dict):
            self.fail(f"{where or 'the file'} must be a table")
        unknown = sorted(set(table) - allowed)
        if unknown:
            self.fail(f"unknown key(s) {', '.join(unknown)} in {where or 'the file'}")
        self.table: dict[str, Any] = table

    def fail(self, message: str) -> NoReturn:
        raise ConfigError(f"{self.path}: {message}")

    def key(self, name: str) -> str:
        return f"{self.where}.{name}" if self.where else name

    def text(self, name: str) -> str | None:
        value = self.table.get(name)
        if value is not None and not isinstance(value, str):
            self.fail(f"{self.key(name)} must be a string")
        return value

    def flag(self, name: str, default: bool) -> bool:
        value = self.table.get(name, default)
        if not isinstance(value, bool):
            self.fail(f"{self.key(name)} must be true or false")
        return bool(value)

    def secs(self, name: str, default: float | None) -> float | None:
        value = self.table.get(name, default)
        if value is None:
            return None
        if isinstance(value, bool) or not isinstance(value, int | float) or value <= 0:
            self.fail(f"{self.key(name)} must be a positive number of seconds")
        return float(value)

    def strings(self, name: str) -> tuple[str, ...]:
        value = self.table.get(name, [])
        if isinstance(value, str):
            value = [value]
        if not isinstance(value, list) or not all(isinstance(v, str) and v for v in value):
            self.fail(f"{self.key(name)} must be a string or a list of strings")
        return tuple(value)

    def path_of(self, name: str) -> Path | None:
        value = self.text(name)
        if value is None:
            return None
        found = Path(value).expanduser()
        if not found.is_absolute():
            found = self.path.parent / found
        if not found.is_file():
            self.fail(f"{self.key(name)}: {found} not found")
        return found


def _required(secs: float | None) -> float:
    assert secs is not None
    return secs


def load_scenario(path: str | Path) -> Scenario:
    """Read and check one scenario file. Raises ConfigError naming the file and the problem."""
    path = Path(path)
    try:
        raw = tomllib.loads(path.read_text())
    except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError) as e:
        raise ConfigError(f"Cannot read scenario {path}: {e}") from e
    top = _Reader(path, "", raw, _TOP)

    raw_turns = raw.get("turns")
    if not isinstance(raw_turns, list) or not raw_turns:
        top.fail("needs at least one [[turns]] entry")
    turns = []
    for i, entry in enumerate(raw_turns, start=1):
        turn = _Reader(path, f"turns[{i}]", entry, _TURN)
        audio = turn.path_of("audio")
        say = turn.text("say")
        if audio is None and not (say and say.strip()):
            turn.fail(f"turns[{i}] needs audio (a WAV file) or say (text to speak)")
        turns.append(
            Turn(
                index=i,
                audio=audio,
                say=say.strip() if say else None,
                agent_says=turn.strings("agent_says"),
            )
        )

    expect = Expectations()
    if "expect" in raw:
        expect = _expectations(_Reader(path, "expect", raw["expect"], _EXPECT))

    return Scenario(
        name=top.text("name") or path.stem,
        path=path,
        turns=tuple(turns),
        expect=expect,
        description=top.text("description"),
        wake_audio=top.path_of("wake_audio"),
        hang_up=top.flag("hang_up", True),
        timeout_secs=_required(top.secs("timeout_secs", DEFAULT_TIMEOUT_SECS)),
        first_turn_wait_secs=_required(
            top.secs("first_turn_wait_secs", DEFAULT_FIRST_TURN_WAIT_SECS)
        ),
        agent_quiet_secs=_required(top.secs("agent_quiet_secs", DEFAULT_AGENT_QUIET_SECS)),
        reply_timeout_secs=_required(top.secs("reply_timeout_secs", DEFAULT_REPLY_TIMEOUT_SECS)),
    )


def _expectations(r: _Reader) -> Expectations:
    reasons = r.strings("end_reason") or DEFAULT_END_REASONS
    bad = sorted(set(reasons) - END_REASONS)
    if bad:
        r.fail(
            f"expect.end_reason: unknown {', '.join(bad)} (one of {', '.join(sorted(END_REASONS))})"
        )
    patterns = []
    for text in r.strings("agent_matches"):
        try:
            patterns.append(re.compile(text, re.IGNORECASE))
        except re.error as e:
            r.fail(f"expect.agent_matches: {text!r} is not a valid regex: {e}")
    raw_tools = r.table.get("tools", [])
    if not isinstance(raw_tools, list):
        r.fail("expect.tools must be a list of [[expect.tools]] tables")
    tools = []
    for i, entry in enumerate(raw_tools, start=1):
        t = _Reader(r.path, f"expect.tools[{i}]", entry, _TOOL)
        name = t.text("name")
        if not name:
            t.fail(f"expect.tools[{i}] needs a name")
        args = t.table.get("args", {})
        if not isinstance(args, dict):
            t.fail(f"expect.tools[{i}].args must be a table")
        times = t.table.get("times")
        if times is not None and (
            isinstance(times, bool) or not isinstance(times, int) or times < 0
        ):
            t.fail(f"expect.tools[{i}].times must be a whole number, 0 or more")
        tools.append(ToolExpectation(name=name, args=args, times=times, ok=t.flag("ok", True)))
    return Expectations(
        end_reasons=reasons,
        max_duration_secs=r.secs("max_duration_secs", None),
        agent_says=r.strings("agent_says"),
        agent_matches=tuple(patterns),
        agent_never_says=r.strings("agent_never_says"),
        every_turn_answered=r.flag("every_turn_answered", True),
        tools=tuple(tools),
        forbid_tools=r.strings("forbid_tools"),
        only_listed_tools=r.flag("only_listed_tools", False),
    )


# Files in a scenario directory that are not scenarios.
_NOT_SCENARIOS = {"roark-device.toml", "pyproject.toml"}


def find_scenarios(targets: Iterable[str | Path]) -> list[Path]:
    """Scenario files from files and directories (each directory's ``*.toml``, sorted)."""
    found: list[Path] = []
    for target in targets:
        path = Path(target).expanduser()
        if path.is_dir():
            found.extend(p for p in sorted(path.glob("*.toml")) if p.name not in _NOT_SCENARIOS)
        elif path.is_file():
            found.append(path)
        else:
            raise ConfigError(f"No scenario file or directory at {path}")
    if not found:
        raise ConfigError("No scenarios: pass .toml files or a directory holding them")
    return found


def load_scenarios(targets: Iterable[str | Path], only: str | None = None) -> list[Scenario]:
    """Every scenario under ``targets``; ``only`` keeps those whose name or file contains it."""
    scenarios = [load_scenario(p) for p in find_scenarios(targets)]
    if only:
        needle = only.lower()
        scenarios = [
            s for s in scenarios if needle in s.name.lower() or needle in s.path.stem.lower()
        ]
        if not scenarios:
            raise ConfigError(f"No scenario matches {only!r}")
    names = [s.name for s in scenarios]
    dupes = sorted({n for n in names if names.count(n) > 1})
    if dupes:
        raise ConfigError(f"Two scenarios share a name: {', '.join(dupes)}")
    return scenarios
