"""A scenario's expectations against what its call produced: one named pass or fail each.

Text checks run on the agent's final transcript lines, compared the way stop phrases
are: case-insensitive, punctuation as spaces. ``agent_matches`` regexes run on the
raw text, case-insensitively. Tool arguments match when every key in ``args`` is in
the call with an equal value; strings compare case-insensitively and trimmed, and
keys the scenario does not mention are ignored.
"""

from __future__ import annotations

import json
from typing import Any

from roark_device.call import _normalise
from roark_device.evals.runner import Check, ScenarioResult, ToolRoundTrip
from roark_device.evals.scenario import Scenario, ToolExpectation


def _text(value: str) -> str:
    return _normalise(value.replace("\u2019", "'").replace("\u2018", "'"))


def says(haystack: str, phrase: str) -> bool:
    wanted = _text(phrase)
    return bool(wanted) and f" {wanted} " in f" {_text(haystack)} "


def matches(expected: Any, actual: Any) -> bool:
    """Whether ``actual`` has everything ``expected`` asks for (see the module docstring)."""
    if isinstance(expected, dict):
        return isinstance(actual, dict) and all(
            k in actual and matches(v, actual[k]) for k, v in expected.items()
        )
    if isinstance(expected, list):
        return (
            isinstance(actual, list)
            and len(actual) == len(expected)
            and all(matches(e, a) for e, a in zip(expected, actual, strict=True))
        )
    if isinstance(expected, str):
        return isinstance(actual, str) and expected.strip().casefold() == actual.strip().casefold()
    if isinstance(expected, bool) or isinstance(actual, bool):
        return expected is actual
    if isinstance(expected, int | float) and isinstance(actual, int | float):
        return float(expected) == float(actual)
    return bool(expected == actual)


def _quote(text: str, limit: int = 160) -> str:
    text = " ".join(text.split())
    return json.dumps(text if len(text) <= limit else text[: limit - 1] + "…", ensure_ascii=False)


def _calls_of(expectation: ToolExpectation, calls: list[ToolRoundTrip]) -> list[ToolRoundTrip]:
    return [
        c for c in calls if c.name == expectation.name and matches(expectation.args, c.arguments)
    ]


def _tool_check(expectation: ToolExpectation, calls: list[ToolRoundTrip]) -> Check:
    name = f"tool {expectation.describe()}"
    matching = _calls_of(expectation, calls)
    if expectation.times is not None and len(matching) != expectation.times:
        return Check(name, False, f"called {len(matching)} times, expected {expectation.times}")
    if expectation.times is None and not matching:
        same_name = [c for c in calls if c.name == expectation.name]
        if same_name:
            got = "; ".join(json.dumps(c.arguments, ensure_ascii=False) for c in same_name)
            return Check(name, False, f"called, but with other arguments: {got}")
        return Check(name, False, "never called")
    if not matching:
        return Check(name, True, "not called, as expected")
    if expectation.ok:
        failed = [c for c in matching if not c.ok]
        if failed:
            return Check(name, False, f"answered an error: {failed[0].error}")
    elif all(c.ok for c in matching):
        return Check(name, False, "answered without an error; the scenario expects one")
    return Check(name, True, f"called {len(matching)} time{'s' * (len(matching) != 1)}")


def evaluate(scenario: Scenario, result: ScenarioResult) -> list[Check]:
    """Every check of ``scenario`` against ``result``, in a stable order."""
    expect = scenario.expect
    checks = [Check("connected", result.connected, "" if result.connected else "never connected")]
    reason = result.end_reason or "none"
    checks.append(
        Check(
            "end reason",
            reason in expect.end_reasons,
            reason
            if reason in expect.end_reasons
            else f"{reason}, expected {' or '.join(expect.end_reasons)}",
        )
    )
    played = sum(t.played for t in result.turns)
    checks.append(
        Check(
            "every turn played",
            played == len(result.turns),
            f"{played} of {len(result.turns)}"
            + ("" if played == len(result.turns) else f" (the call ended: {reason})"),
        )
    )
    if expect.every_turn_answered:
        missed = [t.index for t in result.turns if t.answered is False]
        checks.append(
            Check(
                "every turn answered",
                not missed,
                f"no answer to turn {', '.join(map(str, missed))} within "
                f"{scenario.reply_timeout_secs:g}s"
                if missed
                else "",
            )
        )
    if expect.max_duration_secs is not None:
        checks.append(
            Check(
                f"under {expect.max_duration_secs:g}s",
                result.duration_secs <= expect.max_duration_secs,
                f"{result.duration_secs:.1f}s",
            )
        )
    agent = result.agent_text()
    for phrase in expect.agent_says:
        found = says(agent, phrase)
        checks.append(
            Check(
                f"agent says {_quote(phrase)}",
                found,
                "" if found else "not in the agent's transcript",
            )
        )
    for pattern in expect.agent_matches:
        hit = pattern.search(agent)
        checks.append(
            Check(
                f"agent matches /{pattern.pattern}/",
                hit is not None,
                _quote(hit.group(0)) if hit else "no match in the agent's transcript",
            )
        )
    for phrase in expect.agent_never_says:
        found = says(agent, phrase)
        checks.append(
            Check(f"agent never says {_quote(phrase)}", not found, "said it" if found else "")
        )
    for turn in scenario.turns:
        reply = result.agent_text(turn.index)
        for phrase in turn.agent_says:
            found = says(reply, phrase)
            checks.append(
                Check(
                    f"turn {turn.index}: agent says {_quote(phrase)}",
                    found,
                    "" if found else f"the reply was {_quote(reply) if reply else 'empty'}",
                )
            )
    for expectation in expect.tools:
        checks.append(_tool_check(expectation, result.tool_calls))
    called = [c.name for c in result.tool_calls]
    for name in expect.forbid_tools:
        n = called.count(name)
        checks.append(Check(f"never calls {name}", n == 0, f"called {n} times" if n else ""))
    if expect.only_listed_tools:
        listed = {t.name for t in expect.tools}
        extra = sorted({str(n) for n in called if n not in listed})
        checks.append(
            Check(
                "only the listed tools",
                not extra,
                f"also called {', '.join(extra)}" if extra else "",
            )
        )
    return checks


def judge(scenario: Scenario, result: ScenarioResult) -> ScenarioResult:
    """Apply the checks and set the status: error (the call never ran), failed or passed."""
    if result.error is not None:
        result.status = "error"
        return result
    result.checks = evaluate(scenario, result)
    result.status = "passed" if all(c.passed for c in result.checks) else "failed"
    return result
