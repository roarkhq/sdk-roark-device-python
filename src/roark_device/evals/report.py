"""A suite's results three ways: JSON for machines, text for people, JUnit XML for CI."""

from __future__ import annotations

import dataclasses
import json
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from typing import Any

from roark_device._version import __version__
from roark_device.evals.runner import ScenarioResult

REPORT_VERSION = 1


@dataclass
class SuiteResult:
    agent_id: str
    base_url: str
    started_at: str  # ISO 8601, UTC
    half_duplex: bool
    scenarios: list[ScenarioResult] = field(default_factory=list)
    duration_secs: float = 0.0
    # Why the suite stopped before its last scenario, if it did.
    aborted: str | None = None
    # The suite stopped on a refusal only a configuration change fixes.
    config_refusal: bool = False
    interrupted: bool = False

    def count(self, status: str) -> int:
        return sum(s.status == status for s in self.scenarios)

    @property
    def ok(self) -> bool:
        return (
            bool(self.scenarios)
            and all(s.passed for s in self.scenarios)
            and not self.aborted
            and not self.interrupted
        )


def to_dict(suite: SuiteResult) -> dict[str, Any]:
    scenarios = []
    for s in suite.scenarios:
        item = dataclasses.asdict(s)
        item["passed"] = s.passed
        for call, raw in zip(s.tool_calls, item["tool_calls"], strict=True):
            raw["ok"] = call.ok
        scenarios.append(item)
    return {
        "report_version": REPORT_VERSION,
        "roark_device_version": __version__,
        "agent_id": suite.agent_id,
        "base_url": suite.base_url,
        "started_at": suite.started_at,
        "duration_secs": round(suite.duration_secs, 3),
        "half_duplex": suite.half_duplex,
        "ok": suite.ok,
        "passed": suite.count("passed"),
        "failed": suite.count("failed"),
        "errors": suite.count("error"),
        "aborted": suite.aborted,
        "config_refusal": suite.config_refusal,
        "interrupted": suite.interrupted,
        "scenarios": scenarios,
    }


def to_json(suite: SuiteResult) -> str:
    return json.dumps(to_dict(suite), indent=2, ensure_ascii=False)


_MARK = {"passed": "PASS", "failed": "FAIL", "error": "ERROR"}


def _short(value: Any, limit: int = 100) -> str:
    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
    text = " ".join(text.split())
    return text if len(text) <= limit else text[: limit - 1] + "…"


def scenario_lines(s: ScenarioResult) -> list[str]:
    """One scenario's block of the text report."""
    head = f"{_MARK[s.status]:<5} {s.name}"
    if s.status != "error" or s.conversation_id:
        reason = (s.end_reason or "?").replace("_", " ")
        head += f"  ({s.duration_secs:.0f}s, {reason})"
    lines = [head]
    if s.error:
        lines.append(f"      {s.error}")
    if s.conversation_id:
        lines.append(f"      conversation {s.conversation_id}")
    if s.url:
        lines.append(f"      {s.url}")
    for t in s.turns:
        if t.played and t.reply_latency_ms is not None:
            lines.append(f"      turn {t.index}: answered after {t.reply_latency_ms} ms")
    for c in s.tool_calls:
        outcome = f"error {_short(c.error)}" if c.error else _short(c.result or "")
        lines.append(
            f"      tool {c.name} {_short(c.arguments, 80)} → {outcome} ({c.handler_ms} ms)"
        )
    for check in s.checks:
        if not check.passed:
            lines.append(f"      ✗ {check.name}" + (f": {check.detail}" if check.detail else ""))
    if s.agent_audio:
        lines.append(f"      agent audio: {s.agent_audio}")
    return lines


def to_text(suite: SuiteResult) -> str:
    out = []
    for s in suite.scenarios:
        out.extend(scenario_lines(s))
    summary = (
        f"{suite.count('passed')} passed, {suite.count('failed')} failed, "
        f"{suite.count('error')} errors in {suite.duration_secs:.0f}s"
    )
    if suite.aborted:
        summary += f"; stopped early: {suite.aborted}"
    elif suite.interrupted:
        summary += "; interrupted"
    out.extend(["", summary])
    return "\n".join(out)


def to_junit(suite: SuiteResult) -> str:
    """JUnit XML, one testcase per scenario, for CI test reporters."""
    root = ET.Element(
        "testsuite",
        name="roark-device eval",
        tests=str(len(suite.scenarios)),
        failures=str(suite.count("failed")),
        errors=str(suite.count("error")),
        time=f"{suite.duration_secs:.3f}",
        timestamp=suite.started_at,
    )
    for s in suite.scenarios:
        case = ET.SubElement(
            root, "testcase", name=s.name, classname=s.file, time=f"{s.duration_secs:.3f}"
        )
        if s.status == "error":
            ET.SubElement(case, "error", message=s.error or "error").text = s.error
        elif s.status == "failed":
            failed = [c for c in s.checks if not c.passed]
            message = "; ".join(f"{c.name}: {c.detail}" if c.detail else c.name for c in failed)
            ET.SubElement(case, "failure", message=message).text = "\n".join(scenario_lines(s))
        ET.SubElement(case, "system-out").text = "\n".join(
            [*(f"{line.role}: {line.text}" for line in s.transcript), *([s.url] if s.url else [])]
        )
    ET.indent(root)
    return ET.tostring(root, encoding="unicode", xml_declaration=True) + "\n"
