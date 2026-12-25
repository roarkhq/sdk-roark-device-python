"""Scripted conversations against your agent, from the device: ``roark-device eval``.

Each scenario is a real device call (the mint, WebRTC, the data channel, the device
tools really running), so it lands in Roark as a normal call that collectors and
reports score. Locally, each scenario passes or fails on its own expectations.
See ``roark_device.evals.scenario`` for the file format.
"""

from __future__ import annotations

import asyncio
import contextlib
import signal
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from roark_device.config import DeviceConfig
from roark_device.errors import RoarkApiError, SessionJoinError, describe
from roark_device.evals.checks import evaluate, judge
from roark_device.evals.report import SuiteResult, scenario_lines, to_json, to_junit, to_text
from roark_device.evals.runner import (
    PreparedScenario,
    ScenarioResult,
    ScriptedMicrophone,
    prepare,
    run_scenario,
    wake_word_heard,
)
from roark_device.evals.scenario import Scenario, load_scenario, load_scenarios
from roark_device.evals.speech import Speaker
from roark_device.tools import Tool
from roark_device.wakeword.base import WakeWordEngine

__all__ = [
    "PreparedScenario",
    "Scenario",
    "ScenarioResult",
    "ScriptedMicrophone",
    "Speaker",
    "SuiteResult",
    "evaluate",
    "judge",
    "load_scenario",
    "load_scenarios",
    "prepare",
    "run_scenario",
    "run_suite",
    "to_json",
    "to_junit",
    "to_text",
    "wake_word_heard",
]


async def run_suite(
    prepared: list[PreparedScenario],
    config: DeviceConfig,
    *,
    tools: list[Tool],
    half_duplex: bool = False,
    wake_word: WakeWordEngine | None = None,
    save_audio: Path | None = None,
    fail_fast: bool = False,
    echo: bool = True,
    **device_kwargs: Any,
) -> SuiteResult:
    """Run each scenario in turn, one call each, and judge it.

    A configuration refusal from Roark (device sessions off, a bad key, an unknown
    agent) stops the suite, since every later scenario would be refused the same
    way; it is recorded as ``aborted``, with ``config_refusal`` set.
    """
    from roark_device.errors import is_config_refusal

    suite = SuiteResult(
        agent_id=config.agent_id or "",
        base_url=config.base_url,
        started_at=datetime.now(UTC).isoformat(timespec="seconds"),
        half_duplex=half_duplex,
    )
    started = time.monotonic()
    loop = asyncio.get_running_loop()
    current: list[asyncio.Task[ScenarioResult]] = []

    def interrupt() -> None:
        suite.interrupted = True
        for task in current:
            task.cancel()

    for sig in (signal.SIGINT, signal.SIGTERM):
        with contextlib.suppress(NotImplementedError, RuntimeError):
            loop.add_signal_handler(sig, interrupt)
    try:
        for i, item in enumerate(prepared, start=1):
            if suite.interrupted:
                break
            if echo:
                print(f"[{i}/{len(prepared)}] {item.scenario.name}", file=sys.stderr, flush=True)
            task = asyncio.create_task(
                run_scenario(
                    item,
                    config,
                    tools=tools,
                    half_duplex=half_duplex,
                    wake_word=wake_word,
                    save_audio=save_audio,
                    echo=echo,
                    **device_kwargs,
                )
            )
            current[:] = [task]
            try:
                result = await task
            except asyncio.CancelledError:
                break
            except (RoarkApiError, SessionJoinError) as e:
                suite.aborted = describe(e)
                suite.config_refusal = is_config_refusal(e)
                break
            finally:
                current.clear()
            judge(item.scenario, result)
            suite.scenarios.append(result)
            if echo:
                print(scenario_lines(result)[0], file=sys.stderr, flush=True)
            if fail_fast and not result.passed:
                suite.aborted = f"--fail-fast after {item.scenario.name!r}"
                break
    finally:
        for sig in (signal.SIGINT, signal.SIGTERM):
            with contextlib.suppress(NotImplementedError, RuntimeError):
                loop.remove_signal_handler(sig)
        suite.duration_secs = time.monotonic() - started
    return suite
