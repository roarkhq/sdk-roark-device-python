"""``roark-device eval``: run scenario files against the agent and report, with a CI exit code.

Exit codes: 0 every scenario passed; 1 one or more failed or could not run; 78 a
configuration problem (a bad scenario file, no TTS for a text turn, missing
credentials, or Roark refusing the call for good); 130 interrupted.
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import sys
from pathlib import Path
from typing import Any

from roark_device.config import DeviceConfig
from roark_device.errors import ConfigError

EXIT_OK = 0
EXIT_FAILED = 1
EXIT_CONFIG = 78
EXIT_INTERRUPTED = 130


def add_parser(sub: Any) -> None:
    p: argparse.ArgumentParser = sub.add_parser(
        "eval",
        help="run scripted conversations against the agent and report pass or fail",
        description="Each scenario is a real device call with the device tools running; "
        "it shows up in Roark as a normal call. Exit 0 when every scenario passes.",
    )
    # No audio devices: the microphone and the speaker are scripted.
    p.set_defaults(input_device=None, output_device=None)
    p.add_argument("--config", help="path to roark-device.toml")
    p.add_argument(
        "--wake-word",
        help="the engine for scenarios with wake_audio (default: the configured wake word)",
    )
    p.add_argument("-v", "--verbose", action="store_true", help="debug logging")
    p.add_argument(
        "scenarios", nargs="+", metavar="SCENARIO", help="a .toml file or a directory of them"
    )
    p.add_argument("--agent", help="the agent's id (else ROARK_AGENT_ID)")
    p.add_argument("--base-url", help="Roark's API (default https://api.roark.ai)")
    p.add_argument(
        "--tools",
        action="append",
        metavar="MODULE",
        help="device tools to offer, on top of roark-device.toml's (repeatable)",
    )
    p.add_argument(
        "--session-tools",
        action="store_true",
        help="send the --tools with each call (up to 64, full JSON Schema), "
        "for an agent whose deviceToolSource is DEVICE",
    )
    p.add_argument(
        "-k", "--only", metavar="TEXT", help="run the scenarios whose name or file contains TEXT"
    )
    p.add_argument(
        "--half-duplex",
        action="store_true",
        help="mute the scripted microphone while the agent speaks (default: full duplex)",
    )
    p.add_argument("--json", metavar="PATH", help="write the JSON report here ('-' for stdout)")
    p.add_argument("--junit", metavar="PATH", help="write a JUnit XML report here")
    p.add_argument("--save-audio", metavar="DIR", help="keep each scenario's agent audio as a WAV")
    p.add_argument(
        "--fail-fast", action="store_true", help="stop at the first scenario that does not pass"
    )
    p.add_argument(
        "--tts",
        default="auto",
        choices=("auto", "say", "espeak-ng", "espeak", "off"),
        help="local TTS for text turns (auto: say on macOS, else espeak-ng or espeak)",
    )
    p.add_argument("--tts-voice", help="the TTS voice (say -v / espeak-ng -v)")
    p.add_argument(
        "--tts-command",
        metavar="CMD",
        help="render text with this command instead: {out} is the WAV to write, "
        "{text} the text (also on stdin)",
    )
    p.add_argument(
        "--check",
        action="store_true",
        help="check the scenarios, render their text and test any wake audio, without a call",
    )


def _quiet_logs(verbose: bool) -> None:
    # The eval prints its own lines per turn; keep the SDK's to warnings unless -v.
    if not verbose:
        for name in ("roark_device", "aiortc", "aioice"):
            logging.getLogger(name).setLevel(logging.WARNING)


def run(args: argparse.Namespace, config: DeviceConfig) -> int:
    from roark_device.builtin_tools import builtin_tools
    from roark_device.cli import build_wake_word, check_wake_word
    from roark_device.evals import prepare, run_suite, wake_word_heard
    from roark_device.evals.report import to_json, to_junit, to_text
    from roark_device.evals.scenario import load_scenarios
    from roark_device.evals.speech import Speaker
    from roark_device.tool_loader import load_all, tool_limit

    _quiet_logs(args.verbose)
    scenarios = load_scenarios(args.scenarios, only=args.only)
    tools = load_all(config.tools, config, max_tools=tool_limit(config))
    tools.defaults = builtin_tools()  # a device answers the built-ins its tools leave out
    for scenario in scenarios:
        for expected in scenario.expect.tools:
            if tools.resolve(expected.name) is None and expected.times != 0:
                loaded = ", ".join(t.name for t in [*tools.tools, *tools.default_tools]) or "none"
                raise ConfigError(
                    f"{scenario.path}: expects device tool {expected.name!r}, which is not "
                    f"loaded (loaded: {loaded}; add it with --tools or tools = [...])"
                )
    speaker = Speaker(args.tts, voice=args.tts_voice, command=args.tts_command)
    prepared = [prepare(s, speaker) for s in scenarios]

    engine = None
    if any(p.wake is not None for p in prepared):
        if config.wake_word in ("push-to-talk", "push_to_talk", "ptt"):
            raise ConfigError("wake_audio needs a wake-word engine; wake_word is push-to-talk")
        check_wake_word(config)
        engine = build_wake_word(config, keyboard=False)

    if args.check:
        for p in prepared:
            print(f"{p.scenario.name}  ({p.scenario.path})")
            if p.wake is not None:
                assert engine is not None
                heard = wake_word_heard(engine, p.wake)
                print(f"  wake audio: {'heard' if heard else 'NOT heard'} by {engine.name}")
                if not heard:
                    raise ConfigError(
                        f"{p.scenario.path}: {engine.name} does not fire on {p.scenario.wake_audio}"
                    )
            for turn, pcm, (source, path) in zip(p.scenario.turns, p.turns, p.sources, strict=True):
                print(f"  turn {turn.index}: {pcm.size / 16_000:.1f}s {source} {path}")
        names = ", ".join(t.name for t in tools.tools) or "none"
        print(f"{len(prepared)} scenario(s) ready. Device tools: {names}")
        return EXIT_OK

    config.require_credentials()
    save_audio = Path(args.save_audio) if args.save_audio else None
    suite = asyncio.run(
        run_suite(
            prepared,
            config,
            tools=tools.tools,
            half_duplex=args.half_duplex,
            wake_word=engine,
            save_audio=save_audio,
            fail_fast=args.fail_fast,
        )
    )
    if args.json == "-":
        print(to_json(suite))
    elif args.json:
        Path(args.json).write_text(to_json(suite) + "\n")
    if args.junit:
        Path(args.junit).write_text(to_junit(suite))
    print(to_text(suite), file=sys.stderr if args.json == "-" else sys.stdout, flush=True)
    if suite.interrupted:
        return EXIT_INTERRUPTED
    if suite.config_refusal:
        return EXIT_CONFIG
    return EXIT_OK if suite.ok else EXIT_FAILED
