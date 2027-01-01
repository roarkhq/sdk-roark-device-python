"""``python -m roark_device.simulate``: the device, headless, on a scenario's audio.

    python -m roark_device.simulate --scenario sim/scenarios/positive.yaml --offline
    python -m roark_device.simulate --scenario sim/scenarios/positive.yaml \\
        --edge-url wss://edge.example/v1/device/connect \\
        --edge-ticket-cmd 'python3 mint.py --device {device_id}'

Writes ``summary.json``, ``mic.wav`` (what the microphone heard) and ``speaker.wav`` (what the
device played) into ``--out`` (default ``sim-runs/<scenario>-<time>``). Exit code 0 when every
expectation held, 1 when one did not, 78 on a configuration problem.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from roark_device.config import load_config
from roark_device.errors import ConfigError
from roark_device.simulate.profiles import PROFILES

EXIT_CONFIG = 78


def ticket_source(command: str, edge_url: str, ice_servers: list[dict[str, Any]]) -> Any:
    """Tickets from a command: it prints a token, or JSON with ``token``/``connectionToken``
    (and optionally ``edgeUrl``, ``iceServers``). ``{device_id}`` in it is replaced. The token
    is never logged."""
    from roark_device.edge import EdgeTicket

    def run(device_id: str) -> EdgeTicket:
        argv = [a.replace("{device_id}", device_id) for a in shlex.split(command)]
        out = subprocess.run(argv, check=True, capture_output=True, text=True, timeout=30).stdout
        text = out.strip()
        url, servers = edge_url, ice_servers
        if text.startswith("{"):
            data = json.loads(text)
            token = data.get("token") or data.get("connectionToken")
            url = data.get("edgeUrl") or url
            servers = data.get("iceServers") or servers
        else:
            token = text.splitlines()[-1].strip() if text else ""
        if not token:
            raise ConfigError("--edge-ticket-cmd printed no token")
        if not url:
            raise ConfigError("no edge URL: pass --edge-url")
        return EdgeTicket(token, url, servers)

    return run


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m roark_device.simulate", description=__doc__.split("\n\n")[0]
    )
    p.add_argument("--scenario", required=True, help="a scenario file (.yaml or .json)")
    p.add_argument("--out", help="output directory (default sim-runs/<scenario>-<time>)")
    p.add_argument("--config", help="path to roark-device.toml (default: the usual lookup)")
    p.add_argument(
        "--offline", action="store_true", help="wake loop only: no network, no credentials"
    )
    p.add_argument("--agent", help="the agent's id (else ROARK_AGENT_ID)")
    p.add_argument("--base-url", help="Roark's API")
    p.add_argument(
        "--persistent", action="store_true", help="persistent mode: calls go over the device edge"
    )
    p.add_argument(
        "--edge-url",
        default=os.environ.get("ROARK_SIM_EDGE_URL"),
        help="the edge's websocket URL, for --edge-ticket-cmd (else $ROARK_SIM_EDGE_URL)",
    )
    p.add_argument(
        "--edge-ticket-cmd",
        default=os.environ.get("ROARK_SIM_EDGE_TICKET_CMD"),
        help="a command that prints a single-use edge token ({device_id} is replaced); implies "
        "--persistent (else $ROARK_SIM_EDGE_TICKET_CMD)",
    )
    p.add_argument(
        "--ice-server",
        action="append",
        default=[u for u in os.environ.get("ROARK_SIM_ICE_SERVERS", "").split(",") if u],
        help="STUN/TURN URL for the edge link (repeatable; else $ROARK_SIM_ICE_SERVERS, "
        "comma-separated)",
    )
    p.add_argument("--device-id", help="the device id on the edge (default sim-<random>)")
    p.add_argument(
        "--profile",
        choices=sorted(PROFILES),
        help="the hardware to simulate: its audio rates, duplex and echo (default: the config's)",
    )
    p.add_argument(
        "--full-duplex", action="store_true", help="keep the mic open while the agent speaks"
    )
    p.add_argument("-v", "--verbose", action="store_true", help="debug logging")
    return p


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    from roark_device.cli import _setup_logging
    from roark_device.simulate.runner import run_simulation
    from roark_device.simulate.scenario import load_scenario

    try:
        scenario = load_scenario(args.scenario)
        overrides: dict[str, Any] = {"agent_id": args.agent, "base_url": args.base_url}
        if args.persistent or args.edge_ticket_cmd:
            overrides["persistent"] = True
        if args.full_duplex and args.profile:
            raise ConfigError("--full-duplex and --profile: the profile sets the duplex")
        if args.full_duplex:
            overrides["half_duplex"] = False
        if args.device_id:
            overrides["device_id"] = args.device_id
        config = load_config(args.config, **overrides)
        config.tools = []
        tickets: Any = None
        if args.edge_ticket_cmd and not args.offline:
            config.device_id = config.device_id or f"sim-device-{os.urandom(4).hex()}"
            servers = [{"urls": u} for u in args.ice_server]
            make = ticket_source(args.edge_ticket_cmd, args.edge_url or "", servers)
            device_id = config.device_id

            async def tickets() -> Any:
                return await asyncio.to_thread(make, device_id)

            if not config.api_key:
                config.api_key = "edge-dev-token"  # the edge authenticates with the ticket
            if not config.agent_id:
                config.agent_id = "edge-bench"
        _setup_logging("DEBUG" if args.verbose else config.log_level)
        if not args.verbose:
            # ICE's candidate checks are logged at INFO: dozens of lines per connect.
            for name in ("aioice", "aiortc"):
                logging.getLogger(name).setLevel(logging.WARNING)
        stamp = time.strftime("%Y%m%d-%H%M%S")
        safe = "".join(c if c.isalnum() or c in "-_" else "-" for c in scenario.name)
        out = Path(args.out) if args.out else Path("sim-runs") / f"{safe}-{stamp}"
        outcome = asyncio.run(
            run_simulation(
                scenario,
                config,
                out,
                offline=args.offline,
                edge_tickets=tickets,
                cache=Path("sim-runs") / ".say-cache",
                profile=args.profile,
            )
        )
    except ConfigError as e:
        print(f"Configuration: {e}", file=sys.stderr)
        return EXIT_CONFIG
    except KeyboardInterrupt:
        return 130
    print_summary(outcome.summary)
    return 0 if outcome.passed else 1


def print_summary(s: dict[str, Any]) -> None:
    say = print
    say("")
    say(f"{'PASS' if s['passed'] else 'FAIL'}  {s['scenario']}  ({s['mode']})")
    for name, c in s["checks"].items():
        mark = "skip" if c.get("skipped") else ("ok  " if c["passed"] else "FAIL")
        say(f"  {mark} {name}: expected {c['expected']}, got {c['actual']}")
    if s.get("error"):
        say(f"  error: {s['error']}")
    if s.get("timed_out"):
        say("  timed out")
    t = s["timings_secs"]
    w = s["wake"]
    say(
        f"  wake score {w['score']} (max {w['max_score']}), detected at {t['wake_detected']}s"
        f" ({_ms(t['wake_after_clip_end'])} after the wake clip ended)"
    )
    sess = s["session"]
    if sess["path"]:
        say(
            f"  session via {sess['path']}: conversation {sess['conversation_id']}, "
            f"ended {sess['end_reason']}"
        )
    say(f"  wake → session open:          {_ms(t['wake_to_session_open'])}")
    edge = t.get("edge") or {}
    if edge:
        say(
            f"    edge: wake_ack {_ms(edge['wake_to_wake_ack'])}, conversation_started "
            f"{_ms(edge['wake_to_conversation_started'])}, first audio frame "
            f"{_ms(edge['wake_to_first_agent_audio'])} after the wake"
        )
    say(f"  wake → first agent audio:     {_ms(t['wake_to_first_agent_audio'])}")
    say(f"  last word → first agent audio: {_ms(t['last_word_to_first_agent_audio'])}")
    a = s["agent_audio"]
    say(f"  agent audio: {a['audible_secs']}s audible, {a['level_dbfs']} dBFS")
    for lat in s.get("turn_latency") or []:
        say(f"  turn_latency event: {lat.get('latency_ms')} ms")
    files = s["files"]
    say(f"  artifacts: {Path(files['summary']).parent}")


def _ms(v: float | None) -> str:
    return "n/a" if v is None else f"{v * 1000:.0f} ms"


if __name__ == "__main__":
    sys.exit(main())
