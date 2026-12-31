"""``roark-device``: run your agent on this device, and check the hardware.

roark-device run --agent <agent id>        wake word → call → back to listening
roark-device run --push-to-talk            press Enter instead of a wake word
roark-device test-mic                      levels, a 3 s record and playback
roark-device devices                       the audio devices PortAudio sees
roark-device download-models               fetch the feature models an .onnx wake word needs
roark-device tools myapp.tools:device      print registered tools as JSON schemas
roark-device tools --builtin               the built-in tools' entries (get_time, get_weather)
roark-device eval evals/                   scripted conversations, pass or fail per scenario
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import logging
import signal
import sys
import time
from typing import Any

import numpy as np

from roark_device._version import __version__
from roark_device.config import DeviceConfig, load_config
from roark_device.errors import ConfigError, RoarkApiError, RoarkDeviceError

logger = logging.getLogger("roark_device")

# sysexits EX_CONFIG: the systemd unit does not restart on it, since a restart cannot help.
EXIT_CONFIG = 78


def _setup_logging(level: str) -> None:
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    # pipecat logs through loguru at DEBUG; keep it to warnings unless asked.
    try:
        from loguru import logger as loguru_logger

        loguru_logger.remove()
        loguru_logger.add(sys.stderr, level="DEBUG" if level.upper() == "DEBUG" else "WARNING")
    except ImportError:
        pass


def build_audio(config: DeviceConfig) -> Any:
    from roark_device.audio.sounddevice_io import SoundDeviceAudio

    echo = None
    if config.echo_cancellation:
        from roark_device.audio.aec import SpeexEchoCanceller

        echo = SpeexEchoCanceller()
    if config.audio_backend == "virtual":
        from roark_device.audio.base import SAMPLE_RATE
        from roark_device.audio.virtual import (
            DEFAULT_VIRTUAL_OUTPUT_RATE,
            Clip,
            Timeline,
            VirtualAudio,
            read_wav,
        )

        rate = config.input_rate or SAMPLE_RATE
        steps: list[Any] = []
        if config.virtual_mic:
            steps.append(Clip(read_wav(config.virtual_mic, rate), "audio", config.virtual_mic))
        return VirtualAudio(
            Timeline(steps, rate=rate),
            input_rate=rate,
            output_rate=config.output_rate or DEFAULT_VIRTUAL_OUTPUT_RATE,
            echo_canceller=echo,
        )
    return SoundDeviceAudio(
        input_device=config.input_device,
        output_device=config.output_device,
        input_rate=config.input_rate,
        output_rate=config.output_rate,
        echo_canceller=echo,
    )


_PUSH_TO_TALK = ("push-to-talk", "push_to_talk", "ptt")


def check_wake_word(config: DeviceConfig) -> None:
    """Refuse an unknown wake word up front: before credentials, audio or downloads."""
    if config.wake_word in (*_PUSH_TO_TALK, "porcupine"):
        return
    from roark_device.wakeword.models import check_wake_word as check_model

    check_model(config.wake_word)


def build_wake_word(config: DeviceConfig, *, keyboard: bool) -> Any:
    word = config.wake_word
    if word in _PUSH_TO_TALK:
        from roark_device.wakeword.push_to_talk import PushToTalk

        ptt = PushToTalk()
        if config.push_to_talk_gpio is not None:
            ptt.listen_gpio(config.push_to_talk_gpio)
        if keyboard or config.push_to_talk_gpio is None:
            ptt.listen_keyboard()
        return ptt
    if word == "porcupine":
        from roark_device.wakeword.porcupine import PorcupineEngine

        if not config.porcupine_access_key:
            raise ConfigError("wake_word = 'porcupine' needs PICOVOICE_ACCESS_KEY")
        return PorcupineEngine(config.porcupine_access_key, keywords=config.porcupine_keywords)
    return wake_word_engine(word, config.wake_threshold)


def wake_word_engine(word: str, threshold: float | None = None) -> Any:
    """The engine for a model: microWakeWord's (a built-in name or a .json), else openWakeWord's."""
    from roark_device.wakeword.microwakeword import MicroWakeWordEngine, is_micro_wake_word

    if is_micro_wake_word(word):
        return MicroWakeWordEngine(word, threshold=threshold)
    from roark_device.wakeword.openwakeword import OpenWakeWordEngine

    return OpenWakeWordEngine(word, threshold=0.5 if threshold is None else threshold)


def _print_event(event: Any) -> None:
    from roark_device.events import TranscriptEvent

    if isinstance(event, TranscriptEvent) and event.final and event.text:
        who = "you" if event.is_user else "agent"
        print(f"  {who}: {event.text}", flush=True)


# Exit codes of `run --once`.
EXIT_OK = 0
EXIT_FAILED = 1  # the call could not start, or dropped, or never connected
EXIT_INTERRUPTED = 130


def _say(line: str) -> None:
    print(line, file=sys.stderr, flush=True)


def call_printers(device: Any) -> tuple[Any, Any]:
    """Console lines for the start and end of each call, with the conversation's id and link."""

    def started(session: Any) -> None:
        conversation = session.conversation_id or session.session_id
        _say(f"● Call started: conversation {conversation}")
        url = device.conversation_url(conversation)
        if url:
            _say(f"  {url}")

    def ended(result: Any) -> None:
        conversation = result.conversation_id or result.session_id
        reason = result.reason.replace("_", " ")
        _say(f"■ Call ended ({reason}, {result.duration_secs:.0f}s): conversation {conversation}")
        if result.url:
            _say(f"  {result.url}  (the transcript opens once Roark has recorded the call)")
        else:
            _say("  No app link for this base_url: set app_url in roark-device.toml to print one.")

    return started, ended


async def run_device(device: Any, *, once: bool = False) -> int:
    """Run the loop (or one cycle) and turn its outcome into an exit code and one clear line."""
    from roark_device.errors import SessionJoinError, describe, is_config_refusal

    started, ended = call_printers(device)
    device.on_call_started = device.on_call_started or started
    device.on_call_ended = device.on_call_ended or ended
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, device.stop)
        except (NotImplementedError, RuntimeError):
            pass
    try:
        result = await device.run(once=once)
    except (RoarkApiError, SessionJoinError) as e:
        print(describe(e), file=sys.stderr, flush=True)
        return EXIT_CONFIG if is_config_refusal(e) else EXIT_FAILED
    finally:
        for sig in (signal.SIGINT, signal.SIGTERM):
            with contextlib.suppress(NotImplementedError, RuntimeError):
                loop.remove_signal_handler(sig)
    if not once:
        return EXIT_OK
    if result is None:
        return EXIT_INTERRUPTED  # stopped before a call
    return EXIT_OK if result.ok else EXIT_FAILED


def _local_time_line(configured: str | None) -> str:
    from roark_device.local_time import detect_timezone, utc_offset_minutes

    offset = utc_offset_minutes()
    sign = "+" if offset >= 0 else "-"
    utc = f"UTC{sign}{abs(offset) // 60:02d}:{abs(offset) % 60:02d}"
    zone = detect_timezone(configured)
    if zone:
        return f"Local time zone: {zone} (device clock {utc})"
    return f"Local time zone: not detected, sending {utc} only (set timezone in roark-device.toml)"


async def _run(config: DeviceConfig, *, keyboard: bool, once: bool) -> int:
    from roark_device.client import RoarkDevice
    from roark_device.tool_loader import load_all, tool_limit

    check_wake_word(config)
    config.require_credentials()
    # Before the audio, so a bad module fails fast.
    tools = load_all(config.tools, config, max_tools=tool_limit(config))
    audio = build_audio(config)
    engine = build_wake_word(config, keyboard=keyboard)
    ui = None
    if config.ui:
        from roark_device.ui import DeviceUI

        ui = DeviceUI(
            config.ui_host, config.ui_port, origins=config.ui_origins, token=config.ui_token
        )
        audio = ui.wrap_audio(audio)
    device = RoarkDevice.from_config(
        config,
        audio=audio,
        wake_word=engine,
        tools=tools,
        on_event=_print_event,
    )
    if device.registry.tools:
        names = ", ".join(t.name for t in device.registry.tools)
        print(f"Device tools: {names}", file=sys.stderr)
    if device.registry.default_tools:
        names = ", ".join(t.name for t in device.registry.default_tools)
        print(f"Built-in device tools: {names}", file=sys.stderr)
    print(_local_time_line(config.timezone), file=sys.stderr)
    if engine.name != "push-to-talk":
        print(f"Listening for “{engine.name.replace('_', ' ')}”. Ctrl+C to quit.", file=sys.stderr)
    try:
        if ui is None:
            return await run_device(device, once=once)
        ui.attach(device)
        async with ui:
            print(f"Screen: {ui.url}", file=sys.stderr)
            return await run_device(device, once=once)
    finally:
        _save_virtual(audio, config)


def _save_virtual(audio: Any, config: DeviceConfig) -> None:
    """With the virtual backend, write what the microphone heard and the speaker played."""
    from roark_device.audio.virtual import VirtualAudio

    inner = getattr(audio, "inner", audio)  # the UI wraps the audio
    if isinstance(inner, VirtualAudio) and config.virtual_capture_dir:
        files = inner.save(config.virtual_capture_dir)
        print(f"Virtual audio: {files['mic']}, {files['speaker']}", file=sys.stderr)


async def _test_mic(config: DeviceConfig, seconds: float, *, wake: bool) -> int:
    from roark_device.audio.base import FRAME_MS, SAMPLE_RATE, dbfs

    if wake:
        check_wake_word(config)
    audio = build_audio(config)
    engine = build_wake_word(config, keyboard=False) if wake else None
    await audio.start()
    try:
        print(
            f"Speak for {seconds:.0f}s. Level in dBFS (speech is usually -40 to -10):",
            file=sys.stderr,
        )
        frames = []
        deadline = time.monotonic() + seconds
        meter_every = max(1, 100 // FRAME_MS)
        n = 0
        while time.monotonic() < deadline:
            frame = await audio.read()
            frames.append(frame)
            n += 1
            detected = engine.feed(frame) if engine is not None else False
            if n % meter_every == 0 or detected:
                level = dbfs(frame)
                bar = "#" * max(0, int((level + 70) / 2))
                extra = ""
                if engine is not None:
                    score = getattr(engine, "last_score", None)
                    extra = f"  wake {score:.2f}" if score is not None else ""
                    if detected:
                        extra += "  ← DETECTED"
                print(f"\r{level:6.1f} {bar:<35}{extra}", end="", file=sys.stderr, flush=True)
        print(file=sys.stderr)
        recorded = np.concatenate(frames)
        peak = int(np.abs(recorded).max()) if recorded.size else 0
        print(f"Peak {peak} of 32767. Playing it back.", file=sys.stderr)
        if peak < 300:
            print(
                "That is nearly silent: check input_device and the mixer (alsamixer).",
                file=sys.stderr,
            )
        audio.play(recorded, SAMPLE_RATE)
        await asyncio.sleep(0.2)
        while audio.is_playing:
            await asyncio.sleep(0.05)
    finally:
        await audio.stop()
    return 0


def _tools(targets: list[str], config: DeviceConfig, *, builtin: bool = False) -> int:
    from roark_device.builtin_tools import builtin_tools
    from roark_device.tool_loader import load_all, tool_limit

    if builtin:
        print(json.dumps(builtin_tools().schemas(), indent=2))
        return 0
    if "." not in sys.path:
        sys.path.insert(0, ".")
    registry = load_all(targets or config.tools, config, max_tools=tool_limit(config))
    registry.defaults = builtin_tools()
    # stdout stays the user's own entries, so it can be pasted or piped as JSON. With session
    # tools, the entries as each call sends them (nothing goes on the agent).
    if config.session_tools:
        # What a call would send (session_entries drops what Roark would refuse, with a
        # warning on stderr), keeping only the user's own tools, not the built-ins.
        own = [t.name for t in registry.tools]
        entries = [e for e in registry.session_entries() if e["name"] in own]
        sent = {e["name"] for e in entries}
        if left_out := [n for n in own if n not in sent]:
            print(
                "Left out of each call (Roark would refuse them; the warnings above say why): "
                + ", ".join(left_out),
                file=sys.stderr,
            )
    else:
        entries = registry.schemas()
    print(json.dumps(entries, indent=2))
    if not registry.tools:
        print(
            "No device tools of your own (pass a module or set tools in roark-device.toml).",
            file=sys.stderr,
        )
    defaults = registry.default_tools
    if defaults:
        names = ", ".join(t.name for t in defaults)
        print(
            f"Built-in defaults, answered when your tools do not define them: {names} "
            "(entries: roark-device tools --builtin)",
            file=sys.stderr,
        )
    overridden = [
        t.name for t in registry.tools if registry.defaults and t.name in registry.defaults
    ]
    if overridden:
        print(f"Your tools override the built-in {', '.join(overridden)}", file=sys.stderr)
    return 0


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="roark-device", description=__doc__.split("\n\n")[0])
    parser.add_argument("--version", action="version", version=f"roark-device {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    def common(p: argparse.ArgumentParser) -> None:
        p.add_argument("--config", help="path to roark-device.toml")
        p.add_argument("--input-device", help="PortAudio input device: index or part of its name")
        p.add_argument("--output-device", help="PortAudio output device: index or part of its name")
        p.add_argument(
            "--wake-word",
            help="hey_jarvis, alexa, hey_mycroft, okay_nabu, a microWakeWord .json or "
            "openWakeWord .onnx path, push-to-talk or porcupine",
        )
        p.add_argument(
            "--audio",
            choices=("sounddevice", "virtual"),
            help="audio backend: PortAudio (default) or a virtual mic and recording speaker",
        )
        p.add_argument("--mic-wav", help="--audio virtual: a WAV the virtual microphone plays")
        p.add_argument(
            "--capture-dir", help="--audio virtual: write mic.wav and speaker.wav here at exit"
        )
        p.add_argument("-v", "--verbose", action="store_true", help="debug logging")

    run = sub.add_parser("run", help="listen for the wake word and talk to your agent")
    common(run)
    run.add_argument("--agent", help="the agent's id (else ROARK_AGENT_ID)")
    run.add_argument("--base-url", help="Roark's API (default https://api.roark.ai)")
    run.add_argument(
        "--push-to-talk", action="store_true", help="press Enter instead of a wake word"
    )
    run.add_argument(
        "--once",
        action="store_true",
        help="one wake (or press), one call, then exit: 0 if the call ran, 1 if it failed, "
        "78 on a configuration refusal",
    )
    run.add_argument(
        "--tools",
        action="append",
        metavar="MODULE",
        help="device tools to offer: a .py path or module[:attribute] (repeatable)",
    )
    run.add_argument(
        "--session-tools",
        action="store_true",
        help="send the --tools with each call (up to 64, full JSON Schema), "
        "for an agent whose deviceToolSource is DEVICE",
    )
    run.add_argument(
        "--warm-session",
        action="store_true",
        help="while idle, keep a session opened ahead of the wake word (holds a device slot)",
    )
    run.add_argument(
        "--persistent",
        action="store_true",
        help="hold a lasting connection to Roark's device edge (falls back to the usual path)",
    )
    run.add_argument(
        "--ui",
        action="store_true",
        help="serve a screen for the device at http://localhost:8787 (see ui_port)",
    )
    run.add_argument(
        "--full-duplex",
        action="store_true",
        help="keep the microphone open while the agent speaks "
        "(use with a headset or echo cancellation)",
    )

    mic = sub.add_parser("test-mic", help="check the microphone and speaker")
    common(mic)
    mic.add_argument("--seconds", type=float, default=3.0)
    mic.add_argument("--wake", action="store_true", help="show the wake-word score live")

    sub.add_parser("devices", help="list audio devices")

    dl = sub.add_parser(
        "download-models",
        help="fetch openWakeWord's feature models, for an .onnx wake word of your own "
        "(the built-in wake words are bundled)",
    )
    dl.add_argument("wake_words", nargs="*", help="wake words to check are available")

    tools = sub.add_parser(
        "tools", help="print device tools as the entries to add to the agent's tools"
    )
    tools.add_argument(
        "targets",
        nargs="*",
        metavar="MODULE",
        help="a .py path or module[:attribute] (default: tools in roark-device.toml)",
    )
    tools.add_argument("--config", help="path to roark-device.toml")
    tools.add_argument(
        "--session-tools",
        action="store_true",
        help="print the entries as each call sends them (session tools), up to 64",
    )
    tools.add_argument(
        "--builtin",
        action="store_true",
        help="print the built-in tools' entries (get_time, get_weather) instead",
    )

    from roark_device.evals.command import add_parser as add_eval

    add_eval(sub)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        if args.command == "devices":
            from roark_device.audio.sounddevice_io import list_devices

            print(list_devices())
            return 0
        if args.command == "download-models":
            _setup_logging("INFO")
            from roark_device.wakeword.models import check_wake_word, download_all

            for word in args.wake_words:
                check_wake_word(word)
            for path in download_all():
                print(path)
            print(
                "The built-in wake words (microWakeWord) are bundled and need no download.",
                file=sys.stderr,
            )
            return 0
        if args.command == "tools":
            session = {"session_tools": True} if args.session_tools else {}
            return _tools(args.targets, load_config(args.config, **session), builtin=args.builtin)

        overrides: dict[str, Any] = {
            "input_device": args.input_device,
            "output_device": args.output_device,
            "wake_word": args.wake_word,
            "audio_backend": getattr(args, "audio", None),
            "virtual_mic": getattr(args, "mic_wav", None),
            "virtual_capture_dir": getattr(args, "capture_dir", None),
        }
        if args.command in ("run", "eval"):
            overrides["agent_id"] = args.agent
            overrides["base_url"] = args.base_url
            if args.session_tools:
                overrides["session_tools"] = True
        if args.command == "run":
            if args.push_to_talk:
                overrides["wake_word"] = "push-to-talk"
            if args.full_duplex:
                overrides["half_duplex"] = False
            if args.warm_session:
                overrides["warm_session"] = True
            if args.persistent:
                overrides["persistent"] = True
            if args.ui:
                overrides["ui"] = True
        config = load_config(args.config, **overrides)
        if args.command in ("run", "eval") and args.tools:
            config.tools = [*config.tools, *args.tools]
        _setup_logging("DEBUG" if args.verbose else config.log_level)
        if args.command == "run":
            return asyncio.run(_run(config, keyboard=args.push_to_talk, once=args.once))
        if args.command == "eval":
            from roark_device.evals.command import run as run_eval

            return run_eval(args, config)
        if args.command == "test-mic":
            return asyncio.run(_test_mic(config, args.seconds, wake=args.wake))
    except ConfigError as e:
        print(f"Configuration: {e}", file=sys.stderr)
        return EXIT_CONFIG
    except RoarkDeviceError as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130
    return 2


if __name__ == "__main__":
    sys.exit(main())
