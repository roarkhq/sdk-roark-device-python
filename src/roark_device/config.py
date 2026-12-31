"""Device configuration: one ``roark-device.toml`` plus environment variables.

The API key and agent come from ``ROARK_API_KEY`` and ``ROARK_AGENT_ID``. Keep the
key in the environment (or a systemd ``EnvironmentFile`` readable only by the
service), not in the TOML file. Everything else has a default.

Lookup order for the file: ``--config``, ``$ROARK_DEVICE_CONFIG``,
``./roark-device.toml``, ``~/.config/roark-device/roark-device.toml``,
``/etc/roark-device/roark-device.toml``. Environment variables win over the file.
"""

from __future__ import annotations

import dataclasses
import os
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from roark_device.errors import ConfigError
from roark_device.signaling import DEFAULT_BASE_URL
from roark_device.wakeword.models import DEFAULT_WAKE_WORD

CONFIG_FILENAME = "roark-device.toml"
AUDIO_BACKENDS = ("sounddevice", "virtual")

DEFAULT_STOP_PHRASES: tuple[str, ...] = ("stop listening", "goodbye", "hang up", "that's all")


def config_paths() -> list[Path]:
    paths = [Path.cwd() / CONFIG_FILENAME]
    xdg = os.environ.get("XDG_CONFIG_HOME") or str(Path.home() / ".config")
    paths.append(Path(xdg) / "roark-device" / CONFIG_FILENAME)
    paths.append(Path("/etc/roark-device") / CONFIG_FILENAME)
    return paths


@dataclass
class DeviceConfig:
    api_key: str | None = None
    agent_id: str | None = None
    base_url: str = DEFAULT_BASE_URL
    # The Roark app, for a link to each conversation. Known for the public API; set it
    # when base_url points elsewhere, or no link is printed.
    app_url: str | None = None
    # The device's IANA time zone ("Europe/Malta"), sent with each call so the agent
    # knows the local time. Detected when unset: $TZ, /etc/timezone, /etc/localtime.
    timezone: str | None = None

    # "hey_jarvis" (or another built-in microWakeWord name: alexa, hey_mycroft, okay_nabu),
    # a path to a microWakeWord .json or openWakeWord .onnx model, "push-to-talk", or
    # "porcupine".
    wake_word: str = DEFAULT_WAKE_WORD
    # None: the engine's own (the model's cutoff for microWakeWord, 0.97 for hey_jarvis;
    # 0.5 for openWakeWord). The two engines' scores are not on the same scale.
    wake_threshold: float | None = None
    # Push-to-talk on a GPIO pin (BCM) in addition to, or instead of, the keyboard.
    push_to_talk_gpio: int | None = None
    porcupine_access_key: str | None = None
    porcupine_keywords: list[str] = field(default_factory=lambda: ["porcupine"])

    # "sounddevice" (PortAudio, the default) or "virtual": a virtual microphone that plays
    # virtual_mic (a WAV, then silence) at real-time pace, and a speaker that records. At exit
    # both are written to virtual_capture_dir (mic.wav, speaker.wav). roark_device.audio.virtual.
    audio_backend: str = "sounddevice"
    virtual_mic: str | None = None
    virtual_capture_dir: str | None = None

    input_device: int | str | None = None
    output_device: int | str | None = None
    input_rate: int | None = None
    output_rate: int | None = None

    # The microphone sends silence while the agent speaks. Turn off only with echo
    # cancellation or a headset, or the agent will hear itself.
    half_duplex: bool = True
    echo_cancellation: bool = False
    earcons: bool = True
    # Send the device's tools with each call (up to 64, full JSON Schema), for an agent whose
    # deviceToolSource is DEVICE. See RoarkDevice(session_tools=...).
    session_tools: bool = False
    # Text added to the agent's prompt for each call (at most 8 KB). See RoarkDevice(context=...).
    context: str | None = None
    # While idle, keep a session opened ahead of the wake word, so the wake starts the agent
    # about a second sooner. Holds one of the project's device slots. See
    # RoarkDevice(warm_session=...) and the README.
    warm_session: bool = False
    # Persistent mode: hold one lasting connection to Roark's device edge, so a wake needs no
    # mint, session or ICE. Falls back to the usual path when the edge is not reachable. See
    # RoarkDevice(persistent=...) and the README.
    persistent: bool = False
    # This device's stable id for the edge (one connection per device). Unset: generated once
    # and kept in a state directory ($STATE_DIRECTORY, else ~/.local/state/roark-device);
    # ROARK_DEVICE_ID overrides.
    device_id: str | None = None
    # How long a wake waits for the edge's wake_ack before the call takes the usual path.
    edge_wake_ack_secs: float = 3.0
    # How long to wait for the STUN and TURN servers before answering the agent, for every
    # relay transport and the whole process. Unset: 1 s for a UDP relay, 3 s for TCP or TLS.
    # See roark_device.set_ice_gather_timeout and the README's "Relay servers".
    ice_gather_timeout_secs: float | None = None

    # A screen for the device: a web page and a local event stream (roark_device.ui), at
    # http://localhost:<ui_port>. ui_host "0.0.0.0" lets other machines open it, and start calls:
    # set ui_token then. ui_origins: other web pages that embed <roark-device-ui>.
    ui: bool = False
    ui_host: str = "127.0.0.1"
    ui_port: int = 8787
    ui_origins: list[str] = field(default_factory=list)
    ui_token: str | None = None

    # End the call after this long with nobody speaking (neither side).
    silence_timeout_secs: float = 30.0
    # End any call after this long.
    max_call_secs: float = 600.0
    # Saying one of these ends the call (matched on the agent's transcript of you).
    stop_phrases: list[str] = field(default_factory=lambda: list(DEFAULT_STOP_PHRASES))

    # Reconnect: tries per wake, and the backoff between them.
    connect_attempts: int = 4
    backoff_initial_secs: float = 1.0
    backoff_max_secs: float = 30.0

    log_level: str = "INFO"

    # Device tool modules to load: a path to a .py file or a module name, optionally
    # with ":attribute". See roark_device.tool_loader.
    tools: list[str] = field(default_factory=list)

    source: Path | None = None
    # Other tables in the file (``[home_assistant]``, say), for tool modules to read.
    sections: dict[str, dict[str, Any]] = field(default_factory=dict)

    def section(self, name: str) -> dict[str, Any]:
        """One extra table of the config file, or {} when it has none."""
        return dict(self.sections.get(name) or {})

    def require_credentials(self) -> tuple[str, str]:
        if not self.api_key:
            raise ConfigError("No API key: set ROARK_API_KEY (an API key with conversation:start).")
        if not self.agent_id:
            raise ConfigError("No agent: set ROARK_AGENT_ID or pass --agent <id>.")
        return self.api_key, self.agent_id


_ENV: dict[str, str] = {
    "ROARK_API_KEY": "api_key",
    "ROARK_AGENT_ID": "agent_id",
    "ROARK_BASE_URL": "base_url",
    "ROARK_WAKE_WORD": "wake_word",
    "ROARK_TIMEZONE": "timezone",
    "ROARK_AUDIO_BACKEND": "audio_backend",
    "PICOVOICE_ACCESS_KEY": "porcupine_access_key",
}


def _coerce(name: str, value: Any, kind: Any) -> Any:
    text = str(kind)
    if value is None:
        return None
    if name in ("input_device", "output_device"):
        if isinstance(value, int) or (isinstance(value, str) and value.isdigit()):
            return int(value)
        if isinstance(value, str):
            return value
    elif text.startswith("bool"):
        if isinstance(value, bool):
            return value
    elif text.startswith("float"):
        if isinstance(value, int | float) and not isinstance(value, bool):
            return float(value)
    elif text.startswith("int"):
        if isinstance(value, int) and not isinstance(value, bool):
            return value
    elif text.startswith("list"):
        if isinstance(value, list) and all(isinstance(v, str) for v in value):
            return value
    elif text.startswith("str"):
        if isinstance(value, str):
            return value
    raise ConfigError(f"{name}: {value!r} is not a valid value")


def load_config(path: str | Path | None = None, **overrides: Any) -> DeviceConfig:
    """Read the TOML file (if any), then the environment, then ``overrides`` (None skipped)."""
    explicit = path or os.environ.get("ROARK_DEVICE_CONFIG")
    chosen: Path | None = None
    if explicit:
        chosen = Path(explicit).expanduser()
        if not chosen.exists():
            raise ConfigError(f"Config file {chosen} not found")
    else:
        chosen = next((p for p in config_paths() if p.exists()), None)

    values: dict[str, Any] = {}
    sections: dict[str, dict[str, Any]] = {}
    known = {f.name for f in dataclasses.fields(DeviceConfig)} - {"source", "sections"}
    if chosen is not None:
        try:
            raw = tomllib.loads(chosen.read_text())
        except (OSError, tomllib.TOMLDecodeError) as e:
            raise ConfigError(f"Cannot read {chosen}: {e}") from e
        # Accept both a flat file and one with a [device] table.
        table = raw.get("device", raw)
        if not isinstance(table, dict):
            raise ConfigError(f"{chosen}: [device] must be a table")
        for name, value in raw.items():
            # Tables that are not settings belong to tool modules ([home_assistant]).
            if name != "device" and name not in known and isinstance(value, dict):
                sections[name] = value
        values.update({k: v for k, v in table.items() if k not in sections})

    for env, name in _ENV.items():
        if os.environ.get(env):
            values[name] = os.environ[env]
    values.update({k: v for k, v in overrides.items() if v is not None})

    fields = {f.name: f for f in dataclasses.fields(DeviceConfig) if f.name in known}
    unknown = sorted(set(values) - set(fields))
    if unknown:
        raise ConfigError(f"Unknown setting(s): {', '.join(unknown)}")
    config = DeviceConfig(
        **{name: _coerce(name, value, fields[name].type) for name, value in values.items()}
    )
    config.source = chosen
    config.sections = sections
    if config.audio_backend not in AUDIO_BACKENDS:
        raise ConfigError(
            f"audio_backend: {config.audio_backend!r} is not one of {', '.join(AUDIO_BACKENDS)}"
        )
    if config.connect_attempts < 1:
        raise ConfigError("connect_attempts must be at least 1")
    if config.timezone is not None:
        from roark_device.local_time import valid_timezone

        config.timezone = config.timezone.strip() or None
        if config.timezone is not None and not valid_timezone(config.timezone):
            raise ConfigError(
                f"timezone: {config.timezone!r} is not an IANA time zone (e.g. Europe/Malta)"
            )
    return config
