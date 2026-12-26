"""Load device tools from a module: ``roark-device run --tools home_assistant.py``.

A target is a path to a ``.py`` file or an importable module name, optionally
followed by ``:attribute``. What the module offers, in order of preference:

1. ``:attribute`` names it: a ``ToolRegistry``, a ``RoarkDevice``, a list of
   ``Tool``, or a function taking the ``DeviceConfig`` and returning one of those.
2. A function ``device_tools(config)``. It can read its own table of the config
   file, ``config.section("home_assistant")``, say.
3. Every ``ToolRegistry`` and ``RoarkDevice`` at module level.
"""

from __future__ import annotations

import hashlib
import importlib
import importlib.util
import inspect
import sys
from collections.abc import Iterable
from pathlib import Path
from types import ModuleType
from typing import Any

from roark_device.config import DeviceConfig
from roark_device.errors import ConfigError
from roark_device.tools import (
    MAX_DEVICE_TOOLS,
    MAX_SESSION_TOOLS,
    Tool,
    ToolDefinitionError,
    ToolRegistry,
)

HOOK = "device_tools"


def _split(target: str) -> tuple[str, str | None]:
    head, sep, attr = target.rpartition(":")
    # "C:\\tools.py" and "./tools.py" have no attribute; "tools.py:registry" does.
    if sep and head and attr and "/" not in attr and "\\" not in attr:
        return head, attr
    return target, None


def _import(where: str, base: Path | None = None) -> ModuleType:
    path = Path(where).expanduser()
    if base is not None and not path.is_absolute() and not path.exists():
        # A relative path in roark-device.toml is relative to that file.
        if (base / path).exists():
            path = base / path
    if where.endswith(".py") or path.is_file():
        if not path.is_file():
            raise ConfigError(f"Tool module {path} not found")
        resolved = path.resolve()
        digest = hashlib.sha1(str(resolved).encode()).hexdigest()[:8]
        name = f"roark_device_tools_{resolved.stem}_{digest}"
        if name in sys.modules:
            return sys.modules[name]
        spec = importlib.util.spec_from_file_location(name, resolved)
        if spec is None or spec.loader is None:
            raise ConfigError(f"Cannot load {path} as Python")
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        try:
            spec.loader.exec_module(module)
        except Exception:
            sys.modules.pop(name, None)
            raise
        return module
    try:
        return importlib.import_module(where)
    except ModuleNotFoundError as e:
        raise ConfigError(f"Tool module {where!r} not found: {e}") from e


def _tools_of(value: Any, config: DeviceConfig, target: str) -> list[Tool]:
    from roark_device.client import RoarkDevice

    if isinstance(value, ToolRegistry):
        return value.tools
    if isinstance(value, RoarkDevice):
        return value.registry.tools
    if isinstance(value, Tool):
        return [value]
    if callable(value):
        parameters = inspect.signature(value).parameters
        produced = value(config) if parameters else value()
        if inspect.isawaitable(produced):
            raise ConfigError(f"{target}: {HOOK} must not be async")
        return _tools_of(produced, config, target)
    if isinstance(value, Iterable) and not isinstance(value, str | bytes):
        items = list(value)
        if all(isinstance(item, Tool) for item in items):
            return items
    raise ConfigError(f"{target}: {type(value).__name__} is not a set of device tools")


def load_tools(target: str, config: DeviceConfig | None = None) -> list[Tool]:
    """The tools one target offers."""
    config = config or DeviceConfig()
    where, attr = _split(target)
    module = _import(where, config.source.parent if config.source else None)
    if attr:
        if not hasattr(module, attr):
            raise ConfigError(f"{where} has no attribute {attr!r}")
        return _tools_of(getattr(module, attr), config, target)
    if callable(getattr(module, HOOK, None)):
        return _tools_of(getattr(module, HOOK), config, target)
    from roark_device.client import RoarkDevice

    found = [v for v in vars(module).values() if isinstance(v, ToolRegistry | RoarkDevice)]
    if not found:
        raise ConfigError(
            f"{target} offers no device tools: define {HOOK}(config), or a ToolRegistry"
        )
    tools: list[Tool] = []
    for value in found:
        tools.extend(_tools_of(value, config, target))
    return tools


def tool_limit(config: DeviceConfig) -> int:
    """How many tools the configured device may offer: 64 with session tools, else 16."""
    return MAX_SESSION_TOOLS if config.session_tools else MAX_DEVICE_TOOLS


def load_all(
    targets: Iterable[str],
    config: DeviceConfig | None = None,
    *,
    max_tools: int = MAX_DEVICE_TOOLS,
) -> ToolRegistry:
    """One registry holding every target's tools (at most ``max_tools``, no duplicates).

    ``MAX_DEVICE_TOOLS`` by default; ``MAX_SESSION_TOOLS`` for a device sending session tools.
    """
    registry = ToolRegistry(max_tools=max_tools)
    for target in targets:
        try:
            registry.extend(load_tools(target, config))
        except ToolDefinitionError as e:
            raise ConfigError(f"{target}: {e}") from e
    return registry
