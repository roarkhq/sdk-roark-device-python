"""Home Assistant device tools: your Roark agent controls the home, from the device.

The agent runs on Roark. These tools run on the device, which reaches Home
Assistant on the LAN, so Home Assistant never has to be exposed to the internet.

    roark-device tools home_assistant.py           # the entries to add to the agent
    roark-device run --tools home_assistant.py     # offer them on every call
    python home_assistant.py get_state '{"entity_id": "light.kitchen"}'

Settings come from the ``[home_assistant]`` table of roark-device.toml, then
``HA_URL`` and ``HA_TOKEN`` from the environment (keep the token there). See README.md.
"""

# No ``from __future__ import annotations``: the tools are defined inside
# build_tools, and their annotations are read when they are registered.

import asyncio
import json
import os
import sys
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Annotated, Any

import aiohttp

from roark_device import Param, ToolRegistry
from roark_device.config import DeviceConfig, load_config
from roark_device.errors import ConfigError

DEFAULT_URL = "http://homeassistant.local:8123"
DEFAULT_TIMEOUT_SECS = 8.0

# Domains the on/off tools may switch. Scripts, automations, locks and alarms are
# left out on purpose: a voice agent should not unlock a door because it misheard.
SWITCHABLE = ("light", "switch", "fan", "input_boolean", "media_player", "climate")
# Domains get_state may read, unless allowed_domains says otherwise.
READABLE = (*SWITCHABLE, "sensor", "binary_sensor", "cover", "weather")

_ID = r"[a-z0-9_]+"
ENTITY_PATTERN = rf"^{_ID}\.{_ID}$"
SWITCHABLE_PATTERN = rf"^({'|'.join(SWITCHABLE)})\.{_ID}$"
CLIMATE_PATTERN = rf"^climate\.{_ID}$"
MAX_ENTITY_CHARS = 128

EntityId = Annotated[
    str,
    Param(
        "The entity, for example sensor.outside_temperature",
        pattern=ENTITY_PATTERN,
        max_length=MAX_ENTITY_CHARS,
    ),
]
SwitchableId = Annotated[
    str,
    Param(
        "A light, switch, fan, input_boolean, media_player or climate entity, "
        "for example light.kitchen",
        pattern=SWITCHABLE_PATTERN,
        max_length=MAX_ENTITY_CHARS,
    ),
]
ClimateId = Annotated[
    str,
    Param(
        "The thermostat, for example climate.living_room",
        pattern=CLIMATE_PATTERN,
        max_length=MAX_ENTITY_CHARS,
    ),
]
Temperature = Annotated[
    float,
    Param("Target temperature, in the thermostat's own unit", minimum=0, maximum=100),
]


class HomeAssistantError(Exception):
    """A short reason, said back to the agent as the tool's error."""


@dataclass(frozen=True)
class Settings:
    url: str = DEFAULT_URL
    token: str | None = None
    # Narrow what the agent may touch. None: the defaults above.
    allowed_domains: tuple[str, ...] | None = None
    allowed_entities: tuple[str, ...] | None = None
    timeout_secs: float = DEFAULT_TIMEOUT_SECS

    @classmethod
    def from_config(
        cls, config: DeviceConfig | None = None, env: Mapping[str, str] | None = None
    ) -> "Settings":
        """The ``[home_assistant]`` table, then ``HA_URL`` and ``HA_TOKEN``."""
        table = config.section("home_assistant") if config else {}
        env = os.environ if env is None else env
        unknown = sorted(set(table) - {f for f in cls.__dataclass_fields__})
        if unknown:
            raise ConfigError(f"[home_assistant]: unknown setting(s): {', '.join(unknown)}")

        def strings(name: str) -> tuple[str, ...] | None:
            value = table.get(name)
            if value is None:
                return None
            if isinstance(value, str) or not isinstance(value, Iterable):
                raise ConfigError(f"[home_assistant]: {name} must be a list of strings")
            return tuple(str(v) for v in value)

        return cls(
            url=(env.get("HA_URL") or table.get("url") or DEFAULT_URL).rstrip("/"),
            token=env.get("HA_TOKEN") or table.get("token") or None,
            allowed_domains=strings("allowed_domains"),
            allowed_entities=strings("allowed_entities"),
            timeout_secs=float(table.get("timeout_secs", DEFAULT_TIMEOUT_SECS)),
        )


class HomeAssistant:
    """Home Assistant's REST API: ``/api/states`` and ``/api/services``."""

    def __init__(self, settings: Settings, session: aiohttp.ClientSession | None = None) -> None:
        self.settings = settings
        self._session = session

    def check(self, entity_id: str, domains: Iterable[str]) -> str:
        """The entity's domain, or a refusal if the settings do not allow it."""
        domain = entity_id.partition(".")[0]
        allowed = set(domains)
        if self.settings.allowed_domains is not None:
            allowed &= set(self.settings.allowed_domains)
        if domain not in allowed:
            raise HomeAssistantError(f"{entity_id} is not one this device may control.")
        entities = self.settings.allowed_entities
        if entities is not None and entity_id not in entities:
            raise HomeAssistantError(f"{entity_id} is not one this device may control.")
        return domain

    async def state(self, entity_id: str) -> dict[str, Any]:
        state = await self._request("GET", f"/api/states/{entity_id}", entity_id=entity_id)
        if not isinstance(state, dict):
            raise HomeAssistantError("Home Assistant sent an unexpected answer.")
        return state

    async def call_service(self, domain: str, service: str, data: dict[str, Any]) -> Any:
        return await self._request("POST", f"/api/services/{domain}/{service}", body=data)

    async def _request(
        self, method: str, path: str, *, body: Any = None, entity_id: str | None = None
    ) -> Any:
        if not self.settings.token:
            raise HomeAssistantError("Home Assistant is not set up on this device: no HA_TOKEN.")
        headers = {"Authorization": f"Bearer {self.settings.token}"}
        url = self.settings.url + path
        timeout = aiohttp.ClientTimeout(total=self.settings.timeout_secs)
        try:
            if self._session is not None:
                return await self._send(self._session, method, url, headers, body, entity_id)
            async with aiohttp.ClientSession(timeout=timeout) as session:
                return await self._send(session, method, url, headers, body, entity_id)
        except (aiohttp.ClientConnectionError, TimeoutError):
            raise HomeAssistantError(
                f"Cannot reach Home Assistant at {self.settings.url}."
            ) from None

    @staticmethod
    async def _send(
        session: aiohttp.ClientSession,
        method: str,
        url: str,
        headers: dict[str, str],
        body: Any,
        entity_id: str | None,
    ) -> Any:
        async with session.request(method, url, headers=headers, json=body) as response:
            if response.status in (401, 403):
                raise HomeAssistantError(
                    "Home Assistant refused the access token; create a new one."
                )
            if response.status == 404:
                if entity_id:
                    raise HomeAssistantError(f"Home Assistant has no entity {entity_id}.")
                raise HomeAssistantError("Home Assistant does not offer that service.")
            if response.status >= 400:
                detail = (await response.text()).strip()[:200]
                raise HomeAssistantError(
                    f"Home Assistant refused ({response.status})"
                    + (f": {detail}" if detail else ".")
                )
            return await response.json(content_type=None)


def _name(state: dict[str, Any]) -> str:
    attributes = state.get("attributes") or {}
    return str(attributes.get("friendly_name") or state.get("entity_id") or "It")


def _number(value: Any) -> str:
    return f"{value:g}" if isinstance(value, int | float) else str(value)


def summarize(state: dict[str, Any]) -> str:
    """One short sentence for the agent to say: "Kitchen light is on at 40%."."""
    attributes = state.get("attributes") or {}
    value = state.get("state", "unknown")
    unit = attributes.get("unit_of_measurement")
    text = f"{_name(state)} is {_number(value)}"
    if unit:
        text += f" {unit}" if unit[0].isalnum() else unit
    brightness = attributes.get("brightness")
    if value == "on" and isinstance(brightness, int | float):
        text += f" at {round(brightness / 255 * 100)}%"
    current = attributes.get("current_temperature")
    target = attributes.get("temperature")
    if current is not None:
        text += f", {_number(current)}° now"
    if target is not None:
        text += f", set to {_number(target)}°"
    return text + "."


def build_tools(ha: HomeAssistant) -> ToolRegistry:
    registry = ToolRegistry()

    async def switch(entity_id: str, service: str, word: str) -> str:
        ha.check(entity_id, SWITCHABLE)
        state = await ha.state(entity_id)  # a typo is "no entity", not a silent no-op
        await ha.call_service("homeassistant", service, {"entity_id": entity_id})
        return f"Turned {word} {_name(state)}."

    @registry.tool(changes_data=True)
    async def turn_on(entity_id: SwitchableId) -> str:
        """Turn on a light, switch, fan or other device in the home."""
        return await switch(entity_id, "turn_on", "on")

    @registry.tool(changes_data=True)
    async def turn_off(entity_id: SwitchableId) -> str:
        """Turn off a light, switch, fan or other device in the home."""
        return await switch(entity_id, "turn_off", "off")

    @registry.tool(changes_data=True)
    async def set_temperature(entity_id: ClimateId, temperature: Temperature) -> str:
        """Set a thermostat's target temperature."""
        ha.check(entity_id, ("climate",))
        state = await ha.state(entity_id)
        attributes = state.get("attributes") or {}
        low, high = attributes.get("min_temp"), attributes.get("max_temp")
        if isinstance(low, int | float) and isinstance(high, int | float):
            if not low <= temperature <= high:
                raise HomeAssistantError(
                    f"{_name(state)} takes {_number(low)} to {_number(high)}°."
                )
        await ha.call_service(
            "climate", "set_temperature", {"entity_id": entity_id, "temperature": temperature}
        )
        return f"Set {_name(state)} to {_number(temperature)}°."

    @registry.tool
    async def get_state(entity_id: EntityId) -> str:
        """Read a device or sensor in the home: whether it is on, a temperature, a level."""
        ha.check(entity_id, READABLE)
        return summarize(await ha.state(entity_id))

    return registry


def device_tools(config: DeviceConfig) -> ToolRegistry:
    """The hook ``roark-device run --tools`` calls. Needs no token until a tool runs."""
    return build_tools(HomeAssistant(Settings.from_config(config)))


def main(argv: list[str]) -> int:
    """Run one tool here, through the same dispatcher a call uses."""
    if not argv:
        print(__doc__, file=sys.stderr)
        return 2
    arguments = json.loads(argv[1]) if len(argv) > 1 else {}
    registry = device_tools(load_config())
    request = {"type": "tool_call_request", "id": "local", "name": argv[0], "arguments": arguments}
    reply = asyncio.run(registry.dispatch(request))
    print(reply.get("result") or reply.get("error"))
    return 0 if "result" in reply else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
