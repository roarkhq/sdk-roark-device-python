"""Home Assistant device tools: a STUB. The bodies do not call Home Assistant yet.

Roark agents cannot call device tools yet; see README.md. What works today: the
tools register, `roark-device tools tools:device` prints their schemas, and
`python tools.py` runs one through the same dispatcher the data channel will use.
"""

from __future__ import annotations

import asyncio
import json
import os
from typing import Annotated, Literal

from roark_device import Param, RoarkDevice

device = RoarkDevice(
    api_key=os.environ.get("ROARK_API_KEY", "set-ROARK_API_KEY"),
    agent_id=os.environ.get("ROARK_AGENT_ID", "set-ROARK_AGENT_ID"),
)

Domain = Literal["light", "switch", "fan", "media_player"]


@device.tool(changes_data=True)
async def turn_on(
    entity_id: Annotated[str, Param("The entity, for example light.kitchen")],
    brightness_pct: Annotated[int, Param("Brightness for lights", minimum=0, maximum=100)] = 100,
) -> str:
    """Turn on a light, switch or other Home Assistant entity."""
    return f"(stub) would turn on {entity_id} at {brightness_pct}%"


@device.tool(changes_data=True)
async def turn_off(
    entity_id: Annotated[str, Param("The entity, for example light.kitchen")],
) -> str:
    """Turn off a light, switch or other Home Assistant entity."""
    return f"(stub) would turn off {entity_id}"


@device.tool(changes_data=True)
async def set_temperature(
    entity_id: Annotated[str, Param("The climate entity, for example climate.living_room")],
    temperature: Annotated[float, Param("Target temperature in the home's unit")],
) -> str:
    """Set a thermostat's target temperature."""
    return f"(stub) would set {entity_id} to {temperature}"


@device.tool
async def get_state(entity_id: str, domain: Domain | None = None) -> str:
    """Read an entity's current state and attributes.

    Args:
        entity_id: The entity, for example sensor.outside_temperature.
        domain: Narrows the lookup when the id is ambiguous.
    """
    return f"(stub) {entity_id} is unknown"


if __name__ == "__main__":
    request = {
        "type": "tool_call_request",
        "id": "local-1",
        "name": "turn_on",
        "arguments": {"entity_id": "light.kitchen", "brightness_pct": 40},
    }
    print(json.dumps(asyncio.run(device.registry.dispatch(request)), indent=2))
