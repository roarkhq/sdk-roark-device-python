from __future__ import annotations

import asyncio
import enum
import json
from typing import Annotated, Any, Literal

import pytest

from roark_device import RoarkDevice
from roark_device.tools import (
    DEVICE_TOOLS_LIVE,
    MAX_RESULT_CHARS,
    Param,
    ToolCallListener,
    ToolDefinitionError,
    ToolRegistry,
)


class Mode(enum.Enum):
    HEAT = "heat"
    COOL = "cool"


def test_device_tools_are_marked_not_yet_live():
    assert DEVICE_TOOLS_LIVE is False


def test_schema_from_types_defaults_and_docstring():
    registry = ToolRegistry()

    @registry.tool
    async def set_temperature(
        entity_id: str,
        celsius: float,
        mode: Mode = Mode.HEAT,
        rooms: list[str] | None = None,
        boost: bool = False,
    ) -> str:
        """Set a thermostat.

        Changes the target temperature of one climate entity.

        Args:
            entity_id: The climate entity, for example climate.hall.
            celsius: Target temperature in degrees Celsius.
            mode: Heating or cooling.
            rooms: Extra rooms to apply it to,
                in the order given.
        """
        return "ok"

    [schema] = registry.schemas()
    assert schema["name"] == "set_temperature"
    assert schema["description"] == (
        "Set a thermostat.\n\nChanges the target temperature of one climate entity."
    )
    assert schema["timeoutMs"] == 10_000
    assert schema["changesData"] is False
    assert schema["parameters"] == {
        "type": "object",
        "properties": {
            "entity_id": {
                "type": "string",
                "description": "The climate entity, for example climate.hall.",
            },
            "celsius": {"type": "number", "description": "Target temperature in degrees Celsius."},
            "mode": {
                "enum": ["heat", "cool"],
                "type": "string",
                "description": "Heating or cooling.",
                "default": "heat",
            },
            "rooms": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Extra rooms to apply it to, in the order given.",
                "default": None,
            },
            "boost": {"type": "boolean", "default": False},
        },
        "required": ["entity_id", "celsius"],
        "additionalProperties": False,
    }
    json.dumps(schema)  # serialisable as is


def test_annotated_literal_and_options():
    registry = ToolRegistry()

    @registry.tool(name="light-power", timeout=3, changes_data=True, description="Light on or off.")
    def power(
        state: Literal["on", "off"],
        brightness: Annotated[int, Param("0 to 100", minimum=0, maximum=100)] = 100,
        note: Annotated[str | None, "Why"] = None,
        extra: dict[str, int] | None = None,
    ) -> None:
        pass

    schema = registry.get("light-power").schema()
    assert schema["description"] == "Light on or off."
    assert schema["timeoutMs"] == 3000
    assert schema["changesData"] is True
    props = schema["parameters"]["properties"]
    assert props["state"] == {"enum": ["on", "off"], "type": "string"}
    assert props["brightness"] == {
        "type": "integer",
        "description": "0 to 100",
        "minimum": 0,
        "maximum": 100,
        "default": 100,
    }
    assert props["note"] == {"type": "string", "description": "Why", "default": None}
    assert props["extra"] == {
        "type": "object",
        "additionalProperties": {"type": "integer"},
        "default": None,
    }
    assert schema["parameters"]["required"] == ["state"]


def test_optional_without_default_is_not_required_and_unions_become_any_of():
    registry = ToolRegistry()

    @registry.tool
    def find(query: str | None, limit: int | str) -> str:
        """Find things."""
        return ""

    params = registry.get("find").parameters
    assert params["properties"]["query"] == {"type": "string"}
    assert params["properties"]["limit"] == {"anyOf": [{"type": "integer"}, {"type": "string"}]}
    assert params["required"] == ["limit"]


def test_no_parameters():
    registry = ToolRegistry()

    @registry.tool
    def ping() -> str:
        """Check the device is there."""
        return "pong"

    assert registry.get("ping").parameters == {
        "type": "object",
        "properties": {},
        "additionalProperties": False,
    }


@pytest.mark.parametrize(
    ("make", "message"),
    [
        (lambda r: r.tool(lambda: None), "name"),  # <lambda> is not a valid name
        (lambda r: r.tool(name="x")(lambda: None), "description"),
        (lambda r: r.tool(name="x", description="d")(lambda a: None), "annotation"),
        (lambda r: r.tool(name="x", description="d", timeout=0)(lambda: None), "timeout"),
        (lambda r: r.tool(name="x", description="d", timeout=31)(lambda: None), "timeout"),
    ],
)
def test_rejected_definitions(make, message):
    with pytest.raises(ToolDefinitionError, match=message):
        make(ToolRegistry())


def test_rejected_signatures():
    registry = ToolRegistry()

    def star(*args: int) -> None:
        """d"""

    def kw(**kwargs: int) -> None:
        """d"""

    def obj(x: object) -> None:
        """d"""

    for fn, message in ((star, r"\*args"), (kw, r"\*args"), (obj, "no JSON schema")):
        with pytest.raises(ToolDefinitionError, match=message):
            registry.tool(fn)


def test_duplicate_names_are_refused():
    registry = ToolRegistry()

    @registry.tool
    def a() -> None:
        """d"""

    with pytest.raises(ToolDefinitionError, match="already registered"):
        registry.tool(name="a", description="again")(lambda: None)


def test_roark_device_tool_decorator_registers_on_the_device():
    device = RoarkDevice(api_key="k", agent_id="a")

    @device.tool
    def lights_off() -> str:
        """Turn every light off."""
        return "off"

    @device.tool(timeout=2)
    async def lights_on(room: str) -> str:
        """Turn a room's lights on."""
        return room

    assert [s["name"] for s in device.registry.schemas()] == ["lights_off", "lights_on"]
    assert lights_off() == "off"  # the decorator hands back the function itself


# --- dispatch ------------------------------------------------------------------------------------


async def test_dispatch_runs_sync_and_async_tools():
    registry = ToolRegistry()

    @registry.tool
    async def add(a: int, b: int = 1) -> int:
        """Add."""
        return a + b

    @registry.tool
    def state(entity_id: str) -> dict[str, Any]:
        """State."""
        return {"entity_id": entity_id, "state": "on"}

    assert await registry.dispatch(
        {"type": "tool_call_request", "id": "1", "name": "add", "arguments": {"a": 2}}
    ) == {"type": "tool_call_result", "id": "1", "result": "3"}
    reply = await registry.dispatch(
        {"id": "2", "name": "state", "arguments": json.dumps({"entity_id": "light.k"})}
    )
    assert json.loads(reply["result"]) == {"entity_id": "light.k", "state": "on"}


async def test_dispatch_errors_never_raise():
    registry = ToolRegistry()

    @registry.tool(timeout=0.05)
    async def slow() -> str:
        """Slow."""
        await asyncio.sleep(1)
        return "late"

    @registry.tool
    def broken() -> str:
        """Broken."""
        raise ValueError("nope")

    @registry.tool
    def long() -> str:
        """Long."""
        return "x" * (MAX_RESULT_CHARS + 50)

    assert "No device tool" in (await registry.dispatch({"id": "1", "name": "nope"}))["error"]
    assert "within" in (await registry.dispatch({"id": "2", "name": "slow"}))["error"]
    assert "ValueError: nope" in (await registry.dispatch({"id": "3", "name": "broken"}))["error"]
    bad = await registry.dispatch({"id": "4", "name": "broken", "arguments": {"x": 1}})
    assert "Invalid arguments" in bad["error"]
    assert (
        "not valid JSON"
        in (await registry.dispatch({"id": "5", "name": "broken", "arguments": "{"}))["error"]
    )
    assert len((await registry.dispatch({"id": "6", "name": "long"}))["result"]) == MAX_RESULT_CHARS


async def test_listener_answers_requests_on_the_data_channel():
    registry = ToolRegistry()

    @registry.tool
    def turn_on(entity_id: str) -> str:
        """On."""
        return f"{entity_id} is on"

    sent: list[dict[str, Any]] = []
    listener = ToolCallListener(registry, sent.append)
    assert not listener.on_message({"type": "transcript", "text": "hi"})
    assert listener.on_message(
        {
            "type": "tool_call_request",
            "id": "c1",
            "name": "turn_on",
            "arguments": {"entity_id": "light.k"},
        }
    )
    for _ in range(50):
        if sent:
            break
        await asyncio.sleep(0.01)
    assert sent == [{"type": "tool_call_result", "id": "c1", "result": "light.k is on"}]
    await listener.close()
