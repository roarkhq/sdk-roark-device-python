"""Live dispatch: the agent's tool_call_request in, exactly one tool_call_result out."""

from __future__ import annotations

import asyncio
import re
import time
from typing import Annotated, Literal

import pytest

from roark_device.tools import (
    MAX_DEVICE_TOOLS,
    MAX_ERROR_CHARS,
    REPLY_MARGIN_SECS,
    Param,
    ToolCallListener,
    ToolDefinitionError,
    ToolRegistry,
)

EntityId = Annotated[str, Param("An entity id", pattern=r"^[a-z_]+\.[a-z0-9_]+$", max_length=64)]


def request(name: str, arguments=None, call_id: str = "c1") -> dict:
    return {"type": "tool_call_request", "id": call_id, "name": name, "arguments": arguments or {}}


@pytest.fixture
def registry() -> ToolRegistry:
    registry = ToolRegistry()

    @registry.tool(changes_data=True)
    async def turn_on(entity_id: EntityId) -> str:
        """Turn something on."""
        return f"{entity_id} is on."

    @registry.tool
    def get_state(entity_id: EntityId, detail: Literal["short", "full"] = "short") -> str:
        """Read an entity."""
        return f"{entity_id}: on ({detail})"

    @registry.tool
    async def set_level(level: Annotated[int, Param("Level", minimum=0, maximum=10)]) -> int:
        """Set a level."""
        return level * 10

    @registry.tool
    async def explode() -> str:
        """Always fails."""
        raise RuntimeError("the bulb is unplugged " + "!" * 1000)

    return registry


async def test_happy_path_returns_the_result_under_the_same_id(registry):
    reply = await registry.dispatch(request("turn_on", {"entity_id": "light.kitchen"}, "abc123"))
    assert reply == {"type": "tool_call_result", "id": "abc123", "result": "light.kitchen is on."}
    reply = await registry.dispatch(request("set_level", {"level": 3}))
    assert reply["result"] == "30"
    sync = await registry.dispatch(request("get_state", {"entity_id": "light.k", "detail": "full"}))
    assert sync["result"] == "light.k: on (full)"


async def test_a_null_optional_argument_takes_its_default(registry):
    reply = await registry.dispatch(request("get_state", {"entity_id": "light.k", "detail": None}))
    assert reply["result"] == "light.k: on (short)"


async def test_unknown_tool_is_an_error_naming_what_exists(registry):
    reply = await registry.dispatch(request("open_garage"))
    assert set(reply) == {"type", "id", "error"}
    assert reply["id"] == "c1"
    assert "no tool named 'open_garage'" in reply["error"]
    assert "turn_on" in reply["error"]


async def test_a_handler_exception_is_an_error_envelope(registry):
    reply = await registry.dispatch(request("explode"))
    assert set(reply) == {"type", "id", "error"}
    assert reply["type"] == "tool_call_result"
    assert reply["error"].startswith("explode failed: the bulb is unplugged")
    assert len(reply["error"]) <= MAX_ERROR_CHARS


@pytest.mark.parametrize(
    ("name", "arguments", "problem"),
    [
        ("turn_on", {}, "entity_id is required"),
        ("turn_on", {"entity_id": 5}, "entity_id must be a string"),
        ("turn_on", {"entity_id": "Kitchen Light"}, "entity_id is not in the expected form"),
        ("turn_on", {"entity_id": "light." + "a" * 70}, "at most 64 characters"),
        ("turn_on", {"entity_id": "light.k", "brightness": 3}, "brightness is not an argument"),
        ("get_state", {"entity_id": "light.k", "detail": "everything"}, 'one of "short", "full"'),
        ("set_level", {"level": 11}, "level must be at most 10"),
        ("set_level", {"level": 2.5}, "level must be an integer"),
        ("set_level", {"level": True}, "level must be an integer"),
    ],
)
async def test_arguments_outside_the_schema_never_reach_the_handler(
    registry, name, arguments, problem
):
    reply = await registry.dispatch(request(name, arguments))
    assert "result" not in reply
    assert "invalid arguments" in reply["error"]
    assert problem in reply["error"]


async def test_arguments_as_a_json_string_or_garbage(registry):
    ok = await registry.dispatch(request("set_level", '{"level": 1}'))
    assert ok["result"] == "10"
    assert "not valid JSON" in (await registry.dispatch(request("set_level", "{")))["error"]
    assert "must be an object" in (await registry.dispatch(request("set_level", [1])))["error"]


async def test_the_device_times_out_just_before_the_agent_would():
    registry = ToolRegistry()
    cancelled = asyncio.Event()

    @registry.tool(timeout=1)
    async def slow_read() -> str:
        """Slow."""
        try:
            await asyncio.sleep(5)
        except asyncio.CancelledError:
            cancelled.set()
            raise
        return "late"

    started = time.monotonic()
    reply = await registry.dispatch(request("slow_read"))
    elapsed = time.monotonic() - started
    assert reply["error"] == "slow_read did not finish within 1s."
    assert 1 - REPLY_MARGIN_SECS - 0.05 <= elapsed < 1.0  # before the agent's own 1 s timeout
    await asyncio.sleep(0)
    assert cancelled.is_set()  # a read-only tool is cancelled


async def test_a_tool_that_changes_data_finishes_even_after_timing_out():
    registry = ToolRegistry()
    finished = asyncio.Event()

    @registry.tool(timeout=1, changes_data=True)
    async def unlock_door() -> str:
        """Slow change."""
        await asyncio.sleep(1.2)
        finished.set()
        return "unlocked"

    reply = await registry.dispatch(request("unlock_door"))
    assert "did not finish within 1s" in reply["error"]
    assert not finished.is_set()
    await asyncio.wait_for(finished.wait(), 2)  # never abandoned halfway


async def test_the_listener_answers_concurrently_and_drops_replies_after_close(registry):
    sent: list[dict] = []
    listener = ToolCallListener(registry, sent.append)
    assert listener.on_message(request("turn_on", {"entity_id": "light.a"}, "1"))
    assert listener.on_message(request("set_level", {"level": 4}, "2"))
    assert listener.on_message(request("nope", call_id="3"))
    assert not listener.on_message({"type": "transcript"})
    for _ in range(100):
        if len(sent) == 3:
            break
        await asyncio.sleep(0.01)
    by_id = {m["id"]: m for m in sent}
    assert by_id["1"]["result"] == "light.a is on."
    assert by_id["2"]["result"] == "40"
    assert "no tool named" in by_id["3"]["error"]
    await listener.close()
    listener.on_message(request("set_level", {"level": 1}, "4"))
    await asyncio.sleep(0.05)
    assert len(sent) == 3  # the call is over: nothing more goes out


def test_at_most_16_tools_with_a_clear_message():
    registry = ToolRegistry()
    for i in range(MAX_DEVICE_TOOLS):
        registry.add(lambda: None, name=f"tool_{i}", description="d")
    with pytest.raises(ToolDefinitionError) as caught:
        registry.add(lambda: None, name="one_too_many", description="d")
    message = str(caught.value)
    assert "at most 16 tools" in message and "one_too_many" in message
    assert len(registry) == MAX_DEVICE_TOOLS


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"timeout": 0.5}, "1 to 30 seconds"),
        ({"timeout": 31}, "1 to 30 seconds"),
        ({"description": "x" * 1025}, "at most 1024"),
    ],
)
def test_limits_match_the_agents(options, message):
    options.setdefault("description", "d")
    with pytest.raises(ToolDefinitionError, match=message):
        ToolRegistry().add(lambda: None, name="t", **options)


def test_entries_fit_the_agent_configs_device_tool_schema(registry):
    for entry in registry.schemas():
        assert entry["type"] == "device"
        assert re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", entry["name"])
        assert 1 <= len(entry["description"]) <= 1024
        assert isinstance(entry["parameters"], dict)
        assert all(isinstance(p, dict) for p in entry["parameters"].values())
        assert set(entry["required"]) <= set(entry["parameters"])
        assert 1000 <= entry["timeoutMs"] <= 30000
        assert isinstance(entry["changesData"], bool)
    turn_on = registry.get("turn_on").schema()
    assert turn_on == {
        "type": "device",
        "name": "turn_on",
        "description": "Turn something on.",
        "parameters": {
            "entity_id": {
                "type": "string",
                "description": "An entity id",
                "pattern": r"^[a-z_]+\.[a-z0-9_]+$",
                "maxLength": 64,
            }
        },
        "required": ["entity_id"],
        "timeoutMs": 10000,
        "changesData": True,
    }


async def test_each_answer_is_logged_with_its_duration(caplog):
    import logging

    from roark_device.tools import ToolCallListener

    registry = ToolRegistry()

    @registry.tool
    def ping() -> str:
        """Pong."""
        return "pong"

    sent: list = []
    listener = ToolCallListener(registry, sent.append)
    with caplog.at_level(logging.INFO, logger="roark_device.tools"):
        listener.on_message({"type": "tool_call_request", "id": "c9", "name": "ping"})
        for _ in range(50):
            if sent:
                break
            await asyncio.sleep(0.01)
    lines = [r.getMessage() for r in caplog.records]
    assert "Agent called device tool ping (call c9)" in lines
    assert any(
        line.startswith("Device tool ping answered after ") and "(call c9)" in line
        for line in lines
    )
