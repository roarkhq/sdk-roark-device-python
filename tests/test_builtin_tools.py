from __future__ import annotations

import asyncio
import json
import logging
import re
import sys
from pathlib import Path
from typing import Any, ClassVar

import pytest
from test_call import Harness, run_with

from roark_device import RoarkDevice, ToolRegistry
from roark_device import builtin_tools as builtins
from roark_device.cli import main
from roark_device.tools import ToolCallListener


def fresh_device() -> RoarkDevice:
    return RoarkDevice(api_key="k", agent_id="a")


async def answers(registry: ToolRegistry, *requests: dict[str, Any]) -> list[dict[str, Any]]:
    sent: list[dict[str, Any]] = []
    listener = ToolCallListener(registry, sent.append)
    for request in requests:
        assert listener.on_message({"type": "tool_call_request", **request})
    for _ in range(200):
        if len(sent) == len(requests):
            break
        await asyncio.sleep(0.01)
    await listener.close()
    return sorted(sent, key=lambda m: str(m["id"]))


def test_a_fresh_device_offers_the_built_ins_but_registers_none_of_its_own():
    device = fresh_device()
    assert device.registry.tools == []
    assert [t.name for t in device.registry.default_tools] == ["get_time", "get_weather"]


def test_the_built_in_entries_match_the_eval_example():
    entries = {e["name"]: e for e in builtins.builtin_tools().schemas()}
    assert entries["get_time"]["parameters"] == {} and entries["get_time"]["required"] == []
    assert entries["get_weather"]["parameters"]["location"]["type"] == "string"
    assert entries["get_weather"]["required"] == ["location"]
    assert entries["get_weather"]["timeoutMs"] == 8000
    assert entries["get_time"]["changesData"] is False


async def test_a_built_in_serves_a_call_no_tool_of_the_device_defines(caplog):
    device = fresh_device()
    with caplog.at_level(logging.INFO, logger="roark_device.tools"):
        [reply] = await answers(device.registry, {"id": "t1", "name": "get_time", "arguments": {}})
    assert reply["id"] == "t1" and "error" not in reply
    assert re.fullmatch(r"It's \w+day, \d{1,2}:\d\d [AP]M \(.+\)\.", reply["result"])
    assert re.search(
        r"Built-in device tool get_time answered after \d+ ms \(call t1\)", caplog.text
    )


async def test_the_devices_own_tool_overrides_the_built_in(caplog):
    device = fresh_device()

    @device.tool
    def get_time() -> str:
        """The time, my way."""
        return "Tea time."

    assert [t.name for t in device.registry.default_tools] == ["get_weather"]
    with caplog.at_level(logging.INFO, logger="roark_device.tools"):
        [reply] = await answers(device.registry, {"id": "t1", "name": "get_time"})
    assert reply == {"type": "tool_call_result", "id": "t1", "result": "Tea time."}
    assert "Device tool get_time answered after" in caplog.text
    assert "Built-in" not in caplog.text


async def test_a_tool_with_no_handler_and_no_built_in_is_still_an_error():
    device = fresh_device()
    [reply] = await answers(device.registry, {"id": "t1", "name": "turn_on", "arguments": {}})
    assert reply["id"] == "t1" and "result" not in reply
    assert reply["error"] == (
        "This device has no tool named 'turn_on' (it has: get_time, get_weather)."
    )


async def test_a_registry_without_defaults_serves_no_built_ins():
    [reply] = await answers(ToolRegistry(), {"id": "t1", "name": "get_time"})
    assert "no tool named 'get_time'" in reply["error"]


async def test_built_in_arguments_are_checked_like_any_tool():
    device = fresh_device()
    [reply] = await answers(device.registry, {"id": "t1", "name": "get_weather", "arguments": {}})
    assert "get_weather: invalid arguments" in reply["error"]


async def test_a_built_in_answers_on_a_real_calls_data_channel():
    h = Harness()

    async def script():
        await h.message({"type": "tool_call_request", "id": "t1", "name": "get_time"})
        for _ in range(100):
            if h.conn.sent_app_messages:
                break
            await asyncio.sleep(0.01)
        await h.message({"type": "ended", "reason": "completed"})

    await run_with(h, h.call(tools=fresh_device().registry), script)
    [reply] = h.conn.sent_app_messages
    assert reply["id"] == "t1" and reply["result"].startswith("It's ")


# --- get_weather against a fake Open-Meteo -----------------------------------------------------


class _FakeResponse:
    def __init__(self, body: dict[str, Any]) -> None:
        self._body = body

    async def __aenter__(self) -> _FakeResponse:
        return self

    async def __aexit__(self, *_: Any) -> None:
        return None

    async def json(self) -> dict[str, Any]:
        return self._body

    def raise_for_status(self) -> None:
        return None


class _FakeOpenMeteo:
    """Stands in for aiohttp.ClientSession: one place, and its current weather."""

    places: ClassVar[list[dict[str, Any]]] = []
    requests: ClassVar[list[tuple[str, dict[str, Any]]]] = []
    timeouts: ClassVar[list[float | None]] = []

    def __init__(self, *, timeout: Any) -> None:
        self.timeouts.append(timeout.total)

    async def __aenter__(self) -> _FakeOpenMeteo:
        return self

    async def __aexit__(self, *_: Any) -> None:
        return None

    def get(self, url: str, params: dict[str, Any]) -> _FakeResponse:
        self.requests.append((url, params))
        if url == builtins.GEOCODING_URL:
            return _FakeResponse({"results": self.places} if self.places else {})
        return _FakeResponse({"current": {"temperature_2m": 15.4, "weather_code": 3}})


@pytest.fixture
def open_meteo(monkeypatch):
    _FakeOpenMeteo.places = [{"name": "Valletta", "latitude": 35.9, "longitude": 14.5}]
    _FakeOpenMeteo.requests = []
    _FakeOpenMeteo.timeouts = []
    monkeypatch.setattr(builtins.aiohttp, "ClientSession", _FakeOpenMeteo)
    return _FakeOpenMeteo


async def test_get_weather_asks_open_meteo_with_a_timeout(open_meteo):
    device = fresh_device()
    [reply] = await answers(
        device.registry, {"id": "w1", "name": "get_weather", "arguments": {"location": "Valletta"}}
    )
    assert reply["result"] == "In Valletta it's overcast and 15°C."
    assert open_meteo.timeouts == [6]
    (geo_url, geo), (forecast_url, forecast) = open_meteo.requests
    assert geo_url == builtins.GEOCODING_URL and geo == {"name": "Valletta", "count": 1}
    assert forecast_url == builtins.FORECAST_URL
    assert forecast["latitude"] == 35.9 and forecast["current"] == "temperature_2m,weather_code"


async def test_get_weather_for_an_unknown_place(open_meteo):
    open_meteo.places = []
    assert await builtins.get_weather("Atlantis") == "I couldn't find a place called Atlantis."
    assert len(open_meteo.requests) == 1


# --- the CLI ------------------------------------------------------------------------------------


def test_cli_tools_builtin_prints_their_entries(capsys):
    assert main(["tools", "--builtin"]) == 0
    entries = json.loads(capsys.readouterr().out)
    assert [e["name"] for e in entries] == ["get_time", "get_weather"]
    assert all(e["type"] == "device" for e in entries)


def test_cli_tools_keeps_your_tools_apart_from_the_built_ins(tmp_path, capsys):
    Path("my_tools.py").write_text(
        '''
from roark_device import ToolRegistry

device = ToolRegistry()


@device.tool
def get_time() -> str:
    """The time, my way."""
    return "Tea time."


@device.tool
def turn_on(entity_id: str) -> str:
    """Turn on an entity."""
    return "ok"
'''
    )
    try:
        assert main(["tools", "my_tools.py"]) == 0
    finally:
        sys.modules.pop("my_tools", None)
    out, err = capsys.readouterr()
    assert [e["name"] for e in json.loads(out)] == ["get_time", "turn_on"]
    assert "Built-in defaults, answered when your tools do not define them: get_weather" in err
    assert "Your tools override the built-in get_time" in err
