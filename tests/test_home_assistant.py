"""examples/home_assistant against a fake Home Assistant on 127.0.0.1 (real HTTP)."""

from __future__ import annotations

import socket
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest
from aiohttp import web

from roark_device.config import load_config
from roark_device.tool_loader import _import, load_all, load_tools
from roark_device.tools import validate

EXAMPLE = Path(__file__).resolve().parent.parent / "examples" / "home_assistant"
MODULE = EXAMPLE / "home_assistant.py"
TOKEN = "ha_test_token"

STATES: dict[str, dict[str, Any]] = {
    "light.kitchen": {
        "entity_id": "light.kitchen",
        "state": "on",
        "attributes": {"friendly_name": "Kitchen light", "brightness": 102},
    },
    "sensor.outside_temperature": {
        "entity_id": "sensor.outside_temperature",
        "state": "12.5",
        "attributes": {"friendly_name": "Outside", "unit_of_measurement": "°C"},
    },
    "climate.living_room": {
        "entity_id": "climate.living_room",
        "state": "heat",
        "attributes": {
            "friendly_name": "Living room",
            "current_temperature": 20.5,
            "temperature": 21,
            "min_temp": 7,
            "max_temp": 30,
        },
    },
    "lock.front_door": {"entity_id": "lock.front_door", "state": "locked", "attributes": {}},
}


@dataclass
class FakeHomeAssistant:
    url: str = ""
    requests: list[tuple[str, str, dict[str, str], Any]] = field(default_factory=list)

    async def states(self, request: web.Request) -> web.Response:
        self.requests.append(("GET", request.path, dict(request.headers), None))
        if request.headers.get("Authorization") != f"Bearer {TOKEN}":
            return web.Response(status=401, text="401: Unauthorized")
        state = STATES.get(request.match_info["entity_id"])
        if state is None:
            return web.json_response({"message": "Entity not found."}, status=404)
        return web.json_response(state)

    async def services(self, request: web.Request) -> web.Response:
        body = await request.json()
        self.requests.append(("POST", request.path, dict(request.headers), body))
        if request.headers.get("Authorization") != f"Bearer {TOKEN}":
            return web.Response(status=401, text="401: Unauthorized")
        return web.json_response([])

    @property
    def service_calls(self) -> list[tuple[str, Any]]:
        return [(path, body) for method, path, _, body in self.requests if method == "POST"]


@pytest.fixture
async def ha():
    fake = FakeHomeAssistant()
    app = web.Application()
    app.router.add_get("/api/states/{entity_id}", fake.states)
    app.router.add_post("/api/services/{domain}/{service}", fake.services)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    port = runner.addresses[0][1]
    fake.url = f"http://127.0.0.1:{port}"
    yield fake
    await runner.cleanup()


def _config(tmp_path: Path, body: str = "") -> Any:
    path = tmp_path / "roark-device.toml"
    path.write_text(f'wake_word = "hey_jarvis"\n\n[home_assistant]\n{body}')
    return load_config(path)


@pytest.fixture
def registry(ha, tmp_path, monkeypatch):
    monkeypatch.setenv("HA_URL", ha.url)
    monkeypatch.setenv("HA_TOKEN", TOKEN)
    return load_all([str(MODULE)], _config(tmp_path))


async def _call(registry, name: str, **arguments: Any) -> dict[str, Any]:
    reply = await registry.dispatch(
        {"type": "tool_call_request", "id": "t1", "name": name, "arguments": arguments}
    )
    assert reply["type"] == "tool_call_result"
    assert reply["id"] == "t1"
    return reply


def test_the_example_offers_four_tight_tools(monkeypatch):
    monkeypatch.delenv("HA_TOKEN", raising=False)
    entries = {t.name: t.schema() for t in load_tools(str(MODULE))}  # no token needed
    assert list(entries) == ["turn_on", "turn_off", "set_temperature", "get_state"]
    for entry in entries.values():
        assert entry["type"] == "device"
        assert entry["required"] == list(entry["parameters"])
        entity = entry["parameters"]["entity_id"]
        assert entity["type"] == "string" and entity["maxLength"] == 128 and entity["pattern"]
    assert entries["turn_on"]["changesData"] and not entries["get_state"]["changesData"]
    assert entries["set_temperature"]["parameters"]["temperature"] == {
        "type": "number",
        "description": "Target temperature, in the thermostat's own unit",
        "minimum": 0,
        "maximum": 100,
    }


@pytest.mark.parametrize(
    ("name", "entity_id"),
    [
        ("turn_on", "lock.front_door"),  # not a switchable domain
        ("turn_on", "Light.Kitchen"),
        ("turn_off", "script.open_garage"),
        ("set_temperature", "light.kitchen"),
        ("get_state", "kitchen"),
    ],
)
def test_schemas_reject_what_the_tools_do_not_handle(name, entity_id, monkeypatch):
    tools = {t.name: t for t in load_tools(str(MODULE))}
    arguments: dict[str, Any] = {"entity_id": entity_id}
    if name == "set_temperature":
        arguments["temperature"] = 21
    assert validate(arguments, tools[name].parameters) is not None


async def test_turn_on_calls_the_service_with_the_token(ha, registry):
    reply = await _call(registry, "turn_on", entity_id="light.kitchen")
    assert reply["result"] == "Turned on Kitchen light."
    assert ha.service_calls == [
        ("/api/services/homeassistant/turn_on", {"entity_id": "light.kitchen"})
    ]
    method, path, headers, _ = ha.requests[0]
    assert (method, path) == ("GET", "/api/states/light.kitchen")  # checked it exists first
    assert headers["Authorization"] == f"Bearer {TOKEN}"
    post_headers = ha.requests[1][2]
    assert post_headers["Authorization"] == f"Bearer {TOKEN}"
    assert post_headers["Content-Type"] == "application/json"


async def test_turn_off(ha, registry):
    reply = await _call(registry, "turn_off", entity_id="light.kitchen")
    assert reply["result"] == "Turned off Kitchen light."
    assert ha.service_calls == [
        ("/api/services/homeassistant/turn_off", {"entity_id": "light.kitchen"})
    ]


async def test_set_temperature(ha, registry):
    reply = await _call(
        registry, "set_temperature", entity_id="climate.living_room", temperature=22.5
    )
    assert reply["result"] == "Set Living room to 22.5°."
    assert ha.service_calls == [
        (
            "/api/services/climate/set_temperature",
            {"entity_id": "climate.living_room", "temperature": 22.5},
        )
    ]


async def test_set_temperature_outside_the_thermostats_range(ha, registry):
    reply = await _call(
        registry, "set_temperature", entity_id="climate.living_room", temperature=35
    )
    assert reply["error"] == "set_temperature failed: Living room takes 7 to 30°."
    assert ha.service_calls == []


@pytest.mark.parametrize(
    ("entity_id", "said"),
    [
        ("light.kitchen", "Kitchen light is on at 40%."),
        ("sensor.outside_temperature", "Outside is 12.5°C."),
        ("climate.living_room", "Living room is heat, 20.5° now, set to 21°."),
    ],
)
async def test_get_state_is_one_short_sentence(registry, entity_id, said):
    assert (await _call(registry, "get_state", entity_id=entity_id))["result"] == said


async def test_unknown_entity(ha, registry):
    reply = await _call(registry, "turn_on", entity_id="light.attic")
    assert reply["error"] == "turn_on failed: Home Assistant has no entity light.attic."
    assert ha.service_calls == []  # a typo is not sent on as a silent no-op


async def test_bad_token(ha, registry, monkeypatch, tmp_path):
    monkeypatch.setenv("HA_TOKEN", "wrong")
    registry = load_all([str(MODULE)], _config(tmp_path))
    reply = await _call(registry, "get_state", entity_id="light.kitchen")
    assert (
        reply["error"]
        == "get_state failed: Home Assistant refused the access token; create a new one."
    )


async def test_no_token(registry, monkeypatch, tmp_path):
    monkeypatch.delenv("HA_TOKEN")
    registry = load_all([str(MODULE)], _config(tmp_path))
    reply = await _call(registry, "get_state", entity_id="light.kitchen")
    assert "no HA_TOKEN" in reply["error"]


async def test_unreachable(monkeypatch, tmp_path):
    with socket.socket() as s:  # a port nothing listens on
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    monkeypatch.setenv("HA_URL", f"http://127.0.0.1:{port}")
    monkeypatch.setenv("HA_TOKEN", TOKEN)
    registry = load_all([str(MODULE)], _config(tmp_path))
    reply = await _call(registry, "get_state", entity_id="light.kitchen")
    assert (
        reply["error"]
        == f"get_state failed: Cannot reach Home Assistant at http://127.0.0.1:{port}."
    )


async def test_allowlist_refuses_before_any_request(ha, monkeypatch, tmp_path):
    monkeypatch.setenv("HA_TOKEN", TOKEN)
    config = _config(
        tmp_path,
        f'url = "{ha.url}"\nallowed_entities = ["light.kitchen"]\nallowed_domains = ["light"]\n',
    )
    registry = load_all([str(MODULE)], config)
    assert (await _call(registry, "turn_on", entity_id="light.kitchen"))["result"]
    reply = await _call(registry, "turn_on", entity_id="switch.heater")
    assert reply["error"] == "turn_on failed: switch.heater is not one this device may control."
    reply = await _call(registry, "get_state", entity_id="sensor.outside_temperature")
    assert "not one this device may control" in reply["error"]
    assert [p for _, p, _, _ in ha.requests] == [
        "/api/states/light.kitchen",
        "/api/services/homeassistant/turn_on",
    ]


async def test_url_from_the_config_file(ha, monkeypatch, tmp_path):
    monkeypatch.delenv("HA_URL", raising=False)
    monkeypatch.setenv("HA_TOKEN", TOKEN)
    registry = load_all([str(MODULE)], _config(tmp_path, f'url = "{ha.url}/"\n'))
    assert (await _call(registry, "get_state", entity_id="light.kitchen"))["result"]


def test_unknown_home_assistant_setting(tmp_path):
    from roark_device.errors import ConfigError

    with pytest.raises(ConfigError, match="unknown setting"):
        load_all([str(MODULE)], _config(tmp_path, 'tokn = "x"\n'))


def test_default_url(monkeypatch):
    monkeypatch.delenv("HA_URL", raising=False)
    module = _import(str(MODULE))
    assert module.Settings.from_config(None, env={}).url == "http://homeassistant.local:8123"


def test_shipped_config_loads(monkeypatch):
    monkeypatch.delenv("HA_TOKEN", raising=False)
    config = load_config(EXAMPLE / "roark-device.toml")
    assert config.section("home_assistant")["url"] == "http://homeassistant.local:8123"
    tools = load_all(config.tools, config)  # relative to the toml
    assert [t.name for t in tools.tools] == ["turn_on", "turn_off", "set_temperature", "get_state"]
