"""Session tools and context: the device's tools and a prompt text go with each call."""

from __future__ import annotations

import json
import logging

import pytest
from handshake import AGENT, API_KEY, CLIENT_TOKEN, SESSION
from test_client import make_device

from roark_device import (
    RoarkApiError,
    RoarkDevice,
    Tool,
    ToolRegistry,
    join_device_session,
    mint_device_conversation,
)
from roark_device import client as client_module
from roark_device.signaling import MAX_CONTEXT_BYTES, fit_context
from roark_device.tools import (
    MAX_DESCRIPTION_CHARS,
    MAX_DEVICE_TOOLS,
    MAX_SESSION_TOOLS,
    MAX_SESSION_TOOLS_BYTES,
    RESERVED_TOOL_NAMES,
    ToolDefinitionError,
)

TOOLS = [
    {
        "name": "set_light",
        "description": "Turn a light on or off.",
        "parameters": {
            "type": "object",
            "properties": {
                "name": {"type": "string"},
                "on": {"type": "boolean"},
                "rooms": {"type": "array", "items": {"type": "string"}},
            },
            "required": ["name", "on"],
        },
        "changesData": True,
        "timeoutMs": 5000,
    }
]


def refusal(*fields: str) -> tuple[int, dict]:
    keys = ", ".join(f"'{f}'" for f in fields)
    return (
        400,
        {"code": "validation_error", "message": f"Unrecognized key(s) in object: {keys}"},
    )


# --- the entries ---------------------------------------------------------------------------------


def test_a_session_entry_keeps_the_full_schema():
    registry = ToolRegistry(max_tools=MAX_SESSION_TOOLS)

    @registry.tool(timeout=2.5, changes_data=True)
    async def set_light(name: str, rooms: list[str], level: int = 50) -> str:
        """Set a light."""
        return "ok"

    [entry] = registry.session_entries()
    assert entry["name"] == "set_light"
    assert entry["description"] == "Set a light."
    assert entry["changesData"] is True and entry["timeoutMs"] == 2500
    props = entry["parameters"]["properties"]
    assert props["rooms"]["type"] == "array"
    assert props["level"]["type"] == "integer"
    assert entry["parameters"] == registry.tools[0].parameters


def test_session_entries_add_the_defaults_no_tool_overrides():
    defaults = ToolRegistry()
    defaults.include(
        Tool("get_time", "Time.", {"type": "object", "properties": {}}, _ok, 5.0, False)
    )
    defaults.include(
        Tool("get_weather", "Weather.", {"type": "object", "properties": {}}, _ok, 5.0, False)
    )
    registry = ToolRegistry(defaults=defaults, max_tools=MAX_SESSION_TOOLS)
    registry.include(
        Tool("get_weather", "Mine.", {"type": "object", "properties": {}}, _ok, 5.0, False)
    )
    names = [(e["name"], e["description"]) for e in registry.session_entries()]
    assert names == [("get_weather", "Mine."), ("get_time", "Time.")]


def test_the_registry_cap_follows_max_tools():
    small = ToolRegistry()
    for i in range(MAX_DEVICE_TOOLS):
        small.include(_tool(i))
    with pytest.raises(ToolDefinitionError, match=f"up to {MAX_SESSION_TOOLS} with session"):
        small.include(_tool(99))
    large = ToolRegistry(max_tools=MAX_SESSION_TOOLS)
    for i in range(MAX_SESSION_TOOLS):
        large.include(_tool(i))
    with pytest.raises(ToolDefinitionError, match=f"at most {MAX_SESSION_TOOLS} tools,"):
        large.include(_tool(99))


def test_session_entries_stop_at_the_cap(caplog):
    defaults = ToolRegistry()
    defaults.include(_tool(1000))
    registry = ToolRegistry(defaults=defaults, max_tools=MAX_SESSION_TOOLS)
    for i in range(MAX_SESSION_TOOLS):
        registry.include(_tool(i))
    with caplog.at_level(logging.WARNING):
        entries = registry.session_entries()
    assert len(entries) == MAX_SESSION_TOOLS
    assert "t1000" not in {e["name"] for e in entries}
    assert any("left out" in r.getMessage() for r in caplog.records)


def test_context_is_cut_to_the_limit_on_a_character_boundary():
    assert fit_context("short") == "short"
    text = "é" * MAX_CONTEXT_BYTES  # two bytes each
    cut = fit_context(text)
    assert len(cut.encode("utf-8")) <= MAX_CONTEXT_BYTES
    assert cut == "é" * (MAX_CONTEXT_BYTES // 2)


def test_context_is_trimmed_before_it_is_measured():
    assert fit_context("  \n hello \n ") == "hello"
    text = " " * 100 + "x" * MAX_CONTEXT_BYTES + "\n"
    assert fit_context(text) == "x" * MAX_CONTEXT_BYTES  # the padding never costs content


def test_a_cut_in_the_middle_of_a_character_drops_that_character():
    text = "a" + "é" * MAX_CONTEXT_BYTES  # byte 8192 is the first half of an é
    cut = fit_context(text)
    assert cut == "a" + "é" * ((MAX_CONTEXT_BYTES - 1) // 2)
    assert len(cut.encode("utf-8")) == MAX_CONTEXT_BYTES - 1


# --- mint and connect ----------------------------------------------------------------------------


async def test_mint_carries_tools_and_context(api):
    await mint_device_conversation(api.base_url, API_KEY, AGENT, tools=TOOLS, context="It is warm.")
    body = api.first("mint").body
    assert body["tools"] == TOOLS
    assert body["context"] == "It is warm."


async def test_mint_without_them_sends_neither(api):
    await mint_device_conversation(api.base_url, API_KEY, AGENT)
    assert "tools" not in api.first("mint").body
    assert "context" not in api.first("mint").body


async def test_an_api_without_them_gets_the_mint_again_without_them(api, caplog):
    api.mint_responses = [refusal("tools", "context"), (201, None)]
    with caplog.at_level(logging.INFO, logger="roark_device.signaling"):
        conversation = await mint_device_conversation(
            api.base_url, API_KEY, AGENT, timezone="Europe/Malta", tools=TOOLS, context="x"
        )
    assert conversation.id == SESSION
    first, second = (c.body for c in api.calls if c.step == "mint")
    assert "tools" in first and "context" in first
    assert "tools" not in second and "context" not in second
    assert second["timezone"] == "Europe/Malta"  # only the refused fields are dropped
    [line] = [r for r in caplog.records if "does not take" in r.getMessage()]
    assert line.levelno == logging.WARNING  # the agent goes without the device's tools


async def test_fields_refused_one_after_another_are_each_dropped(api):
    api.mint_responses = [refusal("context"), refusal("timezone"), (201, None)]
    await mint_device_conversation(
        api.base_url, API_KEY, AGENT, timezone="UTC", utc_offset_minutes=0, context="x"
    )
    bodies = [c.body for c in api.calls if c.step == "mint"]
    assert len(bodies) == 3
    assert "context" not in bodies[1] and "timezone" in bodies[1]
    # The zone and the offset go together.
    assert bodies[2] == {"modality": "voice", "channel": "device"}


@pytest.mark.parametrize(
    "body",
    [
        {"code": "validation_error", "message": "tools.0.parameters: Expected object"},
        {"code": "validation_error", "message": "Invalid context"},
        {"code": "validation_error", "message": "context: String must contain at most 8192"},
        {
            "code": "validation_error",
            "message": "Invalid body",
            "details": [{"path": ["tools", 0], "message": "Unrecognized key(s) in object: 'x'"}],
        },
        {
            "code": "validation_error",
            "message": "tools.0: Unrecognized key(s) in object: 'context'",
        },
        {
            "code": "validation_error",
            "message": "Invalid body",
            # Inside a tool's schema: a key that happens to share a top-level field's name.
            "details": [
                {"path": ["tools", 0], "message": "Unrecognized key(s) in object: 'context'"}
            ],
        },
        # Zod flatten(): field-scoped messages.
        {
            "message": "Invalid body",
            "errors": {
                "formErrors": [],
                "fieldErrors": {"tools": ["Unrecognized key(s) in object: 'context'"]},
            },
        },
        # Zod format() / a path-keyed map.
        {
            "message": "Invalid body",
            "details": {"tools.0": "Unrecognized key(s) in object: 'context'"},
        },
        {
            "message": "Invalid body",
            "details": {"tools": {"_errors": ["Unrecognized key(s) in object: 'context'"]}},
        },
        # A detail that only starts like the unknown-key form.
        {"message": "Invalid body", "details": ["tools: Unrecognized key(s) in object: 'x'"]},
        {"message": "Invalid body", "details": ["context: Unrecognized value"]},
        # An unquoted listing takes only key-shaped names.
        {"message": "Unrecognized key(s) in object: tools are not allowed"},
    ],
)
async def test_a_400_about_a_field_value_is_a_real_refusal(api, body):
    api.mint_responses = [(400, body)]
    with pytest.raises(RoarkApiError):
        await mint_device_conversation(api.base_url, API_KEY, AGENT, tools=TOOLS, context="x")
    assert api.count("mint") == 1


async def test_an_unknown_key_issue_without_a_path_is_dropped(api):
    issue = {
        "code": "unrecognized_keys",
        "path": [],
        "message": "Unrecognized key(s) in object: 'tools'",
    }
    api.mint_responses = [(400, {"message": "Invalid body", "details": [issue]}), (201, None)]
    await mint_device_conversation(api.base_url, API_KEY, AGENT, tools=TOOLS, context="x")
    second = [c.body for c in api.calls if c.step == "mint"][1]
    assert "tools" not in second and second["context"] == "x"


@pytest.mark.parametrize(
    "body",
    [
        {"message": "Unrecognized key(s) in object: 'tools', 'context'"},
        {"error": {"message": 'Unrecognized key(s) in object: "tools", "context"'}},
        {
            "message": "Invalid body",
            "error": {
                "message": "Invalid body",
                "details": ["tools: unrecognized", "context: unrecognized"],
            },
        },
        {
            "message": "Invalid body",
            "details": ["tools: unrecognized", "context: unrecognized key"],
        },
        {"message": "Unrecognized key(s) in object: tools, context"},
    ],
)
async def test_unknown_key_forms_about_the_body_drop_the_fields(api, body):
    api.mint_responses = [(400, body), (201, None)]
    await mint_device_conversation(api.base_url, API_KEY, AGENT, tools=TOOLS, context="x")
    second = [c.body for c in api.calls if c.step == "mint"][1]
    assert "tools" not in second and "context" not in second


async def test_an_unknown_key_error_that_is_not_a_400_is_a_real_refusal(api):
    api.mint_responses = [(422, {"message": "Unrecognized key(s) in object: 'tools'"})]
    with pytest.raises(RoarkApiError):
        await mint_device_conversation(api.base_url, API_KEY, AGENT, tools=TOOLS)
    assert api.count("mint") == 1


async def test_a_connect_refusing_everything_goes_with_no_body(api):
    api.connect_refusals = [refusal("tools", "context")]
    session = await join_device_session(
        api.base_url, CLIENT_TOKEN, connection_factory=_factory(), tools=TOOLS, context="hi"
    )
    await session.end()
    bodies = [c.body for c in api.calls if c.step == "connect"]
    assert bodies == [{"tools": TOOLS, "context": "hi"}, None]


async def test_a_refusal_of_something_else_is_not_retried(api):
    api.mint_responses = [refusal("modality")]
    with pytest.raises(Exception, match="modality"):
        await mint_device_conversation(api.base_url, API_KEY, AGENT, tools=TOOLS)
    assert api.count("mint") == 1


async def test_connect_carries_tools_and_context_when_given(api):
    session = await join_device_session(
        api.base_url, CLIENT_TOKEN, connection_factory=_factory(), tools=TOOLS, context="hi"
    )
    await session.end()
    assert api.first("connect").body == {"tools": TOOLS, "context": "hi"}


async def test_connect_without_them_has_no_body(api):
    session = await join_device_session(api.base_url, CLIENT_TOKEN, connection_factory=_factory())
    await session.end()
    assert api.first("connect").body is None


async def test_a_connect_refusing_them_is_sent_again_without(api):
    api.connect_refusals = [refusal("context")]
    session = await join_device_session(
        api.base_url, CLIENT_TOKEN, connection_factory=_factory(), tools=TOOLS, context="hi"
    )
    await session.end()
    bodies = [c.body for c in api.calls if c.step == "connect"]
    assert bodies == [{"tools": TOOLS, "context": "hi"}, {"tools": TOOLS}]


# --- the device ----------------------------------------------------------------------------------


async def test_a_device_with_session_tools_sends_them_and_its_context(api):
    calls = 0

    async def snapshot() -> str:
        nonlocal calls
        calls += 1
        return f"snapshot {calls}"

    device = make_device(api, session_tools=True, context=snapshot)
    assert device.registry.max_tools == MAX_SESSION_TOOLS

    @device.tool
    async def set_scene(scenes: list[str]) -> str:
        """Set scenes."""
        return "ok"

    for _ in range(2):
        session = await device.connect()
        await session.end()
    first, second = (c.body for c in api.calls if c.step == "mint")
    names = [t["name"] for t in first["tools"]]
    assert names[0] == "set_scene" and "get_time" in names  # built-ins ride along
    assert first["tools"][0]["parameters"]["properties"]["scenes"]["type"] == "array"
    assert (first["context"], second["context"]) == ("snapshot 1", "snapshot 2")


async def test_a_device_without_session_tools_sends_no_tools(api):
    device = make_device(api, context="fixed")
    assert device.registry.max_tools == MAX_DEVICE_TOOLS
    session = await device.connect()
    await session.end()
    body = api.first("mint").body
    assert "tools" not in body and body["context"] == "fixed"


async def test_a_failing_context_function_does_not_stop_the_call(api, caplog):
    def broken() -> str:
        raise RuntimeError("HA is down")

    device = make_device(api, context=broken)
    with caplog.at_level(logging.ERROR):
        session = await device.connect()
    await session.end()
    assert "context" not in api.first("mint").body
    assert any("context function failed" in r.getMessage() for r in caplog.records)


async def test_a_sync_context_function_runs_off_the_event_loop(api):
    import threading

    loop_thread = threading.get_ident()
    ran_on: list[int] = []

    def snapshot() -> str:
        ran_on.append(threading.get_ident())
        return "sync"

    device = make_device(api, context=snapshot)
    session = await device.connect()
    await session.end()
    assert api.first("mint").body["context"] == "sync"
    assert ran_on and ran_on[0] != loop_thread


async def test_a_slow_context_function_is_given_up_on(api, monkeypatch, caplog):
    import asyncio

    monkeypatch.setattr(client_module, "CONTEXT_TIMEOUT_SECS", 0.05)

    async def slow() -> str:
        await asyncio.sleep(5)
        return "late"

    device = make_device(api, context=slow)
    with caplog.at_level(logging.WARNING):
        session = await device.connect()
    await session.end()
    assert "context" not in api.first("mint").body
    assert any("took over" in r.getMessage() for r in caplog.records)


async def test_a_context_function_returning_a_non_string_is_logged(api, caplog):
    device = make_device(api, context=lambda: {"temp": 20})
    with caplog.at_level(logging.WARNING):
        session = await device.connect()
    await session.end()
    assert "context" not in api.first("mint").body
    assert any("not a string" in r.getMessage() for r in caplog.records)


@pytest.mark.parametrize(
    ("session_tools", "limit"), [(True, MAX_SESSION_TOOLS), (False, MAX_DEVICE_TOOLS)]
)
def test_from_config_loads_tools_up_to_the_session_limit(monkeypatch, session_tools, limit):
    from roark_device import tool_loader
    from roark_device.config import DeviceConfig

    seen: list[int] = []

    def fake_load_all(targets, config=None, *, max_tools=MAX_DEVICE_TOOLS):
        seen.append(max_tools)
        return ToolRegistry(max_tools=max_tools)

    monkeypatch.setattr(tool_loader, "load_all", fake_load_all)
    config = DeviceConfig(api_key=API_KEY, agent_id=AGENT, tools=["x.py"])
    device = RoarkDevice.from_config(config, session_tools=session_tools)
    assert seen == [limit]
    assert device.registry.max_tools == limit


# --- helpers -------------------------------------------------------------------------------------


async def _ok(**_: object) -> str:
    return "ok"


async def _no_args() -> str:
    return "ok"


def _tool(i: int) -> Tool:
    return Tool(f"t{i}", "A tool.", {"type": "object", "properties": {}}, _ok, 5.0, False)


def _factory():
    from test_client import ScriptedConnection

    return lambda ice: ScriptedConnection(ice)


# --- Roark's limits on session tools -------------------------------------------------------------


def _named(name: str, description: str = "A tool.") -> Tool:
    return Tool(name, description, {"type": "object", "properties": {}}, _ok, 5.0, False)


def test_a_long_description_is_cut_to_the_limit_with_a_warning(caplog):
    tool = _named("long", "x" * 2000)
    with caplog.at_level(logging.WARNING):
        entry = tool.session_entry()
    assert entry["description"] == "x" * MAX_DESCRIPTION_CHARS
    assert any("is cut off" in r.getMessage() for r in caplog.records)


def test_the_description_limit_counts_as_roark_does():
    # An emoji is one Python character but two of JavaScript's (UTF-16) units.
    text = "😀" * MAX_DESCRIPTION_CHARS
    cut = _named("emoji", text).session_entry()["description"]
    assert cut == "😀" * (MAX_DESCRIPTION_CHARS // 2)
    assert len(cut.encode("utf-16-le")) // 2 == MAX_DESCRIPTION_CHARS
    odd = "a" + "😀" * MAX_DESCRIPTION_CHARS  # the last emoji would straddle the limit
    assert _named("odd", odd).session_entry()["description"] == "a" + "😀" * (
        (MAX_DESCRIPTION_CHARS - 1) // 2
    )


def test_a_description_at_the_limit_is_kept_whole(caplog):
    with caplog.at_level(logging.WARNING):
        entry = _named("exact", "y" * MAX_DESCRIPTION_CHARS).session_entry()
    assert entry["description"] == "y" * MAX_DESCRIPTION_CHARS
    assert not caplog.records


@pytest.mark.parametrize(
    ("name", "why"),
    [
        ("end_call", "keeps that name"),
        ("search_knowledge", "keeps that name"),
        ("handoff_to_sales", "keeps that name"),
        ("bad name", "letters, digits"),
        ("x" * 65, "letters, digits"),
    ],
)
def test_an_entry_roark_would_refuse_is_left_out(caplog, name, why):
    registry = ToolRegistry(max_tools=MAX_SESSION_TOOLS)
    registry.include(_named("good"))
    registry.include(_named(name))
    with caplog.at_level(logging.WARNING):
        names = [e["name"] for e in registry.session_entries()]
    assert names == ["good"]
    assert any(name in r.getMessage() and why in r.getMessage() for r in caplog.records)


def test_a_tool_without_a_description_is_left_out(caplog):
    registry = ToolRegistry(max_tools=MAX_SESSION_TOOLS)
    registry.include(_named("blank", "   "))
    with caplog.at_level(logging.WARNING):
        assert registry.session_entries() == []
    assert any("no description" in r.getMessage() for r in caplog.records)


def _compact(value) -> int:
    return len(json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))


def test_the_tools_stay_within_the_byte_limit(caplog):
    registry = ToolRegistry(max_tools=MAX_SESSION_TOOLS)
    big = {"type": "object", "properties": {"p": {"type": "string", "description": "z" * 20000}}}
    for i in range(4):
        registry.include(Tool(f"big{i}", "Big.", big, _ok, 5.0, False))
    registry.include(_named("small"))
    with caplog.at_level(logging.WARNING):
        entries = registry.session_entries()
    names = [e["name"] for e in entries]
    assert names == ["big0", "big1", "big2", "small"]  # big3 would pass the limit; small still fits
    assert _compact(entries) <= MAX_SESSION_TOOLS_BYTES
    assert any("big3" in r.getMessage() and "bytes" in r.getMessage() for r in caplog.records)


def _padded(name: str, pad: int) -> Tool:
    # Padding in a parameter's description: the tool's own description would be cut at 1024.
    schema = {"type": "object", "properties": {"p": {"type": "string", "description": "c" * pad}}}
    return Tool(name, "B", schema, _ok, 5.0, False)


def test_the_byte_count_is_javascripts_exactly():
    empty = _compact([_named("a").session_entry(), _padded("b", 0).session_entry()])
    pad = MAX_SESSION_TOOLS_BYTES - empty
    fits = ToolRegistry(max_tools=MAX_SESSION_TOOLS)
    fits.include(_named("a"))
    fits.include(_padded("b", pad))
    sent = fits.session_entries()
    assert [e["name"] for e in sent] == ["a", "b"]
    assert _compact(sent) == MAX_SESSION_TOOLS_BYTES  # exactly at the limit: kept
    over = ToolRegistry(max_tools=MAX_SESSION_TOOLS)
    over.include(_named("a"))
    over.include(_padded("b", pad + 1))
    assert [e["name"] for e in over.session_entries()] == ["a"]  # one byte over: left out


def test_the_reserved_names():
    assert {
        "end_call",
        "silence",
        "dtmf",
        "verbatim",
        "hold",
        "check_texts",
        "end_chat",
        "stay_silent",
        "transition_node",
        "search_knowledge",
    } == RESERVED_TOOL_NAMES


@pytest.mark.parametrize("name", ["lamp\n", "\nlamp", "lamp\r"])
def test_a_name_with_a_line_break_is_refused(name):
    registry = ToolRegistry(max_tools=MAX_SESSION_TOOLS)
    registry.include(_named(name))
    assert registry.session_entries() == []
    with pytest.raises(ToolDefinitionError, match="must be 1 to 64"):
        ToolRegistry().tool(name=name, description="x.")(_no_args)


@pytest.mark.parametrize(("given", "sent"), [(60.0, 30000), (0.2, 1000), (12.5, 12500)])
def test_a_directly_built_tool_s_timeout_is_kept_in_range(caplog, given, sent):
    tool = Tool("t", "A tool.", {"type": "object", "properties": {}}, _ok, given, False)
    with caplog.at_level(logging.WARNING):
        assert tool.session_entry()["timeoutMs"] == sent
    assert any("out of Roark's range" in r.getMessage() for r in caplog.records) is (given != 12.5)


def test_the_byte_count_matches_javascript_for_non_ascii():
    # node -e 'console.log(Buffer.byteLength(JSON.stringify([{name:"é",d:"日本 😀"}])))' -> 33
    from roark_device.tools import _json_bytes

    assert _json_bytes([{"name": "é", "d": "日本 😀"}]) == 33
    assert _json_bytes([{"a": 1, "b": [True, None]}]) == len(b'[{"a":1,"b":[true,null]}]')


def test_the_decorator_counts_the_description_as_javascript_does():
    registry = ToolRegistry()
    with pytest.raises(ToolDefinitionError, match="description"):
        # 600 characters to Python, 1200 to JavaScript: over the limit.
        registry.tool(name="emoji", description="😀" * 600)(_no_args)
    registry.tool(name="fits", description="😀" * 512)(_no_args)


def test_a_tool_that_is_not_valid_json_is_left_out(caplog):
    registry = ToolRegistry(max_tools=MAX_SESSION_TOOLS)
    nan = {"type": "object", "properties": {"x": {"type": "number", "maximum": float("nan")}}}
    registry.include(Tool("nan", "NaN.", nan, _ok, 5.0, False))
    registry.include(_named("surrogate", "bad \ud800 text"))
    registry.include(_named("good"))
    with caplog.at_level(logging.WARNING):
        assert [e["name"] for e in registry.session_entries()] == ["good"]
    assert sum("not valid JSON" in r.getMessage() for r in caplog.records) == 2


def test_a_lone_surrogate_in_the_context_does_not_fail_the_call():
    assert fit_context("snapshot \ud800 end") == "snapshot ? end"


@pytest.mark.parametrize("given", [float("nan"), float("inf"), float("-inf")])
def test_a_timeout_that_is_not_a_number_gets_the_default(caplog, given):
    from roark_device.tools import DEFAULT_TIMEOUT_SECS

    tool = Tool("t", "A tool.", {"type": "object", "properties": {}}, _ok, given, False)
    with caplog.at_level(logging.WARNING):
        assert tool.session_entry()["timeoutMs"] == round(DEFAULT_TIMEOUT_SECS * 1000)
    assert any("out of Roark's range" in r.getMessage() for r in caplog.records)


def test_a_schema_with_a_value_json_cannot_hold_is_left_out(caplog):
    registry = ToolRegistry(max_tools=MAX_SESSION_TOOLS)
    odd = {"type": "object", "properties": {"x": {"enum": {"a", "b"}}}}  # a set
    registry.include(Tool("set", "Set.", odd, _ok, 5.0, False))
    registry.include(_named("good"))
    with caplog.at_level(logging.WARNING):
        assert [e["name"] for e in registry.session_entries()] == ["good"]
    assert any(
        "'set'" in r.getMessage() and "not valid JSON" in r.getMessage() for r in caplog.records
    )


@pytest.mark.parametrize("given", ["5", None, True])
def test_a_timeout_that_is_not_a_number_at_all_gets_the_default(capsys, caplog, given):
    tool = Tool("t", "A tool.", {"type": "object", "properties": {}}, _ok, given, False)  # type: ignore[arg-type]
    with caplog.at_level(logging.WARNING):
        assert tool.session_entry()["timeoutMs"] == 10000
    [line] = [r.getMessage() for r in caplog.records if "out of Roark's range" in r.getMessage()]
    assert f"a timeout of {given!r} s" in line and "sending 10 s" in line
    assert "Logging error" not in capsys.readouterr().err
