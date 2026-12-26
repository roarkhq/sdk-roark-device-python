"""Loading device tools from modules: roark-device run --tools, tools = [...] in the config."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from roark_device.cli import main
from roark_device.config import load_config
from roark_device.errors import ConfigError
from roark_device.tool_loader import load_all, load_tools

REGISTRY = '''
from roark_device import ToolRegistry

registry = ToolRegistry()


@registry.tool
def ping() -> str:
    """Answer pong."""
    return "pong"
'''

HOOK = '''
from roark_device import ToolRegistry


def device_tools(config):
    registry = ToolRegistry()
    greeting = config.section("greeter").get("greeting", "hello")

    @registry.tool
    def greet() -> str:
        """Greet."""
        return greeting

    return registry
'''


def _many(n: int, prefix: str) -> str:
    lines = ["from roark_device import ToolRegistry", "registry = ToolRegistry()"]
    for i in range(n):
        lines += [
            "@registry.tool",
            f"def {prefix}{i}() -> str:",
            '    """A tool."""',
            "    return ''",
        ]
    return "\n".join(lines) + "\n"


def test_a_path_with_a_registry(tmp_path):
    (tmp_path / "pinger.py").write_text(REGISTRY)
    assert [t.name for t in load_tools(str(tmp_path / "pinger.py"))] == ["ping"]
    assert [t.name for t in load_tools(f"{tmp_path / 'pinger.py'}:registry")] == ["ping"]


async def test_the_hook_reads_its_config_table(tmp_path):
    (tmp_path / "greeter.py").write_text(HOOK)
    (tmp_path / "roark-device.toml").write_text(
        'tools = ["greeter.py"]\n\n[greeter]\ngreeting = "hi there"\n'
    )
    config = load_config(tmp_path / "roark-device.toml")
    registry = load_all(config.tools, config)
    reply = await registry.dispatch({"type": "tool_call_request", "id": "1", "name": "greet"})
    assert reply == {"type": "tool_call_result", "id": "1", "result": "hi there"}


def test_unknown_settings_are_still_refused(tmp_path):
    (tmp_path / "roark-device.toml").write_text('wake_wrd = "alexa"\n')
    with pytest.raises(ConfigError, match="Unknown setting"):
        load_config(tmp_path / "roark-device.toml")


def test_tables_under_device_style_configs(tmp_path):
    (tmp_path / "roark-device.toml").write_text(
        '[device]\nwake_word = "alexa"\n\n[greeter]\ngreeting = "yo"\n'
    )
    config = load_config(tmp_path / "roark-device.toml")
    assert config.wake_word == "alexa"
    assert config.section("greeter") == {"greeting": "yo"}
    assert config.section("absent") == {}


def test_more_than_sixteen_tools_across_modules(tmp_path):
    (tmp_path / "a.py").write_text(_many(10, "a"))
    (tmp_path / "b.py").write_text(_many(7, "b"))
    with pytest.raises(ConfigError, match="at most 16 tools"):
        load_all([str(tmp_path / "a.py"), str(tmp_path / "b.py")])


def test_missing_and_empty_modules(tmp_path):
    with pytest.raises(ConfigError, match="not found"):
        load_tools(str(tmp_path / "nope.py"))
    with pytest.raises(ConfigError, match="not found"):
        load_tools("no_such_module_here")
    (tmp_path / "empty.py").write_text("x = 1\n")
    with pytest.raises(ConfigError, match="offers no device tools"):
        load_tools(str(tmp_path / "empty.py"))
    with pytest.raises(ConfigError, match="no attribute"):
        load_tools(f"{tmp_path / 'empty.py'}:registry")


def test_cli_tools_takes_a_path(tmp_path, capsys):
    (tmp_path / "pinger.py").write_text(REGISTRY)
    assert main(["tools", str(tmp_path / "pinger.py")]) == 0
    entries = json.loads(capsys.readouterr().out)
    assert entries == [
        {
            "type": "device",
            "name": "ping",
            "description": "Answer pong.",
            "parameters": {},
            "required": [],
            "timeoutMs": 10000,
            "changesData": False,
        }
    ]


def test_cli_tools_defaults_to_the_config(tmp_path, capsys):
    Path("pinger.py").write_text(REGISTRY)
    Path("roark-device.toml").write_text('tools = ["pinger.py"]\n')
    assert main(["tools"]) == 0
    assert json.loads(capsys.readouterr().out)[0]["name"] == "ping"


def test_cli_tools_with_no_tools_of_your_own_lists_the_built_ins(tmp_path, capsys):
    assert main(["tools"]) == 0
    out, err = capsys.readouterr()
    assert json.loads(out) == []
    assert "No device tools of your own" in err
    assert (
        "Built-in defaults, answered when your tools do not define them: get_time, get_weather"
        in err
    )


def test_cli_run_with_a_broken_tools_module_is_a_config_error(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("ROARK_API_KEY", "k")
    monkeypatch.setenv("ROARK_AGENT_ID", "a")
    assert main(["run", "--push-to-talk", "--tools", "missing_tools.py"]) == 78
    assert "not found" in capsys.readouterr().err


def test_tool_limit_follows_session_tools():
    from roark_device.config import DeviceConfig
    from roark_device.tool_loader import tool_limit
    from roark_device.tools import MAX_DEVICE_TOOLS, MAX_SESSION_TOOLS

    assert tool_limit(DeviceConfig()) == MAX_DEVICE_TOOLS
    assert tool_limit(DeviceConfig(session_tools=True)) == MAX_SESSION_TOOLS


def test_the_tools_command_prints_session_entries_with_session_tools(tmp_path, capsys, monkeypatch):
    import json

    from roark_device.cli import _tools
    from roark_device.config import DeviceConfig

    module = tmp_path / "my_tools.py"
    module.write_text(
        "from roark_device import ToolRegistry\n"
        "registry = ToolRegistry(max_tools=64)\n"
        "for i in range(20):\n"
        "    registry.tool(name=f't{i}', description='A tool.')(lambda: 'ok')\n"
    )
    assert _tools([str(module)], DeviceConfig(session_tools=True)) == 0
    entries = json.loads(capsys.readouterr().out)
    assert len(entries) == 20
    assert set(entries[0]) == {"name", "description", "parameters", "changesData", "timeoutMs"}
