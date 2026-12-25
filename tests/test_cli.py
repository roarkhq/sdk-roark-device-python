from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from roark_device import __version__
from roark_device.cli import EXIT_CONFIG, main


def test_version(capsys):
    with pytest.raises(SystemExit) as exited:
        main(["--version"])
    assert exited.value.code == 0
    assert __version__ in capsys.readouterr().out


def test_run_without_credentials_is_a_config_error(capsys):
    assert main(["run", "--push-to-talk"]) == EXIT_CONFIG
    assert "ROARK_API_KEY" in capsys.readouterr().err


def test_run_without_an_agent_is_a_config_error(monkeypatch, capsys):
    monkeypatch.setenv("ROARK_API_KEY", "k")
    assert main(["run", "--push-to-talk"]) == EXIT_CONFIG
    assert "--agent" in capsys.readouterr().err


def test_tools_prints_the_schemas(tmp_path, monkeypatch, capsys):
    Path("my_tools.py").write_text(
        '''
from roark_device import RoarkDevice

device = RoarkDevice(api_key="k", agent_id="a")


@device.tool
def turn_on(entity_id: str) -> str:
    """Turn on an entity."""
    return "ok"
'''
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    try:
        assert main(["tools", "my_tools:device"]) == 0
    finally:
        sys.modules.pop("my_tools", None)
    schemas = json.loads(capsys.readouterr().out)
    assert schemas[0]["name"] == "turn_on"
    assert schemas[0]["type"] == "device"
    assert schemas[0]["required"] == ["entity_id"]
