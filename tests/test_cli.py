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


def test_an_unknown_wake_word_is_refused_before_credentials(capsys):
    assert main(["run", "--wake-word", "hey_toaster"]) == EXIT_CONFIG
    err = capsys.readouterr().err
    assert err.count("\n") == 1  # one line, no traceback
    assert "wake word 'hey_toaster'" in err and "hey_jarvis" in err


def test_download_models_with_an_unknown_wake_word_is_one_line(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("ROARK_DEVICE_MODEL_DIR", str(tmp_path))
    from roark_device.wakeword import models

    monkeypatch.setattr(models, "ensure_model", lambda name, directory=None, **_: tmp_path / name)
    assert main(["download-models", "hey_toaster"]) == EXIT_CONFIG
    err = capsys.readouterr().err
    assert "Configuration: wake word 'hey_toaster'" in err
    assert "Traceback" not in err


class _NoInputSounddevice:
    class PortAudioError(Exception):
        pass

    def query_devices(self, device, kind):
        if kind == "input":
            raise self.PortAudioError(f"Error querying device {-1 if device is None else device}")
        return {"default_samplerate": 48_000}


@pytest.mark.parametrize(
    ("args", "expected"),
    [
        ([], "No microphone: this machine has no default input device"),
        (["--input-device", "USB"], "No microphone matching 'USB'"),
    ],
)
def test_no_microphone_is_one_line(args, expected, monkeypatch, capsys):
    from roark_device.audio import sounddevice_io

    monkeypatch.setattr(sounddevice_io, "_sounddevice", _NoInputSounddevice)
    assert main(["test-mic", "--seconds", "0.1", *args]) == EXIT_CONFIG
    err = capsys.readouterr().err
    assert expected in err
    assert "roark-device devices" in err and "--input-device" in err
    assert err.count("\n") == 1


def test_pipecat_logs_only_warnings_unless_verbose(capsys):
    from loguru import logger as loguru_logger

    from roark_device.cli import _setup_logging

    try:
        _setup_logging("INFO")
        loguru_logger.debug("ICE gathering state is gathering")
        loguru_logger.warning("something worth seeing")
        err = capsys.readouterr().err
        assert "something worth seeing" in err and "ICE gathering" not in err
        _setup_logging("DEBUG")  # -v
        loguru_logger.debug("ICE gathering state is gathering")
        assert "ICE gathering" in capsys.readouterr().err
    finally:
        loguru_logger.remove()
        loguru_logger.add(sys.stderr)


def test_run_takes_session_tools(monkeypatch, tmp_path):
    from roark_device import cli

    seen = {}

    async def fake_run(config, *, keyboard, once):
        seen["session_tools"] = config.session_tools
        return 0

    monkeypatch.setattr(cli, "_run", fake_run)
    monkeypatch.setenv("ROARK_API_KEY", "k")
    monkeypatch.setenv("ROARK_AGENT_ID", "a")
    (tmp_path / "empty.toml").write_text("")
    assert main(["run", "--config", str(tmp_path / "empty.toml"), "--session-tools"]) == 0
    assert seen == {"session_tools": True}
    assert main(["run", "--config", str(tmp_path / "empty.toml")]) == 0
    assert seen == {"session_tools": False}
