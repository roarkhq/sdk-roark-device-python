from __future__ import annotations

from pathlib import Path

import pytest

from roark_device import ConfigError, RoarkDevice, load_config
from roark_device.signaling import DEFAULT_BASE_URL


def test_defaults_without_a_file():
    config = load_config()
    assert config.source is None
    assert config.base_url == DEFAULT_BASE_URL == "https://api.roark.ai"
    assert config.wake_word == "hey_jarvis"
    assert config.half_duplex is True
    assert config.echo_cancellation is False
    with pytest.raises(ConfigError, match="ROARK_API_KEY"):
        config.require_credentials()


def test_environment_supplies_the_key_and_agent(monkeypatch):
    monkeypatch.setenv("ROARK_API_KEY", "rk_env")
    monkeypatch.setenv("ROARK_AGENT_ID", "agent-env")
    assert load_config().require_credentials() == ("rk_env", "agent-env")


def test_the_file_in_the_working_directory_then_env_then_overrides(monkeypatch, tmp_path):
    Path("roark-device.toml").write_text(
        """
agent_id = "agent-file"
wake_word = "alexa"
wake_threshold = 0.6
input_device = "USB"
output_device = 2
silence_timeout_secs = 20
stop_phrases = ["stop", "bye now"]
half_duplex = false
echo_cancellation = true
"""
    )
    monkeypatch.setenv("ROARK_API_KEY", "rk_env")
    monkeypatch.setenv("ROARK_WAKE_WORD", "hey_mycroft")
    config = load_config(agent_id=None, input_device="seeed")
    assert config.source == tmp_path / "roark-device.toml"
    assert config.agent_id == "agent-file"
    assert config.api_key == "rk_env"
    assert config.wake_word == "hey_mycroft"  # env beats the file
    assert config.input_device == "seeed"  # an override beats both
    assert config.output_device == 2
    assert config.silence_timeout_secs == 20.0
    assert config.stop_phrases == ["stop", "bye now"]
    assert config.half_duplex is False and config.echo_cancellation is True


def test_a_device_table_is_accepted(tmp_path):
    path = tmp_path / "custom.toml"
    path.write_text('[device]\nagent_id = "a1"\ninput_device = "3"\n')
    config = load_config(path)
    assert config.agent_id == "a1"
    assert config.input_device == 3


def test_xdg_config_location(monkeypatch, tmp_path):
    folder = tmp_path / "xdg" / "roark-device"
    folder.mkdir(parents=True)
    (folder / "roark-device.toml").write_text('agent_id = "from-xdg"\n')
    assert load_config().agent_id == "from-xdg"


@pytest.mark.parametrize(
    ("toml", "message"),
    [
        ('agentid = "x"', "Unknown setting"),
        ('half_duplex = "yes"', "half_duplex"),
        ("silence_timeout_secs = true", "silence_timeout_secs"),
        ("stop_phrases = [1]", "stop_phrases"),
        ("connect_attempts = 0", "connect_attempts"),
        ("agent_id = ", "Cannot read"),
    ],
)
def test_bad_files_name_the_problem(tmp_path, toml, message):
    path = tmp_path / "bad.toml"
    path.write_text(toml)
    with pytest.raises(ConfigError, match=message):
        load_config(path)


def test_a_missing_explicit_file_is_an_error(tmp_path):
    with pytest.raises(ConfigError, match="not found"):
        load_config(tmp_path / "nope.toml")


def test_device_from_config():
    config = load_config(api_key="k", agent_id="a", max_call_secs=60.0, half_duplex=False)
    device = RoarkDevice.from_config(config)
    assert (device.api_key, device.agent_id, device.base_url) == ("k", "a", DEFAULT_BASE_URL)
    assert device.max_call_secs == 60.0
    assert device.half_duplex is False


def test_session_tools_from_config(tmp_path):
    path = tmp_path / "session.toml"
    path.write_text("session_tools = true\n")
    config = load_config(path, api_key="k", agent_id="a")
    assert config.session_tools is True
    device = RoarkDevice.from_config(config)
    assert device.session_tools is True and device.registry.max_tools == 64
    assert RoarkDevice.from_config(config, session_tools=False).session_tools is False
    empty = tmp_path / "empty.toml"
    empty.write_text("")
    assert load_config(empty, api_key="k", agent_id="a").session_tools is False


def test_session_tools_must_be_a_bool(tmp_path):
    path = tmp_path / "bad.toml"
    path.write_text('session_tools = "yes"\n')
    with pytest.raises(ConfigError):
        load_config(path)


def test_context_from_config(tmp_path):
    path = tmp_path / "ctx.toml"
    path.write_text('context = "In the kitchen."\n')
    device = RoarkDevice.from_config(load_config(path, api_key="k", agent_id="a"))
    assert device.context == "In the kitchen."
    assert (
        RoarkDevice.from_config(load_config(path, api_key="k", agent_id="a"), context="x").context
        == "x"
    )
    empty = tmp_path / "empty.toml"
    empty.write_text("")
    assert RoarkDevice.from_config(load_config(empty, api_key="k", agent_id="a")).context is None
