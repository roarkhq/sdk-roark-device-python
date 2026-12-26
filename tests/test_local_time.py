from __future__ import annotations

import datetime
import logging
import os
import sys
import types
from pathlib import Path

import pytest
from handshake import AGENT, API_KEY, SESSION
from test_client import make_device

from roark_device import RoarkApiError, mint_device_conversation
from roark_device import client as client_module
from roark_device.config import load_config
from roark_device.errors import ConfigError
from roark_device.local_time import detect_timezone, utc_offset_minutes, valid_timezone

# --- detection order ---------------------------------------------------------------------------


@pytest.fixture
def system(tmp_path, monkeypatch):
    """A fake /etc: no TZ, no /etc/timezone, no /etc/localtime, no tzlocal."""
    monkeypatch.setitem(sys.modules, "tzlocal", None)  # import fails

    class System:
        def __init__(self) -> None:
            self.env: dict[str, str] = {}

        etc_timezone = tmp_path / "timezone"
        localtime = tmp_path / "localtime"

        def detect(self, configured: str | None = None) -> str | None:
            return detect_timezone(
                configured,
                environ=self.env,
                etc_timezone=self.etc_timezone,
                localtime=self.localtime,
            )

        def link_localtime(self, target: str) -> None:
            os.symlink(target, self.localtime)  # dangling is fine: only the link is read

        def tzlocal(self, name: str) -> None:
            fake = types.ModuleType("tzlocal")
            fake.get_localzone_name = lambda: name  # type: ignore[attr-defined]
            monkeypatch.setitem(sys.modules, "tzlocal", fake)

    return System()


def test_nothing_found_is_none(system):
    assert system.detect() is None


def test_each_source_is_used_when_the_ones_before_it_are_missing(system):
    system.tzlocal("Asia/Tokyo")
    assert system.detect() == "Asia/Tokyo"
    system.link_localtime("/usr/share/zoneinfo/America/New_York")
    assert system.detect() == "America/New_York"
    system.etc_timezone.write_text("Europe/Berlin\n")
    assert system.detect() == "Europe/Berlin"
    system.env["TZ"] = "Europe/Malta"
    assert system.detect() == "Europe/Malta"
    assert system.detect("Pacific/Auckland") == "Pacific/Auckland"  # the setting wins


def test_tz_forms(system):
    system.env["TZ"] = ":Europe/Malta"
    assert system.detect() == "Europe/Malta"
    system.env["TZ"] = "/usr/share/zoneinfo/Europe/Malta"
    assert system.detect() == "Europe/Malta"
    system.env["TZ"] = "CET-1CEST"  # a POSIX rule names no zone: fall through
    system.etc_timezone.write_text("Europe/Berlin\n")
    assert system.detect() == "Europe/Berlin"


def test_macos_and_posix_localtime_links(system):
    system.link_localtime("/var/db/timezone/zoneinfo/Europe/Malta")
    assert system.detect() == "Europe/Malta"
    system.localtime.unlink()
    system.link_localtime("../usr/share/zoneinfo/posix/Asia/Tokyo")
    assert system.detect() == "Asia/Tokyo"


def test_garbage_is_skipped(system):
    system.etc_timezone.write_text("not a zone\n")
    system.link_localtime("/somewhere/else")
    system.tzlocal("Nowhere/Special")
    assert system.detect() is None


def test_valid_timezone():
    assert valid_timezone("Europe/Malta") and valid_timezone("UTC")
    assert not valid_timezone("Europe/Atlantis")
    assert not valid_timezone("EST5EDT ") and not valid_timezone("../etc/passwd")


def test_the_offset_comes_from_the_local_clock():
    now = datetime.datetime.now().astimezone()
    expected = round(now.utcoffset().total_seconds() / 60)  # type: ignore[union-attr]
    assert utc_offset_minutes() == expected
    assert isinstance(utc_offset_minutes(), int)


# --- the setting -------------------------------------------------------------------------------


def test_the_setting_from_the_file_the_environment_and_an_override(tmp_path, monkeypatch):
    Path("roark-device.toml").write_text('timezone = "Europe/Berlin"\n')
    assert load_config().timezone == "Europe/Berlin"
    monkeypatch.setenv("ROARK_TIMEZONE", "Europe/Malta")
    assert load_config().timezone == "Europe/Malta"
    assert load_config(timezone="Asia/Tokyo").timezone == "Asia/Tokyo"


def test_an_unknown_zone_is_a_config_error(tmp_path):
    Path("roark-device.toml").write_text('timezone = "Mars/Olympus"\n')
    with pytest.raises(ConfigError, match="not an IANA time zone"):
        load_config()


# --- the mint body -----------------------------------------------------------------------------


async def test_mint_sends_the_zone_and_the_offset(api):
    await mint_device_conversation(
        api.base_url, API_KEY, AGENT, timezone="Europe/Malta", utc_offset_minutes=60
    )
    assert api.first("mint").body == {
        "modality": "voice",
        "channel": "device",
        "timezone": "Europe/Malta",
        "utcOffsetMinutes": 60,
    }


async def test_the_device_mints_with_its_configured_zone_and_the_clock_offset(api):
    device = make_device(api, timezone="Pacific/Auckland")
    session = await device.connect()
    await session.end()
    body = api.first("mint").body
    assert body["timezone"] == "Pacific/Auckland"
    assert body["utcOffsetMinutes"] == utc_offset_minutes()


async def test_offset_only_when_no_zone_is_found(api, monkeypatch):
    monkeypatch.setattr(client_module, "detect_timezone", lambda configured: None)
    device = make_device(api)
    session = await device.connect()
    await session.end()
    body = api.first("mint").body
    assert "timezone" not in body
    assert body["utcOffsetMinutes"] == utc_offset_minutes()


# --- an API from before these fields ----------------------------------------------------------

OLD_API_REFUSAL = (
    400,
    {
        "type": "invalid_request_error",
        "code": "validation_error",
        "message": "Unrecognized key(s) in object: 'timezone', 'utcOffsetMinutes'",
    },
)


async def test_an_older_api_is_retried_once_without_the_fields(api, caplog):
    api.mint_responses = [OLD_API_REFUSAL, (201, None)]
    with caplog.at_level(logging.INFO, logger="roark_device.signaling"):
        conversation = await mint_device_conversation(
            api.base_url, API_KEY, AGENT, timezone="Europe/Malta", utc_offset_minutes=60
        )
    assert conversation.id == SESSION
    first, second = (c.body for c in api.calls if c.step == "mint")
    assert first["timezone"] == "Europe/Malta" and first["utcOffsetMinutes"] == 60
    assert second == {"modality": "voice", "channel": "device"}
    [line] = [r for r in caplog.records if "does not take" in r.getMessage()]
    assert line.levelno == logging.INFO
    assert line.getMessage() == (
        "Roark's API does not take timezone or utcOffsetMinutes yet; "
        "minting without the device's local time"
    )


async def test_a_field_named_only_in_the_details_still_retries(api):
    api.mint_responses = [
        (
            400,
            {
                "code": "validation_error",
                "message": "Invalid body",
                "details": ["utcOffsetMinutes: unrecognized"],
            },
        ),
        (201, None),
    ]
    await mint_device_conversation(api.base_url, API_KEY, AGENT, utc_offset_minutes=0)
    assert [("utcOffsetMinutes" in c.body) for c in api.calls if c.step == "mint"] == [True, False]


async def test_the_retry_happens_once(api):
    api.mint_responses = [OLD_API_REFUSAL]  # repeats
    with pytest.raises(RoarkApiError) as caught:
        await mint_device_conversation(
            api.base_url, API_KEY, AGENT, timezone="Europe/Malta", utc_offset_minutes=60
        )
    assert caught.value.status == 400
    assert api.count("mint") == 2


async def test_another_400_is_not_retried(api):
    api.mint_responses = [(400, {"code": "validation_error", "message": "modality is invalid"})]
    with pytest.raises(RoarkApiError):
        await mint_device_conversation(api.base_url, API_KEY, AGENT, utc_offset_minutes=60)
    assert api.count("mint") == 1


async def test_without_the_fields_a_400_naming_them_is_not_retried(api):
    api.mint_responses = [OLD_API_REFUSAL]
    with pytest.raises(RoarkApiError):
        await mint_device_conversation(api.base_url, API_KEY, AGENT)
    assert api.count("mint") == 1
