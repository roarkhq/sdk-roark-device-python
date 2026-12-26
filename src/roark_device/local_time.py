"""The device's local time zone, sent with each mint so the agent knows the local time.

Roark tells the agent the device's local time when the session starts, from the
``timezone`` (an IANA name) and ``utcOffsetMinutes`` in the mint body. The zone comes
from, in order: the ``timezone`` setting, ``$TZ``, ``/etc/timezone``, the target of the
``/etc/localtime`` symlink, and ``tzlocal`` when it is installed. The offset always
comes from the device's clock, so it is sent even when no zone name is found.
"""

from __future__ import annotations

import datetime
import importlib
import os
import re
from collections.abc import Mapping
from pathlib import Path

ETC_TIMEZONE = Path("/etc/timezone")
ETC_LOCALTIME = Path("/etc/localtime")

# "Europe/Malta", "America/Argentina/Buenos_Aires", "Etc/GMT-1", "UTC". Not POSIX TZ
# strings such as "CET-1CEST" or "EST5EDT", which name no zone.
_IANA = re.compile(r"^[A-Za-z][A-Za-z_]*(?:/[A-Za-z0-9][A-Za-z0-9_+\-]*)*$")
_POSIX_PREFIXES = ("posix/", "right/")


def valid_timezone(name: str) -> bool:
    """Whether ``name`` looks like an IANA zone (and is one, when the tz database is here)."""
    if not _IANA.match(name):
        return False
    try:
        import zoneinfo

        if not zoneinfo.available_timezones():
            return True  # no tz database to check against (Windows without tzdata)
        zoneinfo.ZoneInfo(name)
    except Exception:  # ZoneInfoNotFoundError (a KeyError), ValueError, OSError
        return False
    return True


def _zone_of(text: str | None) -> str | None:
    """The IANA name in a TZ value or a zoneinfo path, if there is one."""
    if not text:
        return None
    name = text.strip().lstrip(":")
    if "zoneinfo/" in name:
        name = name.split("zoneinfo/", 1)[1]
    for prefix in _POSIX_PREFIXES:
        if name.startswith(prefix):
            name = name[len(prefix) :]
    return name if name and valid_timezone(name) else None


def _from_etc_timezone(path: Path) -> str | None:
    try:
        lines = path.read_text().splitlines()
    except (OSError, UnicodeDecodeError):
        return None
    return _zone_of(lines[0]) if lines else None


def _from_localtime(path: Path) -> str | None:
    try:
        target = os.readlink(path)
    except OSError:
        return None
    return _zone_of(target)


def _from_tzlocal() -> str | None:
    try:
        tzlocal = importlib.import_module("tzlocal")  # optional: pip install tzlocal
    except ImportError:
        return None
    try:
        return _zone_of(str(tzlocal.get_localzone_name()))
    except Exception:
        return None


def detect_timezone(
    configured: str | None = None,
    *,
    environ: Mapping[str, str] | None = None,
    etc_timezone: Path = ETC_TIMEZONE,
    localtime: Path = ETC_LOCALTIME,
) -> str | None:
    """The device's IANA time zone, or None when it cannot be found."""
    if configured:
        return configured  # checked when the config was loaded
    env = os.environ if environ is None else environ
    return (
        _zone_of(env.get("TZ"))
        or _from_etc_timezone(etc_timezone)
        or _from_localtime(localtime)
        or _from_tzlocal()
    )


def utc_offset_minutes(now: datetime.datetime | None = None) -> int:
    """The device clock's offset from UTC right now, in minutes (east positive)."""
    local = (now or datetime.datetime.now()).astimezone()
    offset = local.utcoffset() or datetime.timedelta(0)
    return round(offset.total_seconds() / 60)
