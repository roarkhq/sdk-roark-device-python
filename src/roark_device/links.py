"""Links from a call on the device to the same conversation in the Roark app.

A device conversation's id becomes its call id once Roark has recorded the call,
and the app opens a call's transcript at ``<app>/calls/<id>/transcript``, in the
project selected in the app. The app's address is only known for Roark's public
API. For any other ``base_url``, set ``app_url`` explicitly or no link is printed.
"""

from __future__ import annotations

from urllib.parse import quote

from roark_device.signaling import DEFAULT_BASE_URL

PUBLIC_APP_URL = "https://platform.roark.ai"


def app_url_for(base_url: str, override: str | None = None) -> str | None:
    """The Roark app that goes with this API, or None when it cannot be known."""
    if override:
        return override.rstrip("/")
    if base_url.rstrip("/") == DEFAULT_BASE_URL:
        return PUBLIC_APP_URL
    return None


def conversation_url(app_url: str | None, conversation_id: str | None) -> str | None:
    """The transcript of a conversation in the app, or None without an app or an id."""
    if not app_url or not conversation_id:
        return None
    return f"{app_url.rstrip('/')}/calls/{quote(conversation_id, safe='')}/transcript"
