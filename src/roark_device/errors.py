"""What can go wrong starting a call, and whether trying again can help.

Roark's API answers a refusal with ``{"type", "code", "message", "param"?}``. The
``code`` decides what the device does next, not the message text and not only the
HTTP status. A refusal that trying again cannot fix (the feature is off, the key is
wrong, the account is out of credit) is never retried. Retrying it only spends the
caller's rate limit and hides the reason.
"""

from __future__ import annotations

from typing import Any

# Codes that trying again cannot fix. The person has to change something first.
NON_RETRYABLE_CODES: frozenset[str] = frozenset(
    {
        # Device sessions are off for the project (the API sends 403 `forbidden`;
        # `NOT_ENABLED` is the refusal's name, accepted too should it ever be sent).
        "NOT_ENABLED",
        "DEVICE_NOT_ENABLED",
        "forbidden",
        "insufficient_permissions",
        "account_restricted",
        "organization_disabled",
        # The key.
        "unauthorized",
        "invalid_token",
        "expired_token",
        "invalid_credentials",
        "credential_required",
        # Billing: add credit, or raise the spend cap.
        "insufficient_credits",
        "spend_cap_reached",
        "plan_limit_reached",
        "plan_feature_unavailable",
        "payment_method_required",
        "credit_grace_expired",
        "invoiced_account",
        # The request itself, or the agent.
        "invalid_parameter",
        "missing_required_field",
        "invalid_format",
        "resource_not_found",
        "resource_in_use",
    }
)

# Codes that say "not now": wait and try again.
RETRYABLE_CODES: frozenset[str] = frozenset(
    {
        "quota_exceeded",  # too many open device sessions; one will end
        "too_many_requests",  # too many starts this minute
        "internal_error",
        "service_unavailable",
        "dependency_failure",
        "agent_session_failed",
    }
)

# After the mint, these are about the single-use client token or the session it opened
# (spent, lapsed, already answered, already over), not the key or the agent, so a new
# mint and a new session can succeed.
SESSION_RETRYABLE_CODES: frozenset[str] = frozenset(
    {
        "unauthorized",
        "invalid_token",
        "expired_token",
        "resource_not_found",
        "resource_in_use",
        "session_ended",
    }
)

# Refusals about money. The run loop stays up for these (the person can top up
# without touching the device); configuration refusals stop it instead.
BILLING_CODES: frozenset[str] = frozenset(
    {
        "insufficient_credits",
        "spend_cap_reached",
        "plan_limit_reached",
        "plan_feature_unavailable",
        "payment_method_required",
        "credit_grace_expired",
        "invoiced_account",
    }
)


class RoarkDeviceError(Exception):
    """Base class for every error this package raises."""


class ConfigError(RoarkDeviceError):
    """The device is not configured well enough to run."""


class WakeWordError(ConfigError, FileNotFoundError):
    """No such wake word, or its model is missing. Still a FileNotFoundError, as before."""


class AudioDeviceError(ConfigError):
    """The microphone or speaker cannot be found or opened."""


class RoarkApiError(RoarkDeviceError):
    """Roark's API refused or failed a request.

    ``retryable`` says whether the same request could succeed later without anyone
    changing anything. It is decided by ``code`` when the API sent one, else by
    ``status``.
    """

    def __init__(
        self,
        message: str,
        *,
        status: int | None = None,
        code: str | None = None,
        retry_after: float | None = None,
        step: str | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.status = status
        self.code = code
        self.retry_after = retry_after
        self.step = step
        # The response body as received, when there was one.
        self.body: Any = None

    @property
    def retryable(self) -> bool:
        if self.step not in (None, "mint") and self.code in SESSION_RETRYABLE_CODES:
            # A short-lived token or session went bad between steps; a fresh mint fixes it.
            return True
        return is_retryable(self.status, self.code)

    @property
    def billing(self) -> bool:
        return self.code in BILLING_CODES

    def __str__(self) -> str:
        where = f"{self.step}: " if self.step else ""
        status = f"HTTP {self.status}" if self.status is not None else "no response"
        code = f" {self.code}" if self.code else ""
        return f"{where}{status}{code}: {self.message}"


class SessionJoinError(RoarkDeviceError):
    """The session opened but the call could not be set up (no offer, no answer, timeout).

    Always retryable: nothing about it says the next attempt will fail the same way.
    """

    retryable = True
    billing = False


def is_retryable(status: int | None, code: str | None) -> bool:
    """Whether a refusal with this status and code may succeed if tried again later."""
    if code in NON_RETRYABLE_CODES:
        return False
    if code in RETRYABLE_CODES:
        return True
    if status is None:
        return True  # no response at all: the network, a timeout
    if status in (408, 425, 429) or status >= 500:
        return True
    return False


def api_error_of(
    status: int, body: Any, *, step: str, retry_after: str | None = None
) -> RoarkApiError:
    """The error a non-success response describes."""
    code: str | None = None
    message = f"unexpected response: {str(body)[:300]}"
    if isinstance(body, dict):
        raw_code = body.get("code")
        if isinstance(raw_code, str) and raw_code:
            code = raw_code
        raw_message = body.get("message")
        if isinstance(raw_message, str) and raw_message:
            message = raw_message
        # Some routes wrap the error: {"error": {...}}.
        nested = body.get("error")
        if code is None and isinstance(nested, dict):
            return api_error_of(status, nested, step=step, retry_after=retry_after)
    elif isinstance(body, str) and body:
        message = body[:300]
    error = RoarkApiError(
        message, status=status, code=code, retry_after=_seconds(retry_after), step=step
    )
    error.body = body
    return error


def _seconds(value: str | None) -> float | None:
    if not value:
        return None
    try:
        seconds = float(value)
    except ValueError:
        return None
    return seconds if seconds >= 0 else None


# What the person can do about a refusal, by code. Shown after the API's own message.
_HINTS: dict[str, str] = {
    "forbidden": "Device sessions may not be enabled for this project yet; "
    "ask Roark to turn them on.",
    "NOT_ENABLED": "Device sessions are not enabled for this project yet; "
    "ask Roark to turn them on.",
    "DEVICE_NOT_ENABLED": "Device sessions are not enabled for this project yet; "
    "ask Roark to turn them on.",
    "unauthorized": "Check ROARK_API_KEY: the key is missing, mistyped or revoked.",
    "invalid_token": "Check ROARK_API_KEY: the key is missing, mistyped or revoked.",
    "expired_token": "The API key has expired; create a new one in Roark.",
    "insufficient_permissions": 'Give the API key the "Start conversations" permission.',
    "resource_not_found": "Check ROARK_AGENT_ID: the key's project has no hosted agent "
    "with that id.",
    "resource_in_use": "The agent has no live version that takes calls; publish it in Roark.",
    "insufficient_credits": "The account is out of credit; add credit in Roark's billing settings.",
    "spend_cap_reached": "The account has reached its spend cap; raise it in Roark's billing "
    "settings.",
    "quota_exceeded": "Too many device sessions are open for this project or key; end one, "
    "or wait for it to time out.",
    "too_many_requests": "Too many calls were started this minute; wait a little.",
}


def describe(error: BaseException) -> str:
    """One line a person can act on, for a failure to start a call."""
    if isinstance(error, RoarkApiError):
        if error.status is None:
            return f"Could not reach Roark ({error.step or 'request'}): {error.message}"
        status = f"HTTP {error.status}" + (f" {error.code}" if error.code else "")
        line = f"Roark refused the call ({status}): {error.message.rstrip('.')}."
        hint = _HINTS.get(error.code or "")
        if hint and (error.step in (None, "mint") or not error.retryable):
            line = f"{line} {hint}"
        return line
    if isinstance(error, SessionJoinError):
        return f"Could not set up the call: {error}"
    return f"{type(error).__name__}: {error}"


def is_config_refusal(error: BaseException) -> bool:
    """A refusal only a configuration change fixes (not billing, not transient)."""
    return isinstance(error, RoarkApiError) and not error.retryable and not error.billing
