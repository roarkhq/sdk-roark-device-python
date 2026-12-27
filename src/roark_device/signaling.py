"""Start a call with a Roark-hosted agent on the device channel: mint, then five signalling calls.

The hosted agent is the WebRTC offerer and this device answers it, the same as a
browser running Roark's web SDK. The difference is the channel: the conversation is
minted with ``channel: "device"``, so its client token is bound to no origin and the
device sends no ``Origin`` header.

0. ``POST /v1/agent/{agentId}/conversations`` (API key) mints a single-use client token.
1. ``POST /v1/web/voice/sessions`` spends the client token and returns the session,
   a session token and the relay (ICE) servers.
2. ``POST .../connect`` starts the hosted agent and is held open until the agent has
   the answer, so it runs alongside the next two steps.
3. ``GET ...`` is polled for the agent's offer.
4. pipecat's ``SmallWebRTCConnection`` (natively the answering side) answers it, and
   the answer goes to ``POST .../answer``.
5. ``POST .../end`` when the call is over, which also ends the agent's session and
   stops billing. Safe to repeat.

Steps 1 to 5 are a port of the reference client Roark's own simulated caller uses.
"""

from __future__ import annotations

import asyncio
import contextlib
import inspect
import logging
import math
import os
import re
import time
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol, cast

import aiohttp

from roark_device._version import USER_AGENT
from roark_device.errors import ConfigError, RoarkApiError, SessionJoinError, api_error_of

logger = logging.getLogger(__name__)

DEFAULT_BASE_URL = "https://api.roark.ai"

CLIENT_TOKEN_HEADER = "x-roark-client-token"
SESSION_TOKEN_HEADER = "x-roark-session-token"

# Without relay servers from the session, a public STUN server, so the device gathers
# a server-reflexive candidate the agent can reach.
DEFAULT_ICE_SERVERS: tuple[str, ...] = ("stun:stun.l.google.com:19302",)

# The agent's offer arrives within a few seconds of /connect; the API holds /connect
# for at most about 20s.
OFFER_WAIT_SECS = 25.0
# Each poll is a round trip to the API (0.2 to 0.5 s from a home connection), so the next
# one goes almost straight away: waiting longer only adds to the time the offer sits there.
OFFER_POLL_SECS = 0.05
# The offer poll asks the API to hold it until the offer is stored (a long-poll; the API
# caps the wait at 10 s). An API without it answers at once, and the loop above polls.
OFFER_LONG_POLL_MS = 8000
REQUEST_TIMEOUT_SECS = 30.0
# The answer goes to the agent only once the device has gathered its ICE candidates, and
# aioice waits up to 5 s for the STUN and TURN servers to reply. One relay that never
# answered held call starts 5 s. So the default answerer caps the wait by the relay's
# transport: a UDP allocation takes about 0.1 s from a home connection (1 s leaves room for
# a lost packet and its retransmission); TCP and TLS take 4 or 5 round trips, so 3 s.
# The trade: a relay slower than the cap is left out, and a device that can only reach the
# agent through it fails to connect instead of joining late (see RELAY_FALLBACK below).
# set_ice_gather_timeout() or ROARK_ICE_GATHER_TIMEOUT_SECS overrides both ("none":
# aioice's own 5 s).
DEFAULT_ICE_GATHER_TIMEOUT_SECS = 1.0
DEFAULT_ICE_GATHER_TIMEOUT_TCP_SECS = 3.0
ICE_GATHER_TIMEOUT_ENV = "ROARK_ICE_GATHER_TIMEOUT_SECS"

# The relay a call asks aiortc to use. aiortc takes only the first TURN URL it can use, and
# Roark passes its TURN provider's list through as it comes (UDP 3478 first today, then TCP and
# TLS). "udp" puts UDP first; "tls" puts TLS (turns:, port 443 first), then TCP, for a network
# that blocks UDP. RoarkDevice moves to "tls" after a call that could not connect without a
# relay candidate.
RELAY_UDP = "udp"
RELAY_TLS = "tls"

_UNSET: Any = object()
_gather_timeout_override: Any = _UNSET


def _gather_timeout(
    value: float | str | None, source: str = "the ICE gather timeout"
) -> float | None:
    if isinstance(value, str):
        text = value.strip().lower()
        if text == "none":
            return None
        try:
            value = float(text)
        except ValueError:
            raise ConfigError(
                f"{source} must be a number of seconds or none, not {text!r}"
            ) from None
    if value is not None and (not math.isfinite(value) or value <= 0):
        raise ConfigError(f"{source} must be more than 0 seconds, not {value!r}")
    return value


def set_ice_gather_timeout(secs: float | None) -> None:
    """How long the device waits for its STUN and TURN servers before it answers the agent,
    for every relay transport and the whole process (aiortc has no per-connection setting).
    None: aioice's own 5 s. Raise it on a network that reaches the agent only through a
    relay that is slow to answer. Raises ConfigError for 0 or less."""
    global _gather_timeout_override
    _gather_timeout_override = _gather_timeout(secs)


def ice_gather_timeout(tcp: bool = False) -> float | None:
    """The cap for a gather now: set_ice_gather_timeout(), else ROARK_ICE_GATHER_TIMEOUT_SECS
    (empty is unset), else the default for the relay's transport. Read at each gather."""
    if _gather_timeout_override is not _UNSET:
        return cast("float | None", _gather_timeout_override)
    env = os.environ.get(ICE_GATHER_TIMEOUT_ENV, "").strip()
    if env:
        return _gather_timeout(env, ICE_GATHER_TIMEOUT_ENV)
    return DEFAULT_ICE_GATHER_TIMEOUT_TCP_SECS if tcp else DEFAULT_ICE_GATHER_TIMEOUT_SECS


END_TIMEOUT_SECS = 5.0

# Ending tasks still running, held so they finish even when the caller stopped waiting.
_ENDING: set[asyncio.Task[None]] = set()


class Answerer(Protocol):
    """The answering side of the WebRTC connection. pipecat's SmallWebRTCConnection is one."""

    async def initialize(self, sdp: str, type: str) -> None: ...

    def get_answer(self) -> dict[str, Any] | None: ...

    async def disconnect(self) -> None: ...


ConnectionFactory = Callable[[list[Any]], Answerer]


@dataclass(frozen=True)
class IceServerConfig:
    """One relay or STUN server, as the session supplies it."""

    urls: str | list[str]
    username: str | None = None
    credential: str | None = None


def ice_servers_of(raw: Any) -> list[IceServerConfig]:
    """The session's ICE servers. Entries are ``{urls, username?, credential?}`` or a bare URL."""
    servers: list[IceServerConfig] = []
    for entry in raw or []:
        if isinstance(entry, str) and entry:
            servers.append(IceServerConfig(urls=entry))
        elif isinstance(entry, dict) and entry.get("urls"):
            servers.append(
                IceServerConfig(
                    urls=entry["urls"],
                    username=entry.get("username"),
                    credential=entry.get("credential"),
                )
            )
    return servers or [IceServerConfig(urls=url) for url in DEFAULT_ICE_SERVERS]


_CAP_STATE: dict[str, Any] = {}


def cap_ice_gather() -> bool:
    """Make aioice's candidate gathering wait at most ``ice_gather_timeout()`` for the relay's
    transport, rather than its built-in 5 s. Safe to repeat; whether the cap is on.

    It applies to the whole process, because aiortc gives no way to set it per connection. A
    gather that asks for its own timeout keeps it. It is fail-safe: an aioice without the
    method or its ``timeout`` parameter is left alone (aioice's 5 s), with one warning.
    """
    if _CAP_STATE.get("capped"):
        return True
    if _CAP_STATE.get("refused"):
        return False
    try:
        from aioice import ice

        original = ice.Connection.get_component_candidates
        if "timeout" not in inspect.signature(original).parameters:
            raise TypeError("get_component_candidates has no timeout parameter")
    except Exception as e:
        _CAP_STATE["refused"] = True
        logger.warning(
            "Not capping the ICE gather (%s: %s): a relay that does not answer can hold a call "
            "start up to aioice's 5 s",
            type(e).__name__,
            e,
        )
        return False

    # aioice's own signature, timeout included.
    async def capped(
        self: Any,
        component: int,
        addresses: list[str],
        timeout: float | None = None,  # noqa: ASYNC109
    ) -> Any:
        if timeout is None:
            tcp = getattr(self, "turn_transport", "udp") == "tcp" or bool(
                getattr(self, "turn_ssl", False)
            )
            timeout = ice_gather_timeout(tcp=tcp)
        if timeout is None:
            return await original(self, component, addresses)
        return await original(self, component, addresses, timeout=timeout)  # type: ignore[arg-type]

    ice.Connection.get_component_candidates = capped  # type: ignore[method-assign]
    _CAP_STATE.update(capped=True, original=original)
    return True


def _uncap_ice_gather() -> None:
    """Undo cap_ice_gather (for tests)."""
    original = _CAP_STATE.pop("original", None)
    if original is not None:
        from aioice import ice

        ice.Connection.get_component_candidates = original  # type: ignore[method-assign]
    _CAP_STATE.clear()


def _urls(server: IceServerConfig) -> list[str]:
    return [server.urls] if isinstance(server.urls, str) else list(server.urls)


def _has_relay(ice_servers: list[IceServerConfig]) -> bool:
    return any(url.startswith(("turn:", "turns:")) for s in ice_servers for url in _urls(s))


def _relay_rank(url: str, relay: str) -> int:
    tls = url.startswith("turns:")
    tcp = "transport=tcp" in url
    if relay == RELAY_TLS:
        if tls:
            return 0 if ":443" in url else 1
        return 2 if tcp else 3
    return 0 if not (tls or tcp) else (1 if not tls else 2)


def order_ice_servers(
    ice_servers: list[IceServerConfig], relay: str = RELAY_UDP
) -> list[IceServerConfig]:
    """The servers with the wanted relay's URL first, as aiortc uses only the first TURN URL it
    can. STUN servers keep their order; each TURN URL keeps its credentials."""
    if relay not in (RELAY_UDP, RELAY_TLS):
        raise ConfigError(f"relay must be {RELAY_UDP!r} or {RELAY_TLS!r}, not {relay!r}")
    others: list[IceServerConfig] = []
    turns: list[tuple[int, int, IceServerConfig]] = []
    for server in ice_servers:
        relay_urls = [u for u in _urls(server) if u.startswith(("turn:", "turns:"))]
        if not relay_urls:
            others.append(server)
            continue
        rest = [u for u in _urls(server) if u not in relay_urls]
        if rest:
            others.append(
                IceServerConfig(urls=rest, username=server.username, credential=server.credential)
            )
        for url in relay_urls:
            entry = IceServerConfig(
                urls=url, username=server.username, credential=server.credential
            )
            turns.append((_relay_rank(url, relay), len(turns), entry))
    return others + [entry for _, _, entry in sorted(turns, key=lambda t: (t[0], t[1]))]


def pipecat_connection(ice_servers: list[IceServerConfig]) -> Answerer:
    """The default answerer: pipecat's SmallWebRTCConnection (aiortc underneath), with the
    ICE gather capped. ``start_device_session`` hands it the servers in relay order."""
    from pipecat.transports.smallwebrtc.connection import IceServer, SmallWebRTCConnection

    cap_ice_gather()
    connection: Answerer = SmallWebRTCConnection(
        ice_servers=[
            IceServer(urls=s.urls, username=s.username, credential=s.credential)
            for s in ice_servers
        ]
    )
    return connection


@dataclass(frozen=True)
class DeviceConversation:
    """A minted device conversation: its id and the single-use token that joins it."""

    id: str
    client_token: str
    client_token_expires_at: str | None


@dataclass
class DeviceSession:
    """A joined call: the answering connection, the session's id, and how to end it."""

    connection: Any
    session_id: str
    ice_servers: list[IceServerConfig]
    status: Callable[[], Awaitable[str | None]]
    end: Callable[[], Awaitable[None]]
    # The minted conversation's id: its call id in the Roark app once recorded.
    conversation_id: str | None = None
    # Whether the answer offered a relay candidate (None: the session had no relay servers).
    relayed: bool | None = None


# A strict (Zod) API's error for a top-level key it does not know. A path before it ("tools.0:")
# means a key inside a value, which is a real refusal.
_UNRECOGNIZED_KEYS = re.compile(r"^\s*unrecognized keys?(?:\(s\))? in object:\s*(.+?)\s*$", re.I)
# The same error as a bare detail string, and nothing else: "<field>: unrecognized [key]".
_UNRECOGNIZED_DETAIL = re.compile(r"^\s*([A-Za-z_]\w*)\s*:\s*unrecognized(?: key)?\s*$", re.I)
_QUOTED = re.compile(r"'([^']+)'|\"([^\"]+)\"|`([^`]+)`")


def _top_level_texts(error: RoarkApiError) -> list[str]:
    """The messages of a refusal that speak about the body as a whole.

    That is the error's message, the body's ``message``, and its ``details`` when they are
    a list of strings or of issues with an empty ``path``. (``api_error_of`` has already
    unwrapped an ``{"error": {...}}`` body.)
    Nothing else is read: text under any other key (Zod's ``fieldErrors``, ``format()``
    trees, ``{"tools.0": ...}``) is about a value inside the body, never an unknown key.
    """
    texts = [error.message]
    body = error.body
    if not isinstance(body, dict):
        return texts
    if isinstance(body.get("message"), str):
        texts.append(body["message"])
    details = body.get("details")
    for item in details if isinstance(details, list) else []:
        if isinstance(item, str):
            texts.append(item)
        elif (
            isinstance(item, dict) and not item.get("path") and isinstance(item.get("message"), str)
        ):
            texts.append(item["message"])
    return texts


def _listed_keys(listing: str) -> set[str]:
    """The keys of "'a', 'b'" (quoted, as Zod writes them), or of "a, b" when none is quoted."""
    quoted = {next(g for g in m.groups() if g) for m in _QUOTED.finditer(listing)}
    if quoted:
        return quoted
    return {k.strip() for k in listing.split(",") if re.fullmatch(r"\s*[A-Za-z_]\w*\s*", k)}


def _unrecognized_fields(error: RoarkApiError) -> set[str]:
    """The top-level body keys a 400 says the API does not know (an API from before them).

    Only unknown-key errors about the body itself count: any other 400 that mentions a
    field (an invalid value, a key inside a value) is a real refusal, and nothing is dropped.
    """
    if error.status != 400:
        return set()
    names: set[str] = set()
    for text in _top_level_texts(error):
        listed = _UNRECOGNIZED_KEYS.match(text)
        if listed:
            names |= _listed_keys(listed.group(1))
            continue
        detail = _UNRECOGNIZED_DETAIL.match(text)
        if detail:
            names.add(detail.group(1))
    return names


def _refuses_fields(error: RoarkApiError, fields: list[str]) -> bool:
    """Whether a refusal is a 400 saying the API does not know one of ``fields``."""
    unknown = _unrecognized_fields(error)
    return any(f in unknown for f in fields)


def _headers(extra: dict[str, str] | None = None) -> dict[str, str]:
    headers = {"User-Agent": USER_AGENT}
    if extra:
        headers.update(extra)
    return headers


async def _json(resp: aiohttp.ClientResponse) -> Any:
    try:
        return await resp.json(content_type=None)
    except (ValueError, aiohttp.ContentTypeError):
        return await resp.text()


def _data(body: Any, step: str) -> dict[str, Any]:
    """The customer API's envelope: ``{"data": ...}``."""
    data = body.get("data") if isinstance(body, dict) else None
    if not isinstance(data, dict):
        raise RoarkApiError(f"unexpected response body: {str(body)[:300]}", status=200, step=step)
    return data


async def _request(
    http: aiohttp.ClientSession,
    method: str,
    url: str,
    *,
    step: str,
    ok: tuple[int, ...],
    headers: dict[str, str],
    json: Any = None,
    params: dict[str, str] | None = None,
) -> Any:
    """One API call; a refusal or a network failure becomes a RoarkApiError."""
    try:
        async with http.request(
            method, url, headers=_headers(headers), json=json, params=params
        ) as resp:
            body = await _json(resp)
            if resp.status not in ok:
                raise api_error_of(
                    resp.status, body, step=step, retry_after=resp.headers.get("Retry-After")
                )
            return body
    except (aiohttp.ClientError, TimeoutError) as e:
        raise RoarkApiError(f"{type(e).__name__}: {e}", step=step) from e


# Mint-body fields older customer APIs refuse; a 400 naming one is retried without them.
LOCAL_TIME_FIELDS = ("timezone", "utcOffsetMinutes")
# Session tools and context (sent at mint and again at connect, where they replace the mint's).
SESSION_FIELDS = ("tools", "context")
# On the open: false says no connect is expected soon (a session opened ahead of the wake
# word), so Roark does not reserve an agent VM for it. Absent means true.
OPEN_FIELDS = ("prewarm",)
# The most context a call takes, in bytes of UTF-8.
MAX_CONTEXT_BYTES = 8192


def fit_context(text: str) -> str:
    """``text`` trimmed, then cut to ``MAX_CONTEXT_BYTES`` of UTF-8 on a character boundary
    (as Roark measures it: it trims first).

    Whitespace only gives "": at connect that clears the context sent at mint, as an
    empty string does (Roark trims too, so the two mean the same there).
    """
    # A lone surrogate is no UTF-8: it becomes "?" rather than failing the call.
    text = text.strip().encode("utf-8", errors="replace").decode("utf-8")
    data = text.encode("utf-8")
    if len(data) <= MAX_CONTEXT_BYTES:
        return text
    logger.warning(
        "The call context is %d bytes; Roark takes %d, so the end is cut off",
        len(data),
        MAX_CONTEXT_BYTES,
    )
    return data[:MAX_CONTEXT_BYTES].decode("utf-8", errors="ignore")


def session_fields(tools: list[dict[str, Any]] | None, context: str | None) -> dict[str, Any]:
    fields: dict[str, Any] = {}
    if tools is not None:
        fields["tools"] = tools
    if context is not None:
        fields["context"] = fit_context(context)
    return fields


def new_http_client() -> aiohttp.ClientSession:
    """A client for the Roark API, as the mint and the session use it."""
    return aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=REQUEST_TIMEOUT_SECS))


async def mint_device_conversation(
    base_url: str,
    api_key: str,
    agent_id: str,
    *,
    client_token_ttl_seconds: int | None = None,
    timezone: str | None = None,
    utc_offset_minutes: int | None = None,
    tools: list[dict[str, Any]] | None = None,
    context: str | None = None,
    http: aiohttp.ClientSession | None = None,
) -> DeviceConversation:
    """Mint a device conversation with the agent. Raises RoarkApiError.

    ``timezone`` (IANA) and ``utc_offset_minutes`` tell the agent the device's local
    time. ``tools`` (``Tool.session_entry()`` dicts) are the device's tools for this
    call, used when the agent takes its device tools from the device; ``context`` is
    text for the agent's prompt (at most ``MAX_CONTEXT_BYTES``). An API from before
    any of these refuses the ones it does not know with a 400 naming them; they are
    then left out and the mint is sent again.
    """
    body: dict[str, Any] = {"modality": "voice", "channel": "device"}
    if client_token_ttl_seconds is not None:
        body["clientTokenTtlSeconds"] = client_token_ttl_seconds
    if timezone is not None:
        body["timezone"] = timezone
    if utc_offset_minutes is not None:
        body["utcOffsetMinutes"] = utc_offset_minutes
    body.update(session_fields(tools, context))
    own = http is None
    client = http or new_http_client()
    url = f"{base_url.rstrip('/')}/v1/agent/{agent_id}/conversations"
    headers = {"Authorization": f"Bearer {api_key}"}
    try:
        created = await _post_dropping_unknown(
            client, url, "mint", (200, 201), headers, body, (*LOCAL_TIME_FIELDS, *SESSION_FIELDS)
        )
    finally:
        if own:
            await client.close()
    data = _data(created, "mint")
    device = data.get("device")
    if not isinstance(device, dict) or not device.get("clientToken"):
        raise RoarkApiError(
            f"the conversation carries no device token: {str(data)[:300]}", status=201, step="mint"
        )
    return DeviceConversation(
        id=str(data.get("id", "")),
        client_token=str(device["clientToken"]),
        client_token_expires_at=device.get("clientTokenExpiresAt"),
    )


async def _post_dropping_unknown(
    client: aiohttp.ClientSession,
    url: str,
    step: str,
    ok: tuple[int, ...],
    headers: dict[str, str],
    body: dict[str, Any],
    optional: Sequence[str],
) -> Any:
    """POST ``body``; while the API refuses optional fields it does not know (a 400 naming
    them), leave those out and send it again. Each field is dropped at most once."""
    while True:
        try:
            return await _request(client, "POST", url, step=step, ok=ok, headers=headers, json=body)
        except RoarkApiError as e:
            sent = [f for f in optional if f in body]
            refused = [f for f in sent if _refuses_fields(e, [f])]
            if not refused:
                raise
            if any(f in LOCAL_TIME_FIELDS for f in refused):
                # The zone and the offset came in together: an API without one has neither.
                refused += [f for f in sent if f in LOCAL_TIME_FIELDS and f not in refused]
            # Tools left out leave the agent without them: worth more than an info line.
            logger.log(
                logging.WARNING if "tools" in refused else logging.INFO,
                "Roark's API does not take %s yet; sending %s without %s",
                " or ".join(refused),
                step,
                "them" if len(refused) > 1 else "it",
            )
            body = {k: v for k, v in body.items() if k not in refused}
            if not body:
                # Everything optional was refused: send the request as it was before them.
                return await _request(client, "POST", url, step=step, ok=ok, headers=headers)
            optional = [f for f in optional if f not in refused]


def session_clock() -> float:
    """Seconds for a session token's age. They keep counting through a suspend
    (CLOCK_BOOTTIME on Linux), as the token's hour does; monotonic where that is missing."""
    boottime = getattr(time, "CLOCK_BOOTTIME", None)
    if boottime is not None:
        return time.clock_gettime(boottime)
    return time.monotonic()


@dataclass
class OpenedSession:
    """A session opened but not started (``open_device_session``): the agent is not running.

    It can wait for up to its session token's life (an hour) before ``start_device_session``,
    which is how a device has a session ready before the wake word. ``end()`` ends it unused.
    """

    session_id: str
    session_token: str
    ice_servers: list[Any]
    http: aiohttp.ClientSession
    base_url: str
    # When the open was sent (session_clock): the session token's hour runs from there.
    opened_at: float = field(default_factory=session_clock)
    conversation_id: str | None = None
    _ended: bool = False

    @property
    def path(self) -> str:
        return f"{self.base_url}/v1/web/voice/sessions/{self.session_id}"

    @property
    def auth(self) -> dict[str, str]:
        return {SESSION_TOKEN_HEADER: self.session_token}

    @property
    def age_secs(self) -> float:
        return session_clock() - self.opened_at

    async def end(self) -> None:
        """Safe to repeat: ends the session, and the agent's session with it, once."""
        if self._ended:
            return
        self._ended = True
        # The request and the client's close run together in a retained task, so a
        # cancellation here cannot close the client under a request still ending the agent.
        task = asyncio.create_task(
            _end_and_close(self.http, f"{self.path}/end", self.auth, self.session_id)
        )
        _ENDING.add(task)
        task.add_done_callback(_ENDING.discard)
        try:
            await asyncio.wait_for(asyncio.shield(task), END_TIMEOUT_SECS)
        except Exception as e:
            logger.warning(
                "Ending Roark session %s failed: %s: %s", self.session_id, type(e).__name__, e
            )


async def open_device_session(
    base_url: str,
    client_token: str,
    *,
    http: aiohttp.ClientSession | None = None,
    prewarm: bool | None = None,
) -> OpenedSession:
    """Spend the client token on a session (step 1). The agent does not start yet.

    ``http``: a client to use; the session takes it over and closes it when it ends, or
    when opening fails. ``prewarm=False``: no connect is expected within a minute or so
    (a session opened ahead of the wake word), so Roark reserves no agent VM for it; an
    API without the field opens it as before. Raises RoarkApiError.
    """
    base = base_url.rstrip("/")
    http = http or new_http_client()
    url = f"{base}/v1/web/voice/sessions"
    headers = {CLIENT_TOKEN_HEADER: client_token}
    sent = session_clock()  # the token's hour starts at the request, not the response
    try:
        if prewarm is None:
            body = await _request(http, "POST", url, step="open", ok=(201, 200), headers=headers)
        else:
            body = await _post_dropping_unknown(
                http, url, "open", (201, 200), headers, {"prewarm": prewarm}, OPEN_FIELDS
            )
        opened = _data(body, "open")
        session = OpenedSession(
            session_id=str(opened["sessionId"]),
            session_token=str(opened["sessionToken"]),
            ice_servers=ice_servers_of(opened.get("iceServers")),
            http=http,
            base_url=base,
            opened_at=sent,
        )
    except BaseException:
        if not http.closed:
            await http.close()
        raise
    logger.info(
        "Roark session %s opened (%d ICE servers)", session.session_id, len(session.ice_servers)
    )
    return session


async def start_device_session(
    opened: OpenedSession,
    *,
    connection_factory: ConnectionFactory | None = None,
    offer_wait_secs: float = OFFER_WAIT_SECS,
    offer_poll_secs: float = OFFER_POLL_SECS,
    tools: list[dict[str, Any]] | None = None,
    context: str | None = None,
    relay: str = RELAY_UDP,
) -> DeviceSession:
    """Start the hosted agent on an opened session and answer its offer (steps 2 to 4).

    ``tools`` and ``context``, when given, go with the connect and replace the ones sent
    at mint (a fresh home snapshot at wake, say). Raises RoarkApiError when the API
    refuses a step, SessionJoinError when the call could not be set up. Either way, the
    session has been ended. ``relay``: which relay the default answerer puts first
    (``RELAY_UDP`` or ``RELAY_TLS``); a ``connection_factory`` gets the servers as they came.
    """
    if connection_factory is None:
        make_connection: ConnectionFactory = pipecat_connection
        servers = order_ice_servers(opened.ice_servers, relay)
    else:
        make_connection, servers = connection_factory, opened.ice_servers
    http, path, auth, session_id = opened.http, opened.path, opened.auth, opened.session_id

    async def status() -> str | None:
        """The session's status (for example SIGNALING, CONNECTED, ENDED, FAILED)."""
        if opened._ended or http.closed:
            return "ENDED"
        body = await _request(http, "GET", path, step="poll", ok=(200,), headers=auth)
        value = _data(body, "poll").get("status")
        return value if isinstance(value, str) else None

    connect_body = session_fields(tools, context)

    async def connect() -> None:
        if not connect_body:
            await _request(http, "POST", f"{path}/connect", step="connect", ok=(200,), headers=auth)
            return
        await _post_dropping_unknown(
            http, f"{path}/connect", "connect", (200,), auth, connect_body, SESSION_FIELDS
        )

    connecting = asyncio.create_task(connect())
    connection: Answerer | None = None
    try:
        offer = await _wait_for_offer(
            http, path, auth, connecting, wait_secs=offer_wait_secs, poll_secs=offer_poll_secs
        )
        connection = make_connection(servers)
        await connection.initialize(sdp=offer["sdp"], type=offer.get("type", "offer"))
        answer = connection.get_answer()
        if not answer:
            raise SessionJoinError("the WebRTC connection produced no answer to the agent's offer")
        relayed = (" typ relay" in answer["sdp"]) if _has_relay(opened.ice_servers) else None
        if relayed is False:
            logger.warning(
                "Roark session %s: answering without a relay candidate (the TURN server did not "
                "answer in time); the call needs a direct path",
                session_id,
            )
        await _request(
            http,
            "POST",
            f"{path}/answer",
            step="answer",
            ok=(200,),
            headers=auth,
            json={"sdp": answer["sdp"], "type": answer["type"]},
        )
        # /connect returns once the agent has the answer; its failure means no call.
        await asyncio.wait_for(connecting, timeout=REQUEST_TIMEOUT_SECS)
    except BaseException:
        await _settle(connecting)
        if connection is not None:
            with contextlib.suppress(Exception):
                await connection.disconnect()
        await opened.end()
        raise
    logger.info("Roark session %s answered", session_id)
    return DeviceSession(
        connection=connection,
        session_id=session_id,
        ice_servers=opened.ice_servers,
        status=status,
        end=opened.end,
        relayed=relayed,
    )


async def join_device_session(
    base_url: str,
    client_token: str,
    *,
    connection_factory: ConnectionFactory | None = None,
    offer_wait_secs: float = OFFER_WAIT_SECS,
    offer_poll_secs: float = OFFER_POLL_SECS,
    tools: list[dict[str, Any]] | None = None,
    context: str | None = None,
    http: aiohttp.ClientSession | None = None,
    relay: str = RELAY_UDP,
) -> DeviceSession:
    """Open the session, start the hosted agent, answer its offer.

    ``open_device_session`` then ``start_device_session``. ``http``: a client to use (the
    one the mint used, so the session's requests reuse its connection instead of a new TLS
    handshake); the session takes it over and closes it when it ends, or when the join
    fails. ``tools`` and ``context``, when given, go with the connect and replace the ones
    sent at mint. Raises RoarkApiError when the API refuses a step, SessionJoinError when
    the call could not be set up. Either way, a session that was opened has been ended.
    """
    opened = await open_device_session(base_url, client_token, http=http)
    return await start_device_session(
        opened,
        connection_factory=connection_factory,
        offer_wait_secs=offer_wait_secs,
        offer_poll_secs=offer_poll_secs,
        tools=tools,
        context=context,
        relay=relay,
    )


async def _end_and_close(
    http: aiohttp.ClientSession, url: str, auth: dict[str, str], session_id: str
) -> None:
    """End the session, then close the client that ended it."""
    try:
        async with http.post(url, headers=_headers(auth)) as resp:
            if resp.status != 200:
                text = await resp.text()
                logger.warning(
                    "Ending Roark session %s returned HTTP %s: %s",
                    session_id,
                    resp.status,
                    text[:300],
                )
    except Exception as e:
        logger.warning("Ending Roark session %s failed: %s: %s", session_id, type(e).__name__, e)
    finally:
        if not http.closed:
            await http.close()


async def _settle(task: asyncio.Task[None]) -> None:
    """Cancel the task if it is still running and retrieve its outcome."""
    if not task.done():
        task.cancel()
    with contextlib.suppress(BaseException):
        await task


def _raise_if_failed(connecting: asyncio.Task[None]) -> None:
    if connecting.done() and not connecting.cancelled():
        failure = connecting.exception()
        if failure is not None:
            raise failure


async def _wait_for_offer(
    http: aiohttp.ClientSession,
    path: str,
    auth: dict[str, str],
    connecting: asyncio.Task[None],
    *,
    wait_secs: float,
    poll_secs: float,
) -> dict[str, Any]:
    """Poll the session for the agent's offer, as the browser does.

    A refused /connect ends the wait at once, even while a long-poll is held; no poll asks
    to be held past the deadline."""
    deadline = time.monotonic() + wait_secs
    while True:
        _raise_if_failed(connecting)
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            break
        wait_ms = max(0, min(OFFER_LONG_POLL_MS, int(remaining * 1000)))
        poll = asyncio.create_task(
            _request(
                http,
                "GET",
                path,
                step="poll",
                ok=(200,),
                headers=auth,
                params={"waitMs": str(wait_ms)},
            )
        )
        try:
            while not poll.done():
                waiting: set[asyncio.Task[Any]] = {poll}
                if not connecting.done():
                    waiting.add(connecting)
                await asyncio.wait(waiting, return_when=asyncio.FIRST_COMPLETED)
                if not poll.done():
                    _raise_if_failed(connecting)  # /connect refused: no need to wait the poll out
        except BaseException:
            poll.cancel()
            with contextlib.suppress(BaseException):
                await poll
            raise
        data = _data(poll.result(), "poll")
        if data.get("status") in ("ENDED", "FAILED"):
            raise SessionJoinError(
                f"the session {str(data.get('status')).lower()} before the agent offered"
            )
        offer = data.get("offer")
        if isinstance(offer, dict) and offer.get("sdp"):
            return offer
        await asyncio.sleep(poll_secs)
    raise SessionJoinError(f"no offer from the agent within {wait_secs:.0f}s")
