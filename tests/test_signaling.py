from __future__ import annotations

import asyncio
import logging
import time

import pytest
from fakes import ANSWER_SDP, OFFER_SDP, FakeConnection
from handshake import AGENT, API_KEY, CLIENT_TOKEN, SESSION, SESSION_TOKEN

from roark_device.errors import ConfigError, RoarkApiError, SessionJoinError
from roark_device.signaling import (
    RELAY_TLS,
    IceServerConfig,
    ice_servers_of,
    join_device_session,
    mint_device_conversation,
    order_ice_servers,
)


def _factory(made: list[FakeConnection], cls: type[FakeConnection] = FakeConnection):
    def make(ice_servers):
        conn = cls(ice_servers)
        made.append(conn)
        return conn

    return make


async def test_mint_asks_for_a_device_voice_conversation(api):
    conversation = await mint_device_conversation(api.base_url, API_KEY, AGENT)
    assert conversation.id == SESSION
    assert conversation.client_token == CLIENT_TOKEN
    mint = api.first("mint")
    assert mint.body == {"modality": "voice", "channel": "device"}
    assert mint.headers["Authorization"] == f"Bearer {API_KEY}"
    assert "Origin" not in mint.headers
    assert mint.headers["User-Agent"].startswith("roark-device/")


async def test_mint_sends_the_token_ttl_when_given(api):
    await mint_device_conversation(api.base_url, API_KEY, AGENT, client_token_ttl_seconds=300)
    assert api.first("mint").body["clientTokenTtlSeconds"] == 300


@pytest.mark.parametrize(
    ("status", "code", "retryable", "billing"),
    [
        (403, "forbidden", False, False),  # device sessions not enabled
        (401, "unauthorized", False, False),
        (402, "insufficient_credits", False, True),
        (402, "spend_cap_reached", False, True),
        (429, "quota_exceeded", True, False),
        (429, "too_many_requests", True, False),
        (500, "internal_error", True, False),
    ],
)
async def test_mint_refusals_carry_their_code(api, status, code, retryable, billing):
    api.mint_responses = [(status, {"type": "x", "code": code, "message": f"refused: {code}"})]
    api.mint_headers = {"Retry-After": "7"}
    with pytest.raises(RoarkApiError) as caught:
        await mint_device_conversation(api.base_url, API_KEY, AGENT)
    error = caught.value
    assert (error.status, error.code, error.step) == (status, code, "mint")
    assert error.retryable is retryable
    assert error.billing is billing
    assert error.retry_after == 7.0
    assert code in str(error)


async def test_a_network_failure_is_retryable():
    with pytest.raises(RoarkApiError) as caught:
        # Nothing listens on port 9 of the loopback interface.
        await mint_device_conversation("http://127.0.0.1:9", API_KEY, AGENT)
    assert caught.value.status is None
    assert caught.value.retryable


async def test_the_five_call_handshake_in_order_with_no_origin(api):
    api.offer_after_polls = 2
    made: list[FakeConnection] = []
    session = await join_device_session(
        api.base_url, CLIENT_TOKEN, connection_factory=_factory(made), offer_poll_secs=0.01
    )

    steps = api.steps()
    assert steps[0] == "open"
    assert set(steps[1:]) == {"connect", "poll", "answer"}
    assert steps.count("poll") == 3  # two empty polls, then the offer
    assert steps.index("connect") < steps.index("answer")
    assert session.session_id == SESSION

    # The client token opens; the session token signs everything after.
    assert api.first("open").headers["x-roark-client-token"] == CLIENT_TOKEN
    for step in ("connect", "poll", "answer"):
        assert api.first(step).headers["x-roark-session-token"] == SESSION_TOKEN
    for call in api.calls:
        assert "Origin" not in call.headers, call.step

    # The agent's offer went into the connection, and its answer to the API.
    assert made[0].offer == {"sdp": OFFER_SDP, "type": "offer"}
    assert api.answer == {"sdp": ANSWER_SDP, "type": "answer"}

    # The relay servers from the session reached the connection.
    assert made[0].ice_servers == [
        IceServerConfig(
            urls=["turn:turn.example.com:3478?transport=udp"], username="u", credential="c"
        ),
        IceServerConfig(urls="stun:stun.example.com:3478"),
    ]

    assert await session.status() == "CONNECTED"

    await session.end()
    await session.end()  # safe to repeat
    assert api.ended == 1
    assert api.first("end").headers["x-roark-session-token"] == SESSION_TOKEN
    assert await session.status() == "ENDED"


async def test_open_refused_names_the_code_and_is_not_retryable(api):
    api.open_response = (
        403,
        {
            "type": "forbidden",
            "code": "forbidden",
            "message": "Device sessions are not enabled for this project.",
        },
    )
    with pytest.raises(RoarkApiError) as caught:
        await join_device_session(api.base_url, CLIENT_TOKEN, connection_factory=_factory([]))
    assert caught.value.status == 403
    assert caught.value.code == "forbidden"
    assert caught.value.step == "open"
    assert not caught.value.retryable
    assert api.steps() == ["open"]  # no session was opened, so there is nothing to end


async def test_no_offer_in_time_ends_the_session(api):
    api.never_offer = True
    with pytest.raises(SessionJoinError, match="no offer"):
        await join_device_session(
            api.base_url,
            CLIENT_TOKEN,
            connection_factory=_factory([]),
            offer_wait_secs=0.2,
            offer_poll_secs=0.01,
        )
    assert api.ended == 1


async def test_the_session_ending_before_the_offer_is_a_join_error(api):
    api.never_offer = True
    api.status_before_offer = "FAILED"
    with pytest.raises(SessionJoinError, match="failed before the agent offered"):
        await join_device_session(
            api.base_url, CLIENT_TOKEN, connection_factory=_factory([]), offer_poll_secs=0.01
        )
    assert api.ended == 1


async def test_the_agent_failing_to_start_ends_the_session(api):
    api.never_offer = True
    api.connect_response = (500, {"code": "agent_session_failed", "message": "could not start"})
    with pytest.raises(RoarkApiError) as caught:
        await join_device_session(
            api.base_url, CLIENT_TOKEN, connection_factory=_factory([]), offer_poll_secs=0.01
        )
    assert caught.value.code == "agent_session_failed"
    assert caught.value.step == "connect"
    assert caught.value.retryable
    assert api.ended == 1


async def test_a_connection_without_an_answer_disconnects_and_ends(api):
    api.offer_after_polls = 0

    class NoAnswer(FakeConnection):
        def get_answer(self):
            return None

    made: list[FakeConnection] = []
    with pytest.raises(SessionJoinError, match="no answer"):
        await join_device_session(
            api.base_url, CLIENT_TOKEN, connection_factory=_factory(made, NoAnswer)
        )
    assert made[0].disconnected
    assert api.ended == 1
    assert "answer" not in api.steps()


def test_ice_servers_default_to_public_stun():
    default = [IceServerConfig(urls="stun:stun.l.google.com:19302")]
    assert ice_servers_of(None) == default
    assert ice_servers_of([{"urls": ""}, 3]) == default


@pytest.mark.parametrize(
    ("step", "status", "code", "retryable"),
    [
        ("mint", 401, "unauthorized", False),  # the API key
        ("mint", 404, "resource_not_found", False),  # the agent
        ("mint", 409, "resource_in_use", False),  # the agent has no live version
        ("open", 401, "invalid_token", True),  # the single-use token lapsed: mint again
        ("poll", 404, "resource_not_found", True),
        ("answer", 409, "session_ended", True),
        ("open", 403, "forbidden", False),  # device sessions turned off since the mint
    ],
)
def test_retryable_depends_on_the_step(step, status, code, retryable):
    assert RoarkApiError("x", status=status, code=code, step=step).retryable is retryable


# --- waiting for the offer ---------------------------------------------------------------


def test_the_offer_poll_timings_are_pinned():
    import roark_device.signaling as sig

    assert sig.OFFER_POLL_SECS == 0.05
    assert sig.OFFER_LONG_POLL_MS == 8000


async def test_a_refused_connect_is_seen_while_a_long_poll_is_held(api):
    api.hold_polls = True
    api.never_offer = True
    api.connect_refusals = [(409, {"code": "conflict", "message": "already connected"})]
    started = time.monotonic()
    with pytest.raises(RoarkApiError) as e:
        await join_device_session(api.base_url, CLIENT_TOKEN, connection_factory=_factory([]))
    assert e.value.status == 409
    assert time.monotonic() - started < 1.5  # not the 8 s the poll is held
    assert api.ended == 1


async def test_no_poll_is_held_past_the_offer_deadline(api):
    api.hold_polls = True
    api.never_offer = True
    started = time.monotonic()
    with pytest.raises(SessionJoinError, match="no offer"):
        await join_device_session(
            api.base_url, CLIENT_TOKEN, connection_factory=_factory([]), offer_wait_secs=0.6
        )
    assert time.monotonic() - started < 1.5
    waits = [int(c.query["waitMs"]) for c in api.calls if c.step == "poll"]
    assert waits and all(w <= 600 for w in waits)


async def test_the_status_poll_during_a_call_is_not_held(api):
    session = await join_device_session(api.base_url, CLIENT_TOKEN, connection_factory=_factory([]))
    before = len(api.calls)
    assert await session.status() == "CONNECTED"
    status_polls = [c for c in api.calls[before:] if c.step == "poll"]
    assert status_polls and all("waitMs" not in c.query for c in status_polls)
    await session.end()


async def test_a_failed_open_closes_the_client_it_was_given(api):
    from roark_device.signaling import new_http_client

    api.open_response = (403, {"code": "forbidden", "message": "device sessions are off"})
    http = new_http_client()
    with pytest.raises(RoarkApiError):
        await join_device_session(
            api.base_url, CLIENT_TOKEN, connection_factory=_factory([]), http=http
        )
    assert http.closed


# --- the device's ICE gather -------------------------------------------------------------


@pytest.fixture
def ice(monkeypatch):
    """aioice as installed, uncapped, with no cap setting; restored afterwards."""
    import roark_device.signaling as sig

    sig._uncap_ice_gather()
    monkeypatch.setattr(sig, "_gather_timeout_override", sig._UNSET)
    monkeypatch.delenv(sig.ICE_GATHER_TIMEOUT_ENV, raising=False)
    yield sig
    sig._uncap_ice_gather()


class _Silent(asyncio.DatagramProtocol):
    """A TURN server that never answers (a relay allocation lost on the way)."""


async def _silent_turn_server():
    loop = asyncio.get_running_loop()
    transport, _ = await loop.create_datagram_endpoint(_Silent, local_addr=("127.0.0.1", 0))
    return transport, transport.get_extra_info("sockname")


def _gatherer(addr, transport="udp"):
    from aioice import Connection

    return Connection(
        ice_controlling=False,
        turn_server=addr,
        turn_username="u",
        turn_password="p",
        turn_transport=transport,
    )


async def _timed_gather(conn) -> float:
    started = time.monotonic()
    try:
        await conn.gather_candidates()
    finally:
        await conn.close()
    return time.monotonic() - started


def test_aioice_still_has_the_gather_this_caps():
    """Fails loudly in CI if an aioice release drops what cap_ice_gather wraps."""
    import inspect

    from aioice import ice as aioice_ice

    params = inspect.signature(aioice_ice.Connection.get_component_candidates).parameters
    assert "timeout" in params and params["timeout"].default == 5


def test_the_gather_defaults_are_pinned(ice):
    assert ice.DEFAULT_ICE_GATHER_TIMEOUT_SECS == 1.0
    assert ice.DEFAULT_ICE_GATHER_TIMEOUT_TCP_SECS == 3.0
    assert ice.ice_gather_timeout() == 1.0
    assert ice.ice_gather_timeout(tcp=True) == 3.0


async def test_a_udp_relay_that_never_answers_holds_the_gather_only_to_its_cap(ice, monkeypatch):
    monkeypatch.setattr(ice, "DEFAULT_ICE_GATHER_TIMEOUT_SECS", 0.3)  # read at the gather
    assert ice.cap_ice_gather()
    transport, addr = await _silent_turn_server()
    try:
        conn = _gatherer(addr)
        took = await _timed_gather(conn)
    finally:
        transport.close()
    assert 0.2 < took < 1.5  # aioice on its own waits 5 s
    assert all(c.type != "relay" for c in conn.local_candidates)


def _spy(monkeypatch):
    """aioice's gather replaced by one that records the timeout it is given."""
    from aioice import ice as aioice_ice

    seen: list = []

    async def spy(self, component, addresses, timeout=5):  # noqa: ASYNC109 (aioice's)
        seen.append(timeout)
        return []

    monkeypatch.setattr(aioice_ice.Connection, "get_component_candidates", spy)
    return seen


async def _gather_through(transport="udp"):
    from aioice import ice as aioice_ice

    conn = _gatherer(("127.0.0.1", 9), transport)
    await aioice_ice.Connection.get_component_candidates(conn, 1, [])


async def test_a_tcp_relay_gets_the_longer_cap(ice, monkeypatch):
    seen = _spy(monkeypatch)
    ice.cap_ice_gather()
    await _gather_through("tcp")
    await _gather_through("udp")
    monkeypatch.setattr(ice, "DEFAULT_ICE_GATHER_TIMEOUT_SECS", 0.7)  # read at each gather
    await _gather_through("udp")
    assert seen == [3.0, 1.0, 0.7]


async def test_a_gather_that_asks_for_its_own_timeout_keeps_it(ice, monkeypatch):
    monkeypatch.setattr(ice, "DEFAULT_ICE_GATHER_TIMEOUT_SECS", 10.0)
    ice.cap_ice_gather()
    transport, addr = await _silent_turn_server()
    conn = _gatherer(addr)
    try:
        started = time.monotonic()
        await conn.get_component_candidates(1, [], timeout=0.2)
        assert time.monotonic() - started < 1.0
    finally:
        await conn.close()
        transport.close()


def test_the_default_answerer_puts_the_cap_on_once(ice):
    from aioice import ice as aioice_ice

    before = aioice_ice.Connection.get_component_candidates
    ice.pipecat_connection([IceServerConfig(urls="stun:stun.example.com:3478")])
    capped = aioice_ice.Connection.get_component_candidates
    assert capped is not before
    ice.cap_ice_gather()
    assert aioice_ice.Connection.get_component_candidates is capped


def test_an_aioice_without_the_timeout_is_left_alone(ice, monkeypatch, caplog):
    from aioice import ice as aioice_ice

    async def no_timeout(self, component, addresses):
        return []

    monkeypatch.setattr(aioice_ice.Connection, "get_component_candidates", no_timeout)
    assert ice.cap_ice_gather() is False
    assert aioice_ice.Connection.get_component_candidates is no_timeout
    assert ice.cap_ice_gather() is False  # one warning, not one per call
    assert caplog.text.count("Not capping the ICE gather") == 1


def test_an_aioice_without_the_method_is_left_alone(ice, monkeypatch):
    from aioice import ice as aioice_ice

    monkeypatch.delattr(aioice_ice.Connection, "get_component_candidates")
    assert ice.cap_ice_gather() is False
    ice.pipecat_connection([IceServerConfig(urls="stun:stun.example.com:3478")])  # still works


async def test_none_leaves_aioice_its_own_timeout(ice, monkeypatch):
    seen = _spy(monkeypatch)
    ice.cap_ice_gather()
    ice.set_ice_gather_timeout(None)
    await _gather_through()
    ice.set_ice_gather_timeout(2.5)
    await _gather_through()
    assert seen == [5, 2.5]  # none passes no timeout: aioice's own default


@pytest.mark.parametrize(
    ("env", "udp", "tcp"),
    [(None, 1.0, 3.0), ("", 1.0, 3.0), ("2.5", 2.5, 2.5), ("none", None, None), (" 1 ", 1.0, 1.0)],
)
def test_the_gather_cap_from_the_environment(ice, monkeypatch, env, udp, tcp):
    if env is not None:
        monkeypatch.setenv(ice.ICE_GATHER_TIMEOUT_ENV, env)
    assert ice.ice_gather_timeout() == udp
    assert ice.ice_gather_timeout(tcp=True) == tcp


def test_a_bad_environment_value_fails_at_the_gather_not_at_import(ice, monkeypatch):
    import importlib

    monkeypatch.setenv(ice.ICE_GATHER_TIMEOUT_ENV, "soon")
    importlib.reload(ice)  # importing is fine
    with pytest.raises(ConfigError, match=ice.ICE_GATHER_TIMEOUT_ENV):
        ice.ice_gather_timeout()


@pytest.mark.parametrize("value", ["soon", "0", "-1", "nan", 0, float("inf")])
def test_a_gather_cap_that_is_not_a_positive_length_is_refused(ice, value):
    with pytest.raises(ConfigError):
        ice._gather_timeout(value)
    if not isinstance(value, str):
        with pytest.raises(ConfigError):
            ice.set_ice_gather_timeout(value)


# --- which relay ---------------------------------------------------------------------------

ROARK_ICE = [
    IceServerConfig(urls=["stun:s.example:3478", "stun:s.example:443"]),
    IceServerConfig(
        urls=[
            "turn:t.example:3478?transport=udp",
            "turn:t.example:3478?transport=tcp",
            "turns:t.example:5349?transport=tcp",
            "turn:t.example:53?transport=udp",
            "turn:t.example:80?transport=tcp",
            "turns:t.example:443?transport=tcp",
        ],
        username="u",
        credential="c",
    ),
]


def _first_turn(servers):
    from aiortc import RTCIceServer
    from aiortc.rtcicetransport import connection_kwargs

    kwargs = connection_kwargs(
        [RTCIceServer(urls=s.urls, username=s.username, credential=s.credential) for s in servers]
    )
    return kwargs["turn_server"], kwargs["turn_transport"], kwargs["turn_ssl"]


def test_udp_relay_first_by_default():
    ordered = order_ice_servers(ROARK_ICE)
    assert _first_turn(ordered) == (("t.example", 3478), "udp", False)
    assert ordered[0] == ROARK_ICE[0]  # STUN kept as it was
    assert all(s.username == "u" for s in ordered[1:])  # each TURN URL keeps its credentials


def test_tls_relay_first_when_udp_looks_blocked():
    assert _first_turn(order_ice_servers(ROARK_ICE, RELAY_TLS)) == (
        ("t.example", 443),
        "tcp",
        True,
    )


def test_udp_first_even_when_the_provider_lists_tcp_first():
    servers = [
        IceServerConfig(urls=list(reversed(ROARK_ICE[1].urls)), username="u", credential="c")
    ]
    assert _first_turn(order_ice_servers(servers))[1:] == ("udp", False)


def test_an_unknown_relay_is_refused():
    with pytest.raises(ConfigError):
        order_ice_servers(ROARK_ICE, "carrier-pigeon")


@pytest.mark.parametrize(
    ("servers", "sdp_extra", "relayed", "warned"),
    [
        (None, "", False, True),
        (
            None,
            "a=candidate:1 1 UDP 1 203.0.113.9 3478 typ relay raddr 0.0.0.0 rport 0\r\n",
            True,
            False,
        ),
        ([{"urls": "stun:stun.example.com:3478"}], "", None, False),  # no TURN: nothing to miss
    ],
)
async def test_an_answer_without_a_relay_candidate_is_logged(
    api, caplog, servers, sdp_extra, relayed, warned
):
    class Answer(FakeConnection):
        def get_answer(self):
            return {"sdp": ANSWER_SDP + sdp_extra, "type": "answer"}

    if servers is not None:
        api.ice_servers = servers
    with caplog.at_level(logging.WARNING, logger="roark_device.signaling"):
        session = await join_device_session(
            api.base_url, CLIENT_TOKEN, connection_factory=_factory([], Answer)
        )
    await session.end()
    assert session.relayed is relayed
    assert ("without a relay candidate" in caplog.text) is warned


@pytest.mark.parametrize(("relay", "first"), [(None, "udp"), (RELAY_TLS, "tls")])
async def test_the_default_answerer_gets_the_servers_in_relay_order(api, monkeypatch, relay, first):
    import roark_device.signaling as sig

    given = []

    def answerer(ice_servers):
        given.append(ice_servers)
        return FakeConnection(ice_servers)

    monkeypatch.setattr(sig, "pipecat_connection", answerer)
    api.ice_servers = [
        {"urls": s.urls, "username": s.username, "credential": s.credential} for s in ROARK_ICE
    ]
    kwargs = {"relay": relay} if relay else {}
    session = await join_device_session(api.base_url, CLIENT_TOKEN, **kwargs)
    await session.end()
    _, transport, ssl = _first_turn(given[0])
    assert ("tls" if ssl else transport) == first


async def test_a_connection_factory_gets_the_servers_as_they_came(api):
    made: list[FakeConnection] = []
    session = await join_device_session(
        api.base_url, CLIENT_TOKEN, connection_factory=_factory(made), relay=RELAY_TLS
    )
    await session.end()
    assert made[0].ice_servers == ice_servers_of(api.ice_servers)
