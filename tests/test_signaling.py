from __future__ import annotations

import time

import pytest
from fakes import ANSWER_SDP, OFFER_SDP, FakeConnection
from handshake import AGENT, API_KEY, CLIENT_TOKEN, SESSION, SESSION_TOKEN

from roark_device.errors import RoarkApiError, SessionJoinError
from roark_device.signaling import (
    IceServerConfig,
    ice_servers_of,
    join_device_session,
    mint_device_conversation,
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
