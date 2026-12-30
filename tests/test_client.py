"""The run loop end to end: push-to-talk → mint → five-call handshake → call → end → idle.

HTTP runs against the fake Roark API on 127.0.0.1 and the WebRTC connection is a
fake, so this is the whole device path minus real media and real hardware.
"""

from __future__ import annotations

import asyncio
import itertools
import random

import numpy as np
import pytest
from fakes import FakeConnection
from handshake import AGENT, API_KEY

from roark_device import Backoff, ConfigError, DeviceState, RoarkApiError, RoarkDevice
from roark_device.audio import earcon
from roark_device.audio.memory import MemoryAudio
from roark_device.call import EndReason
from roark_device.ui import DeviceUI
from roark_device.wakeword.push_to_talk import PushToTalk


class ScriptedConnection(FakeConnection):
    """A fake agent: connects, says a few words, then does what ``ending`` says."""

    ending = "ended"

    async def connect(self) -> None:
        await super().connect()
        asyncio.get_running_loop().call_later(0.01, lambda: asyncio.ensure_future(self._script()))

    async def _script(self) -> None:
        await self.emit("connected")
        tone = (np.sin(np.arange(4800) / 48_000 * 2 * np.pi * 300) * 8000).astype(np.int16)
        self.agent_track.say(tone)
        await asyncio.sleep(0.15)
        if self.ending == "ended":
            await self.emit("app-message", {"type": "ended", "reason": "completed"})
        elif self.ending == "ice_failed":
            await self.emit("failed")


class CountingPushToTalk(PushToTalk):
    """Push-to-talk that records the device's state at every frame it is fed."""

    def __init__(self, device_state) -> None:
        super().__init__()
        self.fed_in: list[DeviceState] = []
        self._state = device_state

    def feed(self, frame):
        self.fed_in.append(self._state())
        return super().feed(frame)


async def no_sleep(_: float) -> None:
    await asyncio.sleep(0)


def make_device(api, connection_cls=ScriptedConnection, **kwargs) -> RoarkDevice:
    made: list[FakeConnection] = []

    def factory(ice):
        made.append(connection_cls(ice))
        return made[-1]

    kwargs.setdefault("audio", MemoryAudio(realtime=True))
    kwargs.setdefault("sleep", no_sleep)
    device = RoarkDevice(
        api_key=API_KEY,
        agent_id=AGENT,
        base_url=api.base_url,
        connection_factory=factory,
        silence_timeout_secs=5,
        **kwargs,
    )
    device.connections = made  # type: ignore[attr-defined]
    return device


async def wait_until(predicate, within=5.0):
    deadline = asyncio.get_running_loop().time() + within
    while not predicate():
        if asyncio.get_running_loop().time() > deadline:
            raise AssertionError("timed out")
        await asyncio.sleep(0.01)


async def test_push_to_talk_runs_a_whole_call_and_returns_to_idle(api):
    states: list[DeviceState] = []
    device = make_device(api, on_state=states.append)
    ptt = CountingPushToTalk(lambda: device.state)
    device._wake_word = ptt
    runner = asyncio.create_task(device.run())

    await wait_until(lambda: device.state == DeviceState.IDLE and ptt.fed_in)
    ptt.press()
    await wait_until(lambda: api.ended == 1)
    await wait_until(lambda: device.state == DeviceState.IDLE and len(states) >= 4)
    device.stop()
    await asyncio.wait_for(runner, 5)

    assert states == [
        DeviceState.IDLE,
        DeviceState.CONNECTING,
        DeviceState.IN_CALL,
        DeviceState.IDLE,
        DeviceState.STOPPED,
    ]
    steps = api.steps()
    assert steps[:2] == ["mint", "open"]
    assert steps[-1] == "end"
    assert {"connect", "poll", "answer"} <= set(steps)
    for call in api.calls:
        assert "Origin" not in call.headers
    # The wake-word engine is never fed during a call.
    assert DeviceState.IN_CALL not in ptt.fed_in and DeviceState.CONNECTING not in ptt.fed_in
    # Earcons: the wake tone first, the end tone after the call.
    played = device._audio.played  # type: ignore[union-attr]
    assert np.array_equal(played[0], earcon.wake())
    assert np.array_equal(played[-1], earcon.end())


async def test_talk_returns_the_end_reason_and_ends_the_session(api):
    device = make_device(api)
    result = await asyncio.wait_for(device.talk(), 5)
    assert result.reason == EndReason.AGENT_ENDED
    assert api.ended == 1


async def test_ice_failing_mid_call_ends_the_session_and_does_not_resume(api):
    class IceFails(ScriptedConnection):
        ending = "ice_failed"

    device = make_device(api, IceFails)
    result = await asyncio.wait_for(device.talk(), 5)
    assert result.reason == EndReason.CONNECTION_LOST
    assert api.ended == 1
    assert api.count("mint") == 1 and api.count("open") == 1  # no second attempt


async def test_transient_mint_failures_back_off_and_retry(api):
    api.mint_responses = [
        (503, {"code": "service_unavailable", "message": "try later"}),
        (429, {"code": "too_many_requests", "message": "slow down"}),
        (201, None),
    ]
    delays: list[float] = []

    async def record(seconds: float) -> None:
        delays.append(seconds)

    device = make_device(
        api, sleep=record, backoff=Backoff(1.0, 30.0, rng=random.Random(0)), connect_attempts=4
    )
    session = await device.connect_with_retry()
    await session.end()
    assert api.count("mint") == 3
    assert len(delays) == 2
    assert 0.5 <= delays[0] <= 1.0 and 1.0 <= delays[1] <= 2.0  # 1 s, then 2 s, jittered


async def test_retries_stop_after_the_last_attempt(api):
    api.mint_responses = [(503, {"code": "service_unavailable", "message": "down"})]
    device = make_device(api, connect_attempts=3)
    with pytest.raises(RoarkApiError) as caught:
        await device.connect_with_retry()
    assert caught.value.code == "service_unavailable"
    assert api.count("mint") == 3


@pytest.mark.parametrize(
    ("status", "code"),
    [
        (403, "forbidden"),
        (403, "NOT_ENABLED"),
        (401, "unauthorized"),
        (402, "insufficient_credits"),
        (402, "spend_cap_reached"),
        (404, "resource_not_found"),
    ],
)
async def test_non_retryable_refusals_are_never_retried(api, status, code):
    api.mint_responses = [(status, {"code": code, "message": "refused"})]
    device = make_device(api, connect_attempts=5)
    with pytest.raises(RoarkApiError):
        await device.connect_with_retry()
    assert api.count("mint") == 1


async def test_a_configuration_refusal_stops_the_run_loop(api):
    api.mint_responses = [
        (403, {"code": "forbidden", "message": "Device sessions are not enabled for this project."})
    ]
    ptt = PushToTalk()
    device = make_device(api, wake_word=ptt)
    runner = asyncio.create_task(device.run())
    await asyncio.sleep(0.05)
    ptt.press()
    with pytest.raises(RoarkApiError) as caught:
        await asyncio.wait_for(runner, 5)
    assert caught.value.code == "forbidden"
    assert api.count("mint") == 1
    assert device.state == DeviceState.STOPPED


async def test_a_billing_refusal_goes_back_to_idle_without_retrying(api):
    api.mint_responses = [(402, {"code": "insufficient_credits", "message": "Add credit."})]
    ptt = PushToTalk()
    device = make_device(api, wake_word=ptt)
    runner = asyncio.create_task(device.run())
    await asyncio.sleep(0.05)
    ptt.press()
    await wait_until(lambda: api.count("mint") == 1)
    await wait_until(lambda: device.state == DeviceState.IDLE)
    await asyncio.sleep(0.2)
    assert api.count("mint") == 1  # not retried
    played = device._audio.played  # type: ignore[union-attr]
    assert np.array_equal(played[-1], earcon.error())
    # The next press is a new request, and tries again.
    api.mint_responses = [(201, None)]
    ptt.press()
    await wait_until(lambda: api.ended == 1)
    device.stop()
    await asyncio.wait_for(runner, 5)
    assert api.count("mint") == 2


def test_backoff_grows_and_caps():
    backoff = Backoff(1.0, 8.0, rng=random.Random(1))
    caps = [1, 2, 4, 8, 8, 8]
    for attempt, cap in enumerate(caps, start=1):
        delay = backoff.delay(attempt)
        assert cap / 2 <= delay <= cap
    assert backoff.delay(1, retry_after=5) == 5
    assert backoff.delay(1, retry_after=500) == 8


def test_credentials_are_required():
    from roark_device import ConfigError

    with pytest.raises(ConfigError):
        RoarkDevice(api_key="", agent_id="a")
    with pytest.raises(ConfigError):
        RoarkDevice(api_key="k", agent_id="")


class HoldingConnection(ScriptedConnection):
    """An agent that never ends the call itself."""

    ending = "hold"


async def test_end_call_ends_the_call_and_keeps_listening(api):
    states: list[DeviceState] = []
    ended = []
    device = make_device(api, HoldingConnection, on_state=states.append, on_call_ended=ended.append)
    ptt = PushToTalk()
    device._wake_word = ptt
    runner = asyncio.create_task(device.run())

    assert device.end_call() is False  # no call yet
    await wait_until(lambda: device.state == DeviceState.IDLE)
    ptt.press()
    await wait_until(lambda: device.state == DeviceState.IN_CALL and device._call is not None)
    assert device.end_call() is True
    await wait_until(lambda: api.ended == 1 and device.state == DeviceState.IDLE)
    assert not runner.done()
    assert ended[0].reason == EndReason.ENDED_BY_DEVICE
    # No end tone for a call ended this way.
    played = device._audio.played  # type: ignore[union-attr]
    assert np.array_equal(played[0], earcon.wake())
    assert not any(np.array_equal(p, earcon.end()) for p in played)
    device.stop()
    await asyncio.wait_for(runner, 5)
    assert states[-2:] == [DeviceState.IDLE, DeviceState.STOPPED]


async def test_end_call_while_the_call_is_starting_ends_it_once_it_is_up(api):
    api.mint_gate = asyncio.Event()
    ended = []
    device = make_device(api, HoldingConnection, on_call_ended=ended.append)
    ptt = PushToTalk()
    device._wake_word = ptt
    runner = asyncio.create_task(device.run())

    await wait_until(lambda: device.state == DeviceState.IDLE)
    ptt.press()
    await wait_until(lambda: device.state == DeviceState.CONNECTING and api.count("mint") == 1)
    assert device.end_call() is True
    api.mint_gate.set()
    await wait_until(lambda: api.ended == 1 and device.state == DeviceState.IDLE)
    assert ended[0].reason == EndReason.ENDED_BY_DEVICE
    assert not runner.done()  # still listening
    # The request was for that call only: the next one runs normally.
    ptt.press()
    await wait_until(lambda: device.state == DeviceState.IN_CALL and device._call is not None)
    await asyncio.sleep(0.3)
    assert device.state == DeviceState.IN_CALL
    device.stop()
    await asyncio.wait_for(runner, 5)


async def test_trigger_starts_a_call_without_the_wake_word(api):
    device = make_device(api)
    device._wake_word = PushToTalk()  # never pressed
    assert device.trigger() is False  # run() not going: dropped
    runner = asyncio.create_task(device.run())

    await wait_until(lambda: device.state == DeviceState.IDLE)
    await asyncio.sleep(0.1)
    assert api.ended == 0  # the early trigger did not count
    assert device.trigger() is True
    await wait_until(lambda: api.ended == 1 and device.state == DeviceState.IDLE)
    # The wake tone plays for a trigger as for a wake word.
    played = device._audio.played  # type: ignore[union-attr]
    assert np.array_equal(played[0], earcon.wake())
    device.stop()
    await asyncio.wait_for(runner, 5)


async def test_a_trigger_during_a_call_is_dropped(api):
    device = make_device(api, HoldingConnection)
    ptt = PushToTalk()
    device._wake_word = ptt
    runner = asyncio.create_task(device.run())

    await wait_until(lambda: device.state == DeviceState.IDLE)
    ptt.press()
    await wait_until(lambda: device.state == DeviceState.IN_CALL and device._call is not None)
    assert device.trigger() is False
    device.end_call()
    await wait_until(lambda: api.ended == 1 and device.state == DeviceState.IDLE)
    await asyncio.sleep(0.2)
    assert api.ended == 1 and device.state == DeviceState.IDLE  # no second call
    device.stop()
    await asyncio.wait_for(runner, 5)


async def test_a_trigger_sent_when_idle_is_announced_counts(api):
    """A UI that reacts to idle by triggering (on_state) must not lose the trigger."""
    holder: list[RoarkDevice] = []
    taken: list[bool] = []

    def on_state(state):
        if state == DeviceState.IDLE and not taken:
            taken.append(holder[0].trigger())

    device = make_device(api, on_state=on_state)
    holder.append(device)
    device._wake_word = PushToTalk()  # never pressed
    runner = asyncio.create_task(device.run())

    await wait_until(lambda: api.ended == 1)
    assert taken == [True]
    device.stop()
    await asyncio.wait_for(runner, 5)


async def test_trigger_from_another_thread(api):
    import threading

    device = make_device(api)
    device._wake_word = PushToTalk()
    runner = asyncio.create_task(device.run())

    await wait_until(lambda: device.state == DeviceState.IDLE)
    result: list[bool] = []
    t = threading.Thread(target=lambda: result.append(device.trigger()))
    t.start()
    t.join()
    assert result == [True]
    await wait_until(lambda: api.ended == 1)
    device.stop()
    await asyncio.wait_for(runner, 5)


class SlowConnection(ScriptedConnection):
    """The agent's side takes 0.4 s to come up, as Roark's does (seconds, really)."""

    async def connect(self) -> None:
        await asyncio.sleep(0.4)
        await super().connect()


def speech_then_silence() -> np.ndarray:
    quiet = np.zeros(1600, dtype=np.int16)  # 100 ms
    speech = (np.sin(np.arange(4800) / 16_000 * 2 * np.pi * 300) * 8000).astype(np.int16)
    return np.concatenate((quiet, speech, np.zeros(16_000, dtype=np.int16)))


async def test_what_is_said_while_the_call_connects_goes_out_first(api):
    # "hey Jarvis, what's the weather" in one breath: the question ends before the call is up.
    device = make_device(
        api, SlowConnection, audio=MemoryAudio(speech_then_silence(), realtime=True)
    )
    result = await asyncio.wait_for(device.talk(), 5)
    assert result.reason == EndReason.AGENT_ENDED
    track = device.connections[0].audio_track
    queued = list(track._queue)
    loud = [bool(np.abs(f).max() > 1000) for f in queued]
    # Leading silence trimmed to 200 ms, then the whole 300 ms of speech, in order.
    assert loud.index(True) <= 10 and sum(loud) >= 14
    assert not any(loud[: loud.index(True)])


async def test_a_call_that_fails_to_start_stops_the_preroll(api):
    audio = MemoryAudio(realtime=True)
    device = make_device(api, audio=audio, connect_attempts=1)
    api.mint_responses = [(503, {"code": "service_unavailable", "message": "down"})]
    with pytest.raises(RoarkApiError):
        await asyncio.wait_for(device.talk(), 5)
    assert not [t for t in asyncio.all_tasks() if t.get_name() == "roark-preroll"]


@pytest.mark.parametrize("secs", [-1.0, float("nan"), float("inf")])
def test_preroll_secs_must_be_a_real_length(secs):
    from roark_device.errors import ConfigError

    with pytest.raises(ConfigError):
        RoarkDevice(api_key=API_KEY, agent_id=AGENT, preroll_secs=secs)


@pytest.fixture
def http_clients(monkeypatch):
    """Every Roark API client the device makes, in order."""
    import roark_device.client as client_mod
    import roark_device.signaling as signaling

    made = []
    real = signaling.new_http_client

    def counting():
        made.append(real())
        return made[-1]

    monkeypatch.setattr(signaling, "new_http_client", counting)
    monkeypatch.setattr(client_mod, "new_http_client", counting)
    return made


async def test_the_mint_and_the_session_share_one_http_client(api, http_clients):
    device = make_device(api)
    await asyncio.wait_for(device.talk(), 5)
    assert len(http_clients) == 1  # one TLS handshake per call, not one for each
    assert http_clients[0].closed  # the session closed it when it ended


async def test_a_failed_mint_closes_the_http_client(api, http_clients):
    device = make_device(api, connect_attempts=1)
    api.mint_responses = [(503, {"code": "service_unavailable", "message": "down"})]
    with pytest.raises(RoarkApiError):
        await asyncio.wait_for(device.talk(), 5)
    assert http_clients and all(c.closed for c in http_clients)


async def test_the_offer_poll_asks_for_a_long_poll(api):
    device = make_device(api)
    await asyncio.wait_for(device.talk(), 5)
    polls = [c for c in api.calls if c.step == "poll"]
    offer_polls = [c for c in polls if c.query.get("waitMs") == "8000"]
    assert offer_polls and polls[0].query == {"waitMs": "8000"}
    # Without the parameter (an API from before it) the loop still found the offer.
    assert api.count("answer") == 1


# --- a session opened ahead of the wake (warm_session) ---------------------------------------


class ManualClock:
    """The warm session's clock: time moves only when the test advances it."""

    def __init__(self, now: float = 1000.0) -> None:
        self.now = now
        self._sleepers: list[tuple[float, asyncio.Future[None]]] = []

    def __call__(self) -> float:
        return self.now

    async def sleep(self, secs: float) -> None:
        fut: asyncio.Future[None] = asyncio.get_running_loop().create_future()
        self._sleepers.append((self.now + max(secs, 0.0), fut))
        await fut

    @property
    def sleeping(self) -> int:
        self._sleepers = [(t, f) for t, f in self._sleepers if not f.done()]
        return len(self._sleepers)

    def advance(self, secs: float) -> None:
        self.now += secs
        for t, fut in self._sleepers:
            if t <= self.now + 1e-9 and not fut.done():
                fut.set_result(None)


def warm_device(api, **kwargs) -> tuple[RoarkDevice, PushToTalk, ManualClock]:
    device = make_device(api, warm_session=True, **kwargs)
    clock = ManualClock()
    device._clock = clock
    device._warm_sleep = clock.sleep
    ptt = PushToTalk()
    device._wake_word = ptt
    return device, ptt, clock


async def run_warm(api, **kwargs):
    device, ptt, clock = warm_device(api, **kwargs)
    runner = asyncio.create_task(device.run())
    await wait_until(lambda: device._warm is not None and clock.sleeping == 1)
    return device, ptt, runner, clock


async def stop(device, runner):
    device.stop()
    await asyncio.wait_for(runner, 15)


def test_the_warm_session_timings_are_pinned():
    import roark_device.client as c

    assert c.SESSION_TOKEN_SECS == 3600
    assert c.WARM_SESSION_CALL_MARGIN_SECS == 80
    assert c.WARM_SESSION_MAX_AGE_SECS == 3000
    assert c.WARM_SESSION_MIN_AGE_SECS == 60
    assert c.WARM_SESSION_REROLL_LEAD_SECS == 15
    assert c.WARM_SESSION_RETRY_SECS == 60
    assert c.WARM_OFFER_WAIT_SECS == 10
    assert c.WARM_EXIT_WAIT_SECS == 10


@pytest.mark.parametrize(("max_call", "max_age"), [(600, 2920), (1800, 1720), (300, 3000)])
def test_a_warm_session_is_used_only_while_the_longest_call_ends_inside_its_hour(
    api, max_call, max_age
):
    device = make_device(api, warm_session=True, max_call_secs=max_call)
    assert device.warm_max_age_secs() == max_age


def test_warm_session_with_a_call_cap_too_long_for_the_hour_is_refused(api):
    with pytest.raises(ConfigError, match="max_call_secs"):
        make_device(api, warm_session=True, max_call_secs=3500)
    with pytest.raises(ConfigError):
        make_device(api, warm_session=True, max_call_secs=float("inf"))
    make_device(api, max_call_secs=3500)  # fine without one


async def test_with_a_warm_session_the_wake_goes_straight_to_starting_the_agent(api):
    contexts = itertools.chain(["snapshot at 09:00"], itertools.repeat("snapshot at the wake"))
    device, ptt, runner, _ = await run_warm(api, context=lambda: next(contexts))
    assert api.steps() == ["mint", "open"]  # ready, and the agent not started
    before = len(api.calls)
    ptt.press()
    await wait_until(lambda: api.ended >= 1)
    at_wake = api.steps()[before:]
    # Straight to starting the agent (the first poll can land before the connect).
    assert sorted(at_wake[:2]) == ["connect", "poll"]
    assert "mint" not in at_wake[: at_wake.index("end")] and "open" not in at_wake[:2]
    assert api.first("connect").body["context"] == "snapshot at the wake"  # fresh, not the mint's
    # After the call, the next one is opened ahead again.
    await wait_until(lambda: api.count("open") == 2 and device._warm is not None)
    await stop(device, runner)
    assert api.ended == 2  # the call's session, and the unused one at stop


async def test_a_warm_session_is_replaced_before_its_limit_and_the_old_one_ended(api):
    device, _, runner, clock = await run_warm(api)
    first = device._warm
    clock.advance(2920 - 15 - 1)  # not yet
    await asyncio.sleep(0.05)
    assert api.count("open") == 1
    clock.advance(1)  # 15 s before its limit: the next is opened while it still serves
    await wait_until(lambda: device._warm is not None and device._warm is not first)
    await wait_until(lambda: api.ended == 1)  # then the old one is given back
    assert api.count("connect") == 0  # never started: no agent, no billing
    await stop(device, runner)
    assert api.ended == api.count("open") == 2


async def test_a_warm_session_past_its_limit_at_the_wake_is_not_used(api):
    device, ptt, runner, clock = await run_warm(api)
    clock.now += 2920  # a suspend: the loop slept through it
    before = len(api.calls)
    ptt.press()
    await wait_until(lambda: api.count("answer") == 1)
    at_wake = api.steps()[before:]
    assert at_wake.index("mint") < at_wake.index("connect")  # a fresh one
    assert api.ended >= 1  # and the stale one given back
    await stop(device, runner)


async def test_the_warm_age_runs_from_the_open_request(api, caplog):
    device, _, clock = warm_device(api)
    api.first_open_gate = asyncio.Event()
    opening = asyncio.create_task(device.open_ahead())
    await wait_until(lambda: api.count("open") == 1)
    sent = clock.now
    clock.advance(30)  # a slow response: the token's hour started at the request
    api.first_open_gate.set()
    opened = await opening
    assert opened.opened_at == sent
    assert opened.conversation_id is not None
    await opened.end()
    await opened.end()  # safe to repeat: no second request on the closed client
    assert api.ended == 1
    assert "Ending Roark session" not in caplog.text


async def test_a_failed_mint_ahead_closes_its_client(api, http_clients):
    device, _, _ = warm_device(api)
    api.mint_responses = [(403, {"code": "forbidden", "message": "no"})]
    with pytest.raises(RoarkApiError):
        await device.open_ahead()
    assert http_clients and all(c.closed for c in http_clients)


async def test_a_failed_open_ahead_closes_its_client(api, http_clients):
    device, _, _ = warm_device(api)
    api.open_response = (403, {"code": "forbidden", "message": "no"})
    with pytest.raises(RoarkApiError):
        await device.open_ahead()
    assert http_clients and all(c.closed for c in http_clients)


async def test_a_wake_while_the_open_is_in_flight_ends_that_session_when_it_opens(api):
    api.first_open_gate = asyncio.Event()
    device, ptt, _ = warm_device(api)
    runner = asyncio.create_task(device.run())
    await wait_until(lambda: api.count("open") == 1)  # in flight, held by the API
    ptt.press()
    await wait_until(lambda: api.count("answer") == 1)  # the call goes ahead cold
    ended = api.ended
    api.first_open_gate.set()  # the held open completes after all...
    await wait_until(lambda: api.ended > ended)  # ...and its session is given back
    await stop(device, runner)
    assert api.ended == api.count("open")  # no session left holding a slot


async def test_stopping_while_the_open_is_in_flight_ends_that_session(api):
    api.first_open_gate = asyncio.Event()
    device, _, _ = warm_device(api)
    runner = asyncio.create_task(device.run())
    await wait_until(lambda: api.count("open") == 1)
    device.stop()
    await asyncio.sleep(0.05)
    assert not runner.done()  # waits for the open still in flight
    api.first_open_gate.set()
    await asyncio.wait_for(runner, 5)
    assert api.ended == 1


async def test_a_failed_context_at_the_wake_clears_the_mint_time_one(api):
    calls = itertools.count()

    def context():
        if next(calls) == 0:
            return "snapshot at the mint"
        raise RuntimeError("home assistant is down")

    device, ptt, runner, _ = await run_warm(api, context=context)
    ptt.press()
    await wait_until(lambda: api.count("connect") == 1)
    assert api.first("connect").body["context"] == ""  # not the snapshot from up to 50 min ago
    await stop(device, runner)


async def test_the_warm_attempt_waits_less_for_the_offer(api, monkeypatch):
    import roark_device.client as client_mod

    waits = []
    real = client_mod.start_device_session

    async def recording(opened, **kwargs):
        waits.append((kwargs.get("offer_wait_secs"), kwargs.get("relay")))
        return await real(opened, **kwargs)

    monkeypatch.setattr(client_mod, "start_device_session", recording)
    device, ptt, runner, _ = await run_warm(api)
    device.relay = "tls"  # a network found to block UDP earlier
    try:
        ptt.press()
        await wait_until(lambda: api.count("answer") == 1)
    finally:
        await stop(device, runner)
    assert waits == [(client_mod.WARM_OFFER_WAIT_SECS, "tls")]


async def test_a_warm_session_that_cannot_start_falls_back_to_a_fresh_one(api):
    device, ptt, runner, _ = await run_warm(api)
    api.connect_refusals = [(410, {"code": "session_expired", "message": "gone"})]
    before = len(api.calls)
    ptt.press()
    await wait_until(lambda: api.count("answer") == 1)
    at_wake = api.steps()[before:]
    ended = at_wake.index("end")  # the warm one, refused and ended...
    assert "connect" in at_wake[:ended] and "mint" not in at_wake[:ended]
    assert at_wake[ended + 1 : ended + 3] == ["mint", "open"]  # ...then a fresh start
    # The fresh open at the wake has a connect right behind it: no prewarm opt-out.
    assert [c.body for c in api.calls if c.step == "open"][1] is None
    await stop(device, runner)


async def test_a_failed_warm_open_is_retried_a_minute_later(api):
    api.mint_responses = [
        (503, {"code": "service_unavailable", "message": "down"}),
        (201, None),
    ]
    device, _, clock = warm_device(api)
    runner = asyncio.create_task(device.run())
    await wait_until(lambda: api.count("mint") == 1 and clock.sleeping == 1)
    clock.advance(59)
    await asyncio.sleep(0.05)
    assert api.count("mint") == 1
    clock.advance(1)
    await wait_until(lambda: device._warm is not None)
    assert api.count("mint") == 2
    await stop(device, runner)


async def test_the_warm_loop_survives_an_unexpected_error(api, caplog):
    device, _, clock = warm_device(api)
    real = device.open_ahead
    failures = iter([KeyError("sessionId")])

    async def flaky():
        for e in failures:
            raise e
        return await real()

    device.open_ahead = flaky  # type: ignore[method-assign]
    runner = asyncio.create_task(device.run())
    await wait_until(lambda: clock.sleeping == 1)
    assert "KeyError" in caplog.text
    clock.advance(60)
    await wait_until(lambda: device._warm is not None)
    await stop(device, runner)


async def test_without_warm_session_nothing_is_opened_while_idle(api):
    device = make_device(api)
    ptt = PushToTalk()
    device._wake_word = ptt
    runner = asyncio.create_task(device.run())
    await wait_until(lambda: device.state == DeviceState.IDLE)
    await asyncio.sleep(0.2)
    assert api.calls == []
    await stop(device, runner)


async def test_a_warm_session_is_opened_without_a_prewarm(api):
    device, _, runner, _ = await run_warm(api)
    assert api.first("open").body == {"prewarm": False}  # no agent VM reserved for it
    await stop(device, runner)


async def test_an_api_without_the_prewarm_field_still_opens_the_warm_session(api):
    api.open_refusals = [
        (400, {"code": "validation_error", "message": "Unrecognized key(s) in object: 'prewarm'"})
    ]
    device, _, runner, _ = await run_warm(api)
    bodies = [c.body for c in api.calls if c.step == "open"]
    assert bodies[0] == {"prewarm": False} and bodies[1] in (None, {})  # sent again without it
    assert len(bodies) == 2
    await stop(device, runner)


def test_warm_session_comes_from_the_config_file(tmp_path):
    from roark_device import load_config
    from roark_device.tools import ToolRegistry

    path = tmp_path / "roark-device.toml"
    path.write_text("warm_session = true\n")
    config = load_config(path, api_key=API_KEY, agent_id=AGENT)
    assert config.warm_session is True
    device = RoarkDevice.from_config(
        config, audio=MemoryAudio(), wake_word=PushToTalk(), tools=ToolRegistry()
    )
    assert device.warm_session is True
    from roark_device import DeviceConfig

    plain = DeviceConfig(api_key=API_KEY, agent_id=AGENT)
    assert plain.warm_session is False
    device = RoarkDevice.from_config(
        plain, audio=MemoryAudio(), wake_word=PushToTalk(), tools=ToolRegistry()
    )
    assert device.warm_session is False


def test_the_cli_takes_warm_session():
    from roark_device.cli import _parser as build_parser

    assert build_parser().parse_args(["run", "--warm-session"]).warm_session is True
    assert build_parser().parse_args(["run"]).warm_session is False


# --- which relay -------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("reason", "relay_in_answer", "switched"),
    [
        (EndReason.CONNECT_TIMEOUT, False, True),  # no relay and no direct path: UDP blocked
        (EndReason.CONNECT_TIMEOUT, True, False),  # the relay was there: something else
        (EndReason.SESSION_ENDED, False, False),  # it connected directly: nothing to fix
    ],
)
async def test_a_call_that_could_not_connect_without_a_relay_moves_to_the_tls_relay(
    api, monkeypatch, reason, relay_in_answer, switched
):
    import roark_device.client as client_mod
    from roark_device.call import CallResult

    class Answer(ScriptedConnection):
        def get_answer(self):
            answer = super().get_answer()
            extra = "a=candidate:1 1 UDP 1 203.0.113.9 3478 typ relay raddr 0.0.0.0 rport 0\r\n"
            return {**answer, "sdp": answer["sdp"] + (extra if relay_in_answer else "")}

    class FakeCall:
        def __init__(self, session, *a, **k):
            self.session = session

        def stop(self, *a):
            pass

        async def run(self):
            return CallResult(reason, self.session.session_id, 15.0, False)

    monkeypatch.setattr(client_mod, "Call", FakeCall)
    relays = []
    real = client_mod.join_device_session

    async def recording(*a, **kwargs):
        relays.append(kwargs.get("relay"))
        return await real(*a, **kwargs)

    monkeypatch.setattr(client_mod, "join_device_session", recording)
    device = make_device(api, connection_cls=Answer)
    await device.talk()
    await device.talk()
    assert relays == ["udp", "tls" if switched else "udp"]
    assert device.relay == ("tls" if switched else "udp")


def test_the_gather_cap_comes_from_the_config_file(tmp_path, monkeypatch):
    import roark_device.signaling as sig
    from roark_device import load_config
    from roark_device.tools import ToolRegistry

    monkeypatch.setattr(sig, "_gather_timeout_override", sig._UNSET)
    path = tmp_path / "roark-device.toml"
    path.write_text("ice_gather_timeout_secs = 4\n")
    config = load_config(path, api_key=API_KEY, agent_id=AGENT)
    RoarkDevice.from_config(
        config, audio=MemoryAudio(), wake_word=PushToTalk(), tools=ToolRegistry()
    )
    assert sig.ice_gather_timeout() == 4.0
    assert sig.ice_gather_timeout(tcp=True) == 4.0


def test_warm_session_with_a_nan_call_cap_is_refused(api):
    with pytest.raises(ConfigError):
        make_device(api, warm_session=True, max_call_secs=float("nan"))


async def test_a_refused_replacement_keeps_the_current_one_until_it_would_pass_its_limit(api):
    device, _, runner, clock = await run_warm(api)
    first = device._warm
    api.mint_responses = [(429, {"code": "quota_exceeded", "message": "full"})]
    clock.advance(2920 - 15)  # time for the replacement: refused
    await wait_until(lambda: api.count("mint") == 2 and clock.sleeping == 1)
    # 15 s left, and the next try is in 60 s: past its limit by then, so it is given back now.
    assert device._warm is None
    await wait_until(lambda: api.ended == 1)
    assert first is not None
    await stop(device, runner)


async def test_a_refused_replacement_with_time_to_spare_keeps_the_current_one(api, monkeypatch):
    import roark_device.client as client_mod

    monkeypatch.setattr(client_mod, "WARM_SESSION_REROLL_LEAD_SECS", 120.0)
    device, _, runner, clock = await run_warm(api)
    first = device._warm
    api.mint_responses = [(429, {"code": "quota_exceeded", "message": "full"})]
    clock.advance(2920 - 120)  # 120 s left: the next try (60 s) still comes before its limit
    await wait_until(lambda: api.count("mint") == 2 and clock.sleeping == 1)
    assert device._warm is first
    assert api.ended == 0
    await stop(device, runner)


async def test_without_a_context_source_the_warm_connect_sends_none(api):
    device, ptt, runner, _ = await run_warm(api)
    try:
        ptt.press()
        await wait_until(lambda: api.count("connect") == 1)
    finally:
        await stop(device, runner)
    body = api.first("connect").body or {}
    assert "context" not in body  # nothing to clear: the mint had none


def test_the_session_clock_counts_through_a_suspend(monkeypatch):
    import time

    from roark_device import signaling

    if hasattr(time, "CLOCK_BOOTTIME"):
        monkeypatch.setattr(
            time, "clock_gettime", lambda clock: 123.0 if clock == time.CLOCK_BOOTTIME else 0.0
        )
        assert signaling.session_clock() == 123.0
    monkeypatch.delattr(time, "CLOCK_BOOTTIME", raising=False)
    monkeypatch.setattr(time, "monotonic", lambda: 7.0)
    assert signaling.session_clock() == 7.0  # where there is no boot clock


async def test_the_screens_stop_button_silences_the_agent_mid_sentence(api):
    device = make_device(api, HoldingConnection)
    ui = DeviceUI()
    audio = device._audio = ui.wrap_audio(device._audio)
    ui.attach(device)
    ptt = PushToTalk()
    device._wake_word = ptt
    runner = asyncio.create_task(device.run())
    await wait_until(lambda: device.state == DeviceState.IDLE)
    ptt.press()
    await wait_until(lambda: device.state == DeviceState.IN_CALL and device.connections)
    # The agent sends its sentence faster than it plays: ten seconds are queued here.
    sentence = (np.sin(np.arange(480_000) / 48_000 * 2 * np.pi * 300) * 8000).astype(np.int16)
    device.connections[0].agent_track.say(sentence)
    played = audio.played
    await wait_until(lambda: len(played) > 400)
    assert audio.is_playing

    device.connections[0].agent_track.say(sentence)  # and more is on its way
    ui._from_page({"type": "stop"})
    before = len(played)
    assert not audio.is_playing
    await wait_until(lambda: device.state == DeviceState.IDLE)  # not after ten more seconds
    assert len(played) == before
    device.stop()
    await asyncio.wait_for(runner, 5)


async def test_end_call_silences_the_last_words_of_a_call_that_is_over(api):
    device = make_device(api)
    audio = device._audio
    audio.play(np.full(80_000, 8000, dtype=np.int16), 16_000)
    device.state = DeviceState.IDLE
    assert device.end_call() is False
    assert audio.is_playing  # between calls it is the app's own sound: left alone
    device.state = DeviceState.IN_CALL
    assert device.end_call() is False  # no call left to end
    assert not audio.is_playing
