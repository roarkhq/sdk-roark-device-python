"""RoarkDevice: talk to your Roark-hosted agent from local hardware.

    device = RoarkDevice(api_key="...", agent_id="...")
    asyncio.run(device.run())

The run loop: idle → wake word → earcon → mint and join → talk until the call ends
→ end the session → idle. The wake-word engine is not fed during a call, so the
agent's voice cannot wake it, and it is reset before it listens again.

Starting a call retries with exponential backoff when the failure is transient (the
network, a 5xx, a 429, no offer in time). A refusal that trying again cannot fix is
never retried: a configuration refusal (device sessions not enabled, a bad key, an
unknown agent) stops ``run`` with ``RoarkApiError``. A billing refusal (out of
credit, at the spend cap) plays the error tone and goes back to idle, so a top-up
takes effect at the next wake without touching the device.
"""

from __future__ import annotations

import asyncio
import collections
import contextlib
import dataclasses
import enum
import inspect
import logging
import math
import random
import threading
from collections.abc import Awaitable, Callable, Sequence
from typing import Any, TypeVar

from roark_device.audio import earcon
from roark_device.audio.base import AudioIO
from roark_device.audio.sounddevice_io import DEFAULT_ECHO_TAIL_SECS
from roark_device.builtin_tools import builtin_tools
from roark_device.call import (
    PREROLL_MAX_SECS,
    Call,
    CallResult,
    EndReason,
    EventCallback,
    MicGate,
    SpeechBuffer,
)
from roark_device.config import DEFAULT_STOP_PHRASES, DeviceConfig
from roark_device.edge import (
    PRE_WAKE_SECS,
    WAKE_ACK_SECS,
    EdgeConversation,
    EdgeFallbackError,
    EdgeLink,
    EdgeRefusedError,
    TicketSource,
    claim_connection,
    default_device_id,
)
from roark_device.errors import (
    ConfigError,
    RoarkApiError,
    SessionJoinError,
    describe,
    is_config_refusal,
)
from roark_device.links import app_url_for, conversation_url
from roark_device.local_time import detect_timezone, utc_offset_minutes
from roark_device.signaling import (
    DEFAULT_BASE_URL,
    RELAY_TLS,
    RELAY_UDP,
    ConnectionFactory,
    DeviceSession,
    OpenedSession,
    join_device_session,
    mint_device_conversation,
    new_http_client,
    open_device_session,
    session_clock,
    set_ice_gather_timeout,
    start_device_session,
)
from roark_device.tools import MAX_DEVICE_TOOLS, MAX_SESSION_TOOLS, ToolRegistry
from roark_device.wakeword.base import WakeWordEngine

logger = logging.getLogger(__name__)

F = TypeVar("F", bound=Callable[..., Any])

# RoarkDevice(context=...): the text, or a function giving it at each call.
ContextSource = str | Callable[[], str | Awaitable[str | None] | None]
# The microphone may still hear the wake tone for its length, the speaker's echo tail and this
# much more (the sound card's buffers): so long is the tone taken out of what it hears.
WAKE_TONE_SLACK_SECS = 0.2
# How long the context function may take before the call goes ahead without it.
CONTEXT_TIMEOUT_SECS = 3.0
# A session opened ahead of the wake (warm_session). Its session token lasts an hour from the
# open request, and past that Roark refuses the call's status polls and its /end (404), even
# mid-call. So it is used only while the longest call it could carry still ends inside that
# hour: age < SESSION_TOKEN_SECS - max_call_secs - WARM_SESSION_CALL_MARGIN_SECS, and never
# past WARM_SESSION_MAX_AGE_SECS. The margin covers /connect, held up to 20 s until the agent
# has the answer, and about 60 s for the final /end and its retries.
SESSION_TOKEN_SECS = 3600.0
WARM_SESSION_CALL_MARGIN_SECS = 80.0
WARM_SESSION_MAX_AGE_SECS = 50 * 60.0
# Below this much usable life a warm session is not worth its slot: warm_session is refused.
WARM_SESSION_MIN_AGE_SECS = 60.0
# The replacement is opened this long before the old one's limit, so the device is not left
# without one while it opens. Both hold a device slot for that moment.
WARM_SESSION_REROLL_LEAD_SECS = 15.0
# After a failed attempt to open one ahead, try again this much later (the wake mints anyway).
WARM_SESSION_RETRY_SECS = 60.0
# A warm session that /connect accepts but whose agent never offers falls back to a fresh one
# after this, rather than the full OFFER_WAIT_SECS.
WARM_OFFER_WAIT_SECS = 10.0
# At exit, how long to wait for sessions still being opened or ended in the background.
WARM_EXIT_WAIT_SECS = 10.0


class DeviceState(enum.StrEnum):
    IDLE = "idle"
    CONNECTING = "connecting"
    IN_CALL = "in_call"
    STOPPED = "stopped"


class Backoff:
    """Exponential backoff with full jitter: 1 s, 2 s, 4 s ... capped, each randomised down."""

    def __init__(
        self, initial: float = 1.0, maximum: float = 30.0, *, rng: random.Random | None = None
    ) -> None:
        self.initial = initial
        self.maximum = maximum
        self._rng = rng or random.Random()

    def delay(self, attempt: int, *, retry_after: float | None = None) -> float:
        """The wait before retry number ``attempt`` (1 for the first retry)."""
        cap = min(self.maximum, self.initial * (2 ** (attempt - 1)))
        delay = self._rng.uniform(cap / 2, cap)
        if retry_after is not None:
            delay = max(delay, min(retry_after, self.maximum))
        return delay


class RoarkDevice:
    def __init__(
        self,
        api_key: str,
        agent_id: str,
        base_url: str = DEFAULT_BASE_URL,
        *,
        audio: AudioIO | None = None,
        wake_word: WakeWordEngine | None = None,
        half_duplex: bool = True,
        earcons: bool = True,
        silence_timeout_secs: float = 30.0,
        max_call_secs: float = 600.0,
        stop_phrases: Sequence[str] = DEFAULT_STOP_PHRASES,
        connect_attempts: int = 4,
        backoff: Backoff | None = None,
        on_event: EventCallback | None = None,
        on_state: Callable[[DeviceState], Awaitable[None] | None] | None = None,
        connection_factory: ConnectionFactory | None = None,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
        app_url: str | None = None,
        on_call_started: Callable[[DeviceSession], Awaitable[None] | None] | None = None,
        on_call_ended: Callable[[CallResult], Awaitable[None] | None] | None = None,
        timezone: str | None = None,
        session_tools: bool = False,
        context: ContextSource | None = None,
        preroll_secs: float = PREROLL_MAX_SECS,
        warm_session: bool = False,
        persistent: bool = False,
        device_id: str | None = None,
        edge_tickets: TicketSource | None = None,
        edge_wake_ack_secs: float = WAKE_ACK_SECS,
    ) -> None:
        if not api_key:
            raise ConfigError("api_key is required")
        if not agent_id:
            raise ConfigError("agent_id is required")
        self.api_key = api_key
        self.agent_id = agent_id
        self.base_url = base_url.rstrip("/")
        # The Roark app, for links to each conversation; None when it cannot be known.
        self.app_url = app_url_for(self.base_url, app_url)
        self.on_call_started = on_call_started
        self.on_call_ended = on_call_ended
        # The IANA zone sent with each mint; None detects it then (see roark_device.local_time).
        self.timezone = timezone
        self._audio = audio
        self._wake_word = wake_word
        self.half_duplex = half_duplex
        self.earcons = earcons
        self.silence_timeout_secs = silence_timeout_secs
        self.max_call_secs = max_call_secs
        self.stop_phrases = list(stop_phrases)
        # What is said from the wake word until the call connects goes out first, up to
        # this much (0: dropped, as before 0.4).
        if not math.isfinite(preroll_secs) or preroll_secs < 0:
            raise ConfigError(f"preroll_secs must be 0 or more seconds, not {preroll_secs!r}")
        self.preroll_secs = preroll_secs

        # While run() is idle, keep a session minted and opened (the agent not started), so
        # the wake word goes straight to starting it: about a second sooner from a home
        # connection. It holds one of the project's device slots while it waits.
        self.warm_session = warm_session
        # Which relay the default answerer puts first: UDP, or TLS once a call has failed to
        # connect without any relay candidate (a network that blocks UDP).
        self.relay = RELAY_UDP
        self._warm: OpenedSession | None = None
        self._warm_task: asyncio.Task[None] | None = None
        # Opens and ends still running in the background (awaited at exit).
        self._background: set[asyncio.Task[Any]] = set()
        # The warm session's clock and sleep, for tests.
        self._clock: Callable[[], float] = session_clock
        self._warm_sleep: Callable[[float], Awaitable[None]] = asyncio.sleep
        if warm_session and (
            not math.isfinite(max_call_secs) or self.warm_max_age_secs() < WARM_SESSION_MIN_AGE_SECS
        ):
            most = SESSION_TOKEN_SECS - WARM_SESSION_CALL_MARGIN_SECS - WARM_SESSION_MIN_AGE_SECS
            raise ConfigError(
                f"warm_session needs max_call_secs under {most:.0f} s (a call must end inside "
                f"the session token's hour), not {max_call_secs!r}"
            )
        # Persistent mode (Level 1): one lasting connection to Roark's device edge, and the wake
        # word goes out on it with the mic in the same tick, so a call needs no mint, no session
        # and no ICE. While the edge is not reachable, or does not take a wake, calls run the
        # usual way (mint and join; warm_session too), keeping what was heard meanwhile.
        self.persistent = persistent
        self.device_id = device_id
        # Where each connect's single-use token comes from: Roark (POST /v1/devices/connections)
        # unless given, e.g. a dev token for a staging edge.
        self._edge_tickets = edge_tickets
        # How long a wake waits for the edge's wake_ack before the usual path takes the call.
        if not math.isfinite(edge_wake_ack_secs) or edge_wake_ack_secs <= 0:
            raise ConfigError(
                f"edge_wake_ack_secs must be more than 0 seconds, not {edge_wake_ack_secs!r}"
            )
        self.edge_wake_ack_secs = edge_wake_ack_secs
        self._edge: EdgeLink | None = None
        self._edge_task: asyncio.Task[None] | None = None
        self._edge_call: EdgeConversation | None = None
        # The detector's last PRE_WAKE_SECS, sent ahead of what is said after the wake.
        self._pre_wake: collections.deque[Any] = collections.deque(
            maxlen=round(PRE_WAKE_SECS / 0.02)
        )
        # The microphone's gate for the wake being handled: half-duplex, and the wake tone.
        self._gate: MicGate | None = None
        # Why the last call did not use the edge (None: it did, or persistent mode is off). Set
        # before on_state(CONNECTING) is called for the fallback call, so on_state can report it.
        self.fallback_reason: str | None = None
        self.connect_attempts = max(1, connect_attempts)
        self.backoff = backoff or Backoff()
        self.on_event = on_event
        self.on_state = on_state
        # Session tools: the device's tools go with each call's mint as full JSON Schemas, for
        # an agent set to take its device tools from the device. Up to MAX_SESSION_TOOLS, with
        # nothing to configure on the agent.
        self.session_tools = session_tools
        # Text for the agent's prompt with each call (a snapshot of the home, say): a string,
        # or a function called at each call, so it is fresh. An async function runs on the
        # event loop; a sync one in a worker thread. Either gets CONTEXT_TIMEOUT_SECS.
        self.context = context
        # Built-ins (get_time, get_weather) answer only names no tool of the device's own has.
        self.registry = ToolRegistry(
            defaults=builtin_tools(),
            max_tools=MAX_SESSION_TOOLS if session_tools else MAX_DEVICE_TOOLS,
        )
        self._connection_factory = connection_factory
        self._sleep = sleep
        self.state = DeviceState.STOPPED
        self._running = False
        self._stopping = asyncio.Event()
        # A threading.Event: trigger() may come from another thread (a GPIO or UI callback).
        self._trigger = threading.Event()
        self._end_requested = False
        self._call: Call | None = None

    @classmethod
    def from_config(
        cls,
        config: DeviceConfig,
        *,
        audio: AudioIO | None = None,
        wake_word: WakeWordEngine | None = None,
        tools: ToolRegistry | None = None,
        **kwargs: Any,
    ) -> RoarkDevice:
        """A device from configuration, with the tools of every ``config.tools`` module.

        Pass ``tools`` (from ``tool_loader.load_all``) when they are already loaded.
        """
        from roark_device.tool_loader import load_all

        api_key, agent_id = config.require_credentials()
        kwargs.setdefault("session_tools", config.session_tools)
        kwargs.setdefault("warm_session", config.warm_session)
        kwargs.setdefault("persistent", config.persistent)
        kwargs.setdefault("device_id", config.device_id)
        kwargs.setdefault("edge_wake_ack_secs", config.edge_wake_ack_secs)
        if config.ice_gather_timeout_secs is not None:
            set_ice_gather_timeout(config.ice_gather_timeout_secs)
        if config.context is not None:
            kwargs.setdefault("context", config.context)
        if tools is None:
            limit = MAX_SESSION_TOOLS if kwargs["session_tools"] else MAX_DEVICE_TOOLS
            tools = load_all(config.tools, config, max_tools=limit)
        device = cls(
            api_key,
            agent_id,
            config.base_url,
            audio=audio,
            wake_word=wake_word,
            half_duplex=config.half_duplex,
            earcons=config.earcons,
            silence_timeout_secs=config.silence_timeout_secs,
            max_call_secs=config.max_call_secs,
            stop_phrases=config.stop_phrases,
            connect_attempts=config.connect_attempts,
            backoff=Backoff(config.backoff_initial_secs, config.backoff_max_secs),
            app_url=config.app_url,
            timezone=config.timezone,
            **kwargs,
        )
        device.registry.extend(tools.tools)
        return device

    # --- tools ----------------------------------------------------------------------------------

    def tool(self, function: F | None = None, /, **options: Any) -> Any:
        """Register a device tool: ``@device.tool`` or ``@device.tool(timeout=5)``.

        The agent calls it during a call; add its entry (``roark-device tools``) to the
        agent's tools first. See ``roark_device.tools``.
        """
        if function is not None:
            return self.registry.tool(function, **options)
        return self.registry.tool(**options)

    # --- one call -------------------------------------------------------------------------------

    async def _context_text(self) -> str | None:
        source = self.context
        if source is None or isinstance(source, str):
            return source

        async def produce() -> object:
            if inspect.iscoroutinefunction(source):
                return await source()
            # A sync function (a blocking HTTP call, say) must not stall the call's audio.
            value = await asyncio.to_thread(source)
            return await value if inspect.isawaitable(value) else value

        try:
            value = await asyncio.wait_for(produce(), CONTEXT_TIMEOUT_SECS)
        except TimeoutError:
            logger.warning(
                "The context function took over %.0f s; the call goes without context",
                CONTEXT_TIMEOUT_SECS,
            )
            return None
        except Exception:
            logger.exception("The context function failed; the call goes without context")
            return None
        if value is None or isinstance(value, str):
            return value
        logger.warning(
            "The context function returned %s, not a string; the call goes without context",
            type(value).__name__,
        )
        return None

    async def connect(self) -> DeviceSession:
        """Mint a device conversation and join it. One attempt; raises on failure.

        With ``warm_session``, the session opened ahead of the wake is started instead,
        with fresh tools and context; if it cannot start, a fresh one is minted.
        """
        tools = self.registry.session_entries() if self.session_tools else None
        context = await self._context_text()
        warm = self._take_warm()
        if warm is not None:
            # No context at the wake (the function failed): clear the mint's, which may be
            # most of an hour old, as a fresh call would go without one.
            warm_context = "" if context is None and self.context is not None else context
            try:
                session = await start_device_session(
                    warm,
                    connection_factory=self._connection_factory,
                    tools=tools,
                    context=warm_context,
                    offer_wait_secs=WARM_OFFER_WAIT_SECS,
                    relay=self.relay,
                )
            except (RoarkApiError, SessionJoinError) as e:
                logger.warning(
                    "The session opened ahead of the wake could not start (%s); "
                    "starting a fresh one",
                    describe(e),
                )
            else:
                logger.info(
                    "Started session %s, opened %.0f s ahead of the wake",
                    session.session_id,
                    self._clock() - warm.opened_at,
                )
                session.conversation_id = warm.conversation_id or session.session_id
                return session
        # One client for the mint and the session: one TLS handshake per call, not two.
        http = new_http_client()
        try:
            conversation = await mint_device_conversation(
                self.base_url,
                self.api_key,
                self.agent_id,
                timezone=detect_timezone(self.timezone),
                utc_offset_minutes=utc_offset_minutes(),
                tools=tools,
                context=context,
                http=http,
            )
        except BaseException:
            await http.close()
            raise
        logger.info("Minted conversation %s", conversation.id)
        # The mint already carries the tools and context; only a session opened ahead of the
        # wake sends them again at connect, where they replace the mint's.
        session = await join_device_session(
            self.base_url,
            conversation.client_token,
            connection_factory=self._connection_factory,
            http=http,
            relay=self.relay,
        )
        session.conversation_id = conversation.id or session.session_id
        return session

    async def open_ahead(self) -> OpenedSession:
        """Mint a conversation and open its session, without starting the agent."""
        tools = self.registry.session_entries() if self.session_tools else None
        context = await self._context_text()
        http = new_http_client()
        try:
            conversation = await mint_device_conversation(
                self.base_url,
                self.api_key,
                self.agent_id,
                timezone=detect_timezone(self.timezone),
                utc_offset_minutes=utc_offset_minutes(),
                tools=tools,
                context=context,
                http=http,
            )
        except BaseException:
            await http.close()
            raise
        # Opened ahead of the wake word: no connect soon, so no agent VM is reserved for it.
        sent = self._clock()  # the session token's hour runs from the request
        opened = await open_device_session(
            self.base_url, conversation.client_token, http=http, prewarm=False
        )
        opened.opened_at = sent
        opened.conversation_id = conversation.id or opened.session_id
        return opened

    def warm_max_age_secs(self) -> float:
        """How old a session opened ahead may be and still carry a call: one of
        ``max_call_secs`` must end inside its session token's hour."""
        return min(
            WARM_SESSION_MAX_AGE_SECS,
            SESSION_TOKEN_SECS - self.max_call_secs - WARM_SESSION_CALL_MARGIN_SECS,
        )

    def _warm_age(self, session: OpenedSession) -> float:
        return self._clock() - session.opened_at

    def _take_warm(self) -> OpenedSession | None:
        """The session opened ahead, if one is young enough to carry a call; it is the
        caller's now. An open still running is left to finish and is ended."""
        if self._warm_task is not None:
            self._warm_task.cancel()
            self._warm_task = None
        warm, self._warm = self._warm, None
        if warm is None:
            return None
        if self._warm_age(warm) >= self.warm_max_age_secs():
            self._end_in_background(warm)
            return None
        return warm

    def _retain(self, task: asyncio.Task[Any]) -> None:
        self._background.add(task)
        task.add_done_callback(self._background.discard)

    def _end_in_background(self, session: OpenedSession) -> None:
        self._retain(asyncio.create_task(session.end(), name="roark-warm-end"))

    def _end_if_opened(self, task: asyncio.Task[OpenedSession]) -> None:
        if not task.cancelled() and task.exception() is None:
            self._end_in_background(task.result())

    async def _open_retained(self) -> OpenedSession:
        """open_ahead in a task of its own. It is never cancelled: Roark may already hold the
        session (and a device slot) when the response is still on its way, and only its id can
        end it. If the waiter is cancelled, the session is ended once the open finishes."""
        task = asyncio.create_task(self.open_ahead(), name="roark-warm-open")
        self._retain(task)
        try:
            return await asyncio.shield(task)
        except asyncio.CancelledError:
            task.add_done_callback(self._end_if_opened)
            raise

    def _keep_warm(self) -> None:
        """While idle: have a session opened ahead of the wake (warm_session).

        Not while the edge link is up or making its first connect (persistent mode): a warm
        session holds a device slot, and the edge's wake needs one too.
        """
        if not self.warm_session or (self._warm_task is not None and not self._warm_task.done()):
            return
        if self._edge is not None and (self._edge.connected or self._edge.status == "connecting"):
            return
        self._warm_task = asyncio.create_task(self._warm_loop(), name="roark-warm")

    async def _warm_loop(self) -> None:
        while not self._stopping.is_set():
            current = self._warm
            if current is not None:
                # Until shortly before its limit: then open the next while it still serves.
                left = self.warm_max_age_secs() - self._warm_age(current)
                if left > WARM_SESSION_REROLL_LEAD_SECS:
                    await self._warm_sleep(left - WARM_SESSION_REROLL_LEAD_SECS)
                    continue
            try:
                opened = await self._open_retained()
            except asyncio.CancelledError:
                raise
            except Exception as e:  # any failure: log it, wait, try again
                logger.warning(
                    "Could not open a session ahead of the wake (%s); trying again in %.0f s",
                    describe(e) if isinstance(e, RoarkApiError | SessionJoinError) else repr(e),
                    WARM_SESSION_RETRY_SECS,
                )
                if current is not None and self._warm is current:
                    # Past its limit by the next try: give it back now.
                    if (
                        self._warm_age(current) + WARM_SESSION_RETRY_SECS
                        >= self.warm_max_age_secs()
                    ):
                        self._warm = None
                        self._end_in_background(current)
                await self._warm_sleep(WARM_SESSION_RETRY_SECS)
                continue
            stale, self._warm = self._warm, opened
            if stale is not None:
                self._end_in_background(stale)
            logger.info("Session %s open, ready for the wake word", opened.session_id)

    async def _drop_warm(self) -> None:
        if self._warm_task is not None:
            self._warm_task.cancel()
            with contextlib.suppress(BaseException):
                await self._warm_task
            self._warm_task = None
        warm, self._warm = self._warm, None
        if warm is not None:
            await warm.end()
        # Opens still running end their session when they finish; ends still running finish.
        loop = asyncio.get_running_loop()
        deadline = loop.time() + WARM_EXIT_WAIT_SECS
        while self._background:
            left = deadline - loop.time()
            if left <= 0:
                logger.warning(
                    "%d session open or end still running at exit; its slot frees when "
                    "the session token expires",
                    len(self._background),
                )
                break
            await asyncio.wait(set(self._background), timeout=left)

    def conversation_url(self, conversation_id: str | None) -> str | None:
        """The conversation's transcript in the Roark app, or None when the app is not known."""
        return conversation_url(self.app_url, conversation_id)

    async def connect_with_retry(self) -> DeviceSession:
        """``connect`` with backoff on transient failures. Raises the last error."""
        attempt = 0
        while True:
            attempt += 1
            try:
                return await self.connect()
            except (RoarkApiError, SessionJoinError) as e:
                if not e.retryable:
                    raise
                if attempt >= self.connect_attempts or self._stopping.is_set():
                    raise
                retry_after = e.retry_after if isinstance(e, RoarkApiError) else None
                delay = self.backoff.delay(attempt, retry_after=retry_after)
                logger.warning(
                    "Starting the call failed (%s); retry %d of %d in %.1fs",
                    e,
                    attempt,
                    self.connect_attempts - 1,
                    delay,
                )
                await self._sleep(delay)

    async def talk(self, audio: AudioIO | None = None) -> CallResult:
        """Start one call now (no wake word), run it to its end, and end the session."""
        audio = audio or self._require_audio()
        if not self._running:
            # Called on its own, not from run(): open the audio for this one call.
            await audio.start()
            try:
                return await self._talk(audio)
            finally:
                await self._set_state(DeviceState.STOPPED)
                with contextlib.suppress(Exception):
                    await audio.stop()
        # Full duplex sends from the wake on, without the frames before it.
        return await self._talk(audio, heard=list(self._pre_wake) if self.half_duplex else ())

    async def _talk(self, audio: AudioIO, heard: Sequence[Any] = ()) -> CallResult:
        self._end_requested = False
        await self._set_state(DeviceState.CONNECTING)
        gate = self._gate or MicGate(audio, self.half_duplex)
        preroll = None
        if self.preroll_secs > 0:
            preroll = SpeechBuffer(audio, self.preroll_secs, gate=gate)
            # ``heard`` starts with the frames from before the wake.
            pre_wake = len(self._pre_wake) if self.half_duplex and heard else 0
            preroll.start(heard, pre_wake=pre_wake)
        try:
            session = await self.connect_with_retry()
        except BaseException:
            if preroll is not None:
                await preroll.take()
            raise
        try:
            await self._set_state(DeviceState.IN_CALL)
            self._call = Call(
                session,
                audio,
                tools=self.registry,
                on_event=self.on_event,
                half_duplex=self.half_duplex,
                silence_timeout_secs=self.silence_timeout_secs,
                max_call_secs=self.max_call_secs,
                stop_phrases=self.stop_phrases,
                preroll=preroll,
                gate=gate,
            )
            if self._stopping.is_set():
                self._call.stop()
            elif self._end_requested:
                # end_call() while the call was still starting: it ends as soon as it exists.
                self._call.stop(EndReason.ENDED_BY_DEVICE)
            await self._notify(self.on_call_started, session)
            result = await self._call.run()
        finally:
            self._call = None
            if preroll is not None:
                await preroll.take()  # the call ended before its audio was up
            await session.end()
        result = dataclasses.replace(
            result,
            conversation_id=session.conversation_id,
            url=self.conversation_url(session.conversation_id),
        )
        if (
            result.reason == EndReason.CONNECT_TIMEOUT
            and session.relayed is False
            and self.relay == RELAY_UDP
        ):
            # No relay candidate, and no direct path either: most likely UDP is blocked here.
            self.relay = RELAY_TLS
            logger.warning(
                "The call could not connect, and its answer had no relay candidate: later "
                "calls use the TLS relay (UDP looks blocked on this network)"
            )
        logger.info(
            "Call %s ended: %s after %.0fs",
            result.conversation_id,
            result.reason,
            result.duration_secs,
        )
        await self._notify(self.on_call_ended, result)
        return result

    # --- persistent mode ------------------------------------------------------------------------

    def _start_edge(self) -> None:
        if not self.persistent or self._edge_task is not None:
            return
        device_id = self.device_id or default_device_id()
        self.device_id = device_id
        tickets = self._edge_tickets
        if tickets is None:

            async def tickets() -> Any:
                return await claim_connection(self.base_url, self.api_key, self.agent_id, device_id)

        self._edge = EdgeLink(tickets, device_id=device_id, on_change=self._on_edge_change)
        if self.session_tools:
            self._edge.tools_source = self.registry.session_entries
        self._edge_task = asyncio.create_task(self._edge.run(), name="roark-edge")

    def _on_edge_change(self, connected: bool) -> None:
        """The link came up: give back the warm session's slot. It went down: warm one if idle."""
        if not self.warm_session:
            return
        if connected:
            if self._warm_task is not None:
                self._warm_task.cancel()
                self._warm_task = None
            warm, self._warm = self._warm, None
            if warm is not None:
                self._end_in_background(warm)
        elif self._running and self.state == DeviceState.IDLE:
            self._keep_warm()

    async def _stop_edge(self) -> None:
        if self._edge is not None:
            self._edge.stop()
        if self._edge_task is not None:
            with contextlib.suppress(BaseException):
                await asyncio.wait_for(self._edge_task, 10.0)
        self._edge = self._edge_task = None

    async def _talk_any(self, audio: AudioIO) -> CallResult:
        """A call after the wake: on the edge when it is up, the usual way otherwise."""
        link = self._edge
        if link is None:
            return await self.talk(audio)
        if not link.connected:
            self.fallback_reason = link.fallback_reason
            logger.warning("Edge not available (%s): the usual call path", self.fallback_reason)
            if link.unresponsive:
                link.recycle(self.fallback_reason)
            return await self.talk(audio)
        self.fallback_reason = None
        try:
            return await self._talk_edge(audio, link)
        except EdgeFallbackError as f:
            self.fallback_reason = f.reason
            logger.warning(
                "The edge did not take the wake (%s): the usual call path, with the %.1f s heard",
                f.reason,
                len(f.heard) * 0.02,
            )
            # on_state hears of the fallback: CONNECTING again, with fallback_reason set.
            await self._set_state(DeviceState.CONNECTING, again=True)
            return await self._talk(audio, heard=f.heard)

    async def _talk_edge(self, audio: AudioIO, link: EdgeLink) -> CallResult:
        self._end_requested = False
        await self._set_state(DeviceState.CONNECTING)
        tools = self.registry.session_entries() if self.session_tools else None

        async def acked(session: Any) -> None:
            await self._set_state(DeviceState.IN_CALL)
            await self._notify(self.on_call_started, session)

        # Made before the context is fetched, so stop() and end_call() meanwhile reach it: it
        # then ends without sending the wake.
        call = EdgeConversation(
            link,
            audio,
            tools=self.registry,
            on_event=self.on_event,
            on_acked=acked,
            half_duplex=self.half_duplex,
            gate=self._gate,
            silence_timeout_secs=self.silence_timeout_secs,
            max_call_secs=self.max_call_secs,
            stop_phrases=self.stop_phrases,
            wake_ack_secs=self.edge_wake_ack_secs,
        )
        self._edge_call = call
        try:
            if self._stopping.is_set():
                call.stop()
            elif self._end_requested:
                call.stop(EndReason.ENDED_BY_DEVICE)
            context = await self._context_text() if self.context is not None else None
            result = await call.run(
                list(self._pre_wake),
                context=context,
                tools=tools,
                timezone=detect_timezone(self.timezone),
                utc_offset_minutes=utc_offset_minutes(),
            )
        except EdgeRefusedError as e:
            raise RoarkApiError(f"the edge refused the call ({e})", step="edge wake") from e
        finally:
            self._edge_call = None
        if self._end_requested and result.reason == EndReason.STOPPED:
            result = dataclasses.replace(result, reason=EndReason.ENDED_BY_DEVICE)
        result = dataclasses.replace(result, url=self.conversation_url(result.conversation_id))
        logger.info(
            "Edge call %s ended: %s after %.0fs",
            result.conversation_id,
            result.reason,
            result.duration_secs,
        )
        await self._notify(self.on_call_ended, result)
        return result

    # --- the loop -------------------------------------------------------------------------------

    def stop(self) -> None:
        """End any call and leave ``run``.

        Call it from the event loop's thread. From another thread, use
        ``loop.call_soon_threadsafe(device.stop)``.
        """
        self._stopping.set()
        if self._call is not None:
            self._call.stop()
        if self._edge_call is not None:
            self._edge_call.stop()

    def end_call(self) -> bool:
        """End the call in progress, or the one starting, and keep ``run`` going.

        The run loop goes back to listening for the wake word, as after any other
        call, but plays no end tone. The call ends as ``EndReason.ENDED_BY_DEVICE``,
        so ``on_call_ended`` can tell it from ``stop()``. A call that is still
        starting (minting, joining, retrying) ends as soon as it is up. For a stop
        button, or a device that ends calls on its own clock. Returns whether there
        was a call to end.

        Call it from the event loop's thread. From another thread, use
        ``loop.call_soon_threadsafe(device.end_call)``.
        """
        if self._call is not None:
            self._call.stop(EndReason.ENDED_BY_DEVICE)
            return True
        if self._edge_call is not None:
            self._edge_call.stop(EndReason.ENDED_BY_DEVICE)
            return True
        if self.state == DeviceState.CONNECTING:
            self._end_requested = True
            return True
        return False

    def trigger(self) -> bool:
        """Start a call as if the wake word had been heard: a button, a tap on a screen.

        It counts only while ``run`` is listening for the wake word (``idle``) and
        returns whether it was taken. A trigger at any other time (``run`` not
        going, a call starting or in progress, its end tone playing) is dropped and
        returns False, so a tap mid-call does not start a second call when the first
        one ends. Safe to call from any thread. The wake tone plays as for a wake word.
        """
        if not (self._running and self.state == DeviceState.IDLE):
            return False
        self._trigger.set()
        return True

    async def run(self, *, once: bool = False) -> CallResult | None:
        """Listen for the wake word and hold calls until ``stop()``.

        Raises RoarkApiError on a refusal that needs a configuration change. With
        ``once``, holds a single call and returns its result; any failure to start
        it is raised. Returns None when stopped before a call.
        """
        audio = self._require_audio()
        engine = self._wake_word
        if engine is None:
            raise ConfigError("run() needs a wake_word engine (or PushToTalk)")
        self._stopping.clear()
        self._running = True
        await audio.start()
        self._start_edge()
        try:
            while not self._stopping.is_set():
                # Before idle is announced: a trigger the on_state callback sends for idle
                # must count, and nothing from before (the last call) may.
                self._trigger.clear()
                await self._set_state(DeviceState.IDLE)
                self._keep_warm()
                source = await self._wait_for_wake(audio, engine)
                if source is None:
                    break
                if source == "wake":
                    logger.info("Wake word (%s)", engine.name)
                else:
                    logger.info("Triggered")
                self._wake_tone(audio)
                try:
                    result = await self._talk_any(audio)
                except (RoarkApiError, SessionJoinError) as e:
                    self._earcon(audio, earcon.error)
                    await self._wait_for_playback(audio)
                    if once or is_config_refusal(e):
                        # The caller reports it; logging it here too would say it twice.
                        logger.debug("Could not start the call: %s", e)
                        raise
                    logger.error(describe(e))
                    continue
                if result.reason not in (EndReason.STOPPED, EndReason.ENDED_BY_DEVICE):
                    self._earcon(audio, earcon.end)
                # Let the tone play out before listening again, and drop what was heard meanwhile.
                await self._wait_for_playback(audio)
                audio.drain_input()
                if once:
                    return result
            return None
        finally:
            self._running = False
            self._gate = None
            await self._stop_edge()
            await self._drop_warm()
            await self._set_state(DeviceState.STOPPED)
            with contextlib.suppress(Exception):
                await audio.stop()

    async def _wait_for_playback(self, audio: AudioIO) -> None:
        while audio.is_playing and not self._stopping.is_set():
            await asyncio.sleep(0.05)

    async def _notify(
        self, callback: Callable[[Any], Awaitable[None] | None] | None, arg: Any
    ) -> None:
        if callback is None:
            return
        try:
            result = callback(arg)
            if asyncio.iscoroutine(result):
                await result
        except Exception:
            logger.exception("callback failed")

    async def _wait_for_wake(self, audio: AudioIO, engine: WakeWordEngine) -> str | None:
        """Wait for the wake word ("wake") or a trigger() ("trigger"); None when stopped.

        A trigger is seen at the next microphone frame (20 ms).
        """
        engine.reset()
        audio.drain_input()
        self._pre_wake.clear()
        while not self._stopping.is_set():
            frame = await audio.read()
            self._pre_wake.append(frame)
            if self._trigger.is_set():
                self._trigger.clear()
                return "trigger"
            if engine.feed(frame):
                return "wake"
        return None

    # --- helpers --------------------------------------------------------------------------------

    def _require_audio(self) -> AudioIO:
        if self._audio is None:
            from roark_device.audio.sounddevice_io import SoundDeviceAudio

            self._audio = SoundDeviceAudio()
        return self._audio

    def _wake_tone(self, audio: AudioIO) -> None:
        """Play the wake tone, with the gate that lets the person talk on through it."""
        secs = 0.0
        if self.earcons:
            tail = getattr(audio, "echo_tail_secs", DEFAULT_ECHO_TAIL_SECS)
            secs = earcon.wake().size / earcon.EARCON_RATE + tail + WAKE_TONE_SLACK_SECS
        self._gate = MicGate(audio, self.half_duplex, tone_secs=secs)
        self._earcon(audio, earcon.wake)

    def _earcon(self, audio: AudioIO, make: Callable[[], Any]) -> None:
        if self.earcons:
            audio.play(make(), earcon.EARCON_RATE)

    async def _set_state(self, state: DeviceState, *, again: bool = False) -> None:
        if state == self.state and not again:
            return
        self.state = state
        if self.on_state is not None:
            try:
                result = self.on_state(state)
                if asyncio.iscoroutine(result):
                    await result
            except Exception:
                logger.exception("on_state callback failed")
