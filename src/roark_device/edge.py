"""Persistent mode: one lasting WebRTC connection to Roark's device edge (Level 1).

The device holds a single PeerConnection to the edge for days, and conversations come and go
inside it. At the wake word the device sends ``wake`` on the data channel and starts its mic
on the track in the same tick, the detector's last 200 ms included. The edge buffers that
audio while it attaches an agent, so there is no mint, no session open and no ICE at the wake.
The contract is ``docs/DEVICE_EDGE_CONTRACT.md`` in Roark's agent service (v1).

Pieces:

- ``EdgeTicket`` and ``claim_connection``: the single-use connection token (``POST
  /v1/devices/connections``), or any other source of one (a dev token on a staging edge).
- ``EdgeLink``: the connection itself, kept up by ``run()`` with jittered backoff, a fresh
  token per attempt, and the edge's ``reconnect`` and ``close`` frames obeyed.
- ``EdgeConversation``: one wake on a link, to its ``conversation_ended``.

When the link is down, or the edge does not take the wake, RoarkDevice runs the call the
usual way (mint and join) and keeps what was heard meanwhile: the fallback.
"""

from __future__ import annotations

import asyncio
import collections
import contextlib
import fractions
import inspect
import json
import logging
import os
import random
import time
import uuid
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import aiohttp

from roark_device._version import __version__
from roark_device.audio.base import AudioIO, Pcm, dbfs, is_audible
from roark_device.audio.resample import frame_to_mono
from roark_device.call import (
    SPEECH_DBFS,
    CallResult,
    EndReason,
    EventCallback,
    _mic_track_class,
    matches_stop_phrase,
)
from roark_device.errors import RoarkApiError
from roark_device.events import ConnectedEvent, TranscriptEvent, parse_agent_event
from roark_device.signaling import _data, _request, cap_ice_gather, new_http_client
from roark_device.tools import ToolCallListener, ToolRegistry

logger = logging.getLogger(__name__)

V = 1
DATA_CHANNEL = "roark"
PING_SECS = 15.0
# The edge closes a handshake that is not done in 30 s; the device gives up a little sooner.
HANDSHAKE_TIMEOUT_SECS = 25.0
CHANNEL_OPEN_SECS = 15.0
# No wake_ack this long after the wake: the device ends the wake and falls back.
WAKE_ACK_SECS = 1.5
# The detector's last this-much goes out with the wake (the edge trims leading silence).
PRE_WAKE_SECS = 0.2
# A wake frame that cannot be sent (the channel is closing) is tried once more after this.
WAKE_RETRY_SECS = 0.3
# After the device's end, how long to wait for the edge's conversation_ended.
END_WAIT_SECS = 2.0
BACKOFF_INITIAL_SECS = 1.0
BACKOFF_MAX_SECS = 60.0
# A project not enabled for the edge (5.1 answered 403) is asked again this much later.
NOT_ENABLED_RETRY_SECS = 600.0
_FRAME_SECS = 0.02
_RTP_RATE = 48_000
_RTP_FRAME = _RTP_RATE * 20 // 1000

# conversation_ended.reason -> the device's EndReason.
_ENDED = {
    "agent_ended": EndReason.AGENT_ENDED,
    "silence_timeout": EndReason.SILENCE_TIMEOUT,
    "max_duration": EndReason.MAX_DURATION,
    "device_end": EndReason.ENDED_BY_DEVICE,
    "peer_disconnected": EndReason.CONNECTION_LOST,
    "edge_shutdown": EndReason.CONNECTION_LOST,
    "error": EndReason.ERROR,
}
# wake_rejected reasons the fallback cannot help with: the user is told (error tone) instead.
NO_FALLBACK_REJECTIONS = ("forbidden", "slot_limit")


# --- the connection token ---------------------------------------------------------------------


@dataclass(frozen=True)
class EdgeTicket:
    """What one connect needs: a single-use token, the edge's URL and the ICE servers."""

    token: str
    edge_url: str
    ice_servers: list[dict[str, Any]] = field(default_factory=list)


TicketSource = Callable[[], Awaitable[EdgeTicket] | EdgeTicket]


class EdgeNotEnabledError(Exception):
    """The project is not enabled for the edge (POST /v1/devices/connections answered 403)."""


async def claim_connection(
    base_url: str,
    api_key: str,
    agent_id: str,
    device_id: str,
    *,
    http: aiohttp.ClientSession | None = None,
) -> EdgeTicket:
    """A connection token from Roark (contract 5.1): single use, good for 60 s."""
    own = http is None
    client = http or new_http_client()
    try:
        try:
            body = await _request(
                client,
                "POST",
                f"{base_url.rstrip('/')}/v1/devices/connections",
                step="edge connection",
                ok=(200, 201),
                headers={"Authorization": f"Bearer {api_key}"},
                json={"agentId": agent_id, "deviceId": device_id},
            )
        except RoarkApiError as e:
            if e.status == 403:
                raise EdgeNotEnabledError(str(e)) from e
            raise
        data = body.get("data") if isinstance(body, dict) and "data" in body else body
        if not isinstance(data, dict):
            data = _data(body, "edge connection")
        token, url = data.get("connectionToken"), data.get("edgeUrl")
        if not isinstance(token, str) or not isinstance(url, str):
            raise RoarkApiError(
                f"unexpected edge connection body: {str(body)[:300]}",
                status=200,
                step="edge connection",
            )
        servers = data.get("iceServers")
        return EdgeTicket(token, url, servers if isinstance(servers, list) else [])
    finally:
        if own:
            await client.close()


def default_device_id(path: str | os.PathLike[str] | None = None) -> str:
    """A stable id for this device, generated once and kept in a file.

    The edge allows one connection per (project, device id): a second claim replaces the first.
    The id is not derived from the hardware. ``ROARK_DEVICE_ID`` overrides it, and
    ``ROARK_DEVICE_ID_FILE`` moves the file (default ``~/.config/roark-device/device-id``).
    """
    env = os.environ.get("ROARK_DEVICE_ID")
    if env:
        return env
    file = Path(
        path
        or os.environ.get("ROARK_DEVICE_ID_FILE")
        or Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config")
        / "roark-device"
        / "device-id"
    )
    with contextlib.suppress(OSError):
        text = file.read_text().strip()
        if text:
            return text
    new = str(uuid.uuid4())
    try:
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text(new + "\n")
    except OSError as e:
        logger.warning("Could not keep the device id in %s (%s); it changes each run", file, e)
    return new


# --- the outgoing track -----------------------------------------------------------------------


def _edge_mic_class() -> type:
    from aiortc.mediastreams import MediaStreamError, MediaStreamTrack

    mic_track = _mic_track_class()

    class EdgeMicTrack(MediaStreamTrack):
        """The mic on the lasting connection: silent (no RTP at all) between conversations.

        Each conversation gets a fresh paced track (the one calls use, see ``call.MicTrack``),
        and this one hands its frames to WebRTC with timestamps that keep running across the
        gaps, so the edge sees one stream with pauses, not a stream that restarts.
        """

        kind = "audio"

        def __init__(self) -> None:
            super().__init__()
            self._inner: Any = None
            self._opened = asyncio.Event()
            self._pts = 0
            self._last_sent: float | None = None

        @property
        def open_(self) -> bool:
            return self._inner is not None

        def open(self, pre_wake: Sequence[Pcm] = ()) -> None:
            """Start sending: the frames heard just before the wake first, then what is pushed."""
            self.close()
            inner = mic_track()
            if pre_wake:
                inner.preload(list(pre_wake))
            self._inner = inner
            self._opened.set()

        def push(self, frame: Pcm) -> None:
            if self._inner is not None:
                self._inner.push(frame)

        def close(self) -> None:
            inner, self._inner = self._inner, None
            self._opened.clear()
            if inner is not None:
                inner.stop()

        async def recv(self) -> Any:
            while True:
                if self.readyState != "live":
                    raise MediaStreamError
                inner = self._inner
                if inner is None:
                    await self._opened.wait()
                    continue
                try:
                    frame = await inner.recv()
                except MediaStreamError:
                    continue  # that conversation ended: wait for the next
                if inner is not self._inner:
                    continue
                now = time.monotonic()
                if self._last_sent is not None and now - self._last_sent > 0.1:
                    # A gap between conversations: move the clock on by it.
                    self._pts += round((now - self._last_sent) / _FRAME_SECS) * _RTP_FRAME
                self._last_sent = now
                frame.pts = self._pts
                frame.time_base = fractions.Fraction(1, _RTP_RATE)
                self._pts += _RTP_FRAME
                return frame

        def stop(self) -> None:
            self.close()
            self._opened.set()
            super().stop()

    return EdgeMicTrack


# --- the link ---------------------------------------------------------------------------------


class EdgeError(Exception):
    """The edge refused the connect (an ``error`` frame, or a close code)."""

    def __init__(self, code: str, message: str = "", close: int | None = None) -> None:
        super().__init__(f"{code}: {message}" if message else code)
        self.code = code
        self.close = close


class EdgeLink:
    """The lasting connection to the edge. ``run()`` keeps it up until ``stop()``.

    ``status`` is what a wake would find: ``connected``, ``connecting`` (first connect),
    ``reconnecting:<drain|turn_refresh|max_age|backoff>``, ``not_enabled`` or ``closed:<reason>``.
    """

    def __init__(
        self,
        tickets: TicketSource,
        *,
        device_id: str,
        rng: random.Random | None = None,
    ) -> None:
        self._tickets = tickets
        self.device_id = device_id
        self._rng = rng or random.Random()
        self.status = "connecting"
        self.connection_id: str | None = None
        self.pc: Any = None
        self.mic: Any = None
        self._channel: Any = None
        self._stopping = asyncio.Event()
        self._down = asyncio.Event()  # this connection is over
        self._down_reason = ""
        self._reconnect_after: float | None = None
        self.conversation: EdgeConversation | None = None
        self.connected_at: float | None = None
        self._tasks: list[asyncio.Task[Any]] = []

    @property
    def connected(self) -> bool:
        return (
            self.status == "connected"
            and self._channel is not None
            and self._channel.readyState == "open"
        )

    @property
    def fallback_reason(self) -> str:
        """Why a wake now cannot use the edge (``fallbackReason``)."""
        if self.status.startswith("reconnecting:") or self.status == "not_enabled":
            return "edge_" + self.status  # edge_reconnecting:<why>, edge_not_enabled
        return "edge_not_connected"

    def stop(self) -> None:
        self._stopping.set()
        self._down_reason = self._down_reason or "stopped"
        self._down.set()

    def send(self, message: dict[str, Any]) -> bool:
        channel = self._channel
        if channel is None or channel.readyState != "open":
            return False
        try:
            channel.send(json.dumps({"v": V, **message}))
        except Exception as e:  # a channel closing under us
            logger.debug("Edge send failed: %s", e)
            return False
        return True

    async def run(self) -> None:
        attempt = 0
        while not self._stopping.is_set():
            try:
                ticket = await self._ticket()
            except EdgeNotEnabledError as e:
                self.status = "not_enabled"
                logger.warning(
                    "The edge is not enabled for this project (%s); calls use the usual path", e
                )
                await self._sleep(NOT_ENABLED_RETRY_SECS)
                continue
            except Exception as e:
                attempt += 1
                await self._backoff(attempt, f"no connection token ({e})")
                continue
            try:
                await self._connect(ticket)
            except EdgeError as e:
                await self._teardown()
                if e.code == "forbidden":
                    self.status = "closed:forbidden"
                    logger.error(
                        "The edge refused this device (forbidden); calls use the usual path"
                    )
                    return
                attempt += 1
                if e.code == "draining":
                    continue  # at once: the ALB picks another task
                await self._backoff(attempt, str(e))
                continue
            except Exception as e:
                await self._teardown()
                attempt += 1
                await self._backoff(attempt, f"{type(e).__name__}: {e}")
                continue
            attempt = 0
            self.status = "connected"
            logger.info(
                "Edge connected (%s, %.1f s)",
                self.connection_id,
                time.monotonic() - (self.connected_at or 0),
            )
            await self._down.wait()
            reason = self._down_reason
            await self._teardown()
            if self._stopping.is_set():
                break
            if reason in ("revoked", "forbidden", "replaced"):
                self.status = f"closed:{reason}"
                logger.warning(
                    "The edge closed this device's connection (%s); calls use the usual path",
                    reason,
                )
                return
            if reason in ("drain", "turn_refresh", "max_age"):
                self.status = f"reconnecting:{reason}"
                delay = self._reconnect_after or 0.0
                logger.info("Edge asks to reconnect (%s) in %.1f s", reason, delay)
                await self._sleep(delay)
            else:
                attempt += 1
                await self._backoff(attempt, reason or "connection lost")
        self.status = "closed:stopped"

    async def _ticket(self) -> EdgeTicket:
        value = self._tickets()
        return await value if inspect.isawaitable(value) else value

    async def _sleep(self, secs: float) -> None:
        with contextlib.suppress(TimeoutError):
            await asyncio.wait_for(self._stopping.wait(), secs)

    async def _backoff(self, attempt: int, why: str) -> None:
        self.status = "reconnecting:backoff"
        cap = min(BACKOFF_MAX_SECS, BACKOFF_INITIAL_SECS * 2 ** (attempt - 1))
        delay = self._rng.uniform(cap / 2, cap)
        logger.warning("Edge connect failed (%s); trying again in %.1f s", why, delay)
        await self._sleep(delay)

    async def _connect(self, ticket: EdgeTicket) -> None:
        from aiortc import RTCConfiguration, RTCIceServer, RTCPeerConnection, RTCSessionDescription

        self.connected_at = time.monotonic()
        self._down.clear()
        self._down_reason = ""
        self._reconnect_after = None
        cap_ice_gather()
        servers = [
            RTCIceServer(urls=s["urls"], username=s.get("username"), credential=s.get("credential"))
            for s in ticket.ice_servers
            if isinstance(s, dict) and s.get("urls")
        ]
        pc = RTCPeerConnection(RTCConfiguration(iceServers=servers))
        self.pc = pc
        self.mic = _edge_mic_class()()
        pc.addTransceiver(self.mic, direction="sendrecv")
        channel = pc.createDataChannel(DATA_CHANNEL, ordered=True)
        opened = asyncio.Event()
        channel.on("open", opened.set)
        channel.on("message", self._on_message)
        channel.on("close", lambda: self._lost("data channel closed"))

        @pc.on("track")
        def on_track(track: Any) -> None:
            self._tasks.append(
                asyncio.create_task(self._read_agent(track), name="roark-edge-agent")
            )

        @pc.on("connectionstatechange")
        async def on_state() -> None:
            if pc.connectionState in ("failed", "closed"):
                self._lost(f"peer connection {pc.connectionState}")

        offer = await pc.createOffer()
        await pc.setLocalDescription(offer)  # gathers every candidate: no trickle
        async with asyncio.timeout(HANDSHAKE_TIMEOUT_SECS), aiohttp.ClientSession() as http:
            async with http.ws_connect(ticket.edge_url, heartbeat=None) as ws:
                await ws.send_json(
                    {
                        "type": "hello",
                        "v": V,
                        "connectionToken": ticket.token,
                        "deviceId": self.device_id,
                        "sdk": {"name": "roark-device", "version": __version__},
                    }
                )
                welcome = await self._frame(ws)
                if welcome.get("type") != "welcome":
                    raise EdgeError(
                        str(welcome.get("code") or "bad_welcome"),
                        str(welcome.get("message") or welcome),
                    )
                self.connection_id = welcome.get("deviceConnectionId")
                await ws.send_json({"type": "offer", "sdp": pc.localDescription.sdp})
                answer = await self._frame(ws)
                if answer.get("type") != "answer":
                    raise EdgeError(
                        str(answer.get("code") or "bad_answer"),
                        str(answer.get("message") or answer),
                    )
                await pc.setRemoteDescription(
                    RTCSessionDescription(sdp=answer["sdp"], type="answer")
                )
                await asyncio.wait_for(opened.wait(), CHANNEL_OPEN_SECS)
        self._channel = channel
        self._tasks.append(asyncio.create_task(self._ping(), name="roark-edge-ping"))

    async def _frame(self, ws: aiohttp.ClientWebSocketResponse) -> dict[str, Any]:
        msg = await ws.receive()
        if msg.type == aiohttp.WSMsgType.TEXT:
            with contextlib.suppress(ValueError):
                data = json.loads(msg.data)
                if isinstance(data, dict):
                    return data
            raise EdgeError("bad_frame", str(msg.data)[:200])
        if msg.type in (
            aiohttp.WSMsgType.CLOSE,
            aiohttp.WSMsgType.CLOSED,
            aiohttp.WSMsgType.CLOSING,
        ):
            code = ws.close_code
            names = {
                4001: "token_invalid",
                4003: "forbidden",
                4009: "device_limit",
                4013: "draining",
                4400: "bad_request",
                4500: "internal",
            }
            raise EdgeError(names.get(code or 0, "closed"), str(msg.extra or ""), close=code)
        raise EdgeError("bad_frame", f"{msg.type}")

    def _lost(self, why: str) -> None:
        if not self._down.is_set():
            self._down_reason = self._down_reason or why
            self._down.set()
            if self.conversation is not None:
                self.conversation.on_link_lost(why)

    async def _teardown(self) -> None:
        self.status = "reconnecting:backoff" if not self._stopping.is_set() else "closed:stopped"
        channel, self._channel = self._channel, None
        for task in self._tasks:
            task.cancel()
        for task in self._tasks:
            with contextlib.suppress(BaseException):
                await task
        self._tasks = []
        if self.mic is not None:
            with contextlib.suppress(Exception):
                self.mic.stop()
        if channel is not None:
            with contextlib.suppress(Exception):
                channel.close()
        if self.pc is not None:
            with contextlib.suppress(Exception):
                await asyncio.wait_for(self.pc.close(), 5.0)
        self.pc = None

    async def _ping(self) -> None:
        while True:
            self.send({"type": "ping", "ts": int(time.time() * 1000)})
            await asyncio.sleep(PING_SECS)

    def _on_message(self, raw: Any) -> None:
        if isinstance(raw, bytes):
            raw = raw.decode("utf-8", "replace")
        try:
            data = json.loads(raw) if isinstance(raw, str) else None
        except ValueError:
            return
        if not isinstance(data, dict) or not isinstance(data.get("type"), str):
            return
        kind = data["type"]
        if kind == "pong":
            return
        if kind == "reconnect":
            after = data.get("after_ms")
            self._reconnect_after = (after / 1000.0) if isinstance(after, int | float) else 0.0
            self._down_reason = str(data.get("reason") or "drain")
            self._down.set()  # only sent while idle
            return
        if kind == "close":
            self._down_reason = str(data.get("reason") or "closed")
            self._down.set()
            if self.conversation is not None:
                self.conversation.on_link_lost(self._down_reason)
            return
        if self.conversation is not None:
            self.conversation.on_frame(data)

    async def _read_agent(self, track: Any) -> None:
        while True:
            try:
                frame = await track.recv()
            except Exception:
                return
            conv = self.conversation
            if conv is not None and frame is not None:
                conv.on_agent_audio(frame)


# --- one conversation -------------------------------------------------------------------------


class EdgeFallbackError(Exception):
    """The edge did not take the wake: run the call the usual way, with what was heard."""

    def __init__(self, reason: str, heard: list[Pcm]) -> None:
        super().__init__(reason)
        self.reason = reason
        self.heard = heard


class EdgeRefusedError(Exception):
    """The edge refused the wake in a way the fallback cannot fix (forbidden, slot_limit)."""


@dataclass
class EdgeSession:
    """The edge conversation, shaped enough like a DeviceSession for on_call_started."""

    session_id: str
    conversation_id: str | None = None
    path: str = "edge"


class EdgeConversation:
    def __init__(
        self,
        link: EdgeLink,
        audio: AudioIO,
        *,
        tools: ToolRegistry,
        on_event: EventCallback | None,
        on_acked: Callable[[EdgeSession], Awaitable[None]] | None = None,
        half_duplex: bool,
        silence_timeout_secs: float,
        max_call_secs: float,
        stop_phrases: Sequence[str],
        speech_dbfs: float = SPEECH_DBFS,
    ) -> None:
        self.link = link
        self.audio = audio
        self.tools = tools
        self.on_event = on_event
        self.on_acked = on_acked
        self.half_duplex = half_duplex
        self.silence_timeout_secs = silence_timeout_secs
        self.max_call_secs = max_call_secs
        self.stop_phrases = list(stop_phrases)
        self.speech_dbfs = speech_dbfs
        self.wake_id = str(uuid.uuid4())
        self.session: EdgeSession | None = None
        self.t_wake = 0.0
        self.t_acked: float | None = None
        self.t_started: float | None = None
        self.t_first_audio: float | None = None
        self._acked = asyncio.Event()
        self._done = asyncio.Event()
        self._reason: str | None = None
        self._detail: str | None = None
        self._rejected: dict[str, Any] | None = None
        self._pending_reason: str | None = None  # the device's own end, until the edge confirms
        self._last_activity = 0.0
        self._listener = ToolCallListener(tools, self._send_tool_result)
        self._heard: collections.deque[Pcm] | None = collections.deque(maxlen=int(10 / _FRAME_SECS))
        self._tasks: list[asyncio.Task[Any]] = []

    # --- driven by the link ---

    def on_frame(self, data: dict[str, Any]) -> None:
        kind = data["type"]
        wake_id = data.get("wakeId")
        if kind == "wake_ack" and wake_id == self.wake_id:
            self.t_acked = time.monotonic()
            self.session = EdgeSession(
                str(data.get("sessionId") or data.get("conversationId") or self.wake_id),
                data.get("conversationId"),
            )
            self._acked.set()
        elif kind == "wake_rejected" and wake_id == self.wake_id:
            self._rejected = data
            self._acked.set()
        elif kind == "conversation_started" and wake_id == self.wake_id:
            self.t_started = time.monotonic()
            logger.info(
                "Edge conversation %s started %.0f ms after the wake",
                data.get("conversationId"),
                1000 * (self.t_started - self.t_wake),
            )
            self._emit({"type": "connected", "transport": "edge", "sampleRate": 16000})
        elif kind == "conversation_ended":
            if wake_id in (None, self.wake_id):
                reason = str(data.get("reason") or "agent_ended")
                self._finish(
                    _ENDED.get(reason, EndReason.AGENT_ENDED), data.get("detail") or reason
                )
        elif self._listener.on_message(data):
            self._touch()
        else:
            if kind == "transcript" and data.get("role") == "user":
                self._touch()
            self._emit(data)

    def on_agent_audio(self, frame: Any) -> None:
        if self._done.is_set() or not self._acked.is_set():
            return
        pcm, rate = frame_to_mono(frame)
        if pcm.size and is_audible(pcm):
            if self.t_first_audio is None:
                self.t_first_audio = time.monotonic()
            self._touch()
        self.audio.play(pcm, rate)

    def on_link_lost(self, why: str) -> None:
        if not self._acked.is_set():
            self._acked.set()  # a waiting wake falls back
        self._finish(EndReason.CONNECTION_LOST, why)

    # --- the conversation ---

    async def run(
        self,
        pre_wake: Sequence[Pcm] = (),
        *,
        context: str | None = None,
        tools: list[dict[str, Any]] | None = None,
        timezone: str | None = None,
        utc_offset_minutes: int | None = None,
    ) -> CallResult:
        """Wake, hold the conversation to its end. Raises EdgeFallbackError when the edge does not
        take the wake (the caller runs the usual path), EdgeRefusedError when it must not."""
        self.t_wake = time.monotonic()
        self._touch()
        self.link.conversation = self
        wake: dict[str, Any] = {
            "type": "wake",
            "wakeId": self.wake_id,
            "ts": int(time.time() * 1000),
        }
        if context:
            wake["context"] = context
        if tools:
            wake["tools"] = tools
        if timezone:
            wake["timezone"] = timezone
        if utc_offset_minutes is not None:
            wake["utcOffsetMinutes"] = utc_offset_minutes
        mic = self.link.mic
        for frame in pre_wake:
            self._keep(frame)
        try:
            # The wake and the mic in the same tick: the edge buffers until the agent is live.
            sent = self.link.send(wake)
            mic.open(pre_wake)
            self._tasks.append(
                asyncio.create_task(self._send_microphone(mic), name="roark-edge-mic")
            )
            if not sent:
                await asyncio.sleep(WAKE_RETRY_SECS)
                if not self.link.send(wake):
                    raise EdgeFallbackError("edge_error", self._take_heard())
            try:
                await asyncio.wait_for(self._acked.wait(), WAKE_ACK_SECS)
            except TimeoutError:
                self.link.send({"type": "end", "wakeId": self.wake_id})
                raise EdgeFallbackError("wake_timeout", self._take_heard()) from None
            if self._rejected is not None:
                reason = str(self._rejected.get("reason") or "unavailable")
                if reason in NO_FALLBACK_REJECTIONS:
                    raise EdgeRefusedError(reason)
                raise EdgeFallbackError(f"wake_rejected:{reason}", self._take_heard())
            if self._done.is_set() and self.session is None:
                raise EdgeFallbackError("edge_not_connected", self._take_heard())
            self._heard = None  # the edge has it now
            logger.info(
                "Edge took the wake (conversation %s) in %.0f ms",
                self.session.conversation_id if self.session else None,
                1000 * ((self.t_acked or self.t_wake) - self.t_wake),
            )
            if self.on_acked is not None and self.session is not None:
                await self.on_acked(self.session)
            self._tasks.append(asyncio.create_task(self._watch(), name="roark-edge-watch"))
            await self._done.wait()
            if self._reason == EndReason.AGENT_ENDED:
                deadline = time.monotonic() + 4.0
                while self.audio.is_playing and time.monotonic() < deadline:
                    await asyncio.sleep(0.05)
        finally:
            await self._close()
        return CallResult(
            reason=self._reason or EndReason.ERROR,
            session_id=self.session.session_id if self.session else self.wake_id,
            duration_secs=time.monotonic() - self.t_wake,
            connected=self.session is not None,
            detail=self._detail,
            conversation_id=self.session.conversation_id if self.session else None,
        )

    def stop(self, reason: str = EndReason.STOPPED) -> None:
        """End it from the device side (``end``); the edge confirms with conversation_ended."""
        if self._done.is_set():
            return
        self.link.send(
            {
                "type": "end",
                "wakeId": self.wake_id,
                "reason": "stop_phrase" if reason == EndReason.STOP_PHRASE else "user_end",
            }
        )
        self.link.mic.close()  # the edge stops forwarding at once; so does the device
        if not self._acked.is_set():
            self._acked.set()
        if self._pending_reason is None:
            self._pending_reason = reason
            asyncio.get_running_loop().call_later(END_WAIT_SECS, self._finish, reason, None)

    def _finish(self, reason: str, detail: str | None) -> None:
        if self._reason is None:
            self._reason = self._pending_reason or reason
            self._detail = detail
            logger.info(
                "Edge conversation ending: %s%s", self._reason, f" ({detail})" if detail else ""
            )
        self._done.set()

    async def _close(self) -> None:
        self.link.mic.close()
        if self.link.conversation is self:
            self.link.conversation = None
        for task in self._tasks:
            task.cancel()
        for task in self._tasks:
            with contextlib.suppress(BaseException):
                await task
        await self._listener.close()

    def _send_tool_result(self, message: dict[str, Any]) -> None:
        if not self.link.send(message):
            logger.warning(
                "Could not send the result of tool call %s: the edge link is down",
                message.get("id"),
            )

    def _touch(self) -> None:
        self._last_activity = time.monotonic()

    def _keep(self, frame: Pcm) -> None:
        if self._heard is not None:
            self._heard.append(frame)

    def _take_heard(self) -> list[Pcm]:
        heard, self._heard = list(self._heard or ()), None
        return heard

    async def _send_microphone(self, mic: Any) -> None:
        quiet = None
        while True:
            frame = await self.audio.read()
            self._keep(frame)
            if self.half_duplex and self.audio.is_playing:
                if quiet is None:
                    quiet = frame * 0
                mic.push(quiet)
                continue
            if dbfs(frame) > self.speech_dbfs:
                self._touch()
            mic.push(frame)

    async def _watch(self) -> None:
        while not self._done.is_set():
            await asyncio.sleep(0.25)
            now = time.monotonic()
            if now - self.t_wake > self.max_call_secs:
                self.stop(EndReason.MAX_DURATION)
            elif self.audio.is_playing:
                self._touch()
            elif now - self._last_activity > self.silence_timeout_secs:
                self.stop(EndReason.SILENCE_TIMEOUT)

    def _emit(self, data: dict[str, Any]) -> None:
        event = parse_agent_event(data)
        if event is None:
            return
        if isinstance(event, TranscriptEvent) and event.is_user and event.final:
            if matches_stop_phrase(event.text, self.stop_phrases):
                self.stop(EndReason.STOP_PHRASE)
        if self.on_event is None:
            return
        try:
            result = self.on_event(event)
            if inspect.isawaitable(result):
                self._tasks.append(asyncio.ensure_future(result))
        except Exception:
            logger.exception("on_event callback failed")


__all__ = [
    "ConnectedEvent",
    "EdgeConversation",
    "EdgeFallbackError",
    "EdgeLink",
    "EdgeNotEnabledError",
    "EdgeRefusedError",
    "EdgeSession",
    "EdgeTicket",
    "claim_connection",
    "default_device_id",
]
