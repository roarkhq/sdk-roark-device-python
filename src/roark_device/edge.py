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
import hashlib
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
# Two pings in a row with no pong: the link is dead even if ICE has not noticed; recycle it.
PONG_MISSES = 2
# A ping this old with no pong at a wake: the wake does not wait for the edge, it falls back.
PONG_STALE_SECS = 5.0
# The edge closes a handshake that is not done in 30 s; the device gives up a little sooner.
HANDSHAKE_TIMEOUT_SECS = 25.0
CHANNEL_OPEN_SECS = 15.0
# No wake_ack this long after the wake: the device ends the wake and falls back. Alpha acks in
# 0.7-0.9 s against an edge that itself may wait on customer-api; a false timeout costs a cold
# fallback (~4 s), a true one only this wait. RoarkDevice(edge_wake_ack_secs=...).
WAKE_ACK_SECS = 3.0
# The detector's last this-much goes out with the wake (the edge trims leading silence).
PRE_WAKE_SECS = 0.2
# A wake frame that cannot be sent (the channel is closing) is tried once more after this.
WAKE_RETRY_SECS = 0.3
# After the device's end, how long to wait for the edge's conversation_ended.
END_WAIT_SECS = 2.0
BACKOFF_INITIAL_SECS = 1.0
BACKOFF_MAX_SECS = 60.0
# The backoff starts over only after a link has stayed up this long: an edge that accepts and
# drops at once is retried on the growing backoff, not every second with a fresh token.
STABLE_SECS = 60.0
# A project not enabled for the edge (5.1 answered 403) is asked again this much later, and a
# device the edge refused (forbidden) this much later; each randomised by +-20%, so a fleet
# refused together does not retry together.
NOT_ENABLED_RETRY_SECS = 600.0
FORBIDDEN_RETRY_SECS = 3600.0
RETRY_JITTER = 0.2
# Repeated connect failures are logged at warning level this often at most (debug otherwise).
BACKOFF_LOG_SECS = 300.0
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
# reconnect{reason}: the edge asks for a fresh connection; close{reason}: it ends this device's.
RECONNECT_REASONS = ("drain", "turn_refresh", "max_age")
CLOSE_REASONS = ("revoked", "forbidden", "replaced")

Clock = Callable[[], float]
Sleep = Callable[[float], Awaitable[None]]
# An edge whose welcome lists this takes the tools ahead of the wake (device_config), so the
# wake carries only their hash: a 20 KB wake needs several round trips on an idle association.
FEATURE_DEVICE_CONFIG = "device_config"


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


def _device_id_files() -> list[Path]:
    """Where the device id is kept, most preferred first: a writable state directory."""
    files: list[Path] = []
    if os.environ.get("ROARK_DEVICE_ID_FILE"):
        files.append(Path(os.environ["ROARK_DEVICE_ID_FILE"]))
    state = os.environ.get("STATE_DIRECTORY")  # systemd's StateDirectory= (first of a list)
    if state:
        files.append(Path(state.split(":")[0]) / "device-id")
    home_state = os.environ.get("XDG_STATE_HOME") or Path.home() / ".local" / "state"
    files.append(Path(home_state) / "roark-device" / "device-id")
    cache = os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache"
    files.append(Path(cache) / "roark-device" / "device-id")  # a read-only home's last resort
    return files


def default_device_id(path: str | os.PathLike[str] | None = None) -> str:
    """A stable id for this device, generated once and kept in a file.

    The edge allows one connection per (project, device id): a second claim replaces the first,
    so the id must survive restarts. It is not derived from the hardware. ``ROARK_DEVICE_ID``
    sets it. Otherwise it is kept in ``ROARK_DEVICE_ID_FILE``, else systemd's
    ``$STATE_DIRECTORY/device-id``, else ``$XDG_STATE_HOME/roark-device/device-id`` (default
    ``~/.local/state``), else under ``$XDG_CACHE_HOME`` when the others cannot be written.
    """
    env = os.environ.get("ROARK_DEVICE_ID")
    if env:
        return env
    files = [Path(path)] if path else _device_id_files()
    for file in files:
        with contextlib.suppress(OSError):
            text = file.read_text().strip()
            if text:
                return text
    new = str(uuid.uuid4())
    for file in files:
        try:
            file.parent.mkdir(parents=True, exist_ok=True)
            file.write_text(new + "\n")
            return new
        except OSError as e:
            logger.debug("Could not keep the device id in %s (%s)", file, e)
    logger.warning(
        "Could not keep the device id in %s; it changes each run (set ROARK_DEVICE_ID)",
        ", ".join(str(f) for f in files),
    )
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
    ``on_change(connected)`` is called at each change of status.
    """

    def __init__(
        self,
        tickets: TicketSource,
        *,
        device_id: str,
        rng: random.Random | None = None,
        clock: Clock = time.monotonic,
        sleep: Sleep = asyncio.sleep,
        ping_secs: float = PING_SECS,
        stable_secs: float = STABLE_SECS,
        on_change: Callable[[bool], None] | None = None,
    ) -> None:
        self._tickets = tickets
        self.device_id = device_id
        self._rng = rng or random.Random()
        self._clock = clock
        self._sleep_for = sleep
        self.ping_secs = ping_secs
        self.stable_secs = stable_secs
        self.on_change = on_change
        self.status = "connecting"
        self.connection_id: str | None = None
        self.pc: Any = None
        self.mic: Any = None
        self._channel: Any = None
        self._stopping = asyncio.Event()
        self._down = asyncio.Event()  # this connection is over
        self._down_reason = ""
        self._reconnect: tuple[float, str] | None = None  # (when, why): the edge's reconnect
        self.conversation: EdgeConversation | None = None
        self.connected_at: float | None = None  # when the current connection came up
        self._unanswered = 0  # pings since the last pong
        self._ping_at: float | None = None
        self._tasks: list[asyncio.Task[Any]] = []
        self._failures = 0
        self._failure_logged_at: float | None = None
        # What the edge's welcome advertised, and the tools hash it holds for this connection.
        self.features: set[str] = set()
        self._tools_hash: str | None = None
        # The session tools to keep on the edge (device_config), read at each connect.
        self.tools_source: Callable[[], list[dict[str, Any]] | None] | None = None

    @property
    def device_config(self) -> bool:
        """The edge takes the tools ahead of the wake."""
        return FEATURE_DEVICE_CONFIG in self.features

    def push_tools(self, tools: list[dict[str, Any]]) -> str | None:
        """Keep these tools on the edge (device_config) and return their hash for the wake.

        Sent only when they differ from what this connection already holds. The hash is the
        SHA-256 of the exact bytes of the tools array in the frame, so the edge can check it on
        the bytes it got. None when the edge does not take device_config or the send failed.
        """
        if not self.device_config:
            return None
        array = json.dumps(tools, separators=(",", ":"))
        digest = hashlib.sha256(array.encode("utf-8")).hexdigest()
        if digest == self._tools_hash:
            return digest
        frame = f'{{"v":{V},"type":"device_config","toolsHash":"{digest}","tools":{array}}}'
        if not self.send_raw(frame):
            return None
        self._tools_hash = digest
        logger.debug("Sent device_config: %d tools, %d bytes", len(tools), len(frame))
        return digest

    def forget_tools(self) -> None:
        """The edge says it does not hold our tools (tools_unknown): resend them next time."""
        self._tools_hash = None

    @property
    def connected(self) -> bool:
        return (
            self.status == "connected"
            and self._channel is not None
            and self._channel.readyState == "open"
            and not self.unresponsive
        )

    @property
    def unresponsive(self) -> bool:
        """The last ping has gone unanswered for PONG_STALE_SECS: the edge is not there."""
        return (
            self._unanswered > 0
            and self._ping_at is not None
            and self._clock() - self._ping_at > min(PONG_STALE_SECS, self.ping_secs)
        )

    @property
    def fallback_reason(self) -> str:
        """Why a wake now cannot use the edge (``fallbackReason``)."""
        if self.status.startswith("reconnecting:") or self.status == "not_enabled":
            return "edge_" + self.status  # edge_reconnecting:<why>, edge_not_enabled
        if self.status == "connected" and self.unresponsive:
            return "edge_unresponsive"
        return "edge_not_connected"

    def stop(self) -> None:
        self._stopping.set()
        self._go_down("stopped")

    def recycle(self, why: str) -> None:
        """Drop this connection and make a fresh one (an edge that stopped answering)."""
        if self.status == "connected":
            logger.warning("Edge link recycled: %s", why)
            self._go_down(why)

    def send(self, message: dict[str, Any]) -> bool:
        return self.send_raw(json.dumps({"v": V, **message}))

    def send_raw(self, text: str) -> bool:
        channel = self._channel
        if channel is None or channel.readyState != "open":
            return False
        try:
            channel.send(text)
        except Exception as e:  # a channel closing under us
            logger.debug("Edge send failed: %s", e)
            return False
        return True

    async def run(self) -> None:
        attempt = 0
        drained = False  # the last connect was refused as draining
        while not self._stopping.is_set():
            try:
                ticket = await self._ticket()
            except EdgeNotEnabledError as e:
                self._set_status("not_enabled")
                logger.warning(
                    "The edge is not enabled for this project (%s); calls use the usual path", e
                )
                await self._sleep(self._jitter(NOT_ENABLED_RETRY_SECS))
                continue
            except Exception as e:
                attempt += 1
                await self._backoff(attempt, f"no connection token ({e})")
                continue
            try:
                await self._connect(ticket)
            except BaseException as e:
                await self._teardown()
                if not isinstance(e, Exception):
                    raise  # cancelled: torn down, nothing leaks
                if isinstance(e, EdgeError) and e.code == "forbidden":
                    await self._refused("forbidden")
                    continue
                if isinstance(e, EdgeError) and e.code == "draining" and not drained:
                    drained = True
                    continue  # at once, once: the ALB picks another task
                attempt += 1
                await self._backoff(attempt, str(e) if isinstance(e, EdgeError) else repr(e))
                continue
            drained = False
            self.connected_at = self._clock()
            self._failures = 0
            self._set_status("connected")
            logger.info("Edge connected (%s)", self.connection_id)
            await self._down.wait()
            reason = self._down_reason
            if self._clock() - self.connected_at >= self.stable_secs:
                attempt = 0  # it held: a later failure starts the backoff over
            await self._teardown()
            if self._stopping.is_set():
                break
            if reason in CLOSE_REASONS:
                await self._refused(reason)
                continue
            if reason in RECONNECT_REASONS:
                self._set_status(f"reconnecting:{reason}")
                logger.info("Edge asks to reconnect (%s)", reason)
                continue  # its after_ms has passed, the old link up meanwhile
            attempt += 1
            await self._backoff(attempt, reason or "connection lost")
        self._set_status("closed:stopped")

    def _set_status(self, status: str) -> None:
        if status == self.status:
            return
        self.status = status
        if self.on_change is not None:
            try:
                self.on_change(status == "connected")
            except Exception:
                logger.exception("Edge on_change callback failed")

    def _go_down(self, reason: str) -> None:
        """The one way a connection ends: every cause comes here, and a conversation is told."""
        if self._down.is_set():
            return
        self._down_reason = reason
        self._down.set()
        if reason in RECONNECT_REASONS:
            self._set_status(f"reconnecting:{reason}")
        elif reason in CLOSE_REASONS:
            self._set_status(f"closed:{reason}")
        elif reason == "stopped":
            self._set_status("closed:stopped")
        else:
            self._set_status("reconnecting:backoff")
        if self.conversation is not None:
            self.conversation.on_link_lost(reason)

    async def _refused(self, reason: str) -> None:
        """Refused by the edge (forbidden, revoked, replaced): asked again only much later."""
        self._set_status(f"closed:{reason}")
        logger.error(
            "The edge refused this device (%s); calls use the usual path, and the edge is "
            "asked again in about an hour",
            reason,
        )
        await self._sleep(self._jitter(FORBIDDEN_RETRY_SECS))

    def _jitter(self, secs: float) -> float:
        return secs * self._rng.uniform(1 - RETRY_JITTER, 1 + RETRY_JITTER)

    async def _ticket(self) -> EdgeTicket:
        value = self._tickets()
        return await value if inspect.isawaitable(value) else value

    async def _sleep(self, secs: float) -> None:
        """Sleep, or less if stop() comes first."""
        if self._stopping.is_set():
            return
        sleeper = asyncio.ensure_future(self._sleep_for(secs))
        stopper = asyncio.ensure_future(self._stopping.wait())
        try:
            await asyncio.wait((sleeper, stopper), return_when=asyncio.FIRST_COMPLETED)
        finally:
            for task in (sleeper, stopper):
                task.cancel()
                with contextlib.suppress(BaseException):
                    await task

    async def _backoff(self, attempt: int, why: str) -> None:
        self._set_status("reconnecting:backoff")
        cap = min(BACKOFF_MAX_SECS, BACKOFF_INITIAL_SECS * 2 ** (attempt - 1))
        delay = self._rng.uniform(cap / 2, cap)
        self._failures += 1
        now = self._clock()
        if self._failure_logged_at is None or now - self._failure_logged_at >= BACKOFF_LOG_SECS:
            self._failure_logged_at = now
            logger.warning(
                "Edge connect failed (%s); trying again in %.1f s (%d failures in a row)",
                why,
                delay,
                self._failures,
            )
        else:
            logger.debug("Edge connect failed (%s); trying again in %.1f s", why, delay)
        await self._sleep(delay)

    async def _connect(self, ticket: EdgeTicket) -> None:
        from aiortc import RTCConfiguration, RTCIceServer, RTCPeerConnection, RTCSessionDescription

        started = self._clock()
        self._down.clear()
        self._down_reason = ""
        self._reconnect = None
        self._unanswered = 0
        self._ping_at = None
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
        channel.on("close", lambda: self._lost(channel, "data channel closed"))

        @pc.on("track")
        def on_track(track: Any) -> None:
            self._tasks.append(
                asyncio.create_task(self._read_agent(track), name="roark-edge-agent")
            )

        @pc.on("connectionstatechange")
        async def on_state() -> None:
            if pc.connectionState in ("failed", "closed") and self.pc is pc:
                self._go_down(f"peer connection {pc.connectionState}")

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
                features = welcome.get("features")
                self.features = (
                    {f for f in features if isinstance(f, str)}
                    if isinstance(features, list)
                    else set()
                )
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
        # A fresh association holds no tools: send them now, ahead of any wake.
        self._tools_hash = None
        if self.device_config and self.tools_source is not None:
            with contextlib.suppress(Exception):
                tools = self.tools_source()
                if tools:
                    self.push_tools(tools)
        self._tasks.append(asyncio.create_task(self._ping(), name="roark-edge-ping"))
        logger.debug("Edge handshake took %.1f s", self._clock() - started)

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

    def _lost(self, channel: Any, why: str) -> None:
        if channel is self._channel:
            self._go_down(why)

    async def _teardown(self) -> None:
        channel, self._channel = self._channel, None
        tasks, self._tasks = self._tasks, []
        current = asyncio.current_task()
        for task in tasks:
            if task is not current:
                task.cancel()
        for task in tasks:
            if task is not current:
                with contextlib.suppress(BaseException):
                    await task
        if self.mic is not None:
            with contextlib.suppress(Exception):
                self.mic.stop()
        if channel is not None:
            with contextlib.suppress(Exception):
                channel.close()
        pc, self.pc = self.pc, None
        if pc is not None:
            with contextlib.suppress(BaseException):
                await asyncio.wait_for(pc.close(), 5.0)

    async def _ping(self) -> None:
        while True:
            if self._unanswered >= PONG_MISSES:
                self._go_down(f"no pong to {self._unanswered} pings")
                return
            self._unanswered += 1
            self._ping_at = self._clock()
            self.send({"type": "ping", "ts": int(time.time() * 1000)})
            await self._sleep_for(self.ping_secs)

    async def _reconnect_later(self, after: float, reason: str) -> None:
        """The edge's reconnect: the old link stays up for after_ms, so wakes meanwhile still use
        it, and past a conversation the edge has taken. A wake not yet acked then falls back."""
        await self._sleep_for(after)
        while not self._down.is_set():
            conv = self.conversation
            if conv is None or conv.session is None:
                break
            await self._sleep_for(0.25)
        self._go_down(reason)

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
            self._unanswered = 0
            return
        if kind == "reconnect":
            after = data.get("after_ms")
            secs = max(0.0, after / 1000.0) if isinstance(after, int | float) else 0.0
            reason = str(data.get("reason") or "drain")
            if reason not in RECONNECT_REASONS:
                reason = "drain"
            if self._reconnect is None:
                self._reconnect = (self._clock() + secs, reason)
                logger.info("Edge asks to reconnect (%s) in %.1f s", reason, secs)
                self._tasks.append(
                    asyncio.create_task(
                        self._reconnect_later(secs, reason), name="roark-edge-reconnect"
                    )
                )
            return
        if kind == "close":
            self._go_down(str(data.get("reason") or "closed"))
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
        wake_ack_secs: float = WAKE_ACK_SECS,
        end_wait_secs: float = END_WAIT_SECS,
        clock: Clock = time.monotonic,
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
        self.wake_ack_secs = wake_ack_secs
        self.end_wait_secs = end_wait_secs
        self._clock = clock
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
        self._woken = False  # the wake has gone out
        self._silenced = False  # ended by the device: nothing more reaches the speaker
        self._lost: str | None = None  # the link went down under this conversation
        self._fallback: str | None = None  # ... and the fallback reason it gave then
        self._last_activity = 0.0
        self._listener = ToolCallListener(tools, self._send_tool_result)
        self._heard: collections.deque[Pcm] | None = collections.deque(maxlen=int(10 / _FRAME_SECS))
        self._tasks: list[asyncio.Task[Any]] = []

    # --- driven by the link ---

    def on_frame(self, data: dict[str, Any]) -> None:
        kind = data["type"]
        wake_id = data.get("wakeId")
        if kind == "wake_ack" and wake_id == self.wake_id:
            self.t_acked = self._clock()
            self.session = EdgeSession(
                str(data.get("sessionId") or data.get("conversationId") or self.wake_id),
                data.get("conversationId"),
            )
            self._acked.set()
        elif kind == "wake_rejected" and wake_id == self.wake_id:
            self._rejected = data
            self._acked.set()
        elif kind == "conversation_started" and wake_id == self.wake_id:
            self.t_started = self._clock()
            self._touch()  # the agent is live: silence counts from here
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
        if self._done.is_set() or self._silenced or not self._acked.is_set():
            return
        pcm, rate = frame_to_mono(frame)
        if pcm.size and is_audible(pcm):
            if self.t_first_audio is None:
                self.t_first_audio = self._clock()
            self._touch()
        self.audio.play(pcm, rate)

    def on_link_lost(self, why: str) -> None:
        if self._lost is None:
            self._lost = why
            self._fallback = self.link.fallback_reason
        if not self._acked.is_set():
            self._acked.set()  # a waiting wake falls back at once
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
        self.t_wake = self._clock()
        self._touch()
        if self._done.is_set():
            # Stopped before the wake went out (stop() or end_call() while the context was
            # fetched): nothing is sent, so the edge starts nothing.
            return self._result()
        if self.link.unresponsive or not self.link.connected:
            reason = self.link.fallback_reason
            self.link.recycle(reason)
            raise EdgeFallbackError(reason, list(pre_wake))
        self.link.conversation = self
        wake: dict[str, Any] = {
            "type": "wake",
            "wakeId": self.wake_id,
            "ts": int(time.time() * 1000),
        }
        if context:
            wake["context"] = context
        tools_hash = self.link.push_tools(tools) if tools else None
        if tools_hash is not None:
            wake["toolsHash"] = tools_hash
        elif tools:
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
            self._woken = sent
            mic.open(pre_wake)
            pump = asyncio.create_task(self._send_microphone(mic), name="roark-edge-mic")
            pump.add_done_callback(self._pump_done)
            self._tasks.append(pump)
            if not sent:
                await asyncio.sleep(WAKE_RETRY_SECS)
                if self._done.is_set() and self._lost is None:
                    return self._result()  # stopped meanwhile: nothing went out
                if self._done.is_set() or not self.link.send(wake):
                    raise EdgeFallbackError(self._fallback or "edge_error", self._take_heard())
                self._woken = True
            try:
                await asyncio.wait_for(self._acked.wait(), self.wake_ack_secs)
            except TimeoutError:
                self.link.send({"type": "end", "wakeId": self.wake_id})
                self._woken = False
                # A link that does not answer a wake is not trusted with the next: a fresh one.
                self.link.recycle("wake_timeout")
                raise EdgeFallbackError("wake_timeout", self._take_heard()) from None
            if (
                self._rejected is not None
                and self._rejected.get("reason") == "tools_unknown"
                and tools
                and "toolsHash" in wake
            ):
                # The edge lost our tools (restarted, say): send them again, and wake again with
                # them inline and everything heard so far.
                logger.info("The edge did not hold the device tools; waking again with them")
                self.link.forget_tools()
                self.link.push_tools(tools)
                self.wake_id = str(uuid.uuid4())
                wake = {k: v for k, v in wake.items() if k != "toolsHash"}
                wake.update(wakeId=self.wake_id, tools=tools, ts=int(time.time() * 1000))
                self._rejected = None
                self._acked.clear()
                if self._done.is_set():
                    if self._lost is not None:
                        raise EdgeFallbackError(
                            self._fallback or "edge_not_connected", self._take_heard()
                        )
                    return self._result()  # stopped meanwhile
                if not self.link.send(wake):
                    raise EdgeFallbackError("edge_error", self._take_heard())
                self._woken = True
                mic.open(list(self._heard or ()))
                try:
                    await asyncio.wait_for(self._acked.wait(), self.wake_ack_secs)
                except TimeoutError:
                    self.link.send({"type": "end", "wakeId": self.wake_id})
                    self._woken = False
                    self.link.recycle("wake_timeout")
                    raise EdgeFallbackError("wake_timeout", self._take_heard()) from None
            if self._rejected is not None:
                self._woken = False
                reason = str(self._rejected.get("reason") or "unavailable")
                if reason in NO_FALLBACK_REJECTIONS:
                    raise EdgeRefusedError(reason)
                raise EdgeFallbackError(f"wake_rejected:{reason}", self._take_heard())
            if self.session is None:
                if self._lost is not None:
                    # The link went down under the wake (a reconnect, a close, lost).
                    self._woken = False
                    raise EdgeFallbackError(
                        self._fallback or "edge_not_connected", self._take_heard()
                    )
                return self._result()  # stopped while waiting for the ack
            self._heard = None  # the edge has it now
            logger.info(
                "Edge took the wake (conversation %s) in %.0f ms",
                self.session.conversation_id,
                1000 * ((self.t_acked or self.t_wake) - self.t_wake),
            )
            if self.on_acked is not None:
                await self.on_acked(self.session)
            self._tasks.append(asyncio.create_task(self._watch(), name="roark-edge-watch"))
            await self._done.wait()
            if self._reason == EndReason.AGENT_ENDED:
                deadline = self._clock() + 4.0
                while self.audio.is_playing and self._clock() < deadline:
                    await asyncio.sleep(0.05)
        finally:
            if self._woken and not self._done.is_set():
                # Cancelled mid-conversation: tell the edge, or it ends it as peer_disconnected.
                self.link.send({"type": "end", "wakeId": self.wake_id, "reason": "user_end"})
            await self._close()
        return self._result()

    def _result(self) -> CallResult:
        return CallResult(
            reason=self._reason or EndReason.ERROR,
            session_id=self.session.session_id if self.session else self.wake_id,
            duration_secs=self._clock() - self.t_wake,
            connected=self.session is not None,
            detail=self._detail,
            conversation_id=self.session.conversation_id if self.session else None,
        )

    def _pump_done(self, task: asyncio.Task[Any]) -> None:
        if task.cancelled() or self._done.is_set():
            return
        error = task.exception()
        logger.error("The microphone failed during the edge call: %r", error)
        self.stop(EndReason.ERROR)

    def stop(self, reason: str = EndReason.STOPPED) -> None:
        """End it from the device side (``end``); the edge confirms with conversation_ended."""
        if reason == EndReason.ENDED_BY_DEVICE:
            # Somebody pressed stop: drop what is queued, and what still comes until the edge
            # confirms the end.
            self._silenced = True
            self.audio.clear_playback()
        if self._done.is_set():
            return
        if not self._woken:
            # Nothing has gone to the edge: end here, and send nothing.
            self._acked.set()
            self._finish(reason, None)
            return
        self.link.send(
            {
                "type": "end",
                "wakeId": self.wake_id,
                "reason": "stop_phrase" if reason == EndReason.STOP_PHRASE else "user_end",
            }
        )
        if self.link.mic is not None:
            self.link.mic.close()  # the edge stops forwarding at once; so does the device
        if not self._acked.is_set():
            # Not acked yet: no conversation for the edge to confirm the end of.
            self._acked.set()
            self._finish(reason, None)
            return
        if self._pending_reason is None:
            self._pending_reason = reason
            asyncio.get_running_loop().call_later(self.end_wait_secs, self._finish, reason, None)

    def _finish(self, reason: str, detail: str | None) -> None:
        if self._reason is None:
            self._reason = self._pending_reason or reason
            self._detail = detail
            logger.info(
                "Edge conversation ending: %s%s", self._reason, f" ({detail})" if detail else ""
            )
        self._done.set()

    async def _close(self) -> None:
        if self.link.mic is not None:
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
        self._last_activity = self._clock()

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
            if self.half_duplex and self.audio.is_playing:
                if quiet is None:
                    quiet = frame * 0
                self._keep(quiet)  # as SpeechBuffer does: the wake tone's bleed is not speech
                mic.push(quiet)
                continue
            self._keep(frame)
            if dbfs(frame) > self.speech_dbfs:
                self._touch()
            mic.push(frame)

    async def _watch(self) -> None:
        while not self._done.is_set():
            await asyncio.sleep(0.25)
            now = self._clock()
            if now - self.t_wake > self.max_call_secs:
                self.stop(EndReason.MAX_DURATION)
            elif self.audio.is_playing or self.t_started is None:
                self._touch()  # the agent speaking, or not live yet: not silence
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
