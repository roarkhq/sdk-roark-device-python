"""A ready-made screen for the device: an orb, live captions, action chips, cards and timers.

``DeviceUI`` serves a web page and a local event stream from the device itself. Point a
kiosk browser, a tablet or a dashboard at it (``http://localhost:8787``), or embed the
``<roark-device-ui>`` element in a page of your own. Nothing runs in the cloud: audio
levels go out about 30 times a second, which only works close to the microphone.

    ui = DeviceUI()
    device = RoarkDevice(..., audio=ui.wrap_audio(audio))
    ui.attach(device)
    async with ui:
        await device.run()

or ``roark-device run --ui``. The event stream is described in ``PROTOCOL.md`` next to
this file; it is versioned (``PROTOCOL_VERSION``) and the page is just one client of it.
A tool can put its own chip, card or toast on the screen with ``action``, ``confirm``,
``toast`` and ``timers``.

Taps on the page start a call (``device.trigger()``) and end one (``device.end_call()``).
The server listens on 127.0.0.1 unless told otherwise: anyone who can reach it can start a
call on the device.
"""

from __future__ import annotations

import asyncio
import contextlib
import inspect
import json
import logging
import math
import time
from collections.abc import Awaitable, Callable, Iterable
from importlib import resources
from types import TracebackType
from typing import TYPE_CHECKING, Any

from aiohttp import WSMsgType, web

from roark_device.audio.base import AudioIO, Pcm, rms
from roark_device.events import TranscriptEvent, TurnStateEvent

if TYPE_CHECKING:
    from roark_device.client import DeviceState, RoarkDevice

logger = logging.getLogger(__name__)

PROTOCOL_VERSION = 1
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8787
# Levels go out this often while a call is up (the page smooths them to its frame rate).
LEVEL_HZ = 30
# RMS (int16) that shows as a full level: normal speech near the microphone is a few thousand.
FULL_SCALE_RMS = 6000.0
# The UI states, in the order a call usually goes through them.
STATES = ("idle", "wake", "listening", "thinking", "speaking")

_STATIC = "static"
_CONTENT_TYPES = {".html": "text/html", ".js": "text/javascript", ".css": "text/css"}


def level(value: float, full_scale: float = FULL_SCALE_RMS) -> float:
    """An RMS as 0..1 on a log scale, so quiet speech still moves the orb."""
    if value <= 0:
        return 0.0
    return max(0.0, min(1.0, 1.0 + math.log10(value / full_scale) / 2.0))


class Captions:
    """Turns the agent's transcript events into one caption per turn, each with its own id.

    Partials grow and are replaced in place; a final closes the turn. Some runtimes put
    the user's earlier turns in front of a partial (a speech-to-speech model's late final
    landing after the turn was reset); those are cut off here, so every screen shows only
    the words of the turn in progress.
    """

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self._turn = 0
        self._open: str | None = None  # the role whose turn is open
        self._said: list[str] = []  # the user's earlier turns this call
        self._partial = ""

    def _this_turn(self, text: str) -> str:
        for _ in range(len(self._said)):
            for earlier in self._said:
                if text.startswith(earlier) and len(text) > len(earlier):
                    text = text[len(earlier) :].lstrip(" ,.")
                    break
            else:
                break
        return text

    def feed(self, role: str, text: str, final: bool) -> dict[str, Any] | None:
        """The caption message for one transcript event, or None when there is nothing to show."""
        text = text.strip()
        if role == "user":
            text = self._this_turn(text)
        if not text:
            return None
        if self._open != role:
            self._close()
            self._turn += 1
            self._open = role
        msg = {"type": "transcript", "role": role, "turn": self._turn, "text": text, "final": final}
        if final:
            if role == "user":
                self._said.append(text)
            self._open, self._partial = None, ""
        else:
            self._partial = text
        return msg

    def _close(self) -> None:
        # A user turn that ends with no final (not every model sends one) still counts as said.
        if self._open == "user" and self._partial:
            self._said.append(self._partial)
        self._open, self._partial = None, ""


class LevelAudio:
    """An AudioIO that passes everything through and keeps the microphone and speaker levels."""

    def __init__(self, audio: AudioIO) -> None:
        self.inner = audio
        self.mic_rms = 0.0
        self.out_rms = 0.0
        self._out_at = 0.0

    async def start(self) -> None:
        await self.inner.start()

    async def stop(self) -> None:
        await self.inner.stop()

    async def read(self) -> Pcm:
        frame = await self.inner.read()
        self.mic_rms = rms(frame)
        return frame

    def drain_input(self) -> None:
        self.inner.drain_input()

    def play(self, pcm: Pcm, sample_rate: int) -> None:
        self.out_rms = rms(pcm) if len(pcm) else 0.0
        self._out_at = time.monotonic()
        self.inner.play(pcm, sample_rate)

    def clear_playback(self) -> None:
        self.inner.clear_playback()
        self.out_rms = 0.0

    @property
    def is_playing(self) -> bool:
        return self.inner.is_playing

    def output_level(self) -> float:
        """The speaker's level, falling to 0 once nothing has been queued for a moment."""
        if not self.inner.is_playing or time.monotonic() - self._out_at > 0.5:
            return 0.0
        return self.out_rms

    def __getattr__(self, name: str) -> Any:
        # Anything else the wrapped audio offers (echo cancellation settings, say).
        return getattr(self.inner, name)


class DeviceUI:
    """The device's screen: a web page and the local event stream it reads. See the module doc."""

    def __init__(
        self,
        host: str = DEFAULT_HOST,
        port: int = DEFAULT_PORT,
        *,
        page: bool = True,
        title: str = "Roark",
        hint: str | None = None,
    ) -> None:
        self.host = host
        self.port = port
        self.page = page
        self.title = title
        # The idle hint on the page ("Say “hey jarvis” or tap"); attach() makes one from the
        # device's wake word when unset.
        self.hint = hint
        self.state = "idle"
        self.captions = Captions()
        self.device: RoarkDevice | None = None
        self.audio: LevelAudio | None = None
        # Called on taps from the page; by default they start and end calls on the device.
        self.on_tap: Callable[[], Any] | None = None
        self.on_stop: Callable[[], Any] | None = None
        self._clients: set[web.WebSocketResponse] = set()
        self._sticky: dict[str, dict[str, Any]] = {}
        self._seq = 0
        self._awaiting_reply = False
        self._runner: web.AppRunner | None = None
        self._levels: asyncio.Task[None] | None = None
        self._tasks: set[asyncio.Task[Any]] = set()

    # --- wiring ---------------------------------------------------------------------------------

    def wrap_audio(self, audio: AudioIO) -> LevelAudio:
        """Wrap the device's audio so the screen can follow the microphone and speaker."""
        self.audio = audio if isinstance(audio, LevelAudio) else LevelAudio(audio)
        return self.audio

    def attach(self, device: RoarkDevice) -> None:
        """Follow ``device``: its state, the agent's events and (with ``wrap_audio``) the levels.

        The device's own ``on_state`` and ``on_event`` callbacks keep working: they are
        called first, as before.
        """
        self.device = device
        if self.hint is None:
            name = getattr(getattr(device, "_wake_word", None), "name", None)
            if name and name != "push-to-talk":
                self.hint = f"Say “{name.replace('_', ' ')}” or tap"
        on_state, on_event = device.on_state, device.on_event

        async def state_hook(state: DeviceState) -> None:
            await _call(on_state, state)
            self.device_state(str(state))

        async def event_hook(event: Any) -> None:
            await _call(on_event, event)
            self.agent_event(event)

        device.on_state = state_hook
        device.on_event = event_hook

    # --- what the device tells the screen -------------------------------------------------------

    def device_state(self, state: str) -> None:
        """A ``DeviceState`` value: ``idle``, ``connecting``, ``in_call`` or ``stopped``."""
        if state == "connecting":
            if self.state == "idle":
                self.captions.reset()
                self._awaiting_reply = False
                self._drop_call_sticky()
                self.set_state("wake")
        elif state == "in_call":
            if self.state in ("idle", "wake"):
                self.set_state("listening")
        else:
            self.set_state("idle")

    def agent_event(self, event: Any) -> None:
        """One of the agent's events (see ``roark_device.events``)."""
        if isinstance(event, TranscriptEvent):
            msg = self.captions.feed(event.role, event.text, event.final)
            if msg is not None:
                self.send(msg)
            if event.is_user and event.final:
                self._awaiting_reply = True
                self._quiet_state("thinking")
        elif isinstance(event, TurnStateEvent):
            if event.state == "user_speaking":
                self._quiet_state("listening")
            elif event.state == "thinking":
                self._awaiting_reply = True
                self._quiet_state("thinking")
            elif event.state == "idle":
                self._awaiting_reply = False
                self._quiet_state("listening")

    def _quiet_state(self, state: str) -> None:
        # Speaking follows the local speaker, which lags the agent by its buffer: the
        # agent's own states wait until the speaker is quiet.
        if self.state in ("idle", "wake") and state != "listening":
            return
        if self.state == "idle":
            return
        if self.audio is not None and self.audio.is_playing:
            return
        self.set_state(state)

    # --- what apps and tools can put on the screen ----------------------------------------------

    def set_state(self, state: str) -> None:
        """Force the screen's state (one of ``STATES``)."""
        if state == self.state:
            return
        self.state = state
        self._seq += 1
        msg = {"type": "state", "state": state, "seq": self._seq}
        self._sticky["state"] = msg
        if state == "idle":
            self._drop_call_sticky()
        self.send(msg)

    def action(
        self,
        id: str,
        title: str,
        *,
        detail: str = "",
        icon: str = "auto",
        status: str = "pending",
        quiet: bool = False,
    ) -> None:
        """A chip for something the agent is doing. Send it again with ``status`` ``done``
        or ``error`` when it finishes; ``quiet`` shows it only if it is still pending then."""
        self.send(
            {
                "type": "action",
                "id": id,
                "icon": icon,
                "title": title,
                "detail": detail,
                "status": status,
                "quiet": quiet,
            }
        )

    def confirm(
        self,
        id: str,
        title: str,
        rows: Iterable[tuple[str, str]] = (),
        *,
        label: str = "Confirm",
        hint: str = "Say “yes” to confirm",
        icon: str = "auto",
        tone: str = "",
    ) -> None:
        """A card asking the user to confirm something; it stays until ``clear_confirm``.
        ``tone`` ``danger`` colours it for something destructive."""
        msg = {
            "type": "confirm",
            "id": id,
            "title": title,
            "rows": [list(r) for r in rows],
            "label": label,
            "hint": hint,
            "icon": icon,
            "tone": tone,
        }
        self.send(msg, sticky="confirm")

    def clear_confirm(self) -> None:
        self._sticky.pop("confirm", None)
        self.send({"type": "confirm_clear"})

    def toast(
        self, title: str, *, detail: str = "", icon: str = "check", alert: bool = False
    ) -> None:
        """A short note at the top of the screen, shown also between calls."""
        self.send({"type": "toast", "icon": icon, "title": title, "detail": detail, "alert": alert})

    def timers(self, timers: Iterable[tuple[str, str, float]]) -> None:
        """Every running timer, as ``(id, label, ends_at)`` with ``ends_at`` in epoch seconds.
        Send the whole list each time; an empty list clears them."""
        items = [{"id": i, "label": lab, "ends_at": int(end * 1000)} for i, lab, end in timers]
        self.send({"type": "timers", "timers": items}, sticky="timers")

    def send(self, msg: dict[str, Any], *, sticky: str | None = None) -> None:
        """Send any message to every page; ``sticky`` keeps it for pages that connect later."""
        if sticky:
            self._sticky[sticky] = msg
        if not self._clients:
            return
        data = json.dumps(msg, separators=(",", ":"), ensure_ascii=False)
        for ws in list(self._clients):
            self._spawn(_send_quietly(ws, data))

    def _drop_call_sticky(self) -> None:
        self._sticky.pop("confirm", None)

    # --- the server -----------------------------------------------------------------------------

    @property
    def url(self) -> str:
        host = "localhost" if self.host in ("127.0.0.1", "0.0.0.0", "::") else self.host
        return f"http://{host}:{self.port}"

    async def start(self) -> None:
        app = web.Application()
        app.router.add_get("/events", self._events)
        app.router.add_get("/roark-device-ui.js", self._file("roark-device-ui.js"))
        if self.page:
            app.router.add_get("/", self._index)
        self._runner = web.AppRunner(app, access_log=None)
        await self._runner.setup()
        site = web.TCPSite(self._runner, self.host, self.port)
        await site.start()
        if self.port == 0:  # tests: the port the OS picked
            server = getattr(site, "_server", None)
            sockets = getattr(server, "sockets", None) or []
            if sockets:
                self.port = sockets[0].getsockname()[1]
        self._levels = asyncio.create_task(self._level_loop())
        logger.info("Device UI on %s", self.url)

    async def stop(self) -> None:
        if self._levels is not None:
            self._levels.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._levels
            self._levels = None
        for ws in list(self._clients):
            with contextlib.suppress(Exception):
                await ws.close()
        if self._runner is not None:
            await self._runner.cleanup()
            self._runner = None

    async def __aenter__(self) -> DeviceUI:
        await self.start()
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        await self.stop()

    async def _index(self, request: web.Request) -> web.Response:
        page = _read(_STATIC, "index.html").replace("{{title}}", _html(self.title))
        return web.Response(text=page, content_type="text/html")

    def _file(self, name: str) -> Callable[[web.Request], Awaitable[web.Response]]:
        async def handler(request: web.Request) -> web.Response:
            ext = name[name.rfind(".") :]
            return web.Response(
                text=_read(_STATIC, name),
                content_type=_CONTENT_TYPES.get(ext, "text/plain"),
                headers={"Cache-Control": "no-cache", "Access-Control-Allow-Origin": "*"},
            )

        return handler

    async def _events(self, request: web.Request) -> web.WebSocketResponse:
        ws = web.WebSocketResponse(heartbeat=20)
        await ws.prepare(request)
        self._clients.add(ws)
        try:
            await ws.send_str(
                json.dumps(
                    {"type": "hello", "protocol": PROTOCOL_VERSION, "hint": self.hint},
                    ensure_ascii=False,
                )
            )
            for msg in list(self._sticky.values()):
                await ws.send_str(json.dumps(msg, ensure_ascii=False))
            async for raw in ws:
                if raw.type != WSMsgType.TEXT:
                    continue
                try:
                    msg = json.loads(raw.data)
                except ValueError:
                    continue
                self._from_page(msg if isinstance(msg, dict) else {})
        finally:
            self._clients.discard(ws)
        return ws

    def _from_page(self, msg: dict[str, Any]) -> None:
        kind = msg.get("type")
        if kind == "tap":
            if self.on_tap is not None:
                self._spawn(_call(self.on_tap))
            elif self.device is not None:
                self.device.trigger()
        elif kind == "stop":
            if self.on_stop is not None:
                self._spawn(_call(self.on_stop))
            elif self.device is not None:
                self.device.end_call()
            self.set_state("idle")

    async def _level_loop(self) -> None:
        was_speaking = False
        while True:
            await asyncio.sleep(1 / LEVEL_HZ)
            audio = self.audio
            if audio is None or self.state == "idle":
                was_speaking = False
                continue
            speaking = audio.is_playing
            if speaking and self.state != "wake":
                self.set_state("speaking")
            elif was_speaking and not speaking and self.state == "speaking":
                self.set_state("thinking" if self._awaiting_reply else "listening")
            if speaking:
                self._awaiting_reply = False
            was_speaking = speaking
            if self._clients:
                mic = 0.0 if speaking else level(audio.mic_rms)
                self.send(
                    {
                        "type": "level",
                        "m": round(mic, 3),
                        "o": round(level(audio.output_level()), 3),
                    }
                )

    def _spawn(self, coro: Awaitable[Any]) -> None:
        task = asyncio.ensure_future(coro)
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)


async def _call(fn: Callable[..., Any] | None, *args: Any) -> None:
    if fn is None:
        return
    try:
        result = fn(*args)
        if inspect.isawaitable(result):
            await result
    except Exception:
        logger.exception("device UI callback failed")


async def _send_quietly(ws: web.WebSocketResponse, data: str) -> None:
    with contextlib.suppress(Exception):
        await ws.send_str(data)


def _read(*parts: str) -> str:
    return resources.files(__package__).joinpath(*parts).read_text(encoding="utf-8")


def _html(text: str) -> str:
    return (
        text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace('"', "&quot;")
    )


__all__ = [
    "DEFAULT_PORT",
    "PROTOCOL_VERSION",
    "STATES",
    "Captions",
    "DeviceUI",
    "LevelAudio",
    "level",
]
