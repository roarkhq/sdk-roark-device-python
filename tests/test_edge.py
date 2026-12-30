"""Persistent mode against a fake device edge: real WebRTC on localhost, the contract's frames.

The fake edge does what Roark's device-edge service does for one device: the WSS handshake
(hello, welcome, offer, answer), an answering aiortc peer with the ``roark`` data channel, and
per wake whatever the test scripts (wake_ack, conversation_started, agent audio, frames,
conversation_ended). ICE uses host candidates only, so nothing leaves the machine.
"""

from __future__ import annotations

import asyncio
import fractions
import hashlib
import json
import random
import time
from typing import Any

import numpy as np
import pytest

aiortc = pytest.importorskip("aiortc")

from aiohttp import web  # noqa: E402
from aiortc import RTCConfiguration, RTCPeerConnection, RTCSessionDescription  # noqa: E402
from aiortc.mediastreams import MediaStreamTrack  # noqa: E402

from roark_device import RoarkDevice  # noqa: E402
from roark_device.audio.memory import MemoryAudio  # noqa: E402
from roark_device.call import EndReason  # noqa: E402
from roark_device.client import DeviceState  # noqa: E402
from roark_device.edge import (  # noqa: E402
    FORBIDDEN_RETRY_SECS,
    NOT_ENABLED_RETRY_SECS,
    EdgeConversation,
    EdgeError,
    EdgeFallbackError,
    EdgeLink,
    EdgeNotEnabledError,
    EdgeRefusedError,
    EdgeTicket,
    claim_connection,
    default_device_id,
)
from roark_device.errors import RoarkApiError  # noqa: E402
from roark_device.tools import ToolRegistry  # noqa: E402


class AgentVoice(MediaStreamTrack):
    """The edge's track to the device: no RTP until ``speak()``, then a 300 Hz tone, paced."""

    kind = "audio"

    def __init__(self) -> None:
        super().__init__()
        self._on = asyncio.Event()
        self._ts = 0
        self._start: float | None = None

    def speak(self) -> None:
        self._on.set()

    async def recv(self) -> Any:
        import av

        await self._on.wait()
        if self._start is None:
            self._start = time.monotonic()
        else:
            self._ts += 960
            wait = self._start + self._ts / 48_000 - time.monotonic()
            if wait > 0:
                await asyncio.sleep(wait)
        t = (np.arange(960) + self._ts) / 48_000
        pcm = (np.sin(2 * np.pi * 300 * t) * 8000).astype(np.int16).reshape(1, -1)
        frame = av.AudioFrame.from_ndarray(pcm, format="s16", layout="mono")
        frame.sample_rate = 48_000
        frame.pts = self._ts
        frame.time_base = fractions.Fraction(1, 48_000)
        return frame


class FakeEdge:
    def __init__(self) -> None:
        self.hellos: list[dict[str, Any]] = []
        self.frames: list[dict[str, Any]] = []
        self.heard: list[tuple[float, float]] = []  # (time, peak) of mic frames the edge got
        self.channel: Any = None
        self.channel_open = asyncio.Event()
        self.voice: AgentVoice | None = None
        self.pcs: list[RTCPeerConnection] = []
        self.on_frame: Any = None  # async (edge, frame) -> None
        self.connects = 0
        self.answer_pings = True
        self.refuse_code: int | None = None  # close the socket with this after the hello
        self.features: list[str] = []  # what welcome advertises
        self.configs: list[tuple[str, bool]] = []  # (toolsHash, whether it matched the bytes)
        self.held: str | None = None  # the tools hash this connection holds
        self._tasks: set[asyncio.Task[Any]] = set()
        self.runner: web.AppRunner | None = None
        self.url = ""

    async def start(self) -> None:
        app = web.Application()
        app.router.add_get("/v1/device/connect", self._ws)
        self.runner = web.AppRunner(app)
        await self.runner.setup()
        site = web.TCPSite(self.runner, "127.0.0.1", 0)
        await site.start()
        port = site._server.sockets[0].getsockname()[1]  # type: ignore[union-attr]
        self.url = f"ws://127.0.0.1:{port}/v1/device/connect"

    async def close(self) -> None:
        for task in self._tasks:
            task.cancel()
        for pc in self.pcs:
            await pc.close()
        if self.runner is not None:
            await self.runner.cleanup()

    def send(self, frame: dict[str, Any]) -> None:
        self.channel.send(json.dumps({"v": 1, **frame}))

    def frames_of(self, kind: str) -> list[dict[str, Any]]:
        return [f for f in self.frames if f.get("type") == kind]

    def _spawn(self, coro: Any) -> None:
        task = asyncio.ensure_future(coro)
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    async def _ws(self, request: web.Request) -> web.WebSocketResponse:
        ws = web.WebSocketResponse()
        await ws.prepare(request)
        hello = json.loads((await ws.receive()).data)
        self.hellos.append(hello)
        self.connects += 1
        if self.refuse_code is not None:
            await ws.close(code=self.refuse_code)
            return ws
        welcome = {"type": "welcome", "v": 1, "deviceConnectionId": f"dc_{self.connects}"}
        if self.features:
            welcome["features"] = self.features
        await ws.send_json(welcome)
        self.held = None  # a fresh association holds no tools
        offer = json.loads((await ws.receive()).data)
        pc = RTCPeerConnection(RTCConfiguration(iceServers=[]))
        self.pcs.append(pc)
        self.channel_open.clear()

        @pc.on("datachannel")
        def on_channel(channel: Any) -> None:
            self.channel = channel
            self.channel_open.set()

            @channel.on("message")
            def on_message(raw: str) -> None:
                data = json.loads(raw)
                self.frames.append(data)
                if data.get("type") == "device_config":
                    # The hash is over the exact bytes of the tools array as received.
                    array = raw[raw.index('"tools":') + len('"tools":') : -1]
                    digest = hashlib.sha256(array.encode()).hexdigest()
                    self.configs.append((data["toolsHash"], digest == data["toolsHash"]))
                    self.held = data["toolsHash"]
                    return
                if data.get("type") == "ping":
                    if self.answer_pings:
                        channel.send(json.dumps({"v": 1, "type": "pong", "ts": data.get("ts")}))
                elif self.on_frame is not None:
                    self._spawn(self.on_frame(self, data))

        @pc.on("track")
        def on_track(track: Any) -> None:
            self._spawn(self._listen(track))

        await pc.setRemoteDescription(RTCSessionDescription(offer["sdp"], "offer"))
        self.voice = AgentVoice()
        for transceiver in pc.getTransceivers():
            if transceiver.kind == "audio":
                transceiver.sender.replaceTrack(self.voice)
                transceiver.direction = "sendrecv"
        await pc.setLocalDescription(await pc.createAnswer())
        await ws.send_json({"type": "answer", "sdp": pc.localDescription.sdp})
        # The device closes the signalling socket once its data channel is open.
        try:
            await asyncio.wait_for(ws.receive(), 15)
        except TimeoutError:
            pass
        await ws.close()
        return ws

    async def _listen(self, track: Any) -> None:
        while True:
            try:
                frame = await track.recv()
            except Exception:
                return
            self.heard.append((time.monotonic(), float(np.abs(frame.to_ndarray()).max())))


def speech(secs: float) -> np.ndarray:
    t = np.arange(int(secs * 16_000)) / 16_000
    return (np.sin(2 * np.pi * 220 * t) * 9000).astype(np.int16)


@pytest.fixture(autouse=True)
def _uncapped_ice():
    """EdgeLink caps aioice's gather for the whole process; undo it so later tests see aioice."""
    yield
    from roark_device import signaling

    signaling._uncap_ice_gather()


@pytest.fixture
async def edge():
    fake = FakeEdge()
    await fake.start()
    yield fake
    await fake.close()


async def connected_link(
    edge: FakeEdge,
    tickets: list[str] | None = None,
    tools: list[dict[str, Any]] | None = None,
    **options: Any,
) -> tuple[EdgeLink, asyncio.Task[None]]:
    issued = tickets if tickets is not None else []

    def ticket() -> EdgeTicket:
        issued.append(f"tok-{len(issued) + 1}")
        return EdgeTicket(issued[-1], edge.url, [])

    link = EdgeLink(ticket, device_id="dev-1", **options)
    if tools is not None:
        link.tools_source = lambda: tools
    task = asyncio.create_task(link.run())
    for _ in range(200):
        if link.connected:
            break
        await asyncio.sleep(0.05)
    assert link.connected, link.status
    return link, task


async def stop_link(link: EdgeLink, task: asyncio.Task[None]) -> None:
    link.stop()
    await asyncio.wait_for(task, 10)


def conversation(
    link: EdgeLink,
    audio: MemoryAudio,
    registry: ToolRegistry | None = None,
    events=None,
    **options: Any,
):
    options.setdefault("half_duplex", False)
    options.setdefault("silence_timeout_secs", 30)
    options.setdefault("wake_ack_secs", 0.5)
    return EdgeConversation(
        link,
        audio,
        tools=registry or ToolRegistry(),
        on_event=(events.append if events is not None else None),
        max_call_secs=60,
        stop_phrases=["goodbye"],
        **options,
    )


async def wait_for(condition: Any, secs: float = 10.0) -> None:
    for _ in range(int(secs / 0.05)):
        if condition():
            return
        await asyncio.sleep(0.05)
    raise AssertionError("condition not met")


def ack(e: FakeEdge, wake_id: str, conv: str = "c") -> None:
    e.send({"type": "wake_ack", "wakeId": wake_id, "conversationId": conv, "sessionId": "s"})


async def test_a_wake_on_the_edge_runs_the_whole_conversation(edge):
    registry = ToolRegistry()

    @registry.tool
    def set_light(on: bool) -> str:
        """Turn the light on or off."""
        return "on" if on else "off"

    async def script(e: FakeEdge, frame: dict[str, Any]) -> None:
        if frame["type"] != "wake":
            return
        wake_id = frame["wakeId"]
        e.send(
            {
                "type": "wake_ack",
                "wakeId": wake_id,
                "conversationId": "conv-1",
                "sessionId": "sess-1",
            }
        )
        await asyncio.sleep(0.3)
        e.send(
            {
                "type": "conversation_started",
                "wakeId": wake_id,
                "conversationId": "conv-1",
                "sessionId": "sess-1",
            }
        )
        e.send({"type": "transcript", "role": "user", "text": "lights on", "final": True})
        e.send(
            {
                "type": "tool_call_request",
                "id": "call-1",
                "name": "set_light",
                "arguments": {"on": True},
            }
        )
        assert e.voice is not None
        e.voice.speak()
        await asyncio.sleep(1.0)
        e.send(
            {
                "type": "conversation_ended",
                "wakeId": wake_id,
                "conversationId": "conv-1",
                "reason": "agent_ended",
            }
        )

    edge.on_frame = script
    link, task = await connected_link(edge)
    assert edge.hellos[0]["connectionToken"] == "tok-1"
    assert edge.hellos[0]["deviceId"] == "dev-1"
    # Idle: the device's track sends nothing at all.
    await asyncio.sleep(0.5)
    assert edge.heard == []

    audio = MemoryAudio(speech(2.0), realtime=True)
    await audio.start()
    events: list[Any] = []
    call = conversation(link, audio, registry, events)
    pre = [speech(0.02)] * 10
    try:
        result = await asyncio.wait_for(
            call.run(
                pre,
                context="the lamp is off",
                tools=[{"name": "set_light"}],
                timezone="Europe/Malta",
            ),
            20,
        )
    finally:
        await stop_link(link, task)

    assert result.reason == EndReason.AGENT_ENDED
    assert result.connected
    assert result.conversation_id == "conv-1"
    wake = edge.frames_of("wake")[0]
    assert (
        wake["v"] == 1
        and wake["context"] == "the lamp is off"
        and wake["timezone"] == "Europe/Malta"
    )
    assert wake["tools"] == [{"name": "set_light"}]
    # The mic reached the edge, and the tool answered with the request's id.
    assert edge.heard and max(peak for _, peak in edge.heard) > 2000
    results = edge.frames_of("tool_call_result")
    assert results and results[0]["id"] == "call-1"
    # The agent's voice played, and the events went to on_event.
    played = np.concatenate(audio.played)
    assert played.size > 16_000 * 0.3 and int(np.abs(played).max()) > 2000
    assert [e.type for e in events][:2] == ["connected", "transcript"]
    assert call.t_first_audio is not None


async def test_no_wake_ack_ends_the_wake_and_falls_back_with_what_was_heard(edge):
    link, task = await connected_link(edge)
    audio = MemoryAudio(speech(3.0), realtime=True)
    await audio.start()
    call = conversation(link, audio)
    try:
        with pytest.raises(EdgeFallbackError) as caught:
            await asyncio.wait_for(call.run([speech(0.02)] * 10), 10)
        await wait_for(lambda: edge.connects == 2 and link.connected)
    finally:
        await stop_link(link, task)
    assert caught.value.reason == "wake_timeout"
    # The pre-wake frames and ~0.5 s of mic: the fallback call sends them first.
    assert len(caught.value.heard) >= 10 + 15
    wake_id = edge.frames_of("wake")[0]["wakeId"]
    assert any(f.get("wakeId") == wake_id for f in edge.frames_of("end"))
    # A link that let a wake time out is not trusted with the next one: it reconnected.
    assert edge.connects == 2


@pytest.mark.parametrize(
    ("reason", "outcome"), [("unavailable", "wake_rejected:unavailable"), ("slot_limit", None)]
)
async def test_a_rejected_wake_falls_back_unless_the_fallback_cannot_help(edge, reason, outcome):
    async def script(e: FakeEdge, frame: dict[str, Any]) -> None:
        if frame["type"] == "wake":
            e.send({"type": "wake_rejected", "wakeId": frame["wakeId"], "reason": reason})

    edge.on_frame = script
    link, task = await connected_link(edge)
    audio = MemoryAudio(speech(1.0), realtime=True)
    await audio.start()
    try:
        if outcome is None:
            with pytest.raises(EdgeRefusedError):
                await asyncio.wait_for(conversation(link, audio).run(), 10)
        else:
            with pytest.raises(EdgeFallbackError) as caught:
                await asyncio.wait_for(conversation(link, audio).run(), 10)
            assert caught.value.reason == outcome
    finally:
        await stop_link(link, task)


async def test_the_device_ends_the_conversation(edge):
    async def script(e: FakeEdge, frame: dict[str, Any]) -> None:
        if frame["type"] == "wake":
            e.send(
                {
                    "type": "wake_ack",
                    "wakeId": frame["wakeId"],
                    "conversationId": "c",
                    "sessionId": "s",
                }
            )
        elif frame["type"] == "end":
            e.send(
                {"type": "conversation_ended", "wakeId": frame["wakeId"], "reason": "device_end"}
            )

    edge.on_frame = script
    link, task = await connected_link(edge)
    audio = MemoryAudio(speech(5.0), realtime=True)
    await audio.start()
    call = conversation(link, audio)
    run = asyncio.create_task(call.run())
    try:
        await asyncio.sleep(1.0)
        call.stop(EndReason.ENDED_BY_DEVICE)
        result = await asyncio.wait_for(run, 5)
    finally:
        await stop_link(link, task)
    assert result.reason == EndReason.ENDED_BY_DEVICE
    assert edge.frames_of("end")[0]["reason"] == "user_end"


async def test_a_reconnect_frame_reconnects_with_a_fresh_token(edge):
    issued: list[str] = []
    link, task = await connected_link(edge, issued)
    first = edge.connects
    edge.send({"type": "reconnect", "after_ms": 0, "reason": "turn_refresh"})
    try:
        for _ in range(200):
            if edge.connects > first and link.connected:
                break
            await asyncio.sleep(0.05)
        assert edge.connects == first + 1 and link.connected
        assert [h["connectionToken"] for h in edge.hellos] == ["tok-1", "tok-2"]
    finally:
        await stop_link(link, task)


async def test_a_replaced_connection_does_not_reconnect(edge):
    link, task = await connected_link(edge)
    edge.send({"type": "close", "reason": "replaced"})
    try:
        await wait_for(lambda: link.status == "closed:replaced")
        await asyncio.sleep(0.3)
        assert not link.connected and edge.connects == 1  # asked again only in about an hour
        assert link.fallback_reason == "edge_not_connected"
    finally:
        await stop_link(link, task)


async def test_a_wake_while_the_link_is_down_uses_the_usual_path():
    device = RoarkDevice("key", "agent", audio=MemoryAudio(speech(0.1)), persistent=True)
    used: list[str] = []

    async def usual(audio: Any = None) -> Any:
        used.append("usual")
        return "result"

    class DownLink:
        connected = False
        unresponsive = False
        fallback_reason = "edge_reconnecting:drain"

    device.talk = usual  # type: ignore[method-assign]
    device._edge = DownLink()  # type: ignore[assignment]
    assert await device._talk_any(device._require_audio()) == "result"
    assert used == ["usual"]
    assert device.fallback_reason == "edge_reconnecting:drain"


def test_the_device_id_is_generated_once_and_kept(tmp_path, monkeypatch):
    monkeypatch.delenv("ROARK_DEVICE_ID", raising=False)
    path = tmp_path / "device-id"
    first = default_device_id(path)
    assert default_device_id(path) == first
    monkeypatch.setenv("ROARK_DEVICE_ID", "fixed")
    assert default_device_id(path) == "fixed"


def test_the_device_id_lives_in_a_writable_state_directory(tmp_path, monkeypatch):
    for name in ("ROARK_DEVICE_ID", "ROARK_DEVICE_ID_FILE", "XDG_STATE_HOME"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("STATE_DIRECTORY", str(tmp_path / "state"))
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    first = default_device_id()
    assert (tmp_path / "state" / "device-id").read_text().strip() == first
    assert default_device_id() == first
    # No state directory, and a read-only home: the cache keeps it.
    monkeypatch.delenv("STATE_DIRECTORY")
    home = tmp_path / "home"
    home.mkdir()
    home.chmod(0o500)
    try:
        second = default_device_id()
        assert (tmp_path / "cache" / "roark-device" / "device-id").read_text().strip() == second
        assert default_device_id() == second
    finally:
        home.chmod(0o700)


# --- the link's lifecycle, on a scripted connect and a fake clock ------------------------------


class FakeClock:
    def __init__(self) -> None:
        self.t = 1000.0

    def __call__(self) -> float:
        return self.t


class OpenChannel:
    def __init__(self) -> None:
        self.readyState = "open"
        self.sent: list[dict[str, Any]] = []

    def send(self, raw: str) -> None:
        self.sent.append(json.loads(raw))

    def close(self) -> None:
        self.readyState = "closed"


def scripted_link(outcomes: list[Any], tickets: Any = None) -> tuple[EdgeLink, list[float]]:
    """A link whose connects follow ``outcomes``: an exception raised, ("up", held, reason) for
    a link that stays up ``held`` s and goes down for ``reason``; past the end it stops."""
    clock = FakeClock()
    sleeps: list[float] = []

    async def sleep(secs: float) -> None:
        sleeps.append(secs)
        clock.t += secs
        await asyncio.sleep(0)

    link = EdgeLink(
        tickets or (lambda: EdgeTicket("t", "ws://edge", [])),
        device_id="d",
        rng=random.Random(7),
        clock=clock,
        sleep=sleep,
    )

    async def connect(ticket: EdgeTicket) -> None:
        link._down.clear()
        if not outcomes:
            link.stop()
            raise EdgeError("closed")
        outcome = outcomes.pop(0)
        if isinstance(outcome, BaseException):
            raise outcome
        _, held, reason = outcome
        link._channel = OpenChannel()

        def down() -> None:
            clock.t += held
            link._go_down(reason)

        asyncio.get_running_loop().call_soon(down)

    link._connect = connect  # type: ignore[method-assign]
    return link, sleeps


def assert_backoff(sleeps: list[float], attempts: list[int]) -> None:
    assert len(sleeps) == len(attempts), sleeps
    for secs, attempt in zip(sleeps, attempts, strict=True):
        cap = min(60.0, 2.0 ** (attempt - 1))
        assert cap / 2 <= secs <= cap, (sleeps, attempts)


async def test_failed_connects_back_off_exponentially_with_jitter():
    calls = 0

    def tickets() -> EdgeTicket:
        nonlocal calls
        calls += 1
        if calls > 8:
            link.stop()
        raise RoarkApiError("mint failed", step="edge connection")

    link, sleeps = scripted_link([], tickets)
    await asyncio.wait_for(link.run(), 5)
    assert_backoff(sleeps, [1, 2, 3, 4, 5, 6, 7, 8])  # 1, 2, 4 ... 60 s at most
    assert link.status == "closed:stopped"


async def test_a_draining_edge_is_retried_at_once_only_the_first_time():
    link, sleeps = scripted_link([EdgeError("draining")] * 4)
    await asyncio.wait_for(link.run(), 5)
    assert_backoff(sleeps, [1, 2, 3])


async def test_the_backoff_starts_over_only_after_a_link_has_held():
    link, sleeps = scripted_link(
        [
            ("up", 5.0, "data channel closed"),  # accepted, then dropped: still backing off
            ("up", 5.0, "data channel closed"),
            ("up", 5.0, "data channel closed"),
            ("up", 120.0, "data channel closed"),  # held two minutes: the backoff starts over
        ]
    )
    await asyncio.wait_for(link.run(), 5)
    assert_backoff(sleeps, [1, 2, 3, 1])


@pytest.mark.parametrize("how", ["error", "close"])
async def test_a_refused_device_asks_again_only_after_about_an_hour(how):
    refusal: Any = EdgeError("forbidden") if how == "error" else ("up", 1.0, "forbidden")
    link, sleeps = scripted_link([refusal])
    seen: list[str] = []
    link.on_change = lambda connected: seen.append(link.status)
    await asyncio.wait_for(link.run(), 5)
    assert "closed:forbidden" in seen
    assert (
        len(sleeps) == 1 and 0.8 * FORBIDDEN_RETRY_SECS <= sleeps[0] <= 1.2 * FORBIDDEN_RETRY_SECS
    )


async def test_a_project_not_enabled_is_asked_again_later_with_jitter():
    calls = 0

    def tickets() -> EdgeTicket:
        nonlocal calls
        calls += 1
        if calls > 2:
            link.stop()
        raise EdgeNotEnabledError("403")

    link, sleeps = scripted_link([], tickets)
    seen: list[str] = []
    link.on_change = lambda connected: seen.append(link.status)
    await asyncio.wait_for(link.run(), 5)
    assert seen[0] == "not_enabled"
    assert len(sleeps) == 2 and sleeps[0] != sleeps[1]
    assert all(0.8 * NOT_ENABLED_RETRY_SECS <= s <= 1.2 * NOT_ENABLED_RETRY_SECS for s in sleeps)


async def test_claim_connection_reads_a_403_as_not_enabled():
    seen: list[dict[str, Any]] = []

    async def connections(request: web.Request) -> web.Response:
        seen.append(await request.json())
        return web.json_response({"error": {"code": "forbidden"}}, status=403)

    app = web.Application()
    app.router.add_post("/v1/devices/connections", connections)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    port = site._server.sockets[0].getsockname()[1]  # type: ignore[union-attr]
    try:
        with pytest.raises(EdgeNotEnabledError):
            await claim_connection(f"http://127.0.0.1:{port}", "key", "agent", "dev-1")
    finally:
        await runner.cleanup()
    assert seen == [{"agentId": "agent", "deviceId": "dev-1"}]


async def test_a_4003_close_reads_as_forbidden(edge):
    edge.refuse_code = 4003
    link = EdgeLink(lambda: EdgeTicket("t", edge.url, []), device_id="dev-1")
    task = asyncio.create_task(link.run())
    try:
        await wait_for(lambda: link.status == "closed:forbidden")
        assert edge.connects == 1
    finally:
        await stop_link(link, task)


async def test_a_ping_unanswered_for_5_s_turns_a_wake_away_at_once():
    link, _ = scripted_link([])
    link.status, link._channel = "connected", OpenChannel()
    assert link.connected
    link._unanswered, link._ping_at = 1, link._clock()
    link._clock.t += 4.0  # type: ignore[attr-defined]
    assert link.connected
    link._clock.t += 1.5  # type: ignore[attr-defined]
    assert not link.connected and link.fallback_reason == "edge_unresponsive"
    link._on_message(json.dumps({"v": 1, "type": "pong"}))
    assert link.connected


# --- the link and a conversation, against the fake edge ---------------------------------------


async def test_a_reconnect_during_a_wake_falls_back_at_once(edge):
    async def script(e: FakeEdge, frame: dict[str, Any]) -> None:
        if frame["type"] == "wake":
            e.send({"type": "reconnect", "after_ms": 0, "reason": "drain"})

    edge.on_frame = script
    link, task = await connected_link(edge)
    audio = MemoryAudio(speech(2.0), realtime=True)
    await audio.start()
    started = time.monotonic()
    try:
        with pytest.raises(EdgeFallbackError) as caught:
            await asyncio.wait_for(
                conversation(link, audio, wake_ack_secs=3.0).run([speech(0.02)] * 10), 10
            )
    finally:
        await stop_link(link, task)
    assert caught.value.reason == "edge_reconnecting:drain"
    assert time.monotonic() - started < 1.5  # not the whole ack wait
    assert len(caught.value.heard) >= 10


async def test_a_reconnect_keeps_the_old_link_up_for_after_ms(edge):
    link, task = await connected_link(edge)
    edge.send({"type": "reconnect", "after_ms": 800, "reason": "max_age"})
    try:
        await asyncio.sleep(0.4)
        assert link.connected and edge.connects == 1
        await wait_for(lambda: edge.connects == 2 and link.connected)
    finally:
        await stop_link(link, task)


async def test_a_close_during_a_conversation_ends_it_at_once(edge):
    async def script(e: FakeEdge, frame: dict[str, Any]) -> None:
        if frame["type"] == "wake":
            ack(e, frame["wakeId"])
            await asyncio.sleep(0.3)
            e.send({"type": "close", "reason": "revoked"})

    edge.on_frame = script
    link, task = await connected_link(edge)
    audio = MemoryAudio(speech(5.0), realtime=True)
    await audio.start()
    try:
        result = await asyncio.wait_for(conversation(link, audio).run(), 5)
    finally:
        await stop_link(link, task)
    assert result.reason == EndReason.CONNECTION_LOST and result.detail == "revoked"


async def test_an_edge_that_stops_answering_pings_is_recycled(edge):
    link, task = await connected_link(edge, ping_secs=0.2)
    try:
        edge.answer_pings = False
        await wait_for(lambda: edge.connects == 2, 5)  # two pings unanswered: a fresh link
        edge.answer_pings = True
        await wait_for(lambda: link.connected)
    finally:
        await stop_link(link, task)


async def test_a_cancelled_conversation_still_tells_the_edge(edge):
    async def script(e: FakeEdge, frame: dict[str, Any]) -> None:
        if frame["type"] == "wake":
            ack(e, frame["wakeId"])

    edge.on_frame = script
    link, task = await connected_link(edge)
    audio = MemoryAudio(speech(5.0), realtime=True)
    await audio.start()
    run = asyncio.create_task(conversation(link, audio).run())
    try:
        await wait_for(lambda: link.conversation is not None and link.conversation.session)
        run.cancel()
        with pytest.raises(asyncio.CancelledError):
            await run
        await wait_for(lambda: edge.frames_of("end"))
    finally:
        await stop_link(link, task)
    assert edge.frames_of("end")[0]["reason"] == "user_end"


async def test_silence_before_the_agent_is_live_does_not_end_the_call(edge):
    async def script(e: FakeEdge, frame: dict[str, Any]) -> None:
        if frame["type"] == "wake":
            wake_id = frame["wakeId"]
            ack(e, wake_id)
            await asyncio.sleep(1.2)  # a slow attach
            e.send({"type": "conversation_started", "wakeId": wake_id, "conversationId": "c"})
            await asyncio.sleep(0.3)
            e.send({"type": "conversation_ended", "wakeId": wake_id, "reason": "agent_ended"})

    edge.on_frame = script
    link, task = await connected_link(edge)
    audio = MemoryAudio(realtime=True)  # the user says nothing
    await audio.start()
    try:
        result = await asyncio.wait_for(
            conversation(link, audio, silence_timeout_secs=0.5).run(), 5
        )
    finally:
        await stop_link(link, task)
    assert result.reason == EndReason.AGENT_ENDED


async def test_half_duplex_keeps_the_wake_tone_as_silence_for_the_fallback(edge):
    link, task = await connected_link(edge)
    audio = MemoryAudio(speech(3.0), realtime=True)
    await audio.start()
    audio.play(speech(1.0), 16_000)  # the wake tone, heard back by the mic
    try:
        with pytest.raises(EdgeFallbackError) as caught:
            await asyncio.wait_for(conversation(link, audio, half_duplex=True).run(), 5)
    finally:
        await stop_link(link, task)
    assert caught.value.heard and all(not frame.any() for frame in caught.value.heard)


# --- RoarkDevice in persistent mode -----------------------------------------------------------


def edge_device(link: EdgeLink, **options: Any) -> RoarkDevice:
    device = RoarkDevice(
        "key", "agent", audio=MemoryAudio(speech(5.0), realtime=True), persistent=True, **options
    )
    device._edge = link
    return device


async def test_end_call_while_the_wake_waits_for_its_ack(edge):
    link, task = await connected_link(edge)  # this edge never acks
    device = edge_device(link)
    audio = device._require_audio()
    await audio.start()
    talk = asyncio.create_task(device._talk_edge(audio, link))
    try:
        await wait_for(lambda: edge.frames_of("wake"))
        assert device.end_call()
        result = await asyncio.wait_for(talk, 2)
    finally:
        await stop_link(link, task)
    assert result.reason == EndReason.ENDED_BY_DEVICE
    assert edge.frames_of("end")[0]["reason"] == "user_end"


async def test_end_call_silences_the_agent_before_the_edge_confirms(edge):
    async def script(e: FakeEdge, frame: dict[str, Any]) -> None:
        if frame["type"] == "wake":  # and "end" is never confirmed: the agent talks on
            ack(e, frame["wakeId"])
            assert e.voice is not None
            e.voice.speak()

    edge.on_frame = script
    link, task = await connected_link(edge)
    device = edge_device(link)
    audio = device._require_audio()
    await audio.start()
    talk = asyncio.create_task(device._talk_edge(audio, link))
    try:
        await wait_for(lambda: audio.is_playing)
        audio.play(speech(5.0), 16_000)  # the rest of the sentence, queued
        assert device.end_call()
        assert not audio.is_playing
        played = len(audio.played)
        await asyncio.sleep(0.5)
        assert not talk.done()  # still waiting for the edge
        assert len(audio.played) == played and not audio.is_playing
        result = await asyncio.wait_for(talk, 5)
    finally:
        await stop_link(link, task)
    assert result.reason == EndReason.ENDED_BY_DEVICE


async def test_stop_while_the_context_is_fetched_sends_no_wake(edge):
    link, task = await connected_link(edge)
    fetching = asyncio.Event()

    async def context() -> str:
        fetching.set()
        await asyncio.sleep(0.5)
        return "the lamp is off"

    device = edge_device(link, context=context)
    audio = device._require_audio()
    await audio.start()
    talk = asyncio.create_task(device._talk_edge(audio, link))
    try:
        await asyncio.wait_for(fetching.wait(), 2)
        device.stop()
        result = await asyncio.wait_for(talk, 3)
        await asyncio.sleep(0.2)
    finally:
        await stop_link(link, task)
    assert result.reason == EndReason.STOPPED and not result.connected
    assert edge.frames_of("wake") == [] and edge.frames_of("end") == []


async def test_the_fallback_sends_what_the_edge_heard_first_and_reports_its_reason(
    edge, monkeypatch
):
    from roark_device import client

    link, task = await connected_link(edge)  # this edge never acks
    states: list[tuple[DeviceState, str | None]] = []
    device = edge_device(link, edge_wake_ack_secs=0.4)
    device.on_state = lambda state: states.append((state, device.fallback_reason))
    marker = np.full(320, 1234, dtype=np.int16)
    device._pre_wake.extend([marker] * 10)
    taken: list[list[Any]] = []

    class Recording(client.SpeechBuffer):
        async def take(self) -> list[Any]:
            frames = await super().take()
            taken.append(frames)
            return frames

    async def no_connect() -> Any:
        await asyncio.sleep(0.1)
        raise RoarkApiError("no network", step="mint")

    monkeypatch.setattr(client, "SpeechBuffer", Recording)
    device.connect_with_retry = no_connect  # type: ignore[method-assign]
    audio = device._require_audio()
    await audio.start()
    try:
        with pytest.raises(RoarkApiError):
            await asyncio.wait_for(device._talk_any(audio), 5)
    finally:
        await stop_link(link, task)
    assert device.fallback_reason == "wake_timeout"
    assert states[-1] == (DeviceState.CONNECTING, "wake_timeout")
    # The usual path's pre-roll starts with the pre-wake frames, then the ~0.4 s that went
    # to the edge, then what it heard itself.
    frames = taken[0]
    assert all((f == 1234).all() for f in frames[:10])
    assert len(frames) >= 10 + 15


async def test_a_warm_session_is_held_only_while_the_link_is_down():
    device = RoarkDevice(
        "key", "agent", audio=MemoryAudio(), persistent=True, warm_session=True, max_call_secs=600
    )
    ended: list[str] = []

    class Warm:
        async def end(self) -> None:
            ended.append("warm")

    class Link:
        connected = True
        status = "connected"

    device._edge = Link()  # type: ignore[assignment]
    device._keep_warm()
    assert device._warm_task is None  # the link is up: no second slot
    device._warm = Warm()  # type: ignore[assignment]
    device._on_edge_change(True)  # e.g. a warm session from before the link came up
    assert device._warm is None
    await asyncio.gather(*device._background)
    assert ended == ["warm"]
    Link.connected, Link.status = False, "reconnecting:backoff"
    device._running, device.state = True, DeviceState.IDLE
    opened = asyncio.Event()

    async def open_ahead() -> Any:
        opened.set()
        await asyncio.sleep(10)

    device.open_ahead = open_ahead  # type: ignore[method-assign]
    device._on_edge_change(False)  # the link went down while idle: warm one now
    await asyncio.wait_for(opened.wait(), 2)
    await device._drop_warm()


TOOLS = [
    {
        "name": "set_light",
        "description": "Turn the light on or off",
        "parameters": {"type": "object"},
    }
]


def acking(edge: FakeEdge, *, reject_unknown: bool = True):
    """Acks a wake whose tools the edge holds (or carries inline); else tools_unknown."""

    async def script(e: FakeEdge, frame: dict[str, Any]) -> None:
        if frame["type"] == "wake":
            known = "tools" in frame or "toolsHash" not in frame or frame["toolsHash"] == e.held
            if reject_unknown and not known:
                e.send(
                    {"type": "wake_rejected", "wakeId": frame["wakeId"], "reason": "tools_unknown"}
                )
                return
            e.send(
                {
                    "type": "wake_ack",
                    "wakeId": frame["wakeId"],
                    "conversationId": "c",
                    "sessionId": "s",
                }
            )
            await asyncio.sleep(0.2)
            e.send(
                {"type": "conversation_ended", "wakeId": frame["wakeId"], "reason": "agent_ended"}
            )

    edge.on_frame = script


async def wait_for_config(edge: FakeEdge) -> None:
    for _ in range(40):
        if edge.configs:
            return
        await asyncio.sleep(0.05)


async def test_tools_go_ahead_of_the_wake_when_the_edge_takes_device_config(edge):
    edge.features = ["device_config"]
    acking(edge)
    link, task = await connected_link(edge, tools=TOOLS)
    await wait_for_config(edge)
    audio = MemoryAudio(speech(1.0), realtime=True)
    await audio.start()
    try:
        result = await asyncio.wait_for(conversation(link, audio).run(tools=TOOLS), 10)
    finally:
        await stop_link(link, task)
    assert result.reason == EndReason.AGENT_ENDED
    # Sent once at connect, hash over the bytes; the wake carries only the hash.
    assert len(edge.configs) == 1 and edge.configs[0][1]
    wake = edge.frames_of("wake")[0]
    assert "tools" not in wake and wake["toolsHash"] == edge.configs[0][0]


async def test_changed_tools_go_out_again_before_the_wake(edge):
    edge.features = ["device_config"]
    acking(edge)
    link, task = await connected_link(edge, tools=TOOLS)
    await wait_for_config(edge)
    audio = MemoryAudio(speech(1.0), realtime=True)
    await audio.start()
    more = [
        *TOOLS,
        {"name": "get_time", "description": "The time", "parameters": {"type": "object"}},
    ]
    try:
        await asyncio.wait_for(conversation(link, audio).run(tools=more), 10)
    finally:
        await stop_link(link, task)
    assert len(edge.configs) == 2 and all(ok for _, ok in edge.configs)
    assert edge.frames_of("wake")[0]["toolsHash"] == edge.configs[1][0]


async def test_tools_unknown_resends_them_and_wakes_again_inline(edge):
    edge.features = ["device_config"]
    acking(edge)
    link, task = await connected_link(edge, tools=TOOLS)
    await wait_for_config(edge)
    edge.held = None  # the edge lost them (a restart, say)
    audio = MemoryAudio(speech(2.0), realtime=True)
    await audio.start()
    try:
        result = await asyncio.wait_for(conversation(link, audio).run(tools=TOOLS), 10)
    finally:
        await stop_link(link, task)
    assert result.reason == EndReason.AGENT_ENDED
    first, second = edge.frames_of("wake")
    assert "toolsHash" in first and second["tools"] == TOOLS
    assert second["wakeId"] != first["wakeId"]
    assert len(edge.configs) == 2  # sent again before the second wake


async def test_without_the_feature_the_tools_go_inline(edge):
    acking(edge)
    link, task = await connected_link(edge, tools=TOOLS)
    audio = MemoryAudio(speech(1.0), realtime=True)
    await audio.start()
    try:
        await asyncio.wait_for(conversation(link, audio).run(tools=TOOLS), 10)
    finally:
        await stop_link(link, task)
    assert edge.configs == []
    assert edge.frames_of("wake")[0]["tools"] == TOOLS
