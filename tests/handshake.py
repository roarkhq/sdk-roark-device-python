"""A fake Roark API on 127.0.0.1 that answers the device-channel handshake as the real one does.

Real HTTP (aiohttp's server), so the client's requests, headers and bodies are
exercised end to end; nothing leaves the machine.
"""

from __future__ import annotations

import asyncio
import contextlib
from dataclasses import dataclass, field
from typing import Any

from aiohttp import web
from fakes import OFFER_SDP

AGENT = "3f0c2a52-6a8e-4f2e-9a43-1d2f9c7e0b11"
SESSION = "8d6b9a3e-2c41-4f7a-b0e5-6a1c2d3e4f50"
CLIENT_TOKEN = "rk_ct_test"
SESSION_TOKEN = "rk_st_test"
API_KEY = "rk_test_key"

ICE = [
    {"urls": ["turn:turn.example.com:3478?transport=udp"], "username": "u", "credential": "c"},
    "stun:stun.example.com:3478",
]


@dataclass
class Call:
    step: str
    headers: dict[str, str]
    body: Any
    query: dict[str, str] = field(default_factory=dict)


@dataclass
class FakeRoarkApi:
    """Behaviour knobs, and a record of every request."""

    base_url: str = ""
    calls: list[Call] = field(default_factory=list)
    answered: asyncio.Event = field(default_factory=asyncio.Event)
    released: asyncio.Event = field(default_factory=asyncio.Event)
    answer: Any = None
    ended: int = 0

    # mint: a list of (status, body) to answer in turn; the last one repeats.
    mint_responses: list[tuple[int, Any]] = field(default_factory=list)
    mint_headers: dict[str, str] = field(default_factory=dict)
    # When set, mint waits for it: a call that stays in CONNECTING until the test releases it.
    mint_gate: asyncio.Event | None = None
    open_response: tuple[int, Any] | None = None
    # open: answered with these first, one per request, before the usual behaviour.
    open_refusals: list[tuple[int, Any]] = field(default_factory=list)
    # When set, the first open (only) is held until the test sets it: a slow open in flight.
    first_open_gate: asyncio.Event | None = None
    _first_open_held: bool = False
    connect_response: tuple[int, Any] | None = None
    # connect: answered with these first, one per request, before the usual behaviour.
    connect_refusals: list[tuple[int, Any]] = field(default_factory=list)
    offer_after_polls: int = 1
    never_offer: bool = False
    # Hold a poll with no offer for its waitMs, as an API with the long-poll does.
    hold_polls: bool = False
    status_before_offer: str = "SIGNALING"
    status_after_answer: str = "CONNECTED"
    polls: int = 0
    # A real agent's offer, when a test runs a real WebRTC offerer; else the canned one.
    offer: dict[str, str] | None = None
    on_answer: Any = None
    ice_servers: list[Any] = field(default_factory=lambda: list(ICE))

    def steps(self) -> list[str]:
        return [c.step for c in self.calls]

    def first(self, step: str) -> Call:
        for c in self.calls:
            if c.step == step:
                return c
        raise AssertionError(f"no {step} request; got {self.steps()}")

    def count(self, step: str) -> int:
        return self.steps().count(step)

    # --- handlers -------------------------------------------------------------------------------

    async def _record(self, step: str, request: web.Request) -> Any:
        body = await request.json() if request.can_read_body else None
        self.calls.append(Call(step, dict(request.headers), body, dict(request.query)))
        return body

    async def mint(self, request: web.Request) -> web.Response:
        await self._record("mint", request)
        if self.mint_gate is not None:
            await self.mint_gate.wait()
        if request.match_info["agent_id"] != AGENT:
            return web.json_response(
                {"type": "not_found", "code": "resource_not_found", "message": "No such agent."},
                status=404,
            )
        if self.mint_responses:
            status, body = (
                self.mint_responses.pop(0)
                if len(self.mint_responses) > 1
                else self.mint_responses[0]
            )
            if status != 201:
                return web.json_response(body, status=status, headers=self.mint_headers)
        return web.json_response(
            {
                "data": {
                    "id": SESSION,
                    "agentId": AGENT,
                    "modality": "voice",
                    "channel": "device",
                    "status": "PENDING",
                    "device": {
                        "clientToken": CLIENT_TOKEN,
                        "clientTokenExpiresAt": "2026-12-24T09:02:00.000Z",
                    },
                    "createdAt": "2026-12-24T09:00:00.000Z",
                }
            },
            status=201,
        )

    async def open(self, request: web.Request) -> web.Response:
        await self._record("open", request)
        if self.first_open_gate is not None and not self._first_open_held:
            self._first_open_held = True
            await self.first_open_gate.wait()
        if self.open_refusals:
            status, body = self.open_refusals.pop(0)
            return web.json_response(body, status=status)
        if self.open_response is not None:
            return web.json_response(self.open_response[1], status=self.open_response[0])
        self.answered.clear()
        self.released.clear()
        self.polls = 0
        return web.json_response(
            {
                "data": {
                    "sessionId": SESSION,
                    "sessionToken": SESSION_TOKEN,
                    "expiresAt": "2026-12-24T10:00:00.000Z",
                    "iceServers": self.ice_servers,
                }
            },
            status=201,
        )

    async def connect(self, request: web.Request) -> web.Response:
        await self._record("connect", request)
        if self.connect_refusals:
            status, body = self.connect_refusals.pop(0)
            return web.json_response(body, status=status)
        if self.connect_response is not None:
            return web.json_response(self.connect_response[1], status=self.connect_response[0])
        # Held open until the agent has the answer, as the API does (or the session ends).
        waits = [asyncio.ensure_future(e.wait()) for e in (self.answered, self.released)]
        await asyncio.wait(waits, timeout=5, return_when=asyncio.FIRST_COMPLETED)
        for w in waits:
            w.cancel()
        if not self.answered.is_set():
            return web.json_response(
                {"code": "agent_session_failed", "message": "ended"}, status=500
            )
        return web.json_response({"data": {"ok": True}})

    async def poll(self, request: web.Request) -> web.Response:
        await self._record("poll", request)
        self.polls += 1
        if self.answered.is_set():
            return web.json_response({"data": {"status": self.status_after_answer, "offer": None}})
        if self.never_offer or self.polls <= self.offer_after_polls:
            if self.hold_polls and "waitMs" in request.query:
                # Held until its wait is up, or the session ends.
                with contextlib.suppress(TimeoutError):
                    await asyncio.wait_for(
                        self.released.wait(), min(int(request.query["waitMs"]), 10_000) / 1000
                    )
            return web.json_response({"data": {"status": self.status_before_offer, "offer": None}})
        offer = self.offer or {"type": "offer", "sdp": OFFER_SDP}
        return web.json_response({"data": {"status": "SIGNALING", "offer": offer}})

    async def post_answer(self, request: web.Request) -> web.Response:
        self.answer = await self._record("answer", request)
        if self.on_answer is not None:
            await self.on_answer(self.answer)
        self.answered.set()
        return web.json_response({"data": {"ok": True}})

    async def end(self, request: web.Request) -> web.Response:
        await self._record("end", request)
        self.ended += 1
        self.released.set()
        return web.json_response({"data": {"ok": True}})

    def app(self) -> web.Application:
        app = web.Application()
        app.router.add_post("/v1/agent/{agent_id}/conversations", self.mint)
        app.router.add_post("/v1/web/voice/sessions", self.open)
        app.router.add_get("/v1/web/voice/sessions/{sid}", self.poll)
        app.router.add_post("/v1/web/voice/sessions/{sid}/connect", self.connect)
        app.router.add_post("/v1/web/voice/sessions/{sid}/answer", self.post_answer)
        app.router.add_post("/v1/web/voice/sessions/{sid}/end", self.end)
        return app


async def start_fake_api(api: FakeRoarkApi) -> web.AppRunner:
    runner = web.AppRunner(api.app())
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    port = site._server.sockets[0].getsockname()[1]  # type: ignore[union-attr]
    api.base_url = f"http://127.0.0.1:{port}"
    return runner
