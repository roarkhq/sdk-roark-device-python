"""roark_device.ui: captions per turn, the screen's states, levels and the event stream."""

from __future__ import annotations

import asyncio
import json
from typing import Any

import aiohttp
import numpy as np

from roark_device.audio.memory import MemoryAudio
from roark_device.events import parse_agent_event
from roark_device.ui import Captions, DeviceUI, LevelAudio, level


def transcript(role: str, text: str, final: bool) -> Any:
    return parse_agent_event(
        json.dumps({"type": "transcript", "role": role, "text": text, "final": final})
    )


def turn_state(state: str) -> Any:
    return parse_agent_event(json.dumps({"type": "turn_state", "state": state}))


# --- captions ---------------------------------------------------------------------------------


def test_captions_number_turns_and_replace_partials() -> None:
    c = Captions()
    a = c.feed("user", "What's the", False)
    b = c.feed("user", "What's the weather", True)
    d = c.feed("assistant", "It's sunny", False)
    assert a is not None and b is not None and d is not None
    assert (a["turn"], b["turn"], d["turn"]) == (1, 1, 2)
    assert b["final"] and b["text"] == "What's the weather"


def stale_call(c: Captions) -> None:
    c.feed("user", "What's the weather like", True)
    c.feed("assistant", "Sunny.", True)
    c.feed("user", "Okay, thank you", True)
    c.feed("assistant", "Any", False)


def test_captions_cut_earlier_user_turns_from_a_stale_turn() -> None:
    # Before app-agent-service PR 586: the late final is re-sent alone during the reply,
    # then the next turn's partials start with it.
    c = Captions()
    stale_call(c)
    assert c.feed("user", "Okay, thank you", False) is None  # the repeat, held back
    c.feed("assistant", "Any time.", True)
    first = c.feed("user", "Okay, thank you Tell", False)
    later = c.feed("user", "Okay, thank you Tell me a joke", False)
    assert first is not None and first["text"] == "Tell"
    assert (
        later is not None and later["text"] == "Tell me a joke" and later["turn"] == first["turn"]
    )


def test_captions_cut_a_run_of_several_earlier_turns() -> None:
    c = Captions()
    stale_call(c)
    assert c.feed("user", "What's the weather like Okay, thank you", False) is None
    c.feed("assistant", "Any time.", True)
    msg = c.feed("user", "What's the weather like Okay, thank you Tell me a joke", False)
    assert msg is not None and msg["text"] == "Tell me a joke"


def test_captions_leave_clean_turns_alone() -> None:
    # After PR 586 the partials are clean. A turn that starts like an earlier one keeps its
    # words, as a first message or after growing from a repeat of it.
    cases = [
        ("Yes", "Yesterday I left"),
        ("No", "No, cancel it"),
        ("Turn on the light", "Turn on the light in the kitchen"),
    ]
    for earlier, now in cases:
        c = Captions()
        c.feed("user", earlier, True)
        c.feed("assistant", "Okay.", True)
        msg = c.feed("user", now, False)
        assert msg is not None and msg["text"] == now, (earlier, now)
        final = c.feed("user", now, True)
        assert final is not None and final["text"] == now, (earlier, now)
    c = Captions()
    c.feed("user", "No", True)
    c.feed("assistant", "Okay.", True)
    assert c.feed("user", "No", False) is None  # could be the stale repeat: held
    msg = c.feed("user", "No, cancel it", False)
    assert msg is not None and msg["text"] == "No, cancel it"


def test_captions_show_a_repeated_answer() -> None:
    c = Captions()
    c.feed("user", "Yes", True)
    c.feed("assistant", "Sure?", True)
    assert c.feed("user", "Yes", False) is None
    msg = c.feed("user", "Yes", True)
    assert msg is not None and msg["text"] == "Yes"


def test_captions_decide_once_per_turn() -> None:
    c = Captions()
    c.feed("user", "Turn on the light", True)
    c.feed("assistant", "Done.", True)
    c.feed("user", "Turn", False)  # passes untouched: this turn is never cut
    msg = c.feed("user", "Turn on the light in the kitchen", False)
    assert msg is not None and msg["text"] == "Turn on the light in the kitchen"


def test_captions_without_stripping() -> None:
    c = Captions(strip_stale_prefix=False)
    stale_call(c)
    repeat = c.feed("user", "Okay, thank you", False)
    assert repeat is not None and repeat["text"] == "Okay, thank you"


def test_captions_remember_a_user_turn_with_no_final() -> None:
    c = Captions()
    c.feed("user", "Turn on the lights", False)
    c.feed("assistant", "Done", False)
    assert c.feed("user", "Turn on the lights", False) is None
    c.feed("assistant", "Done.", True)
    msg = c.feed("user", "Turn on the lights And the fan", False)
    assert msg is not None and msg["text"] == "And the fan"


def test_captions_reset_per_call() -> None:
    c = Captions()
    c.feed("user", "Hello", True)
    c.reset()
    msg = c.feed("user", "Hello there", False)
    assert msg is not None and msg["text"] == "Hello there" and msg["turn"] == 1


def test_level_is_log_scaled() -> None:
    assert level(0) == 0.0
    assert level(6000) == 1.0
    assert 0.4 < level(600) < 0.6
    assert level(60_000) == 1.0


# --- states -----------------------------------------------------------------------------------


def test_states_through_a_call() -> None:
    ui = DeviceUI()
    seen: list[str] = []
    ui.send = lambda msg, sticky=None: seen.append(msg["state"]) if msg["type"] == "state" else None  # type: ignore[method-assign]
    ui.device_state("connecting")
    ui.device_state("in_call")
    ui.agent_event(turn_state("user_speaking"))
    ui.agent_event(transcript("user", "Lights on", True))
    ui.agent_event(turn_state("idle"))
    ui.device_state("idle")
    assert seen == ["wake", "listening", "thinking", "listening", "idle"]


def test_a_call_ended_while_starting_stays_idle() -> None:
    ui = DeviceUI()
    ui.device_state("connecting")
    ui._from_page({"type": "stop"})
    ui.device_state("in_call")  # the call was already up when the stop landed
    assert ui.state == "idle"


def test_calls_are_numbered() -> None:
    ui = DeviceUI()
    sent: list[dict[str, Any]] = []
    ui.send = lambda msg, sticky=None: sent.append(msg)  # type: ignore[method-assign]
    for _ in range(2):
        ui.device_state("connecting")
        ui.device_state("in_call")
        ui.agent_event(transcript("user", "Hi", True))
        ui.device_state("idle")
    captions = [m for m in sent if m["type"] == "transcript"]
    assert [(m["call"], m["turn"]) for m in captions] == [(1, 1), (2, 1)]
    assert {m["call"] for m in sent if m["type"] == "state" and m["state"] == "wake"} == {1, 2}


def test_url_and_loopback() -> None:
    assert DeviceUI().url == "http://localhost:8787"
    assert DeviceUI("::1").url == "http://[::1]:8787"
    assert DeviceUI("::1").loopback and DeviceUI("127.0.0.1").loopback
    assert not DeviceUI("0.0.0.0").loopback and not DeviceUI("192.168.1.5").loopback
    assert DeviceUI("192.168.1.5").allowed_origins() >= {"http://192.168.1.5:8787"}


def test_confirm_has_no_tone_by_default() -> None:
    ui = DeviceUI()
    sent: list[dict[str, Any]] = []
    ui.send = lambda msg, sticky=None: sent.append(msg)  # type: ignore[method-assign]
    ui.confirm("a", "Save it?")
    ui.confirm("b", "Delete it?", tone="danger")
    assert "tone" not in sent[0] and sent[1]["tone"] == "danger"


async def test_agent_states_wait_for_the_speaker() -> None:
    ui = DeviceUI()
    audio = MemoryAudio()
    ui.wrap_audio(audio)
    ui.device_state("connecting")
    ui.device_state("in_call")
    ui.set_state("speaking")
    audio.play(np.full(16_000, 3000, dtype=np.int16), 16_000)
    ui.agent_event(turn_state("idle"))
    assert ui.state == "speaking"


def test_a_new_call_starts_with_fresh_captions() -> None:
    ui = DeviceUI()
    ui.captions.feed("user", "Hello", True)
    ui.device_state("connecting")
    msg = ui.captions.feed("user", "Hello there", False)
    assert msg is not None and msg["text"] == "Hello there"


# --- audio ------------------------------------------------------------------------------------


async def test_level_audio_passes_through_and_measures() -> None:
    mic = np.full(16_000, 2000, dtype=np.int16)
    inner = MemoryAudio(mic)
    audio = LevelAudio(inner)
    await audio.start()
    frame = await audio.read()
    assert len(frame) and audio.mic_rms > 1900
    audio.play(np.full(1600, 1000, dtype=np.int16), 16_000)
    assert inner.played and audio.output_level() > 900
    audio.clear_playback()
    assert audio.output_level() == 0.0
    assert audio.realtime is False  # other attributes reach the wrapped audio


# --- the server -------------------------------------------------------------------------------


class FakeDevice:
    def __init__(self) -> None:
        self.on_state: Any = None
        self.on_event: Any = None
        self.triggered = 0
        self.ended = 0

    def trigger(self) -> bool:
        self.triggered += 1
        return True

    def end_call(self) -> bool:
        self.ended += 1
        return True


async def next_of(ws: aiohttp.ClientWebSocketResponse, kind: str) -> dict[str, Any]:
    while True:
        msg = json.loads((await asyncio.wait_for(ws.receive(), 2)).data)
        if msg["type"] == kind:
            return msg  # type: ignore[no-any-return]


async def test_event_stream_and_taps() -> None:
    device = FakeDevice()
    seen_events: list[Any] = []
    device.on_event = seen_events.append
    ui = DeviceUI(port=0)
    ui.attach(device)  # type: ignore[arg-type]
    ui.timers([("t1", "pasta", 2e9)])
    async with ui, aiohttp.ClientSession() as http:
        async with http.get(ui.url) as page:
            assert page.status == 200 and "roark-device-ui" in await page.text()
        async with http.get(ui.url + "/roark-device-ui.js") as js:
            assert js.status == 200 and "customElements.define" in await js.text()
        async with http.ws_connect(ui.url + "/events") as ws:
            first = json.loads((await asyncio.wait_for(ws.receive(), 2)).data)
            assert first["type"] == "hello" and first["protocol"] == 1 and first["sdk"]
            timers = await next_of(ws, "timers")  # sticky: sent to a page that connects later
            assert timers["timers"][0]["label"] == "pasta"
            await device.on_state("connecting")
            assert (await next_of(ws, "state"))["state"] == "wake"
            event = transcript("user", "Lights on", False)
            await device.on_event(event)
            caption = await next_of(ws, "transcript")
            assert caption["text"] == "Lights on" and (caption["call"], caption["turn"]) == (1, 1)
            assert seen_events == [event]  # the device's own callback still runs
            await ws.send_json({"type": "tap"})
            await ws.send_json({"type": "stop"})
            assert (await next_of(ws, "state"))["state"] == "idle"
            assert (device.triggered, device.ended) == (1, 1)


async def test_pages_from_other_origins_are_refused() -> None:
    device = FakeDevice()
    ui = DeviceUI(port=0, origins=["http://dash.local:8123/"])
    ui.attach(device)  # type: ignore[arg-type]
    async with ui, aiohttp.ClientSession() as http:
        url = ui.url + "/events"
        for origin in (
            f"http://localhost:{ui.port}",
            f"http://127.0.0.1:{ui.port}",
            "http://dash.local:8123",
        ):
            async with http.ws_connect(url, origin=origin) as ws:
                assert (await next_of(ws, "hello"))["protocol"] == 1
        for origin in ("https://evil.example", f"http://localhost:{ui.port + 1}", "null"):
            try:
                async with http.ws_connect(url, origin=origin) as ws:
                    await ws.send_json({"type": "tap"})
                raise AssertionError(f"{origin} was let in")
            except aiohttp.WSServerHandshakeError as e:
                assert e.status == 403
        assert device.triggered == 0


async def test_token() -> None:
    ui = DeviceUI(port=0, token="s3cret")
    async with ui, aiohttp.ClientSession() as http:
        async with http.get(ui.url) as page:
            assert page.status == 403
        async with http.get(ui.url + "/?token=s3cret") as page:
            assert page.status == 200
        try:
            async with http.ws_connect(ui.url + "/events"):
                raise AssertionError("no token was let in")
        except aiohttp.WSServerHandshakeError as e:
            assert e.status == 403
        async with http.ws_connect(ui.url + "/events?token=s3cret") as ws:
            assert (await next_of(ws, "hello"))["protocol"] == 1


async def test_a_stalled_page_loses_levels_first() -> None:
    from roark_device.ui import CLIENT_QUEUE, LEVEL_WATERMARK, _Outbox

    ui = DeviceUI()
    outbox = _Outbox()
    ws: Any = object()
    ui._clients[ws] = outbox
    for _ in range(LEVEL_WATERMARK + 5):
        ui.send({"type": "level", "mic": 0.1, "speaker": 0})
    assert len(outbox.items) == LEVEL_WATERMARK  # levels stop being queued
    for i in range(CLIENT_QUEUE - 1):
        ui.send({"type": "action", "id": str(i), "title": "x"})
    # Full: the queued levels make way, so the final caption is kept and the page stays.
    ui.send({"type": "transcript", "role": "user", "text": "Lights on", "final": True})
    assert ws in ui._clients
    assert all(not level for level, _ in outbox.items)
    assert '"Lights on"' in outbox.items[-1][1]


def test_many_sticky_messages_fit() -> None:
    from roark_device.ui import CLIENT_QUEUE, _Outbox

    outbox = _Outbox()
    for i in range(CLIENT_QUEUE + 10):
        outbox.first(str(i))
    assert len(outbox.items) == CLIENT_QUEUE + 10
    # A broadcast before the writer drains them does not close the new page.
    assert outbox.put("caption", is_level=False)


async def test_the_page_opened_by_another_name_with_a_token() -> None:
    # ui_host 0.0.0.0: the page at http://<device>:8787/?token=... sends that origin.
    ui = DeviceUI("0.0.0.0", 0, token="s3cret")
    async with ui, aiohttp.ClientSession() as http:
        url = f"http://127.0.0.1:{ui.port}/events"
        name = f"mypi.local:{ui.port}"
        own = {"Host": name, "Origin": f"http://MyPi.local:{ui.port}"}
        async with http.ws_connect(url + "?token=s3cret", headers=own) as ws:
            assert (await next_of(ws, "hello"))["protocol"] == 1
        for bad_url, headers in (
            (url, own),  # no token
            (url + "?token=s3cret", {"Host": name, "Origin": "http://evil.example"}),
        ):
            try:
                async with http.ws_connect(bad_url, headers=headers):
                    raise AssertionError("let in")
            except aiohttp.WSServerHandshakeError as e:
                assert e.status == 403


def test_mixed_case_host_is_its_own_origin() -> None:
    ui = DeviceUI("MyPi.local", 8787)
    assert ui.allowed_origins() >= {"http://mypi.local:8787"}
