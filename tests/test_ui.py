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


def test_captions_cut_earlier_user_turns_from_a_partial() -> None:
    # A speech-to-speech runtime's late final lands after its partial buffer was reset, so
    # the next turn's partials start with the earlier turns.
    c = Captions()
    c.feed("user", "What's the weather like", True)
    c.feed("assistant", "Sunny.", True)
    c.feed("user", "Okay, thank you", True)
    c.feed("assistant", "Any time.", True)
    msg = c.feed("user", "What's the weather like Okay, thank you Tell me a joke", False)
    assert msg is not None and msg["text"] == "Tell me a joke"
    # Saying the same thing again is not cut to nothing.
    again = c.feed("user", "Okay, thank you", True)
    assert again is not None and again["text"] == "Okay, thank you"


def test_captions_remember_a_user_turn_with_no_final() -> None:
    c = Captions()
    c.feed("user", "Turn on the lights", False)
    c.feed("assistant", "Done.", True)
    msg = c.feed("user", "Turn on the lights and the fan", False)
    assert msg is not None and msg["text"] == "and the fan"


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
            hello = await next_of(ws, "hello")
            assert hello["protocol"] == 1
            timers = await next_of(ws, "timers")  # sticky: sent to a page that connects later
            assert timers["timers"][0]["label"] == "pasta"
            await device.on_state("connecting")
            assert (await next_of(ws, "state"))["state"] == "wake"
            event = transcript("user", "Lights on", False)
            await device.on_event(event)
            caption = await next_of(ws, "transcript")
            assert caption["text"] == "Lights on" and caption["turn"] == 1
            assert seen_events == [event]  # the device's own callback still runs
            await ws.send_json({"type": "tap"})
            await ws.send_json({"type": "stop"})
            assert (await next_of(ws, "state"))["state"] == "idle"
            assert (device.triggered, device.ended) == (1, 1)
