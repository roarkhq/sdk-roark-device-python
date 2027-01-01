"""run_simulation over a (fake) device edge: real WebRTC, the agent's events and the echo."""

from __future__ import annotations

import asyncio
import time
from typing import Any

import pytest

pytest.importorskip("aiortc")

from test_edge import EdgeTicket, FakeEdge, ack, edge  # noqa: F401
from test_simulate import tone

from roark_device.audio.base import SAMPLE_RATE, dbfs
from roark_device.audio.virtual import Clip, Silence, Wait, read_wav
from roark_device.config import DeviceConfig
from roark_device.simulate import Expect, SimScenario, run_simulation


class WakesOnSound:
    name = "sound"

    def feed(self, frame: Any) -> bool:
        return bool(abs(frame).max() > 1000)

    def reset(self) -> None:
        pass


@pytest.mark.parametrize(
    ("profile", "hears_echo"),
    [("mele-n150-respeaker-xvf3800-aec", True), ("mele-n150-respeaker-xvf3800", False)],
)
async def test_the_agents_events_reach_the_summary_and_its_echo_the_edge(
    edge: FakeEdge,  # noqa: F811
    tmp_path: Any,
    profile: str,
    hears_echo: bool,
) -> None:
    speaking: list[float] = []

    async def script(e: FakeEdge, frame: dict[str, Any]) -> None:
        if frame["type"] != "wake":
            return
        wake_id = frame["wakeId"]
        ack(e, wake_id)
        e.send({"type": "conversation_started", "wakeId": wake_id, "conversationId": "c"})
        e.send({"type": "turn_state", "state": "thinking"})
        await asyncio.sleep(1.0)
        assert e.voice is not None
        e.voice.speak()
        e.send({"type": "turn_latency", "latencyMs": 820, "sttMs": 200, "llmMs": 400})
        speaking.append(time.monotonic())
        await asyncio.sleep(1.5)
        speaking.append(time.monotonic())
        e.send({"type": "conversation_ended", "wakeId": wake_id, "reason": "agent_ended"})

    edge.on_frame = script
    config = DeviceConfig(
        api_key="k", agent_id="a", persistent=True, device_id="sim", earcons=False
    )
    outcome = await run_simulation(
        SimScenario.of(
            "edge", expect=Expect(wake=True, session=True, agent_audio=True), timeout_secs=20
        ),
        config,
        tmp_path,
        wake_word=WakesOnSound(),
        edge_tickets=lambda: EdgeTicket("tok", edge.url, []),
        echo=lambda _: None,
        steps=[Wait("edge"), Clip(tone(0.2), "wake"), Silence(5)],
        profile=profile,
    )
    summary = outcome.summary
    assert outcome.passed, summary
    (latency,) = summary["turn_latency"]
    assert (latency["latency_ms"], latency["stt_ms"], latency["tts_ms"]) == (820.0, 200.0, None)
    assert summary["events_received"] == {"connected": 1, "turn_state": 1, "turn_latency": 1}

    # Nobody speaks here but the agent, so what the microphone and the edge hear then is the
    # device's own speaker.
    start, end = speaking
    at_edge = max(level for at, level in edge.heard if start + 0.6 < at < end)
    spoke_at = round(summary["timings_secs"]["first_agent_audio"] + 0.5) * SAMPLE_RATE
    mic = read_wav(tmp_path / "mic.wav")[spoke_at:]
    speaker = read_wav(tmp_path / "speaker.wav")[spoke_at:]
    if hears_echo:
        assert dbfs(mic) - dbfs(speaker) == pytest.approx(-25, abs=1)
        assert at_edge > 100
    else:
        assert not mic.any() and at_edge < 20
