"""Run one simulator scenario: the real device loop on virtual audio, then a summary.

Everything but the two audio streams is the device's real path: ``RoarkDevice.run(once=True)``
with the real wake-word engine, the pre-wake buffer, the pre-roll, half-duplex, the
resampling, and the call itself (the edge link in persistent mode, else mint and join), with
Opus over WebRTC. The microphone plays the scenario's timeline at real-time pace; the speaker
keeps what it played. ``offline`` stops at the wake: the call is replaced by a stub, so the
wake loop can be checked with no network and no credentials.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import time
from collections import Counter
from collections.abc import Callable
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from roark_device.audio.base import SAMPLE_RATE, dbfs, is_audible
from roark_device.audio.rooms import SPEECH_DB_SPL, room_impulse_response
from roark_device.audio.virtual import (
    Clip,
    EchoPath,
    Gate,
    PlayRecord,
    Silence,
    Step,
    Stream,
    Timeline,
    VirtualAudio,
    read_wav,
)
from roark_device.call import CallResult, EndReason
from roark_device.config import DeviceConfig
from roark_device.errors import ConfigError
from roark_device.simulate.profiles import (
    DEFAULT_MIC_SENSITIVITY_DBFS,
    DeviceProfile,
    get_profile,
)
from roark_device.simulate.scenario import WAITS, ClipStep, SilenceStep, SimScenario, WaitStep

if TYPE_CHECKING:
    from roark_device.client import RoarkDevice

logger = logging.getLogger(__name__)

# The agent has answered once this much of its audio was audible during the call.
MIN_AGENT_SPEECH_SECS = 0.3
# The agent's turn is over after this long without its voice.
AGENT_QUIET_SECS = 3.0
# After the timeline ends: how long a negative run listens on before it is judged.
END_GRACE_SECS = 3.0
POLL_SECS = 0.05


@dataclass
class Recorder:
    """What happened, on the virtual microphone's clock (seconds since it started)."""

    audio: VirtualAudio
    states: list[tuple[float, str]] = field(default_factory=list)
    wake_at: float | None = None
    wake_score: float | None = None
    max_wake_score: float = 0.0
    connecting_at: float | None = None
    session_at: float | None = None
    session_id: str | None = None
    conversation_id: str | None = None
    session_path: str | None = None
    result: CallResult | None = None
    events: list[dict[str, Any]] = field(default_factory=list)
    edge_connected_at: float | None = None
    # The edge conversation (persistent mode), for the SDK's own timestamps of its wake_ack,
    # conversation_started and first agent audio.
    edge_call: Any = None

    def now(self) -> float:
        return round(self.audio.now(), 3)

    @property
    def state(self) -> str | None:
        return self.states[-1][1] if self.states else None

    def agent_plays(self, since: float | None = None) -> list[PlayRecord]:
        """Audible play() calls while in a call (the agent's voice, not the earcons)."""
        start = self.session_at
        if start is None:
            return []
        end = next((t for t, s in self.states if t >= start and s != "in_call"), None)
        return [
            p
            for p in self.audio.plays
            if p.audible
            and p.at >= start
            and (end is None or p.at < end)
            and (since is None or p.at >= since)
        ]

    def agent_done(self, since: float) -> bool:
        plays = self.agent_plays(since)
        if sum(p.secs for p in plays) < MIN_AGENT_SPEECH_SECS:
            return False
        last = plays[-1]
        return self.audio.now() - (last.at + last.secs) >= AGENT_QUIET_SECS


class RecordingEngine:
    """The real wake-word engine, with the moment and score of each detection recorded."""

    def __init__(self, engine: Any, recorder: Recorder) -> None:
        self.engine = engine
        self.name = engine.name
        self._recorder = recorder

    def feed(self, frame: Any) -> bool:
        fired = bool(self.engine.feed(frame))
        score = getattr(self.engine, "last_score", None)
        if score is not None:
            self._recorder.max_wake_score = max(self._recorder.max_wake_score, float(score))
        if fired and self._recorder.wake_at is None:
            self._recorder.wake_at = self._recorder.now()
            self._recorder.wake_score = None if score is None else round(float(score), 3)
        return fired

    def reset(self) -> None:
        self.engine.reset()


Waiter = Callable[[int, str], Callable[[], bool]]


def waiters(recorder: Recorder, *, offline: bool, edge_ready: Callable[[], bool]) -> Waiter:
    """The predicate for each named wait (``edge``, ``in_call``, ``agent_done``, ``idle``)."""
    gate_open: dict[int, float] = {}

    def waiter(i: int, until: str) -> Callable[[], bool]:
        def ready() -> bool:
            gate_open.setdefault(i, recorder.audio.now())
            if until == "edge":
                return offline or edge_ready()
            if until == "in_call":
                return offline or recorder.session_at is not None or _call_over(recorder)
            if until == "idle":
                return recorder.state in ("idle", "stopped") and recorder.wake_at is not None
            # agent_done
            return offline or _call_over(recorder) or recorder.agent_done(gate_open[i])

        return ready

    return waiter


def _noise(scenario: SimScenario) -> tuple[Any, float]:
    if scenario.noise is None:
        return None, 0.0
    return read_wav(scenario.noise.path, SAMPLE_RATE), scenario.noise.gain_db


def _in_room(step: Step, scenario: SimScenario) -> Step:
    """``step`` as said by the scenario's caller in its room. What the step sets itself stays."""
    if scenario.room is None or not isinstance(step, Clip | Stream):
        return step
    response, level = step.impulse_response, step.level_db_spl
    if response is None:
        response = room_impulse_response(scenario.room, scenario.caller_distance or "near")
    return replace(
        step,
        impulse_response=response,
        level_db_spl=SPEECH_DB_SPL if level is None else level,
    )


def build_timeline(
    scenario: SimScenario,
    *,
    cache: Path,
    waiter: Waiter,
    mic_sensitivity_dbfs: float = DEFAULT_MIC_SENSITIVITY_DBFS,
) -> tuple[Timeline, list[dict[str, Any]]]:
    """The timeline of a scenario's own steps (from its file)."""
    steps: list[Step] = []
    described: list[dict[str, Any]] = []
    for i, step in enumerate(scenario.timeline):
        if isinstance(step, SilenceStep):
            steps.append(Silence(step.secs))
            described.append({"silence": step.secs})
        elif isinstance(step, WaitStep):
            steps.append(Gate(step.until, waiter(i, step.until), step.timeout_secs))
            described.append({"wait": step.until})
        else:
            assert isinstance(step, ClipStep)
            path = step.resolve(cache)
            pcm = read_wav(path, SAMPLE_RATE)
            steps.append(_in_room(Clip(pcm, step.kind, step.label), scenario))
            described.append(
                {step.kind: step.label, "file": str(path), "secs": round(pcm.size / SAMPLE_RATE, 2)}
            )
    noise, gain = _noise(scenario)
    timeline = Timeline(
        steps, noise=noise, noise_gain_db=gain, mic_sensitivity_dbfs=mic_sensitivity_dbfs
    )
    return timeline, described


def timeline_of(
    steps: list[Step],
    scenario: SimScenario,
    *,
    waiter: Waiter | None = None,
    mic_sensitivity_dbfs: float = DEFAULT_MIC_SENSITIVITY_DBFS,
) -> tuple[Timeline, list[dict[str, Any]]]:
    """A timeline from steps given in code, with the scenario's noise bed.

    A ``Gate`` with ``ready=None`` (``Wait("edge")``) is bound by ``waiter`` to the same
    predicate as ``wait:`` in a scenario file; the caller's step objects are not changed.
    """
    bound: list[Step] = []
    described: list[dict[str, Any]] = []
    for i, step in enumerate(steps):
        if isinstance(step, Gate):
            if step.ready is None:
                if step.name not in WAITS:
                    raise ConfigError(
                        f"steps[{i}]: a wait is one of {', '.join(WAITS)}, not {step.name!r}"
                    )
                if waiter is not None:
                    step = Gate(step.name, waiter(i, step.name), step.timeout_secs)
            described.append({"wait": step.name})
        elif isinstance(step, Silence):
            described.append({"silence": step.secs})
        elif isinstance(step, Stream):
            described.append({"stream": step.name})
        else:
            described.append({step.kind: step.name, "secs": round(step.pcm.size / SAMPLE_RATE, 2)})
        bound.append(_in_room(step, scenario))
    noise, gain = _noise(scenario)
    timeline = Timeline(
        bound, noise=noise, noise_gain_db=gain, mic_sensitivity_dbfs=mic_sensitivity_dbfs
    )
    return timeline, described


def _call_over(recorder: Recorder) -> bool:
    return recorder.result is not None


def _offline_device_class() -> type[RoarkDevice]:
    from roark_device.client import RoarkDevice

    class OfflineDevice(RoarkDevice):
        """The real wake loop; the call after it is a stub (no network)."""

        async def _talk_any(self, audio: Any) -> CallResult:
            from roark_device.client import DeviceState

            await self._set_state(DeviceState.CONNECTING)
            return CallResult(
                reason=EndReason.STOPPED, session_id="offline", duration_secs=0.0, connected=False
            )

    return OfflineDevice


@dataclass
class RunOutcome:
    passed: bool
    summary: dict[str, Any]
    out_dir: Path


async def run_simulation(
    scenario: SimScenario,
    config: DeviceConfig,
    out_dir: Path,
    *,
    offline: bool = False,
    edge_tickets: Any = None,
    cache: Path | None = None,
    echo: Callable[[str], None] = print,
    wake_word: Any = None,
    steps: list[Step] | None = None,
    speaker_sink: Callable[[Any, int, float], None] | None = None,
    profile: DeviceProfile | str | None = None,
    echo_path: EchoPath | None = None,
) -> RunOutcome:
    """Run ``scenario`` and write its summary and audio into ``out_dir``.

    ``wake_word`` replaces the configured engine (tests); by default it is the real one.
    ``steps`` (``roark_device.audio.virtual`` steps: ``Clip``, ``Silence``, ``Gate``,
    ``Wait``, ``Stream``) replace ``scenario.timeline``, with each named wait (``Wait("edge")``,
    or a ``Gate`` with ``ready=None``) bound as ``wait:`` in a file. The scenario then gives
    only its name, expectations, timeout, wake word and noise bed. ``speaker_sink`` is
    ``VirtualAudio(speaker_sink=...)``: every 20 ms speaker block, live.

    ``profile`` (a ``DeviceProfile`` or its id) sets the hardware's rates and duplex on
    ``config``, its echo path and its microphone's sensitivity. ``echo_path`` replaces the
    profile's. A scenario with ``barge_in`` needs full duplex.

    A scenario with a ``room`` puts every ``Clip`` and ``Stream`` in it, at ``caller_distance``
    and the level of speech, unless the step has its own ``impulse_response`` or
    ``level_db_spl``. The echo path gets the room too. The noise bed is left as it is.
    """
    from roark_device.cli import build_wake_word, check_wake_word
    from roark_device.client import DeviceState, RoarkDevice

    await asyncio.to_thread(out_dir.mkdir, parents=True, exist_ok=True)
    cache = cache or out_dir.parent / ".say-cache"
    if scenario.wake_word:
        config.wake_word = scenario.wake_word
    if wake_word is None:
        check_wake_word(config)
    if isinstance(profile, str):
        profile = get_profile(profile)
    if profile is not None:
        profile.apply(config)
        echo_path = echo_path or profile.echo
    if scenario.barge_in and config.half_duplex:
        raise ConfigError(
            f"Scenario {scenario.name!r} has the caller talk over the agent, but this device is "
            "half duplex: its microphone is muted while the agent speaks. Use a full-duplex "
            "profile (mele-n150-respeaker-xvf3800-aec)"
        )
    sensitivity = profile.mic_sensitivity_dbfs if profile else DEFAULT_MIC_SENSITIVITY_DBFS
    if echo_path is not None and scenario.room and echo_path.impulse_response is None:
        speaker = room_impulse_response(scenario.room, "speaker")
        echo_path = replace(echo_path, impulse_response=speaker)
    canceller = None
    if config.echo_cancellation:
        from roark_device.audio.aec import SpeexEchoCanceller

        canceller = SpeexEchoCanceller()
    audio = VirtualAudio(
        input_rate=config.input_rate or SAMPLE_RATE,
        output_rate=config.output_rate or 48_000,
        speaker_sink=speaker_sink,
        echo_canceller=canceller,
        echo_path=echo_path,
    )
    recorder = Recorder(audio)
    engine = RecordingEngine(wake_word or build_wake_word(config, keyboard=False), recorder)

    device_box: list[RoarkDevice] = []

    def edge_ready() -> bool:
        edge = device_box[0]._edge if device_box else None
        ready = edge is not None and edge.connected
        if ready and recorder.edge_connected_at is None:
            recorder.edge_connected_at = recorder.now()
        return ready

    waiter = waiters(recorder, offline=offline, edge_ready=edge_ready)
    if steps is not None:
        timeline, described = timeline_of(
            steps, scenario, waiter=waiter, mic_sensitivity_dbfs=sensitivity
        )
    else:
        timeline, described = build_timeline(
            scenario, cache=cache, waiter=waiter, mic_sensitivity_dbfs=sensitivity
        )
    audio.mic = timeline

    def on_state(state: DeviceState) -> None:
        t = recorder.now()
        recorder.states.append((t, str(state)))
        if state == DeviceState.CONNECTING and recorder.connecting_at is None:
            recorder.connecting_at = t
        echo(f"  [{t:7.2f}s] state {state}")

    def on_started(session: Any) -> None:
        recorder.session_at = recorder.now()
        recorder.session_id = getattr(session, "session_id", None)
        recorder.conversation_id = getattr(session, "conversation_id", None)
        recorder.session_path = getattr(session, "path", None) or "mint"
        echo(f"  [{recorder.session_at:7.2f}s] session open ({recorder.session_path})")

    def on_ended(result: CallResult) -> None:
        recorder.result = result

    def on_event(event: Any) -> None:
        entry: dict[str, Any] = {"at": recorder.now(), "type": getattr(event, "type", "?")}
        for key in (
            "text",
            "role",
            "final",
            "state",
            "latency_ms",
            "endpoint_ms",
            "stt_ms",
            "llm_ms",
            "tts_ms",
        ):
            if hasattr(event, key):
                entry[key] = getattr(event, key)
        recorder.events.append(entry)
        if entry["type"] == "transcript" and entry.get("final") and entry.get("text"):
            echo(f"  [{entry['at']:7.2f}s] {entry.get('role')}: {entry['text']}")

    kwargs: dict[str, Any] = {
        "audio": audio,
        "wake_word": engine,
        "on_state": on_state,
        "on_event": on_event,
        "on_call_started": on_started,
        "on_call_ended": on_ended,
    }
    if offline:
        config.api_key = config.api_key or "offline"
        config.agent_id = config.agent_id or "offline"
        config.persistent = False
        config.warm_session = False
        device: RoarkDevice = _offline_device_class().from_config(
            config, tools=_no_tools(), **kwargs
        )
    else:
        if edge_tickets is not None:
            kwargs["edge_tickets"] = edge_tickets
        device = RoarkDevice.from_config(config, tools=_no_tools(), **kwargs)
    device_box.append(device)

    echo(
        f"Scenario {scenario.name!r}: {'offline (wake only)' if offline else 'end to end'}"
        f"{', persistent (edge)' if device.persistent else ''}"
    )
    started = time.monotonic()
    run_task = asyncio.create_task(device.run(once=True), name="sim-device")
    error: str | None = None
    timed_out = False
    ending = False
    try:
        while not run_task.done():
            await asyncio.sleep(POLL_SECS)
            if device._edge_call is not None:
                recorder.edge_call = device._edge_call
            if time.monotonic() - started > scenario.timeout_secs:
                timed_out = True
                echo(f"  timeout after {scenario.timeout_secs:g}s")
                device.stop()
                break
            if timeline.done:
                ended = timeline.log[-1].ended_at if timeline.log else 0.0
                idle_long = (
                    recorder.state == "idle" and audio.now() - (ended or 0.0) >= END_GRACE_SECS
                )
                if recorder.state == "in_call" and not offline and not ending:
                    ending = True
                    echo(f"  [{recorder.now():7.2f}s] timeline done: ending the call")
                    device.end_call()
                    # run(once=True) returns once the call is over.
                elif idle_long or (offline and recorder.state != "idle" and recorder.wake_at):
                    device.stop()
        with contextlib.suppress(asyncio.TimeoutError):
            await asyncio.wait_for(asyncio.shield(run_task), 30.0)
        if run_task.done() and not run_task.cancelled() and run_task.exception() is not None:
            exc = run_task.exception()
            error = f"{type(exc).__name__}: {exc}"
    finally:
        if not run_task.done():
            device.stop()
            run_task.cancel()
            with contextlib.suppress(BaseException):
                await run_task
        await audio.stop()

    files = audio.save(out_dir)
    summary = summarize(
        scenario, recorder, timeline, described, offline=offline, error=error, timed_out=timed_out
    )
    summary["device"] = {
        "profile": profile.id if profile else None,
        "half_duplex": config.half_duplex,
        "echo_cancellation": "speexdsp"
        if canceller
        else (profile.echo_cancellation if profile else "none"),
        "echo_path": {"level_db": echo_path.level_db, "delay_ms": echo_path.delay_ms}
        if echo_path
        else None,
        "mic_sensitivity_dbfs": sensitivity,
    }
    summary["room"] = (
        {"name": scenario.room, "caller_distance": scenario.caller_distance or "near"}
        if scenario.room
        else None
    )
    summary["files"] = {**files, "summary": str(out_dir / "summary.json")}
    passed = summary["passed"]
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=str) + "\n")
    return RunOutcome(passed, summary, out_dir)


def _no_tools() -> Any:
    from roark_device.tools import ToolRegistry

    return ToolRegistry()


def summarize(
    scenario: SimScenario,
    rec: Recorder,
    timeline: Timeline,
    described: list[dict[str, Any]],
    *,
    offline: bool,
    error: str | None,
    timed_out: bool,
) -> dict[str, Any]:
    plays = rec.agent_plays()
    agent_secs = round(sum(p.secs for p in plays), 2)
    first_agent = plays[0].at if plays else None
    speaker = rec.audio.speaker_pcm()
    out_rate = rec.audio.output_rate
    agent_level = None
    if rec.session_at is not None and speaker.size:
        start = int(rec.session_at * out_rate)
        segment = speaker[start:]
        if segment.size:
            agent_level = round(dbfs(segment[np.abs(segment) > 0]) if np.any(segment) else -96.0, 1)

    utterances = [s for s in timeline.log if s.kind in ("utterance", "stream")]
    last_word = None
    if utterances and utterances[-1].last_audible_at is not None:
        last_word = round(utterances[-1].last_audible_at, 3)
    reply_after_last_word = None
    if last_word is not None:
        after = [p for p in plays if p.at >= last_word]
        if after:
            reply_after_last_word = round(after[0].at - last_word, 3)

    wake_clip = next((s for s in timeline.log if s.kind == "wake"), None)
    timings: dict[str, Any] = {
        "wake_clip_end": _r(wake_clip.ended_at if wake_clip else None),
        "wake_detected": _r(rec.wake_at),
        "wake_after_clip_end": _r(rec.wake_at - wake_clip.ended_at)
        if rec.wake_at is not None and wake_clip and wake_clip.ended_at is not None
        else None,
        "session_open": _r(rec.session_at),
        "wake_to_session_open": _r(rec.session_at - rec.wake_at)
        if rec.session_at is not None and rec.wake_at is not None
        else None,
        "first_agent_audio": _r(first_agent),
        "wake_to_first_agent_audio": _r(first_agent - rec.wake_at)
        if first_agent is not None and rec.wake_at is not None
        else None,
        "last_word": last_word,
        "last_word_to_first_agent_audio": reply_after_last_word,
    }
    latencies = [e for e in rec.events if e["type"] == "turn_latency"]
    edge_times = _edge_times(rec)
    if edge_times:
        timings["edge"] = edge_times

    checks: dict[str, dict[str, Any]] = {}
    exp = scenario.expect
    if exp.wake is not None:
        checks["wake"] = {"expected": exp.wake, "actual": rec.wake_at is not None}
    if exp.session is not None:
        if offline:
            checks["session"] = {"expected": exp.session, "actual": None, "skipped": "offline"}
        else:
            checks["session"] = {"expected": exp.session, "actual": rec.session_at is not None}
    if exp.agent_audio is not None:
        if offline:
            checks["agent_audio"] = {
                "expected": exp.agent_audio,
                "actual": None,
                "skipped": "offline",
            }
        else:
            heard = agent_secs >= MIN_AGENT_SPEECH_SECS
            checks["agent_audio"] = {"expected": exp.agent_audio, "actual": heard}
    for c in checks.values():
        c["passed"] = c.get("skipped") is not None or c["expected"] == c["actual"]
    passed = all(c["passed"] for c in checks.values()) and not timed_out and error is None

    result = rec.result
    return {
        "scenario": scenario.name,
        "scenario_file": None if scenario.path is None else str(scenario.path),
        "mode": "offline" if offline else "end_to_end",
        "passed": passed,
        "checks": checks,
        "error": error,
        "timed_out": timed_out,
        "timings_secs": timings,
        "wake": {
            "word": scenario.wake_word,
            "score": rec.wake_score,
            "max_score": round(rec.max_wake_score, 3),
        },
        "session": {
            "path": rec.session_path,
            "session_id": rec.session_id,
            "conversation_id": rec.conversation_id or (result.conversation_id if result else None),
            "end_reason": result.reason if result else None,
            "duration_secs": round(result.duration_secs, 1) if result else None,
            "edge_connected_at": rec.edge_connected_at,
        },
        "agent_audio": {"audible_secs": agent_secs, "plays": len(plays), "level_dbfs": agent_level},
        # As the agent sent them. Empty when it sent none: an agent on a speech-to-speech model
        # that ends the caller's turns itself does not measure them.
        "turn_latency": latencies,
        # Every agent event the device received, by type: tells "never sent" from "not kept".
        "events_received": dict(Counter(e["type"] for e in rec.events)),
        "states": [{"at": t, "state": s} for t, s in rec.states],
        "timeline": [{**d, **_step_times(timeline, i)} for i, d in enumerate(described)],
        "transcript": [e for e in rec.events if e["type"] == "transcript" and e.get("final")],
    }


def _edge_times(rec: Recorder) -> dict[str, float | None]:
    """The edge conversation's own timestamps (time.monotonic), on the microphone's clock."""
    call, t0 = rec.edge_call, rec.audio.t0
    if call is None or t0 is None or not getattr(call, "t_wake", None):
        return {}

    def since_wake(name: str) -> float | None:
        value = getattr(call, name, None)
        return None if value is None else round(value - call.t_wake, 3)

    return {
        "wake_sent": _r(call.t_wake - t0),
        "wake_to_wake_ack": since_wake("t_acked"),
        "wake_to_conversation_started": since_wake("t_started"),
        "wake_to_first_agent_audio": since_wake("t_first_audio"),
    }


def _step_times(timeline: Timeline, i: int) -> dict[str, Any]:
    entry = next((s for s in timeline.log if s.index == i), None)
    if entry is None:
        return {"played": False}
    out = {"started_at": _r(entry.started_at), "ended_at": _r(entry.ended_at)}
    if entry.timed_out:
        out["timed_out"] = True
    return out


def _r(value: float | None) -> float | None:
    return None if value is None else round(value, 3)


def audible_secs(pcm: Any, rate: int) -> float:
    n = rate // 50
    return sum(is_audible(pcm[i : i + n]) for i in range(0, pcm.size - n + 1, n)) * 0.02


__all__ = ["Recorder", "RunOutcome", "asdict", "run_simulation"]
