"""Run one scenario as a real device call: the scripted user, the agent, the real tools.

Everything but the microphone and the speaker is the normal device path: the mint,
the signalling, WebRTC, the data channel, and the device tools loaded from the
configuration, which really run. The microphone is a ``ScriptedMicrophone`` that
says each turn in real time, and the speaker keeps what the agent says.

Turn taking goes by the agent's audio. The agent's track sends a frame every 20 ms
whether or not it is talking, so only audible frames (above -60 dBFS, ``is_audible``)
count as the agent speaking. The agent's turn is over once it has spoken and then
been quiet for ``agent_quiet_secs``, with no device tool still running; a device tool
answering, or the agent calling one of its own tools, counts as the agent still busy.
"""

from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import json
import logging
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from roark_device.audio.base import FRAME_MS, FRAME_SAMPLES, SAMPLE_RATE, Pcm, is_audible
from roark_device.audio.memory import MemoryAudio
from roark_device.call import CallResult, EndReason
from roark_device.config import DeviceConfig
from roark_device.errors import ConfigError, RoarkApiError, SessionJoinError, describe
from roark_device.evals.scenario import HUNG_UP, Scenario
from roark_device.evals.speech import Speaker, read_wav, write_wav
from roark_device.events import AgentEvent, ToolCallEvent, TranscriptEvent
from roark_device.signaling import DeviceSession
from roark_device.tools import Tool, ToolRegistry
from roark_device.wakeword.base import WakeWordEngine

logger = logging.getLogger(__name__)

# Silence before each turn, as a person takes a breath before speaking.
LEAD_SECS = 0.3
# The agent has spoken (and is answering) once this much of its audio was audible.
MIN_AGENT_SPEECH_SECS = 0.3
POLL_SECS = 0.02
# How long after the wake audio the wake word may still fire.
WAKE_GRACE_SECS = 2.0
# Beyond the scenario's own timeout: the mint and the handshake.
SETUP_SECS = 90.0


# --- what a scenario produced ------------------------------------------------------------------


@dataclass
class TurnRecord:
    index: int
    text: str
    source: str  # "audio" (a WAV from the scenario) or "tts"
    audio: str
    played: bool = False
    started_at: float | None = None  # seconds from the start of the call
    ended_at: float | None = None
    # True: the agent answered. False: it had not started to within reply_timeout_secs.
    # None: the call ended before it could (or the turn was never played).
    answered: bool | None = None
    reply_latency_ms: int | None = None  # the end of this turn to the agent's first sound


@dataclass
class TranscriptLine:
    role: str
    text: str
    at: float
    turn: int  # the user turn it follows (0: before the first)


@dataclass
class ToolRoundTrip:
    id: str | None
    name: str | None
    arguments: Any
    result: str | None
    error: str | None
    handler_ms: int
    at: float
    turn: int

    @property
    def ok(self) -> bool:
        return self.error is None


@dataclass
class Check:
    name: str
    passed: bool
    detail: str = ""


@dataclass
class ScenarioResult:
    name: str
    file: str
    status: str = "error"  # passed, failed or error
    error: str | None = None
    conversation_id: str | None = None
    url: str | None = None
    end_reason: str | None = None
    end_detail: str | None = None
    connected: bool = False
    duration_secs: float = 0.0
    turns: list[TurnRecord] = field(default_factory=list)
    transcript: list[TranscriptLine] = field(default_factory=list)
    tool_calls: list[ToolRoundTrip] = field(default_factory=list)
    # The agent's own (Roark-side) tools, as the agent reported calling them.
    agent_tool_events: list[dict[str, Any]] = field(default_factory=list)
    checks: list[Check] = field(default_factory=list)
    agent_audio: str | None = None

    @property
    def passed(self) -> bool:
        return self.status == "passed"

    def agent_text(self, turn: int | None = None) -> str:
        return " ".join(
            line.text
            for line in self.transcript
            if line.role != "user" and (turn is None or line.turn == turn)
        )


# --- audio -------------------------------------------------------------------------------------


class ScriptedMicrophone(MemoryAudio):
    """A real-time microphone that says what it is given; a speaker that listens to the agent."""

    def __init__(self, *, keep_audio: bool = False) -> None:
        super().__init__(realtime=True)
        self.keep_audio = keep_audio
        self.listening = False
        self.recording: list[Pcm] = []
        self.agent_audible_secs = 0.0
        self.agent_audio_until = 0.0  # loop time when the agent's last audible chunk ends
        self._next_read = 0.0

    def say(self, pcm: Pcm) -> None:
        self.feed(np.concatenate((np.zeros(int(SAMPLE_RATE * LEAD_SECS), np.int16), pcm)))

    def clear(self) -> None:
        self._mic = np.zeros(0, dtype=np.int16)
        self._pos = 0

    async def read(self) -> Pcm:
        # Paced on a clock rather than a 20 ms sleep each, so the stream does not drift.
        loop = asyncio.get_running_loop()
        now = loop.time()
        self._next_read = max(self._next_read + FRAME_MS / 1000, now)
        await asyncio.sleep(self._next_read - now)
        frame = np.zeros(FRAME_SAMPLES, dtype=np.int16)
        chunk = self._mic[self._pos : self._pos + FRAME_SAMPLES]
        frame[: chunk.size] = chunk
        self._pos += chunk.size
        return frame

    def play(self, pcm: Pcm, sample_rate: int) -> None:
        super().play(pcm, sample_rate)
        chunk = self.played.pop()  # nothing reads `played`; keep memory flat on long calls
        if not self.listening:
            return
        if self.keep_audio:
            self.recording.append(chunk)
        if chunk.size and is_audible(chunk):
            self.agent_audible_secs += chunk.size / SAMPLE_RATE
            self.agent_audio_until = self._playing_until


class RecordingRegistry(ToolRegistry):
    """A ToolRegistry that runs each call as usual and keeps a record of the round trip."""

    def __init__(self, clock: Callable[[], float], turn: Callable[[], int]) -> None:
        super().__init__()
        self._clock = clock
        self._turn = turn
        self.calls: list[ToolRoundTrip] = []
        self.pending = 0
        self.last_reply_at = 0.0  # loop time

    async def dispatch(self, request: dict[str, Any]) -> dict[str, Any]:
        at, turn = self._clock(), self._turn()
        started = time.monotonic()
        self.pending += 1
        reply: dict[str, Any] | None = None
        try:
            reply = await super().dispatch(request)
            return reply
        finally:
            self.pending -= 1
            self.last_reply_at = asyncio.get_running_loop().time()
            error = None if reply is not None else "cancelled: the call ended first"
            if reply is not None and "error" in reply:
                error = str(reply["error"])
            self.calls.append(
                ToolRoundTrip(
                    id=str(request.get("id")) if request.get("id") is not None else None,
                    name=request.get("name") if isinstance(request.get("name"), str) else None,
                    arguments=_arguments(request.get("arguments")),
                    result=None if reply is None or error else str(reply.get("result")),
                    error=error,
                    handler_ms=round((time.monotonic() - started) * 1000),
                    at=round(at, 3),
                    turn=turn,
                )
            )


def _arguments(raw: Any) -> Any:
    if isinstance(raw, str):
        with contextlib.suppress(ValueError):
            return json.loads(raw)
    return {} if raw is None else raw


# --- preparing ---------------------------------------------------------------------------------


@dataclass
class PreparedScenario:
    """A scenario with every turn as audio, ready to run without touching the disk or TTS."""

    scenario: Scenario
    turns: list[Pcm]
    sources: list[tuple[str, str]]  # (source, path) per turn
    wake: Pcm | None = None


def prepare(scenario: Scenario, speaker: Speaker) -> PreparedScenario:
    """Read each turn's WAV, or render its text; raise ConfigError on anything missing."""
    turns: list[Pcm] = []
    sources: list[tuple[str, str]] = []
    for turn in scenario.turns:
        if turn.audio is not None:
            path, source = turn.audio, "audio"
        else:
            assert turn.say is not None
            path, source = speaker.render(turn.say), "tts"
        pcm = read_wav(path)
        if not pcm.size or not is_audible(pcm):
            raise ConfigError(f"{scenario.path}: turn {turn.index} ({path}) is silent")
        turns.append(pcm)
        sources.append((source, str(path)))
    wake = read_wav(scenario.wake_audio) if scenario.wake_audio else None
    return PreparedScenario(scenario, turns, sources, wake)


def wake_word_heard(engine: WakeWordEngine, pcm: Pcm) -> bool:
    """Whether the engine fires on this audio (with half a second of silence either side)."""
    pad = np.zeros(SAMPLE_RATE // 2, dtype=np.int16)
    audio = np.concatenate((pad, pcm, pad))
    engine.reset()
    try:
        return any(
            engine.feed(audio[i : i + FRAME_SAMPLES])
            for i in range(0, audio.size - FRAME_SAMPLES + 1, FRAME_SAMPLES)
        )
    finally:
        engine.reset()


# --- running -----------------------------------------------------------------------------------


def _say(line: str) -> None:
    print(line, file=sys.stderr, flush=True)


class _Conversation:
    """The scripted user's side of one call: speak, wait for the agent's answer, repeat."""

    def __init__(
        self,
        prepared: PreparedScenario,
        mic: ScriptedMicrophone,
        result: ScenarioResult,
        *,
        echo: bool,
    ) -> None:
        self.prepared = prepared
        self.scenario = prepared.scenario
        self.mic = mic
        self.result = result
        self.echo = echo
        self.loop = asyncio.get_running_loop()
        self.started = asyncio.Event()
        self.finished = asyncio.Event()
        self.t0 = self.loop.time()
        self.turn = 0
        self.hung_up = False
        self.last_agent_event = 0.0
        self.registry = RecordingRegistry(self.clock, lambda: self.turn)
        self.device: Any = None

    def clock(self) -> float:
        return self.loop.time() - self.t0

    # callbacks from the device

    def on_started(self) -> None:
        self.mic.clear()  # whatever is left of the wake word
        self.mic.listening = True
        self.t0 = self.loop.time()
        self.started.set()

    def on_event(self, event: AgentEvent) -> None:
        if isinstance(event, TranscriptEvent):
            if not event.is_user:
                self.last_agent_event = self.loop.time()
            if event.final and event.text:
                self.result.transcript.append(
                    TranscriptLine(
                        event.role or "agent", event.text, round(self.clock(), 3), self.turn
                    )
                )
                if self.echo:
                    _say(f"  {'you' if event.is_user else 'agent'}: {event.text}")
        elif isinstance(event, ToolCallEvent):
            self.last_agent_event = self.loop.time()
            self.result.agent_tool_events.append(
                {
                    "name": event.name,
                    "arguments": event.arguments,
                    "at": round(self.clock(), 3),
                    "turn": self.turn,
                }
            )

    # the script

    def _connected(self) -> bool:
        call = getattr(self.device, "_call", None)
        return bool(call is not None and call.connected)

    async def _agent_turn(self, since: float, wait_secs: float) -> tuple[bool | None, float | None]:
        """Wait out the agent's turn. (answered, when its first sound came) in loop time."""
        heard_before = self.mic.agent_audible_secs
        first_sound = None
        while not self.finished.is_set():
            now = self.loop.time()
            spoken = self.mic.agent_audible_secs - heard_before
            if spoken > 0 and first_sound is None:
                first_sound = now
            busy = self.registry.pending > 0
            quiet_since = max(
                self.mic.agent_audio_until,
                self.registry.last_reply_at,
                self.last_agent_event,
                since,
            )
            if spoken >= MIN_AGENT_SPEECH_SECS:
                if not busy and now - quiet_since >= self.scenario.agent_quiet_secs:
                    return True, first_sound
            elif not busy and now - since >= wait_secs:
                return False, first_sound
            await asyncio.sleep(POLL_SECS)
        return None, first_sound

    async def run(self) -> None:
        await self.started.wait()
        while not self._connected() and not self.finished.is_set():
            await asyncio.sleep(POLL_SECS)
        # The agent's greeting, if it has one.
        await self._agent_turn(self.loop.time(), self.scenario.first_turn_wait_secs)
        previous: TurnRecord | None = None
        for record, pcm in zip(self.result.turns, self.prepared.turns, strict=True):
            if self.finished.is_set():
                return
            self.turn = record.index
            record.played = True
            record.started_at = round(self.clock(), 3)
            if self.echo:
                _say(f"  [turn {record.index}] {record.text}")
            self.mic.say(pcm)
            while not self.mic.exhausted and not self.finished.is_set():
                await asyncio.sleep(POLL_SECS)
            record.ended_at = round(self.clock(), 3)
            ended = self.loop.time()
            answered, first_sound = await self._agent_turn(ended, self.scenario.reply_timeout_secs)
            record.answered = answered
            if first_sound is not None:
                record.reply_latency_ms = round((first_sound - ended) * 1000)
            if answered is False and self.echo:
                wait = self.scenario.reply_timeout_secs
                _say(f"  [turn {record.index}] no answer within {wait:g}s")
            previous = record
        if previous is not None and self.scenario.hang_up and not self.finished.is_set():
            self.hung_up = True
            if self.echo:
                _say("  [eval] the agent answered the last turn: hanging up")
            self.device.stop()


async def run_scenario(
    prepared: PreparedScenario,
    config: DeviceConfig,
    *,
    tools: list[Tool],
    half_duplex: bool = False,
    wake_word: WakeWordEngine | None = None,
    save_audio: Path | None = None,
    echo: bool = True,
    **device_kwargs: Any,
) -> ScenarioResult:
    """Hold the scenario's call and return what happened (checks not applied yet).

    Raises RoarkApiError or SessionJoinError only for a refusal that no other
    scenario could get past either (``is_config_refusal``); any other failure to
    start the call is the scenario's error.
    """
    from roark_device.cli import call_printers
    from roark_device.client import RoarkDevice
    from roark_device.errors import is_config_refusal

    scenario = prepared.scenario
    result = ScenarioResult(name=scenario.name, file=str(scenario.path))
    result.turns = [
        TurnRecord(index=t.index, text=t.label, source=src, audio=path)
        for t, (src, path) in zip(scenario.turns, prepared.sources, strict=True)
    ]
    mic = ScriptedMicrophone(keep_audio=save_audio is not None)
    convo = _Conversation(prepared, mic, result, echo=echo)
    cfg = dataclasses.replace(
        config,
        half_duplex=half_duplex,
        earcons=False,
        max_call_secs=scenario.timeout_secs,
        # Long enough that an unanswered turn is reported as one, not as a silent call.
        silence_timeout_secs=max(config.silence_timeout_secs, scenario.reply_timeout_secs + 10),
    )

    def started(session: DeviceSession) -> None:
        convo.on_started()
        if echo:
            call_printers(device)[0](session)

    def ended(_: CallResult) -> None:
        convo.finished.set()

    # Turns start once the call is up; what the wake audio leaves behind is not a turn.
    device_kwargs.setdefault("preroll_secs", 0.0)
    device = RoarkDevice.from_config(
        cfg,
        audio=mic,
        wake_word=wake_word,
        tools=ToolRegistry(),
        on_event=convo.on_event,
        on_call_started=started,
        on_call_ended=ended,
        **device_kwargs,
    )
    convo.registry.max_tools = device.registry.max_tools  # 64 with session tools
    convo.registry.extend(tools)
    convo.registry.defaults = device.registry.defaults
    device.registry = convo.registry
    convo.device = device
    script = asyncio.create_task(convo.run(), name="roark-eval-script")

    wake_missed = False

    async def watch_wake() -> None:
        nonlocal wake_missed
        while not mic.exhausted and not convo.started.is_set():
            await asyncio.sleep(POLL_SECS)
        await asyncio.sleep(WAKE_GRACE_SECS)
        if not convo.started.is_set():
            wake_missed = True
            device.stop()

    watcher: asyncio.Task[None] | None = None
    call: CallResult | None = None
    try:
        if prepared.wake is not None:
            if wake_word is None:
                raise ConfigError(f"{scenario.path}: wake_audio needs a wake-word engine")
            pad = np.zeros(SAMPLE_RATE // 2, dtype=np.int16)
            mic.feed(np.concatenate((pad, prepared.wake, pad)))
            watcher = asyncio.create_task(watch_wake())
            running = device.run(once=True)
        else:
            running = device.talk()
        try:
            call = await asyncio.wait_for(running, scenario.timeout_secs + SETUP_SECS)
        except TimeoutError:
            result.error = (
                f"the scenario did not finish within {scenario.timeout_secs + SETUP_SECS:g}s"
            )
    except (RoarkApiError, SessionJoinError) as e:
        if is_config_refusal(e):
            raise
        result.error = describe(e)
    finally:
        convo.finished.set()
        for task in (script, watcher):
            if task is not None:
                task.cancel()
                with contextlib.suppress(BaseException):
                    await task

    result.tool_calls = list(convo.registry.calls)
    if call is None:
        if result.error is None:
            result.error = (
                "the wake word was not detected in wake_audio"
                if wake_missed
                else "the run stopped before the call started"
            )
        return result
    result.conversation_id = call.conversation_id or call.session_id
    result.url = call.url
    result.connected = call.connected
    result.duration_secs = round(call.duration_secs, 3)
    result.end_detail = call.detail
    result.end_reason = (
        HUNG_UP if convo.hung_up and call.reason == EndReason.STOPPED else call.reason
    )
    if save_audio is not None and mic.recording:
        out = save_audio / f"{_slug(scenario.name)}.agent.wav"
        write_wav(out, np.concatenate(mic.recording))
        result.agent_audio = str(out)
    return result


def _slug(name: str) -> str:
    keep = "".join(c.lower() if c.isalnum() else "-" for c in name)
    return "-".join(part for part in keep.split("-") if part) or "scenario"
