"""What a Roark-hosted agent says about its call while it runs.

The agent sends these on the call's data channel. The first is ``connected``, a
snapshot of the call so far; the rest arrive live. This mirrors the web SDK's
``agent-events.ts`` (protocol version 1). Types this client does not know are
dropped, so a newer agent cannot break an older device.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Literal

EndedReason = Literal["completed", "publisher_disconnected", "timeout", "error", "superseded"]


@dataclass(frozen=True)
class AgentTranscriptLine:
    text: str
    # ``user`` is the person on the call; ``assistant`` (or ``bot``) is the agent.
    role: str
    # False while the line is still being spoken.
    final: bool
    ts: float | None = None
    # Which agent spoke: ``main``, or a sub-agent's key.
    agent_id: str | None = None


@dataclass(frozen=True)
class AgentEventBase:
    # Protocol version.
    v: int | None
    # When the agent emitted it, in ms since the epoch.
    ts: float | None
    # The message as it arrived, for fields this version does not model.
    raw: dict[str, Any] = field(repr=False, compare=False)


@dataclass(frozen=True)
class ConnectedEvent(AgentEventBase):
    sample_rate: int | None
    transport: str | None
    transcripts: list[AgentTranscriptLine]
    flow_steps: list[dict[str, Any]]
    checkpoints: list[dict[str, Any]]
    type: Literal["connected"] = "connected"


@dataclass(frozen=True)
class TranscriptEvent(AgentEventBase):
    text: str
    role: str
    final: bool
    agent_id: str | None
    type: Literal["transcript"] = "transcript"

    @property
    def is_user(self) -> bool:
        return self.role == "user"


@dataclass(frozen=True)
class HandoffEvent(AgentEventBase):
    from_agent_id: str
    to_agent_id: str
    type: Literal["handoff"] = "handoff"


@dataclass(frozen=True)
class ToolCallEvent(AgentEventBase):
    """A notification that the agent called a tool (it ran on Roark's side)."""

    name: str
    arguments: dict[str, Any]
    type: Literal["tool_call"] = "tool_call"


@dataclass(frozen=True)
class DtmfReceivedEvent(AgentEventBase):
    keys: str
    type: Literal["dtmf_received"] = "dtmf_received"


@dataclass(frozen=True)
class FlowStepEvent(AgentEventBase):
    from_node_id: str
    to_node_id: str
    type: Literal["flow_step"] = "flow_step"


@dataclass(frozen=True)
class CheckpointEvent(AgentEventBase):
    checkpoint_id: str
    confidence: float
    type: Literal["checkpoint_reached"] = "checkpoint_reached"


@dataclass(frozen=True)
class EndedEvent(AgentEventBase):
    reason: str
    type: Literal["ended"] = "ended"


@dataclass(frozen=True)
class ErrorEvent(AgentEventBase):
    code: str | int | None
    message: str | None
    type: Literal["error"] = "error"


@dataclass(frozen=True)
class TurnLatencyEvent(AgentEventBase):
    """How long the agent took to answer one turn, each duration from the caller going quiet."""

    latency_ms: float
    endpoint_ms: float | None
    stt_ms: float | None
    llm_ms: float | None
    tts_ms: float | None
    type: Literal["turn_latency"] = "turn_latency"


@dataclass(frozen=True)
class NamedEvent(AgentEventBase):
    """Any other event from the agent runtime, by name (for example a lifecycle ping)."""

    name: str
    payload: dict[str, Any]
    type: Literal["event"] = "event"


# TurnStateEvent.state values. The first four are states, sent on each change; "interrupted"
# is an edge (the user cut the agent off) followed at once by the state now in force.
TURN_STATES: frozenset[str] = frozenset(
    {"user_speaking", "bot_speaking", "thinking", "idle", "interrupted"}
)


@dataclass(frozen=True)
class TurnStateEvent(AgentEventBase):
    """Whose turn it is, from the agent runtime, sent when it changes.

    ``state`` is one of ``TURN_STATES``:

    - ``user_speaking``, ``bot_speaking``: someone is talking.
    - ``thinking``: the user's turn ended and the agent has not started speaking yet, or
      a tool call is running. A reply with no speech goes back to ``idle`` after 1.5 s.
    - ``idle``: nobody is talking.
    - ``interrupted``: the user cut the agent off mid-speech. Flush any agent audio still
      queued for playback; the current state (normally ``user_speaking``) follows at once.
      Sent by cascade agents only; speech-to-speech agents (gpt-live) never send it.

    A state this SDK does not list is passed through as it came.
    """

    state: str
    type: Literal["turn_state"] = "turn_state"

    @property
    def interrupted(self) -> bool:
        return self.state == "interrupted"


@dataclass(frozen=True)
class OtherEvent(AgentEventBase):
    """An event type this version of the SDK does not know.

    Delivered so a device can use a new event as soon as Roark sends it, without
    waiting for an SDK release. ``type`` is its name on the data channel and ``raw``
    the whole message.
    """

    type: str


AgentEvent = (
    ConnectedEvent
    | TranscriptEvent
    | HandoffEvent
    | ToolCallEvent
    | DtmfReceivedEvent
    | FlowStepEvent
    | CheckpointEvent
    | EndedEvent
    | ErrorEvent
    | TurnLatencyEvent
    | NamedEvent
    | TurnStateEvent
    | OtherEvent
)

AGENT_EVENT_TYPES: frozenset[str] = frozenset(
    {
        "connected",
        "transcript",
        "handoff",
        "tool_call",
        "dtmf_received",
        "flow_step",
        "checkpoint_reached",
        "ended",
        "error",
        "turn_latency",
        "turn_state",
        "event",
    }
)


def _str(value: Any, default: str = "") -> str:
    return value if isinstance(value, str) else default


def _opt_str(value: Any) -> str | None:
    return value if isinstance(value, str) else None


def _num(value: Any) -> float | None:
    return float(value) if isinstance(value, int | float) and not isinstance(value, bool) else None


def _dict(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _dicts(value: Any) -> list[dict[str, Any]]:
    return [v for v in value if isinstance(v, dict)] if isinstance(value, list) else []


def _line(raw: dict[str, Any]) -> AgentTranscriptLine:
    return AgentTranscriptLine(
        text=_str(raw.get("text")),
        role=_str(raw.get("role")),
        final=bool(raw.get("final", True)),
        ts=_num(raw.get("ts")),
        agent_id=_opt_str(raw.get("agentId")),
    )


def parse_agent_event(data: Any) -> AgentEvent | None:
    """One data-channel message as an agent event, or None for anything that is not one.

    Takes the raw string off the channel or the already-decoded JSON object. The
    ``ping`` keepalive, malformed JSON and unknown types all give None.
    """
    if isinstance(data, bytes | bytearray):
        try:
            data = data.decode("utf-8")
        except UnicodeDecodeError:
            return None
    if isinstance(data, str):
        if data.startswith("ping") or data.startswith("pong"):
            return None
        try:
            data = json.loads(data)
        except ValueError:
            return None
    if not isinstance(data, dict):
        return None
    kind = data.get("type")
    if not isinstance(kind, str) or not kind:
        return None
    v = data.get("v")
    base: dict[str, Any] = {
        "v": v if isinstance(v, int) and not isinstance(v, bool) else None,
        "ts": _num(data.get("ts")),
        "raw": data,
    }
    if kind not in AGENT_EVENT_TYPES:
        return OtherEvent(**base, type=kind)
    if kind == "connected":
        rate = _num(data.get("sampleRate"))
        return ConnectedEvent(
            **base,
            sample_rate=int(rate) if rate is not None else None,
            transport=_opt_str(data.get("transport")),
            transcripts=[_line(t) for t in _dicts(data.get("transcripts"))],
            flow_steps=_dicts(data.get("flowSteps")),
            checkpoints=_dicts(data.get("checkpoints")),
        )
    if kind == "transcript":
        return TranscriptEvent(
            **base,
            text=_str(data.get("text")),
            role=_str(data.get("role")),
            final=bool(data.get("final", True)),
            agent_id=_opt_str(data.get("agentId")),
        )
    if kind == "handoff":
        return HandoffEvent(
            **base,
            from_agent_id=_str(data.get("fromAgentId")),
            to_agent_id=_str(data.get("toAgentId")),
        )
    if kind == "tool_call":
        return ToolCallEvent(
            **base, name=_str(data.get("name")), arguments=_dict(data.get("arguments"))
        )
    if kind == "dtmf_received":
        return DtmfReceivedEvent(**base, keys=_str(data.get("keys")))
    if kind == "flow_step":
        return FlowStepEvent(
            **base,
            from_node_id=_str(data.get("fromNodeId")),
            to_node_id=_str(data.get("toNodeId")),
        )
    if kind == "checkpoint_reached":
        return CheckpointEvent(
            **base,
            checkpoint_id=_str(data.get("checkpointId")),
            confidence=_num(data.get("confidence")) or 0.0,
        )
    if kind == "ended":
        return EndedEvent(**base, reason=_str(data.get("reason"), "completed"))
    if kind == "error":
        code = data.get("code")
        return ErrorEvent(
            **base,
            code=code if isinstance(code, str | int) and not isinstance(code, bool) else None,
            message=_opt_str(data.get("message")),
        )
    if kind == "turn_latency":
        return TurnLatencyEvent(
            **base,
            latency_ms=_num(data.get("latencyMs")) or 0.0,
            endpoint_ms=_num(data.get("endpointMs")),
            stt_ms=_num(data.get("sttMs")),
            llm_ms=_num(data.get("llmMs")),
            tts_ms=_num(data.get("ttsMs")),
        )
    if kind == "turn_state":
        state = _str(data.get("state"))
        if not state:
            return OtherEvent(**base, type=kind)
        return TurnStateEvent(**base, state=state)
    return NamedEvent(**base, name=_str(data.get("name")), payload=_dict(data.get("payload")))
