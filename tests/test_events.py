from __future__ import annotations

import json

import pytest

from roark_device.events import (
    AGENT_EVENT_TYPES,
    TURN_STATES,
    CheckpointEvent,
    ConnectedEvent,
    DtmfReceivedEvent,
    EndedEvent,
    ErrorEvent,
    FlowStepEvent,
    HandoffEvent,
    NamedEvent,
    OtherEvent,
    ToolCallEvent,
    TranscriptEvent,
    TurnLatencyEvent,
    TurnStateEvent,
    parse_agent_event,
)


def test_the_type_set_matches_the_web_sdk_plus_turn_state():
    assert {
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
    } == AGENT_EVENT_TYPES


@pytest.mark.parametrize(
    "data", ["ping", "ping 123", "pong", "{not json", "[]", "3", '{"type": 5}', '{"type": ""}']
)
def test_non_events_are_dropped(data):
    assert parse_agent_event(data) is None


def test_an_unknown_event_type_comes_through_as_other():
    message = {"type": "speaker_changed", "v": 1, "ts": 1700000000000, "who": "agent"}
    event = parse_agent_event(json.dumps(message))
    assert isinstance(event, OtherEvent)
    assert event.type == "speaker_changed"
    assert event.v == 1 and event.ts == 1700000000000
    assert event.raw == message


def test_connected_snapshot():
    event = parse_agent_event(
        json.dumps(
            {
                "type": "connected",
                "v": 1,
                "ts": 1700000000000,
                "sampleRate": 16000,
                "transport": "small_webrtc",
                "transcripts": [
                    {"text": "Hi", "role": "assistant", "final": True, "agentId": "main"}
                ],
                "flowSteps": [{"fromNodeId": "a", "toNodeId": "b"}],
                "checkpoints": [],
            }
        )
    )
    assert isinstance(event, ConnectedEvent)
    assert event.v == 1 and event.ts == 1700000000000
    assert event.sample_rate == 16000
    assert event.transcripts[0].text == "Hi" and event.transcripts[0].agent_id == "main"
    assert event.flow_steps == [{"fromNodeId": "a", "toNodeId": "b"}]


def test_each_live_event_from_a_decoded_object():
    cases = [
        (
            {"type": "transcript", "text": "turn it off", "role": "user", "final": True},
            TranscriptEvent,
        ),
        ({"type": "handoff", "fromAgentId": "main", "toAgentId": "billing"}, HandoffEvent),
        ({"type": "tool_call", "name": "lookup", "arguments": {"q": 1}}, ToolCallEvent),
        ({"type": "dtmf_received", "keys": "12"}, DtmfReceivedEvent),
        ({"type": "flow_step", "fromNodeId": "a", "toNodeId": "b"}, FlowStepEvent),
        ({"type": "checkpoint_reached", "checkpointId": "c", "confidence": 0.9}, CheckpointEvent),
        ({"type": "ended", "reason": "completed"}, EndedEvent),
        ({"type": "error", "code": 500, "message": "boom"}, ErrorEvent),
        ({"type": "turn_latency", "latencyMs": 820, "sttMs": 200}, TurnLatencyEvent),
        ({"type": "event", "name": "lifecycle", "payload": {"x": 1}}, NamedEvent),
    ]
    for data, cls in cases:
        event = parse_agent_event(data)
        assert isinstance(event, cls), data
        assert event.type == data["type"]
        assert event.raw == data

    transcript = parse_agent_event(cases[0][0])
    assert isinstance(transcript, TranscriptEvent) and transcript.is_user and transcript.final
    latency = parse_agent_event(cases[8][0])
    assert isinstance(latency, TurnLatencyEvent)
    assert latency.latency_ms == 820 and latency.stt_ms == 200 and latency.llm_ms is None


def test_bad_field_types_do_not_raise():
    event = parse_agent_event({"type": "tool_call", "name": 3, "arguments": "x"})
    assert isinstance(event, ToolCallEvent)
    assert event.name == "" and event.arguments == {}
    ended = parse_agent_event(b'{"type": "ended"}')
    assert isinstance(ended, EndedEvent) and ended.reason == "completed"


def test_the_turn_states():
    assert {"user_speaking", "bot_speaking", "thinking", "idle", "interrupted"} == TURN_STATES


@pytest.mark.parametrize("state", sorted(TURN_STATES))
def test_turn_state(state):
    message = {"v": 1, "type": "turn_state", "ts": 1700000000123, "state": state}
    event = parse_agent_event(json.dumps(message))
    assert isinstance(event, TurnStateEvent)
    assert event.state == state and event.type == "turn_state"
    assert event.v == 1 and event.ts == 1700000000123 and event.raw == message
    assert event.interrupted is (state == "interrupted")


def test_a_turn_state_this_sdk_does_not_list_passes_through():
    event = parse_agent_event('{"type": "turn_state", "state": "listening"}')
    assert isinstance(event, TurnStateEvent) and event.state == "listening"
    assert not event.interrupted


@pytest.mark.parametrize("state", [None, "", 3])
def test_a_turn_state_without_a_state_is_other(state):
    event = parse_agent_event(json.dumps({"type": "turn_state", "state": state}))
    assert isinstance(event, OtherEvent) and event.type == "turn_state"
