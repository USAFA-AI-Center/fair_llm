"""Fence-unwrapping in the shared planner parse path.

Small local models often wrap a contract-conformant JSON turn in a
markdown code fence despite the prompt forbidding it. The shared
load_json_with_degenerate_fallback unwraps a response that is one fenced
block before parsing; anything less clear-cut still fails typed and rides
the planner retry loop.
"""

import json

import pytest

from fairlib.core.errors import PlannerParseError
from fairlib.core.event_bus import AgentEventBus
from fairlib.core.events import (
    DegenerateOutputTrimmedEvent,
    MarkdownFenceStrippedEvent,
)
from fairlib.core.message import FinalAnswer, ToolCallBatch
from fairlib.modules.planning.json_recovery import (
    load_json_with_degenerate_fallback,
    strip_markdown_fence,
)
from fairlib.modules.planning.multi_action_planner import MultiActionReActPlanner
from fairlib.modules.planning.react_planner import ReActPlanner

_BATCH_TURN = {
    "thought": "look it up",
    "actions": [{"tool_name": "calc", "tool_input": "1+1"}],
}

_SINGLE_TURN = {
    "thought": "answer",
    "action": {"tool_name": "final_answer", "tool_input": "42"},
}


def _load(text: str):
    data, _retained, _ = load_json_with_degenerate_fallback(
        text, sanitizer_enabled=False
    )
    return data


def test_fenced_json_with_language_tag_parses():
    fenced = "```json\n" + json.dumps(_BATCH_TURN) + "\n```"
    assert _load(fenced) == _BATCH_TURN


def test_fenced_json_without_language_tag_parses():
    fenced = "```\n" + json.dumps(_BATCH_TURN) + "\n```"
    assert _load(fenced) == _BATCH_TURN


def test_unfenced_json_still_parses():
    assert _load(json.dumps(_BATCH_TURN)) == _BATCH_TURN


def test_fence_embedded_in_prose_still_fails():
    text = "Here is the plan:\n```json\n" + json.dumps(_BATCH_TURN) + "\n```"
    with pytest.raises(json.JSONDecodeError):
        _load(text)


def test_fence_with_trailing_prose_still_fails():
    text = "```json\n" + json.dumps(_BATCH_TURN) + "\n```\nDone."
    with pytest.raises(json.JSONDecodeError):
        _load(text)


def test_single_line_fence_is_left_alone():
    assert strip_markdown_fence("```json```") == "```json```"


def test_prose_is_left_alone():
    assert strip_markdown_fence("no fence here") == "no fence here"


def test_multi_action_planner_parses_fenced_batch():
    planner = MultiActionReActPlanner.__new__(MultiActionReActPlanner)
    planner._max_actions_per_turn = 16
    fenced = "```json\n" + json.dumps(_BATCH_TURN) + "\n```"
    result = planner._parse_response(fenced)
    assert isinstance(result, ToolCallBatch)
    assert result.actions[0].tool_name == "calc"


def test_react_planner_parses_fenced_final_answer():
    planner = ReActPlanner.__new__(ReActPlanner)
    fenced = "```json\n" + json.dumps(_SINGLE_TURN) + "\n```"
    result = planner._parse_response(fenced)
    assert isinstance(result, FinalAnswer)
    assert result.text == "42"


def test_fenced_degenerate_output_recovers_and_emits():
    duplicated = json.dumps(_BATCH_TURN) + json.dumps(_BATCH_TURN)
    fenced = "```json\n" + duplicated + "\n```"
    bus = AgentEventBus()
    events: list[DegenerateOutputTrimmedEvent] = []
    bus.subscribe(DegenerateOutputTrimmedEvent, events.append)
    data, _retained, _ = load_json_with_degenerate_fallback(
        fenced, sanitizer_enabled=True, provider="huggingface", event_bus=bus
    )
    assert data == _BATCH_TURN
    assert len(events) == 1
    assert events[0].retained_length < events[0].original_length


def _bus_with_capture(event_type):
    bus = AgentEventBus()
    events: list = []
    bus.subscribe(event_type, events.append)
    return bus, events


def test_fence_unwrap_emits_event_on_successful_parse():
    bus, events = _bus_with_capture(MarkdownFenceStrippedEvent)
    fenced = "```json\n" + json.dumps(_BATCH_TURN) + "\n```"
    data, _retained, _ = load_json_with_degenerate_fallback(
        fenced, sanitizer_enabled=False, provider="huggingface", event_bus=bus
    )
    assert data == _BATCH_TURN
    assert len(events) == 1
    assert events[0].provider == "huggingface"
    assert events[0].original_length == len(fenced)
    assert events[0].retained_length < events[0].original_length


def test_unfenced_parse_emits_no_fence_event():
    bus, events = _bus_with_capture(MarkdownFenceStrippedEvent)
    load_json_with_degenerate_fallback(
        json.dumps(_BATCH_TURN), sanitizer_enabled=False, event_bus=bus
    )
    assert events == []


def test_fenced_garbage_emits_no_fence_event():
    bus, events = _bus_with_capture(MarkdownFenceStrippedEvent)
    with pytest.raises(json.JSONDecodeError):
        load_json_with_degenerate_fallback(
            "```json\nnot json at all\n```", sanitizer_enabled=False, event_bus=bus
        )
    assert events == []


def test_fenced_degenerate_recovery_emits_both_events():
    bus, fence_events = _bus_with_capture(MarkdownFenceStrippedEvent)
    trim_events: list = []
    bus.subscribe(DegenerateOutputTrimmedEvent, trim_events.append)
    duplicated = json.dumps(_BATCH_TURN) + json.dumps(_BATCH_TURN)
    fenced = "```json\n" + duplicated + "\n```"
    data, _retained, _ = load_json_with_degenerate_fallback(
        fenced, sanitizer_enabled=True, provider="huggingface", event_bus=bus
    )
    assert data == _BATCH_TURN
    assert len(fence_events) == 1
    assert len(trim_events) == 1
    assert fence_events[0].original_length == len(fenced)


def test_role_prefixed_duplicate_json_recovers_via_sanitizer(monkeypatch):
    """Role prefix must be dropped before sanitizer bisection (G-5).

    raw_decode is forced to refuse trailing siblings so the sanitizer is
    the only recovery path; a stale unfenced value that still includes
    'assistant\\n' would shift the midpoint and refuse a recoverable
    duplicate. json.loads of a single object is left working.
    """
    inner = json.dumps(_BATCH_TURN)
    duplicated = inner + inner
    raw = "assistant\n\n" + duplicated

    orig_raw_decode = json.JSONDecoder.raw_decode

    def _no_trailing(self, s, idx=0):
        obj, end = orig_raw_decode(self, s, idx)
        if s[end:].strip():
            raise json.JSONDecodeError("trailing sibling", s, end)
        return obj, end

    monkeypatch.setattr(json.JSONDecoder, "raw_decode", _no_trailing)

    bus, trim_events = _bus_with_capture(DegenerateOutputTrimmedEvent)
    data, _retained, _ = load_json_with_degenerate_fallback(
        raw, sanitizer_enabled=True, provider="huggingface", event_bus=bus
    )
    assert data == _BATCH_TURN
    assert len(trim_events) == 1


def test_fence_and_leading_json_events_share_raw_original_length():
    bus, fence_events = _bus_with_capture(MarkdownFenceStrippedEvent)
    from fairlib.core.events import LeadingJsonRecoveredEvent

    leading_events: list = []
    bus.subscribe(LeadingJsonRecoveredEvent, leading_events.append)
    inner = json.dumps(_BATCH_TURN)
    raw = "assistant\n\n```json\n" + inner + "\n```"
    data, leading_retained, _ = load_json_with_degenerate_fallback(
        raw, sanitizer_enabled=False, provider="huggingface", event_bus=bus
    )
    assert data == _BATCH_TURN
    assert fence_events
    assert fence_events[0].original_length == len(raw)
    # Loader no longer emits LeadingJsonRecoveredEvent; callers emit after accept.
    assert leading_events == []
    assert leading_retained is not None
    assert len(leading_retained) < len(raw) or leading_retained != raw


def test_fenced_garbage_still_raises_typed_from_planner():
    planner = MultiActionReActPlanner.__new__(MultiActionReActPlanner)
    planner._max_actions_per_turn = 16
    with pytest.raises(PlannerParseError):
        planner._parse_response("```json\nnot json at all\n```")


def test_the_planning_layer_keeps_one_reader_per_json_shape():
    """The merge-base names are the readers; the escape mix rides their result."""
    from fairlib.core.json_utils import EscapeMix
    from fairlib.modules.planning import json_recovery

    assert not hasattr(json_recovery, "load_json_response")
    assert not hasattr(json_recovery, "try_load_leading_json")
    data, retained, escapes = load_json_with_degenerate_fallback(
        json.dumps(_BATCH_TURN), sanitizer_enabled=False
    )
    assert data == _BATCH_TURN
    assert retained is None
    assert isinstance(escapes, EscapeMix)
    leading = json_recovery.try_load_leading_json_value('{"a": 1} Thought: x')
    assert leading is not None
    assert leading[:2] == ({"a": 1}, '{"a": 1}')
    assert isinstance(leading[2], EscapeMix)


def test_a_leading_value_the_decoder_refuses_is_not_read_as_no_value():
    """A repeated key keeps its refusal; text with no leading value is None."""
    from fairlib.modules.planning.json_recovery import try_load_leading_json_value

    assert try_load_leading_json_value("Thought: no json here") is None
    with pytest.raises(PlannerParseError, match="repeats the key"):
        try_load_leading_json_value('{"a": 1, "a": 2}\nThought: x')
    with pytest.raises(PlannerParseError, match="repeats the key"):
        load_json_with_degenerate_fallback(
            'assistant:\n{"a": 1, "a": 2} trailing', sanitizer_enabled=False
        )
