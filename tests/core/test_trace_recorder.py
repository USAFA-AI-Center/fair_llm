"""Trace recorder registration for agent lifecycle events."""

from fairlib.core.event_bus import AgentEventBus
from fairlib.core.events import ToolCallRetryEvent
from fairlib.core.trace import _TRACE_EVENT_TYPES, TraceRecorder


def test_tool_call_retry_event_is_traced():
    assert ToolCallRetryEvent in _TRACE_EVENT_TYPES

    bus = AgentEventBus()
    recorder = TraceRecorder(bus)
    recorder.start()
    bus.emit(
        ToolCallRetryEvent(
            step=0,
            tool_name="flaky",
            tool_input="x",
            call_index=0,
            retry_attempt=1,
            max_tool_retries=1,
            retry_after=1.5,
        )
    )
    trace = recorder.finish(input_text="go")

    assert any(record.event_type == "ToolCallRetryEvent" for record in trace.events)


def test_trace_payload_includes_message_usage():
    from fairlib.core.message import DoneReason, Message, Usage
    from fairlib.core.trace import _to_trace_payload

    message = Message(
        role="assistant",
        content="ok",
        usage=Usage(
            prompt_tokens=8, completion_tokens=3, done_reason=DoneReason.LENGTH
        ),
    )
    payload = _to_trace_payload(message)
    assert payload["usage"]["prompt_tokens"] == 8
    assert payload["usage"]["done_reason"] == "length"


def test_trace_records_the_model_invocation_event_without_content():
    from fairlib.core.event_bus import AgentEventBus
    from fairlib.core.events import ModelInvocationEvent, ModelInvocationOutcome
    from fairlib.core.message import DoneReason, Usage
    from fairlib.core.trace import TraceRecorder

    bus = AgentEventBus()
    with TraceRecorder(bus) as recorder:
        bus.emit(
            ModelInvocationEvent(
                model_name="m",
                provider="p",
                duration_ms=12.5,
                outcome=ModelInvocationOutcome.COMPLETED,
                request_digest="ab" * 16,
                message_count=2,
                usage=Usage(prompt_tokens=3, done_reason=DoneReason.LENGTH),
            )
        )
    trace = recorder.finish(input_text="go")
    records = [r for r in trace.events if r.event_type == "ModelInvocationEvent"]
    assert len(records) == 1
    payload = records[0].payload
    assert payload["outcome"] == "completed"
    assert payload["usage"]["prompt_tokens"] == 3
    assert payload["usage"]["done_reason"] == "length"
    assert payload["request_digest"] == "ab" * 16
    assert "content" not in payload


def test_an_enum_member_is_traced_as_its_value():
    from fairlib.core.events import SummarizationReason
    from fairlib.core.message import DoneReason
    from fairlib.core.trace import _to_trace_payload

    assert (
        _to_trace_payload(SummarizationReason.CAPABILITY_DENIED) == "capability_denied"
    )
    assert _to_trace_payload({"reason": DoneReason.LENGTH}) == {"reason": "length"}


def test_an_enum_in_run_trace_metadata_saves_as_its_value(tmp_path):
    import json

    from fairlib.core.events import GuardType

    bus = AgentEventBus()
    recorder = TraceRecorder(bus, metadata={"guard": GuardType.REPEAT_SIGNATURE})
    recorder.start()
    path = recorder.finish(input_text="go").save(tmp_path / "trace.json")
    assert json.loads(path.read_text())["metadata"] == {"guard": "repeat_signature"}


def test_an_enum_dict_key_is_traced_as_its_value():
    from fairlib.core.interfaces.tools import SideEffect
    from fairlib.core.trace import _to_trace_payload

    assert _to_trace_payload({SideEffect.READ_ONLY: 1}) == {"read_only": 1}


def test_the_bounded_run_event_is_traced_as_plain_data():
    import json

    from fairlib.core.events import BoundedRunEvent
    from fairlib.core.sandbox import Bound, ComputeBounds, IsolationLevel

    assert BoundedRunEvent in _TRACE_EVENT_TYPES

    bus = AgentEventBus()
    recorder = TraceRecorder(bus)
    recorder.start()
    bus.emit(
        BoundedRunEvent(
            entry_point="pkg.module:function",
            required=IsolationLevel.BOUNDED,
            achieved=None,
            bounds=ComputeBounds(cpu_seconds=8, wall_seconds=10),
            outcome=BoundedRunEvent.Outcome.BOUND_TRIPPED,
            duration_seconds=10.25,
            bound=Bound.WALL,
            tool_name="calculus",
        )
    )
    trace = recorder.finish(input_text="go")

    records = [r for r in trace.events if r.event_type == "BoundedRunEvent"]
    assert len(records) == 1
    assert records[0].payload == {
        "entry_point": "pkg.module:function",
        "required": "bounded",
        "achieved": None,
        "bounds": {
            "cpu_seconds": 8.0,
            "memory_bytes": 0,
            "wall_seconds": 10.0,
            "output_bytes": 0,
            "file_bytes": 0,
            "max_tasks": 0,
        },
        "outcome": "bound_tripped",
        "duration_seconds": 10.25,
        "bound": "wall",
        "tool_name": "calculus",
    }
    assert json.loads(json.dumps(trace.to_dict()))["events"][0]["payload"] == (
        records[0].payload
    )


def test_a_bounded_run_with_no_tripped_bound_traces_a_null_bound():
    from fairlib.core.events import BoundedRunEvent
    from fairlib.core.sandbox import ComputeBounds, IsolationLevel
    from fairlib.core.trace import _to_trace_payload

    payload = _to_trace_payload(
        BoundedRunEvent(
            entry_point="pkg.module:function",
            required=IsolationLevel.BOUNDED,
            achieved=IsolationLevel.BOUNDED,
            bounds=ComputeBounds(),
            outcome=BoundedRunEvent.Outcome.COMPLETED,
            duration_seconds=0.1,
        )
    )
    assert payload["bound"] is None
    assert payload["outcome"] == "completed"
    assert payload["required"] == "bounded"
    assert payload["achieved"] == "bounded"
