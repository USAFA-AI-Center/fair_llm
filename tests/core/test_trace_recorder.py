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
