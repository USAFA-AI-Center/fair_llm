"""Trace recorder registration for agent lifecycle events."""

from fairlib.core.event_bus import AgentEventBus
from fairlib.core.events import ToolCallRetryEvent
from fairlib.core.trace import TraceRecorder, _TRACE_EVENT_TYPES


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

    assert any(
        record.event_type == "ToolCallRetryEvent" for record in trace.events
    )
