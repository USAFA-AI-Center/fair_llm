# <NOT_REVIEWED>
"""Trace recorder registration for agent lifecycle events."""

import asyncio

import pytest

from fairlib.core.event_bus import AgentEventBus
from fairlib.core.events import ToolCallRetryEvent
from fairlib.core.trace import _TRACE_EVENT_TYPES, TraceRecorder
from fairlib.core.types import ToolCallContext


def test_tool_call_retry_event_is_traced():
    assert ToolCallRetryEvent in _TRACE_EVENT_TYPES

    bus = AgentEventBus()
    with TraceRecorder(bus) as recorder:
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

    message = Message.assistant(
        "ok",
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

    from fairlib.core.message import DoneReason

    bus = AgentEventBus()
    with TraceRecorder(bus, metadata={"reason": DoneReason.LENGTH}) as recorder:
        pass
    path = asyncio.run(recorder.finish(input_text="go").save(tmp_path / "trace.json"))
    assert json.loads(path.read_text())["metadata"] == {"reason": "length"}


def test_an_enum_dict_key_is_traced_as_its_value():
    from fairlib.core.trace import _to_trace_payload
    from fairlib.core.types import SideEffect

    assert _to_trace_payload({SideEffect.READ_ONLY: 1}) == {"read_only": 1}


def test_the_bounded_run_event_is_traced_as_plain_data():
    import json

    from fairlib.core.events import BoundedRunEvent
    from fairlib.core.sandbox import Bound, ComputeBounds, IsolationLevel

    assert BoundedRunEvent in _TRACE_EVENT_TYPES

    bus = AgentEventBus()
    with TraceRecorder(bus) as recorder:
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


def test_a_degraded_run_is_reproducible_from_its_trace():
    from fairlib.core.events import DegradedResponseEvent

    bus = AgentEventBus()
    with TraceRecorder(bus) as recorder:
        bus.emit(
            DegradedResponseEvent(
                kind="rate_limit",
                provider="p",
                retryable=True,
                should_compress=False,
                retry_after=2.5,
                status_code=429,
                message="slow down",
            )
        )
    trace = recorder.finish(input_text="go")

    assert [record.event_type for record in trace.events] == ["DegradedResponseEvent"]
    degraded = trace.events[0].payload
    assert degraded["kind"] == "rate_limit"
    assert degraded["retry_after"] == 2.5


class _HostileError(Exception):
    def __str__(self) -> str:
        raise RuntimeError("no text for you")


class _Meta(type):
    @property
    def __name__(cls) -> str:  # type: ignore[override]
        raise RuntimeError("no name for you")


class _NamelessError(Exception, metaclass=_Meta):
    pass


def test_an_exception_in_a_payload_is_rendered_through_the_safe_helpers():
    from fairlib.core.trace import _to_trace_payload

    assert _to_trace_payload(_HostileError("x")) == {
        "error_type": "_HostileError",
        "message": "<unrenderable _HostileError>",
    }
    payload = _to_trace_payload(_NamelessError("boom"))
    assert payload == {"error_type": "exception", "message": "boom"}


def test_a_hostile_exception_on_an_event_does_not_break_the_trace(tmp_path):
    from fairlib.core.events import ToolCallPostEvent

    bus = AgentEventBus()
    with TraceRecorder(bus) as recorder:
        bus.emit(
            ToolCallPostEvent(
                step=0,
                tool_name="t",
                tool_input="x",
                succeeded=False,
                observation="failed",
                call_index=0,
                error=None,
            )
        )
        bus.emit(
            ToolCallPostEvent(
                step=0,
                tool_name="t",
                tool_input=_HostileError("x"),
                succeeded=False,
                observation="failed",
                call_index=1,
            )
        )
    trace = recorder.finish(input_text="go", error=_HostileError("run"))

    rendered = trace.events[1].payload["tool_input"]
    assert rendered["error_type"] == "_HostileError"
    assert isinstance(rendered["message"], str)
    assert trace.error_type == "_HostileError"
    assert isinstance(trace.error_message, str)
    asyncio.run(trace.save(tmp_path / "trace.json"))


class _ClassLyingError(Exception):
    @property
    def __class__(self):  # type: ignore[override]
        raise RuntimeError("no class for you")


def test_an_exception_whose_class_attribute_raises_is_still_rendered():
    from fairlib.core.trace import _to_trace_payload

    payload = _to_trace_payload(_ClassLyingError("boom"))
    assert payload["error_type"] == "_ClassLyingError"
    assert isinstance(payload["message"], str)


def test_the_trace_records_a_cut_final_answer_and_a_declined_call() -> None:
    from fairlib.core.events import (
        ConstrainedDecodingDeclinedEvent,
        TruncatedFinalAnswerEvent,
    )

    assert TruncatedFinalAnswerEvent in _TRACE_EVENT_TYPES
    assert ConstrainedDecodingDeclinedEvent in _TRACE_EVENT_TYPES


def test_a_traced_run_records_a_refused_reply_as_one_parse_error_event():
    """The refusal is the trace's one record of a reply the planner did not read."""
    import asyncio
    import json

    from pydantic import BaseModel

    from fairlib.core.interfaces.tools import AbstractTool
    from fairlib.core.tool_executor import ToolExecutor
    from fairlib.core.tool_registry import ToolRegistry
    from fairlib.core.types import SideEffect, TextResult
    from fairlib.modules.agent.simple_agent import SimpleAgent
    from fairlib.modules.memory.base import WorkingMemory
    from fairlib.modules.planning.react_planner import ReActPlanner
    from tests.modules.planning.scripted_model import schema_reply_model

    class _Input(BaseModel):
        expression: str

    class _Calc(AbstractTool):
        name = "calc"
        description = "Evaluates an expression."
        input_schema = _Input
        output_schema = TextResult
        side_effect = SideEffect.READ_ONLY

        async def acall(
            self, tool_input: _Input, context: ToolCallContext
        ) -> TextResult:
            return TextResult(result=tool_input.expression)

    def reply(tool_name: str, tool_input: object) -> str:
        action = {"tool_name": tool_name, "tool_input": tool_input}
        return json.dumps({"thought": "t", "action": action})

    registry = ToolRegistry()
    registry.register_tool(_Calc())
    llm = schema_reply_model(
        reply("calc", "expression=3*3"), reply("final_answer", {"text": "done"})
    )
    planner = ReActPlanner(
        llm=llm,
        tool_registry=registry,
        stream=False,
        constrained_decoding=False,
    )
    bus = AgentEventBus()
    agent = SimpleAgent(
        llm=llm,
        planner=planner,
        tool_executor=ToolExecutor(registry),
        memory=WorkingMemory(),
        events=bus,
    )
    with TraceRecorder(bus) as recorder:
        assert asyncio.run(agent.arun("go")) == "done"
    trace = recorder.finish(input_text="go")

    assert sorted({record.event_type for record in trace.events}) == [
        "AgentStepEvent",
        "ModelInvocationEvent",
        "ModelRequestEvent",
        "PlannerParseErrorEvent",
    ]
    refusals = [r for r in trace.events if r.event_type == "PlannerParseErrorEvent"]
    assert len(refusals) == 1
    assert refusals[0].payload["will_retry"] is True


def test_a_traced_react_run_over_a_key_value_reply_records_its_refusal():
    """ReActPlanner reads only its JSON object: a key-value reply is one refusal in the trace."""
    import asyncio
    import json

    from fairlib.core.tool_executor import ToolExecutor
    from fairlib.core.tool_registry import ToolRegistry
    from fairlib.modules.agent.simple_agent import SimpleAgent
    from fairlib.modules.memory.base import WorkingMemory
    from fairlib.modules.planning.react_planner import ReActPlanner
    from tests.modules.planning.scripted_model import schema_reply_model

    answer = {"tool_name": "final_answer", "tool_input": {"text": "done"}}
    llm = schema_reply_model(
        "Thought: t\nAction:\ntool_name: final_answer\ntool_input: done",
        json.dumps({"thought": "t", "action": answer}),
    )
    registry = ToolRegistry()
    planner = ReActPlanner(
        llm=llm, tool_registry=registry, stream=False, constrained_decoding=False
    )
    bus = AgentEventBus()
    agent = SimpleAgent(
        llm=llm,
        planner=planner,
        tool_executor=ToolExecutor(registry),
        memory=WorkingMemory(),
        events=bus,
    )
    with TraceRecorder(bus) as recorder:
        assert asyncio.run(agent.arun("go")) == "done"
    trace = recorder.finish(input_text="go")

    assert sorted({record.event_type for record in trace.events}) == [
        "AgentStepEvent",
        "ModelInvocationEvent",
        "ModelRequestEvent",
        "PlannerParseErrorEvent",
    ]


def test_a_post_events_typed_output_is_traced_as_json_data(tmp_path):
    import json

    from fairlib.core.events import ToolCallPostEvent
    from fairlib.core.types import ToolOutput

    class _RunResult(ToolOutput):
        exit_code: int
        stdout: str
        files: list[str]

        def render(self) -> str:
            return f"exit {self.exit_code}"

    bus = AgentEventBus()
    with TraceRecorder(bus) as recorder:
        bus.emit(
            ToolCallPostEvent(
                step=0,
                tool_name="run",
                tool_input={"code": "print(1)"},
                succeeded=True,
                observation="exit 1",
                call_index=0,
                output=_RunResult(exit_code=1, stdout="1\n", files=["a.py"]),
            )
        )
        bus.emit(
            ToolCallPostEvent(
                step=0,
                tool_name="run",
                tool_input={"code": "x"},
                succeeded=False,
                observation="failed",
                call_index=1,
            )
        )
    trace = recorder.finish(input_text="go")

    payloads = [record.payload for record in trace.events]
    assert payloads[0]["output"] == {
        "exit_code": 1,
        "stdout": "1\n",
        "files": ["a.py"],
    }
    assert payloads[1]["output"] is None
    saved = json.loads(asyncio.run(trace.save(tmp_path / "trace.json")).read_text())
    assert saved["events"][0]["payload"]["output"]["exit_code"] == 1


def test_a_model_value_is_traced_as_its_json_data():
    from pydantic import BaseModel

    from fairlib.core.trace import _to_trace_payload

    class _Input(BaseModel):
        expression: str
        depth: int = 2

    assert _to_trace_payload(_Input(expression="1+1")) == {
        "expression": "1+1",
        "depth": 2,
    }


def test_the_with_block_records_inside_it_and_stops_at_its_end():
    bus = AgentEventBus()
    retry = ToolCallRetryEvent(
        step=0,
        tool_name="flaky",
        tool_input="x",
        call_index=0,
        retry_attempt=1,
        max_tool_retries=1,
        retry_after=None,
    )
    with TraceRecorder(bus) as recorder:
        bus.emit(retry)
    bus.emit(retry)
    trace = recorder.finish(input_text="go")
    assert [record.event_type for record in trace.events] == ["ToolCallRetryEvent"]


@pytest.mark.asyncio
async def test_a_trace_save_does_its_work_off_the_event_loop(tmp_path, monkeypatch):
    import inspect
    import json
    import threading

    import fairlib.core.trace as trace_module

    assert inspect.iscoroutinefunction(trace_module.AgentRunTrace.save)
    threads: list[int] = []

    def recorded(real):
        def call(*args, **kwargs):
            threads.append(threading.get_ident())
            return real(*args, **kwargs)

        return call

    monkeypatch.setattr(
        trace_module, "strict_json_data", recorded(trace_module.strict_json_data)
    )
    monkeypatch.setattr(
        trace_module, "write_text_atomic", recorded(trace_module.write_text_atomic)
    )
    trace = TraceRecorder(AgentEventBus()).finish(input_text="go", output="done")

    path = await trace.save(tmp_path / "nested" / "trace.json")

    assert json.loads(path.read_text())["output"] == "done"
    assert len(threads) == 2
    assert threading.get_ident() not in threads


def test_the_trace_records_are_plain_concrete_classes():
    import dataclasses
    import importlib

    import fairlib
    from fairlib.core.trace import AgentRunTrace, TraceEventRecord, TraceStepRecord

    for record_class in (AgentRunTrace, TraceEventRecord, TraceStepRecord):
        assert record_class.__mro__ == (record_class, object)
        assert dataclasses.is_dataclass(record_class)
    for name in (
        "AbstractAgentRunTrace",
        "AbstractTraceEventRecord",
        "AbstractTraceStepRecord",
    ):
        assert not hasattr(fairlib, name)
        assert name not in fairlib.__all__
    with pytest.raises(ImportError):
        importlib.import_module("fairlib.core.interfaces.trace")
