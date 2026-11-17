# tests/core/test_trace_recorder.py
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
                run_id="run-0",
                call_id="call-0",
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
    from fairlib.core.events import LifecycleHookPoint
    from fairlib.core.message import DoneReason
    from fairlib.core.trace import _to_trace_payload

    assert _to_trace_payload(LifecycleHookPoint.POST_TOOL) == "post_tool"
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
    def __name__(cls) -> str:  # pyright: ignore[reportIncompatibleVariableOverride]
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
                run_id="run-0",
                call_id="call-0",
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
                run_id="run-0",
                call_id="call-0",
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
    def __class__(self):  # pyright: ignore[reportIncompatibleMethodOverride]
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
        events=bus,
    )
    with TraceRecorder(bus) as recorder:
        assert asyncio.run(agent.arun("go")) == "done"
    trace = recorder.finish(input_text="go")

    assert sorted({record.event_type for record in trace.events}) == [
        "AgentRunEndEvent",
        "AgentRunStartEvent",
        "AgentStepEvent",
        "Commit",
        "ModelInvocationEvent",
        "ModelRequestEvent",
        "PlannerParseErrorEvent",
        "Status",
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
        events=bus,
    )
    with TraceRecorder(bus) as recorder:
        assert asyncio.run(agent.arun("go")) == "done"
    trace = recorder.finish(input_text="go")

    assert sorted({record.event_type for record in trace.events}) == [
        "AgentRunEndEvent",
        "AgentRunStartEvent",
        "AgentStepEvent",
        "Commit",
        "ModelInvocationEvent",
        "ModelRequestEvent",
        "PlannerParseErrorEvent",
        "Status",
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
                run_id="run-0",
                call_id="call-0",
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
                run_id="run-0",
                call_id="call-0",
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
        run_id="run-0",
        call_id="call-0",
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


# Records, run events and the run each event was delivered in


def _session_records() -> list:
    from fairlib.core.message import Message, Provenance
    from fairlib.core.session_records import (
        Answered,
        Commit,
        InputResponse,
        Pending,
        Range,
        Reset,
        Rewound,
        RunState,
        Status,
    )
    from fairlib.core.types import SessionStatus, Taint

    summary = Message.user("summary", provenance=Provenance.SUMMARY)
    return [
        Commit("user", Message.user("hi"), taint=Taint.CLEAN, position=0),
        Range(0, 1, "compaction", messages=(summary,), position=1),
        Rewound(1, position=2),
        Reset(position=3),
        Status(
            SessionStatus.FAILED,
            metadata={"attempt": 2, "notes": ["a", {"b": None}]},
            position=4,
        ),
        Pending(RunState(run_id="run-1"), position=5),
        Answered(InputResponse("r1", allowed=True), position=6),
    ]


def test_every_record_and_run_event_is_traced():
    from fairlib.core.events import (
        AgentRunEndEvent,
        AgentRunStartEvent,
        DraftRejectedEvent,
    )
    from fairlib.core.session_records import SESSION_RECORD_TYPES

    for event_type in (
        *SESSION_RECORD_TYPES,
        AgentRunStartEvent,
        AgentRunEndEvent,
        DraftRejectedEvent,
    ):
        assert event_type in _TRACE_EVENT_TYPES


@pytest.mark.parametrize(
    "record", _session_records(), ids=lambda record: type(record).__name__
)
def test_a_records_payload_is_its_stored_shape_and_reads_back(record, tmp_path):
    import json

    from fairlib.core.session_records import record_from_dict

    bus = AgentEventBus()
    with TraceRecorder(bus) as recorder:
        bus.emit(record)
    trace = recorder.finish(input_text="go")
    (traced,) = trace.events
    assert traced.event_type == type(record).__name__
    assert traced.payload == record.to_dict()
    assert record_from_dict(traced.payload) == record

    path = asyncio.run(trace.save(tmp_path / "trace.json"))
    (saved,) = json.loads(path.read_text())["events"]
    assert record_from_dict(saved["payload"]) == record


def test_a_run_start_carries_its_input_and_view_as_stored_shapes():
    from fairlib.core.events import AgentRunStartEvent
    from fairlib.core.message import Message
    from fairlib.core.session_records import (
        InputResponse,
        ResumeInput,
        record_from_dict,
    )

    records = _session_records()
    answer = InputResponse("r1", allowed=True)
    start = AgentRunStartEvent(
        run_id="run-1",
        input=Message.user("hi"),
        view=tuple(records),
        resume=ResumeInput((answer,)),
    )
    bus = AgentEventBus()
    with TraceRecorder(bus) as recorder:
        bus.emit(start)
    (traced,) = recorder.finish(input_text="go").events
    assert traced.payload["run_id"] == "run-1"
    assert Message.from_dict(traced.payload["input"]) == start.input
    assert [record_from_dict(entry) for entry in traced.payload["view"]] == records
    assert traced.payload["resume"] == {"responses": [answer.to_dict()]}


def test_current_run_id_reads_the_innermost_run_of_any_executor():
    from fairlib.core.tool_executor import ToolExecutor, current_run_id
    from fairlib.core.tool_registry import ToolRegistry

    outer = ToolExecutor(ToolRegistry())
    inner = ToolExecutor(ToolRegistry())

    async def main() -> list:
        seen = [current_run_id()]
        async with outer.run(run_id="outer"):
            seen.append(current_run_id())
            async with inner.run(run_id="inner"):
                seen.append(current_run_id())
                seen.append(await asyncio.to_thread(current_run_id))
                loop = asyncio.get_running_loop()
                seen.append(await loop.run_in_executor(None, current_run_id))
            seen.append(current_run_id())
        seen.append(current_run_id())
        return seen

    assert asyncio.run(main()) == [None, "outer", "inner", "inner", None, "outer", None]


def _reply(tool_name: str, tool_input: object) -> str:
    import json

    return json.dumps(
        {"thought": "t", "action": {"tool_name": tool_name, "tool_input": tool_input}}
    )


def _react_agent(llm, *tools, bus=None):
    from fairlib.core.tool_executor import ToolExecutor
    from fairlib.core.tool_registry import ToolRegistry
    from fairlib.modules.agent.simple_agent import SimpleAgent
    from fairlib.modules.planning.react_planner import ReActPlanner

    registry = ToolRegistry()
    for tool in tools:
        registry.register_tool(tool)
    planner = ReActPlanner(
        llm=llm, tool_registry=registry, stream=False, constrained_decoding=False
    )
    return SimpleAgent(
        llm=llm,
        planner=planner,
        tool_executor=ToolExecutor(registry),
        events=bus if bus is not None else AgentEventBus(),
    )


def _awaiting_tool(work):
    from fairlib.core.interfaces.tools import AbstractTool
    from fairlib.core.types import SideEffect, StringInput, TextResult

    class _Awaits(AbstractTool):
        name = "awaits"
        description = "Awaits other work."
        input_schema = StringInput
        output_schema = TextResult
        side_effect = SideEffect.EXTERNAL

        async def acall(self, tool_input, context: ToolCallContext) -> TextResult:
            return TextResult(result=await work(tool_input.input))

    return _Awaits()


def _start_ids(trace) -> list:
    return [
        (record.payload["run_id"], record.run_id)
        for record in trace.events
        if record.event_type == "AgentRunStartEvent"
    ]


def test_an_arun_trace_takes_its_run_id_from_its_runs_start_and_stamps_each_event():
    from tests.modules.planning.scripted_model import schema_reply_model

    llm = schema_reply_model(_reply("final_answer", {"text": "done"}))
    agent = _react_agent(llm)
    recorder = TraceRecorder(agent.events)
    assert not hasattr(recorder, "run_id")

    assert asyncio.run(asyncio.wait_for(recorder.arun(agent, "go"), 5)) == "done"

    trace = recorder.trace
    assert trace is not None and isinstance(trace.run_id, str)
    assert _start_ids(trace) == [(trace.run_id, trace.run_id)]
    assert {record.run_id for record in trace.events} == {trace.run_id}
    assert trace.events[-1].event_type == "AgentRunEndEvent"
    assert trace.events[-1].payload["status"] == "completed"


def test_a_with_block_names_no_run_and_stamps_each_event_with_its_own():
    from tests.modules.planning.scripted_model import schema_reply_model

    llm = schema_reply_model(
        _reply("final_answer", {"text": "one"}), _reply("final_answer", {"text": "two"})
    )
    agent = _react_agent(llm)
    with TraceRecorder(agent.events) as recorder:
        asyncio.run(asyncio.wait_for(agent.arun("a"), 5))
        asyncio.run(asyncio.wait_for(agent.arun("b"), 5))
    trace = recorder.finish(input_text="session")

    assert trace.run_id is None
    starts = _start_ids(trace)
    assert len(starts) == 2 and starts[0][0] != starts[1][0]
    assert all(payload_id == stamped for payload_id, stamped in starts)


def test_a_nested_workers_events_on_a_shared_bus_stay_stamped_with_its_run():
    from tests.modules.planning.scripted_model import schema_reply_model

    llm = schema_reply_model(
        _reply("awaits", {"input": "sub"}),
        _reply("final_answer", {"text": "worker done"}),
        _reply("final_answer", {"text": "done"}),
    )
    bus = AgentEventBus()
    worker = _react_agent(llm, bus=bus)
    manager = _react_agent(llm, _awaiting_tool(worker.arun), bus=bus)
    recorder = TraceRecorder(bus)

    asyncio.run(asyncio.wait_for(recorder.arun(manager, "go"), 5))

    trace = recorder.trace
    assert trace is not None
    (outer, _), (inner, _) = _start_ids(trace)
    assert trace.run_id == outer and inner != outer
    assert all(payload_id == stamped for payload_id, stamped in _start_ids(trace))
    requests = [r.run_id for r in trace.events if r.event_type == "ModelRequestEvent"]
    assert requests == [outer, inner, outer]


def test_an_event_delivered_outside_every_run_is_kept_unattributed():
    from fairlib.core.events import ResponseRepeatEvent
    from tests.modules.planning.scripted_model import schema_reply_model

    llm = schema_reply_model(
        _reply("awaits", {"input": "x"}), _reply("final_answer", {"text": "done"})
    )
    bus = AgentEventBus()

    def emit(similarity: float) -> None:
        bus.emit(
            ResponseRepeatEvent(
                previous="a",
                current="a",
                similarity=similarity,
                threshold=0.5,
                attempt=2,
            )
        )

    async def work(text: str) -> str:
        await asyncio.to_thread(emit, 0.6)
        await asyncio.get_running_loop().run_in_executor(None, emit, 0.7)
        return text

    agent = _react_agent(llm, _awaiting_tool(work), bus=bus)
    recorder = TraceRecorder(bus)

    asyncio.run(asyncio.wait_for(recorder.arun(agent, "go"), 5))

    trace = recorder.trace
    assert trace is not None
    repeats = [
        (r.payload["similarity"], r.run_id)
        for r in trace.events
        if r.event_type == "ResponseRepeatEvent"
    ]
    assert repeats == [(0.6, trace.run_id), (0.7, None)]


def test_a_neighbours_model_calls_on_a_shared_model_stay_out_of_the_trace():
    import contextvars

    from tests.modules.planning.scripted_model import schema_reply_model

    llm = schema_reply_model(
        _reply("awaits", {"input": "x"}),
        _reply("final_answer", {"text": "neighbour done"}),
        _reply("final_answer", {"text": "done"}),
    )
    neighbour = _react_agent(llm)

    async def run_the_neighbour(text: str) -> str:
        # The neighbour's run is started in a context of its own, as a run
        # another caller started on the same model would be.
        loop = asyncio.get_running_loop()
        task = loop.create_task(neighbour.arun(text), context=contextvars.Context())
        answer = await task
        assert isinstance(answer, str)
        return answer

    agent = _react_agent(llm, _awaiting_tool(run_the_neighbour))
    neighbour_requests: list = []
    from fairlib.core.events import ModelRequestEvent

    neighbour.events.subscribe(ModelRequestEvent, neighbour_requests.append)
    recorder = TraceRecorder(agent.events)

    assert asyncio.run(asyncio.wait_for(recorder.arun(agent, "go"), 5)) == "done"

    trace = recorder.trace
    assert trace is not None
    assert len(neighbour_requests) == 1
    requests = [r for r in trace.events if r.event_type == "ModelRequestEvent"]
    assert len(requests) == 2
    assert {record.run_id for record in trace.events} == {trace.run_id}


def test_events_emitted_from_threads_take_distinct_sequences(monkeypatch):
    import threading
    import time

    import fairlib.core.trace as trace_module

    real_now = trace_module._utc_now

    def slow_now() -> str:
        time.sleep(0.001)
        return real_now()

    monkeypatch.setattr(trace_module, "_utc_now", slow_now)
    bus = AgentEventBus()
    retry = ToolCallRetryEvent(
        run_id="run-0",
        call_id="call-0",
        step=0,
        tool_name="flaky",
        tool_input="x",
        call_index=0,
        retry_attempt=1,
        max_tool_retries=1,
    )
    with TraceRecorder(bus) as recorder:
        threads = [
            threading.Thread(target=lambda: [bus.emit(retry) for _ in range(5)])
            for _ in range(8)
        ]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(10)
    trace = recorder.finish(input_text="go")

    assert [record.sequence for record in trace.events] == list(range(40))
