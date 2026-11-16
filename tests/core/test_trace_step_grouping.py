# tests/core/test_trace_step_grouping.py
"""Grouped trace steps hold every recorded event, step-less ones included.

AgentStepEvent opens a step when the loop starts it, and nothing closes a
step but the next one, so an event that carries no step of its own (a model
invocation, a stream start or end, a bounded run) belongs to the step open
at its sequence: the step of the latest AgentStepEvent recorded before it.
An event after the last AgentStepEvent belongs to that last step. An event
recorded before the first AgentStepEvent belongs to no step and is kept in
before_first_step. An event that carries its own step stays in that step.
The flat event list is the full record either way.
"""

import asyncio
import json
from unittest.mock import AsyncMock, MagicMock

import pytest

from fairlib.core.errors import ConfigurationError
from fairlib.core.event_bus import AgentEventBus
from fairlib.core.events import (
    AgentStepEvent,
    MemorySummarizedEvent,
    ModelInvocationEvent,
    ModelInvocationOutcome,
    ToolCallPreEvent,
)
from fairlib.core.message import (
    Action,
    Message,
    Provenance,
    Thought,
    ToolCallBatch,
    observation_text,
)
from fairlib.core.tool_executor import ToolExecutor
from fairlib.core.tool_registry import ToolRegistry
from fairlib.core.trace import AgentRunTrace, TraceRecorder
from fairlib.core.types import SideEffect
from fairlib.modules.agent.simple_agent import SimpleAgent
from fairlib.modules.agent.worker_tool import WorkerAgentTool
from fairlib.modules.planning.react_planner import ReActPlanner
from tests.core.settable_planner import SettablePlanner
from tests.evaluation.conftest import scripted_chat_model


def _invocation(model_name: str = "m") -> ModelInvocationEvent:
    return ModelInvocationEvent(
        model_name=model_name,
        provider="p",
        duration_ms=1.0,
        outcome=ModelInvocationOutcome.COMPLETED,
        request_digest="ab" * 16,
        message_count=1,
    )


def _step(step: int) -> AgentStepEvent:
    return AgentStepEvent(step=step, max_steps=5, history_length=1)


def _tool_pre(step: int) -> ToolCallPreEvent:
    return ToolCallPreEvent(
        run_id="run-0",
        call_id="call-0",
        tool_name="t",
        tool_input="x",
        step=step,
        call_index=0,
    )


def _record(*events):
    bus = AgentEventBus()
    with TraceRecorder(bus) as recorder:
        for event in events:
            bus.emit(event)
    return recorder.finish(input_text="go")


def _grouped(trace):
    return {
        step.step: [(e.sequence, e.event_type) for e in step.events]
        for step in trace.steps
    }


def test_a_step_less_event_between_steps_belongs_to_the_open_step():
    trace = _record(_step(0), _invocation(), _step(1), _invocation())
    assert _grouped(trace) == {
        0: [(0, "AgentStepEvent"), (1, "ModelInvocationEvent")],
        1: [(2, "AgentStepEvent"), (3, "ModelInvocationEvent")],
    }
    assert trace.before_first_step == ()


def test_a_step_less_event_after_the_last_step_belongs_to_the_last_step():
    trace = _record(_step(0), _step(1), _invocation(), _invocation("n"))
    assert _grouped(trace)[1] == [
        (1, "AgentStepEvent"),
        (2, "ModelInvocationEvent"),
        (3, "ModelInvocationEvent"),
    ]


def test_a_step_less_event_before_the_first_step_belongs_to_no_step():
    summarized = MemorySummarizedEvent("window", "trim", (Message.system("s"),), ())
    trace = _record(_invocation(), summarized, _step(0), _invocation())
    assert [(e.sequence, e.event_type) for e in trace.before_first_step] == [
        (0, "ModelInvocationEvent"),
        (1, "MemorySummarizedEvent"),
    ]
    assert _grouped(trace) == {
        0: [(2, "AgentStepEvent"), (3, "ModelInvocationEvent")],
    }


def test_an_event_with_its_own_step_stays_in_that_step():
    trace = _record(_step(0), _step(1), _tool_pre(0), _invocation())
    assert _grouped(trace) == {
        0: [(0, "AgentStepEvent"), (2, "ToolCallPreEvent")],
        1: [(1, "AgentStepEvent"), (3, "ModelInvocationEvent")],
    }


def test_a_trace_with_no_step_keeps_every_event_before_the_first_step():
    trace = _record(_invocation(), _invocation("n"))
    assert trace.steps == ()
    assert [e.sequence for e in trace.before_first_step] == [0, 1]


def test_grouping_partitions_the_unchanged_flat_record():
    trace = _record(
        _invocation(), _step(0), _invocation(), _tool_pre(0), _step(1), _invocation()
    )
    assert [e.sequence for e in trace.events] == list(range(6))
    grouped = list(trace.before_first_step) + [
        event for step in trace.steps for event in step.events
    ]
    assert sorted(e.sequence for e in grouped) == [e.sequence for e in trace.events]
    assert all(e in trace.events for e in grouped)


def test_a_loaded_trace_rebuilds_the_grouping_the_saved_one_leaves_out(tmp_path):
    trace = _record(_invocation(), _step(0), _invocation())
    path = asyncio.run(trace.save(tmp_path / "trace.json"))
    saved = json.loads(path.read_text())
    assert "steps" not in saved and "before_first_step" not in saved
    assert [e["sequence"] for e in saved["events"]] == [0, 1, 2]

    loaded = asyncio.run(AgentRunTrace.load(path))
    assert [e.sequence for e in loaded.before_first_step] == [0]
    assert _grouped(loaded) == {
        0: [(1, "AgentStepEvent"), (2, "ModelInvocationEvent")],
    }


@pytest.mark.asyncio
async def test_a_failed_run_trace_groups_each_model_call_under_its_step():
    """A failed run's trace shows every model call under the step that made it."""
    planner = SettablePlanner()
    registry = ToolRegistry()
    executor = ToolExecutor(registry)
    llm = scripted_chat_model([])
    agent = SimpleAgent(llm, planner, tool_executor=executor, max_steps=3)
    calls = {"n": 0}

    async def _aplan(history, request, **kwargs):
        # The adapter emits its invocation event on the bound bus.
        agent.events.emit(_invocation(f"call-{calls['n']}"))
        calls["n"] += 1
        if calls["n"] == 1:
            return ToolCallBatch(
                thought=Thought(text="look"), actions=(Action("missing", "x"),)
            )
        raise ConfigurationError("planner broke")

    planner.aplan = AsyncMock(side_effect=_aplan)
    planner.render_step = MagicMock(side_effect=lambda item: Message.assistant("turn"))
    planner.render_observation = MagicMock(
        side_effect=lambda tool_name, observation, call_id=None: Message.user(
            observation_text(tool_name, observation),
            provenance=Provenance.OBSERVATION,
        )
    )

    recorder = TraceRecorder(agent.events)
    with pytest.raises(ConfigurationError, match="planner broke"):
        await recorder.arun(agent, "go")
    trace = recorder.trace
    assert trace is not None

    assert trace.status == "error"
    assert trace.error_type == "ConfigurationError"
    by_step = {
        step.step: [
            e.payload["model_name"]
            for e in step.events
            if e.event_type == "ModelInvocationEvent"
        ]
        for step in trace.steps
    }
    assert by_step == {0: ["call-0"], 1: ["call-1"]}


def test_a_request_event_is_traced_beside_its_invocation():
    from fairlib.core.events import ModelRequestEvent

    request = ModelRequestEvent(
        model_name="m",
        provider="p",
        request_digest="ab" * 16,
        roles=("system", "user"),
    )
    trace = _record(_step(0), request, _invocation())
    assert _grouped(trace) == {
        0: [
            (0, "AgentStepEvent"),
            (1, "ModelRequestEvent"),
            (2, "ModelInvocationEvent"),
        ]
    }
    payload = trace.steps[0].events[1].payload
    assert payload["roles"] == ["system", "user"]
    assert payload["request_digest"] == "ab" * 16


def test_a_chat_template_fallback_is_traced_beside_its_request():
    from fairlib.core.events import (
        ChatTemplateFallbackEvent,
        ChatTemplateFallbackReason,
        ModelRequestEvent,
    )

    fallback = ChatTemplateFallbackEvent(
        model_name="m",
        provider="huggingface",
        request_digest="cd" * 16,
        reason=ChatTemplateFallbackReason.NO_CHAT_TEMPLATE,
    )
    request = ModelRequestEvent(
        model_name="m",
        provider="huggingface",
        request_digest="cd" * 16,
        roles=("user",),
    )
    trace = _record(_step(0), fallback, request)
    assert _grouped(trace) == {
        0: [
            (0, "AgentStepEvent"),
            (1, "ChatTemplateFallbackEvent"),
            (2, "ModelRequestEvent"),
        ]
    }
    payload = trace.steps[0].events[1].payload
    assert payload["reason"] == "no_chat_template"
    assert payload["request_digest"] == "cd" * 16


def _answer(text: str) -> str:
    return json.dumps(
        {
            "thought": "t",
            "action": {"tool_name": "final_answer", "tool_input": {"text": text}},
        }
    )


def _agent(replies, registry=None, events=None) -> SimpleAgent:
    registry = registry or ToolRegistry()
    llm = scripted_chat_model(replies)
    return SimpleAgent(
        llm,
        ReActPlanner(llm, registry),
        tool_executor=ToolExecutor(registry),
        events=events,
        max_steps=3,
    )


async def _two_runs_in_one_block():
    agent = _agent([_answer("a"), _answer("b")])
    with TraceRecorder(agent.events) as recorder:
        await agent.arun("a")
        await agent.arun("b")
    return recorder.finish(input_text="a / b")


async def _a_worker_inside_one_run():
    bus = AgentEventBus()
    registry = ToolRegistry()
    worker = WorkerAgentTool(
        _agent([_answer("w")], events=bus),
        name="delegate",
        description="Delegates.",
        side_effect=SideEffect.READ_ONLY,
    )
    registry.register_tool(worker)
    call = {"tool_name": "delegate", "tool_input": {"subtask": "s"}}
    manager = _agent(
        [json.dumps({"thought": "t", "action": call}), _answer("m")],
        registry=registry,
        events=bus,
    )
    recorder = TraceRecorder(bus)
    await recorder.arun(manager, "go")
    return recorder.trace


async def _a_record_outside_every_run_after_a_step():
    agent = _agent([_answer("a")])
    with TraceRecorder(agent.events) as recorder:
        await agent.arun("a")
        agent.events.emit(_invocation("outside"))
    return recorder.finish(input_text="a")


@pytest.mark.parametrize(
    "record, steps, outside",
    [
        (_two_runs_in_one_block, [(0, 0), (1, 0)], 0),
        (_a_worker_inside_one_run, [(0, 0), (1, 0), (0, 1)], 0),
        (_a_record_outside_every_run_after_a_step, [(0, 0)], 1),
    ],
)
def test_each_run_keeps_its_own_steps(record, steps, outside):
    """A step holds one run's records, and no run's records sit in another's."""
    trace = asyncio.run(record())
    runs = list(dict.fromkeys(e.run_id for e in trace.events if e.run_id))
    assert [(runs.index(s.run_id), s.step) for s in trace.steps] == steps
    for step in trace.steps:
        assert {e.run_id for e in step.events} == {step.run_id}
    starts = [e for e in trace.events if e.event_type == "AgentRunStartEvent"]
    assert len(starts) == len(runs) and all(
        e in trace.before_first_step for e in starts
    )
    assert [e.run_id for e in trace.before_first_step].count(None) == outside
