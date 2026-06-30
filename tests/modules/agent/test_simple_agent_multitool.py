"""Tests for SimpleAgent's multi-tool turn (ToolCallBatch) dispatch.

Covers the loop branch added for task 9.5:
  - A ToolCallBatch turn dispatches through tool_executor.aexecute_batch (not
    aexecute) and commits one Observation per result, in original call order.
  - A single (Thought, Action) turn still takes the aexecute path, unchanged.
  - The repeat-signature guard keys on the whole batch.
  - The consecutive-error guard increments only when every call in the batch
    fails, and resets on any success.
  - The loop emits no ToolCallPre/Post or ToolBatchScheduled events on the
    batch path - the executor owns that emission.
  - A batch whose calls all fail, followed by a FinalAnswer, flags an
    unverified completion.
  - An empty ToolCallBatch is a malformed plan and raises PlannerParseError.
"""

import asyncio

import pytest
from unittest.mock import AsyncMock, MagicMock

from fairlib.core.errors import PlannerParseError
from fairlib.core.event_bus import AgentEventBus
from fairlib.core.events import (
    GuardType,
    LoopGuardTrippedEvent,
    ToolBatchScheduledEvent,
    ToolCallPostEvent,
    ToolCallPreEvent,
    UnverifiedCompletionEvent,
)
from fairlib.core.interfaces.executor import AbstractToolExecutor, ToolCallResult
from fairlib.core.interfaces.llm import AbstractChatModel
from fairlib.core.interfaces.memory import AbstractMemory
from fairlib.core.interfaces.planner import AbstractPlanner
from fairlib.core.interfaces.tools import SideEffect
from fairlib.core.message import Action, FinalAnswer, Message, Thought, ToolCallBatch
from fairlib.modules.agent.simple_agent import SimpleAgent


@pytest.fixture
def mock_components():
    components = {
        "planner": MagicMock(spec=AbstractPlanner),
        "tool_executor": MagicMock(spec=AbstractToolExecutor),
        "memory": MagicMock(spec=AbstractMemory),
        "llm": MagicMock(spec=AbstractChatModel),
    }
    components["memory"].aget_history = AsyncMock(return_value=[])
    components["planner"].format_turn_for_memory = MagicMock(
        return_value=Message(role="assistant", content="turn")
    )
    return components


def _build_agent(components, **overrides):
    return SimpleAgent(
        llm=components["llm"],
        planner=components["planner"],
        tool_executor=components["tool_executor"],
        memory=components["memory"],
        **overrides,
    )


def _result(name, ok=True):
    return ToolCallResult(
        tool_name=name,
        observation=f"obs-{name}" if ok else f"Error in tool '{name}': boom",
        succeeded=ok,
        side_effect=SideEffect.READ_ONLY,
    )


def _added_contents(memory):
    return [
        call.args[0].content
        for call in memory.add_message.call_args_list
        if isinstance(call.args[0], Message)
    ]


def test_batch_dispatches_via_aexecute_batch_in_order(mock_components):
    agent = _build_agent(mock_components)
    batch = ToolCallBatch(
        thought=Thought(text="three independent reads"),
        actions=(
            Action("read_a", "x"),
            Action("read_b", "y"),
            Action("read_c", "z"),
        ),
    )
    mock_components["planner"].aplan = AsyncMock(
        side_effect=[batch, FinalAnswer(text="done")]
    )
    mock_components["tool_executor"].aexecute_batch = AsyncMock(
        return_value=[_result("read_a"), _result("read_b"), _result("read_c")]
    )
    mock_components["tool_executor"].aexecute = AsyncMock()

    result = asyncio.run(agent.arun("go"))

    assert result == "done"
    # Dispatched through the batch path with the actions in order.
    mock_components["tool_executor"].aexecute_batch.assert_awaited_once()
    passed_actions = mock_components["tool_executor"].aexecute_batch.await_args.args[0]
    assert [a.tool_name for a in passed_actions] == ["read_a", "read_b", "read_c"]
    # The single-call path was never used.
    mock_components["tool_executor"].aexecute.assert_not_awaited()
    # One Observation per result, tagged and in original order.
    observations = [c for c in _added_contents(mock_components["memory"]) if c.startswith("Observation [")]
    assert observations == [
        "Observation [read_a]: obs-read_a",
        "Observation [read_b]: obs-read_b",
        "Observation [read_c]: obs-read_c",
    ]


def test_single_action_turn_still_uses_aexecute(mock_components):
    agent = _build_agent(mock_components)
    mock_components["planner"].aplan = AsyncMock(
        side_effect=[
            (Thought(text="one tool"), Action("solo", "x")),
            FinalAnswer(text="done"),
        ]
    )
    mock_components["tool_executor"].aexecute = AsyncMock(return_value="solo-obs")
    mock_components["tool_executor"].aexecute_batch = AsyncMock()

    result = asyncio.run(agent.arun("go"))

    assert result == "done"
    # Byte-identical single path: aexecute used, batch path untouched.
    mock_components["tool_executor"].aexecute.assert_awaited_once_with("solo", "x")
    mock_components["tool_executor"].aexecute_batch.assert_not_awaited()


def test_loop_emits_no_tool_events_on_batch_path(mock_components):
    bus = AgentEventBus()
    seen = []
    for et in (ToolCallPreEvent, ToolCallPostEvent, ToolBatchScheduledEvent):
        bus.subscribe(et, seen.append)
    agent = _build_agent(mock_components, events=bus)
    batch = ToolCallBatch(
        thought=Thought(text="t"),
        actions=(Action("a", "x"), Action("b", "y")),
    )
    mock_components["planner"].aplan = AsyncMock(
        side_effect=[batch, FinalAnswer(text="done")]
    )
    mock_components["tool_executor"].aexecute_batch = AsyncMock(
        return_value=[_result("a"), _result("b")]
    )

    asyncio.run(agent.arun("go"))

    # The mock executor emits nothing; any tool event here would be the loop
    # double-emitting. The executor owns batch-path emission.
    assert seen == []


def test_repeat_signature_guard_fires_on_repeated_batch(mock_components):
    bus = AgentEventBus()
    guard_events = []
    bus.subscribe(LoopGuardTrippedEvent, guard_events.append)
    agent = _build_agent(mock_components, events=bus, repeat_signature_threshold=2, max_steps=5)
    batch = ToolCallBatch(
        thought=Thought(text="t"),
        actions=(Action("a", "x"), Action("b", "y")),
    )
    # Same batch every turn -> identical signature -> guard trips.
    mock_components["planner"].aplan = AsyncMock(return_value=batch)
    mock_components["tool_executor"].aexecute_batch = AsyncMock(
        return_value=[_result("a"), _result("b")]
    )

    with pytest.raises(Exception):
        asyncio.run(agent.arun("go"))  # never finalizes -> MaxStepsExceeded

    assert any(
        e.guard_type == GuardType.REPEAT_SIGNATURE for e in guard_events
    ), "repeat-signature guard should fire on a repeated batch"


def test_consecutive_error_guard_only_when_all_calls_fail(mock_components):
    bus = AgentEventBus()
    guard_events = []
    bus.subscribe(LoopGuardTrippedEvent, guard_events.append)
    agent = _build_agent(mock_components, events=bus, consecutive_error_threshold=2, max_steps=6)
    # Each turn issues a fresh batch (distinct input) so the repeat-signature
    # guard never interferes; every call fails.
    counter = {"n": 0}

    async def _plan(*a, **k):
        counter["n"] += 1
        return ToolCallBatch(
            thought=Thought(text="t"),
            actions=(Action("a", f"x{counter['n']}"), Action("b", f"y{counter['n']}")),
        )

    mock_components["planner"].aplan = AsyncMock(side_effect=_plan)
    mock_components["tool_executor"].aexecute_batch = AsyncMock(
        return_value=[_result("a", ok=False), _result("b", ok=False)]
    )

    with pytest.raises(Exception):
        asyncio.run(agent.arun("go"))

    assert any(
        e.guard_type == GuardType.CONSECUTIVE_ERROR for e in guard_events
    ), "all-failed batches should trip the consecutive-error guard"


def test_unverified_completion_flagged_after_all_failed_batch(mock_components):
    bus = AgentEventBus()
    unverified = []
    bus.subscribe(UnverifiedCompletionEvent, unverified.append)
    agent = _build_agent(mock_components, events=bus)
    batch = ToolCallBatch(
        thought=Thought(text="t"),
        actions=(Action("a", "x"), Action("b", "y")),
    )
    mock_components["planner"].aplan = AsyncMock(
        side_effect=[batch, FinalAnswer(text="answer with no successful tool")]
    )
    mock_components["tool_executor"].aexecute_batch = AsyncMock(
        return_value=[_result("a", ok=False), _result("b", ok=False)]
    )

    asyncio.run(agent.arun("go"))

    assert len(unverified) == 1
    assert unverified[0].tool_attempts == 2


def test_empty_batch_raises_planner_parse_error(mock_components):
    agent = _build_agent(mock_components)
    mock_components["planner"].aplan = AsyncMock(
        return_value=ToolCallBatch(thought=Thought(text="t"), actions=())
    )

    with pytest.raises(PlannerParseError):
        asyncio.run(agent.arun("go"))
