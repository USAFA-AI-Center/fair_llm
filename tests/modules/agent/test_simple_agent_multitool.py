"""Tests for SimpleAgent's multi-tool turn (ToolCallBatch) dispatch.

Covers the loop branch added for task 9.5:
  - A ToolCallBatch turn dispatches through tool_executor.aexecute_batch (not
    aexecute) and commits one Observation per result, in original call order.
  - A single (Thought, Action) turn still takes the aexecute path, unchanged.
  - The repeat-signature guard keys on the whole batch.
  - The consecutive-error guard counts a turn with ANY failed call as one
    error crossing, and resets only on a fully clean turn.
  - Batch-path tool events: when the executor shares the agent's bus it owns
    emission; when the executor has no bus the agent emits the per-call
    ToolCallPre/Post pairs itself, so batch turns are never silent.
  - Mismatched agent/executor buses are rejected at construction.
  - A batch whose calls all fail, followed by a FinalAnswer, flags an
    unverified completion.
  - An empty ToolCallBatch raises PlannerParseError at construction.
"""

import asyncio

import pytest
from unittest.mock import AsyncMock, MagicMock

from fairlib.core.errors import PlannerParseError
from fairlib.core.event_bus import AgentEventBus
from fairlib.core.events import (
    GuardType,
    LoopGuardTrippedEvent,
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
    # Mirror MultiActionReActPlanner's observation shape: the tool tag sits
    # after the "Observation: " marker the summarizer keys on.
    components["planner"].format_observation_for_memory = MagicMock(
        side_effect=lambda tool_name, observation, call_id=None: Message(
            role="system", content=f"Observation: [{tool_name}] {observation}"
        )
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
    observations = [c for c in _added_contents(mock_components["memory"]) if c.startswith("Observation: [")]
    assert observations == [
        "Observation: [read_a] obs-read_a",
        "Observation: [read_b] obs-read_b",
        "Observation: [read_c] obs-read_c",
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


def test_batch_path_emits_per_call_events_when_executor_bus_unshared(mock_components):
    bus = AgentEventBus()
    pre, post = [], []
    bus.subscribe(ToolCallPreEvent, pre.append)
    bus.subscribe(ToolCallPostEvent, post.append)
    # The spec'd executor mock exposes event_bus as a MagicMock, which is not
    # an AbstractEventBus - so the agent must own per-call emission for the
    # batch, or these calls would be invisible on the agent's bus.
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

    assert [e.tool_name for e in pre] == ["a", "b"]
    assert [e.tool_name for e in post] == ["a", "b"]
    assert all(e.succeeded for e in post)


def test_batch_path_defers_events_to_executor_when_bus_shared(mock_components):
    bus = AgentEventBus()
    pre = []
    bus.subscribe(ToolCallPreEvent, pre.append)

    class _SharedBusExecutor:
        # Quacks like an executor whose event_bus IS the agent's bus; emits
        # nothing itself so any Pre event seen here is the loop double-emitting.
        def __init__(self, bus):
            self.event_bus = bus

        async def aexecute(self, tool_name, tool_input):
            return "obs"

        async def aexecute_batch(self, calls):
            return [_result(c.tool_name) for c in calls]

    mock_components["tool_executor"] = _SharedBusExecutor(bus)
    agent = _build_agent(mock_components, events=bus)
    batch = ToolCallBatch(
        thought=Thought(text="t"),
        actions=(Action("a", "x"), Action("b", "y")),
    )
    mock_components["planner"].aplan = AsyncMock(
        side_effect=[batch, FinalAnswer(text="done")]
    )

    asyncio.run(agent.arun("go"))

    assert pre == [], "executor owns batch emission when the bus is shared"


def test_constructor_raises_on_mismatched_event_buses(mock_components):
    class _OtherBusExecutor:
        def __init__(self):
            self.event_bus = AgentEventBus()

        async def aexecute(self, tool_name, tool_input):
            return "obs"

        async def aexecute_batch(self, calls):
            return []

    from fairlib.core.errors import ConfigurationError

    mock_components["tool_executor"] = _OtherBusExecutor()
    with pytest.raises(ConfigurationError):
        _build_agent(mock_components, events=AgentEventBus())
    mock_components["llm"].bind_event_bus.assert_not_called()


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


def test_consecutive_error_guard_fires_when_all_calls_fail(mock_components):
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


def test_empty_batch_raises_planner_parse_error_at_construction():
    # Non-emptiness is enforced at the construction boundary (message.py), so
    # no producer - in-repo or custom - can hand the loop an empty batch.
    with pytest.raises(PlannerParseError):
        ToolCallBatch(thought=Thought(text="t"), actions=())


def test_consecutive_error_guard_trips_on_mixed_failure_batch(mock_components):
    # A persistently failing call must not be hidden by a trivial success in
    # the same turn: any failed call counts the turn as an error crossing.
    bus = AgentEventBus()
    guard_events = []
    bus.subscribe(LoopGuardTrippedEvent, guard_events.append)
    agent = _build_agent(
        mock_components, events=bus, consecutive_error_threshold=2, max_steps=6
    )
    counter = {"n": 0}

    async def _plan(*a, **k):
        counter["n"] += 1
        return ToolCallBatch(
            thought=Thought(text="t"),
            actions=(
                Action("real_work", f"x{counter['n']}"),
                Action("noop", f"y{counter['n']}"),
            ),
        )

    mock_components["planner"].aplan = AsyncMock(side_effect=_plan)
    mock_components["tool_executor"].aexecute_batch = AsyncMock(
        return_value=[_result("real_work", ok=False), _result("noop", ok=True)]
    )

    with pytest.raises(Exception):
        asyncio.run(agent.arun("go"))

    assert any(
        e.guard_type == GuardType.CONSECUTIVE_ERROR for e in guard_events
    ), "mixed-failure batches must trip the consecutive-error guard"


def test_batch_observation_carries_schema_hint_on_validation_error(mock_components):
    """The executor boundary renders the failure observation (hint included)
    via ToolInvocationError.render_observation; the agent stores the result's
    observation verbatim, so memory matches what any event carried."""
    from fairlib.core.errors import ToolInputValidationError

    agent = _build_agent(mock_components)
    err = ToolInputValidationError(
        "bad input",
        tool_name="strict_tool",
        schema_hint="field_a (str), field_b (int)",
    )
    failed = ToolCallResult(
        tool_name="strict_tool",
        observation=err.render_observation(),
        succeeded=False,
        side_effect=SideEffect.READ_ONLY,
        error=err,
    )
    batch = ToolCallBatch(
        thought=Thought(text="t"),
        actions=(Action("strict_tool", "x"), Action("other", "y")),
    )
    mock_components["planner"].aplan = AsyncMock(
        side_effect=[batch, FinalAnswer(text="done")]
    )
    mock_components["tool_executor"].aexecute_batch = AsyncMock(
        return_value=[failed, _result("other")]
    )

    asyncio.run(agent.arun("go"))

    contents = _added_contents(mock_components["memory"])
    assert any(
        "Expected input for 'strict_tool'" in c and "field_a" in c
        for c in contents
    ), f"schema hint missing from batch observation; got {contents}"


def test_single_and_batch_observation_share_format_via_planner(mock_components):
    agent = _build_agent(mock_components)
    mock_components["planner"].aplan = AsyncMock(
        side_effect=[
            (Thought(text="one"), Action("solo", "x")),
            ToolCallBatch(
                thought=Thought(text="two"),
                actions=(Action("a", "x"), Action("b", "y")),
            ),
            FinalAnswer(text="done"),
        ]
    )
    mock_components["tool_executor"].aexecute = AsyncMock(return_value="solo-obs")
    mock_components["tool_executor"].aexecute_batch = AsyncMock(
        return_value=[_result("a"), _result("b")]
    )

    asyncio.run(agent.arun("go"))

    observations = [
        c
        for c in _added_contents(mock_components["memory"])
        if c.startswith("Observation: [")
    ]
    # Both the single-call turn and the batch turn route through the same
    # planner-owned formatter, so one shape appears in history.
    assert observations == [
        "Observation: [solo] solo-obs",
        "Observation: [a] obs-a",
        "Observation: [b] obs-b",
    ]


def test_oversized_batch_takes_corrective_reprompt_path(mock_components):
    """The per-turn ceiling is enforced at the dispatch boundary for every
    ToolCallBatch producer: an oversized turn never dispatches, and takes
    the same corrective re-prompt path as unparseable planner text."""
    from fairlib.core.events import PlannerParseErrorEvent

    bus = AgentEventBus()
    parse_events = []
    bus.subscribe(PlannerParseErrorEvent, parse_events.append)
    agent = _build_agent(mock_components, events=bus, max_actions_per_turn=2)
    oversized = ToolCallBatch(
        thought=Thought(text="t"),
        actions=(Action("a", "1"), Action("b", "2"), Action("c", "3")),
    )
    mock_components["planner"].aplan = AsyncMock(
        side_effect=[oversized, FinalAnswer(text="done")]
    )
    mock_components["tool_executor"].aexecute_batch = AsyncMock()

    result = asyncio.run(agent.arun("go"))

    assert result == "done"
    mock_components["tool_executor"].aexecute_batch.assert_not_awaited()
    assert len(parse_events) == 1
    contents = _added_contents(mock_components["memory"])
    corrective = [c for c in contents if "could not be used" in c]
    assert corrective, "the corrective system message must be committed"
    # Self-correction requires the model to be TOLD the ceiling - the
    # corrective message must carry the parse error's own wording.
    assert "max_actions_per_turn=2" in corrective[0], corrective[0]


def test_malformed_plan_result_takes_corrective_reprompt_path(mock_components):
    """A plan_result that is neither FinalAnswer, tuple, nor ToolCallBatch is
    re-prompted like any parse failure, with the event emitted - it must not
    abort the run with an uncaught PlannerParseError."""
    from fairlib.core.events import PlannerParseErrorEvent

    bus = AgentEventBus()
    parse_events = []
    bus.subscribe(PlannerParseErrorEvent, parse_events.append)
    agent = _build_agent(mock_components, events=bus)
    mock_components["planner"].aplan = AsyncMock(
        side_effect=[
            Message(role="assistant", content="not a plan shape"),
            FinalAnswer(text="done"),
        ]
    )

    result = asyncio.run(agent.arun("go"))

    assert result == "done"
    assert len(parse_events) == 1


def test_short_batch_results_raise_configuration_error(mock_components):
    """An executor that breaks the 1:1 results contract fails the turn loudly
    instead of committing an unbalanced history."""
    from fairlib.core.errors import ConfigurationError

    agent = _build_agent(mock_components)
    batch = ToolCallBatch(
        thought=Thought(text="t"),
        actions=(Action("a", "x"), Action("b", "y")),
    )
    mock_components["planner"].aplan = AsyncMock(return_value=batch)
    mock_components["tool_executor"].aexecute_batch = AsyncMock(
        return_value=[_result("a")]
    )

    with pytest.raises(ConfigurationError):
        asyncio.run(agent.arun("go"))


def test_batch_dispatch_failure_still_pairs_every_pre_event(mock_components):
    """When the fallback pre events have fired and the executor then breaks
    the batch contract, every pre is closed with a failed post before the
    typed error propagates - the documented one-post-per-pre pairing holds
    even on a broken executor."""
    from fairlib.core.errors import ConfigurationError

    bus = AgentEventBus()
    pre, post = [], []
    bus.subscribe(ToolCallPreEvent, pre.append)
    bus.subscribe(ToolCallPostEvent, post.append)
    agent = _build_agent(mock_components, events=bus)
    batch = ToolCallBatch(
        thought=Thought(text="t"),
        actions=(Action("a", "x"), Action("b", "y"), Action("c", "z")),
    )
    mock_components["planner"].aplan = AsyncMock(return_value=batch)
    mock_components["tool_executor"].aexecute_batch = AsyncMock(
        return_value=[_result("a")]
    )

    with pytest.raises(ConfigurationError):
        asyncio.run(agent.arun("go"))

    assert len(pre) == 3
    assert len(post) == 3, "every pre event must be paired with a post"
    assert [e.step for e in post] == [0, 1, 2]
    assert all(not e.succeeded for e in post)
    assert all("Batch dispatch failed" in e.observation for e in post)


def test_batch_dispatch_untyped_raise_becomes_configuration_error(
    mock_components,
):
    """An executor whose aexecute_batch raises an untyped error crosses the
    fairlib boundary as a typed ConfigurationError, never a raw exception."""
    from fairlib.core.errors import ConfigurationError

    agent = _build_agent(mock_components)
    batch = ToolCallBatch(
        thought=Thought(text="t"),
        actions=(Action("a", "x"), Action("b", "y")),
    )
    mock_components["planner"].aplan = AsyncMock(return_value=batch)
    mock_components["tool_executor"].aexecute_batch = AsyncMock(
        side_effect=KeyError("untyped boom")
    )

    with pytest.raises(ConfigurationError) as excinfo:
        asyncio.run(agent.arun("go"))
    assert isinstance(excinfo.value.__cause__, KeyError)


def test_fallback_batch_events_use_batch_index_and_pre_fires_before_dispatch(
    mock_components,
):
    """The agent's fallback emission follows the documented event contract:
    step carries the call's index within the turn's batch (the same value the
    executor's own emission uses) and every pre event fires before dispatch."""
    bus = AgentEventBus()
    order = []
    bus.subscribe(
        ToolCallPreEvent, lambda e: order.append(("pre", e.step, e.tool_name))
    )
    bus.subscribe(
        ToolCallPostEvent, lambda e: order.append(("post", e.step, e.tool_name))
    )
    agent = _build_agent(mock_components, events=bus)
    batch = ToolCallBatch(
        thought=Thought(text="t"),
        actions=(Action("a", "x"), Action("b", "y")),
    )
    mock_components["planner"].aplan = AsyncMock(
        side_effect=[batch, FinalAnswer(text="done")]
    )

    async def _dispatch(actions):
        order.append(("dispatch", None, None))
        return [_result("a"), _result("b")]

    mock_components["tool_executor"].aexecute_batch = AsyncMock(
        side_effect=_dispatch
    )

    asyncio.run(agent.arun("go"))

    assert order == [
        ("pre", 0, "a"),
        ("pre", 1, "b"),
        ("dispatch", None, None),
        ("post", 0, "a"),
        ("post", 1, "b"),
    ], "pre must precede dispatch and step must be the batch index"


def test_batch_call_ids_reach_the_observation_formatter(mock_components):
    """Task 9.7: the call id a planner puts on an Action arrives at
    format_observation_for_memory via the ToolCallResult, per call."""
    agent = _build_agent(mock_components)
    batch = ToolCallBatch(
        thought=Thought(text="two keyed reads"),
        actions=(
            Action("read_a", "x", call_id="call_A"),
            Action("read_b", "y"),
        ),
    )
    mock_components["planner"].aplan = AsyncMock(
        side_effect=[batch, FinalAnswer(text="done")]
    )
    import dataclasses

    mock_components["tool_executor"].aexecute_batch = AsyncMock(
        return_value=[
            dataclasses.replace(_result("read_a"), call_id="call_A"),
            _result("read_b"),
        ]
    )
    mock_components["tool_executor"].aexecute = AsyncMock()

    assert asyncio.run(agent.arun("go")) == "done"

    calls = mock_components["planner"].format_observation_for_memory.call_args_list
    observation_calls = [c for c in calls if c.args and c.args[0] in ("read_a", "read_b")]
    assert observation_calls[0].kwargs.get("call_id") == "call_A"
    assert observation_calls[1].kwargs.get("call_id") is None


def test_single_action_call_id_reaches_the_observation_formatter(mock_components):
    """Task 9.7: the single-action (non-batch) dispatch prong threads the
    Action's call_id to format_observation_for_memory, same as the batch prong."""
    agent = _build_agent(mock_components)
    mock_components["planner"].aplan = AsyncMock(
        side_effect=[
            (Thought(text="one keyed tool"), Action("solo", "x", call_id="call_solo")),
            FinalAnswer(text="done"),
        ]
    )
    mock_components["tool_executor"].aexecute = AsyncMock(return_value="solo-obs")
    mock_components["tool_executor"].aexecute_batch = AsyncMock()

    assert asyncio.run(agent.arun("go")) == "done"

    calls = mock_components["planner"].format_observation_for_memory.call_args_list
    solo = [c for c in calls if c.args and c.args[0] == "solo"]
    assert solo and solo[0].kwargs.get("call_id") == "call_solo"
