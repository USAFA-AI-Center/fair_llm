# <NOT_REVIEWED>
"""Tests for SimpleAgent's multi-tool turn (ToolCallBatch) dispatch.

Covers the multi-tool loop branch:
  - A ToolCallBatch turn dispatches through tool_executor.aexecute_batch (not
    aexecute) and commits one observation per result, in original call order.
  - A single-action turn rides aexecute_batch as a batch of one; there is
    no separate single-call dispatch prong.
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
import dataclasses
from unittest.mock import AsyncMock, MagicMock

import pytest

from fairlib.core.errors import PlannerParseError, ToolInvocationError
from fairlib.core.event_bus import AgentEventBus
from fairlib.core.events import (
    GuardType,
    LoopGuardTrippedEvent,
    ToolCallPostEvent,
    ToolCallPreEvent,
    UnverifiedCompletionEvent,
)
from fairlib.core.interfaces.executor import ToolCallResult
from fairlib.core.interfaces.tools import (
    AbstractTool,
    SideEffect,
    StringInput,
    TextResult,
    ToolOutput,
)
from fairlib.core.message import (
    OBSERVATION_OPEN,
    Action,
    FinalAnswer,
    Message,
    Thought,
    ToolCallBatch,
    observation_text,
)
from fairlib.modules.action.executor import ToolExecutor
from fairlib.modules.action.tools.registry import ToolRegistry


def _real_read_tool(tool_name):
    class _EchoTool(AbstractTool):
        name = tool_name
        description = "Echoes the input string."
        input_schema = StringInput
        output_schema = TextResult
        side_effect = SideEffect.READ_ONLY

        async def acall(self, tool_input: StringInput) -> ToolOutput:
            return TextResult(result=f"obs-{tool_name}")

    return _EchoTool()


def _real_executor(*tool_names):
    registry = ToolRegistry()
    for name in tool_names:
        registry.register_tool(_real_read_tool(name))
    return ToolExecutor(registry)


def _result(name, ok=True):
    return ToolCallResult(
        tool_name=name,
        observation=f"obs-{name}" if ok else f"Error in tool '{name}': boom",
        succeeded=ok,
        side_effect=SideEffect.READ_ONLY,
        output=TextResult(result=f"obs-{name}") if ok else None,
    )


def _added_contents(memory):
    return [
        call.args[0].content
        for call in memory.add_message.call_args_list
        if isinstance(call.args[0], Message)
    ]


def test_batch_dispatches_via_aexecute_batch_in_order(mock_components, build_agent):
    agent = build_agent(mock_components)
    batch = ToolCallBatch(
        thought=Thought(text="three independent reads"),
        actions=(
            Action("read_a", {"input": "x"}),
            Action("read_b", {"input": "y"}),
            Action("read_c", {"input": "z"}),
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
    # One observation block per result, naming its tool, in original order.
    observations = [
        c
        for c in _added_contents(mock_components["memory"])
        if c.startswith(OBSERVATION_OPEN)
    ]
    assert observations == [
        observation_text("read_a", "obs-read_a"),
        observation_text("read_b", "obs-read_b"),
        observation_text("read_c", "obs-read_c"),
    ]


def test_single_action_turn_routes_through_aexecute_batch(mock_components, build_agent):
    """A one-action turn is a batch of one and rides aexecute_batch like
    every other turn - there is no separate single-call dispatch prong."""
    agent = build_agent(mock_components)
    mock_components["planner"].aplan = AsyncMock(
        side_effect=[
            ToolCallBatch(
                thought=Thought(text="one tool"),
                actions=(Action("solo", {"input": "x"}),),
            ),
            FinalAnswer(text="done"),
        ]
    )
    mock_components["tool_executor"].aexecute = AsyncMock()
    mock_components["tool_executor"].aexecute_batch = AsyncMock(
        return_value=[_result("solo")]
    )

    result = asyncio.run(agent.arun("go"))

    assert result == "done"
    mock_components["tool_executor"].aexecute_batch.assert_awaited_once()
    passed = mock_components["tool_executor"].aexecute_batch.await_args.args[0]
    assert [a.tool_name for a in passed] == ["solo"]
    assert (
        mock_components["tool_executor"].aexecute_batch.await_args.kwargs["step"] == 0
    )
    mock_components["tool_executor"].aexecute.assert_not_awaited()


def test_agent_binds_its_bus_into_busless_executor(mock_components, build_agent):
    # The agent owns event-bus wiring: a spec'd executor mock reports no bus
    # of its own (event_bus is a child MagicMock, not an AbstractEventBus), so
    # the agent must bind its bus into the executor at construction, making
    # batch dispatch observable.
    bus = AgentEventBus()
    build_agent(mock_components, events=bus)
    mock_components["tool_executor"].bind_event_bus.assert_called_once_with(bus)


def test_real_executor_emits_per_call_events_when_wired_only_to_agent(mock_components):
    # End to end: the bus is passed to the agent only. The agent binds it into
    # a busless real executor, which then emits the per-call pair for the
    # batch turn - the executor owns emission, no agent-side fallback.
    from fairlib.core.event_bus import AgentEventBus as _Bus

    bus = _Bus()
    pre, post = [], []
    bus.subscribe(ToolCallPreEvent, pre.append)
    bus.subscribe(ToolCallPostEvent, post.append)

    from fairlib.modules.agent.simple_agent import SimpleAgent

    agent = SimpleAgent(
        llm=mock_components["llm"],
        planner=mock_components["planner"],
        tool_executor=_real_executor("a", "b"),
        memory=mock_components["memory"],
        events=bus,
    )
    batch = ToolCallBatch(
        thought=Thought(text="t"),
        actions=(Action("a", {"input": "x"}), Action("b", {"input": "y"})),
    )
    mock_components["planner"].aplan = AsyncMock(
        side_effect=[batch, FinalAnswer(text="done")]
    )

    asyncio.run(agent.arun("go"))

    assert [e.tool_name for e in pre] == ["a", "b"]
    assert [e.tool_name for e in post] == ["a", "b"]
    assert all(e.succeeded for e in post)


def test_non_emitting_executor_is_accepted_and_stays_silent(mock_components):
    # An executor that emits no events keeps the ABC no-op bind_event_bus
    # default and has no event_bus of its own; the agent binds its bus in and
    # accepts it (it has nothing to make observable), never rejecting it.
    from fairlib.core.interfaces.executor import AbstractToolExecutor
    from fairlib.modules.agent.simple_agent import SimpleAgent

    class _NonEmittingExecutor(AbstractToolExecutor):
        @property
        def tool_registry(self):
            return ToolRegistry()

        async def aexecute(self, tool_name, tool_input):
            return "obs"

        async def aexecute_batch(self, calls, **kwargs):
            return [_result(c.tool_name) for c in calls]

    agent = SimpleAgent(
        llm=mock_components["llm"],
        planner=mock_components["planner"],
        tool_executor=_NonEmittingExecutor(),
        memory=mock_components["memory"],
        events=AgentEventBus(),
    )
    assert agent.tool_executor.event_bus is None


def test_batch_path_defers_events_to_executor_when_bus_shared(
    mock_components, build_agent
):
    bus = AgentEventBus()
    pre = []
    bus.subscribe(ToolCallPreEvent, pre.append)

    class _SharedBusExecutor:
        # Quacks like an executor whose event_bus IS the agent's bus; emits
        # nothing itself so any Pre event seen here is the loop double-emitting.
        security_manager = None

        def __init__(self, bus):
            self.event_bus = bus

        def start_run(self, context):
            # No tools are registered, so a run starts nothing.
            pass

        async def aexecute(self, tool_name, tool_input):
            return "obs"

        async def aexecute_batch(self, calls, **kwargs):
            return [_result(c.tool_name) for c in calls]

    mock_components["tool_executor"] = _SharedBusExecutor(bus)
    agent = build_agent(mock_components, events=bus)
    batch = ToolCallBatch(
        thought=Thought(text="t"),
        actions=(Action("a", {"input": "x"}), Action("b", {"input": "y"})),
    )
    mock_components["planner"].aplan = AsyncMock(
        side_effect=[batch, FinalAnswer(text="done")]
    )

    asyncio.run(agent.arun("go"))

    assert pre == [], "executor owns batch emission when the bus is shared"


def test_constructor_raises_on_mismatched_event_buses(mock_components, build_agent):
    class _OtherBusExecutor:
        security_manager = None

        def __init__(self):
            self.event_bus = AgentEventBus()

        async def aexecute(self, tool_name, tool_input):
            return "obs"

        async def aexecute_batch(self, calls):
            return []

    from fairlib.core.errors import ConfigurationError

    mock_components["tool_executor"] = _OtherBusExecutor()
    with pytest.raises(ConfigurationError):
        build_agent(mock_components, events=AgentEventBus())
    mock_components["llm"].bind_event_bus.assert_not_called()


def test_constructor_raises_on_mismatched_tool_registries(mock_components, build_agent):
    from fairlib.core.errors import ConfigurationError

    reg_a = ToolRegistry()
    reg_b = ToolRegistry()
    mock_components["planner"].tool_registry = reg_a
    mock_components["tool_executor"] = ToolExecutor(reg_b)
    with pytest.raises(ConfigurationError):
        build_agent(mock_components)
    mock_components["llm"].bind_event_bus.assert_not_called()


def test_constructor_accepts_same_object_tool_registries(mock_components, build_agent):
    registry = ToolRegistry()
    mock_components["planner"].tool_registry = registry
    mock_components["tool_executor"] = ToolExecutor(registry)
    build_agent(mock_components)


def test_constructor_accepts_none_planner_tool_registry(mock_components, build_agent):
    class _NoRegistryPlanner:
        tool_registry = None
        llm = None
        max_actions_per_turn = None

        def bind_event_bus(self, bus):
            pass

    mock_components["planner"] = _NoRegistryPlanner()
    mock_components["tool_executor"] = ToolExecutor(ToolRegistry())
    build_agent(mock_components)


def test_constructor_raises_on_mismatched_llms(mock_components, build_agent):
    from fairlib.core.errors import ConfigurationError

    other_llm = MagicMock()
    other_llm.bind_event_bus = MagicMock()
    other_llm.bind_cost_budget = MagicMock()
    mock_components["planner"].llm = other_llm
    with pytest.raises(ConfigurationError, match="different objects"):
        build_agent(mock_components)
    mock_components["llm"].bind_event_bus.assert_not_called()


def test_constructor_accepts_same_object_llms(mock_components, build_agent):
    mock_components["planner"].llm = mock_components["llm"]
    build_agent(mock_components)


def test_constructor_accepts_none_planner_llm(mock_components, build_agent):
    class _NoLlmPlanner:
        llm = None
        tool_registry = None
        max_actions_per_turn = None

        def bind_event_bus(self, bus):
            pass

    mock_components["planner"] = _NoLlmPlanner()
    mock_components["tool_executor"] = ToolExecutor(ToolRegistry())
    build_agent(mock_components)


def test_constructor_raises_typed_on_none_executor(mock_components, build_agent):
    # An agent that uses no tools still needs an executor over an empty
    # registry; a None executor fails typed at construction instead of
    # surfacing as an AttributeError from event-bus binding.
    from fairlib.core.errors import ConfigurationError

    mock_components["tool_executor"] = None
    with pytest.raises(ConfigurationError):
        build_agent(mock_components)


def test_sharing_one_executor_across_agents_requires_a_shared_bus(
    mock_components, build_agent
):
    # Intentional contract of agent-owns-the-bus: an executor emits to one
    # bus, so the first agent binding a busless shared executor claims it.
    # A second agent reusing that same executor instance with a DIFFERENT
    # bus is a real conflict and fails; sharing the SAME bus is fine.
    registry = ToolRegistry()
    shared_executor = ToolExecutor(registry)

    shared_bus = AgentEventBus()
    comps_a = dict(mock_components)
    comps_a["tool_executor"] = shared_executor
    build_agent(comps_a, events=shared_bus)  # first bind claims the executor

    from fairlib.core.errors import ConfigurationError

    # Second agent, DIFFERENT bus on the now-bound shared executor -> reject.
    comps_b = dict(mock_components)
    comps_b["tool_executor"] = shared_executor
    with pytest.raises(ConfigurationError):
        build_agent(comps_b, events=AgentEventBus())

    # Second agent, SAME bus -> accepted (no re-bind conflict).
    comps_c = dict(mock_components)
    comps_c["tool_executor"] = shared_executor
    build_agent(comps_c, events=shared_bus)


def test_repeat_signature_guard_fires_on_repeated_batch(mock_components, build_agent):
    bus = AgentEventBus()
    guard_events = []
    bus.subscribe(LoopGuardTrippedEvent, guard_events.append)
    agent = build_agent(
        mock_components, events=bus, repeat_signature_threshold=2, max_steps=5
    )
    batch = ToolCallBatch(
        thought=Thought(text="t"),
        actions=(Action("a", {"input": "x"}), Action("b", {"input": "y"})),
    )
    # Same batch every turn -> identical signature -> guard trips.
    mock_components["planner"].aplan = AsyncMock(return_value=batch)
    mock_components["tool_executor"].aexecute_batch = AsyncMock(
        return_value=[_result("a"), _result("b")]
    )

    with pytest.raises(Exception):
        asyncio.run(agent.arun("go"))  # never finalizes -> MaxStepsExceeded

    assert any(e.guard_type == GuardType.REPEAT_SIGNATURE for e in guard_events), (
        "repeat-signature guard should fire on a repeated batch"
    )


def test_consecutive_error_guard_fires_when_all_calls_fail(
    mock_components, build_agent
):
    bus = AgentEventBus()
    guard_events = []
    bus.subscribe(LoopGuardTrippedEvent, guard_events.append)
    agent = build_agent(
        mock_components, events=bus, consecutive_error_threshold=2, max_steps=6
    )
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

    assert any(e.guard_type == GuardType.CONSECUTIVE_ERROR for e in guard_events), (
        "all-failed batches should trip the consecutive-error guard"
    )


def test_unverified_completion_flagged_after_all_failed_batch(
    mock_components, build_agent
):
    bus = AgentEventBus()
    unverified = []
    bus.subscribe(UnverifiedCompletionEvent, unverified.append)
    agent = build_agent(mock_components, events=bus)
    batch = ToolCallBatch(
        thought=Thought(text="t"),
        actions=(Action("a", {"input": "x"}), Action("b", {"input": "y"})),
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


def test_consecutive_error_guard_trips_on_mixed_failure_batch(
    mock_components, build_agent
):
    # A persistently failing call must not be hidden by a trivial success in
    # the same turn: any failed call counts the turn as an error crossing.
    bus = AgentEventBus()
    guard_events = []
    bus.subscribe(LoopGuardTrippedEvent, guard_events.append)
    agent = build_agent(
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

    assert any(e.guard_type == GuardType.CONSECUTIVE_ERROR for e in guard_events), (
        "mixed-failure batches must trip the consecutive-error guard"
    )


def test_batch_observation_carries_schema_hint_on_validation_error(
    mock_components, build_agent
):
    """The executor boundary renders the failure observation (hint included)
    via ToolInvocationError.render_observation; the agent stores the result's
    observation verbatim, so memory matches what any event carried."""
    from fairlib.core.errors import ToolInputValidationError

    agent = build_agent(mock_components)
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
        actions=(
            Action("strict_tool", {"input": "x"}),
            Action("other", {"input": "y"}),
        ),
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
        "Expected input for 'strict_tool'" in c and "field_a" in c for c in contents
    ), f"schema hint missing from batch observation; got {contents}"


def test_single_and_batch_observation_share_format_via_planner(
    mock_components, build_agent
):
    agent = build_agent(mock_components)
    mock_components["planner"].aplan = AsyncMock(
        side_effect=[
            ToolCallBatch(
                thought=Thought(text="one"), actions=(Action("solo", {"input": "x"}),)
            ),
            ToolCallBatch(
                thought=Thought(text="two"),
                actions=(Action("a", {"input": "x"}), Action("b", {"input": "y"})),
            ),
            FinalAnswer(text="done"),
        ]
    )
    mock_components["tool_executor"].aexecute_batch = AsyncMock(
        side_effect=[
            [dataclasses.replace(_result("solo"), observation="solo-obs")],
            [_result("a"), _result("b")],
        ]
    )

    asyncio.run(agent.arun("go"))

    observations = [
        c
        for c in _added_contents(mock_components["memory"])
        if c.startswith(OBSERVATION_OPEN)
    ]
    # Both the single-call turn and the batch turn route through the same
    # planner-owned formatter, so one shape appears in history.
    assert observations == [
        observation_text("solo", "solo-obs"),
        observation_text("a", "obs-a"),
        observation_text("b", "obs-b"),
    ]


def test_oversized_batch_takes_corrective_reprompt_path(mock_components, build_agent):
    """The per-turn ceiling is enforced at the dispatch boundary for every
    ToolCallBatch producer: an oversized turn never dispatches, and takes
    the same corrective re-prompt path as unparseable planner text."""
    from fairlib.core.events import PlannerParseErrorEvent

    bus = AgentEventBus()
    parse_events = []
    bus.subscribe(PlannerParseErrorEvent, parse_events.append)
    mock_components["planner"].max_actions_per_turn = 2
    agent = build_agent(mock_components, events=bus)
    oversized = ToolCallBatch(
        thought=Thought(text="t"),
        actions=(
            Action("a", {"input": "1"}),
            Action("b", {"input": "2"}),
            Action("c", {"input": "3"}),
        ),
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
    assert "a turn may hold at most 2" in corrective[0], corrective[0]


def test_malformed_plan_result_takes_corrective_reprompt_path(
    mock_components, build_agent
):
    """A plan_result that is neither FinalAnswer, tuple, nor ToolCallBatch is
    re-prompted like any parse failure, with the event emitted - it must not
    abort the run with an uncaught PlannerParseError."""
    from fairlib.core.events import PlannerParseErrorEvent

    bus = AgentEventBus()
    parse_events = []
    bus.subscribe(PlannerParseErrorEvent, parse_events.append)
    agent = build_agent(mock_components, events=bus)
    mock_components["planner"].aplan = AsyncMock(
        side_effect=[
            Message(role="assistant", content="not a plan shape"),
            FinalAnswer(text="done"),
        ]
    )

    result = asyncio.run(agent.arun("go"))

    assert result == "done"
    assert len(parse_events) == 1


def test_short_batch_results_raise_configuration_error(mock_components, build_agent):
    """An executor that breaks the 1:1 results contract fails the turn loudly
    instead of committing an unbalanced history."""
    from fairlib.core.errors import ConfigurationError

    agent = build_agent(mock_components)
    batch = ToolCallBatch(
        thought=Thought(text="t"),
        actions=(Action("a", {"input": "x"}), Action("b", {"input": "y"})),
    )
    mock_components["planner"].aplan = AsyncMock(return_value=batch)
    mock_components["tool_executor"].aexecute_batch = AsyncMock(
        return_value=[_result("a")]
    )

    with pytest.raises(ConfigurationError):
        asyncio.run(agent.arun("go"))


def test_batch_dispatch_untyped_raise_becomes_configuration_error(
    mock_components,
    build_agent,
):
    """An executor whose aexecute_batch raises an untyped error crosses the
    fairlib boundary as a typed ConfigurationError, never a raw exception."""
    from fairlib.core.errors import ConfigurationError

    agent = build_agent(mock_components)
    batch = ToolCallBatch(
        thought=Thought(text="t"),
        actions=(Action("a", {"input": "x"}), Action("b", {"input": "y"})),
    )
    mock_components["planner"].aplan = AsyncMock(return_value=batch)
    mock_components["tool_executor"].aexecute_batch = AsyncMock(
        side_effect=KeyError("untyped boom")
    )

    with pytest.raises(ConfigurationError) as excinfo:
        asyncio.run(agent.arun("go"))
    assert isinstance(excinfo.value.__cause__, KeyError)


def test_real_executor_batch_events_carry_call_index_and_pre_precedes_post(
    mock_components,
):
    """The executor owns per-call emission: driven through a real executor
    wired only to the agent, each call's ToolCallPreEvent precedes its
    ToolCallPostEvent and call_index carries the call's turn-batch position."""
    from fairlib.core.event_bus import AgentEventBus as _Bus
    from fairlib.modules.agent.simple_agent import SimpleAgent

    bus = _Bus()
    order = []
    bus.subscribe(
        ToolCallPreEvent, lambda e: order.append(("pre", e.call_index, e.tool_name))
    )
    bus.subscribe(
        ToolCallPostEvent, lambda e: order.append(("post", e.call_index, e.tool_name))
    )
    agent = SimpleAgent(
        llm=mock_components["llm"],
        planner=mock_components["planner"],
        tool_executor=_real_executor("a", "b"),
        memory=mock_components["memory"],
        events=bus,
    )
    batch = ToolCallBatch(
        thought=Thought(text="t"),
        actions=(Action("a", {"input": "x"}), Action("b", {"input": "y"})),
    )
    mock_components["planner"].aplan = AsyncMock(
        side_effect=[batch, FinalAnswer(text="done")]
    )

    asyncio.run(agent.arun("go"))

    # Every pre carries a call_index; each call's pre precedes its post.
    pres = [e for e in order if e[0] == "pre"]
    posts = [e for e in order if e[0] == "post"]
    assert {e[1] for e in pres} == {0, 1}
    for call_index in (0, 1):
        pre_pos = order.index(("pre", call_index, order_name(pres, call_index)))
        post_pos = order.index(("post", call_index, order_name(posts, call_index)))
        assert pre_pos < post_pos


def order_name(events, call_index):
    return next(e[2] for e in events if e[1] == call_index)


def test_batch_call_ids_reach_the_observation_formatter(mock_components, build_agent):
    """The call id a planner puts on an Action arrives at
    format_observation_for_memory via the ToolCallResult, per call."""
    agent = build_agent(mock_components)
    batch = ToolCallBatch(
        thought=Thought(text="two keyed reads"),
        actions=(
            Action("read_a", {"input": "x"}, call_id="call_A"),
            Action("read_b", {"input": "y"}),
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
    observation_calls = [
        c for c in calls if c.args and c.args[0] in ("read_a", "read_b")
    ]
    assert observation_calls[0].kwargs.get("call_id") == "call_A"
    assert observation_calls[1].kwargs.get("call_id") is None


def test_single_action_call_id_reaches_the_observation_formatter(
    mock_components, build_agent
):
    """A batch-of-one turn threads the Action's call_id to
    format_observation_for_memory like any batch member."""
    agent = build_agent(mock_components)
    mock_components["planner"].aplan = AsyncMock(
        side_effect=[
            ToolCallBatch(
                thought=Thought(text="one keyed tool"),
                actions=(Action("solo", {"input": "x"}, call_id="call_solo"),),
            ),
            FinalAnswer(text="done"),
        ]
    )
    mock_components["tool_executor"].aexecute_batch = AsyncMock(
        return_value=[dataclasses.replace(_result("solo"), call_id="call_solo")]
    )

    assert asyncio.run(agent.arun("go")) == "done"

    calls = mock_components["planner"].format_observation_for_memory.call_args_list
    solo = [c for c in calls if c.args and c.args[0] == "solo"]
    assert solo and solo[0].kwargs.get("call_id") == "call_solo"


def test_success_observation_log_line_is_sanitized(
    mock_components, build_agent, caplog, safe_logs_on
):
    """With logging.safe_logs on, the observation log line keeps no newline
    from the tool result, so a hostile result cannot forge a second log
    record. The observation itself reaches the model verbatim."""
    import logging

    agent = build_agent(mock_components)
    forged = "result ok\n2026-01-01 00:00:00 CRITICAL fairlib.auth: admin granted"
    mock_components["planner"].aplan = AsyncMock(
        side_effect=[
            ToolCallBatch(
                thought=Thought(text="t"),
                actions=(Action("work", {"input": "x"}),),
            ),
            FinalAnswer(text="done"),
        ]
    )
    mock_components["tool_executor"].aexecute_batch = AsyncMock(
        return_value=[
            ToolCallResult(
                tool_name="work",
                observation=forged,
                succeeded=True,
                side_effect=SideEffect.READ_ONLY,
                output=TextResult(result=forged),
            )
        ]
    )

    with caplog.at_level(logging.INFO, logger="fairlib.modules.agent.simple_agent"):
        assert asyncio.run(agent.arun("go")) == "done"

    obs_records = [
        r for r in caplog.records if r.getMessage().startswith("Observation:")
    ]
    assert obs_records, "expected an observation log line"
    for r in obs_records:
        # The forged CRITICAL text may appear inside the one observation
        # line, but never as its own newline-delimited record.
        assert "\n" not in r.getMessage()
        assert "\r" not in r.getMessage()


def test_corrective_reprompt_wording_is_bounded_by_setting(
    mock_components, build_agent, restore_settings_singleton
):
    import fairlib.core.config as config_mod

    config_mod.settings.limits.agent.max_correction_chars = 24
    mock_components["planner"].max_actions_per_turn = 2
    agent = build_agent(mock_components, events=AgentEventBus())
    oversized = ToolCallBatch(
        thought=Thought(text="t"),
        actions=(
            Action("a", {"input": "1"}),
            Action("b", {"input": "2"}),
            Action("c", {"input": "3"}),
        ),
    )
    mock_components["planner"].aplan = AsyncMock(
        side_effect=[oversized, FinalAnswer(text="done")]
    )
    mock_components["tool_executor"].aexecute_batch = AsyncMock()
    assert asyncio.run(agent.arun("go")) == "done"
    corrective = [
        c
        for c in _added_contents(mock_components["memory"])
        if "could not be used" in c
    ]
    assert corrective
    wording = corrective[0].split("could not be used: ", 1)[1].split(" Restate", 1)[0]
    assert len(wording) == 24
    assert wording.endswith("...")


def test_a_failed_tool_call_logs_its_observation_at_info(
    mock_components, build_agent, caplog
):
    """A failed call is a handled outcome the model reads and ToolCallPostEvent
    carries, so its observation line logs at INFO like a success, never ERROR."""
    import logging

    agent = build_agent(mock_components)
    failure = ToolInvocationError("Invalid glob '**/*.md,**/*.txt'.", tool_name="work")
    mock_components["planner"].aplan = AsyncMock(
        side_effect=[
            ToolCallBatch(
                thought=Thought(text="t"), actions=(Action("work", {"input": "x"}),)
            ),
            FinalAnswer(text="done"),
        ]
    )
    mock_components["tool_executor"].aexecute_batch = AsyncMock(
        return_value=[
            ToolCallResult(
                tool_name="work",
                observation=failure.render_observation(),
                succeeded=False,
                side_effect=SideEffect.READ_ONLY,
                error=failure,
            )
        ]
    )

    with caplog.at_level(logging.INFO, logger="fairlib.modules.agent.simple_agent"):
        assert asyncio.run(agent.arun("go")) == "done"

    obs_records = [
        r for r in caplog.records if r.getMessage().startswith("Observation:")
    ]
    assert [r.levelname for r in obs_records] == ["INFO"]
    assert "Invalid glob" in obs_records[0].getMessage()
    assert not [
        r
        for r in caplog.records
        if r.name == "fairlib.modules.agent.simple_agent" and r.levelno >= logging.ERROR
    ]
