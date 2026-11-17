# tests/modules/agent/test_simple_agent_multitool.py
"""Tests for SimpleAgent's multi-tool turn (ToolCallBatch) dispatch.

Covers the multi-tool loop branch:
  - A ToolCallBatch turn dispatches through the executor's aexecute_batch and
    commits one observation per result, in original call order.
  - A single-action turn rides aexecute_batch as a batch of one; there is
    no separate single-call dispatch prong.
  - Batch-path tool events: the agent binds its bus into a busless executor,
    and the executor owns per-call emission, so batch turns are never silent
    and never doubled.
  - Mismatched agent/executor buses are rejected at construction.
  - A batch whose calls all fail, followed by a FinalAnswer, flags an
    unverified completion.
  - An empty ToolCallBatch raises PlannerParseError at construction.
"""

import asyncio
from unittest.mock import AsyncMock

import pytest
from pydantic import BaseModel

from fairlib.conformance.partners import ScriptedAdapter
from fairlib.core.chat_model import ChatModel
from fairlib.core.errors import PlannerParseError, ToolInvocationError
from fairlib.core.event_bus import AgentEventBus
from fairlib.core.events import (
    ToolBatchScheduledEvent,
    ToolCallPostEvent,
    ToolCallPreEvent,
    UnverifiedCompletionEvent,
)
from fairlib.core.message import (
    Action,
    FinalAnswer,
    Message,
    Thought,
    ToolCallBatch,
    observation_text,
)
from fairlib.core.session_log import TranscriptView
from fairlib.core.tool_executor import ToolExecutor
from fairlib.core.tool_registry import ToolRegistry
from tests.core.settable_planner import SettablePlanner
from tests.modules.agent.conftest import observations, plan, recording_bus
from tests.scripted_tool import ScriptedTool


def _obs_tools(*names):
    return [ScriptedTool(name, f"obs-{name}") for name in names]


def _added_contents(components):
    view = TranscriptView(components["session_log"], components["planner"])
    return [message.text for message in view.messages]


def _turn(*names):
    return ToolCallBatch(
        thought=Thought(text="t"),
        actions=tuple(Action(name, {"input": name}) for name in names),
    )


def test_batch_dispatches_via_aexecute_batch_in_order(agent_components, build_agent):
    bus, pre = recording_bus(ToolCallPreEvent)
    tools = _obs_tools("read_a", "read_b", "read_c")
    agent = build_agent(agent_components, tools=tools, events=bus)
    plan(agent_components, _turn("read_a", "read_b", "read_c"))

    result = asyncio.run(agent.arun("go"))

    assert result == "done"
    # Dispatched as one batch, each call at its position in the turn.
    assert sorted((e.call_index, e.tool_name) for e in pre) == [
        (0, "read_a"),
        (1, "read_b"),
        (2, "read_c"),
    ]
    assert [len(tool.inputs) for tool in tools] == [1, 1, 1]
    # One observation block per result, naming its tool, in original order.
    assert observations(agent_components) == [
        observation_text("read_a", "obs-read_a"),
        observation_text("read_b", "obs-read_b"),
        observation_text("read_c", "obs-read_c"),
    ]


def test_single_action_turn_routes_through_aexecute_batch(
    agent_components, build_agent
):
    """A one-action turn is a batch of one and rides aexecute_batch like
    every other turn - there is no separate single-call dispatch prong."""
    bus, seen = recording_bus(ToolBatchScheduledEvent, ToolCallPreEvent)
    agent = build_agent(agent_components, tools=_obs_tools("solo"), events=bus)
    plan(agent_components, _turn("solo"))

    result = asyncio.run(agent.arun("go"))

    assert result == "done"
    scheduled, pre = seen
    assert isinstance(scheduled, ToolBatchScheduledEvent)
    assert scheduled.batch_size == 1
    assert isinstance(pre, ToolCallPreEvent)
    assert (pre.tool_name, pre.step) == ("solo", 0)


def test_real_executor_emits_per_call_events_when_wired_only_to_agent(
    agent_components, build_agent
):
    # End to end: the bus is passed to the agent only. The agent binds it into
    # a busless real executor, which then emits the per-call pair for the
    # batch turn - the executor owns emission, no agent-side fallback.
    bus, seen = recording_bus(ToolCallPreEvent, ToolCallPostEvent)
    agent = build_agent(agent_components, tools=_obs_tools("a", "b"), events=bus)
    plan(agent_components, _turn("a", "b"))

    asyncio.run(agent.arun("go"))

    pre = [e for e in seen if isinstance(e, ToolCallPreEvent)]
    post = [e for e in seen if isinstance(e, ToolCallPostEvent)]
    assert sorted(e.tool_name for e in pre) == ["a", "b"]
    assert sorted(e.tool_name for e in post) == ["a", "b"]
    assert all(e.succeeded for e in post)


def test_batch_path_defers_events_to_executor_when_bus_shared(
    agent_components, build_agent
):
    """An executor built on the agent's bus emits each call's pre event once;
    the loop adds none of its own."""
    bus, pre = recording_bus(ToolCallPreEvent)
    agent_components["tool_executor"] = ToolExecutor(
        agent_components["tool_registry"], events=bus
    )
    agent = build_agent(agent_components, tools=_obs_tools("a", "b"), events=bus)
    plan(agent_components, _turn("a", "b"))

    asyncio.run(agent.arun("go"))

    assert sorted(e.tool_name for e in pre) == ["a", "b"]


def test_constructor_raises_on_mismatched_event_buses(agent_components, build_agent):
    from fairlib.core.errors import ConfigurationError

    agent_components["tool_executor"] = ToolExecutor(
        ToolRegistry(), events=AgentEventBus()
    )
    with pytest.raises(ConfigurationError):
        build_agent(agent_components, events=AgentEventBus())


def test_constructor_raises_on_mismatched_tool_registries(
    agent_components, build_agent
):
    from fairlib.core.errors import ConfigurationError

    reg_a = ToolRegistry()
    reg_b = ToolRegistry()
    agent_components["planner"].tool_registry = reg_a
    agent_components["tool_executor"] = ToolExecutor(reg_b)
    with pytest.raises(ConfigurationError):
        build_agent(agent_components)


def test_constructor_accepts_same_object_tool_registries(agent_components, build_agent):
    registry = ToolRegistry()
    agent_components["planner"].tool_registry = registry
    agent_components["tool_executor"] = ToolExecutor(registry)
    build_agent(agent_components)


def test_constructor_accepts_none_planner_tool_registry(agent_components, build_agent):
    agent_components["planner"] = SettablePlanner(
        tool_registry=None, llm=None, max_actions_per_turn=None
    )
    agent_components["tool_executor"] = ToolExecutor(ToolRegistry())
    build_agent(agent_components)


def test_constructor_raises_on_mismatched_llms(agent_components, build_agent):
    from fairlib.core.errors import ConfigurationError

    agent_components["planner"].llm = ChatModel(ScriptedAdapter([]))
    with pytest.raises(ConfigurationError, match="different objects"):
        build_agent(agent_components)


def test_constructor_accepts_same_object_llms(agent_components, build_agent):
    agent_components["planner"].llm = agent_components["llm"]
    build_agent(agent_components)


def test_constructor_accepts_none_planner_llm(agent_components, build_agent):
    agent_components["planner"] = SettablePlanner(
        llm=None, tool_registry=None, max_actions_per_turn=None
    )
    agent_components["tool_executor"] = ToolExecutor(ToolRegistry())
    build_agent(agent_components)


def test_sharing_one_executor_across_agents_requires_a_shared_bus(
    agent_components, build_agent
):
    # Intentional contract of agent-owns-the-bus: an executor emits to one
    # bus, so the first agent binding a busless shared executor claims it.
    # A second agent reusing that same executor instance with a DIFFERENT
    # bus is a real conflict and fails; sharing the SAME bus is fine.
    registry = ToolRegistry()
    shared_executor = ToolExecutor(registry)

    shared_bus = AgentEventBus()
    comps_a = dict(agent_components)
    comps_a["tool_executor"] = shared_executor
    build_agent(comps_a, events=shared_bus)  # first bind claims the executor

    from fairlib.core.errors import ConfigurationError

    # Second agent, DIFFERENT bus on the now-bound shared executor -> reject.
    comps_b = dict(agent_components)
    comps_b["tool_executor"] = shared_executor
    with pytest.raises(ConfigurationError):
        build_agent(comps_b, events=AgentEventBus())

    # Second agent, SAME bus -> accepted (no re-bind conflict).
    comps_c = dict(agent_components)
    comps_c["tool_executor"] = shared_executor
    build_agent(comps_c, events=shared_bus)


def test_unverified_completion_flagged_after_all_failed_batch(
    agent_components, build_agent
):
    bus, unverified = recording_bus(UnverifiedCompletionEvent)
    tools = [
        ScriptedTool(name, ToolInvocationError("boom", tool_name=name))
        for name in ("a", "b")
    ]
    agent = build_agent(agent_components, tools=tools, events=bus)
    agent_components["planner"].aplan = AsyncMock(
        side_effect=[
            _turn("a", "b"),
            FinalAnswer(text="answer with no successful tool"),
        ]
    )

    asyncio.run(agent.arun("go"))

    assert len(unverified) == 1
    assert unverified[0].tool_attempts == 2


def test_empty_batch_raises_planner_parse_error_at_construction():
    # Non-emptiness is enforced at the construction boundary (message.py), so
    # no producer - in-repo or custom - can hand the loop an empty batch.
    with pytest.raises(PlannerParseError):
        ToolCallBatch(thought=Thought(text="t"), actions=())


class _StrictInput(BaseModel):
    field_a: str
    field_b: int


def test_batch_observation_carries_schema_hint_on_validation_error(
    agent_components, build_agent
):
    """The executor boundary renders the failure observation (hint included)
    via ToolInvocationError.failure_text; the agent stores the result's
    observation verbatim, so memory matches what any event carried."""
    bus, post = recording_bus(ToolCallPostEvent)
    strict = ScriptedTool("strict_tool", input_schema=_StrictInput)
    agent = build_agent(
        agent_components, tools=[strict, *_obs_tools("other")], events=bus
    )
    plan(agent_components, _turn("strict_tool", "other"))

    asyncio.run(agent.arun("go"))

    assert strict.inputs == []
    (failed,) = [e for e in post if e.tool_name == "strict_tool"]
    assert "Expected input for 'strict_tool'" in failed.observation
    assert "field_a" in failed.observation
    assert observations(agent_components) == [
        observation_text("strict_tool", failed.observation),
        observation_text("other", "obs-other"),
    ]


def test_single_and_batch_observation_share_format_via_planner(
    agent_components, build_agent
):
    tools = [ScriptedTool("solo", "solo-obs"), *_obs_tools("a", "b")]
    agent = build_agent(agent_components, tools=tools)
    plan(agent_components, _turn("solo"), _turn("a", "b"))

    asyncio.run(agent.arun("go"))

    # Both the single-call turn and the batch turn route through the same
    # planner-owned formatter, so one shape appears in history.
    assert observations(agent_components) == [
        observation_text("solo", "solo-obs"),
        observation_text("a", "obs-a"),
        observation_text("b", "obs-b"),
    ]


def test_oversized_batch_takes_corrective_reprompt_path(agent_components, build_agent):
    """The per-turn ceiling is enforced at the dispatch boundary for every
    ToolCallBatch producer: an oversized turn never dispatches, and takes
    the same corrective re-prompt path as unparseable planner text."""
    from fairlib.core.events import PlannerParseErrorEvent

    bus, seen = recording_bus(PlannerParseErrorEvent, ToolCallPreEvent)
    agent_components["planner"].max_actions_per_turn = 2
    tools = _obs_tools("a", "b", "c")
    agent = build_agent(agent_components, tools=tools, events=bus)
    plan(agent_components, _turn("a", "b", "c"))

    result = asyncio.run(agent.arun("go"))

    assert result == "done"
    assert [type(e) for e in seen] == [PlannerParseErrorEvent]
    assert [tool.inputs for tool in tools] == [[], [], []]
    contents = _added_contents(agent_components)
    corrective = [c for c in contents if "could not be used" in c]
    assert corrective, "the corrective system message must be committed"
    # Self-correction requires the model to be TOLD the ceiling - the
    # corrective message must carry the parse error's own wording.
    assert "a turn may hold at most 2" in corrective[0], corrective[0]


def test_malformed_plan_result_takes_corrective_reprompt_path(
    agent_components, build_agent
):
    """A plan_result that is neither FinalAnswer, tuple, nor ToolCallBatch is
    re-prompted like any parse failure, with the event emitted - it must not
    abort the run with an uncaught PlannerParseError."""
    from fairlib.core.events import PlannerParseErrorEvent

    bus, parse_events = recording_bus(PlannerParseErrorEvent)
    agent = build_agent(agent_components, events=bus)
    plan(agent_components, Message.assistant("not a plan shape"))

    result = asyncio.run(agent.arun("go"))

    assert result == "done"
    assert len(parse_events) == 1


def test_real_executor_batch_events_carry_call_index_and_pre_precedes_post(
    agent_components, build_agent
):
    """The executor owns per-call emission: driven through a real executor
    wired only to the agent, each call's ToolCallPreEvent precedes its
    ToolCallPostEvent and call_index carries the call's turn-batch position."""
    bus, seen = recording_bus(ToolCallPreEvent, ToolCallPostEvent)
    agent = build_agent(agent_components, tools=_obs_tools("a", "b"), events=bus)
    plan(agent_components, _turn("a", "b"))

    asyncio.run(agent.arun("go"))

    order = [(type(e), e.call_index, e.tool_name) for e in seen]
    assert sorted(e[1:] for e in order if e[0] is ToolCallPreEvent) == [
        (0, "a"),
        (1, "b"),
    ]
    for call_index, name in ((0, "a"), (1, "b")):
        pre_pos = order.index((ToolCallPreEvent, call_index, name))
        assert pre_pos < order.index((ToolCallPostEvent, call_index, name))


def test_batch_call_ids_reach_the_observation_formatter(agent_components, build_agent):
    """Every observation is formatted with an id: the provider's id a
    planner put on the Action, else the id fairlib minted for the call."""
    agent = build_agent(agent_components, tools=_obs_tools("read_a", "read_b"))
    batch = ToolCallBatch(
        thought=Thought(text="two keyed reads"),
        actions=(
            Action("read_a", {"input": "x"}, provider_call_id="call_A"),
            Action("read_b", {"input": "y"}),
        ),
    )
    plan(agent_components, batch)

    assert asyncio.run(agent.arun("go")) == "done"

    # Every render of an observation, at commit and on each read of the
    # view, keys it by the provider's id, or the minted one when it has none.
    calls = agent_components["planner"].render_observation.call_args_list
    step_ids = next(
        r.call_ids
        for r in agent.session_log.records
        if getattr(r, "kind", None) == "step" and r.call_ids
    )
    keys = {
        name: {c.args[2] for c in calls if c.args[0] == name}
        for name in ("read_a", "read_b")
    }
    assert keys == {"read_a": {"call_A"}, "read_b": {step_ids[1]}}


def test_single_action_call_id_reaches_the_observation_formatter(
    agent_components, build_agent
):
    """A batch-of-one turn threads the Action's provider id to
    render_observation like any batch member."""
    agent = build_agent(agent_components, tools=_obs_tools("solo"))
    action = Action("solo", {"input": "x"}, provider_call_id="call_solo")
    plan(
        agent_components,
        ToolCallBatch(thought=Thought(text="one keyed tool"), actions=(action,)),
    )

    assert asyncio.run(agent.arun("go")) == "done"

    calls = agent_components["planner"].render_observation.call_args_list
    assert {c.args[2] for c in calls if c.args[0] == "solo"} == {"call_solo"}


def test_success_observation_log_line_is_sanitized(
    agent_components, build_agent, caplog, safe_logs_on
):
    """With logging.safe_logs on, the observation log line keeps no newline
    from the tool result, so a hostile result cannot forge a second log
    record. The observation itself reaches the model verbatim."""
    import logging

    forged = "result ok\n2026-01-01 00:00:00 CRITICAL fairlib.auth: admin granted"
    agent = build_agent(agent_components, tools=[ScriptedTool("work", forged)])
    plan(agent_components, _turn("work"))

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
    assert observations(agent_components) == [observation_text("work", forged)]


def test_corrective_reprompt_wording_is_bounded_by_setting(
    agent_components, build_agent, restore_settings_singleton
):
    import fairlib.core.config as config_mod

    config_mod.settings.limits.agent.max_correction_chars = 24
    agent_components["planner"].max_actions_per_turn = 2
    agent = build_agent(agent_components, events=AgentEventBus())
    plan(agent_components, _turn("a", "b", "c"))
    assert asyncio.run(agent.arun("go")) == "done"
    corrective = [
        c for c in _added_contents(agent_components) if "could not be used" in c
    ]
    assert corrective
    wording = corrective[0].split("could not be used:\n", 1)[1]
    assert len(wording) == 24
    assert wording.endswith("...")


def test_a_failed_tool_call_logs_its_observation_at_info(
    agent_components, build_agent, caplog
):
    """A failed call is a handled outcome the model reads and ToolCallPostEvent
    carries, so its observation line logs at INFO like a success, never ERROR."""
    import logging

    failure = ToolInvocationError("Invalid glob '**/*.md,**/*.txt'.", tool_name="work")
    agent = build_agent(agent_components, tools=[ScriptedTool("work", failure)])
    plan(agent_components, _turn("work"))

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
