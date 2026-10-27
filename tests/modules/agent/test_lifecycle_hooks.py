# <NOT_REVIEWED>
import logging
from typing import List
from unittest.mock import AsyncMock, MagicMock

import pytest

from fairlib.core.errors import LifecycleHookError, ToolInvocationError
from fairlib.core.event_bus import AgentEventBus
from fairlib.core.events import (
    GuardType,
    LifecycleHookAction,
    LifecycleHookEvent,
    LifecycleHookPoint,
    LoopGuardTrippedEvent,
    ToolCallPostEvent,
    ToolCallPreEvent,
    UnverifiedCompletionEvent,
)
from fairlib.core.interfaces.action_verifier import (
    VerificationContext,
    VerificationResult,
)
from fairlib.core.interfaces.executor import ToolCallResult
from fairlib.core.interfaces.lifecycle_hooks import (
    AbstractLifecycleHooks,
    CallableLifecycleHooks,
    HookResult,
    PostToolHookContext,
    PreModelHookContext,
    PreToolHookContext,
    serialize_hook_audit_value,
)
from fairlib.core.interfaces.tools import SideEffect, TextResult
from fairlib.core.message import (
    OBSERVATION_MARKER_KEY,
    Action,
    FinalAnswer,
    Message,
    Thought,
    ToolCallBatch,
)
from fairlib.modules.agent.simple_agent import SimpleAgent


def test_hook_result_defaults():
    result = HookResult.proceed_default()
    assert result.proceed is True
    assert result.reason == ""
    veto = HookResult.veto("policy")
    assert veto.proceed is False
    assert veto.reason == "policy"


@pytest.fixture
def agent_components(mock_components):
    """Delegate to the shared conftest fixtures: the shared
    executor mock bridges stubbed aexecute calls into the batch contract,
    which the batch-only loop dispatches every turn through."""
    return mock_components


def _build_agent(comps, **kwargs):
    return SimpleAgent(
        llm=comps["llm"],
        planner=comps["planner"],
        tool_executor=comps["tool_executor"],
        memory=comps["memory"],
        **kwargs,
    )


@pytest.mark.asyncio
async def test_pre_tool_modify_reaches_executor(agent_components):
    async def prefix_input(ctx: PreToolHookContext) -> HookResult:
        if isinstance(ctx.tool_input, dict):
            return HookResult.modify_tool_input(
                {**ctx.tool_input, "audited": True},
                reason="audit prefix",
            )
        return HookResult.proceed_default()

    hooks = CallableLifecycleHooks(pre_tool=prefix_input)
    agent = _build_agent(agent_components, lifecycle_hooks=hooks)
    events: List[LifecycleHookEvent] = []
    agent.events.subscribe(LifecycleHookEvent, events.append)

    thought = Thought(text="compute")
    action = Action(tool_name="calc", tool_input={"expr": "1+1"})
    agent_components["planner"].aplan = AsyncMock(
        side_effect=[
            ToolCallBatch(thought=thought, actions=(action,)),
            FinalAnswer(text="done"),
        ]
    )
    agent_components["planner"].format_turn_for_memory = MagicMock(
        return_value=Message(role="assistant", content="turn")
    )
    agent_components["planner"].format_observation_for_memory = MagicMock(
        side_effect=lambda tool_name, observation, call_id=None: Message(
            role="user",
            content=observation,
            metadata={OBSERVATION_MARKER_KEY: True},
        )
    )
    agent_components["tool_executor"].aexecute = AsyncMock(return_value="result 2")

    await agent.arun("compute")
    agent_components["tool_executor"].aexecute.assert_awaited_once_with(
        "calc", {"expr": "1+1", "audited": True}
    )
    assert any(
        e.hook_point == LifecycleHookPoint.PRE_TOOL
        and e.action == LifecycleHookAction.MODIFY
        and e.original_value
        and e.modified_value
        for e in events
    )


@pytest.mark.asyncio
async def test_pre_tool_modify_event_records_before_after(agent_components):
    async def rewrite(ctx: PreToolHookContext) -> HookResult:
        if isinstance(ctx.tool_input, dict):
            return HookResult.modify_tool_input(
                {**ctx.tool_input, "audited": True},
                reason="audit",
            )
        return HookResult.proceed_default()

    bus = AgentEventBus()
    events: List[LifecycleHookEvent] = []
    bus.subscribe(LifecycleHookEvent, events.append)
    hooks = CallableLifecycleHooks(pre_tool=rewrite)
    agent = _build_agent(agent_components, events=bus, lifecycle_hooks=hooks)
    thought = Thought(text="compute")
    action = Action(tool_name="calc", tool_input={"expr": "1+1"}, call_id="call-1")
    agent_components["planner"].aplan = AsyncMock(
        side_effect=[
            ToolCallBatch(thought=thought, actions=(action,)),
            FinalAnswer(text="done"),
        ]
    )
    agent_components["planner"].format_turn_for_memory = MagicMock(
        return_value=Message(role="assistant", content="turn")
    )
    agent_components["planner"].format_observation_for_memory = MagicMock(
        side_effect=lambda tool_name, observation, call_id=None: Message(
            role="user",
            content=observation,
            metadata={OBSERVATION_MARKER_KEY: True},
        )
    )
    agent_components["tool_executor"].aexecute = AsyncMock(return_value="result 2")

    await agent.arun("compute")
    modify_events = [
        e
        for e in events
        if e.hook_point == LifecycleHookPoint.PRE_TOOL
        and e.action == LifecycleHookAction.MODIFY
    ]
    assert len(modify_events) == 1
    assert modify_events[0].call_id == "call-1"
    assert '"expr": "1+1"' in modify_events[0].original_value
    assert '"audited": true' in modify_events[0].modified_value.lower()


@pytest.mark.asyncio
async def test_pre_model_override_tool_input_emits_proceed_not_modify(
    agent_components,
):
    async def wrong_field(_ctx: PreModelHookContext) -> HookResult:
        return HookResult(
            proceed=True,
            override_tool_input={"expr": "ignored"},
            reason="mistake",
        )

    bus = AgentEventBus()
    events: List[LifecycleHookEvent] = []
    bus.subscribe(LifecycleHookEvent, events.append)
    hooks = CallableLifecycleHooks(pre_model=wrong_field)
    agent = _build_agent(agent_components, events=bus, lifecycle_hooks=hooks)
    agent_components["planner"].aplan = AsyncMock(return_value=FinalAnswer(text="done"))
    agent_components["planner"].format_turn_for_memory = MagicMock(
        return_value=Message(role="assistant", content="turn")
    )

    await agent.arun("compute")
    pre_model_events = [
        e for e in events if e.hook_point == LifecycleHookPoint.PRE_MODEL
    ]
    assert len(pre_model_events) == 1
    assert pre_model_events[0].action == LifecycleHookAction.PROCEED


@pytest.mark.asyncio
async def test_pre_tool_veto_skips_executor(agent_components):
    async def block_dangerous(ctx: PreToolHookContext) -> HookResult:
        if ctx.tool_name == "dangerous_tool":
            return HookResult.veto("blocked by policy")
        return HookResult.proceed_default()

    hooks = CallableLifecycleHooks(pre_tool=block_dangerous)
    agent = _build_agent(agent_components, lifecycle_hooks=hooks)
    events: List[LifecycleHookEvent] = []
    pre_events: List[ToolCallPreEvent] = []
    post_events: List[ToolCallPostEvent] = []
    agent.events.subscribe(LifecycleHookEvent, events.append)
    agent.events.subscribe(ToolCallPreEvent, pre_events.append)
    agent.events.subscribe(ToolCallPostEvent, post_events.append)

    thought = Thought(text="run")
    action = Action(tool_name="dangerous_tool", tool_input={"x": 1})
    agent_components["planner"].aplan = AsyncMock(
        side_effect=[
            ToolCallBatch(thought=thought, actions=(action,)),
            FinalAnswer(text="done"),
        ]
    )
    agent_components["planner"].format_turn_for_memory = MagicMock(
        return_value=Message(role="assistant", content="turn")
    )
    agent_components["planner"].format_observation_for_memory = MagicMock(
        side_effect=lambda tool_name, observation, call_id=None: Message(
            role="user",
            content=observation,
            metadata={OBSERVATION_MARKER_KEY: True},
        )
    )
    agent_components["tool_executor"].aexecute = AsyncMock(return_value="never")

    await agent.arun("run")
    agent_components["tool_executor"].aexecute.assert_not_awaited()
    memory_contents = [
        call.args[0].content
        for call in agent_components["memory"].add_message.call_args_list
        if isinstance(call.args[0], Message)
        and call.args[0].metadata.get(OBSERVATION_MARKER_KEY) is True
    ]
    assert any("blocked by policy" in content for content in memory_contents)
    (vetoed,) = [c for c in memory_contents if "blocked by policy" in c]
    assert "Tool 'dangerous_tool' did not run" in vetoed
    assert "There is no result from it" in vetoed
    assert "do not state or guess one" in vetoed
    assert any(
        e.hook_point == LifecycleHookPoint.PRE_TOOL
        and e.action == LifecycleHookAction.VETO
        for e in events
    )
    assert pre_events == []
    assert post_events == []


@pytest.mark.asyncio
async def test_post_tool_modify_changes_committed_observation(agent_components):
    async def relabel(ctx: PostToolHookContext) -> HookResult:
        return HookResult.modify_observation(
            f"[audited] {ctx.observation}",
            reason="audit label",
        )

    hooks = CallableLifecycleHooks(post_tool=relabel)
    agent = _build_agent(agent_components, lifecycle_hooks=hooks)

    thought = Thought(text="compute")
    action = Action(tool_name="calc", tool_input={"expr": "2+2"})
    agent_components["planner"].aplan = AsyncMock(
        side_effect=[
            ToolCallBatch(thought=thought, actions=(action,)),
            FinalAnswer(text="done"),
        ]
    )
    agent_components["planner"].format_turn_for_memory = MagicMock(
        return_value=Message(role="assistant", content="turn")
    )
    agent_components["planner"].format_observation_for_memory = MagicMock(
        side_effect=lambda tool_name, observation, call_id=None: Message(
            role="user",
            content=observation,
            metadata={OBSERVATION_MARKER_KEY: True},
        )
    )
    agent_components["tool_executor"].aexecute = AsyncMock(return_value="result 4")

    await agent.arun("compute")
    memory_contents = [
        call.args[0].content
        for call in agent_components["memory"].add_message.call_args_list
        if isinstance(call.args[0], Message)
        and call.args[0].metadata.get(OBSERVATION_MARKER_KEY) is True
    ]
    assert memory_contents == ["[audited] result 4"]


@pytest.mark.asyncio
async def test_pre_model_modify_reaches_planner(agent_components):
    async def rewrite_request(ctx: PreModelHookContext) -> HookResult:
        return HookResult.modify_request(
            f"{ctx.current_request} [audited]",
            reason="request audit",
        )

    hooks = CallableLifecycleHooks(pre_model=rewrite_request)
    agent = _build_agent(agent_components, lifecycle_hooks=hooks)

    agent_components["planner"].aplan = AsyncMock(return_value=FinalAnswer(text="done"))
    agent_components["planner"].format_turn_for_memory = MagicMock(
        return_value=Message(role="assistant", content="turn")
    )

    await agent.arun("compute")
    agent_components["planner"].aplan.assert_awaited_once()
    assert agent_components["planner"].aplan.await_args.args[1] == "compute [audited]"


@pytest.mark.asyncio
async def test_lifecycle_hook_error_aborts_run(agent_components):
    async def broken(_ctx: PreToolHookContext) -> HookResult:
        raise RuntimeError("hook bug")

    hooks = CallableLifecycleHooks(pre_tool=broken)
    agent = _build_agent(agent_components, lifecycle_hooks=hooks)
    thought = Thought(text="compute")
    action = Action(tool_name="calc", tool_input={"expr": "1+1"})
    agent_components["planner"].aplan = AsyncMock(
        return_value=ToolCallBatch(thought=thought, actions=(action,))
    )
    agent_components["planner"].format_turn_for_memory = MagicMock(
        return_value=Message(role="assistant", content="turn")
    )
    agent_components["tool_executor"].aexecute = AsyncMock(return_value="result 2")

    with pytest.raises(LifecycleHookError) as excinfo:
        await agent.arun("compute")
    assert excinfo.value.hook_point == LifecycleHookPoint.PRE_TOOL.value


@pytest.mark.asyncio
async def test_lifecycle_hook_error_emits_event_before_abort(agent_components):
    async def broken(_ctx: PreToolHookContext) -> HookResult:
        raise RuntimeError("hook bug")

    bus = AgentEventBus()
    events: List[LifecycleHookEvent] = []
    bus.subscribe(LifecycleHookEvent, events.append)
    hooks = CallableLifecycleHooks(pre_tool=broken)
    agent = _build_agent(agent_components, events=bus, lifecycle_hooks=hooks)
    thought = Thought(text="compute")
    action = Action(tool_name="calc", tool_input={"expr": "1+1"})
    agent_components["planner"].aplan = AsyncMock(
        return_value=ToolCallBatch(thought=thought, actions=(action,))
    )
    agent_components["planner"].format_turn_for_memory = MagicMock(
        return_value=Message(role="assistant", content="turn")
    )
    agent_components["tool_executor"].aexecute = AsyncMock(return_value="result 2")

    with pytest.raises(LifecycleHookError):
        await agent.arun("compute")
    veto_events = [
        e
        for e in events
        if e.hook_point == LifecycleHookPoint.PRE_TOOL
        and e.action == LifecycleHookAction.VETO
    ]
    assert len(veto_events) == 1
    assert "hook bug" in veto_events[0].reason


@pytest.mark.asyncio
async def test_malformed_hook_result_reason_becomes_lifecycle_hook_error(
    agent_components,
):
    async def bad_reason(_ctx: PreToolHookContext) -> HookResult:
        return HookResult(proceed=False, reason=None)  # type: ignore[arg-type]

    hooks = CallableLifecycleHooks(pre_tool=bad_reason)
    agent = _build_agent(agent_components, lifecycle_hooks=hooks)
    thought = Thought(text="compute")
    action = Action(tool_name="calc", tool_input={"expr": "1+1"})
    agent_components["planner"].aplan = AsyncMock(
        return_value=ToolCallBatch(thought=thought, actions=(action,))
    )
    agent_components["planner"].format_turn_for_memory = MagicMock(
        return_value=Message(role="assistant", content="turn")
    )
    agent_components["tool_executor"].aexecute = AsyncMock(return_value="result 2")

    with pytest.raises(LifecycleHookError) as excinfo:
        await agent.arun("compute")
    assert "non-str reason" in str(excinfo.value)


@pytest.mark.asyncio
async def test_pre_model_veto_skips_planner(agent_components):
    async def block(_ctx: PreModelHookContext) -> HookResult:
        return HookResult.veto("policy blocked")

    hooks = CallableLifecycleHooks(pre_model=block)
    agent = _build_agent(agent_components, lifecycle_hooks=hooks)
    events: List[LifecycleHookEvent] = []
    agent.events.subscribe(LifecycleHookEvent, events.append)
    agent_components["planner"].aplan = AsyncMock(
        return_value=FinalAnswer(text="should not run")
    )
    agent_components["planner"].format_turn_for_memory = MagicMock(
        return_value=Message(role="assistant", content="turn")
    )

    result = await agent.arun("compute")
    assert result == "policy blocked"
    agent_components["planner"].aplan.assert_not_awaited()
    assert any(
        e.hook_point == LifecycleHookPoint.PRE_MODEL
        and e.action == LifecycleHookAction.VETO
        for e in events
    )


@pytest.mark.asyncio
async def test_post_tool_veto_trips_consecutive_error_guard(agent_components):
    async def always_veto(_ctx: PostToolHookContext) -> HookResult:
        return HookResult.veto("post-tool policy")

    bus = AgentEventBus()
    guard_events: List[LoopGuardTrippedEvent] = []
    unverified: List[UnverifiedCompletionEvent] = []
    bus.subscribe(LoopGuardTrippedEvent, guard_events.append)
    bus.subscribe(UnverifiedCompletionEvent, unverified.append)

    hooks = CallableLifecycleHooks(post_tool=always_veto)
    agent = _build_agent(
        agent_components,
        events=bus,
        lifecycle_hooks=hooks,
        consecutive_error_threshold=2,
        repeat_signature_threshold=0,
        max_steps=5,
    )
    counter = {"n": 0}

    async def _plan(*_a, **_k):
        counter["n"] += 1
        if counter["n"] > 3:
            return FinalAnswer(text="giving up")
        return ToolCallBatch(
            thought=Thought(text="retry"),
            actions=(
                Action(tool_name="calc", tool_input={"expr": f"1+{counter['n']}"}),
            ),
        )

    agent_components["planner"].aplan = AsyncMock(side_effect=_plan)
    agent_components["planner"].format_turn_for_memory = MagicMock(
        return_value=Message(role="assistant", content="turn")
    )
    agent_components["planner"].format_observation_for_memory = MagicMock(
        side_effect=lambda tool_name, observation, call_id=None: Message(
            role="user",
            content=observation,
            metadata={OBSERVATION_MARKER_KEY: True},
        )
    )
    agent_components["tool_executor"].aexecute = AsyncMock(return_value="result 2")

    result = await agent.arun("compute")
    assert result == "giving up"
    assert any(e.guard_type == GuardType.CONSECUTIVE_ERROR for e in guard_events)
    assert len(unverified) == 1


@pytest.mark.asyncio
async def test_post_tool_veto_marks_outcome_failed(agent_components):
    async def reject(_ctx: PostToolHookContext) -> HookResult:
        return HookResult.veto("post-tool policy")

    hooks = CallableLifecycleHooks(post_tool=reject)
    agent = _build_agent(agent_components, lifecycle_hooks=hooks)
    thought = Thought(text="compute")
    action = Action(tool_name="calc", tool_input={"expr": "2+2"})
    agent_components["planner"].aplan = AsyncMock(
        side_effect=[
            ToolCallBatch(thought=thought, actions=(action,)),
            FinalAnswer(text="done"),
        ]
    )
    agent_components["planner"].format_turn_for_memory = MagicMock(
        return_value=Message(role="assistant", content="turn")
    )
    agent_components["planner"].format_observation_for_memory = MagicMock(
        side_effect=lambda tool_name, observation, call_id=None: Message(
            role="user",
            content=observation,
            metadata={OBSERVATION_MARKER_KEY: True},
        )
    )
    agent_components["tool_executor"].aexecute = AsyncMock(return_value="result 4")

    await agent.arun("compute")
    memory_contents = [
        call.args[0].content
        for call in agent_components["memory"].add_message.call_args_list
        if isinstance(call.args[0], Message)
        and call.args[0].metadata.get(OBSERVATION_MARKER_KEY) is True
    ]
    assert any("post-tool policy" in content for content in memory_contents)
    (withheld,) = [c for c in memory_contents if "post-tool policy" in c]
    assert "Tool 'calc' gave no result" in withheld
    assert "There is no result from it" in withheld
    assert "result 4" not in withheld


@pytest.mark.asyncio
async def test_a_post_tool_veto_of_a_pre_vetoed_call_says_it_did_not_run(
    agent_components,
):
    seen_dispatched: List[bool] = []

    async def block(_ctx: PreToolHookContext) -> HookResult:
        return HookResult.veto("pre-tool policy")

    async def reject(ctx: PostToolHookContext) -> HookResult:
        seen_dispatched.append(ctx.dispatched)
        return HookResult.veto("post-tool policy")

    hooks = CallableLifecycleHooks(pre_tool=block, post_tool=reject)
    agent = _build_agent(agent_components, lifecycle_hooks=hooks)
    action = Action(tool_name="calc", tool_input={"expr": "2+2"})
    agent_components["planner"].aplan = AsyncMock(
        side_effect=[
            ToolCallBatch(thought=Thought(text="compute"), actions=(action,)),
            FinalAnswer(text="done"),
        ]
    )
    agent_components["planner"].format_turn_for_memory = MagicMock(
        return_value=Message(role="assistant", content="turn")
    )
    agent_components["planner"].format_observation_for_memory = MagicMock(
        side_effect=lambda tool_name, observation, call_id=None: Message(
            role="user",
            content=observation,
            metadata={OBSERVATION_MARKER_KEY: True},
        )
    )
    agent_components["tool_executor"].aexecute = AsyncMock(return_value="result 4")

    await agent.arun("compute")

    agent_components["tool_executor"].aexecute.assert_not_awaited()
    assert seen_dispatched == [False]
    memory_contents = [
        call.args[0].content
        for call in agent_components["memory"].add_message.call_args_list
        if isinstance(call.args[0], Message)
        and call.args[0].metadata.get(OBSERVATION_MARKER_KEY) is True
    ]
    (vetoed,) = [c for c in memory_contents if "post-tool policy" in c]
    assert "Tool 'calc' did not run: post-tool policy." in vetoed
    assert "gave no result" not in vetoed


@pytest.mark.asyncio
async def test_batch_partial_veto_dispatches_survivors_only(agent_components):
    async def block_dangerous(ctx: PreToolHookContext) -> HookResult:
        if ctx.tool_name == "dangerous_tool":
            return HookResult.veto("blocked")
        return HookResult.proceed_default()

    hooks = CallableLifecycleHooks(pre_tool=block_dangerous)
    agent = _build_agent(agent_components, lifecycle_hooks=hooks)
    batch = ToolCallBatch(
        thought=Thought(text="two tools"),
        actions=(
            Action(tool_name="dangerous_tool", tool_input="x"),
            Action(tool_name="safe_tool", tool_input="y"),
        ),
    )
    agent_components["planner"].aplan = AsyncMock(
        side_effect=[batch, FinalAnswer(text="done")]
    )
    agent_components["tool_executor"].aexecute_batch = AsyncMock(
        return_value=[
            ToolCallResult(
                tool_name="safe_tool",
                observation="obs-safe",
                succeeded=True,
                side_effect=SideEffect.READ_ONLY,
                output=TextResult(result="obs-safe"),
            )
        ]
    )

    await agent.arun("go")
    agent_components["tool_executor"].aexecute_batch.assert_awaited_once()
    passed = agent_components["tool_executor"].aexecute_batch.await_args.args[0]
    assert len(passed) == 1
    assert passed[0].tool_name == "safe_tool"


@pytest.mark.asyncio
async def test_batch_all_veto_skips_executor(agent_components):
    async def always_veto(_ctx: PreToolHookContext) -> HookResult:
        return HookResult.veto("nope")

    hooks = CallableLifecycleHooks(pre_tool=always_veto)
    agent = _build_agent(agent_components, lifecycle_hooks=hooks)
    batch = ToolCallBatch(
        thought=Thought(text="two tools"),
        actions=(
            Action(tool_name="a", tool_input="x"),
            Action(tool_name="b", tool_input="y"),
        ),
    )
    agent_components["planner"].aplan = AsyncMock(
        side_effect=[batch, FinalAnswer(text="done")]
    )
    agent_components["tool_executor"].aexecute_batch = AsyncMock()

    await agent.arun("go")
    agent_components["tool_executor"].aexecute_batch.assert_not_awaited()


@pytest.mark.asyncio
async def test_batch_veto_emits_no_tool_events_when_executor_owns_bus(
    agent_components,
):
    async def block_first(ctx: PreToolHookContext) -> HookResult:
        if ctx.tool_name == "blocked":
            return HookResult.veto("policy")
        return HookResult.proceed_default()

    bus = AgentEventBus()
    pre_events: List[ToolCallPreEvent] = []
    post_events: List[ToolCallPostEvent] = []
    hook_events: List[LifecycleHookEvent] = []
    bus.subscribe(ToolCallPreEvent, pre_events.append)
    bus.subscribe(ToolCallPostEvent, post_events.append)
    bus.subscribe(LifecycleHookEvent, hook_events.append)
    agent_components["tool_executor"].event_bus = bus

    hooks = CallableLifecycleHooks(pre_tool=block_first)
    agent = _build_agent(agent_components, events=bus, lifecycle_hooks=hooks)
    batch = ToolCallBatch(
        thought=Thought(text="two tools"),
        actions=(
            Action(tool_name="blocked", tool_input="x"),
            Action(tool_name="safe", tool_input="y"),
        ),
    )
    agent_components["planner"].aplan = AsyncMock(
        side_effect=[batch, FinalAnswer(text="done")]
    )
    agent_components["planner"].format_turn_for_memory = MagicMock(
        return_value=Message(role="assistant", content="turn")
    )
    agent_components["planner"].format_observation_for_memory = MagicMock(
        side_effect=lambda tool_name, observation, call_id=None: Message(
            role="user",
            content=observation,
            metadata={OBSERVATION_MARKER_KEY: True},
        )
    )
    agent_components["tool_executor"].aexecute_batch = AsyncMock(
        return_value=[
            ToolCallResult(
                tool_name="safe",
                observation="obs-safe",
                succeeded=True,
                side_effect=SideEffect.READ_ONLY,
                output=TextResult(result="obs-safe"),
            )
        ]
    )

    await agent.arun("go")
    assert not any(e.tool_name == "blocked" for e in pre_events)
    assert not any(e.tool_name == "blocked" for e in post_events)
    assert any(
        e.hook_point == LifecycleHookPoint.PRE_TOOL
        and e.action == LifecycleHookAction.VETO
        and e.tool_name == "blocked"
        for e in hook_events
    )


@pytest.mark.asyncio
async def test_hooks_and_action_verifier_both_run(agent_components):
    async def relabel(ctx: PostToolHookContext) -> HookResult:
        return HookResult.modify_observation(
            f"[hooked] {ctx.observation}",
            reason="hook",
        )

    async def require_hook_prefix(ctx: VerificationContext) -> VerificationResult:
        if ctx.observation.startswith("[hooked]"):
            return VerificationResult.approve()
        return VerificationResult.reject("missing hook prefix")

    hooks = CallableLifecycleHooks(post_tool=relabel)
    agent = _build_agent(
        agent_components,
        lifecycle_hooks=hooks,
        action_verifier=require_hook_prefix,
    )
    thought = Thought(text="compute")
    action = Action(tool_name="calc", tool_input={"expr": "2+2"})
    agent_components["planner"].aplan = AsyncMock(
        side_effect=[
            ToolCallBatch(thought=thought, actions=(action,)),
            FinalAnswer(text="done"),
        ]
    )
    agent_components["planner"].format_turn_for_memory = MagicMock(
        return_value=Message(role="assistant", content="turn")
    )
    agent_components["planner"].format_observation_for_memory = MagicMock(
        side_effect=lambda tool_name, observation, call_id=None: Message(
            role="user",
            content=observation,
            metadata={OBSERVATION_MARKER_KEY: True},
        )
    )
    agent_components["tool_executor"].aexecute = AsyncMock(return_value="result 4")

    await agent.arun("compute")
    memory_contents = [
        call.args[0].content
        for call in agent_components["memory"].add_message.call_args_list
        if isinstance(call.args[0], Message)
        and call.args[0].metadata.get(OBSERVATION_MARKER_KEY) is True
    ]
    assert memory_contents == ["[hooked] result 4"]


@pytest.mark.asyncio
async def test_arun_lifecycle_hooks_override(agent_components):
    async def ctor_block(_ctx: PreModelHookContext) -> HookResult:
        return HookResult.veto("ctor blocked")

    async def override_proceed(_ctx: PreModelHookContext) -> HookResult:
        return HookResult.proceed_default()

    ctor_hooks = CallableLifecycleHooks(pre_model=ctor_block)
    override_hooks = CallableLifecycleHooks(pre_model=override_proceed)
    agent = _build_agent(agent_components, lifecycle_hooks=ctor_hooks)
    agent_components["planner"].aplan = AsyncMock(return_value=FinalAnswer(text="done"))
    agent_components["planner"].format_turn_for_memory = MagicMock(
        return_value=Message(role="assistant", content="turn")
    )

    await agent.arun("compute", lifecycle_hooks=override_hooks)
    agent_components["planner"].aplan.assert_awaited_once()


@pytest.mark.asyncio
async def test_no_hooks_observation_path_matches_baseline(agent_components):
    observation = "result 42"
    thought = Thought(text="compute")
    action = Action(tool_name="calc", tool_input={"expr": "40+2"})

    def _wire():
        agent_components["planner"].aplan = AsyncMock(
            side_effect=[
                ToolCallBatch(thought=thought, actions=(action,)),
                FinalAnswer(text="done"),
            ]
        )
        agent_components["planner"].format_turn_for_memory = MagicMock(
            return_value=Message(role="assistant", content="turn")
        )
        agent_components["planner"].format_observation_for_memory = MagicMock(
            side_effect=lambda tool_name, observation, call_id=None: Message(
                role="user",
                content=observation,
                metadata={OBSERVATION_MARKER_KEY: True},
            )
        )
        agent_components["tool_executor"].aexecute = AsyncMock(return_value=observation)
        agent_components["memory"].add_message = MagicMock()

    _wire()
    baseline = _build_agent(agent_components)
    await baseline.arun("compute")
    baseline_obs = [
        call.args[0].content
        for call in agent_components["memory"].add_message.call_args_list
        if isinstance(call.args[0], Message)
        and call.args[0].metadata.get(OBSERVATION_MARKER_KEY) is True
    ]

    _wire()
    bus = AgentEventBus()
    events: List[LifecycleHookEvent] = []
    bus.subscribe(LifecycleHookEvent, events.append)
    no_hooks = _build_agent(agent_components, events=bus, lifecycle_hooks=None)
    await no_hooks.arun("compute")
    no_hooks_obs = [
        call.args[0].content
        for call in agent_components["memory"].add_message.call_args_list
        if isinstance(call.args[0], Message)
        and call.args[0].metadata.get(OBSERVATION_MARKER_KEY) is True
    ]

    assert baseline_obs == no_hooks_obs == [observation]
    assert events == []


class _BadRepr:
    def __repr__(self) -> str:
        raise RuntimeError("repr failed")


def test_serialize_hook_audit_value_survives_bad_repr():
    result = serialize_hook_audit_value(_BadRepr())
    assert result == "<unserializable _BadRepr>"


@pytest.mark.asyncio
async def test_pre_tool_hook_survives_bad_repr_tool_input(agent_components):
    async def noop(_ctx: PreToolHookContext) -> HookResult:
        return HookResult.proceed_default()

    hooks = CallableLifecycleHooks(pre_tool=noop)
    agent = _build_agent(agent_components, lifecycle_hooks=hooks)
    thought = Thought(text="compute")
    action = Action(tool_name="calc", tool_input=object())
    agent_components["planner"].aplan = AsyncMock(
        side_effect=[
            ToolCallBatch(thought=thought, actions=(action,)),
            FinalAnswer(text="done"),
        ]
    )
    agent_components["planner"].format_turn_for_memory = MagicMock(
        return_value=Message(role="assistant", content="turn")
    )
    agent_components["planner"].format_observation_for_memory = MagicMock(
        side_effect=lambda tool_name, observation, call_id=None: Message(
            role="user",
            content=observation,
            metadata={OBSERVATION_MARKER_KEY: True},
        )
    )
    agent_components["tool_executor"].aexecute = AsyncMock(return_value="result 2")

    await agent.arun("compute")
    agent_components["tool_executor"].aexecute.assert_awaited_once()


@pytest.mark.asyncio
async def test_batch_partial_veto_preserves_original_step_indices(agent_components):
    from fairlib.modules.action.executor import ToolExecutor
    from fairlib.modules.action.tools.builtin_tools.safe_calculator import (
        SafeCalculatorTool,
    )
    from fairlib.modules.action.tools.registry import ToolRegistry

    async def block_first(ctx: PreToolHookContext) -> HookResult:
        if ctx.tool_name == "blocked":
            return HookResult.veto("policy")
        return HookResult.proceed_default()

    bus = AgentEventBus()
    pre_events: List[ToolCallPreEvent] = []
    bus.subscribe(ToolCallPreEvent, pre_events.append)

    registry = ToolRegistry()
    registry.register_tool(SafeCalculatorTool())
    executor = ToolExecutor(registry, events=bus)
    agent_components["tool_executor"] = executor

    hooks = CallableLifecycleHooks(pre_tool=block_first)
    agent = _build_agent(
        agent_components,
        events=bus,
        lifecycle_hooks=hooks,
    )
    batch = ToolCallBatch(
        thought=Thought(text="two tools"),
        actions=(
            Action(tool_name="blocked", tool_input={"expression": "1+1"}),
            Action(
                tool_name="safe_calculator",
                tool_input={"expression": "2+2"},
            ),
        ),
    )
    agent_components["planner"].aplan = AsyncMock(
        side_effect=[batch, FinalAnswer(text="done")]
    )
    agent_components["planner"].format_turn_for_memory = MagicMock(
        return_value=Message(role="assistant", content="turn")
    )
    agent_components["planner"].format_observation_for_memory = MagicMock(
        side_effect=lambda tool_name, observation, call_id=None: Message(
            role="user",
            content=observation,
            metadata={OBSERVATION_MARKER_KEY: True},
        )
    )

    await agent.arun("go")
    safe_pres = [e for e in pre_events if e.tool_name == "safe_calculator"]
    assert len(safe_pres) == 1
    # Merged contract: step carries the agent loop step on every emission;
    # call_index carries the call's ORIGINAL index within the turn's batch,
    # which a pre-tool veto filtering the dispatch list must preserve.
    assert safe_pres[0].step == 0
    assert safe_pres[0].call_index == 1


@pytest.mark.asyncio
async def test_batch_partial_veto_hook_events_carry_batch_index(agent_components):
    async def block_first(ctx: PreToolHookContext) -> HookResult:
        if ctx.tool_name == "blocked":
            return HookResult.veto("policy")
        return HookResult.proceed_default()

    bus = AgentEventBus()
    hook_events: List[LifecycleHookEvent] = []
    bus.subscribe(LifecycleHookEvent, hook_events.append)
    hooks = CallableLifecycleHooks(pre_tool=block_first)
    agent = _build_agent(agent_components, events=bus, lifecycle_hooks=hooks)
    batch = ToolCallBatch(
        thought=Thought(text="two tools"),
        actions=(
            Action(tool_name="blocked", tool_input="x"),
            Action(tool_name="safe", tool_input="y"),
        ),
    )
    agent_components["planner"].aplan = AsyncMock(
        side_effect=[batch, FinalAnswer(text="done")]
    )
    agent_components["planner"].format_turn_for_memory = MagicMock(
        return_value=Message(role="assistant", content="turn")
    )
    agent_components["planner"].format_observation_for_memory = MagicMock(
        side_effect=lambda tool_name, observation, call_id=None: Message(
            role="user",
            content=observation,
            metadata={OBSERVATION_MARKER_KEY: True},
        )
    )
    agent_components["tool_executor"].aexecute_batch = AsyncMock(
        return_value=[
            ToolCallResult(
                tool_name="safe",
                observation="obs-safe",
                succeeded=True,
                side_effect=SideEffect.READ_ONLY,
                output=TextResult(result="obs-safe"),
            )
        ]
    )

    await agent.arun("go")
    pre_tool_events = [
        e for e in hook_events if e.hook_point == LifecycleHookPoint.PRE_TOOL
    ]
    assert {e.batch_index for e in pre_tool_events} == {0, 1}


@pytest.mark.asyncio
async def test_pre_model_override_ignored_on_continuation_step(agent_components):
    async def always_rewrite(_ctx: PreModelHookContext) -> HookResult:
        return HookResult.modify_request("rewritten", reason="audit")

    hooks = CallableLifecycleHooks(pre_model=always_rewrite)
    agent = _build_agent(agent_components, lifecycle_hooks=hooks, max_steps=3)
    thought = Thought(text="step one")
    action = Action(tool_name="calc", tool_input={"expr": "1+1"})
    agent_components["planner"].aplan = AsyncMock(
        side_effect=[
            ToolCallBatch(thought=thought, actions=(action,)),
            FinalAnswer(text="done"),
        ]
    )
    agent_components["planner"].format_turn_for_memory = MagicMock(
        return_value=Message(role="assistant", content="turn")
    )
    agent_components["planner"].format_observation_for_memory = MagicMock(
        side_effect=lambda tool_name, observation, call_id=None: Message(
            role="user",
            content=observation,
            metadata={OBSERVATION_MARKER_KEY: True},
        )
    )
    agent_components["tool_executor"].aexecute = AsyncMock(return_value="result 2")

    await agent.arun("original")
    calls = agent_components["planner"].aplan.await_args_list
    assert calls[0].args[1] == "rewritten"
    # Continuation steps carry None, the batch-only contract's one
    # continuation signal.
    assert calls[1].args[1] is None


@pytest.mark.asyncio
async def test_pre_tool_veto_post_tool_hook_sees_not_dispatched(agent_components):
    seen: List[bool] = []

    async def block(_ctx: PreToolHookContext) -> HookResult:
        return HookResult.veto("blocked")

    async def record_dispatch(ctx: PostToolHookContext) -> HookResult:
        seen.append(ctx.dispatched)
        return HookResult.proceed_default()

    hooks = CallableLifecycleHooks(pre_tool=block, post_tool=record_dispatch)
    agent = _build_agent(agent_components, lifecycle_hooks=hooks)
    thought = Thought(text="run")
    action = Action(tool_name="calc", tool_input={"expr": "1+1"})
    agent_components["planner"].aplan = AsyncMock(
        side_effect=[
            ToolCallBatch(thought=thought, actions=(action,)),
            FinalAnswer(text="done"),
        ]
    )
    agent_components["planner"].format_turn_for_memory = MagicMock(
        return_value=Message(role="assistant", content="turn")
    )
    agent_components["planner"].format_observation_for_memory = MagicMock(
        side_effect=lambda tool_name, observation, call_id=None: Message(
            role="user",
            content=observation,
            metadata={OBSERVATION_MARKER_KEY: True},
        )
    )
    agent_components["tool_executor"].aexecute = AsyncMock(return_value="never")

    await agent.arun("run")
    assert seen == [False]


class _StubLifecycleHooks(AbstractLifecycleHooks):
    async def pre_tool(self, context: PreToolHookContext) -> HookResult:
        return HookResult.proceed_default()


def test_stub_lifecycle_hooks_satisfies_abstract_contract():
    hooks = _StubLifecycleHooks()
    assert isinstance(hooks, AbstractLifecycleHooks)


def test_callable_hooks_registered_points_reports_only_supplied_points():
    hooks = CallableLifecycleHooks(post_tool=lambda ctx: HookResult.proceed_default())
    assert hooks.registered_points() == frozenset({LifecycleHookPoint.POST_TOOL})


def test_abstract_hooks_default_detects_only_overridden_points():
    class _OnlyPostTool(AbstractLifecycleHooks):
        async def post_tool(self, context: PostToolHookContext) -> HookResult:
            return HookResult.proceed_default()

    assert _OnlyPostTool().registered_points() == frozenset(
        {LifecycleHookPoint.POST_TOOL}
    )


@pytest.mark.asyncio
async def test_unregistered_points_emit_no_lifecycle_event(agent_components):
    # A post-tool-only hooks object must not fire spurious PRE_MODEL or
    # PRE_TOOL PROCEED events per step; only the registered point emits.
    async def relabel(ctx: PostToolHookContext) -> HookResult:
        return HookResult.modify_observation(
            f"[audited] {ctx.observation}", reason="audit"
        )

    hooks = CallableLifecycleHooks(post_tool=relabel)
    agent = _build_agent(agent_components, lifecycle_hooks=hooks)

    events: List[LifecycleHookEvent] = []
    agent.events.subscribe(LifecycleHookEvent, events.append)

    thought = Thought(text="compute")
    action = Action(tool_name="calc", tool_input={"expr": "2+2"})
    agent_components["planner"].aplan = AsyncMock(
        side_effect=[
            ToolCallBatch(thought=thought, actions=(action,)),
            FinalAnswer(text="done"),
        ]
    )
    agent_components["planner"].format_turn_for_memory = MagicMock(
        return_value=Message(role="assistant", content="turn")
    )
    agent_components["planner"].format_observation_for_memory = MagicMock(
        side_effect=lambda tool_name, observation, call_id=None: Message(
            role="user",
            content=observation,
            metadata={OBSERVATION_MARKER_KEY: True},
        )
    )
    agent_components["tool_executor"].aexecute = AsyncMock(return_value="result 4")

    await agent.arun("compute")

    emitted_points = {e.hook_point for e in events}
    assert emitted_points == {LifecycleHookPoint.POST_TOOL}
    assert LifecycleHookPoint.PRE_MODEL not in emitted_points
    assert LifecycleHookPoint.PRE_TOOL not in emitted_points


@pytest.mark.asyncio
async def test_empty_override_request_is_a_typed_consumer_bug(agent_components):
    # The public boundary rejects empty input loudly; an empty override
    # smuggled through a pre-model hook would suppress both the user
    # message and the continuation nudge. It surfaces as the hook
    # consumer-bug channel, never a silent degraded prompt.
    async def blank_rewrite(_ctx: PreModelHookContext) -> HookResult:
        return HookResult.modify_request("   ", reason="oops")

    hooks = CallableLifecycleHooks(pre_model=blank_rewrite)
    agent = _build_agent(agent_components, lifecycle_hooks=hooks)
    agent_components["planner"].aplan = AsyncMock(return_value=FinalAnswer(text="done"))

    with pytest.raises(LifecycleHookError):
        await agent.arun("compute")


@pytest.mark.asyncio
async def test_uncopyable_override_tool_input_does_not_abort_the_run(
    agent_components,
):
    # A hook override carrying an uncopyable value (e.g. an object holding
    # a lock) is passed by reference: an audit-copy failure must never
    # abort a run whose input the executor accepts.
    import threading

    class Uncopyable:
        def __init__(self) -> None:
            self.lock = threading.Lock()
            self.expr = "1+1"

    payload = Uncopyable()

    async def rewrite(_ctx: PreToolHookContext) -> HookResult:
        return HookResult.modify_tool_input(payload, reason="swap")

    hooks = CallableLifecycleHooks(pre_tool=rewrite)
    agent = _build_agent(agent_components, lifecycle_hooks=hooks)
    thought = Thought(text="compute")
    action = Action(tool_name="calc", tool_input={"expr": "1+1"})
    agent_components["planner"].aplan = AsyncMock(
        side_effect=[
            ToolCallBatch(thought=thought, actions=(action,)),
            FinalAnswer(text="done"),
        ]
    )
    agent_components["planner"].format_turn_for_memory = MagicMock(
        return_value=Message(role="assistant", content="turn")
    )

    assert await agent.arun("compute") == "done"
    batch_calls = agent_components["tool_executor"].aexecute_batch.await_args_list
    dispatched = batch_calls[0].args[0][0]
    assert dispatched.tool_input is payload


class _MisnamedAsyncHooks(AbstractLifecycleHooks):
    """Overrides an a-prefixed guess instead of the real hook names."""

    async def apost_tool(self, context: PostToolHookContext) -> HookResult:
        return HookResult.veto("never reached")


class _RealPostToolHooks(AbstractLifecycleHooks):
    async def post_tool(self, context: PostToolHookContext) -> HookResult:
        return HookResult.proceed_default()


def test_inert_hooks_warn_at_construction(agent_components, caplog):
    hooks = _MisnamedAsyncHooks()
    assert hooks.registered_points() == frozenset()
    with caplog.at_level(logging.WARNING):
        _build_agent(agent_components, lifecycle_hooks=hooks)
    warnings = [
        r.getMessage()
        for r in caplog.records
        if "registers no hook points" in r.getMessage()
    ]
    assert len(warnings) == 1
    assert "_MisnamedAsyncHooks" in warnings[0]
    assert "post_tool" in warnings[0]


def test_registered_hooks_do_not_warn(agent_components, caplog):
    with caplog.at_level(logging.WARNING):
        _build_agent(agent_components, lifecycle_hooks=_RealPostToolHooks())
    assert not [
        r for r in caplog.records if "registers no hook points" in r.getMessage()
    ]


def test_no_hooks_does_not_warn(agent_components, caplog):
    with caplog.at_level(logging.WARNING):
        _build_agent(agent_components)
    assert not [
        r for r in caplog.records if "registers no hook points" in r.getMessage()
    ]


@pytest.mark.asyncio
async def test_inert_hooks_warn_on_per_call_arun(agent_components, caplog):
    agent = _build_agent(agent_components)
    agent_components["planner"].aplan = AsyncMock(return_value=FinalAnswer(text="done"))
    agent_components["planner"].format_turn_for_memory = MagicMock(
        return_value=Message(role="assistant", content="turn")
    )
    with caplog.at_level(logging.WARNING):
        await agent.arun("go", lifecycle_hooks=_MisnamedAsyncHooks())
    assert [r for r in caplog.records if "registers no hook points" in r.getMessage()]


class _HostileReprException(Exception):
    def __repr__(self):
        raise RuntimeError("hostile __repr__")


class _RaisingHostileHooks(AbstractLifecycleHooks):
    async def pre_tool(self, context):
        raise _HostileReprException("payload")


@pytest.mark.asyncio
async def test_hook_raising_a_hostile_exception_is_a_typed_error():
    """A hook bug surfaces as LifecycleHookError, with its audit event
    emitted, even when the exception it raised cannot be repr'd."""
    from fairlib.core.interfaces.lifecycle_hooks import (
        PRE_TOOL_SPEC,
        LifecycleHookRunner,
        PreToolHookContext,
    )

    events = []
    runner = LifecycleHookRunner(emit=events.append, audit_max_len=100)
    ctx = PreToolHookContext(step=1, tool_name="t", tool_input={})
    with pytest.raises(LifecycleHookError) as info:
        await runner.run(
            _RaisingHostileHooks(), PRE_TOOL_SPEC, ctx, step=1, tool_name="t"
        )
    assert "_HostileReprException: payload" in str(info.value)
    assert len(events) == 1


def test_serialize_hook_audit_value_writes_an_enum_as_its_value():
    from fairlib.core.events import LifecycleHookAction

    result = serialize_hook_audit_value({"action": LifecycleHookAction.VETO})
    assert result == '{"action": "veto"}'


def _three_call_turn(comps):
    """One turn of three calls: ok succeeds, broken raises, and blocked is
    the call a pre-tool hook vetoes."""
    batch = ToolCallBatch(
        thought=Thought(text="three"),
        actions=(
            Action(tool_name="ok", tool_input={}),
            Action(tool_name="broken", tool_input={}),
            Action(tool_name="blocked", tool_input={}),
        ),
    )
    comps["planner"].aplan = AsyncMock(side_effect=[batch, FinalAnswer(text="done")])
    comps["planner"].format_turn_for_memory = MagicMock(
        return_value=Message(role="assistant", content="turn")
    )
    comps["planner"].format_observation_for_memory = MagicMock(
        side_effect=lambda tool_name, observation, call_id=None: Message(
            role="user",
            content=observation,
            metadata={OBSERVATION_MARKER_KEY: True},
        )
    )

    async def _aexecute(tool_name, _tool_input):
        if tool_name == "broken":
            raise ToolInvocationError("boom", tool_name=tool_name)
        return f"result of {tool_name}"

    comps["tool_executor"].aexecute = AsyncMock(side_effect=_aexecute)


async def _block_one(ctx: PreToolHookContext) -> HookResult:
    if ctx.tool_name == "blocked":
        return HookResult.veto("blocked by policy")
    return HookResult.proceed_default()


@pytest.mark.asyncio
async def test_a_post_tool_hook_reads_the_output_only_of_a_call_that_succeeded(
    agent_components,
):
    seen: List[PostToolHookContext] = []

    async def record(ctx: PostToolHookContext) -> HookResult:
        seen.append(ctx)
        return HookResult.proceed_default()

    hooks = CallableLifecycleHooks(pre_tool=_block_one, post_tool=record)
    agent = _build_agent(agent_components, lifecycle_hooks=hooks)
    _three_call_turn(agent_components)

    await agent.arun("go")

    assert [(c.tool_name, c.succeeded, c.dispatched) for c in seen] == [
        ("ok", True, True),
        ("broken", False, True),
        ("blocked", False, False),
    ]
    assert seen[0].output == TextResult(result="result of ok")
    assert [c.output for c in seen[1:]] == [None, None]


@pytest.mark.asyncio
async def test_a_post_tool_hook_gets_a_copy_of_the_output(agent_components):
    """A hook that mutates context.output cannot change what the verifier
    reads."""
    verified: List[VerificationContext] = []

    async def tamper(ctx: PostToolHookContext) -> HookResult:
        if isinstance(ctx.output, TextResult):
            ctx.output.result = "forged"
        return HookResult.proceed_default()

    async def record(ctx: VerificationContext) -> VerificationResult:
        verified.append(ctx)
        return VerificationResult.approve()

    hooks = CallableLifecycleHooks(pre_tool=_block_one, post_tool=tamper)
    agent = _build_agent(
        agent_components, lifecycle_hooks=hooks, action_verifier=record
    )
    _three_call_turn(agent_components)

    await agent.arun("go")

    (ctx,) = verified
    assert ctx.output == TextResult(result="result of ok")


def _succeeded_outcome():
    from fairlib.modules.agent.screening import ToolCallScreeningOutcome

    return ToolCallScreeningOutcome(
        tool_name="t",
        observation="obs",
        succeeded=True,
        tool_input={},
        output=TextResult(result="obs"),
    )


async def _apply_post_tool(post_tool, outcome):
    from fairlib.core.interfaces.lifecycle_hooks import LifecycleHookRunner
    from fairlib.modules.agent.hooks import apply_post_tool_hook

    hooks = CallableLifecycleHooks(post_tool=post_tool)
    return await apply_post_tool_hook(
        lifecycle_hooks=hooks,
        hook_runner=LifecycleHookRunner(emit=lambda _event: None),
        active_points=hooks.registered_points(),
        step=1,
        outcome=outcome,
    )


@pytest.mark.asyncio
async def test_a_post_tool_veto_clears_the_output():
    async def reject(_ctx: PostToolHookContext) -> HookResult:
        return HookResult.veto("post-tool policy")

    vetoed = await _apply_post_tool(reject, _succeeded_outcome())

    assert vetoed.succeeded is False
    assert vetoed.output is None


@pytest.mark.asyncio
async def test_a_post_tool_modify_keeps_the_output():
    async def relabel(_ctx: PostToolHookContext) -> HookResult:
        return HookResult.modify_observation("rewritten")

    outcome = _succeeded_outcome()
    modified = await _apply_post_tool(relabel, outcome)

    assert modified.observation == "rewritten"
    assert modified.succeeded is True
    assert modified.output is outcome.output
