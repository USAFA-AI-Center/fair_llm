from typing import List
from unittest.mock import AsyncMock, MagicMock

import pytest

from fairlib.core.errors import LifecycleHookError
from fairlib.core.event_bus import AgentEventBus
from fairlib.core.events import (
    LifecycleHookAction,
    LifecycleHookEvent,
    LifecycleHookPoint,
)
from fairlib.core.interfaces.executor import AbstractToolExecutor
from fairlib.core.interfaces.lifecycle_hooks import (
    AbstractLifecycleHooks,
    CallableLifecycleHooks,
    HookResult,
    PostToolHookContext,
    PreModelHookContext,
    PreToolHookContext,
)
from fairlib.core.interfaces.llm import AbstractChatModel
from fairlib.core.interfaces.planner import AbstractPlanner
from fairlib.core.message import Action, FinalAnswer, Message, Thought
from fairlib.modules.agent.simple_agent import SimpleAgent


def test_hook_result_defaults():
    result = HookResult.proceed_default()
    assert result.proceed is True
    assert result.reason == ""
    veto = HookResult.veto("policy")
    assert veto.proceed is False
    assert veto.reason == "policy"


@pytest.fixture
def agent_components():
    memory = MagicMock()
    memory.aget_history = AsyncMock(return_value=[])
    memory.add_message = MagicMock()
    return {
        "planner": MagicMock(spec=AbstractPlanner),
        "tool_executor": MagicMock(spec=AbstractToolExecutor),
        "memory": memory,
        "llm": MagicMock(spec=AbstractChatModel),
    }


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
        side_effect=[(thought, action), FinalAnswer(text="done")]
    )
    agent_components["planner"].format_turn_for_memory = MagicMock(
        return_value=Message(role="assistant", content="turn")
    )
    agent_components["planner"].format_observation_for_memory = MagicMock(
        side_effect=lambda tool_name, observation, call_id=None: Message(
            role="tool", content=observation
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
        for e in events
    )


@pytest.mark.asyncio
async def test_pre_tool_veto_skips_executor(agent_components):
    async def block_dangerous(ctx: PreToolHookContext) -> HookResult:
        if ctx.tool_name == "dangerous_tool":
            return HookResult.veto("blocked by policy")
        return HookResult.proceed_default()

    hooks = CallableLifecycleHooks(pre_tool=block_dangerous)
    agent = _build_agent(agent_components, lifecycle_hooks=hooks)
    events: List[LifecycleHookEvent] = []
    agent.events.subscribe(LifecycleHookEvent, events.append)

    thought = Thought(text="run")
    action = Action(tool_name="dangerous_tool", tool_input={"x": 1})
    agent_components["planner"].aplan = AsyncMock(
        side_effect=[(thought, action), FinalAnswer(text="done")]
    )
    agent_components["planner"].format_turn_for_memory = MagicMock(
        return_value=Message(role="assistant", content="turn")
    )
    agent_components["planner"].format_observation_for_memory = MagicMock(
        side_effect=lambda tool_name, observation, call_id=None: Message(
            role="tool", content=observation
        )
    )
    agent_components["tool_executor"].aexecute = AsyncMock(return_value="never")

    await agent.arun("run")
    agent_components["tool_executor"].aexecute.assert_not_awaited()
    memory_contents = [
        call.args[0].content
        for call in agent_components["memory"].add_message.call_args_list
        if isinstance(call.args[0], Message) and call.args[0].role == "tool"
    ]
    assert any("blocked by policy" in content for content in memory_contents)
    assert any(
        e.hook_point == LifecycleHookPoint.PRE_TOOL
        and e.action == LifecycleHookAction.VETO
        for e in events
    )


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
        side_effect=[(thought, action), FinalAnswer(text="done")]
    )
    agent_components["planner"].format_turn_for_memory = MagicMock(
        return_value=Message(role="assistant", content="turn")
    )
    agent_components["planner"].format_observation_for_memory = MagicMock(
        side_effect=lambda tool_name, observation, call_id=None: Message(
            role="tool", content=observation
        )
    )
    agent_components["tool_executor"].aexecute = AsyncMock(return_value="result 4")

    await agent.arun("compute")
    memory_contents = [
        call.args[0].content
        for call in agent_components["memory"].add_message.call_args_list
        if isinstance(call.args[0], Message) and call.args[0].role == "tool"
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

    agent_components["planner"].aplan = AsyncMock(
        return_value=FinalAnswer(text="done")
    )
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
    agent_components["planner"].aplan = AsyncMock(return_value=(thought, action))
    agent_components["planner"].format_turn_for_memory = MagicMock(
        return_value=Message(role="assistant", content="turn")
    )
    agent_components["tool_executor"].aexecute = AsyncMock(return_value="result 2")

    with pytest.raises(LifecycleHookError) as excinfo:
        await agent.arun("compute")
    assert excinfo.value.hook_point == LifecycleHookPoint.PRE_TOOL.value


@pytest.mark.asyncio
async def test_no_hooks_observation_path_matches_baseline(agent_components):
    observation = "result 42"
    thought = Thought(text="compute")
    action = Action(tool_name="calc", tool_input={"expr": "40+2"})

    def _wire():
        agent_components["planner"].aplan = AsyncMock(
            side_effect=[(thought, action), FinalAnswer(text="done")]
        )
        agent_components["planner"].format_turn_for_memory = MagicMock(
            return_value=Message(role="assistant", content="turn")
        )
        agent_components["planner"].format_observation_for_memory = MagicMock(
            side_effect=lambda tool_name, observation, call_id=None: Message(
                role="tool", content=observation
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
        if isinstance(call.args[0], Message) and call.args[0].role == "tool"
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
        if isinstance(call.args[0], Message) and call.args[0].role == "tool"
    ]

    assert baseline_obs == no_hooks_obs == [observation]
    assert events == []


class _StubLifecycleHooks(AbstractLifecycleHooks):
    async def pre_tool(self, context: PreToolHookContext) -> HookResult:
        return HookResult.proceed_default()


def test_stub_lifecycle_hooks_satisfies_abstract_contract():
    hooks = _StubLifecycleHooks()
    assert isinstance(hooks, AbstractLifecycleHooks)
