import asyncio
from typing import List
from unittest.mock import AsyncMock, MagicMock

import pytest

from fairlib.core.errors import ActionVerificationError
from fairlib.core.events import ActionVerificationEvent
from fairlib.core.interfaces.action_verifier import (
    AbstractActionVerifier,
    CallableActionVerifier,
    VerificationContext,
    VerificationResult,
)
from fairlib.core.interfaces.executor import AbstractToolExecutor, ToolCallResult
from fairlib.core.interfaces.llm import AbstractChatModel
from fairlib.core.interfaces.planner import AbstractPlanner
from fairlib.core.interfaces.tools import SideEffect
from fairlib.core.message import Action, FinalAnswer, Message, Thought, ToolCallBatch
from fairlib.modules.agent.simple_agent import SimpleAgent


def test_verification_result_factories():
    assert VerificationResult.approve().passed is True
    assert VerificationResult.approve().feedback == ""
    rejected = VerificationResult.reject("fix the output")
    assert rejected.passed is False
    assert rejected.feedback == "fix the output"


@pytest.mark.asyncio
async def test_callable_action_verifier_wraps_async_callable():
    async def rule(ctx: VerificationContext) -> VerificationResult:
        if any(ch.isdigit() for ch in ctx.observation):
            return VerificationResult.approve()
        return VerificationResult.reject("observation must contain a digit")

    verifier = CallableActionVerifier(rule)
    approved = await verifier.averify(
        VerificationContext(
            step=0,
            tool_name="calc",
            tool_input={"x": 1},
            observation="result is 42",
            succeeded=True,
        )
    )
    rejected = await verifier.averify(
        VerificationContext(
            step=0,
            tool_name="calc",
            tool_input={"x": 1},
            observation="no numbers here",
            succeeded=True,
        )
    )
    assert approved.passed is True
    assert rejected.passed is False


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
async def test_agent_appends_verification_feedback_on_reject(agent_components):
    async def require_digit(ctx: VerificationContext) -> VerificationResult:
        if any(ch.isdigit() for ch in ctx.observation):
            return VerificationResult.approve()
        return VerificationResult.reject("include a numeric result")

    agent = _build_agent(agent_components, action_verifier=require_digit)
    events: List[ActionVerificationEvent] = []
    agent.events.subscribe(ActionVerificationEvent, events.append)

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
    agent_components["tool_executor"].aexecute = AsyncMock(
        return_value="plain words only"
    )

    result = await agent.arun("compute")
    assert result == "done"
    assert len(events) == 1
    assert events[0].passed is False
    assert "numeric result" in events[0].feedback

    memory_contents = [
        call.args[0].content
        for call in agent_components["memory"].add_message.call_args_list
        if isinstance(call.args[0], Message)
    ]
    assert any("Verification failed:" in content for content in memory_contents)
    assert any(content.startswith("plain words only") for content in memory_contents)


@pytest.mark.asyncio
async def test_agent_leaves_observation_unchanged_when_verifier_passes(
    agent_components,
):
    async def always_pass(ctx: VerificationContext) -> VerificationResult:
        return VerificationResult.approve()

    agent = _build_agent(agent_components, action_verifier=always_pass)
    events: List[ActionVerificationEvent] = []
    agent.events.subscribe(ActionVerificationEvent, events.append)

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
    assert len(events) == 1
    assert events[0].passed is True

    memory_contents = [
        call.args[0].content
        for call in agent_components["memory"].add_message.call_args_list
        if isinstance(call.args[0], Message)
    ]
    assert "result 4" in memory_contents
    assert not any("Verification failed:" in content for content in memory_contents)


@pytest.mark.asyncio
async def test_agent_batch_verifies_each_succeeded_outcome(agent_components):
    calls = []

    async def track_calls(ctx: VerificationContext) -> VerificationResult:
        calls.append(ctx.tool_name)
        return VerificationResult.approve()

    agent_components["tool_executor"].event_bus = None
    agent = _build_agent(agent_components, action_verifier=track_calls)

    batch = ToolCallBatch(
        thought=Thought(text="two reads"),
        actions=(
            Action(tool_name="read_a", tool_input="x"),
            Action(tool_name="read_b", tool_input="y"),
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
            role="tool", content=observation
        )
    )
    agent_components["tool_executor"].aexecute_batch = AsyncMock(
        return_value=[
            ToolCallResult(
                tool_name="read_a",
                observation="value 1",
                succeeded=True,
                side_effect=SideEffect.READ_ONLY,
            ),
            ToolCallResult(
                tool_name="read_b",
                observation="value 2",
                succeeded=True,
                side_effect=SideEffect.READ_ONLY,
            ),
        ]
    )

    await agent.arun("go")
    assert calls == ["read_a", "read_b"]


@pytest.mark.asyncio
async def test_action_verifier_error_aborts_run(agent_components):
    async def broken(_ctx: VerificationContext) -> VerificationResult:
        raise RuntimeError("verifier bug")

    agent = _build_agent(agent_components, action_verifier=broken)
    thought = Thought(text="compute")
    action = Action(tool_name="calc", tool_input={"expr": "1+1"})
    agent_components["planner"].aplan = AsyncMock(return_value=(thought, action))
    agent_components["planner"].format_turn_for_memory = MagicMock(
        return_value=Message(role="assistant", content="turn")
    )
    agent_components["tool_executor"].aexecute = AsyncMock(return_value="result 2")

    with pytest.raises(ActionVerificationError) as excinfo:
        await agent.arun("compute")
    assert excinfo.value.tool_name == "calc"
    assert excinfo.value.step == 0


@pytest.mark.asyncio
async def test_verifier_cannot_mutate_tool_input_used_by_loop_guard(
    agent_components,
):
    """VerificationContext.tool_input is a deepcopy; in-place mutation is safe."""
    captured = {}

    async def mutate(ctx: VerificationContext) -> VerificationResult:
        captured["tool_input"] = ctx.tool_input
        if isinstance(ctx.tool_input, dict):
            ctx.tool_input["expr"] = "mutated"
        return VerificationResult.approve()

    agent = _build_agent(agent_components, action_verifier=mutate)
    thought = Thought(text="compute")
    original_input = {"expr": "1+1"}
    action = Action(tool_name="calc", tool_input=original_input)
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
    assert original_input == {"expr": "1+1"}
    assert captured["tool_input"]["expr"] == "mutated"


class _StubActionVerifier(AbstractActionVerifier):
    async def averify(self, context: VerificationContext) -> VerificationResult:
        return VerificationResult.approve()


def test_stub_action_verifier_satisfies_abstract_contract():
    verifier = _StubActionVerifier()
    result = asyncio.run(
        verifier.averify(
            VerificationContext(
                step=0,
                tool_name="demo",
                tool_input={},
                observation="ok",
                succeeded=True,
            )
        )
    )
    assert isinstance(verifier, AbstractActionVerifier)
    assert result.passed is True
