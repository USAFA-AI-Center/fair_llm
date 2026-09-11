import asyncio
from typing import List
from unittest.mock import AsyncMock, MagicMock

import pytest

from fairlib import ToolCallPostEvent, ToolCallPreEvent
from fairlib.core.errors import ToolInvocationError
from fairlib.core.interfaces.executor import ToolCallResult
from fairlib.core.interfaces.tools import (
    AbstractTool,
    SideEffect,
    StringInput,
    TextResult,
    ToolOutput,
)
from fairlib.core.message import Action, FinalAnswer, Message, Thought, ToolCallBatch
from fairlib.core.tool_observations import synthetic_tool_observation
from fairlib.modules.action.executor import ToolExecutor
from fairlib.modules.action.tools.registry import ToolRegistry
from fairlib.modules.security.basic_security_manager import BasicSecurityManager


def test_synthetic_observation_format():
    obs = synthetic_tool_observation("calc", "denied by policy")
    assert "calc" in obs
    assert "denied by policy" in obs
    assert "synthetic result" in obs.lower()


class _NoneRenderOutput(ToolOutput):
    def render(self):  # deliberate Liskov violation for a misbehaving tool double
        return None


class _NoneRenderTool(AbstractTool):
    name = "null_render"
    description = "Returns a ToolOutput whose render() is None."
    input_schema = StringInput
    output_schema = TextResult
    side_effect = SideEffect.READ_ONLY

    async def acall(self, tool_input: StringInput) -> ToolOutput:
        return _NoneRenderOutput()


def _executor_with(*tools) -> ToolExecutor:
    registry = ToolRegistry()
    for tool in tools:
        registry.register_tool(tool)
    return ToolExecutor(registry, BasicSecurityManager())


def test_executor_none_render_raises_typed_failure():
    ex = _executor_with(_NoneRenderTool())
    with pytest.raises(ToolInvocationError) as excinfo:
        asyncio.run(ex.aexecute("null_render", "hello"))
    assert "synthetic result" in str(excinfo.value).lower()
    assert excinfo.value.tool_name == "null_render"


def test_executor_batch_none_render_marks_failure():
    ex = _executor_with(_NoneRenderTool())
    results = asyncio.run(
        ex.aexecute_batch([Action(tool_name="null_render", tool_input={"input": "hi"})])
    )
    assert len(results) == 1
    assert "synthetic result" in results[0].observation.lower()
    assert results[0].succeeded is False


@pytest.mark.asyncio
async def test_agent_applies_synthetic_when_aexecute_returns_none(
    mock_components, build_agent
):
    agent = build_agent(mock_components)
    post_events: List[ToolCallPostEvent] = []
    agent.events.subscribe(ToolCallPostEvent, post_events.append)

    thought = Thought(text="Use the tool.")
    action = Action(tool_name="calc", tool_input={"x": 1})
    mock_components["planner"].aplan = AsyncMock(
        side_effect=[
            ToolCallBatch(thought=thought, actions=(action,)),
            FinalAnswer(text="Done."),
        ]
    )
    mock_components["planner"].format_turn_for_memory = MagicMock(
        return_value=Message(role="assistant", content="turn")
    )
    mock_components["planner"].format_observation_for_memory = MagicMock(
        side_effect=lambda tool_name, observation, call_id=None: Message(
            role="tool", content=observation
        )
    )
    mock_components["tool_executor"].aexecute = AsyncMock(return_value=None)

    result = await agent.arun("compute")
    assert result == "Done."

    assert post_events
    observation = post_events[0].observation
    assert isinstance(observation, str)
    assert observation.startswith("Error in tool")
    assert "synthetic result" in observation.lower()
    assert post_events[0].succeeded is False

    memory_calls = [
        call.args[0].content
        for call in mock_components["memory"].add_message.call_args_list
        if isinstance(call.args[0], Message)
    ]
    assert any("synthetic result" in c.lower() for c in memory_calls)


@pytest.mark.asyncio
async def test_agent_batch_applies_synthetic_when_observation_is_none(
    mock_components, build_agent
):
    mock_components["tool_executor"].event_bus = None
    agent = build_agent(mock_components)
    post_events: List[ToolCallPostEvent] = []
    agent.events.subscribe(ToolCallPostEvent, post_events.append)

    batch = ToolCallBatch(
        thought=Thought(text="Use the tools."),
        actions=(
            Action(tool_name="calc", tool_input={"x": 1}),
            Action(tool_name="calc_b", tool_input={"x": 2}),
        ),
    )
    mock_components["planner"].aplan = AsyncMock(
        side_effect=[batch, FinalAnswer(text="Done.")]
    )
    mock_components["planner"].format_turn_for_memory = MagicMock(
        return_value=Message(role="assistant", content="turn")
    )
    mock_components["planner"].format_observation_for_memory = MagicMock(
        side_effect=lambda tool_name, observation, call_id=None: Message(
            role="tool", content=observation
        )
    )
    broken_result = ToolCallResult(
        tool_name="calc",
        observation=None,  # type: ignore[arg-type]
        succeeded=True,
        side_effect=SideEffect.READ_ONLY,
    )
    ok_result = ToolCallResult(
        tool_name="calc_b",
        observation="ok",
        succeeded=True,
        side_effect=SideEffect.READ_ONLY,
    )

    async def _emitting_batch(calls, *, step=None, call_indices=None, **_kw):
        results = [broken_result, ok_result]
        # The executor owns tool-event emission; emulate it on the agent's bus
        # so the batch turn is observable, then let the agent guard normalize
        # the broken result on the committed record.
        for i, call in enumerate(calls):
            agent.events.emit(
                ToolCallPreEvent(
                    step=step,
                    tool_name=call.tool_name,
                    tool_input=call.tool_input,
                    call_index=i,
                )
            )
        for i, (call, res) in enumerate(zip(calls, results)):
            agent.events.emit(
                ToolCallPostEvent(
                    step=step,
                    tool_name=res.tool_name,
                    tool_input=call.tool_input,
                    succeeded=res.succeeded,
                    observation=res.observation,
                    call_index=i,
                    error=res.error,
                )
            )
        return results

    mock_components["tool_executor"].aexecute_batch = AsyncMock(
        side_effect=_emitting_batch
    )

    result = await agent.arun("compute")
    assert result == "Done."

    # The executor emitted a post for every call (emission moved to the
    # executor); the agent's guard turns the None observation into a synthetic
    # failure on the committed record, which is the observable contract now.
    assert [e.tool_name for e in post_events] == ["calc", "calc_b"]
    committed = [
        call.args[0].content
        for call in mock_components["memory"].add_message.call_args_list
        if isinstance(call.args[0], Message) and call.args[0].role == "tool"
    ]
    calc_obs = committed[0]
    assert calc_obs.startswith("Error in tool")
    assert "synthetic result" in calc_obs.lower()
