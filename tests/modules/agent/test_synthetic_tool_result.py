# <NOT_REVIEWED>
import asyncio
from typing import List
from unittest.mock import AsyncMock, MagicMock

import pytest

from fairlib import ToolCallPostEvent, ToolCallPreEvent
from fairlib.core.errors import ToolInvocationError
from fairlib.core.interfaces.tools import AbstractTool
from fairlib.core.message import (
    Action,
    FinalAnswer,
    Message,
    Provenance,
    Thought,
    ToolCallBatch,
)
from fairlib.core.session_log import TranscriptView
from fairlib.core.tool_executor import ToolExecutor
from fairlib.core.tool_observations import synthetic_tool_observation
from fairlib.core.tool_registry import ToolRegistry
from fairlib.core.types import (
    SideEffect,
    StringInput,
    TextResult,
    ToolCallContext,
    ToolCallResult,
    ToolOutput,
)
from tests.dispatching import dispatch_batch, dispatch_one


def test_a_call_that_never_ran_says_so_and_that_no_result_exists():
    obs = synthetic_tool_observation("calc", "denied by policy", dispatched=False)
    assert obs == (
        "Tool 'calc' did not run: denied by policy. "
        "There is no result from it; do not state or guess one."
    )


def test_a_dispatched_call_without_a_result_says_no_result_exists():
    obs = synthetic_tool_observation("calc", "result withheld", dispatched=True)
    assert obs == (
        "Tool 'calc' gave no result: result withheld. "
        "There is no result from it; do not state or guess one."
    )


def test_the_observation_never_describes_history_plumbing():
    for dispatched in (True, False):
        obs = synthetic_tool_observation("calc", "why", dispatched=dispatched)
        assert "pairing" not in obs
        assert "synthetic" not in obs.lower()


class _NoneRenderOutput(ToolOutput):
    def render(self):  # deliberate Liskov violation for a misbehaving tool double
        return None


class _NoneRenderTool(AbstractTool):
    name = "null_render"
    description = "Returns a ToolOutput whose render() is None."
    input_schema = StringInput
    output_schema = _NoneRenderOutput
    side_effect = SideEffect.READ_ONLY

    async def acall(
        self, tool_input: StringInput, context: ToolCallContext
    ) -> ToolOutput:
        return _NoneRenderOutput()


def _executor_with(*tools) -> ToolExecutor:
    registry = ToolRegistry()
    for tool in tools:
        registry.register_tool(tool)
    return ToolExecutor(registry)


def test_executor_none_render_raises_typed_failure():
    ex = _executor_with(_NoneRenderTool())
    with pytest.raises(ToolInvocationError) as excinfo:
        asyncio.run(dispatch_one(ex, "null_render", {"input": "hello"}))
    assert "no result from it" in str(excinfo.value).lower()
    assert "Tool 'null_render' gave no result" in str(excinfo.value)
    assert excinfo.value.tool_name == "null_render"


def test_executor_batch_none_render_marks_failure():
    ex = _executor_with(_NoneRenderTool())
    results = asyncio.run(
        dispatch_batch(
            ex, [Action(tool_name="null_render", tool_input={"input": "hi"})]
        )
    )
    assert len(results) == 1
    assert "no result from it" in results[0].observation.lower()
    assert "Tool 'null_render' gave no result" in results[0].observation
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
    mock_components["planner"].render_step = MagicMock(
        return_value=Message.assistant("turn")
    )
    mock_components["planner"].render_observation = MagicMock(
        side_effect=lambda tool_name, observation, call_id=None: Message.user(
            observation, provenance=Provenance.OBSERVATION
        )
    )
    mock_components["tool_executor"].aexecute = AsyncMock(return_value=None)

    result = await agent.arun("compute")
    assert result == "Done."

    assert post_events
    observation = post_events[0].observation
    assert isinstance(observation, str)
    assert observation.startswith("Error in tool")
    assert "no result from it" in observation.lower()
    assert "Tool 'calc' gave no result" in observation
    assert post_events[0].succeeded is False

    memory_calls = [
        message.text
        for message in TranscriptView(
            mock_components["session_log"], mock_components["planner"]
        ).messages
    ]
    assert any("no result from it" in c.lower() for c in memory_calls)


@pytest.mark.asyncio
async def test_agent_batch_applies_synthetic_when_observation_is_none(
    mock_components, build_agent
):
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
    mock_components["planner"].render_step = MagicMock(
        return_value=Message.assistant("turn")
    )
    mock_components["planner"].render_observation = MagicMock(
        side_effect=lambda tool_name, observation, call_id=None: Message.user(
            observation, provenance=Provenance.OBSERVATION
        )
    )
    broken_result = ToolCallResult(
        tool_name="calc",
        observation=None,  # type: ignore[arg-type]
        succeeded=True,
        side_effect=SideEffect.READ_ONLY,
        output=TextResult(result=""),
    )
    ok_result = ToolCallResult(
        tool_name="calc_b",
        observation="ok",
        succeeded=True,
        side_effect=SideEffect.READ_ONLY,
        output=TextResult(result="ok"),
    )

    async def _emitting_batch(calls, *, step=None, call_indices=None, **_kw):
        results = [broken_result, ok_result]
        # The executor owns tool-event emission; emulate it on the agent's bus
        # so the batch turn is observable, then let the agent guard normalize
        # the broken result on the committed record.
        for i, call in enumerate(calls):
            agent.events.emit(
                ToolCallPreEvent(
                    run_id="run-0",
                    call_id="call-0",
                    step=step,
                    tool_name=call.tool_name,
                    tool_input=call.tool_input,
                    call_index=i,
                )
            )
        for i, (call, res) in enumerate(zip(calls, results)):
            agent.events.emit(
                ToolCallPostEvent(
                    run_id="run-0",
                    call_id="call-0",
                    step=step,
                    tool_name=res.tool_name,
                    tool_input=call.tool_input,
                    succeeded=res.succeeded,
                    observation=res.observation,
                    call_index=i,
                    error=res.error,
                    output=res.output,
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
        message.text
        for message in TranscriptView(
            mock_components["session_log"], mock_components["planner"]
        ).messages
        if message.provenance is Provenance.OBSERVATION
    ]
    calc_obs = committed[0]
    assert calc_obs.startswith("Error in tool")
    assert "no result from it" in calc_obs.lower()
    assert "Tool 'calc' gave no result" in calc_obs
