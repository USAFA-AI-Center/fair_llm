"""Opt-in retry of retryable tool failures within a planner turn."""

import asyncio
from typing import List

import pytest
from unittest.mock import AsyncMock

from fairlib.core.errors import ToolInvocationError
from fairlib.core.events import ToolCallRetryEvent
from fairlib.core.interfaces.executor import ToolCallResult
from fairlib.core.interfaces.tools import SideEffect
from fairlib.core.message import Action, FinalAnswer, Thought, ToolCallBatch


def _retryable_failure(tool_name: str = "flaky") -> ToolCallResult:
    error = ToolInvocationError(
        "timed out",
        tool_name=tool_name,
        kind=ToolInvocationError.Kind.TIMEOUT,
    )
    return ToolCallResult(
        tool_name=tool_name,
        observation=error.render_observation(),
        succeeded=False,
        side_effect=SideEffect.READ_ONLY,
        error=error,
    )


def _success(tool_name: str = "flaky", observation: str = "ok") -> ToolCallResult:
    return ToolCallResult(
        tool_name=tool_name,
        observation=observation,
        succeeded=True,
        side_effect=SideEffect.READ_ONLY,
    )


def test_agent_default_max_tool_retries_disables_retry(mock_components, build_agent):
    agent = build_agent(mock_components)
    assert agent.max_tool_retries == 0

    action = Action(tool_name="flaky", tool_input="x")
    mock_components["planner"].aplan = AsyncMock(
        side_effect=[
            ToolCallBatch(thought=Thought(text="try"), actions=(action,)),
            FinalAnswer(text="done"),
        ]
    )
    mock_components["tool_executor"].aexecute_batch = AsyncMock(
        return_value=[_retryable_failure()]
    )

    result = asyncio.run(agent.arun("go"))

    assert result == "done"
    assert mock_components["tool_executor"].aexecute_batch.await_count == 1


def test_agent_retry_exhaustion_keeps_final_failure(mock_components, build_agent):
    agent = build_agent(mock_components, max_tool_retries=1)
    action = Action(tool_name="flaky", tool_input="x")

    mock_components["planner"].aplan = AsyncMock(
        side_effect=[
            ToolCallBatch(thought=Thought(text="try"), actions=(action,)),
            FinalAnswer(text="done"),
        ]
    )
    mock_components["tool_executor"].aexecute_batch = AsyncMock(
        side_effect=[[_retryable_failure()], [_retryable_failure()]]
    )

    result = asyncio.run(agent.arun("go"))

    assert result == "done"
    assert mock_components["tool_executor"].aexecute_batch.await_count == 2


def test_agent_retries_external_read_side_effect(mock_components, build_agent):
    agent = build_agent(mock_components, max_tool_retries=1)
    action = Action(tool_name="fetch", tool_input="https://example.com")
    error = ToolInvocationError(
        "timed out",
        tool_name="fetch",
        kind=ToolInvocationError.Kind.TIMEOUT,
    )
    fail_result = ToolCallResult(
        tool_name="fetch",
        observation=error.render_observation(),
        succeeded=False,
        side_effect=SideEffect.EXTERNAL_READ,
        error=error,
    )

    mock_components["planner"].aplan = AsyncMock(
        side_effect=[
            ToolCallBatch(thought=Thought(text="try"), actions=(action,)),
            FinalAnswer(text="done"),
        ]
    )
    mock_components["tool_executor"].aexecute_batch = AsyncMock(
        side_effect=[[fail_result], [_success("fetch")]]
    )

    result = asyncio.run(agent.arun("go"))

    assert result == "done"
    assert mock_components["tool_executor"].aexecute_batch.await_count == 2


@pytest.mark.asyncio
async def test_agent_honors_retry_after_before_redispatch(
    real_memory_components, build_agent, monkeypatch
):
    sleeps: list[float] = []

    async def fake_sleep(seconds: float) -> None:
        sleeps.append(seconds)

    monkeypatch.setattr(asyncio, "sleep", fake_sleep)

    agent = build_agent(real_memory_components, max_tool_retries=1)
    action = Action(tool_name="flaky", tool_input="x")
    failure = _retryable_failure()
    failure.error.retry_after = 0.25

    real_memory_components["planner"].aplan = AsyncMock(
        side_effect=[
            ToolCallBatch(thought=Thought(text="try"), actions=(action,)),
            FinalAnswer(text="done"),
        ]
    )
    real_memory_components["tool_executor"].aexecute_batch = AsyncMock(
        side_effect=[[failure], [_success()]]
    )

    await agent.arun("go")

    assert sleeps == [0.25]


def test_agent_retries_retryable_tool_failure_once(mock_components, build_agent):
    agent = build_agent(mock_components, max_tool_retries=1)
    action = Action(tool_name="flaky", tool_input="x")

    mock_components["planner"].aplan = AsyncMock(
        side_effect=[
            ToolCallBatch(thought=Thought(text="try"), actions=(action,)),
            FinalAnswer(text="done"),
        ]
    )
    mock_components["tool_executor"].aexecute_batch = AsyncMock(
        side_effect=[[_retryable_failure()], [_success()]]
    )

    result = asyncio.run(agent.arun("go"))

    assert result == "done"
    assert mock_components["tool_executor"].aexecute_batch.await_count == 2


def test_agent_does_not_retry_non_retryable_failure(mock_components, build_agent):
    agent = build_agent(mock_components, max_tool_retries=1)
    action = Action(tool_name="calc", tool_input="bad")
    error = ToolInvocationError(
        "invalid input",
        tool_name="calc",
        kind=ToolInvocationError.Kind.VALIDATION,
        retryable=False,
    )
    fail_result = ToolCallResult(
        tool_name="calc",
        observation=error.render_observation(),
        succeeded=False,
        side_effect=SideEffect.READ_ONLY,
        error=error,
    )

    mock_components["planner"].aplan = AsyncMock(
        side_effect=[
            ToolCallBatch(thought=Thought(text="try"), actions=(action,)),
            FinalAnswer(text="done"),
        ]
    )
    mock_components["tool_executor"].aexecute_batch = AsyncMock(
        return_value=[fail_result]
    )

    result = asyncio.run(agent.arun("go"))

    assert result == "done"
    assert mock_components["tool_executor"].aexecute_batch.await_count == 1


def test_agent_does_not_retry_mutating_side_effect(mock_components, build_agent):
    agent = build_agent(mock_components, max_tool_retries=1)
    action = Action(tool_name="write", tool_input={"path": "x"})
    error = ToolInvocationError(
        "timed out",
        tool_name="write",
        kind=ToolInvocationError.Kind.TIMEOUT,
    )
    fail_result = ToolCallResult(
        tool_name="write",
        observation=error.render_observation(),
        succeeded=False,
        side_effect=SideEffect.MUTATING,
        error=error,
    )

    mock_components["planner"].aplan = AsyncMock(
        side_effect=[
            ToolCallBatch(thought=Thought(text="try"), actions=(action,)),
            FinalAnswer(text="done"),
        ]
    )
    mock_components["tool_executor"].aexecute_batch = AsyncMock(
        return_value=[fail_result]
    )

    result = asyncio.run(agent.arun("go"))

    assert result == "done"
    assert mock_components["tool_executor"].aexecute_batch.await_count == 1


@pytest.mark.asyncio
async def test_agent_retry_preserves_call_index_in_multi_action_turn(
    real_memory_components, build_agent
):
    retry_events: List[ToolCallRetryEvent] = []
    agent = build_agent(real_memory_components, max_tool_retries=1)
    agent.events.subscribe(ToolCallRetryEvent, retry_events.append)

    ok_action = Action(tool_name="lookup", tool_input="a")
    flaky_action = Action(tool_name="flaky", tool_input="b")
    real_memory_components["planner"].aplan = AsyncMock(
        side_effect=[
            ToolCallBatch(
                thought=Thought(text="try"),
                actions=(ok_action, flaky_action),
            ),
            FinalAnswer(text="done"),
        ]
    )
    real_memory_components["tool_executor"].aexecute_batch = AsyncMock(
        side_effect=[
            [_success("lookup"), _retryable_failure("flaky")],
            [_success("flaky")],
        ]
    )

    await agent.arun("go")

    assert len(retry_events) == 1
    assert retry_events[0].call_index == 1
    retry_call = real_memory_components["tool_executor"].aexecute_batch.await_args_list[1]
    assert retry_call.kwargs["call_indices"] == [1]


@pytest.mark.asyncio
async def test_agent_emits_tool_call_retry_event(real_memory_components, build_agent):
    events: List[ToolCallRetryEvent] = []
    agent = build_agent(real_memory_components, max_tool_retries=1)
    agent.events.subscribe(ToolCallRetryEvent, events.append)

    action = Action(tool_name="flaky", tool_input="x")
    real_memory_components["planner"].aplan = AsyncMock(
        side_effect=[
            ToolCallBatch(thought=Thought(text="try"), actions=(action,)),
            FinalAnswer(text="done"),
        ]
    )
    real_memory_components["tool_executor"].aexecute_batch = AsyncMock(
        side_effect=[[_retryable_failure()], [_success()]]
    )

    await agent.arun("go")

    assert len(events) == 1
    assert events[0].tool_name == "flaky"
    assert events[0].retry_attempt == 1
    assert events[0].max_tool_retries == 1
