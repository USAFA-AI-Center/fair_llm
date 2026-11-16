# tests/modules/agent/test_simple_agent_tool_retry.py
"""Opt-in retry of retryable tool failures within a planner turn."""

import asyncio
from typing import List, Union
from unittest.mock import AsyncMock

import pytest

from fairlib.core.errors import ToolInvocationError
from fairlib.core.event_bus import AgentEventBus
from fairlib.core.events import ToolBatchScheduledEvent, ToolCallRetryEvent
from fairlib.core.interfaces.tools import AbstractTool
from fairlib.core.message import Action, FinalAnswer, Thought, ToolCallBatch
from fairlib.core.tool_executor import ToolExecutor
from fairlib.core.tool_registry import ToolRegistry
from fairlib.core.types import (
    SideEffect,
    StringInput,
    Taint,
    TextResult,
    ToolCallContext,
    ToolCallResult,
    ToolOutput,
)

_MAX_TOOL_RETRY_AFTER_SECONDS = 60.0


def _make_flaky_tool(tool_name: str, attempts: dict[str, int]) -> AbstractTool:
    class _FlakyTool(AbstractTool):
        name = tool_name
        description = f"flaky read tool {tool_name}"
        input_schema = StringInput
        output_schema = TextResult
        side_effect = SideEffect.READ_ONLY

        async def acall(
            self, tool_input: StringInput, context: ToolCallContext
        ) -> ToolOutput:
            attempts[tool_name] = attempts.get(tool_name, 0) + 1
            if attempts[tool_name] == 1:
                raise ToolInvocationError(
                    "timed out",
                    tool_name=tool_name,
                    kind=ToolInvocationError.Kind.TIMEOUT,
                )
            return TextResult(result=f"ok-{tool_name}")

    return _FlakyTool()


def _make_ok_tool(tool_name: str) -> AbstractTool:
    class _OkTool(AbstractTool):
        name = tool_name
        description = f"ok read tool {tool_name}"
        input_schema = StringInput
        output_schema = TextResult
        side_effect = SideEffect.READ_ONLY

        async def acall(
            self, tool_input: StringInput, context: ToolCallContext
        ) -> ToolOutput:
            return TextResult(result=f"ok-{tool_name}")

    return _OkTool()


def _retryable_failure(tool_name: str = "flaky") -> ToolCallResult:
    error = ToolInvocationError(
        "timed out",
        tool_name=tool_name,
        kind=ToolInvocationError.Kind.TIMEOUT,
    )
    return ToolCallResult(
        tool_name=tool_name,
        observation=error.failure_text(),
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
        output=TextResult(result=observation),
    )


def test_agent_default_max_tool_retries_disables_retry(mock_components, build_agent):
    agent = build_agent(mock_components)
    assert agent.max_tool_retries == 0

    action = Action(tool_name="flaky", tool_input={"input": "x"})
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
    action = Action(tool_name="flaky", tool_input={"input": "x"})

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


def test_agent_does_not_retry_external_side_effect(mock_components, build_agent):
    """EXTERNAL is outcome-unknown on timeout; never auto-re-dispatch."""
    agent = build_agent(mock_components, max_tool_retries=1)
    action = Action(tool_name="probe", tool_input={"host": "slow-plc"})
    error = ToolInvocationError(
        "timed out",
        tool_name="probe",
        kind=ToolInvocationError.Kind.TIMEOUT,
    )
    fail_result = ToolCallResult(
        tool_name="probe",
        observation=error.failure_text(),
        succeeded=False,
        side_effect=SideEffect.EXTERNAL,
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


def test_agent_retries_external_read_side_effect(mock_components, build_agent):
    agent = build_agent(mock_components, max_tool_retries=1)
    action = Action(tool_name="fetch", tool_input={"input": "https://example.com"})
    error = ToolInvocationError(
        "timed out",
        tool_name="fetch",
        kind=ToolInvocationError.Kind.TIMEOUT,
    )
    fail_result = ToolCallResult(
        tool_name="fetch",
        observation=error.failure_text(),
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
    mock_components, build_agent, monkeypatch
):
    sleeps: list[float] = []
    retry_events: List[ToolCallRetryEvent] = []

    async def fake_sleep(seconds: float) -> None:
        sleeps.append(seconds)

    monkeypatch.setattr(asyncio, "sleep", fake_sleep)

    agent = build_agent(mock_components, max_tool_retries=1)
    agent.events.subscribe(ToolCallRetryEvent, retry_events.append)
    action = Action(tool_name="flaky", tool_input={"input": "x"})
    failure = _retryable_failure()
    assert failure.error is not None
    failure.error.retry_after = 0.25

    mock_components["planner"].aplan = AsyncMock(
        side_effect=[
            ToolCallBatch(thought=Thought(text="try"), actions=(action,)),
            FinalAnswer(text="done"),
        ]
    )
    mock_components["tool_executor"].aexecute_batch = AsyncMock(
        side_effect=[[failure], [_success()]]
    )

    await agent.arun("go")

    assert sleeps == [0.25]
    assert len(retry_events) == 1
    assert retry_events[0].retry_after == 0.25


@pytest.mark.asyncio
async def test_agent_clamps_retry_after_to_ceiling(
    mock_components, build_agent, monkeypatch, restore_settings_singleton
):
    import fairlib.core.config as config_mod

    config_mod.settings.limits.agent.max_tool_retry_after_seconds = (
        _MAX_TOOL_RETRY_AFTER_SECONDS
    )
    sleeps: list[float] = []

    async def fake_sleep(seconds: float) -> None:
        sleeps.append(seconds)

    monkeypatch.setattr(asyncio, "sleep", fake_sleep)

    agent = build_agent(mock_components, max_tool_retries=1)
    action = Action(tool_name="flaky", tool_input={"input": "x"})
    failure = _retryable_failure()
    assert failure.error is not None
    failure.error.retry_after = _MAX_TOOL_RETRY_AFTER_SECONDS + 30.0

    mock_components["planner"].aplan = AsyncMock(
        side_effect=[
            ToolCallBatch(thought=Thought(text="try"), actions=(action,)),
            FinalAnswer(text="done"),
        ]
    )
    mock_components["tool_executor"].aexecute_batch = AsyncMock(
        side_effect=[[failure], [_success()]]
    )

    await agent.arun("go")

    assert sleeps == [_MAX_TOOL_RETRY_AFTER_SECONDS]


@pytest.mark.asyncio
async def test_agent_ignores_non_finite_retry_after(
    mock_components, build_agent, monkeypatch
):
    sleeps: list[float] = []

    async def fake_sleep(seconds: float) -> None:
        sleeps.append(seconds)

    monkeypatch.setattr(asyncio, "sleep", fake_sleep)

    agent = build_agent(mock_components, max_tool_retries=1)
    action = Action(tool_name="flaky", tool_input={"input": "x"})
    error = ToolInvocationError(
        "timed out",
        tool_name="flaky",
        kind=ToolInvocationError.Kind.TIMEOUT,
        retry_after=float("inf"),
    )
    failure = ToolCallResult(
        tool_name="flaky",
        observation=error.failure_text(),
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
        side_effect=[[failure], [_success()]]
    )

    await agent.arun("go")

    assert sleeps == []


@pytest.mark.asyncio
async def test_agent_clamps_retry_after_before_round_max(
    mock_components, build_agent, monkeypatch
):
    sleeps: list[float] = []

    async def fake_sleep(seconds: float) -> None:
        sleeps.append(seconds)

    monkeypatch.setattr(asyncio, "sleep", fake_sleep)

    agent = build_agent(mock_components, max_tool_retries=1)
    bad = Action(tool_name="bad", tool_input={"input": "a"})
    good = Action(tool_name="good", tool_input={"input": "b"})
    bad_error = ToolInvocationError(
        "rate limited",
        tool_name="bad",
        kind=ToolInvocationError.Kind.RATE_LIMIT,
        retry_after=float("inf"),
    )
    good_error = ToolInvocationError(
        "rate limited",
        tool_name="good",
        kind=ToolInvocationError.Kind.RATE_LIMIT,
        retry_after=0.25,
    )
    bad_fail = ToolCallResult(
        tool_name="bad",
        observation=bad_error.failure_text(),
        succeeded=False,
        side_effect=SideEffect.READ_ONLY,
        error=bad_error,
    )
    good_fail = ToolCallResult(
        tool_name="good",
        observation=good_error.failure_text(),
        succeeded=False,
        side_effect=SideEffect.READ_ONLY,
        error=good_error,
    )

    mock_components["planner"].aplan = AsyncMock(
        side_effect=[
            ToolCallBatch(thought=Thought(text="try"), actions=(bad, good)),
            FinalAnswer(text="done"),
        ]
    )
    mock_components["tool_executor"].aexecute_batch = AsyncMock(
        side_effect=[
            [bad_fail, good_fail],
            [_success(tool_name="bad"), _success(tool_name="good")],
        ]
    )

    await agent.arun("go")

    assert sleeps == [0.25]


@pytest.mark.asyncio
async def test_retry_event_stamps_per_call_retry_after(
    mock_components, build_agent, monkeypatch
):
    sleeps: list[float] = []
    retry_events: List[ToolCallRetryEvent] = []

    async def fake_sleep(seconds: float) -> None:
        sleeps.append(seconds)

    monkeypatch.setattr(asyncio, "sleep", fake_sleep)
    agent = build_agent(mock_components, max_tool_retries=1)
    agent.events.subscribe(ToolCallRetryEvent, retry_events.append)

    quiet = Action(tool_name="quiet", tool_input={"input": "a"})
    loud = Action(tool_name="loud", tool_input={"input": "b"})
    quiet_error = ToolInvocationError(
        "timed out",
        tool_name="quiet",
        kind=ToolInvocationError.Kind.TIMEOUT,
    )
    loud_error = ToolInvocationError(
        "timed out",
        tool_name="loud",
        kind=ToolInvocationError.Kind.TIMEOUT,
        retry_after=45.0,
    )
    quiet_fail = ToolCallResult(
        tool_name="quiet",
        observation=quiet_error.failure_text(),
        succeeded=False,
        side_effect=SideEffect.READ_ONLY,
        error=quiet_error,
    )
    loud_fail = ToolCallResult(
        tool_name="loud",
        observation=loud_error.failure_text(),
        succeeded=False,
        side_effect=SideEffect.READ_ONLY,
        error=loud_error,
    )

    mock_components["planner"].aplan = AsyncMock(
        side_effect=[
            ToolCallBatch(thought=Thought(text="try"), actions=(quiet, loud)),
            FinalAnswer(text="done"),
        ]
    )
    mock_components["tool_executor"].aexecute_batch = AsyncMock(
        side_effect=[
            [quiet_fail, loud_fail],
            [_success("quiet"), _success("loud")],
        ]
    )

    await agent.arun("go")

    assert len(retry_events) == 2
    by_tool = {event.tool_name: event for event in retry_events}
    assert by_tool["quiet"].retry_after is None
    assert by_tool["loud"].retry_after == 45.0
    # The batch waits once, for the longest retry_after any of its calls names.
    assert sleeps == [45.0]


@pytest.mark.asyncio
async def test_retry_scheduled_event_reports_turn_batch_size_single_action(
    mock_components, build_agent
):
    attempts: dict[str, int] = {}
    bus = AgentEventBus()
    scheduled: List[ToolBatchScheduledEvent] = []
    bus.subscribe(ToolBatchScheduledEvent, scheduled.append)

    registry = ToolRegistry()
    registry.register_tool(_make_flaky_tool("flaky", attempts))
    executor = ToolExecutor(registry)
    mock_components["tool_executor"] = executor

    agent = build_agent(mock_components, max_tool_retries=1, events=bus)
    action = Action(tool_name="flaky", tool_input={"input": "x"})
    mock_components["planner"].aplan = AsyncMock(
        side_effect=[
            ToolCallBatch(thought=Thought(text="try"), actions=(action,)),
            FinalAnswer(text="done"),
        ]
    )

    await agent.arun("go")

    assert len(scheduled) == 2
    assert [event.batch_size for event in scheduled] == [1, 1]


@pytest.mark.asyncio
async def test_retry_scheduled_event_reports_turn_batch_size_partial_retry(
    mock_components, build_agent
):
    attempts: dict[str, int] = {}
    bus = AgentEventBus()
    scheduled: List[ToolBatchScheduledEvent] = []
    bus.subscribe(ToolBatchScheduledEvent, scheduled.append)

    registry = ToolRegistry()
    registry.register_tool(_make_ok_tool("lookup"))
    registry.register_tool(_make_flaky_tool("flaky", attempts))
    executor = ToolExecutor(registry)
    mock_components["tool_executor"] = executor

    agent = build_agent(mock_components, max_tool_retries=1, events=bus)
    ok_action = Action(tool_name="lookup", tool_input={"input": "a"})
    flaky_action = Action(tool_name="flaky", tool_input={"input": "b"})
    mock_components["planner"].aplan = AsyncMock(
        side_effect=[
            ToolCallBatch(
                thought=Thought(text="try"),
                actions=(ok_action, flaky_action),
            ),
            FinalAnswer(text="done"),
        ]
    )

    await agent.arun("go")

    assert len(scheduled) == 2
    assert scheduled[0].batch_size == 2
    assert scheduled[1].batch_size == 2


def test_agent_exhausts_max_tool_retries_over_multiple_rounds(
    mock_components, build_agent
):
    agent = build_agent(mock_components, max_tool_retries=2)
    action = Action(tool_name="flaky", tool_input={"input": "x"})

    mock_components["planner"].aplan = AsyncMock(
        side_effect=[
            ToolCallBatch(thought=Thought(text="try"), actions=(action,)),
            FinalAnswer(text="done"),
        ]
    )
    mock_components["tool_executor"].aexecute_batch = AsyncMock(
        side_effect=[
            [_retryable_failure()],
            [_retryable_failure()],
            [_retryable_failure()],
        ]
    )

    result = asyncio.run(agent.arun("go"))

    assert result == "done"
    assert mock_components["tool_executor"].aexecute_batch.await_count == 3


def test_agent_retries_retryable_tool_failure_once(mock_components, build_agent):
    agent = build_agent(mock_components, max_tool_retries=1)
    action = Action(tool_name="flaky", tool_input={"input": "x"})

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
    action = Action(tool_name="calc", tool_input={"input": "bad"})
    error = ToolInvocationError(
        "invalid input",
        tool_name="calc",
        kind=ToolInvocationError.Kind.VALIDATION,
        retryable=False,
    )
    fail_result = ToolCallResult(
        tool_name="calc",
        observation=error.failure_text(),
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
        observation=error.failure_text(),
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
async def test_agent_does_not_retry_when_external_sibling_already_ran(
    mock_components, build_agent
):
    agent = build_agent(mock_components, max_tool_retries=1)
    probe_action = Action(tool_name="probe_a", tool_input={"host": "slow-plc"})
    later_action = Action(tool_name="probe_b", tool_input={"host": "ok-plc"})
    probe_error = ToolInvocationError(
        "timed out",
        tool_name="probe_a",
        kind=ToolInvocationError.Kind.TIMEOUT,
    )
    probe_fail = ToolCallResult(
        tool_name="probe_a",
        observation=probe_error.failure_text(),
        succeeded=False,
        side_effect=SideEffect.EXTERNAL,
        error=probe_error,
    )
    later_ok = ToolCallResult(
        tool_name="probe_b",
        observation="open",
        succeeded=True,
        side_effect=SideEffect.EXTERNAL,
        output=TextResult(result="open"),
    )

    mock_components["planner"].aplan = AsyncMock(
        side_effect=[
            ToolCallBatch(
                thought=Thought(text="try"),
                actions=(probe_action, later_action),
            ),
            FinalAnswer(text="done"),
        ]
    )
    mock_components["tool_executor"].aexecute_batch = AsyncMock(
        return_value=[probe_fail, later_ok]
    )

    result = await agent.arun("go")

    assert result == "done"
    assert mock_components["tool_executor"].aexecute_batch.await_count == 1


@pytest.mark.asyncio
async def test_agent_does_not_retry_when_mutating_sibling_already_ran(
    mock_components, build_agent
):
    agent = build_agent(mock_components, max_tool_retries=1)
    read_action = Action(tool_name="read", tool_input={"input": "x"})
    write_action = Action(tool_name="write", tool_input={"path": "y"})
    read_error = ToolInvocationError(
        "timed out",
        tool_name="read",
        kind=ToolInvocationError.Kind.TIMEOUT,
    )
    read_fail = ToolCallResult(
        tool_name="read",
        observation=read_error.failure_text(),
        succeeded=False,
        side_effect=SideEffect.READ_ONLY,
        error=read_error,
    )
    write_ok = ToolCallResult(
        tool_name="write",
        observation="written",
        succeeded=True,
        side_effect=SideEffect.MUTATING,
        output=TextResult(result="written"),
    )

    mock_components["planner"].aplan = AsyncMock(
        side_effect=[
            ToolCallBatch(
                thought=Thought(text="try"),
                actions=(read_action, write_action),
            ),
            FinalAnswer(text="done"),
        ]
    )
    mock_components["tool_executor"].aexecute_batch = AsyncMock(
        return_value=[read_fail, write_ok]
    )

    result = await agent.arun("go")

    assert result == "done"
    assert mock_components["tool_executor"].aexecute_batch.await_count == 1


@pytest.mark.asyncio
async def test_agent_retry_preserves_call_index_in_a_batch_turn(
    mock_components, build_agent
):
    retry_events: List[ToolCallRetryEvent] = []
    agent = build_agent(mock_components, max_tool_retries=1)
    agent.events.subscribe(ToolCallRetryEvent, retry_events.append)

    ok_action = Action(tool_name="lookup", tool_input={"input": "a"})
    flaky_action = Action(tool_name="flaky", tool_input={"input": "b"})
    mock_components["planner"].aplan = AsyncMock(
        side_effect=[
            ToolCallBatch(
                thought=Thought(text="try"),
                actions=(ok_action, flaky_action),
            ),
            FinalAnswer(text="done"),
        ]
    )
    mock_components["tool_executor"].aexecute_batch = AsyncMock(
        side_effect=[
            [_success("lookup"), _retryable_failure("flaky")],
            [_success("flaky")],
        ]
    )

    await agent.arun("go")

    assert len(retry_events) == 1
    assert retry_events[0].call_index == 1
    retry_call = mock_components["tool_executor"].aexecute_batch.await_args_list[1]
    assert retry_call.kwargs["call_indices"] == [1]


@pytest.mark.asyncio
async def test_agent_emits_tool_call_retry_event(mock_components, build_agent):
    events: List[ToolCallRetryEvent] = []
    agent = build_agent(mock_components, max_tool_retries=1)
    agent.events.subscribe(ToolCallRetryEvent, events.append)

    action = Action(tool_name="flaky", tool_input={"input": "x"})
    mock_components["planner"].aplan = AsyncMock(
        side_effect=[
            ToolCallBatch(thought=Thought(text="try"), actions=(action,)),
            FinalAnswer(text="done"),
        ]
    )
    mock_components["tool_executor"].aexecute_batch = AsyncMock(
        side_effect=[[_retryable_failure()], [_success()]]
    )

    await agent.arun("go")

    assert len(events) == 1
    assert events[0].tool_name == "flaky"
    assert events[0].retry_attempt == 1
    assert events[0].max_tool_retries == 1
    assert events[0].retry_after is None


class _RaisingFloat:
    def __float__(self) -> float:
        raise RuntimeError("hostile __float__")


@pytest.mark.parametrize(
    "value, expected",
    [
        ("5", 5.0),
        ("abc", None),
        (True, None),
        (_RaisingFloat(), None),
        (float("nan"), None),
        (-1, None),
        (0.5, 0.5),
    ],
    ids=["header-string", "text", "bool", "raising-float", "nan", "negative", "plain"],
)
def test_clamp_tool_retry_after_accepts_only_a_positive_number(value, expected):
    from fairlib.modules.agent.tool_retry import clamp_tool_retry_after

    assert clamp_tool_retry_after(value) == expected


def test_an_unset_max_tool_retries_reads_the_setting(mock_components, build_agent):
    from fairlib.core.config import settings_overlay

    with settings_overlay({"tool_dispatch.max_tool_retries": 2}):
        agent = build_agent(mock_components)
    assert agent.max_tool_retries == 2


def test_an_explicit_max_tool_retries_beats_the_setting(mock_components, build_agent):
    from fairlib.core.config import settings_overlay

    with settings_overlay({"tool_dispatch.max_tool_retries": 2}):
        agent = build_agent(mock_components, max_tool_retries=0)
    assert agent.max_tool_retries == 0


@pytest.mark.parametrize("value", ["2", True, -1, 1.0])
def test_a_max_tool_retries_that_is_not_an_exact_non_negative_int_is_refused(
    mock_components, build_agent, value
):
    from fairlib.core.errors import ConfigurationError

    with pytest.raises(ConfigurationError, match="max_tool_retries"):
        build_agent(mock_components, max_tool_retries=value)


@pytest.mark.parametrize("value", ["2", -1])
def test_the_max_tool_retries_setting_is_refused_unless_a_non_negative_int(value):
    from fairlib.core.config import settings_overlay
    from fairlib.core.errors import ConfigurationError

    with pytest.raises(ConfigurationError):
        with settings_overlay({"tool_dispatch.max_tool_retries": value}):
            pass


@pytest.mark.asyncio
async def test_pre_retry_and_post_name_the_run_and_the_call_the_tool_ran_under(
    mock_components, build_agent
):
    """A subscriber joins every attempt of one call on its run id and call id."""
    from fairlib.core.events import ToolCallPostEvent, ToolCallPreEvent

    seen_by_tool: List[ToolCallContext] = []

    class _FlakyOnce(AbstractTool):
        name = "flaky"
        description = "flaky read tool"
        input_schema = StringInput
        output_schema = TextResult
        side_effect = SideEffect.READ_ONLY

        async def acall(
            self, tool_input: StringInput, context: ToolCallContext
        ) -> ToolOutput:
            seen_by_tool.append(context)
            if len(seen_by_tool) == 1:
                raise ToolInvocationError(
                    "timed out",
                    tool_name="flaky",
                    kind=ToolInvocationError.Kind.TIMEOUT,
                )
            return TextResult(result="ok")

    registry = ToolRegistry()
    registry.register_tool(_FlakyOnce())
    mock_components["tool_executor"] = ToolExecutor(registry)
    bus = AgentEventBus()
    seen: List[Union[ToolCallPreEvent, ToolCallRetryEvent, ToolCallPostEvent]] = []
    for kind in (ToolCallPreEvent, ToolCallRetryEvent, ToolCallPostEvent):
        bus.subscribe(kind, seen.append)
    agent = build_agent(mock_components, max_tool_retries=1, events=bus)
    mock_components["planner"].aplan = AsyncMock(
        side_effect=[
            ToolCallBatch(
                thought=Thought(text="try"),
                actions=(Action(tool_name="flaky", tool_input={"input": "x"}),),
            ),
            FinalAnswer(text="done"),
        ]
    )

    assert await asyncio.wait_for(agent.arun("go"), 5) == "done"

    assert [type(e).__name__ for e in seen] == [
        "ToolCallPreEvent",
        "ToolCallPostEvent",
        "ToolCallRetryEvent",
        "ToolCallPreEvent",
        "ToolCallPostEvent",
    ]
    assert {e.run_id for e in seen} == {seen_by_tool[0].run_id}
    assert {e.call_id for e in seen} == {seen_by_tool[0].call_id}
    assert seen_by_tool[1].call_id == seen_by_tool[0].call_id


@pytest.mark.asyncio
async def test_a_retry_of_a_call_that_names_no_id_is_refused_typed():
    """Neither the Action nor its failed result names the call, so no retry event can."""
    from fairlib.core.errors import ConfigurationError
    from fairlib.modules.agent.tool_retry import retry_retryable_tool_failures

    with pytest.raises(ConfigurationError, match="names no call id"):
        await asyncio.wait_for(
            retry_retryable_tool_failures(
                run_id="run-0",
                tool_executor=ToolExecutor(ToolRegistry()),
                events=AgentEventBus(),
                max_tool_retries=1,
                dispatch_actions=[Action(tool_name="flaky", tool_input={"input": "x"})],
                dispatch_indices=[0],
                results=[_retryable_failure()],
                step=0,
                original_batch_size=1,
                taint=Taint.CLEAN,
            ),
            5,
        )
