# <NOT_REVIEWED>
"""Opt-in retry of retryable tool failures within a planner turn."""

import asyncio
from typing import List
from unittest.mock import AsyncMock

import pytest

from fairlib.core.errors import ToolInvocationError
from fairlib.core.event_bus import AgentEventBus
from fairlib.core.events import ToolBatchScheduledEvent, ToolCallRetryEvent
from fairlib.core.interfaces.executor import ToolCallResult
from fairlib.core.interfaces.tools import (
    AbstractTool,
    SideEffect,
    StringInput,
    TextResult,
    ToolOutput,
)
from fairlib.core.message import Action, FinalAnswer, Thought, ToolCallBatch
from fairlib.modules.action.executor import ToolExecutor
from fairlib.modules.action.tools.registry import ToolRegistry

_MAX_TOOL_RETRY_AFTER_SECONDS = 60.0


def _make_flaky_tool(tool_name: str, attempts: dict[str, int]) -> AbstractTool:
    class _FlakyTool(AbstractTool):
        name = tool_name
        description = f"flaky read tool {tool_name}"
        input_schema = StringInput
        output_schema = TextResult
        side_effect = SideEffect.READ_ONLY

        async def acall(self, tool_input: StringInput) -> ToolOutput:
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

        async def acall(self, tool_input: StringInput) -> ToolOutput:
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
        observation=error.render_observation(),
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
    retry_events: List[ToolCallRetryEvent] = []

    async def fake_sleep(seconds: float) -> None:
        sleeps.append(seconds)

    monkeypatch.setattr(asyncio, "sleep", fake_sleep)

    agent = build_agent(real_memory_components, max_tool_retries=1)
    agent.events.subscribe(ToolCallRetryEvent, retry_events.append)
    action = Action(tool_name="flaky", tool_input={"input": "x"})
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
    assert len(retry_events) == 1
    assert retry_events[0].retry_after == 0.25


@pytest.mark.asyncio
async def test_agent_clamps_retry_after_to_ceiling(
    real_memory_components, build_agent, monkeypatch, restore_settings_singleton
):
    import fairlib.core.config as config_mod

    config_mod.settings.limits.agent.max_tool_retry_after_seconds = (
        _MAX_TOOL_RETRY_AFTER_SECONDS
    )
    sleeps: list[float] = []

    async def fake_sleep(seconds: float) -> None:
        sleeps.append(seconds)

    monkeypatch.setattr(asyncio, "sleep", fake_sleep)

    agent = build_agent(real_memory_components, max_tool_retries=1)
    action = Action(tool_name="flaky", tool_input={"input": "x"})
    failure = _retryable_failure()
    failure.error.retry_after = _MAX_TOOL_RETRY_AFTER_SECONDS + 30.0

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

    assert sleeps == [_MAX_TOOL_RETRY_AFTER_SECONDS]


@pytest.mark.asyncio
async def test_agent_ignores_non_finite_retry_after(
    real_memory_components, build_agent, monkeypatch
):
    sleeps: list[float] = []

    async def fake_sleep(seconds: float) -> None:
        sleeps.append(seconds)

    monkeypatch.setattr(asyncio, "sleep", fake_sleep)

    agent = build_agent(real_memory_components, max_tool_retries=1)
    action = Action(tool_name="flaky", tool_input={"input": "x"})
    error = ToolInvocationError(
        "timed out",
        tool_name="flaky",
        kind=ToolInvocationError.Kind.TIMEOUT,
        retry_after=float("inf"),
    )
    failure = ToolCallResult(
        tool_name="flaky",
        observation=error.render_observation(),
        succeeded=False,
        side_effect=SideEffect.READ_ONLY,
        error=error,
    )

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

    assert sleeps == []


@pytest.mark.asyncio
async def test_agent_clamps_retry_after_before_round_max(
    real_memory_components, build_agent, monkeypatch
):
    sleeps: list[float] = []

    async def fake_sleep(seconds: float) -> None:
        sleeps.append(seconds)

    monkeypatch.setattr(asyncio, "sleep", fake_sleep)

    agent = build_agent(real_memory_components, max_tool_retries=1)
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
        observation=bad_error.render_observation(),
        succeeded=False,
        side_effect=SideEffect.READ_ONLY,
        error=bad_error,
    )
    good_fail = ToolCallResult(
        tool_name="good",
        observation=good_error.render_observation(),
        succeeded=False,
        side_effect=SideEffect.READ_ONLY,
        error=good_error,
    )

    real_memory_components["planner"].aplan = AsyncMock(
        side_effect=[
            ToolCallBatch(thought=Thought(text="try"), actions=(bad, good)),
            FinalAnswer(text="done"),
        ]
    )
    real_memory_components["tool_executor"].aexecute_batch = AsyncMock(
        side_effect=[
            [bad_fail, good_fail],
            [_success(tool_name="bad"), _success(tool_name="good")],
        ]
    )

    await agent.arun("go")

    assert sleeps == [0.25]


@pytest.mark.asyncio
async def test_retry_event_stamps_per_call_retry_after(
    real_memory_components, build_agent
):
    retry_events: List[ToolCallRetryEvent] = []
    agent = build_agent(real_memory_components, max_tool_retries=1)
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
        observation=quiet_error.render_observation(),
        succeeded=False,
        side_effect=SideEffect.READ_ONLY,
        error=quiet_error,
    )
    loud_fail = ToolCallResult(
        tool_name="loud",
        observation=loud_error.render_observation(),
        succeeded=False,
        side_effect=SideEffect.READ_ONLY,
        error=loud_error,
    )

    real_memory_components["planner"].aplan = AsyncMock(
        side_effect=[
            ToolCallBatch(thought=Thought(text="try"), actions=(quiet, loud)),
            FinalAnswer(text="done"),
        ]
    )
    real_memory_components["tool_executor"].aexecute_batch = AsyncMock(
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


@pytest.mark.asyncio
async def test_retry_scheduled_event_reports_turn_batch_size_single_action(
    real_memory_components, build_agent
):
    attempts: dict[str, int] = {}
    bus = AgentEventBus()
    scheduled: List[ToolBatchScheduledEvent] = []
    bus.subscribe(ToolBatchScheduledEvent, scheduled.append)

    registry = ToolRegistry()
    registry.register_tool(_make_flaky_tool("flaky", attempts))
    executor = ToolExecutor(registry)
    real_memory_components["tool_executor"] = executor

    agent = build_agent(real_memory_components, max_tool_retries=1, events=bus)
    action = Action(tool_name="flaky", tool_input={"input": "x"})
    real_memory_components["planner"].aplan = AsyncMock(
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
    real_memory_components, build_agent
):
    attempts: dict[str, int] = {}
    bus = AgentEventBus()
    scheduled: List[ToolBatchScheduledEvent] = []
    bus.subscribe(ToolBatchScheduledEvent, scheduled.append)

    registry = ToolRegistry()
    registry.register_tool(_make_ok_tool("lookup"))
    registry.register_tool(_make_flaky_tool("flaky", attempts))
    executor = ToolExecutor(registry)
    real_memory_components["tool_executor"] = executor

    agent = build_agent(real_memory_components, max_tool_retries=1, events=bus)
    ok_action = Action(tool_name="lookup", tool_input={"input": "a"})
    flaky_action = Action(tool_name="flaky", tool_input={"input": "b"})
    real_memory_components["planner"].aplan = AsyncMock(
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
        observation=probe_error.render_observation(),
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
        observation=read_error.render_observation(),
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
    real_memory_components, build_agent
):
    retry_events: List[ToolCallRetryEvent] = []
    agent = build_agent(real_memory_components, max_tool_retries=1)
    agent.events.subscribe(ToolCallRetryEvent, retry_events.append)

    ok_action = Action(tool_name="lookup", tool_input={"input": "a"})
    flaky_action = Action(tool_name="flaky", tool_input={"input": "b"})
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
    retry_call = real_memory_components["tool_executor"].aexecute_batch.await_args_list[
        1
    ]
    assert retry_call.kwargs["call_indices"] == [1]


@pytest.mark.asyncio
async def test_agent_emits_tool_call_retry_event(real_memory_components, build_agent):
    events: List[ToolCallRetryEvent] = []
    agent = build_agent(real_memory_components, max_tool_retries=1)
    agent.events.subscribe(ToolCallRetryEvent, events.append)

    action = Action(tool_name="flaky", tool_input={"input": "x"})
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


class _HostileStrException(Exception):
    def __str__(self):
        raise RuntimeError("hostile __str__")


def test_executor_raising_a_hostile_exception_is_a_typed_error(
    mock_components, build_agent
):
    """A custom executor that raises out of aexecute_batch is a broken
    executor, reported as ConfigurationError even when its exception
    cannot be rendered."""
    from fairlib.core.errors import ConfigurationError

    agent = build_agent(mock_components)
    action = Action(tool_name="flaky", tool_input={"input": "x"})
    mock_components["planner"].aplan = AsyncMock(
        return_value=ToolCallBatch(thought=Thought(text="try"), actions=(action,))
    )
    mock_components["tool_executor"].aexecute_batch = AsyncMock(
        side_effect=_HostileStrException("payload")
    )

    with pytest.raises(ConfigurationError) as info:
        asyncio.run(agent.arun("go"))
    assert "<unrenderable _HostileStrException>" in str(info.value)


class _HostileClassException(Exception):
    @property
    def __class__(self):
        raise RuntimeError("hostile __class__")


def test_executor_raising_a_hostile_class_is_a_typed_error(
    mock_components, build_agent
):
    """The broken-executor check classifies by real type, so a __class__
    property that raises still ends in ConfigurationError."""
    from fairlib.core.errors import ConfigurationError

    agent = build_agent(mock_components)
    action = Action(tool_name="flaky", tool_input={"input": "x"})
    mock_components["planner"].aplan = AsyncMock(
        return_value=ToolCallBatch(thought=Thought(text="try"), actions=(action,))
    )
    mock_components["tool_executor"].aexecute_batch = AsyncMock(
        side_effect=_HostileClassException("payload")
    )

    with pytest.raises(ConfigurationError) as info:
        asyncio.run(agent.arun("go"))
    assert "payload" in str(info.value)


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
