# tests/modules/agent/test_simple_agent_tool_retry.py
"""Opt-in retry of retryable tool failures within a planner turn."""

import asyncio
from typing import List, Sequence, Union

import pytest

from fairlib.core.errors import ToolInvocationError
from fairlib.core.events import (
    ToolBatchScheduledEvent,
    ToolCallPostEvent,
    ToolCallPreEvent,
    ToolCallRetryEvent,
)
from fairlib.core.interfaces.tools import AbstractTool
from fairlib.core.message import (
    Action,
    observation_text,
)
from fairlib.core.types import (
    SideEffect,
    StringInput,
    TextResult,
    ToolCallContext,
    ToolOutput,
)
from tests.modules.agent.conftest import observations, plan, recording_bus, turn
from tests.scripted_tool import ScriptedTool

ToolEvent = Union[
    ToolBatchScheduledEvent, ToolCallPreEvent, ToolCallRetryEvent, ToolCallPostEvent
]


def _timeout(name: str = "flaky", **kwargs) -> ToolInvocationError:
    kwargs.setdefault("kind", ToolInvocationError.Kind.TIMEOUT)
    return ToolInvocationError("timed out", tool_name=name, **kwargs)


def _call(name: str) -> Action:
    return Action(tool_name=name, tool_input={"input": name})


async def _run(
    components, build_agent, tools: Sequence[AbstractTool], *actions, **overrides
) -> List[ToolEvent]:
    """Runs one turn of actions, then a final answer; returns the tool events in order."""
    bus, seen = recording_bus(
        ToolBatchScheduledEvent, ToolCallPreEvent, ToolCallRetryEvent, ToolCallPostEvent
    )
    agent = build_agent(components, tools=tools, events=bus, **overrides)
    plan(components, turn(*actions))
    assert await asyncio.wait_for(agent.arun("go"), 5) == "done"
    return seen


def _retries(seen: List[ToolEvent]) -> List[ToolCallRetryEvent]:
    return [e for e in seen if isinstance(e, ToolCallRetryEvent)]


def _shown(reply: Union[str, ToolInvocationError]) -> str:
    return reply if isinstance(reply, str) else reply.failure_text()


@pytest.fixture
def recorded_sleeps(monkeypatch) -> List[float]:
    sleeps: List[float] = []

    async def fake_sleep(seconds: float) -> None:
        sleeps.append(seconds)

    monkeypatch.setattr(asyncio, "sleep", fake_sleep)
    return sleeps


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "side_effect, replies, max_tool_retries, calls",
    [
        pytest.param(SideEffect.READ_ONLY, [_timeout()], None, 1, id="default-off"),
        pytest.param(SideEffect.READ_ONLY, [_timeout(), "ok"], 1, 2, id="once"),
        pytest.param(SideEffect.READ_ONLY, [_timeout()], 1, 2, id="exhaustion"),
        pytest.param(SideEffect.READ_ONLY, [_timeout()], 2, 3, id="many-rounds"),
        pytest.param(SideEffect.EXTERNAL_READ, [_timeout(), "ok"], 1, 2, id="ext-read"),
        pytest.param(SideEffect.EXTERNAL, [_timeout()], 1, 1, id="external"),
        pytest.param(SideEffect.MUTATING, [_timeout()], 1, 1, id="mutating"),
        pytest.param(
            SideEffect.READ_ONLY,
            [_timeout(kind=ToolInvocationError.Kind.VALIDATION, retryable=False)],
            1,
            1,
            id="non-retryable",
        ),
    ],
)
async def test_only_a_retryable_failure_of_an_idempotent_tool_is_retried(
    agent_components, build_agent, side_effect, replies, max_tool_retries, calls
):
    """Retries stop at the budget; the model reads the last attempt's outcome.

    An EXTERNAL call is outcome-unknown on timeout, so it is never re-dispatched.
    """
    tool = ScriptedTool("flaky", *replies, side_effect=side_effect)
    seen = await _run(
        agent_components,
        build_agent,
        [tool],
        _call("flaky"),
        max_tool_retries=max_tool_retries,
    )

    assert len(tool.inputs) == calls
    assert [(e.tool_name, e.retry_attempt) for e in _retries(seen)] == [
        ("flaky", attempt) for attempt in range(1, calls)
    ]
    last = replies[min(calls, len(replies)) - 1]
    assert observations(agent_components) == [observation_text("flaky", _shown(last))]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "later_side_effect",
    [SideEffect.EXTERNAL, SideEffect.MUTATING],
    ids=["external", "mutating"],
)
async def test_agent_does_not_retry_when_a_barrier_sibling_already_ran(
    agent_components, build_agent, later_side_effect
):
    """A later sibling with an external or mutating effect already ran, so the failed call is not retried."""
    failed = ScriptedTool("read", _timeout("read"), side_effect=SideEffect.READ_ONLY)
    later = ScriptedTool("write", "done-write", side_effect=later_side_effect)
    seen = await _run(
        agent_components,
        build_agent,
        [failed, later],
        _call("read"),
        _call("write"),
        max_tool_retries=1,
    )

    assert (len(failed.inputs), len(later.inputs)) == (1, 1)
    assert _retries(seen) == []
    assert observations(agent_components) == [
        observation_text("read", _timeout("read").failure_text()),
        observation_text("write", "done-write"),
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "retry_after, sleeps",
    [(0.25, [0.25]), (90.0, [60.0]), (float("inf"), [])],
    ids=["honored", "clamped-to-ceiling", "non-finite-ignored"],
)
async def test_a_retry_waits_for_the_clamped_retry_after(
    agent_components,
    build_agent,
    recorded_sleeps,
    restore_settings_singleton,
    retry_after,
    sleeps,
):
    import fairlib.core.config as config_mod

    config_mod.settings.limits.agent.max_tool_retry_after_seconds = 60.0
    tool = ScriptedTool("flaky", _timeout(retry_after=retry_after), "ok")
    seen = await _run(
        agent_components, build_agent, [tool], _call("flaky"), max_tool_retries=1
    )

    assert recorded_sleeps == sleeps
    assert [e.retry_after for e in _retries(seen)] == [sleeps[0] if sleeps else None]
    assert observations(agent_components) == [observation_text("flaky", "ok")]


@pytest.mark.asyncio
async def test_agent_clamps_retry_after_before_round_max(
    agent_components, build_agent, recorded_sleeps
):
    kind = ToolInvocationError.Kind.RATE_LIMIT
    bad = ScriptedTool(
        "bad", _timeout("bad", kind=kind, retry_after=float("inf")), "ok"
    )
    good = ScriptedTool("good", _timeout("good", kind=kind, retry_after=0.25), "ok")
    seen = await _run(
        agent_components,
        build_agent,
        [bad, good],
        _call("bad"),
        _call("good"),
        max_tool_retries=1,
    )

    assert recorded_sleeps == [0.25]
    assert sorted(e.tool_name for e in _retries(seen)) == ["bad", "good"]
    assert observations(agent_components) == [
        observation_text("bad", "ok"),
        observation_text("good", "ok"),
    ]


@pytest.mark.asyncio
async def test_retry_event_stamps_per_call_retry_after(
    agent_components, build_agent, recorded_sleeps
):
    quiet = ScriptedTool("quiet", _timeout("quiet"), "ok")
    loud = ScriptedTool("loud", _timeout("loud", retry_after=45.0), "ok")
    seen = await _run(
        agent_components,
        build_agent,
        [quiet, loud],
        _call("quiet"),
        _call("loud"),
        max_tool_retries=1,
    )

    by_tool = {event.tool_name: event for event in _retries(seen)}
    assert set(by_tool) == {"quiet", "loud"}
    assert by_tool["quiet"].retry_after is None
    assert by_tool["loud"].retry_after == 45.0
    # The batch waits once, for the longest retry_after any of its calls names.
    assert recorded_sleeps == [45.0]
    assert observations(agent_components) == [
        observation_text("quiet", "ok"),
        observation_text("loud", "ok"),
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "names", [("flaky",), ("lookup", "flaky")], ids=["single-action", "partial-retry"]
)
async def test_retry_scheduled_event_reports_turn_batch_size(
    agent_components, build_agent, names
):
    tools = [ScriptedTool("lookup", "ok"), ScriptedTool("flaky", _timeout(), "ok")]
    seen = await _run(
        agent_components,
        build_agent,
        [t for t in tools if t.name in names],
        *[_call(name) for name in names],
        max_tool_retries=1,
    )

    scheduled = [e for e in seen if isinstance(e, ToolBatchScheduledEvent)]
    assert [event.batch_size for event in scheduled] == [len(names)] * 2
    assert [e.tool_name for e in _retries(seen)] == ["flaky"]
    assert observations(agent_components) == [
        observation_text(name, "ok") for name in names
    ]


@pytest.mark.asyncio
async def test_agent_retry_preserves_call_index_in_a_batch_turn(
    agent_components, build_agent
):
    lookup = ScriptedTool("lookup", "ok")
    flaky = ScriptedTool("flaky", _timeout(), "ok")
    seen = await _run(
        agent_components,
        build_agent,
        [lookup, flaky],
        _call("lookup"),
        _call("flaky"),
        max_tool_retries=1,
    )

    (retry,) = _retries(seen)
    assert retry.call_index == 1
    redispatched = seen[seen.index(retry) + 1 :]
    assert [
        (e.tool_name, e.call_index)
        for e in redispatched
        if isinstance(e, ToolCallPreEvent)
    ] == [("flaky", 1)]
    assert (len(lookup.inputs), len(flaky.inputs)) == (1, 2)


@pytest.mark.asyncio
async def test_agent_emits_tool_call_retry_event(agent_components, build_agent):
    tool = ScriptedTool("flaky", _timeout(), "ok")
    seen = await _run(
        agent_components, build_agent, [tool], _call("flaky"), max_tool_retries=1
    )

    (event,) = _retries(seen)
    assert event.tool_name == "flaky"
    assert event.retry_attempt == 1
    assert event.max_tool_retries == 1
    assert event.retry_after is None
    assert observations(agent_components) == [observation_text("flaky", "ok")]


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


def test_an_unset_max_tool_retries_reads_the_setting(agent_components, build_agent):
    from fairlib.core.config import settings_overlay

    with settings_overlay({"tool_dispatch.max_tool_retries": 2}):
        agent = build_agent(agent_components)
    assert agent.max_tool_retries == 2


def test_an_explicit_max_tool_retries_beats_the_setting(agent_components, build_agent):
    from fairlib.core.config import settings_overlay

    with settings_overlay({"tool_dispatch.max_tool_retries": 2}):
        agent = build_agent(agent_components, max_tool_retries=0)
    assert agent.max_tool_retries == 0


@pytest.mark.parametrize("value", ["2", True, -1, 1.0])
def test_a_max_tool_retries_that_is_not_an_exact_non_negative_int_is_refused(
    agent_components, build_agent, value
):
    from fairlib.core.errors import ConfigurationError

    with pytest.raises(ConfigurationError, match="max_tool_retries"):
        build_agent(agent_components, max_tool_retries=value)


@pytest.mark.parametrize("value", ["2", -1])
def test_the_max_tool_retries_setting_is_refused_unless_a_non_negative_int(value):
    from fairlib.core.config import settings_overlay
    from fairlib.core.errors import ConfigurationError

    with pytest.raises(ConfigurationError):
        with settings_overlay({"tool_dispatch.max_tool_retries": value}):
            pass


@pytest.mark.asyncio
async def test_pre_retry_and_post_name_the_run_and_the_call_the_tool_ran_under(
    agent_components, build_agent
):
    """A subscriber joins every attempt of one call on its run id and call id."""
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
                raise _timeout()
            return TextResult(result="ok")

    seen = await _run(
        agent_components,
        build_agent,
        [_FlakyOnce()],
        _call("flaky"),
        max_tool_retries=1,
    )
    calls = [e for e in seen if not isinstance(e, ToolBatchScheduledEvent)]

    assert [type(e).__name__ for e in calls] == [
        "ToolCallPreEvent",
        "ToolCallPostEvent",
        "ToolCallRetryEvent",
        "ToolCallPreEvent",
        "ToolCallPostEvent",
    ]
    assert {e.run_id for e in calls} == {seen_by_tool[0].run_id}
    assert {e.call_id for e in calls} == {seen_by_tool[0].call_id}
    assert seen_by_tool[1].call_id == seen_by_tool[0].call_id
