# tests/modules/action/test_executor_batch.py
"""Tests for side-effect-aware batch dispatch (ToolExecutor.aexecute_batch).

These cover the scheduling contract: contiguous READ_ONLY calls run
concurrently, MUTATING and EXTERNAL calls are sequential barriers, results come
back in original call order, a failing call never aborts a sibling, the
concurrency ceiling is honoured, the parallel switch degrades to sequential, and
the scheduling decision plus per-call outcomes are observable on the event bus.
"""

import asyncio
from typing import List, Union

import pytest

from fairlib.core.errors import ConfigurationError, ToolInvocationError
from fairlib.core.event_bus import AgentEventBus
from fairlib.core.events import (
    ToolBatchScheduledEvent,
    ToolCallPostEvent,
    ToolCallPreEvent,
)
from fairlib.core.interfaces.tools import AbstractTool
from fairlib.core.message import Action
from fairlib.core.tool_executor import ToolExecutor
from fairlib.core.tool_registry import ToolRegistry
from fairlib.core.types import (
    SideEffect,
    StringInput,
    TextResult,
    ToolCallContext,
    ToolCallResult,
    ToolOutput,
)
from tests.dispatching import dispatch_batch


class _Tracker:
    """Records concurrency as tools run, in a single asyncio thread.

    enter/exit bracket each tool's awaited work. in_flight is mutated only
    between awaits, so the high-water mark max_in_flight is an exact count of
    how many tools were running at once.
    """

    def __init__(self) -> None:
        self.in_flight = 0
        self.max_in_flight = 0
        self.completed: List[str] = []

    def enter(self) -> None:
        self.in_flight += 1
        self.max_in_flight = max(self.max_in_flight, self.in_flight)

    def exit(self, name: str) -> None:
        self.completed.append(name)
        self.in_flight -= 1


class _InstrumentedTool(AbstractTool):
    """A tool whose side effect, delay, and failure are set per instance."""

    input_schema = StringInput
    output_schema = TextResult

    def __init__(
        self,
        name: str,
        side_effect: SideEffect,
        tracker: _Tracker,
        *,
        delay: float = 0.02,
        fail: bool = False,
    ) -> None:
        self.name = name
        self.description = f"instrumented {name}"
        self.side_effect = side_effect
        self._tracker = tracker
        self._delay = delay
        self._fail = fail

    async def acall(
        self, tool_input: StringInput, context: ToolCallContext
    ) -> ToolOutput:
        self._tracker.enter()
        try:
            await asyncio.sleep(self._delay)
            if self._fail:
                raise ToolInvocationError(f"{self.name} failed.", tool_name=self.name)
            return TextResult(result=f"{self.name}:{tool_input.input}")
        finally:
            self._tracker.exit(self.name)


def _executor(*tools, tracker=None, **kwargs) -> ToolExecutor:
    registry = ToolRegistry()
    for tool in tools:
        registry.register_tool(tool)
    # Explicit scheduling kwargs keep the executor independent of settings.yml.
    kwargs.setdefault("parallel_read_only", True)
    kwargs.setdefault("max_parallel_tools", 8)
    return ToolExecutor(registry, **kwargs)


def _calls(*names) -> List[Action]:
    return [Action(tool_name=name, tool_input={"input": "x"}) for name in names]


@pytest.mark.asyncio
async def test_order_preserved_all_read_only():
    tracker = _Tracker()
    tools = [
        _InstrumentedTool(f"r{i}", SideEffect.READ_ONLY, tracker) for i in range(4)
    ]
    ex = _executor(*tools, tracker=tracker)

    results = await dispatch_batch(ex, _calls("r0", "r1", "r2", "r3"))

    assert [r.tool_name for r in results] == ["r0", "r1", "r2", "r3"]
    assert all(r.succeeded for r in results)
    assert [r.observation for r in results] == [f"r{i}:x" for i in range(4)]


@pytest.mark.asyncio
async def test_read_only_run_concurrently():
    tracker = _Tracker()
    tools = [
        _InstrumentedTool(f"r{i}", SideEffect.READ_ONLY, tracker) for i in range(4)
    ]
    ex = _executor(*tools, tracker=tracker)

    await dispatch_batch(ex, _calls("r0", "r1", "r2", "r3"))

    assert tracker.max_in_flight == 4


@pytest.mark.asyncio
async def test_mutating_is_a_barrier():
    tracker = _Tracker()
    tools = [
        _InstrumentedTool("r0", SideEffect.READ_ONLY, tracker),
        _InstrumentedTool("r1", SideEffect.READ_ONLY, tracker),
        _InstrumentedTool("m", SideEffect.MUTATING, tracker),
        _InstrumentedTool("r2", SideEffect.READ_ONLY, tracker),
        _InstrumentedTool("r3", SideEffect.READ_ONLY, tracker),
    ]
    ex = _executor(*tools, tracker=tracker)

    results = await dispatch_batch(ex, _calls("r0", "r1", "m", "r2", "r3"))

    # Two read groups of two, with the mutating call alone between them. If the
    # mutating call overlapped any read, the high-water mark would be 3+.
    assert tracker.max_in_flight == 2
    assert [r.tool_name for r in results] == ["r0", "r1", "m", "r2", "r3"]


@pytest.mark.asyncio
async def test_external_is_sequential_not_parallel():
    tracker = _Tracker()
    tools = [_InstrumentedTool(f"e{i}", SideEffect.EXTERNAL, tracker) for i in range(3)]
    ex = _executor(*tools, tracker=tracker)

    await dispatch_batch(ex, _calls("e0", "e1", "e2"))

    # EXTERNAL is a barrier: only READ_ONLY is parallel-safe per the contract.
    assert tracker.max_in_flight == 1


@pytest.mark.asyncio
async def test_mixed_order_preserved():
    tracker = _Tracker()
    tools = [
        _InstrumentedTool("r0", SideEffect.READ_ONLY, tracker),
        _InstrumentedTool("m", SideEffect.MUTATING, tracker),
        _InstrumentedTool("e", SideEffect.EXTERNAL, tracker),
        _InstrumentedTool("r1", SideEffect.READ_ONLY, tracker),
    ]
    ex = _executor(*tools, tracker=tracker)

    results = await dispatch_batch(ex, _calls("r0", "m", "e", "r1"))

    assert [r.tool_name for r in results] == ["r0", "m", "e", "r1"]
    assert [r.side_effect for r in results] == [
        SideEffect.READ_ONLY,
        SideEffect.MUTATING,
        SideEffect.EXTERNAL,
        SideEffect.READ_ONLY,
    ]


@pytest.mark.asyncio
async def test_parallel_failure_isolated():
    tracker = _Tracker()
    tools = [
        _InstrumentedTool("r0", SideEffect.READ_ONLY, tracker),
        _InstrumentedTool("boom", SideEffect.READ_ONLY, tracker, fail=True),
        _InstrumentedTool("r2", SideEffect.READ_ONLY, tracker),
    ]
    ex = _executor(*tools, tracker=tracker)

    results = await dispatch_batch(ex, _calls("r0", "boom", "r2"))

    assert [r.tool_name for r in results] == ["r0", "boom", "r2"]
    assert results[0].succeeded and results[2].succeeded
    assert not results[1].succeeded
    assert isinstance(results[1].error, ToolInvocationError)
    assert results[1].error.tool_name == "boom"


@pytest.mark.asyncio
async def test_sequential_failure_does_not_abort_remainder():
    tracker = _Tracker()
    tools = [
        _InstrumentedTool("m0", SideEffect.MUTATING, tracker, fail=True),
        _InstrumentedTool("m1", SideEffect.MUTATING, tracker),
    ]
    ex = _executor(*tools, tracker=tracker)

    results = await dispatch_batch(ex, _calls("m0", "m1"))

    assert not results[0].succeeded
    assert results[1].succeeded
    assert results[1].observation == "m1:x"


@pytest.mark.asyncio
async def test_semaphore_bounds_concurrency():
    tracker = _Tracker()
    tools = [
        _InstrumentedTool(f"r{i}", SideEffect.READ_ONLY, tracker) for i in range(5)
    ]
    ex = _executor(*tools, tracker=tracker, max_parallel_tools=2)

    await dispatch_batch(ex, _calls("r0", "r1", "r2", "r3", "r4"))

    assert tracker.max_in_flight == 2


@pytest.mark.asyncio
async def test_unknown_tool_is_a_barrier_and_typed_failure():
    tracker = _Tracker()
    ex = _executor(
        _InstrumentedTool("r0", SideEffect.READ_ONLY, tracker), tracker=tracker
    )

    results = await dispatch_batch(ex, _calls("r0", "ghost"))

    assert results[0].succeeded
    assert not results[1].succeeded
    assert results[1].side_effect == SideEffect.MUTATING
    assert isinstance(results[1].error, ToolInvocationError)


@pytest.mark.asyncio
async def test_side_effect_reassigned_after_registration_is_a_barrier():
    """A registered tool whose side_effect is no longer a member runs alone."""
    tracker = _Tracker()
    reassigned = _InstrumentedTool("m", SideEffect.READ_ONLY, tracker)
    tools = [
        _InstrumentedTool("r0", SideEffect.READ_ONLY, tracker),
        _InstrumentedTool("r1", SideEffect.READ_ONLY, tracker),
        reassigned,
        _InstrumentedTool("r2", SideEffect.READ_ONLY, tracker),
        _InstrumentedTool("r3", SideEffect.READ_ONLY, tracker),
    ]
    ex = _executor(*tools, tracker=tracker)
    reassigned.side_effect = "oops"  # pyright: ignore[reportAttributeAccessIssue]

    results = await dispatch_batch(ex, _calls("r0", "r1", "m", "r2", "r3"))

    assert [r.tool_name for r in results] == ["r0", "r1", "m", "r2", "r3"]
    assert all(r.succeeded for r in results)
    assert results[2].side_effect is SideEffect.MUTATING
    # Two read groups of two with the reassigned call alone between them: any
    # overlap with a read would push the high-water mark to 3 or more.
    assert tracker.max_in_flight == 2


@pytest.mark.asyncio
async def test_parallel_disabled_degrades_to_sequential():
    tracker_par = _Tracker()
    par_tools = [
        _InstrumentedTool(f"r{i}", SideEffect.READ_ONLY, tracker_par) for i in range(4)
    ]
    parallel = await dispatch_batch(
        _executor(*par_tools, tracker=tracker_par), _calls("r0", "r1", "r2", "r3")
    )

    tracker_seq = _Tracker()
    seq_tools = [
        _InstrumentedTool(f"r{i}", SideEffect.READ_ONLY, tracker_seq) for i in range(4)
    ]
    sequential = await dispatch_batch(
        _executor(*seq_tools, tracker=tracker_seq, parallel_read_only=False),
        _calls("r0", "r1", "r2", "r3"),
    )

    assert tracker_seq.max_in_flight == 1
    # Same ordered observations whether scheduled in parallel or sequentially.
    assert [r.observation for r in parallel] == [r.observation for r in sequential]


@pytest.mark.asyncio
async def test_empty_batch_returns_empty():
    ex = _executor(_InstrumentedTool("r0", SideEffect.READ_ONLY, _Tracker()))
    assert await dispatch_batch(ex, []) == []


@pytest.mark.asyncio
async def test_events_emitted():
    tracker = _Tracker()
    bus = AgentEventBus()
    scheduled: List[ToolBatchScheduledEvent] = []
    posts: List[ToolCallPostEvent] = []
    bus.subscribe(ToolBatchScheduledEvent, scheduled.append)
    bus.subscribe(ToolCallPostEvent, posts.append)

    tools = [
        _InstrumentedTool("r0", SideEffect.READ_ONLY, tracker),
        _InstrumentedTool("r1", SideEffect.READ_ONLY, tracker),
        _InstrumentedTool("m", SideEffect.MUTATING, tracker, fail=True),
    ]
    ex = _executor(*tools, tracker=tracker, events=bus)

    await dispatch_batch(ex, _calls("r0", "r1", "m"))

    assert len(scheduled) == 1
    groups = scheduled[0].groups
    assert scheduled[0].batch_size == 3
    assert len(groups) == 2
    assert groups[0].parallel is True
    assert groups[0].side_effect == SideEffect.READ_ONLY
    assert groups[0].tool_names == ("r0", "r1")
    assert groups[1].parallel is False
    assert groups[1].side_effect == SideEffect.MUTATING
    assert groups[1].tool_names == ("m",)

    # One post per call: the original index rides call_index, and a direct
    # drive outside any agent loop carries step None on every event.
    assert len(posts) == 3
    by_name = {p.tool_name: p for p in posts}
    assert by_name["r0"].succeeded and by_name["r1"].succeeded
    assert not by_name["m"].succeeded
    assert isinstance(by_name["m"].error, ToolInvocationError)
    assert {p.call_index for p in posts} == {0, 1, 2}
    assert all(p.step is None for p in posts)
    assert scheduled[0].step is None


@pytest.mark.asyncio
async def test_events_carry_agent_step_when_passed():
    # The agent loop hands its step through the keyword; every event of the
    # dispatch stamps it, and call_index still carries the batch position.
    tracker = _Tracker()
    bus = AgentEventBus()
    scheduled: List[ToolBatchScheduledEvent] = []
    pres: List[ToolCallPreEvent] = []
    posts: List[ToolCallPostEvent] = []
    bus.subscribe(ToolBatchScheduledEvent, scheduled.append)
    bus.subscribe(ToolCallPreEvent, pres.append)
    bus.subscribe(ToolCallPostEvent, posts.append)

    tools = [
        _InstrumentedTool("r0", SideEffect.READ_ONLY, tracker),
        _InstrumentedTool("r1", SideEffect.READ_ONLY, tracker),
    ]
    ex = _executor(*tools, tracker=tracker, events=bus)

    await dispatch_batch(ex, _calls("r0", "r1"), step=7)

    assert scheduled[0].step == 7
    assert [e.step for e in pres] == [7, 7]
    assert [e.step for e in posts] == [7, 7]
    assert sorted(e.call_index for e in pres) == [0, 1]
    assert sorted(e.call_index for e in posts) == [0, 1]


class _UntypedRaisingTool(_InstrumentedTool):
    """A tool that raises a bare built-in instead of the typed error."""

    async def acall(
        self, tool_input: StringInput, context: ToolCallContext
    ) -> ToolOutput:
        self._tracker.enter()
        try:
            raise KeyError("untyped boom")
        finally:
            self._tracker.exit(self.name)


@pytest.mark.asyncio
async def test_untyped_tool_raise_becomes_failed_result():
    """A tool raising a bare built-in is wrapped into a failed
    ToolCallResult carrying a typed ToolInvocationError - a call's failure
    never crosses the batch boundary as an exception."""
    tracker = _Tracker()
    tools = [
        _InstrumentedTool("ok", SideEffect.READ_ONLY, tracker),
        _UntypedRaisingTool("bad", SideEffect.READ_ONLY, tracker),
    ]
    ex = _executor(*tools, tracker=tracker)

    results = await dispatch_batch(ex, _calls("ok", "bad"))

    assert [r.tool_name for r in results] == ["ok", "bad"]
    assert results[0].succeeded
    assert not results[1].succeeded
    assert isinstance(results[1].error, ToolInvocationError)
    assert isinstance(results[0], ToolCallResult)


@pytest.mark.asyncio
async def test_uncopyable_tool_input_never_raises_across_batch_boundary():
    # The Pre/Post audit copy is best effort: an input carrying a lock (or
    # any uncopyable object) is passed by reference. The batch completes,
    # the sibling call runs, and no exception crosses aexecute_batch.
    import threading

    class _Uncopyable:
        def __init__(self) -> None:
            self.lock = threading.Lock()

        def __str__(self) -> str:
            return "uncopyable"

    tracker = _Tracker()
    bus = AgentEventBus()
    pres: List[ToolCallPreEvent] = []
    posts: List[ToolCallPostEvent] = []
    bus.subscribe(ToolCallPreEvent, pres.append)
    bus.subscribe(ToolCallPostEvent, posts.append)
    tools = [
        _InstrumentedTool("r0", SideEffect.READ_ONLY, tracker),
        _InstrumentedTool("r1", SideEffect.READ_ONLY, tracker),
    ]
    ex = _executor(*tools, tracker=tracker, events=bus)

    results = await dispatch_batch(
        ex, [Action("r0", _Uncopyable()), Action("r1", {"input": "x"})]
    )

    assert len(results) == 2
    assert results[1].succeeded  # the sibling ran and completed
    assert len(pres) == 2 and len(posts) == 2  # pairing stayed balanced


@pytest.mark.asyncio
async def test_pre_event_fires_at_call_time_not_schedule_time():
    # With the parallelism cap at 1, a queued call's Pre event must not
    # fire while it waits: in-flight accounting from Pre/Post pairs never
    # exceeds the cap.
    tracker = _Tracker()
    bus = AgentEventBus()
    sequence: List[str] = []
    bus.subscribe(ToolCallPreEvent, lambda e: sequence.append(f"pre:{e.tool_name}"))
    bus.subscribe(ToolCallPostEvent, lambda e: sequence.append(f"post:{e.tool_name}"))
    tools = [
        _InstrumentedTool("r0", SideEffect.READ_ONLY, tracker),
        _InstrumentedTool("r1", SideEffect.READ_ONLY, tracker),
        _InstrumentedTool("r2", SideEffect.READ_ONLY, tracker),
    ]
    ex = _executor(*tools, tracker=tracker, events=bus, max_parallel_tools=1)

    await dispatch_batch(ex, _calls("r0", "r1", "r2"))

    in_flight = 0
    for entry in sequence:
        in_flight += 1 if entry.startswith("pre:") else -1
        assert 0 <= in_flight <= 1, sequence


@pytest.mark.asyncio
async def test_original_batch_size_overrides_scheduled_event_batch_size():
    # A veto-filtered dispatch reports the turn's TRUE size on the
    # schedule event, and surviving calls keep their original indices.
    tracker = _Tracker()
    bus = AgentEventBus()
    scheduled: List[ToolBatchScheduledEvent] = []
    pres: List[ToolCallPreEvent] = []
    bus.subscribe(ToolBatchScheduledEvent, scheduled.append)
    bus.subscribe(ToolCallPreEvent, pres.append)
    tools = [
        _InstrumentedTool("r0", SideEffect.READ_ONLY, tracker),
        _InstrumentedTool("r2", SideEffect.READ_ONLY, tracker),
    ]
    ex = _executor(*tools, tracker=tracker, events=bus)

    # The turn had 3 calls; index 1 was vetoed before dispatch.
    await dispatch_batch(
        ex, _calls("r0", "r2"), step=4, call_indices=[0, 2], original_batch_size=3
    )

    assert len(scheduled) == 1
    assert scheduled[0].batch_size == 3
    assert scheduled[0].step == 4
    assert sorted(e.call_index for e in pres) == [0, 2]


@pytest.mark.asyncio
async def test_batch_of_one_emits_scheduled_event():
    # The schedule event fires on EVERY tool-calling turn, including a
    # single-action turn dispatched as a batch of one.
    tracker = _Tracker()
    bus = AgentEventBus()
    scheduled: List[ToolBatchScheduledEvent] = []
    bus.subscribe(ToolBatchScheduledEvent, scheduled.append)
    tools = [_InstrumentedTool("r0", SideEffect.READ_ONLY, tracker)]
    ex = _executor(*tools, tracker=tracker, events=bus)

    await dispatch_batch(ex, _calls("r0"), step=0)

    assert len(scheduled) == 1
    assert scheduled[0].batch_size == 1


class _RaisingTool(AbstractTool):
    """A read-only tool that fails with the exception it was built with."""

    input_schema = StringInput
    output_schema = TextResult
    side_effect = SideEffect.READ_ONLY
    description = "Fails on purpose."

    def __init__(self, name: str, exc: Exception) -> None:
        self.name = name
        self._exc = exc

    async def acall(
        self, tool_input: StringInput, context: ToolCallContext
    ) -> ToolOutput:
        raise self._exc


def _run_one(tool: AbstractTool) -> ToolCallResult:
    registry = ToolRegistry()
    registry.register_tool(tool)
    (result,) = asyncio.run(
        dispatch_batch(
            ToolExecutor(registry),
            [Action(tool_name=tool.name, tool_input={"input": "x"})],
        )
    )
    return result


def test_an_untyped_exception_from_a_tool_logs_at_error_with_its_traceback(caplog):
    """A tool that raises a raw exception broke the tool contract: loud."""
    import logging

    with caplog.at_level(logging.INFO, logger="fairlib.core.tool_executor"):
        result = _run_one(_RaisingTool("buggy", KeyError("missing")))

    assert result.succeeded is False
    errors = [r for r in caplog.records if r.levelno >= logging.ERROR]
    assert len(errors) == 1
    assert "buggy" in errors[0].getMessage()
    assert "KeyError" in errors[0].getMessage()
    assert errors[0].exc_info is not None


def test_a_typed_tool_failure_is_not_logged_as_an_error(caplog):
    """A ToolInvocationError is the tool's handled failure; the event carries it."""
    import logging

    failure = ToolInvocationError("no such city", tool_name="typed")
    with caplog.at_level(logging.INFO, logger="fairlib.core.tool_executor"):
        result = _run_one(_RaisingTool("typed", failure))

    assert result.succeeded is False
    assert result.error is failure
    assert not [r for r in caplog.records if r.levelno >= logging.ERROR]


def test_a_typed_non_invocation_failure_from_a_tool_is_not_logged_as_an_error(caplog):
    """Any fairlib error type is a typed failure, not a broken tool contract."""
    import logging

    with caplog.at_level(logging.INFO, logger="fairlib.core.tool_executor"):
        result = _run_one(_RaisingTool("typed", ConfigurationError("not set up")))

    assert result.succeeded is False
    assert result.error is not None
    assert "not set up" in result.observation
    assert not [r for r in caplog.records if r.levelno >= logging.ERROR]


@pytest.mark.asyncio
async def test_pre_and_post_name_the_run_and_the_call_and_join_on_the_call_id():
    """Under gather pre and post interleave, so a subscriber pairs them by call_id."""
    tracker = _Tracker()
    bus = AgentEventBus()
    seen: List[Union[ToolCallPreEvent, ToolCallPostEvent]] = []
    bus.subscribe(ToolCallPreEvent, seen.append)
    bus.subscribe(ToolCallPostEvent, seen.append)
    tools = [
        _InstrumentedTool("slow", SideEffect.READ_ONLY, tracker, delay=0.05),
        _InstrumentedTool("fast", SideEffect.READ_ONLY, tracker, delay=0.0),
    ]
    ex = _executor(*tools, tracker=tracker, events=bus)
    calls = [
        Action(tool_name="slow", tool_input={"input": "x"}),
        Action(tool_name="fast", tool_input={"input": "x"}, call_id="mine"),
    ]

    async with ex.run(run_id="run-1"):
        results = await asyncio.wait_for(ex.aexecute_batch(calls), 5)

    pres = [e for e in seen if isinstance(e, ToolCallPreEvent)]
    posts = [e for e in seen if isinstance(e, ToolCallPostEvent)]
    assert [type(e).__name__ for e in seen] == [
        "ToolCallPreEvent",
        "ToolCallPreEvent",
        "ToolCallPostEvent",
        "ToolCallPostEvent",
    ]
    assert [e.tool_name for e in posts] == ["fast", "slow"]
    assert {e.run_id for e in seen} == {"run-1"}
    minted = results[0].call_id
    assert isinstance(minted, str) and minted != "mine"
    assert [e.call_id for e in pres] == [minted, "mine"]
    assert [e.call_id for e in posts] == ["mine", minted]
    by_call = {e.call_id: e.tool_name for e in pres}
    assert all(by_call[post.call_id] == post.tool_name for post in posts)


@pytest.mark.asyncio
async def test_a_single_call_names_the_same_minted_id_on_pre_post_and_result():
    tracker = _Tracker()
    bus = AgentEventBus()
    seen: List[Union[ToolCallPreEvent, ToolCallPostEvent]] = []
    bus.subscribe(ToolCallPreEvent, seen.append)
    bus.subscribe(ToolCallPostEvent, seen.append)
    ex = _executor(_InstrumentedTool("r0", SideEffect.READ_ONLY, tracker), events=bus)

    async with ex.run() as run_id:
        await asyncio.wait_for(ex.aexecute("r0", {"input": "x"}), 5)

    pre, post = seen
    assert pre.run_id == post.run_id == run_id
    assert isinstance(pre.call_id, str) and pre.call_id == post.call_id
