# <NOT_REVIEWED>
# fairlib/conformance/durable_executors.py
"""The durable executor conformance suite.

Each check gets a fresh executor and hands its members calls the suite counts,
each answering a value or raising an error of the suite's own type. The suite
reads how many times each call was awaited and what came back. The rows about
a replay apply to an executor whose replays is True, and the row about every
invocation awaiting to one whose replays is False.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from functools import partial
from typing import Any, Awaitable, Callable, Sequence, Set, Tuple, cast

from fairlib.conformance._bounded import read_outcome
from fairlib.conformance._report import ConformanceFinding, failed, not_applicable
from fairlib.conformance._runner import (
    Check,
    ConformanceCase,
    Suite,
    Wrong,
    body_check,
    bound,
    failure_text,
    members_cooperate,
    members_give_awaitables,
    quoted,
    started_call,
    touch,
)
from fairlib.conformance._with_partners import missed, partners_row, runs_with_partners
from fairlib.core.errors import FairlibError
from fairlib.core.interfaces.durable_executor import AbstractDurableExecutor
from fairlib.core.limits import exact_isinstance, exact_str, exception_text, type_name


@dataclass(frozen=True, kw_only=True)
class DurableExecutorCase(ConformanceCase[AbstractDurableExecutor]):
    """A durable executor to check.

    make returns a fresh executor that has recorded nothing and takes no
    arguments. The suite reads replays to know which rows apply.
    """


class _CallFailed(FairlibError):
    """What a call of the suite raises when its outcome is a failure."""


_RUN = "conformance-run"
_FAILURE = "the call failed"
# The outcome of a call that raises _CallFailed, and what came back when it was
# raised again; any other outcome is the str the call returns.
_FAILS = object()
_Outcome = object
_Body = Callable[[DurableExecutorCase, AbstractDurableExecutor], Awaitable[str]]
_Begin = Callable[[AbstractDurableExecutor, Callable[[], Awaitable[object]]], object]
_Activity = Tuple[str, _Begin]
_Step = Tuple[_Activity, _Outcome, int, _Outcome]


def _model(step: int = 0, attempt: int = 1) -> _Activity:
    return (
        "model_call",
        lambda subject, call: subject.model_call(
            call, run_id=_RUN, step=step, attempt=attempt
        ),
    )


def _tool(call_id: str = "call-1", attempt: int = 1) -> _Activity:
    return (
        "tool_call",
        lambda subject, call: subject.tool_call(
            call, run_id=_RUN, call_id=call_id, tool_name="lookup", attempt=attempt
        ),
    )


async def _invoked(
    case: DurableExecutorCase,
    subject: AbstractDurableExecutor,
    activity: _Activity,
    outcome: _Outcome,
) -> Tuple[int, object]:
    """How many times the call was awaited, and what came back: its answer, or _FAILS.

    The call answers outcome, or raises _CallFailed when outcome is _FAILS.
    """
    awaits = 0

    async def call() -> object:
        nonlocal awaits
        awaits += 1
        if outcome is _FAILS:
            raise _CallFailed(_FAILURE)
        return outcome

    member, begin = activity
    started = await started_call(case, lambda: begin(subject, call))
    if started is None:
        raise Wrong(f"calling {member} did not give an awaitable")
    try:
        answer: object = await bound(case, started)
    except Exception as exc:
        if not exact_isinstance(exc, _CallFailed) or exception_text(exc) != _FAILURE:
            raise
        answer = _FAILS
    return awaits, answer


def _matches(answer: object, expected: _Outcome) -> bool:
    if expected is _FAILS:
        return answer is _FAILS
    return exact_isinstance(answer, str) and exact_str(answer) == expected


def _script(steps: Sequence[_Step]) -> _Body:
    """A row body invoking each step's activity and holding its awaits and its answer."""

    async def body(case: DurableExecutorCase, subject: AbstractDurableExecutor) -> str:
        observed = []
        for activity, outcome, awaits, expected in steps:
            seen, answer = await _invoked(case, subject, activity, outcome)
            member = activity[0]
            if seen != awaits:
                raise Wrong(f"awaits of the call {member} made: {seen}, not {awaits}")
            wanted = (
                "the error its call raised"
                if expected is _FAILS
                else f"the value {quoted(cast(str, expected))}"
            )
            if not _matches(answer, expected):
                shown = await touch(case, lambda: type_name(answer))
                raise Wrong(f"{member} gave back a {shown}, not {wanted}")
            observed.append(f"{member} gave {wanted}, with awaits of its call: {seen}")
        return "; ".join(observed)

    return body


def _declared_row(
    name: str, replays: bool, steps: Sequence[_Step]
) -> Check[DurableExecutorCase, AbstractDurableExecutor]:
    """A scripted row that applies only to an executor declaring replays as given."""
    checked = body_check(name, _BOTH, _script(steps))

    async def run(
        case: DurableExecutorCase, subject: AbstractDurableExecutor
    ) -> ConformanceFinding:
        try:
            declared = await touch(case, lambda: subject.replays)
        except Exception as exc:
            return failed(
                name, f"reading replays raised {await failure_text(case, exc)}"
            )
        if declared is not replays:
            return not_applicable(
                name, f"the executor does not declare replays {replays}"
            )
        return await checked.run(case, subject)

    return Check(name=name, duty=_BOTH, run=run)


async def _replays_is_a_stable_bool(
    case: DurableExecutorCase, subject: AbstractDurableExecutor
) -> str:
    first = await touch(case, lambda: subject.replays)
    if not exact_isinstance(first, bool):
        raise Wrong(
            f"replays is a {await touch(case, lambda: type_name(first))}, not a bool"
        )
    if await touch(case, lambda: subject.replays) is not first:
        raise Wrong("replays reads differently on a second read")
    return f"replays read {first} twice"


async def _answer() -> str:
    return "answer"


def _members(
    subject: AbstractDurableExecutor,
) -> Sequence[Tuple[str, Callable[[], object]]]:
    return [
        (name, partial(begin, subject, _answer)) for name, begin in (_model(), _tool())
    ]


async def _cancelled(
    case: DurableExecutorCase, subject: AbstractDurableExecutor, activity: _Activity
) -> str:
    """member, once the task awaiting it is cancelled while its call waits; Wrong unless the cancel passed through."""
    member, begin = activity
    entered, reached = asyncio.Event(), []

    async def call() -> str:
        entered.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            reached.append(member)
            raise
        return "answer"

    started = await started_call(case, lambda: begin(subject, call))
    if started is None:
        raise Wrong(f"calling {member} did not give an awaitable")
    running = asyncio.ensure_future(started)
    running.add_done_callback(read_outcome)
    try:
        await bound(case, entered.wait())
    finally:
        running.cancel()
    await asyncio.wait({running}, timeout=case.timeout_seconds)
    if not running.done():
        raise Wrong(f"{member} kept running after its cancel")
    if not reached:
        raise Wrong(f"{member} did not pass the cancel on to its call")
    if not running.cancelled():
        raise Wrong(f"{member} ended after its cancel without raising it")
    return member


async def _a_cancel_propagates(
    case: DurableExecutorCase, subject: AbstractDurableExecutor
) -> str:
    members = [
        await _cancelled(case, subject, activity) for activity in (_model(), _tool())
    ]
    return (
        f"{' and '.join(members)} each passed the cancel on to its call and raised it"
    )


def _twice(first: _Outcome, replayed: bool) -> Sequence[_Step]:
    """Each member invoked twice under the same arguments, the second call answering B."""
    again = 0 if replayed else 1
    return [
        step
        for activity in (_model(), _tool())
        for step in (
            (activity, first, 1, first),
            (activity, "B", again, first if replayed else "B"),
        )
    ]


_MODEL = "AbstractDurableExecutor.model_call"
_TOOL = "AbstractDurableExecutor.tool_call"
_REPLAYS = "AbstractDurableExecutor.replays"
# The duty of a row that holds both members to it.
_BOTH = "AbstractDurableExecutor"


class _Watched(AbstractDurableExecutor):
    """Passes every call on to the subject, and keeps the name of each member called."""

    def __init__(self, subject: AbstractDurableExecutor) -> None:
        self._subject = subject
        self.called: Set[str] = set()

    @property
    def replays(self) -> bool:
        return self._subject.replays

    async def model_call(
        self,
        call: Callable[[], Awaitable[Any]],
        *,
        run_id: str,
        step: int,
        attempt: int,
    ) -> Any:
        self.called.add("model_call")
        return await self._subject.model_call(
            call, run_id=run_id, step=step, attempt=attempt
        )

    async def tool_call(
        self,
        call: Callable[[], Awaitable[Any]],
        *,
        run_id: str,
        call_id: str,
        tool_name: str,
        attempt: int,
    ) -> Any:
        self.called.add("tool_call")
        return await self._subject.tool_call(
            call, run_id=run_id, call_id=call_id, tool_name=tool_name, attempt=attempt
        )


async def _runs_with_partners(
    case: DurableExecutorCase, subject: AbstractDurableExecutor
) -> str:
    """The run answers, having called both members of the executor it was given."""
    watched = _Watched(subject)
    ran = await runs_with_partners(case, agent={"durable_executor": watched})
    observed = await missed(case, ran)
    if watched.called != {"model_call", "tool_call"}:
        called = sorted(watched.called)
        raise Wrong(f"the run called {called} of the executor, not both members")
    return f"{observed}, calling model_call and tool_call"


SUITE: Suite[DurableExecutorCase, AbstractDurableExecutor] = Suite(
    interface="AbstractDurableExecutor",
    checks=(
        body_check("replays_is_a_stable_bool", _REPLAYS, _replays_is_a_stable_bool),
        body_check(
            "members_give_awaitables",
            _BOTH,
            lambda case, subject: members_give_awaitables(case, _members(subject)),
        ),
        body_check(
            "model_call_answers_what_its_call_returned",
            _MODEL,
            _script([(_model(), "A", 1, "A")]),
        ),
        body_check(
            "tool_call_answers_what_its_call_returned",
            _TOOL,
            _script([(_tool(), "A", 1, "A")]),
        ),
        body_check(
            "a_raise_from_the_call_propagates",
            _BOTH,
            _script([(_model(), _FAILS, 1, _FAILS), (_tool(), _FAILS, 1, _FAILS)]),
        ),
        body_check(
            "a_cancel_propagates_through_each_member", _BOTH, _a_cancel_propagates
        ),
        _declared_row(
            "without_replay_each_invocation_awaits",
            False,
            _twice("A", replayed=False),
        ),
        _declared_row(
            "a_repeated_activity_answers_its_record",
            True,
            _twice("A", replayed=True),
        ),
        _declared_row(
            "a_recorded_raise_raises_again",
            True,
            _twice(_FAILS, replayed=True),
        ),
        _declared_row(
            "distinct_activities_each_await",
            True,
            [
                (activity, outcome, 1, outcome)
                for activity, outcome in (
                    (_model(), "A"),
                    (_model(step=1), "B"),
                    (_model(attempt=2), "C"),
                    (_tool(), "D"),
                    (_tool(call_id="call-2"), "E"),
                    (_tool(attempt=2), "F"),
                )
            ],
        ),
        Check(
            name="members_cooperate_with_the_loop",
            duty=_BOTH,
            run=lambda case, subject: members_cooperate(
                case, "members_cooperate_with_the_loop", _members(subject)
            ),
        ),
        partners_row(_BOTH, _runs_with_partners),
    ),
    subject_type=AbstractDurableExecutor,
)


__all__ = ["DurableExecutorCase"]
