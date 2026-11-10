# <NOT_REVIEWED>
# tests/conformance/test_durable_executor_conformance.py
"""The durable executor suite: each row passes a conforming executor and fails a broken one."""

from __future__ import annotations

import asyncio
import itertools
import time
from typing import Any, Awaitable, Callable, List

import pytest

import fairlib
import fairlib.conformance
from fairlib.conformance import (
    CheckStatus,
    ConformanceReport,
    DurableExecutorCase,
    check_conformance,
    partners,
)
from fairlib.conformance.partners import MinimalDurableExecutor
from fairlib.core.interfaces.durable_executor import AbstractDurableExecutor
from tests.conformance.recording_executor import RecordingExecutor

_ROWS = (
    "replays_is_a_stable_bool",
    "members_give_awaitables",
    "model_call_answers_what_its_call_returned",
    "tool_call_answers_what_its_call_returned",
    "a_raise_from_the_call_propagates",
    "a_cancel_propagates_through_each_member",
    "without_replay_each_invocation_awaits",
    "a_repeated_activity_answers_its_record",
    "a_recorded_raise_raises_again",
    "distinct_activities_each_await",
    "members_cooperate_with_the_loop",
    "runs_with_partners",
)
_REPLAY_ROWS = list(_ROWS[7:10])
_Call = Callable[[], Awaitable[Any]]


def _check(make: Any) -> ConformanceReport:
    return asyncio.run(
        check_conformance(DurableExecutorCase(make=make, timeout_seconds=5))
    )


def _not_passed(report: ConformanceReport) -> List[tuple]:
    return [
        (item.check, item.status.value)
        for item in report.findings
        if item.status is not CheckStatus.PASSED
    ]


def test_the_suite_has_its_rows_in_order() -> None:
    report = _check(MinimalDurableExecutor)
    assert tuple(item.check for item in report.findings) == _ROWS
    assert report.interface == "AbstractDurableExecutor"


def test_the_entry_names_the_case_and_the_package_exports_it() -> None:
    assert "DurableExecutorCase" in fairlib.conformance.__all__
    assert "MinimalDurableExecutor" in partners.__all__
    assert fairlib.DurableExecutorCase is DurableExecutorCase
    assert fairlib.AbstractDurableExecutor is AbstractDurableExecutor
    assert {"AbstractDurableExecutor", "DurableExecutorCase"} <= set(fairlib.__all__)


@pytest.mark.parametrize(
    "make, not_applicable",
    [
        (MinimalDurableExecutor, _REPLAY_ROWS),
        (RecordingExecutor, ["without_replay_each_invocation_awaits"]),
    ],
    ids=["awaits", "records"],
)
def test_a_conforming_executor_passes_every_row_that_applies(
    make: Any, not_applicable: List[str]
) -> None:
    report = _check(make)
    assert _not_passed(report) == [(row, "not_applicable") for row in not_applicable]
    assert report.ok


def test_make_must_return_a_durable_executor() -> None:
    report = _check(lambda: object())
    assert all(item.status is CheckStatus.FAILED for item in report.findings)
    assert "not of AbstractDurableExecutor" in report.findings[0].detail


class _NotABool(MinimalDurableExecutor):
    @property
    def replays(self) -> Any:
        return "no"


class _Drifts(RecordingExecutor):
    def __init__(self) -> None:
        super().__init__()
        self._reads = itertools.cycle([True, False])

    @property
    def replays(self) -> bool:
        return next(self._reads)


class _SyncModelCall(MinimalDurableExecutor):
    def model_call(self, call: _Call, **ids: Any) -> Any:
        return "not awaited"


class _WrongToolAnswer(MinimalDurableExecutor):
    async def tool_call(self, call: _Call, **ids: Any) -> Any:
        await call()
        return "another answer"


class _Swallows(MinimalDurableExecutor):
    async def model_call(self, call: _Call, **ids: Any) -> Any:
        try:
            return await call()
        except Exception:
            return "swallowed"


class _SwallowsTheCancel(MinimalDurableExecutor):
    async def tool_call(self, call: _Call, **ids: Any) -> Any:
        try:
            return await call()
        except asyncio.CancelledError:
            return "swallowed"


class _ClaimsReplayButAwaits(MinimalDurableExecutor):
    @property
    def replays(self) -> bool:
        return True


class _RecordsButDeclaresFalse(RecordingExecutor):
    @property
    def replays(self) -> bool:
        return False


class _IgnoresTheAttempt(RecordingExecutor):
    async def model_call(self, call: _Call, *, step: int, **ids: Any) -> Any:
        return await self._activity(("model", step, 1), call)


class _Blocks(MinimalDurableExecutor):
    async def model_call(self, call: _Call, **ids: Any) -> Any:
        time.sleep(0.3)
        return await call()


@pytest.mark.parametrize(
    "make, failing",
    [
        (_NotABool, ["replays_is_a_stable_bool"]),
        (_Drifts, ["replays_is_a_stable_bool"]),
        (
            _SyncModelCall,
            [
                "members_give_awaitables",
                "model_call_answers_what_its_call_returned",
                "a_raise_from_the_call_propagates",
                "a_cancel_propagates_through_each_member",
                "without_replay_each_invocation_awaits",
                "runs_with_partners",
            ],
        ),
        (
            _WrongToolAnswer,
            [
                "tool_call_answers_what_its_call_returned",
                "without_replay_each_invocation_awaits",
                "runs_with_partners",
            ],
        ),
        (_Swallows, ["a_raise_from_the_call_propagates"]),
        (_SwallowsTheCancel, ["a_cancel_propagates_through_each_member"]),
        (_ClaimsReplayButAwaits, _REPLAY_ROWS[:2]),
        (_RecordsButDeclaresFalse, ["without_replay_each_invocation_awaits"]),
        (_IgnoresTheAttempt, ["distinct_activities_each_await"]),
        (_Blocks, ["members_cooperate_with_the_loop"]),
    ],
    ids=lambda value: value.__name__ if isinstance(value, type) else "",
)
def test_a_broken_executor_fails_only_the_rows_of_its_breach(
    make: Any, failing: List[str]
) -> None:
    report = _check(make)
    assert [item.check for item in report.failures] == failing
    assert not report.not_observed
