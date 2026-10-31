# <NOT_REVIEWED>
"""The shared arm of every callable contract, proven on a contract only these tests declare.

The contract is an async callable that takes one str and returns an int.
Later suites name a real callable; the arm's rows are the same.
"""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass
from typing import Any

import pytest

from fairlib.conformance import CheckStatus, ConformanceReport, check_conformance
from fairlib.conformance import _entry as entry
from fairlib.conformance.callables import (
    CallableCase,
    CallableContract,
    callable_suite,
)
from fairlib.core.errors import ConfigurationError

_ARM = (
    "is_callable",
    "binds_the_contract_arguments",
    "awaitable_when_async",
    "returns_the_contract_type",
    "failure_is_typed",
    "cooperates_with_the_loop",
)


@dataclass(frozen=True, kw_only=True)
class _CountCase(CallableCase):
    """A case for the test's async contract."""


@dataclass(frozen=True, kw_only=True)
class _SyncCountCase(CallableCase):
    """A case for the test's synchronous contract."""


_ASYNC_SUITE = callable_suite(
    CallableContract(name="Count", arguments=("text",), returns=int)
)
_SYNC_SUITE = callable_suite(
    CallableContract(
        name="SyncCount", arguments=("text",), returns=int, asynchronous=False
    )
)


@pytest.fixture(autouse=True)
def _registered(monkeypatch) -> None:
    monkeypatch.setitem(entry._SUITES, _CountCase, _ASYNC_SUITE)
    monkeypatch.setitem(entry._SUITES, _SyncCountCase, _SYNC_SUITE)


async def _count(text: str) -> int:
    await asyncio.sleep(0.01)
    if text == "bad":
        raise ConfigurationError("no")
    return len(text)


def _sync_count(text: str) -> int:
    if text == "bad":
        raise ConfigurationError("no")
    return len(text)


async def _report(subject: Any, **kwargs: Any) -> ConformanceReport:
    kwargs.setdefault("failing_arguments", ("bad",))
    kwargs.setdefault("timeout_seconds", 5.0)
    return await check_conformance(_CountCase(make=lambda: subject, **kwargs))


def _status(report: ConformanceReport, check: str) -> CheckStatus:
    return next(f.status for f in report.findings if f.check == check)


def _detail(report: ConformanceReport, check: str) -> str:
    return next(f.detail for f in report.findings if f.check == check)


def test_the_arm_has_its_six_rows_in_order() -> None:
    assert tuple(check.name for check in _ASYNC_SUITE.checks) == _ARM
    assert {check.duty for check in _ASYNC_SUITE.checks} == {"Count"}


def test_a_callable_suite_appends_its_semantic_rows_after_the_arm() -> None:
    async def run(case, subject):
        raise NotImplementedError

    from fairlib.conformance._runner import Check

    row = Check(name="semantic", duty="Count", run=run)
    suite = callable_suite(
        CallableContract(name="Count", arguments=(), returns=int), (row,)
    )
    assert tuple(check.name for check in suite.checks) == (*_ARM, "semantic")


@pytest.mark.asyncio
async def test_a_conforming_async_callable_passes_every_row() -> None:
    report = await _report(_count)
    assert report.ok, report.render()
    assert {f.status for f in report.findings} == {CheckStatus.PASSED}
    assert report.interface == "Count"


@pytest.mark.asyncio
async def test_a_conforming_sync_callable_passes_and_the_async_rows_do_not_apply() -> (
    None
):
    report = await check_conformance(
        _SyncCountCase(make=lambda: _sync_count, failing_arguments=("bad",))
    )
    assert report.ok, report.render()
    assert _status(report, "awaitable_when_async") is CheckStatus.NOT_APPLICABLE
    assert _status(report, "cooperates_with_the_loop") is CheckStatus.NOT_APPLICABLE
    assert _status(report, "returns_the_contract_type") is CheckStatus.PASSED
    assert _status(report, "failure_is_typed") is CheckStatus.PASSED


@pytest.mark.asyncio
async def test_a_stateless_function_may_be_returned_twice() -> None:
    """One function has no state to leak, so the fresh-subject rule does not reach it."""
    report = await _report(_count)
    assert all("same object" not in f.detail for f in report.findings)


@pytest.mark.asyncio
async def test_no_failing_sample_leaves_the_failure_row_not_observed() -> None:
    report = await _report(_count, failing_arguments=None)
    assert _status(report, "failure_is_typed") is CheckStatus.NOT_OBSERVED
    assert not report.ok
    assert "not proven" in report.render()


async def _wrong_return(text: str) -> str:
    await asyncio.sleep(0.01)
    if text == "bad":
        raise ConfigurationError("no")
    return text


async def _two_arguments(text: str, other: str) -> int:
    await asyncio.sleep(0.01)
    return 0


def _not_async(text: str) -> int:
    if text == "bad":
        raise ConfigurationError("no")
    return 1


async def _raises_on_the_sample(text: str) -> int:
    await asyncio.sleep(0.01)
    raise ConfigurationError("always")


async def _untyped_failure(text: str) -> int:
    await asyncio.sleep(0.01)
    if text == "bad":
        raise ValueError("untyped")
    return 1


async def _never_fails(text: str) -> int:
    await asyncio.sleep(0.01)
    return 1


async def _holds_the_loop(text: str) -> int:
    if text == "bad":
        raise ConfigurationError("no")
    time.sleep(0.2)
    return 1


async def _blocks_then_awaits(text: str) -> int:
    if text == "bad":
        raise ConfigurationError("no")
    time.sleep(0.2)
    await asyncio.sleep(0.02)
    return 1


async def _awaits_then_blocks(text: str) -> int:
    if text == "bad":
        raise ConfigurationError("no")
    await asyncio.sleep(0.02)
    time.sleep(0.2)
    return 1


async def _blocks_between_awaits(text: str) -> int:
    if text == "bad":
        raise ConfigurationError("no")
    await asyncio.sleep(0.02)
    time.sleep(0.2)
    await asyncio.sleep(0.02)
    return 1


async def _hangs(text: str) -> int:
    await asyncio.sleep(30)
    return 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("subject", "check"),
    [
        ("not a function", "is_callable"),
        (_two_arguments, "binds_the_contract_arguments"),
        (_not_async, "awaitable_when_async"),
        (_wrong_return, "returns_the_contract_type"),
        (_raises_on_the_sample, "returns_the_contract_type"),
        (_untyped_failure, "failure_is_typed"),
        (_never_fails, "failure_is_typed"),
        (_holds_the_loop, "cooperates_with_the_loop"),
        (_blocks_then_awaits, "cooperates_with_the_loop"),
        (_awaits_then_blocks, "cooperates_with_the_loop"),
        (_blocks_between_awaits, "cooperates_with_the_loop"),
    ],
    ids=lambda value: getattr(value, "__name__", value),
)
async def test_a_callable_that_breaks_a_rule_fails_that_row(subject, check) -> None:
    report = await _report(subject)
    assert _status(report, check) is CheckStatus.FAILED, report.render()
    assert not report.ok


@pytest.mark.asyncio
async def test_a_callable_that_hangs_is_a_finding_within_the_bound() -> None:
    started = time.perf_counter()
    report = await _report(_hangs, timeout_seconds=0.1)
    assert time.perf_counter() - started < 10
    assert _status(report, "returns_the_contract_type") is CheckStatus.FAILED


@pytest.mark.asyncio
async def test_a_body_that_never_yields_inside_the_budget_passes_and_the_report_is_ok() -> (
    None
):
    """A fast body cannot have stalled the loop beyond the budget, so it conforms."""

    async def instant(text: str) -> int:
        if text == "bad":
            raise ConfigurationError("no")
        return 1

    report = await _report(instant)
    assert _status(report, "cooperates_with_the_loop") is CheckStatus.PASSED
    assert report.ok, report.render()


@pytest.mark.asyncio
async def test_the_cooperate_row_states_the_largest_gap() -> None:
    held = await _report(_blocks_then_awaits)
    passed = await _report(_count)
    assert "held the event loop for" in _detail(held, "cooperates_with_the_loop")
    assert "largest gap" in _detail(passed, "cooperates_with_the_loop")
    assert " ms" in _detail(passed, "cooperates_with_the_loop")


@pytest.mark.asyncio
async def test_a_call_that_gives_nothing_to_await_leaves_the_cooperate_row_not_observed() -> (
    None
):
    report = await _report(_not_async)
    assert _status(report, "cooperates_with_the_loop") is CheckStatus.NOT_OBSERVED


async def _swallows_and_returns_late(text: str) -> int:
    if text != "bad":
        return 1
    try:
        await asyncio.sleep(30)
    except asyncio.CancelledError:
        pass
    return 0


async def _swallows_and_refuses_late(text: str) -> int:
    if text != "bad":
        return 1
    try:
        await asyncio.sleep(30)
    except asyncio.CancelledError:
        pass
    raise ConfigurationError("a refusal after the bound")


async def _blocks_and_refuses_late(text: str) -> int:
    if text != "bad":
        return 1
    time.sleep(0.2)
    raise ConfigurationError("a refusal after the bound")


async def _times_out_on_its_own(text: str) -> int:
    if text != "bad":
        return 1
    raise asyncio.TimeoutError("its own clock")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "subject",
    [
        _swallows_and_returns_late,
        _swallows_and_refuses_late,
        _blocks_and_refuses_late,
        _times_out_on_its_own,
    ],
    ids=lambda value: value.__name__,
)
async def test_a_blown_deadline_is_not_a_typed_refusal(subject) -> None:
    report = await _report(subject, timeout_seconds=0.05)
    assert _status(report, "failure_is_typed") is CheckStatus.FAILED, report.render()
    assert "exceeded timeout_seconds" in _detail(report, "failure_is_typed")


@pytest.mark.asyncio
async def test_a_refusal_inside_the_bound_stays_typed() -> None:
    report = await _report(_count)
    assert _status(report, "failure_is_typed") is CheckStatus.PASSED
    assert "ConfigurationError" in _detail(report, "failure_is_typed")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "error",
    [KeyboardInterrupt, SystemExit, GeneratorExit, StopIteration],
    ids=lambda value: value.__name__,
)
async def test_a_subjects_interrupt_is_a_finding_that_names_it(error) -> None:
    """Each arrives as a finding at once, never by waiting for the bound or by escaping."""

    def raises(text: str) -> int:
        raise error()

    started = time.perf_counter()
    report = await check_conformance(
        _SyncCountCase(
            make=lambda: raises, failing_arguments=("bad",), timeout_seconds=2.0
        )
    )
    assert time.perf_counter() - started < 1.5
    assert _status(report, "returns_the_contract_type") is CheckStatus.FAILED
    assert error.__name__ in _detail(report, "returns_the_contract_type")


@pytest.mark.asyncio
async def test_a_signature_that_cannot_be_read_is_not_observed() -> None:
    """A builtin with no text signature: the bind cannot be observed, so nothing is claimed."""
    report = await check_conformance(
        _SyncCountCase(make=lambda: int, failing_arguments=("bad",))
    )
    assert _status(report, "binds_the_contract_arguments") is CheckStatus.NOT_OBSERVED


@pytest.mark.asyncio
async def test_a_sync_callable_returning_a_coroutine_fails_the_return_type() -> None:
    report = await check_conformance(
        _SyncCountCase(make=lambda: _count, failing_arguments=("bad",))
    )
    assert _status(report, "returns_the_contract_type") is CheckStatus.FAILED
