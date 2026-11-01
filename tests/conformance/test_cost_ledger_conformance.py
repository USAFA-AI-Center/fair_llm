# <NOT_REVIEWED>
"""The cost ledger and pricing suites, their minimal partners, and what makes each row fail."""

from __future__ import annotations

import asyncio
import inspect
import math
import threading
import time
from decimal import Decimal
from typing import Any, Dict, Optional

import pytest

import fairlib
from fairlib import (
    AbstractCostLedger,
    CostLedgerCase,
    CostRates,
    PricingCase,
    check_conformance,
)
from fairlib.conformance import CheckStatus, ConformanceReport
from fairlib.conformance.cost_ledgers import SUITE
from fairlib.conformance.partners import MinimalCostLedger, minimal_pricing
from fairlib.core.budget import _ProcessLedger
from fairlib.core.errors import ConfigurationError, DayLedgerBusyError
from fairlib.core.message import Usage

# The longest a whole suite run may take; a call under test has its own bound.
_RUN_BOUND_S = 120.0
# The bound a planted ledger runs under, so one that hangs costs little.
_CALL_BOUND_S = 2.0


def _check(case: Any) -> ConformanceReport:
    async def bounded() -> ConformanceReport:
        return await asyncio.wait_for(check_conformance(case), _RUN_BOUND_S)

    return asyncio.run(bounded())


def _failed_rows(report: ConformanceReport) -> set:
    return {finding.check for finding in report.failures}


def _status(report: ConformanceReport, row: str) -> CheckStatus:
    return next(f.status for f in report.findings if f.check == row)


def _detail(report: ConformanceReport, row: str) -> str:
    return next(f.detail for f in report.findings if f.check == row)


def _refuse_junk(usd: float, ceiling: float) -> None:
    """What every planted reserve keeps of the contract, so that only its breach fails."""
    if not (math.isfinite(usd) and math.isfinite(ceiling)) or usd < 0 or ceiling < 0:
        raise ConfigurationError("a usd or ceiling this ledger cannot record")


def _refuse_junk_deltas(deltas: Any) -> None:
    if not all(math.isfinite(delta) for delta in deltas.values()):
        raise ConfigurationError("a delta this ledger cannot record")


class _SyncSpent(MinimalCostLedger):
    """spent is a plain function, so a caller has nothing to await."""

    def spent(self, day):  # type: ignore[override]
        with self._lock:
            return self._days.get(day, 0.0)


class _HoldsTheLoop(MinimalCostLedger):
    """Holds the loop once, past the budget the suite allows."""

    blocked = False

    async def spent(self, day):
        if not self.blocked:
            self.blocked = True
            time.sleep(0.25)
        return await super().spent(day)


class _AnUnwrittenDayIsHalf(MinimalCostLedger):
    async def spent(self, day):
        with self._lock:
            return self._days.get(day, 0.5)


class _ReserveAnswersTheAmount(MinimalCostLedger):
    async def reserve(self, day, usd, ceiling):
        total = await super().reserve(day, usd, ceiling)
        return None if total is None else usd


class _RefusesAtTheCeiling(MinimalCostLedger):
    async def reserve(self, day, usd, ceiling):
        _refuse_junk(usd, ceiling)
        if ceiling > 0.0 and await self.spent(day) + usd >= ceiling:
            return None
        return await super().reserve(day, usd, ceiling)


class _TakesWhatFits(MinimalCostLedger):
    """A reserve larger than the whole ceiling is refused, and fills the day anyway."""

    async def reserve(self, day, usd, ceiling):
        _refuse_junk(usd, ceiling)
        if ceiling > 0.0 and usd > ceiling:
            with self._lock:
                self._days[day] = ceiling
            return None
        return await super().reserve(day, usd, ceiling)


class _ZeroIsACeiling(MinimalCostLedger):
    async def reserve(self, day, usd, ceiling):
        if ceiling == 0.0:
            return None
        return await super().reserve(day, usd, ceiling)


class _ReadsAwaitsWrites(MinimalCostLedger):
    """Reads, awaits and writes, under a lock only another thread waits on.

    So calls on one loop race, and calls on two loops take turns.
    """

    def __init__(self) -> None:
        super().__init__()
        self._turn = threading.RLock()

    async def reserve(self, day, usd, ceiling):
        _refuse_junk(usd, ceiling)
        with self._turn:
            total = await self.spent(day) + usd
            await asyncio.sleep(0)
            if 0.0 < ceiling < total:
                return None
            with self._lock:
                self._days[day] = total
            return total


class _HoldsAnAsyncioLock(MinimalCostLedger):
    """One asyncio.Lock across every loop, held across an await."""

    def __init__(self) -> None:
        super().__init__()
        self._turn = asyncio.Lock()

    async def reserve(self, day, usd, ceiling):
        async with self._turn:
            await asyncio.sleep(0)
            return await super().reserve(day, usd, ceiling)

    async def apply(self, deltas):
        async with self._turn:
            await asyncio.sleep(0)
            return await super().apply(deltas)


class _HoldsALockPerLoop(MinimalCostLedger):
    """Calls on one loop take turns, and calls on two loops read, wait and write at once."""

    def __init__(self) -> None:
        super().__init__()
        self._turns: Dict[object, asyncio.Lock] = {}

    def _turn(self) -> asyncio.Lock:
        return self._turns.setdefault(asyncio.get_running_loop(), asyncio.Lock())

    async def reserve(self, day, usd, ceiling):
        _refuse_junk(usd, ceiling)
        async with self._turn():
            total = self._days.get(day, 0.0) + usd
            await asyncio.sleep(0.002)
            if 0.0 < ceiling < total:
                return None
            self._days[day] = total
            return total

    async def apply(self, deltas):
        _refuse_junk_deltas(deltas)
        async with self._turn():
            totals = {
                day: max(0.0, self._days.get(day, 0.0) + delta)
                for day, delta in deltas.items()
            }
            await asyncio.sleep(0.002)
            self._days.update(totals)
            return totals


class _AnswersEveryDay(MinimalCostLedger):
    async def apply(self, deltas):
        await super().apply(deltas)
        if not deltas:
            return {}
        with self._lock:
            return dict(self._days)


class _NoFloor(MinimalCostLedger):
    async def apply(self, deltas):
        _refuse_junk_deltas(deltas)
        with self._lock:
            totals = {
                day: self._days.get(day, 0.0) + delta for day, delta in deltas.items()
            }
            self._days.update(totals)
            return totals


class _KeysByMonth(MinimalCostLedger):
    async def spent(self, day):
        return await super().spent(day[:7])

    async def reserve(self, day, usd, ceiling):
        return await super().reserve(day[:7], usd, ceiling)

    async def apply(self, deltas):
        totals = await super().apply({day[:7]: delta for day, delta in deltas.items()})
        return {day: totals[day[:7]] for day in deltas}


class _AnEmptyApplyAnswersEveryDay(MinimalCostLedger):
    async def apply(self, deltas):
        if not deltas:
            with self._lock:
                return dict(self._days)
        return await super().apply(deltas)


class _SwallowsNan(MinimalCostLedger):
    """NaN reads as nothing to add, so what it cannot record passes as a zero."""

    async def reserve(self, day, usd, ceiling):
        return await super().reserve(
            day,
            0.0 if math.isnan(usd) else usd,
            0.0 if math.isnan(ceiling) else ceiling,
        )

    async def apply(self, deltas):
        return await super().apply(
            {day: delta for day, delta in deltas.items() if not math.isnan(delta)}
        )


class _HalfWritesOnACancel(MinimalCostLedger):
    """Writes each day of an apply in a step of its own, so a cancel lands between them."""

    async def apply(self, deltas):
        _refuse_junk_deltas(deltas)
        totals = {}
        for day, delta in deltas.items():
            totals.update(await super().apply({day: delta}))
            await asyncio.sleep(0)
        return totals


class _HoldsApart(MinimalCostLedger):
    """Keeps what reserve holds apart from what apply charges, so a release frees nothing."""

    def __init__(self) -> None:
        super().__init__()
        self._holds: Dict[str, float] = {}

    async def spent(self, day):
        with self._lock:
            return self._days.get(day, 0.0) + self._holds.get(day, 0.0)

    async def reserve(self, day, usd, ceiling):
        _refuse_junk(usd, ceiling)
        with self._lock:
            total = self._days.get(day, 0.0) + self._holds.get(day, 0.0) + usd
            if 0.0 < ceiling < total:
                return None
            self._holds[day] = self._holds.get(day, 0.0) + usd
            return total

    async def apply(self, deltas):
        totals = await super().apply(deltas)
        with self._lock:
            return {
                day: total + self._holds.get(day, 0.0) for day, total in totals.items()
            }


class _CancelsItsAwaiterAndWritesAnyway(MinimalCostLedger):
    """Writes on a thread after a moment, and a cancel leaves that thread writing."""

    moment_seconds = 0.1

    async def reserve(self, day, usd, ceiling):
        _refuse_junk(usd, ceiling)

        def write():
            time.sleep(self.moment_seconds)
            with self._lock:
                total = self._days.get(day, 0.0) + usd
                if 0.0 < ceiling < total:
                    return None
                self._days[day] = total
                return total

        return await asyncio.to_thread(write)

    async def apply(self, deltas):
        _refuse_junk_deltas(deltas)

        def write():
            time.sleep(self.moment_seconds)
            with self._lock:
                totals = {
                    day: max(0.0, self._days.get(day, 0.0) + delta)
                    for day, delta in deltas.items()
                }
                self._days.update(totals)
                return totals

        return await asyncio.to_thread(write)


class _BusyInRawWords(MinimalCostLedger):
    async def reserve(self, day, usd, ceiling):
        raise ConnectionError("the database went away")


class _BusyButItWrote(MinimalCostLedger):
    async def reserve(self, day, usd, ceiling):
        await super().reserve(day, usd, ceiling)
        raise DayLedgerBusyError("busy, and it wrote all the same")


_NEVER_UNAVAILABLE = {"never_unavailable": True}


_ONE_PER_ROW = [
    (_SyncSpent, _NEVER_UNAVAILABLE, "gives_awaitables"),
    (_HoldsTheLoop, _NEVER_UNAVAILABLE, "members_cooperate"),
    (_AnUnwrittenDayIsHalf, _NEVER_UNAVAILABLE, "an_unwritten_day_totals_zero"),
    (_ReserveAnswersTheAmount, _NEVER_UNAVAILABLE, "reserve_answers_the_new_total"),
    (
        _RefusesAtTheCeiling,
        _NEVER_UNAVAILABLE,
        "a_total_equal_to_the_ceiling_is_allowed",
    ),
    (_TakesWhatFits, _NEVER_UNAVAILABLE, "a_reserve_over_the_ceiling_changes_nothing"),
    (_ZeroIsACeiling, _NEVER_UNAVAILABLE, "a_ceiling_of_zero_means_none"),
    (_ReadsAwaitsWrites, _NEVER_UNAVAILABLE, "reserves_are_atomic"),
    (
        _HoldsAnAsyncioLock,
        _NEVER_UNAVAILABLE,
        "calls_from_two_event_loops_lose_no_update",
    ),
    (
        _HoldsALockPerLoop,
        _NEVER_UNAVAILABLE,
        "calls_from_two_event_loops_lose_no_update",
    ),
    (_AnswersEveryDay, _NEVER_UNAVAILABLE, "apply_adds_and_answers_the_touched_days"),
    (_NoFloor, _NEVER_UNAVAILABLE, "a_delta_never_takes_a_day_below_zero"),
    (_KeysByMonth, _NEVER_UNAVAILABLE, "days_are_independent"),
    (
        _AnEmptyApplyAnswersEveryDay,
        _NEVER_UNAVAILABLE,
        "an_empty_apply_changes_nothing",
    ),
    (_SwallowsNan, _NEVER_UNAVAILABLE, "refuses_what_it_cannot_record"),
    (
        _HalfWritesOnACancel,
        _NEVER_UNAVAILABLE,
        "a_cancelled_call_took_effect_or_left_no_trace",
    ),
    (
        _CancelsItsAwaiterAndWritesAnyway,
        _NEVER_UNAVAILABLE,
        "a_cancelled_call_took_effect_or_left_no_trace",
    ),
    (
        MinimalCostLedger,
        {"make_unavailable": _BusyInRawWords},
        "refuses_while_unavailable",
    ),
    (
        MinimalCostLedger,
        {"make_unavailable": _BusyButItWrote},
        "refuses_while_unavailable",
    ),
    (
        MinimalCostLedger,
        {"make_unavailable": MinimalCostLedger},
        "refuses_while_unavailable",
    ),
    (_HoldsApart, _NEVER_UNAVAILABLE, "budgets_on_one_ledger_see_one_total"),
]


@pytest.mark.parametrize(
    ("planted", "declared", "row"),
    _ONE_PER_ROW,
    ids=[
        f"{planted.__name__}-{row}"
        if planted is not MinimalCostLedger
        else f"{declared['make_unavailable'].__name__}-{row}"
        for planted, declared, row in _ONE_PER_ROW
    ],
)
def test_a_planted_breach_fails_exactly_its_row(planted, declared, row) -> None:
    report = _check(
        CostLedgerCase(make=planted, timeout_seconds=_CALL_BOUND_S, **declared)
    )
    assert _failed_rows(report) == {row}, report.render()
    assert not report.ok


def test_every_row_has_a_breach_that_fails_it() -> None:
    assert {row for _, _, row in _ONE_PER_ROW} == {c.name for c in SUITE.checks}


def test_the_rows_of_the_table() -> None:
    assert [check.name for check in SUITE.checks] == [
        "gives_awaitables",
        "members_cooperate",
        "an_unwritten_day_totals_zero",
        "reserve_answers_the_new_total",
        "a_total_equal_to_the_ceiling_is_allowed",
        "a_reserve_over_the_ceiling_changes_nothing",
        "a_ceiling_of_zero_means_none",
        "reserves_are_atomic",
        "calls_from_two_event_loops_lose_no_update",
        "apply_adds_and_answers_the_touched_days",
        "a_delta_never_takes_a_day_below_zero",
        "days_are_independent",
        "an_empty_apply_changes_nothing",
        "refuses_what_it_cannot_record",
        "a_cancelled_call_took_effect_or_left_no_trace",
        "refuses_while_unavailable",
        "budgets_on_one_ledger_see_one_total",
    ]


def _proved(report: ConformanceReport) -> None:
    assert report.ok, report.render()
    assert not report.not_observed, report.render()


def test_the_minimal_ledger_conforms() -> None:
    report = _check(CostLedgerCase(make=MinimalCostLedger, never_unavailable=True))
    assert report.interface == "AbstractCostLedger"
    assert report.subject == "MinimalCostLedger"
    _proved(report)


def test_a_budgets_own_ledger_conforms() -> None:
    _proved(_check(CostLedgerCase(make=_ProcessLedger, never_unavailable=True)))


class _KeepsDecimals(AbstractCostLedger):
    """Stores decimals, so its floats are near the sums the suite adds, not equal."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._days: Dict[str, Decimal] = {}

    @staticmethod
    def _rounded(value: Decimal) -> float:
        return float(value) * (1.0 + 1e-10)

    async def spent(self, day):
        with self._lock:
            return self._rounded(self._days.get(day, Decimal(0)))

    async def reserve(self, day, usd, ceiling):
        _refuse_junk(usd, ceiling)
        with self._lock:
            total = self._days.get(day, Decimal(0)) + Decimal(str(usd))
            if ceiling > 0.0 and total > Decimal(str(ceiling)):
                return None
            self._days[day] = total
            return self._rounded(total)

    async def apply(self, deltas):
        _refuse_junk_deltas(deltas)
        with self._lock:
            totals = {
                day: max(Decimal(0), self._days.get(day, Decimal(0)) + Decimal(str(d)))
                for day, d in deltas.items()
            }
            self._days.update(totals)
            return {day: self._rounded(total) for day, total in totals.items()}


def test_a_ledger_that_stores_decimals_conforms() -> None:
    _proved(_check(CostLedgerCase(make=_KeepsDecimals, never_unavailable=True)))


class _ReadsAwaitsWritesWithNoLock(MinimalCostLedger):
    """The plain race: every reserve and apply reads, awaits and then writes what it read."""

    async def reserve(self, day, usd, ceiling):
        _refuse_junk(usd, ceiling)
        total = self._days.get(day, 0.0) + usd
        await asyncio.sleep(0)
        if 0.0 < ceiling < total:
            return None
        self._days[day] = total
        return total

    async def apply(self, deltas):
        _refuse_junk_deltas(deltas)
        totals = {
            day: max(0.0, self._days.get(day, 0.0) + delta)
            for day, delta in deltas.items()
        }
        await asyncio.sleep(0)
        self._days.update(totals)
        return totals


def test_the_plain_race_fails_the_two_rows_that_race() -> None:
    report = _check(
        CostLedgerCase(
            make=_ReadsAwaitsWritesWithNoLock,
            never_unavailable=True,
            timeout_seconds=_CALL_BOUND_S,
        )
    )
    assert _failed_rows(report) == {
        "reserves_are_atomic",
        "calls_from_two_event_loops_lose_no_update",
    }, report.render()


def test_the_two_loop_row_states_what_an_asyncio_lock_did() -> None:
    report = _check(
        CostLedgerCase(
            make=_HoldsAnAsyncioLock,
            never_unavailable=True,
            timeout_seconds=_CALL_BOUND_S,
        )
    )
    detail = _detail(report, "calls_from_two_event_loops_lose_no_update")
    assert "RuntimeError" in detail or "timeout" in detail, report.render()


class _NeverAnswers(MinimalCostLedger):
    async def spent(self, day):
        await asyncio.Event().wait()

    async def reserve(self, day, usd, ceiling):
        await asyncio.Event().wait()

    async def apply(self, deltas):
        await asyncio.Event().wait()


def test_a_ledger_that_never_answers_fails_and_the_run_ends() -> None:
    started = time.monotonic()
    report = _check(
        CostLedgerCase(make=_NeverAnswers, never_unavailable=True, timeout_seconds=0.1)
    )
    assert time.monotonic() - started < _RUN_BOUND_S / 2
    assert "reserves_are_atomic" in _failed_rows(report)
    assert "calls_from_two_event_loops_lose_no_update" in _failed_rows(report)
    assert "a_cancelled_call_took_effect_or_left_no_trace" in _failed_rows(report)


class _TakesEffectThenCancels(MinimalCostLedger):
    """A cancel that lands after its write reports nothing took effect."""

    async def reserve(self, day, usd, ceiling):
        total = await super().reserve(day, usd, ceiling)
        await asyncio.sleep(0)
        return total


class _ACancelEndsInAnotherWay(MinimalCostLedger):
    async def apply(self, deltas):
        try:
            await asyncio.sleep(0)
        except asyncio.CancelledError:
            raise DayLedgerBusyError("a third way to end a cancelled call") from None
        return await super().apply(deltas)


class _TakesRealTimeAndCancelsAfterItsWrite(MinimalCostLedger):
    """A write some milliseconds into the call, and a cancel past it reports no effect."""

    async def apply(self, deltas):
        _refuse_junk_deltas(deltas)
        await asyncio.sleep(0.003)
        totals = await super().apply(deltas)
        await asyncio.sleep(0.03)
        return totals


class _IgnoresACancelAndLosesTheAnswer(MinimalCostLedger):
    """It swallows the cancel, and answers without having written."""

    async def reserve(self, day, usd, ceiling):
        try:
            await asyncio.sleep(0)
        except asyncio.CancelledError:
            return await self.spent(day) + usd
        return await super().reserve(day, usd, ceiling)


@pytest.mark.parametrize(
    "planted",
    [
        _TakesEffectThenCancels,
        _ACancelEndsInAnotherWay,
        _IgnoresACancelAndLosesTheAnswer,
        _TakesRealTimeAndCancelsAfterItsWrite,
    ],
    ids=lambda planted: planted.__name__,
)
def test_each_wrong_ending_of_a_cancel_fails_the_cancel_row(planted) -> None:
    report = _check(
        CostLedgerCase(
            make=planted, never_unavailable=True, timeout_seconds=_CALL_BOUND_S
        )
    )
    assert _failed_rows(report) == {"a_cancelled_call_took_effect_or_left_no_trace"}, (
        report.render()
    )


def test_neither_declaration_leaves_the_unavailable_row_not_observed() -> None:
    report = _check(CostLedgerCase(make=MinimalCostLedger))
    assert _status(report, "refuses_while_unavailable") is CheckStatus.NOT_OBSERVED
    assert not report.failures
    assert not report.ok


def test_never_unavailable_is_not_applicable_and_proves_the_report() -> None:
    report = _check(CostLedgerCase(make=MinimalCostLedger, never_unavailable=True))
    assert _status(report, "refuses_while_unavailable") is CheckStatus.NOT_APPLICABLE
    assert report.ok


def test_both_declarations_are_refused_when_the_case_is_built() -> None:
    with pytest.raises(ConfigurationError, match="make_unavailable"):
        CostLedgerCase(
            make=MinimalCostLedger,
            make_unavailable=MinimalCostLedger,
            never_unavailable=True,
        )


def test_a_make_unavailable_that_cannot_be_called_is_refused_when_the_case_is_built() -> (
    None
):
    with pytest.raises(ConfigurationError, match="make_unavailable"):
        CostLedgerCase(make=MinimalCostLedger, make_unavailable="not callable")  # type: ignore[arg-type]


def test_a_make_unavailable_that_makes_no_ledger_fails_its_row() -> None:
    report = _check(
        CostLedgerCase(
            make=MinimalCostLedger,
            make_unavailable=lambda: "not a ledger",
            timeout_seconds=_CALL_BOUND_S,
        )
    )
    assert _failed_rows(report) == {"refuses_while_unavailable"}, report.render()


def test_a_ledger_shared_across_rows_is_refused() -> None:
    shared = MinimalCostLedger()
    report = _check(CostLedgerCase(make=lambda: shared, never_unavailable=True))
    assert not report.ok
    assert "same object" in report.findings[0].detail


def test_the_cooperate_row_names_the_gap_and_the_member() -> None:
    report = _check(CostLedgerCase(make=MinimalCostLedger, never_unavailable=True))
    detail = _detail(report, "members_cooperate")
    assert "the loop's largest gap was" in detail
    assert "during" in detail


def test_the_contract_is_async_only() -> None:
    assert AbstractCostLedger.__abstractmethods__ == {"spent", "reserve", "apply"}
    for member in AbstractCostLedger.__abstractmethods__:
        assert inspect.iscoroutinefunction(getattr(AbstractCostLedger, member))


def test_the_root_exports_the_cases() -> None:
    assert fairlib.CostLedgerCase is CostLedgerCase
    assert fairlib.PricingCase is PricingCase
    assert "CostLedgerCase" in fairlib.__all__
    assert "PricingCase" in fairlib.__all__


# Pricing


def _priced(subject: Any, **kwargs: Any) -> ConformanceReport:
    kwargs.setdefault("timeout_seconds", _CALL_BOUND_S)
    return _check(PricingCase(make=lambda: subject, **kwargs))


def test_the_minimal_pricing_conforms() -> None:
    report = _priced(minimal_pricing, never_fails=True)
    assert report.interface == "Pricing"
    _proved(report)


def test_the_shipped_rates_conform_and_refuse_a_charge_too_large_to_state() -> None:
    _proved(
        _check(
            PricingCase(
                make=lambda: CostRates(
                    usd_per_prompt_token=1e-6, usd_per_completion_token=2e-6
                ),
                never_fails=True,
            )
        )
    )
    _proved(
        _check(
            PricingCase(
                make=lambda: CostRates(usd_per_prompt_token=1e300),
                failing_arguments=(Usage(prompt_tokens=10**18),),
            )
        )
    )


async def _a_nan_price(usage: Usage) -> float:
    return math.nan


async def _an_infinite_price(usage: Usage) -> float:
    return math.inf


async def _a_negative_price(usage: Usage) -> float:
    return -1.0


async def _a_nan_for_a_usage_with_nothing_on_it(usage: Usage) -> float:
    return math.nan if usage.prompt_tokens is None else 1.0


async def _reads_a_count_it_was_not_given(usage: Usage) -> float:
    return usage.prompt_tokens * 1e-6  # type: ignore[operator]


async def _a_nan_for_a_usage_with_no_model(usage: Usage) -> float:
    return math.nan if usage.model is None else 1.0


async def _an_int_price(usage: Usage) -> float:
    return 1  # type: ignore[return-value]


def _a_sync_price(usage: Usage) -> float:
    return 1.0


async def _holds_the_loop(usage: Usage) -> float:
    time.sleep(0.25)
    return 1.0


@pytest.mark.parametrize(
    ("subject", "row"),
    [
        (_a_nan_price, "answers_a_finite_price_of_zero_or_more"),
        (_an_infinite_price, "answers_a_finite_price_of_zero_or_more"),
        (_a_negative_price, "answers_a_finite_price_of_zero_or_more"),
        (
            _a_nan_for_a_usage_with_nothing_on_it,
            "answers_a_finite_price_of_zero_or_more",
        ),
        (_reads_a_count_it_was_not_given, "answers_a_finite_price_of_zero_or_more"),
        (_a_nan_for_a_usage_with_no_model, "answers_a_finite_price_of_zero_or_more"),
        (_an_int_price, "returns_the_contract_type"),
        (_a_sync_price, "gives_an_awaitable"),
        (_holds_the_loop, "cooperates_with_the_loop"),
    ],
    ids=lambda value: getattr(value, "__name__", value),
)
def test_a_pricing_that_breaks_a_rule_fails_only_that_row(subject, row) -> None:
    report = _priced(subject, never_fails=True)
    assert [f.check for f in report.failures] == [row], report.render()


def test_a_raw_refusal_fails_only_the_failure_row() -> None:
    async def raises_raw(usage: Usage) -> float:
        if usage.prompt_tokens == 7:
            raise ValueError("I cannot price seven")
        return 1.0

    report = _priced(raises_raw, failing_arguments=(Usage(prompt_tokens=7),))
    assert [f.check for f in report.failures] == ["failure_is_typed"], report.render()


def test_a_price_that_answers_a_failing_sample_fails_only_the_failure_row() -> None:
    report = _priced(minimal_pricing, failing_arguments=(Usage(prompt_tokens=7),))
    assert [f.check for f in report.failures] == ["failure_is_typed"], report.render()


def test_a_pricing_with_no_failure_declared_is_not_observed() -> None:
    report = _priced(minimal_pricing)
    assert _status(report, "failure_is_typed") is CheckStatus.NOT_OBSERVED
    assert not report.ok


def test_a_pricing_that_routes_by_model_is_held_to_the_model_it_names() -> None:
    """It refuses what it does not know: a typed refusal is its right without a model."""

    async def by_model(usage: Usage) -> float:
        if usage.model != "known":
            raise ConfigurationError(f"no price for {usage.model}")
        return 0.5

    _proved(
        _priced(by_model, model="known", failing_arguments=(Usage(model="unknown"),))
    )
    refuses_the_named_model = _priced(by_model, failing_arguments=(Usage(),))
    assert _failed_rows(refuses_the_named_model) >= {
        "answers_a_finite_price_of_zero_or_more"
    }


def test_a_slow_refusal_of_a_usage_with_no_model_is_a_timeout_and_no_refusal() -> None:
    async def hangs_with_no_model(usage: Usage) -> float:
        if usage.model is None:
            await asyncio.Event().wait()
        return 1.0

    report = _priced(hangs_with_no_model, never_fails=True, timeout_seconds=0.1)
    assert [f.check for f in report.failures] == [
        "answers_a_finite_price_of_zero_or_more"
    ], report.render()


@pytest.mark.parametrize("model", [None, "", 3])
def test_a_case_model_that_names_nothing_is_refused_when_the_case_is_built(
    model: Optional[object],
) -> None:
    with pytest.raises(ConfigurationError, match="PricingCase.model"):
        PricingCase(make=lambda: minimal_pricing, model=model)  # type: ignore[arg-type]
