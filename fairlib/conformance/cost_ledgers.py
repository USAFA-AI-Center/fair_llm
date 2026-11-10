# <NOT_REVIEWED>
# fairlib/conformance/cost_ledgers.py
"""The cost ledger conformance suite.

Each check gets a fresh, empty ledger and holds it to what AbstractCostLedger
states. Totals are compared with a tolerance, since a ledger may store decimals,
and every figure is read through spent. CostBudget is the concrete owner that
drives a ledger, so the last row uses it as the harness.
"""

from __future__ import annotations

import asyncio
import math
import threading
from dataclasses import dataclass
from typing import (
    Awaitable,
    Callable,
    Dict,
    List,
    Mapping,
    Optional,
    Sequence,
    cast,
)

from fairlib.conformance._report import (
    CheckStatus,
    ConformanceFinding,
    not_applicable,
    not_observed,
)
from fairlib.conformance._runner import (
    Check,
    ConformanceCase,
    Members,
    Suite,
    Wrong,
    answered,
    body_check,
    bound,
    members_cooperate,
    members_give_awaitables,
    started_call,
    touch,
)
from fairlib.conformance._with_partners import missed, partners_row, runs_with_partners
from fairlib.core.budget import CostBudget, utc_day_key
from fairlib.core.errors import (
    BudgetExceededError,
    ConfigurationError,
    DayLedgerBusyError,
    FairlibError,
)
from fairlib.core.event_bus import AgentEventBus
from fairlib.core.interfaces.cost_ledger import AbstractCostLedger
from fairlib.core.limits import exact_isinstance, optional_float, type_name
from fairlib.core.message import Usage

_DUTY_SPENT = "AbstractCostLedger.spent"
_DUTY_RESERVE = "AbstractCostLedger.reserve"
_DUTY_APPLY = "AbstractCostLedger.apply"
_DUTY_CALLS = "AbstractCostLedger"

# Days of different months, so a ledger's own day keys are all that sets them apart.
_DAY = "2001-01-15"
_OTHER_DAY = "2001-02-15"
_NEXT_DAY = "2001-01-16"
_FAR_CEILING = 1_000_000.0

_RACERS = 16
_RACE_CEILING = 5.5
_RACE_FITS = 5

_LOOP_ROUNDS = 3
_LOOP_WAVE = 4
_LOOP_APPLY_USD = 0.25
_LOOP_RESERVE_USD = 0.5

_BUDGET_CEILING = 10.0
_BUDGET_USD_PER_TOKEN = 0.01


class _NotAFigure(FairlibError):
    """What a member answered is not the figure the contract states."""


@dataclass(frozen=True, kw_only=True)
class CostLedgerCase(ConformanceCase[AbstractCostLedger]):
    """A cost ledger to check.

    make takes no arguments and returns a fresh, empty ledger, so a backend over a
    shared store scopes each one to a tenant of its own. A suite cannot make a
    ledger busy, so the case states it: make_unavailable takes no arguments and
    returns a ledger whose reserve refuses with DayLedgerBusyError, and
    never_unavailable declares a ledger that holds nothing outside its process. With
    neither, whether it refuses while unavailable is not observed.

    Raises:
        ConfigurationError: When make_unavailable is not callable, or both are given.
    """

    make_unavailable: Optional[Callable[[], object]] = None
    never_unavailable: bool = False

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.make_unavailable is None:
            return
        if not callable(self.make_unavailable):
            raise ConfigurationError(
                f"CostLedgerCase.make_unavailable is a "
                f"{type_name(self.make_unavailable)}; it is a callable that returns "
                "a ledger whose reserve refuses."
            )
        if self.never_unavailable:
            raise ConfigurationError(
                "CostLedgerCase sets never_unavailable and gives make_unavailable; a "
                "ledger that is never unavailable has no such state, so the case "
                "declares one or the other."
            )


def _figure(answer: object, member: str) -> float:
    figure = optional_float(answer)
    if figure is None or figure < 0.0:
        raise _NotAFigure(
            f"{member} answered a {type_name(answer)} that is not a finite total of "
            "0 or more"
        )
    return figure


def _same(got: float, wanted: float) -> bool:
    return math.isclose(got, wanted, rel_tol=1e-6, abs_tol=1e-9)


async def _spent(
    case: CostLedgerCase, ledger: AbstractCostLedger, day: str = _DAY
) -> float:
    return _figure(await answered(case, lambda: ledger.spent(day)), "spent")


async def _reserved(
    case: CostLedgerCase,
    ledger: AbstractCostLedger,
    usd: float,
    ceiling: float,
    day: str = _DAY,
) -> Optional[float]:
    answer = await answered(case, lambda: ledger.reserve(day, usd, ceiling))
    return None if answer is None else _figure(answer, "reserve")


def _read_totals(answer: object) -> Dict[str, float]:
    if not exact_isinstance(answer, Mapping):
        raise _NotAFigure(f"apply answered a {type_name(answer)}, not a mapping")
    return {
        day: _figure(total, "apply") for day, total in cast(Mapping, answer).items()
    }


async def _applied(
    case: CostLedgerCase, ledger: AbstractCostLedger, deltas: Mapping[str, float]
) -> Dict[str, float]:
    answer = await answered(case, lambda: ledger.apply(deltas))
    return await touch(case, lambda: _read_totals(answer))


async def _total_is(
    case: CostLedgerCase,
    ledger: AbstractCostLedger,
    wanted: float,
    when: str,
    day: str = _DAY,
) -> str:
    """What day's total reads; Wrong when it is not wanted."""
    got = await _spent(case, ledger, day)
    if not _same(got, wanted):
        raise Wrong(f"{when}, spent({day}) is {got}, not {wanted}")
    return f"{when}, spent({day}) is {got}"


def _members(ledger: AbstractCostLedger) -> Members:
    return (
        ("spent", lambda: ledger.spent(_DAY)),
        ("reserve", lambda: ledger.reserve(_DAY, 1.0, _FAR_CEILING)),
        ("apply", lambda: ledger.apply({_DAY: 1.0})),
    )


async def _gives_awaitables(case: CostLedgerCase, ledger: AbstractCostLedger) -> str:
    return await members_give_awaitables(case, _members(ledger))


async def _cooperates(
    case: CostLedgerCase, ledger: AbstractCostLedger
) -> ConformanceFinding:
    return await members_cooperate(case, "members_cooperate", _members(ledger))


async def _an_unwritten_day_totals_zero(
    case: CostLedgerCase, ledger: AbstractCostLedger
) -> str:
    return await _total_is(case, ledger, 0.0, "with nothing written")


async def _reserve_answers_the_new_total(
    case: CostLedgerCase, ledger: AbstractCostLedger
) -> str:
    """A reserve adds to the total, so spent reads back what it holds."""
    total = 0.0
    for usd in (1.5, 2.0):
        total += usd
        answer = await _reserved(case, ledger, usd, _FAR_CEILING)
        if answer is None or not _same(answer, total):
            raise Wrong(f"a reserve to a total of {total} answered {answer}")
        await _total_is(case, ledger, total, "after a reserve")
    return f"two reserves answered the totals 1.5 and {total}, and spent read each back"


async def _a_total_equal_to_the_ceiling_is_allowed(
    case: CostLedgerCase, ledger: AbstractCostLedger
) -> str:
    await _reserved(case, ledger, 2.0, 3.0)
    if await _reserved(case, ledger, 1.0, 3.0) is None:
        raise Wrong("a reserve to a total of exactly the ceiling answered None")
    return await _total_is(case, ledger, 3.0, "at the ceiling")


async def _a_reserve_over_the_ceiling_changes_nothing(
    case: CostLedgerCase, ledger: AbstractCostLedger
) -> str:
    """Refused for what the day holds, and refused for being over the ceiling alone."""
    await _reserved(case, ledger, 2.0, 3.0)
    if await _reserved(case, ledger, 2.0, 3.0) is not None:
        raise Wrong("a reserve over the ceiling did not answer None")
    await _total_is(case, ledger, 2.0, "after a reserve over the ceiling")
    before = await _spent(case, ledger, _OTHER_DAY)
    if await _reserved(case, ledger, 10.0, 3.0, _OTHER_DAY) is not None:
        raise Wrong("a reserve of more than the whole ceiling did not answer None")
    return await _total_is(
        case, ledger, before, "after a reserve of more than the ceiling", _OTHER_DAY
    )


async def _a_ceiling_of_zero_means_none(
    case: CostLedgerCase, ledger: AbstractCostLedger
) -> str:
    if await _reserved(case, ledger, 1_000.0, 0.0) is None:
        raise Wrong("a reserve with a ceiling of 0 answered None")
    return await _total_is(case, ledger, 1_000.0, "with a ceiling of 0")


async def _reserves_are_atomic(case: CostLedgerCase, ledger: AbstractCostLedger) -> str:
    """Every reserve is begun before any is awaited, so a read and a write are torn apart."""
    calls: List[Awaitable[object]] = []
    for _ in range(_RACERS):
        started = await started_call(
            case, lambda: ledger.reserve(_DAY, 1.0, _RACE_CEILING)
        )
        if started is not None:
            calls.append(bound(case, started))
    # Every call ends before the first failure is raised, so none outlives the row.
    answers = await asyncio.gather(*calls, return_exceptions=True)
    for answer in answers:
        if exact_isinstance(answer, BaseException):
            raise cast(BaseException, answer)
    fitted = sum(1 for answer in answers if answer is not None)
    if fitted != _RACE_FITS:
        raise Wrong(
            f"{_RACERS} reserves at once against room for {_RACE_FITS}: "
            f"{fitted} were answered"
        )
    return await _total_is(case, ledger, float(_RACE_FITS), "after the race")


async def _wave(
    case: CostLedgerCase,
    gate: threading.Barrier,
    begin: Sequence[Callable[[], Awaitable[object]]],
) -> None:
    """One loop's calls at once, begun as the other loop begins its own.

    The gate is met with nothing in flight, then again once each call has run to
    its first await, so neither loop's calls can end before the other's have begun.
    """
    await asyncio.to_thread(gate.wait, case.timeout_seconds)
    calls = [asyncio.ensure_future(bound(case, call())) for call in begin]
    await asyncio.sleep(0)
    await asyncio.to_thread(gate.wait, case.timeout_seconds)
    for answer in await asyncio.gather(*calls, return_exceptions=True):
        if exact_isinstance(answer, BaseException):
            raise cast(BaseException, answer)


async def _rounds_on_one_loop(
    case: CostLedgerCase, ledger: AbstractCostLedger, gate: threading.Barrier
) -> None:
    def apply() -> Awaitable[object]:
        return ledger.apply({_DAY: _LOOP_APPLY_USD})

    def reserve() -> Awaitable[object]:
        return ledger.reserve(_DAY, _LOOP_RESERVE_USD, _FAR_CEILING)

    for _ in range(_LOOP_ROUNDS):
        await _wave(case, gate, [apply] * _LOOP_WAVE)
        await _wave(case, gate, [reserve])


async def _calls_from_two_event_loops_lose_no_update(
    case: CostLedgerCase, ledger: AbstractCostLedger
) -> str:
    """Two threads, each with an event loop of its own, call one ledger at once.

    Several calls at once on each loop leave a lock that belongs to one loop with
    a waiter on it, which the other loop's next waiter is refused or stuck behind.
    Every wait carries the case's bound.
    """
    gate = threading.Barrier(2)

    def one_loop() -> None:
        try:
            asyncio.run(_rounds_on_one_loop(case, ledger, gate))
        except BaseException:
            gate.abort()
            raise

    ended = await asyncio.gather(
        touch(case, one_loop), touch(case, one_loop), return_exceptions=True
    )
    failures = [answer for answer in ended if exact_isinstance(answer, BaseException)]
    for failure in failures:
        # The loop the other's failure broke the gate for has nothing to say.
        if not exact_isinstance(failure, threading.BrokenBarrierError):
            raise cast(BaseException, failure)
    if failures:
        raise cast(BaseException, failures[0])
    calls = 2 * _LOOP_ROUNDS
    wanted = calls * (_LOOP_WAVE * _LOOP_APPLY_USD + _LOOP_RESERVE_USD)
    return await _total_is(case, ledger, wanted, "after the calls of two loops")


async def _apply_adds_and_answers_the_touched_days(
    case: CostLedgerCase, ledger: AbstractCostLedger
) -> str:
    first = await _applied(case, ledger, {_DAY: 1.0, _OTHER_DAY: 2.0})
    if set(first) != {_DAY, _OTHER_DAY}:
        raise Wrong(f"an apply to two days answered the days {sorted(first)}")
    if not _same(first[_DAY], 1.0) or not _same(first[_OTHER_DAY], 2.0):
        raise Wrong(f"an apply to two days answered {first}")
    second = await _applied(case, ledger, {_DAY: 0.5})
    if set(second) != {_DAY}:
        raise Wrong(f"an apply to one day answered the days {sorted(second)}")
    if not _same(second[_DAY], 1.5):
        raise Wrong(f"an apply to a total of 1.5 answered {second[_DAY]}")
    await _total_is(case, ledger, 1.5, "after two applies")
    return await _total_is(case, ledger, 2.0, "after one apply", _OTHER_DAY)


async def _a_delta_never_takes_a_day_below_zero(
    case: CostLedgerCase, ledger: AbstractCostLedger
) -> str:
    await _applied(case, ledger, {_DAY: 3.0})
    totals = await _applied(case, ledger, {_DAY: -5.0})
    if not _same(totals.get(_DAY, -1.0), 0.0):
        raise Wrong(f"a delta past the day's total answered {totals}")
    await _total_is(case, ledger, 0.0, "after a delta past the total")
    await _applied(case, ledger, {_DAY: 1.0})
    return await _total_is(
        case, ledger, 1.0, "after a delta past the total and an apply of 1.0"
    )


async def _days_are_independent(
    case: CostLedgerCase, ledger: AbstractCostLedger
) -> str:
    before = await _spent(case, ledger, _NEXT_DAY)
    await _reserved(case, ledger, 1.0, _FAR_CEILING)
    await _total_is(case, ledger, before, f"after a reserve on {_DAY}", _NEXT_DAY)
    await _applied(case, ledger, {_NEXT_DAY: 2.0})
    return await _total_is(case, ledger, 1.0, f"after an apply on {_NEXT_DAY}")


async def _an_empty_apply_changes_nothing(
    case: CostLedgerCase, ledger: AbstractCostLedger
) -> str:
    await _applied(case, ledger, {_DAY: 1.0})
    totals = await _applied(case, ledger, {})
    if totals:
        raise Wrong(f"an empty apply answered {totals}")
    return await _total_is(case, ledger, 1.0, "after an empty apply")


async def _read_if_available(
    case: CostLedgerCase, ledger: AbstractCostLedger
) -> Optional[float]:
    """The day's total, or None when the ledger will not say while it is unavailable."""
    try:
        return await _spent(case, ledger)
    except DayLedgerBusyError:
        return None


async def _unavailable_refuses(
    case: CostLedgerCase, ledger: AbstractCostLedger, before: Optional[float]
) -> str:
    """Reserve refuses, and apply refuses or lands where a later read finds it; Wrong when not."""
    try:
        await answered(case, lambda: ledger.reserve(_DAY, 1.0, _FAR_CEILING))
    except DayLedgerBusyError:
        pass
    else:
        raise Wrong("reserve answered on the ledger make_unavailable gave")
    after = await _read_if_available(case, ledger)
    if before is not None and after is not None and not _same(after, before):
        raise Wrong(f"a refused reserve moved the day's total from {before} to {after}")
    try:
        await _applied(case, ledger, {_DAY: 1.0})
    except DayLedgerBusyError:
        added = 0.0
    else:
        added = 1.0
    after = await _read_if_available(case, ledger)
    ended = "refused" if added == 0.0 else "answered"
    if before is not None and after is not None and not _same(after, before + added):
        raise Wrong(
            f"an apply that {ended} left the day's total at {after}, from {before}"
        )
    return (
        f"reserve refused, and apply {ended} with the day's total where a read finds it"
    )


async def _unavailable_body(case: CostLedgerCase, _ledger: AbstractCostLedger) -> str:
    make = cast(Callable[[], object], case.make_unavailable)
    unavailable = await answered(case, make)
    if not exact_isinstance(unavailable, AbstractCostLedger):
        shown = type_name(unavailable)
        raise Wrong(f"make_unavailable returned a {shown}, not an AbstractCostLedger")
    before = await _read_if_available(case, unavailable)
    return await _unavailable_refuses(case, unavailable, before)


_UNAVAILABLE = "refuses_while_unavailable"
_UNAVAILABLE_ROW = body_check(_UNAVAILABLE, _DUTY_CALLS, _unavailable_body)


async def _refuses_while_unavailable(
    case: CostLedgerCase, ledger: AbstractCostLedger
) -> ConformanceFinding:
    if case.never_unavailable:
        return not_applicable(_UNAVAILABLE, "the case declares it is never unavailable")
    if case.make_unavailable is None:
        return not_observed(
            _UNAVAILABLE,
            "the case gives neither make_unavailable nor never_unavailable",
        )
    return await _UNAVAILABLE_ROW.run(case, ledger)


async def _suite_pricing(usage: Usage) -> float:
    return (usage.prompt_tokens or 0) * _BUDGET_USD_PER_TOKEN


async def _budgets_see_one_total(
    case: CostLedgerCase, ledger: AbstractCostLedger
) -> str:
    """Two budgets share one total: a day ceiling binds across them, and a release frees room."""
    today = utc_day_key()
    bus = AgentEventBus()
    first, second = (
        CostBudget(
            day_usd_ceiling=_BUDGET_CEILING,
            pricing=_suite_pricing,
            ledger=ledger,
            events=bus,
        )
        for _ in range(2)
    )

    async def total_is(wanted: float, when: str) -> str:
        return await _total_is(case, ledger, wanted, when, today)

    await bound(case, first.reserve_before_call(4.0))
    await total_is(4.0, "after one budget's reserve")
    await bound(case, second.reserve_before_call(2.0))
    charged = Usage(prompt_tokens=round(3.0 / _BUDGET_USD_PER_TOKEN))
    await bound(case, second.consume_reservation(2.0, charged))
    await total_is(7.0, "after the other budget's charge")
    try:
        await bound(case, second.reserve_before_call(4.0))
    except BudgetExceededError:
        pass
    else:
        raise Wrong("the day ceiling did not bind across two budgets")
    await total_is(7.0, "after a refusal")
    await bound(case, first.release_reservation(4.0))
    await total_is(3.0, "after a released hold")
    await bound(case, second.reserve_before_call(4.0))
    return await total_is(7.0, "after the room a release gave back")


async def _runs_with_partners(case: CostLedgerCase, ledger: AbstractCostLedger) -> str:
    """A run under a budget on the ledger, whose day total is then the run's spend."""
    budget = CostBudget(
        day_usd_ceiling=_BUDGET_CEILING, pricing=_suite_pricing, ledger=ledger
    )
    ran = await runs_with_partners(case, agent={"budget": budget})
    spent = budget.session_spent_usd
    observed = await missed(case, ran)
    await _total_is(case, ledger, spent, "after the run", utc_day_key())
    return f"{observed}, and the day's total was then its spend, {spent:g}"


def _on_one_day(row: Check[CostLedgerCase, AbstractCostLedger]) -> Check:
    """row, read as not observed when it fails across a change of the UTC day."""

    async def run(
        case: CostLedgerCase, ledger: AbstractCostLedger
    ) -> ConformanceFinding:
        today = utc_day_key()
        finding = await row.run(case, ledger)
        if finding.status is CheckStatus.FAILED and utc_day_key() != today:
            return not_observed(
                row.name,
                "the UTC day changed during the row, so its figures span two days",
            )
        return finding

    return Check(name=row.name, duty=row.duty, run=run)


SUITE: Suite[CostLedgerCase, AbstractCostLedger] = Suite(
    interface="AbstractCostLedger",
    checks=(
        body_check("gives_awaitables", _DUTY_CALLS, _gives_awaitables),
        Check(name="members_cooperate", duty=_DUTY_CALLS, run=_cooperates),
        body_check(
            "an_unwritten_day_totals_zero", _DUTY_SPENT, _an_unwritten_day_totals_zero
        ),
        body_check(
            "reserve_answers_the_new_total",
            _DUTY_RESERVE,
            _reserve_answers_the_new_total,
        ),
        body_check(
            "a_total_equal_to_the_ceiling_is_allowed",
            _DUTY_RESERVE,
            _a_total_equal_to_the_ceiling_is_allowed,
        ),
        body_check(
            "a_reserve_over_the_ceiling_changes_nothing",
            _DUTY_RESERVE,
            _a_reserve_over_the_ceiling_changes_nothing,
        ),
        body_check(
            "a_ceiling_of_zero_means_none", _DUTY_RESERVE, _a_ceiling_of_zero_means_none
        ),
        body_check("reserves_are_atomic", _DUTY_RESERVE, _reserves_are_atomic),
        body_check(
            "calls_from_two_event_loops_lose_no_update",
            _DUTY_CALLS,
            _calls_from_two_event_loops_lose_no_update,
        ),
        body_check(
            "apply_adds_and_answers_the_touched_days",
            _DUTY_APPLY,
            _apply_adds_and_answers_the_touched_days,
        ),
        body_check(
            "a_delta_never_takes_a_day_below_zero",
            _DUTY_APPLY,
            _a_delta_never_takes_a_day_below_zero,
        ),
        body_check("days_are_independent", _DUTY_CALLS, _days_are_independent),
        body_check(
            "an_empty_apply_changes_nothing",
            _DUTY_APPLY,
            _an_empty_apply_changes_nothing,
        ),
        Check(name=_UNAVAILABLE, duty=_DUTY_CALLS, run=_refuses_while_unavailable),
        _on_one_day(
            body_check(
                "budgets_on_one_ledger_see_one_total",
                _DUTY_CALLS,
                _budgets_see_one_total,
            )
        ),
        _on_one_day(partners_row(_DUTY_CALLS, _runs_with_partners)),
    ),
    subject_type=AbstractCostLedger,
)


__all__ = ["CostLedgerCase"]
