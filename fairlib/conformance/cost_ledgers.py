# <NOT_REVIEWED>
"""The cost ledger conformance suite.

Each check gets a fresh, empty ledger and holds it to what AbstractCostLedger
states. Totals are compared with a tolerance, since a ledger may store decimals,
and every figure is read through spent. CostBudget is the concrete owner that
drives a ledger, so the last row uses it as the harness. A cancelled budget step
has no row of its own: what it asks of a ledger is what the cancel row holds.
"""

from __future__ import annotations

import asyncio
import math
import threading
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import (
    Awaitable,
    Callable,
    Dict,
    List,
    Mapping,
    Optional,
    Sequence,
    Tuple,
    cast,
)

from fairlib.conformance._bounded import read_outcome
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
    answered,
    body_check,
    bound,
    failure_text,
    members_cooperate,
    members_give_awaitables,
    started_call,
    touch,
)
from fairlib.core.budget import CostBudget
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

# A cancel lands after this many loop turns, then after each of these real waits,
# so that it reaches a call that takes real time.
_CANCEL_TURNS = 8
_CANCEL_WAITS_SECONDS = (0.004, 0.016, 0.064, 0.256)
_CANCEL_POINTS = _CANCEL_TURNS + len(_CANCEL_WAITS_SECONDS)
# How long a call's effect has to land once its awaiter has gone.
_CANCEL_SETTLE_SECONDS = 0.25
_CANCEL_USD = 0.5

_NOT_FINITE = (math.nan, math.inf, -math.inf)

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


async def _wrong_total(
    case: CostLedgerCase,
    ledger: AbstractCostLedger,
    wanted: float,
    when: str,
    day: str = _DAY,
) -> str:
    """What is wrong with day's total, or nothing."""
    got = await _spent(case, ledger, day)
    return "" if _same(got, wanted) else f"{when}, spent({day}) is {got}, not {wanted}"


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
    return await _wrong_total(case, ledger, 0.0, "with nothing written")


async def _reserve_answers_the_new_total(
    case: CostLedgerCase, ledger: AbstractCostLedger
) -> str:
    """A reserve adds to the total, so spent reads back what it holds."""
    total = 0.0
    for usd in (1.5, 2.0):
        total += usd
        answer = await _reserved(case, ledger, usd, _FAR_CEILING)
        if answer is None or not _same(answer, total):
            return f"a reserve to a total of {total} answered {answer}"
        problem = await _wrong_total(case, ledger, total, "after a reserve")
        if problem:
            return problem
    return ""


async def _a_total_equal_to_the_ceiling_is_allowed(
    case: CostLedgerCase, ledger: AbstractCostLedger
) -> str:
    await _reserved(case, ledger, 2.0, 3.0)
    if await _reserved(case, ledger, 1.0, 3.0) is None:
        return "a reserve to a total of exactly the ceiling answered None"
    return await _wrong_total(case, ledger, 3.0, "at the ceiling")


async def _a_reserve_over_the_ceiling_changes_nothing(
    case: CostLedgerCase, ledger: AbstractCostLedger
) -> str:
    """Refused for what the day holds, and refused for being over the ceiling alone."""
    await _reserved(case, ledger, 2.0, 3.0)
    if await _reserved(case, ledger, 2.0, 3.0) is not None:
        return "a reserve over the ceiling did not answer None"
    problem = await _wrong_total(case, ledger, 2.0, "after a reserve over the ceiling")
    if problem:
        return problem
    before = await _spent(case, ledger, _OTHER_DAY)
    if await _reserved(case, ledger, 10.0, 3.0, _OTHER_DAY) is not None:
        return "a reserve of more than the whole ceiling did not answer None"
    return await _wrong_total(
        case, ledger, before, "after a reserve of more than the ceiling", _OTHER_DAY
    )


async def _a_ceiling_of_zero_means_none(
    case: CostLedgerCase, ledger: AbstractCostLedger
) -> str:
    if await _reserved(case, ledger, 1_000.0, 0.0) is None:
        return "a reserve with a ceiling of 0 answered None"
    return await _wrong_total(case, ledger, 1_000.0, "with a ceiling of 0")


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
        return (
            f"{_RACERS} reserves at once against room for {_RACE_FITS}: "
            f"{fitted} were answered"
        )
    return await _wrong_total(case, ledger, float(_RACE_FITS), "after the race")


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
    return await _wrong_total(case, ledger, wanted, "after the calls of two loops")


async def _apply_adds_and_answers_the_touched_days(
    case: CostLedgerCase, ledger: AbstractCostLedger
) -> str:
    first = await _applied(case, ledger, {_DAY: 1.0, _OTHER_DAY: 2.0})
    if set(first) != {_DAY, _OTHER_DAY}:
        return f"an apply to two days answered the days {sorted(first)}"
    if not _same(first[_DAY], 1.0) or not _same(first[_OTHER_DAY], 2.0):
        return f"an apply to two days answered {first}"
    second = await _applied(case, ledger, {_DAY: 0.5})
    if set(second) != {_DAY}:
        return f"an apply to one day answered the days {sorted(second)}"
    if not _same(second[_DAY], 1.5):
        return f"an apply to a total of 1.5 answered {second[_DAY]}"
    return await _wrong_total(
        case, ledger, 1.5, "after two applies"
    ) or await _wrong_total(case, ledger, 2.0, "after one apply", _OTHER_DAY)


async def _a_delta_never_takes_a_day_below_zero(
    case: CostLedgerCase, ledger: AbstractCostLedger
) -> str:
    await _applied(case, ledger, {_DAY: 3.0})
    totals = await _applied(case, ledger, {_DAY: -5.0})
    if not _same(totals.get(_DAY, -1.0), 0.0):
        return f"a delta past the day's total answered {totals}"
    problem = await _wrong_total(case, ledger, 0.0, "after a delta past the total")
    if problem:
        return problem
    await _applied(case, ledger, {_DAY: 1.0})
    return await _wrong_total(case, ledger, 1.0, "the floor is not a debt, and")


async def _days_are_independent(
    case: CostLedgerCase, ledger: AbstractCostLedger
) -> str:
    before = await _spent(case, ledger, _NEXT_DAY)
    await _reserved(case, ledger, 1.0, _FAR_CEILING)
    problem = await _wrong_total(
        case, ledger, before, f"after a reserve on {_DAY}", _NEXT_DAY
    )
    if problem:
        return problem
    await _applied(case, ledger, {_NEXT_DAY: 2.0})
    return await _wrong_total(case, ledger, 1.0, f"after an apply on {_NEXT_DAY}")


async def _an_empty_apply_changes_nothing(
    case: CostLedgerCase, ledger: AbstractCostLedger
) -> str:
    await _applied(case, ledger, {_DAY: 1.0})
    totals = await _applied(case, ledger, {})
    if totals:
        return f"an empty apply answered {totals}"
    return await _wrong_total(case, ledger, 1.0, "after an empty apply")


async def _refusal_problem(
    case: CostLedgerCase, what: str, begin: Callable[[], object]
) -> str:
    """What is wrong with how a call that must refuse with ConfigurationError ended."""
    try:
        await answered(case, begin)
    except ConfigurationError:
        return ""
    except Exception as exc:
        return (
            f"{what} raised {await failure_text(case, exc)}, not a ConfigurationError"
        )
    return f"{what} answered instead of refusing"


async def _refuses_what_it_cannot_record(
    case: CostLedgerCase, ledger: AbstractCostLedger
) -> str:
    await _applied(case, ledger, {_DAY: 1.0, _OTHER_DAY: 1.0})
    calls: List[Tuple[str, Callable[[], object]]] = []
    for bad in (*_NOT_FINITE, -1.0):
        calls.append(
            (
                f"reserve with usd {bad}",
                lambda given=bad: ledger.reserve(_DAY, given, _FAR_CEILING),
            )
        )
        calls.append(
            (
                f"reserve with ceiling {bad}",
                lambda given=bad: ledger.reserve(_DAY, 1.0, given),
            )
        )
    for bad in _NOT_FINITE:
        calls.append(
            (
                f"apply with a delta of {bad} beside a good one",
                lambda given=bad: ledger.apply({_OTHER_DAY: 1.0, _DAY: given}),
            )
        )
    for what, begin in calls:
        problem = (
            await _refusal_problem(case, what, begin)
            or await _wrong_total(case, ledger, 1.0, f"after {what}")
            or await _wrong_total(case, ledger, 1.0, f"after {what}", _OTHER_DAY)
        )
        if problem:
            return problem
    return ""


async def _run_to_a_cancel_point(point: int) -> str:
    """Let a call just begun run to one cancel point, and say how far that is."""
    if point < _CANCEL_TURNS:
        for _ in range(point):
            await asyncio.sleep(0)
        return f"{point} loop turns"
    seconds = _CANCEL_WAITS_SECONDS[point - _CANCEL_TURNS]
    await asyncio.sleep(seconds)
    return f"{seconds} seconds"


async def _one_cancel_problem(
    case: CostLedgerCase,
    ledger: AbstractCostLedger,
    member: str,
    begin: Callable[[], object],
    days: Sequence[str],
) -> str:
    """Cancel one member at each point, until a call ends before its cancel lands.

    Each day is held to its total at the start plus what the calls answered, so an
    effect that lands late is seen by a later read, and by the read after a short
    real wait at the end.
    """
    wanted = {day: await _spent(case, ledger, day) for day in days}
    for point in range(_CANCEL_POINTS):
        started = await started_call(case, begin)
        if started is None:
            return ""
        task = asyncio.ensure_future(started)
        task.add_done_callback(read_outcome)
        ran_for = await _run_to_a_cancel_point(point)
        ended_uncancelled = task.done()
        task.cancel()
        await asyncio.wait({task}, timeout=case.timeout_seconds)
        where = f"{member} cancelled after {ran_for}"
        if not task.done():
            task.cancel()
            return f"{where} had not ended within timeout_seconds"
        if task.cancelled():
            outcome = "raised CancelledError"
        else:
            failure = task.exception()
            if failure is not None:
                return f"{where} raised {await failure_text(case, failure)}"
            outcome = "answered"
            wanted = {day: total + _CANCEL_USD for day, total in wanted.items()}
        for day, total in wanted.items():
            problem = await _wrong_total(
                case, ledger, total, f"{where} {outcome}, and", day
            )
            if problem:
                return problem
        if ended_uncancelled:
            break
    await asyncio.sleep(_CANCEL_SETTLE_SECONDS)
    for day, total in wanted.items():
        problem = await _wrong_total(
            case, ledger, total, f"with {member}'s cancelled calls given time", day
        )
        if problem:
            return problem
    return ""


async def _a_cancelled_call_took_effect_or_left_no_trace(
    case: CostLedgerCase, ledger: AbstractCostLedger
) -> str:
    """A cancelled call raises CancelledError with no effect, or answers with its effect."""
    days = (_DAY, _OTHER_DAY)
    await _applied(case, ledger, {day: 1.0 for day in days})
    return await _one_cancel_problem(
        case,
        ledger,
        "reserve",
        lambda: ledger.reserve(_DAY, _CANCEL_USD, _FAR_CEILING),
        (_DAY,),
    ) or await _one_cancel_problem(
        case,
        ledger,
        "apply",
        lambda: ledger.apply({day: _CANCEL_USD for day in days}),
        days,
    )


async def _read_if_available(
    case: CostLedgerCase, ledger: AbstractCostLedger
) -> Optional[float]:
    """The day's total, or None when the ledger will not say while it is unavailable."""
    try:
        return await _spent(case, ledger)
    except DayLedgerBusyError:
        return None


async def _unavailable_problem(
    case: CostLedgerCase, ledger: AbstractCostLedger, before: Optional[float]
) -> str:
    """Reserve must refuse, and apply must refuse or land where a later read finds it."""
    try:
        await answered(case, lambda: ledger.reserve(_DAY, 1.0, _FAR_CEILING))
    except DayLedgerBusyError:
        pass
    else:
        return "reserve answered on the ledger make_unavailable gave"
    after = await _read_if_available(case, ledger)
    if before is not None and after is not None and not _same(after, before):
        return f"a refused reserve moved the day's total from {before} to {after}"
    try:
        await _applied(case, ledger, {_DAY: 1.0})
    except DayLedgerBusyError:
        added = 0.0
    else:
        added = 1.0
    after = await _read_if_available(case, ledger)
    if before is not None and after is not None and not _same(after, before + added):
        ended = "refused" if added == 0.0 else "answered"
        return f"an apply that {ended} left the day's total at {after}, from {before}"
    return ""


async def _unavailable_body(case: CostLedgerCase, _ledger: AbstractCostLedger) -> str:
    make = cast(Callable[[], object], case.make_unavailable)
    unavailable = await answered(case, make)
    if not exact_isinstance(unavailable, AbstractCostLedger):
        shown = type_name(unavailable)
        return f"make_unavailable returned a {shown}, not an AbstractCostLedger"
    before = await _read_if_available(case, unavailable)
    return await _unavailable_problem(case, unavailable, before)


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


def _utc_today() -> str:
    return datetime.now(timezone.utc).date().isoformat()


async def _suite_pricing(usage: Usage) -> float:
    return (usage.prompt_tokens or 0) * _BUDGET_USD_PER_TOKEN


async def _budgets_see_one_total(
    case: CostLedgerCase, ledger: AbstractCostLedger
) -> str:
    """Two budgets share one total: a day ceiling binds across them, and a release frees room."""
    today = _utc_today()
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
        return await _wrong_total(case, ledger, wanted, when, today)

    await bound(case, first.reserve_before_call(4.0))
    problem = await total_is(4.0, "after one budget's reserve")
    if problem:
        return problem
    await bound(case, second.reserve_before_call(2.0))
    charged = Usage(prompt_tokens=round(3.0 / _BUDGET_USD_PER_TOKEN))
    await bound(case, second.consume_reservation(2.0, charged))
    problem = await total_is(7.0, "after the other budget's charge")
    if problem:
        return problem
    try:
        await bound(case, second.reserve_before_call(4.0))
    except BudgetExceededError:
        pass
    else:
        return "the day ceiling did not bind across two budgets"
    problem = await total_is(7.0, "after a refusal")
    if problem:
        return problem
    await bound(case, first.release_reservation(4.0))
    problem = await total_is(3.0, "after a released hold")
    if problem:
        return problem
    await bound(case, second.reserve_before_call(4.0))
    return await total_is(7.0, "after the room a release gave back")


_BUDGETS = "budgets_on_one_ledger_see_one_total"
_BUDGETS_ROW = body_check(_BUDGETS, _DUTY_CALLS, _budgets_see_one_total)


async def _budgets_row(
    case: CostLedgerCase, ledger: AbstractCostLedger
) -> ConformanceFinding:
    today = _utc_today()
    finding = await _BUDGETS_ROW.run(case, ledger)
    if finding.status is CheckStatus.FAILED and _utc_today() != today:
        return not_observed(
            _BUDGETS, "the UTC day changed during the row, so its figures span two days"
        )
    return finding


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
        body_check(
            "refuses_what_it_cannot_record",
            _DUTY_CALLS,
            _refuses_what_it_cannot_record,
        ),
        body_check(
            "a_cancelled_call_took_effect_or_left_no_trace",
            _DUTY_CALLS,
            _a_cancelled_call_took_effect_or_left_no_trace,
        ),
        Check(name=_UNAVAILABLE, duty=_DUTY_CALLS, run=_refuses_while_unavailable),
        Check(name=_BUDGETS, duty=_DUTY_CALLS, run=_budgets_row),
    ),
    subject_type=AbstractCostLedger,
)


__all__ = ["CostLedgerCase"]
