# tests/core/test_cost_budget_ledger.py
"""CostBudget driving a ledger and a pricing it is handed, with no file at all."""

from __future__ import annotations

import asyncio
import logging
import math
import threading
from pathlib import Path
from typing import Any, Awaitable, Callable, Dict, List, Mapping, Optional, Tuple

import pytest

import fairlib.core.budget as budget_module
from fairlib.core.budget import (
    BudgetScope,
    CostBudget,
    CostRates,
    cost_budget_scope,
)
from fairlib.core.chat_model import ChatModel
from fairlib.core.errors import (
    BudgetExceededError,
    ConfigurationError,
    DayLedgerBusyError,
)
from fairlib.core.event_bus import AgentEventBus
from fairlib.core.events import BudgetExceededEvent
from fairlib.core.interfaces.cost_ledger import AbstractCostLedger
from fairlib.core.message import Message, Usage
from fairlib.core.types import ModelDescription
from tests.fake_adapter import FakeAdapter

_DAY = "2026-11-01"
_NEXT_DAY = "2026-11-02"
_BOUND_S = 5.0
_HOLD = 1.0
# Two prompt tokens at one USD each.
_USAGE = Usage(prompt_tokens=2, completion_tokens=0)
_CHARGE = 2.0
_RATES = CostRates(usd_per_prompt_token=1.0)
_MESSAGES = [Message.user("hello")]


class _Held:
    """A call that waits to be released, then takes effect, or raises then if it is given."""

    def __init__(self, then: Optional[BaseException] = None) -> None:
        self.then = then
        self.entered = asyncio.Event()
        self.released = asyncio.Event()


class _Ledger(AbstractCostLedger):
    """A ledger in a dict that records what it is asked, whose next calls are scripted.

    A script entry is an exception to raise with nothing taken effect, or a _Held. A
    call with no entry takes effect and answers.
    """

    def __init__(self) -> None:
        self.days: Dict[str, float] = {}
        self.asked: List[Tuple[Any, ...]] = []
        self.scripts: Dict[str, List[object]] = {
            "spent": [],
            "reserve": [],
            "apply": [],
        }

    def script(self, member: str, *entries: object) -> None:
        self.scripts[member].extend(entries)

    def applied(self) -> List[Dict[str, float]]:
        return [dict(call[1]) for call in self.asked if call[0] == "apply"]

    def members_asked(self) -> List[str]:
        return [call[0] for call in self.asked]

    async def _run(self, member: str, effect: Callable[[], Any]) -> Any:
        entry = self.scripts[member].pop(0) if self.scripts[member] else None
        if entry is None:
            return effect()
        if isinstance(entry, _Held):
            entry.entered.set()
            await asyncio.wait_for(entry.released.wait(), _BOUND_S)
            if entry.then is not None:
                raise entry.then
            return effect()
        assert isinstance(entry, BaseException)
        raise entry

    async def spent(self, day: str) -> float:
        self.asked.append(("spent", day))
        return await self._run("spent", lambda: self.days.get(day, 0.0))

    async def reserve(self, day: str, usd: float, ceiling: float) -> Optional[float]:
        self.asked.append(("reserve", day, usd, ceiling))

        def effect() -> Optional[float]:
            total = self.days.get(day, 0.0) + usd
            if ceiling > 0.0 and total > ceiling:
                return None
            self.days[day] = total
            return total

        return await self._run("reserve", effect)

    async def apply(self, deltas: Mapping[str, float]) -> Mapping[str, float]:
        self.asked.append(("apply", dict(deltas)))

        def effect() -> Mapping[str, float]:
            for day, delta in deltas.items():
                self.days[day] = max(0.0, self.days.get(day, 0.0) + delta)
            return {day: self.days[day] for day in deltas}

        return await self._run("apply", effect)


@pytest.fixture(autouse=True)
def _one_day(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(budget_module, "utc_day_key", lambda: _DAY)


def _budget(ledger: AbstractCostLedger, **kwargs: Any) -> CostBudget:
    kwargs.setdefault("pricing", _RATES)
    return CostBudget(ledger=ledger, **kwargs)


async def _bounded(call: Awaitable[Any]) -> Any:
    return await asyncio.wait_for(call, _BOUND_S)


async def _cancel_while_held(held: _Held, call: Awaitable[Any]) -> BaseException | None:
    """Cancel call once the ledger call is under way, release that, return what it raised."""
    task = asyncio.ensure_future(call)
    await _bounded(held.entered.wait())
    task.cancel()
    for _ in range(5):
        await asyncio.sleep(0)
    assert not task.done()
    held.released.set()
    await _bounded(asyncio.wait({task}))
    return task.exception() if not task.cancelled() else asyncio.CancelledError()


_BUSY = "busy"
_REFUSED = "refused"
_RAW = "raw"
_RAISED_CANCEL = "raises CancelledError"
_ANSWER_UNDER_CANCEL = "answer under a cancel"
_ANSWER = "answer"


def _script_entry(outcome: str) -> object:
    return {
        _BUSY: DayLedgerBusyError("busy for this test"),
        _REFUSED: ConfigurationError("stored data refused for this test"),
        _RAW: RuntimeError("raw for this test"),
        _RAISED_CANCEL: asyncio.CancelledError(),
    }[outcome]


async def _run_outcome(ledger: _Ledger, member: str, outcome: str, call: Any) -> Any:
    """Drive one step to its end under the scripted outcome; return what it raised."""
    if outcome == _ANSWER_UNDER_CANCEL:
        held = _Held()
        ledger.script(member, held)
        return await _cancel_while_held(held, call)
    if outcome != _ANSWER:
        ledger.script(member, _script_entry(outcome))
    try:
        await _bounded(call)
    except (Exception, asyncio.CancelledError) as exc:
        return exc
    return None


_ANY_CANCEL = asyncio.CancelledError


# outcome, what the caller sees, day total, what is asked to apply, reserved.
_RESERVE_ROWS = [
    (_ANSWER, None, _HOLD, [], _HOLD),
    (_BUSY, DayLedgerBusyError, 0.0, [], 0.0),
    (_REFUSED, ConfigurationError, 0.0, [], 0.0),
    (_RAW, ConfigurationError, 0.0, [], 0.0),
    (_RAISED_CANCEL, _ANY_CANCEL, 0.0, [], 0.0),
    (_ANSWER_UNDER_CANCEL, _ANY_CANCEL, 0.0, [{_DAY: -_HOLD}], 0.0),
]


@pytest.mark.parametrize(
    "outcome, caller_sees, day, applied, reserved",
    _RESERVE_ROWS,
    ids=[row[0] for row in _RESERVE_ROWS],
)
@pytest.mark.asyncio
async def test_reserve_before_call_under_each_outcome(
    outcome: str,
    caller_sees: Any,
    day: float,
    applied: List[Dict[str, float]],
    reserved: float,
) -> None:
    ledger = _Ledger()
    budget = _budget(ledger)

    raised = await _run_outcome(
        ledger, "reserve", outcome, budget.reserve_before_call(_HOLD)
    )

    if caller_sees is None:
        assert raised is None
    else:
        assert type(raised) is caller_sees or isinstance(raised, caller_sees)
    assert ledger.days.get(_DAY, 0.0) == day
    assert ledger.applied() == applied
    assert budget.reserved_usd == reserved
    assert budget.session_spent_usd == 0.0


# outcome, what the caller sees, day total, applied, session spend, pending.
def _write_rows(delta: float, total: float, session: float) -> List[Tuple[Any, ...]]:
    return [
        (_ANSWER, None, total, session, 0.0, False),
        (_BUSY, None, total - delta, session, delta, False),
        (_REFUSED, None, total - delta, session, 0.0, True),
        (_RAW, None, total - delta, session, 0.0, True),
        (_RAISED_CANCEL, None, total - delta, session, 0.0, True),
        (_ANSWER_UNDER_CANCEL, _ANY_CANCEL, total, session, 0.0, False),
    ]


async def _assert_the_books(
    ledger: _Ledger,
    budget: CostBudget,
    *,
    delta: float,
    raised: Any,
    caller_sees: Any,
    day: float,
    session: float,
    pending: float,
    unusable: bool,
) -> None:
    """Assert everything a step that writes must leave behind, for any outcome."""
    if caller_sees is None:
        assert raised is None
    else:
        assert isinstance(raised, caller_sees)
    # Asked once, for the one merged delta, whatever came of it.
    assert ledger.applied() == [{_DAY: delta}]
    assert budget.reserved_usd == 0.0
    assert budget.session_spent_usd == session
    assert ledger.days.get(_DAY, 0.0) == day
    assert await _bounded(budget.day_spent_usd()) == pytest.approx(
        day + max(0.0, pending)
    )

    # The next reserve refuses until the ledger reads again, only when it was marked.
    ledger.script("spent", ConfigurationError("still refused for this test"))
    if unusable:
        with pytest.raises(ConfigurationError, match="previously failed"):
            await _bounded(budget.reserve_before_call(0.0))
        await _bounded(budget.reserve_before_call(0.0))
    else:
        await _bounded(budget.reserve_before_call(0.0))
        if pending:
            assert ledger.applied()[-1] == {_DAY: pending}
    assert await _bounded(budget.reserve_before_call(0.0)) == 0.0


@pytest.mark.parametrize(
    "outcome, caller_sees, total, session, pending, unusable",
    _write_rows(_CHARGE - _HOLD, _CHARGE, _CHARGE),
    ids=[row[0] for row in _write_rows(0.0, 0.0, 0.0)],
)
@pytest.mark.asyncio
async def test_consume_reservation_under_each_outcome(
    outcome: str,
    caller_sees: Any,
    total: float,
    session: float,
    pending: float,
    unusable: bool,
) -> None:
    ledger = _Ledger()
    budget = _budget(ledger)
    reserved = await _bounded(budget.reserve_before_call(_HOLD))

    raised = await _run_outcome(
        ledger, "apply", outcome, budget.consume_reservation(reserved, _USAGE)
    )

    await _assert_the_books(
        ledger,
        budget,
        delta=_CHARGE - _HOLD,
        raised=raised,
        caller_sees=caller_sees,
        day=total,
        session=session,
        pending=pending,
        unusable=unusable,
    )


@pytest.mark.parametrize(
    "outcome, caller_sees, total, session, pending, unusable",
    _write_rows(-_HOLD, 0.0, 0.0),
    ids=[row[0] for row in _write_rows(0.0, 0.0, 0.0)],
)
@pytest.mark.asyncio
async def test_release_reservation_under_each_outcome(
    outcome: str,
    caller_sees: Any,
    total: float,
    session: float,
    pending: float,
    unusable: bool,
) -> None:
    ledger = _Ledger()
    budget = _budget(ledger)
    reserved = await _bounded(budget.reserve_before_call(_HOLD))

    raised = await _run_outcome(
        ledger, "apply", outcome, budget.release_reservation(reserved)
    )

    await _assert_the_books(
        ledger,
        budget,
        delta=-_HOLD,
        raised=raised,
        caller_sees=caller_sees,
        day=total,
        session=session,
        pending=pending,
        unusable=unusable,
    )


@pytest.mark.parametrize(
    "outcome, caller_sees, total, session, pending, unusable",
    _write_rows(_CHARGE, _CHARGE, _CHARGE),
    ids=[row[0] for row in _write_rows(0.0, 0.0, 0.0)],
)
@pytest.mark.asyncio
async def test_settle_usage_under_each_outcome(
    outcome: str,
    caller_sees: Any,
    total: float,
    session: float,
    pending: float,
    unusable: bool,
) -> None:
    ledger = _Ledger()
    budget = _budget(ledger)

    raised = await _run_outcome(ledger, "apply", outcome, budget.settle_usage(_USAGE))

    await _assert_the_books(
        ledger,
        budget,
        delta=_CHARGE,
        raised=raised,
        caller_sees=caller_sees,
        day=total,
        session=session,
        pending=pending,
        unusable=unusable,
    )


_READ_ROWS = [
    (_ANSWER, None),
    (_BUSY, DayLedgerBusyError),
    (_REFUSED, ConfigurationError),
    (_RAW, ConfigurationError),
    (_RAISED_CANCEL, _ANY_CANCEL),
    (_ANSWER_UNDER_CANCEL, _ANY_CANCEL),
]


@pytest.mark.parametrize(
    "outcome, caller_sees", _READ_ROWS, ids=[row[0] for row in _READ_ROWS]
)
@pytest.mark.parametrize("step", ["gate_before_call", "day_spent_usd"])
@pytest.mark.asyncio
async def test_a_read_under_each_outcome_holds_nothing_and_charges_nothing(
    step: str, outcome: str, caller_sees: Any
) -> None:
    ledger = _Ledger()
    budget = _budget(ledger, day_usd_ceiling=10.0)
    call = (
        budget.gate_before_call(_HOLD)
        if step == "gate_before_call"
        else budget.day_spent_usd()
    )

    raised = await _run_outcome(ledger, "spent", outcome, call)

    if caller_sees is None:
        assert raised is None
    else:
        assert isinstance(raised, caller_sees)
    assert ledger.applied() == []
    assert "reserve" not in ledger.members_asked()
    assert budget.reserved_usd == 0.0
    assert budget.session_spent_usd == 0.0


@pytest.mark.asyncio
async def test_a_raw_failure_is_rendered_into_the_typed_refusal() -> None:
    ledger = _Ledger()
    budget = _budget(ledger)
    ledger.script("reserve", RuntimeError("the cause"))

    with pytest.raises(ConfigurationError, match="RuntimeError.*the cause"):
        await _bounded(budget.reserve_before_call(_HOLD))


@pytest.mark.asyncio
async def test_a_failure_while_the_caller_is_cancelled_is_logged_and_the_cause(
    caplog: pytest.LogCaptureFixture,
) -> None:
    ledger = _Ledger()
    held = _Held(then=ConfigurationError("refused under the cancel"))
    ledger.script("reserve", held)
    budget = _budget(ledger)

    with caplog.at_level(logging.WARNING, logger="fairlib.core.budget"):
        raised = await _cancel_while_held(held, budget.reserve_before_call(_HOLD))

    assert isinstance(raised, asyncio.CancelledError)
    assert "refused under the cancel" in caplog.text
    assert budget.reserved_usd == 0.0


@pytest.mark.parametrize("step", ["reserve_before_call", "gate_before_call"])
@pytest.mark.asyncio
async def test_a_mark_whose_recheck_is_busy_refuses_busy_and_recovers(
    step: str,
) -> None:
    ledger = _Ledger()
    budget = _budget(ledger)
    ledger.script("apply", ConfigurationError("refused"))
    await _bounded(budget.settle_usd(_CHARGE))
    ledger.script("spent", DayLedgerBusyError("busy"))

    with pytest.raises(DayLedgerBusyError):
        await _bounded(getattr(budget, step)(_HOLD))

    assert budget.reserved_usd == 0.0
    assert await _bounded(budget.reserve_before_call(_HOLD)) == _HOLD
    # The mark is gone: the next reserve reads nothing first.
    ledger.asked.clear()
    await _bounded(budget.reserve_before_call(_HOLD))
    assert ledger.members_asked() == ["reserve"]


class TestARefusedReserve:
    @pytest.mark.asyncio
    async def test_it_reads_the_figure_for_its_event_and_error(self) -> None:
        ledger = _Ledger()
        ledger.days[_DAY] = 9.5
        bus = AgentEventBus()
        heard: List[BudgetExceededEvent] = []
        bus.subscribe(BudgetExceededEvent, heard.append)
        budget = _budget(ledger, day_usd_ceiling=10.0, events=bus)

        with pytest.raises(BudgetExceededError) as refused:
            await _bounded(budget.reserve_before_call(_HOLD))

        assert refused.value.scope is BudgetScope.DAY
        assert refused.value.observed == 9.5
        assert refused.value.estimate == _HOLD
        assert refused.value.limit == 10.0
        assert [(e.scope, e.observed) for e in heard] == [(BudgetScope.DAY, 9.5)]
        assert budget.reserved_usd == 0.0
        assert ledger.days[_DAY] == 9.5

    @pytest.mark.parametrize(
        "failure",
        [
            DayLedgerBusyError("busy"),
            ConfigurationError("refused"),
            RuntimeError("raw"),
        ],
        ids=["busy", "refused", "raw"],
    )
    @pytest.mark.asyncio
    async def test_a_failed_read_still_refuses_with_the_figure_stated_as_the_ceiling(
        self, failure: Exception
    ) -> None:
        ledger = _Ledger()
        ledger.days[_DAY] = 9.5
        budget = _budget(ledger, day_usd_ceiling=10.0)
        ledger.script("spent", failure)

        with pytest.raises(BudgetExceededError) as refused:
            await _bounded(budget.reserve_before_call(_HOLD))

        assert refused.value.observed == 10.0
        assert budget.reserved_usd == 0.0

    @pytest.mark.asyncio
    async def test_a_session_refusal_never_asks_the_ledger_to_reserve(self) -> None:
        ledger = _Ledger()
        budget = _budget(ledger, session_usd_ceiling=0.5)

        with pytest.raises(BudgetExceededError) as refused:
            await _bounded(budget.reserve_before_call(_HOLD))

        assert refused.value.scope is BudgetScope.SESSION
        assert "reserve" not in ledger.members_asked()
        assert budget.reserved_usd == 0.0

    @pytest.mark.asyncio
    async def test_the_hold_of_a_reserve_in_progress_refuses_a_concurrent_one(
        self,
    ) -> None:
        ledger = _Ledger()
        budget = _budget(ledger, session_usd_ceiling=_HOLD)
        held = _Held(then=DayLedgerBusyError("busy"))
        ledger.script("reserve", held)
        first = asyncio.ensure_future(budget.reserve_before_call(_HOLD))
        await _bounded(held.entered.wait())

        with pytest.raises(BudgetExceededError):
            await _bounded(budget.reserve_before_call(_HOLD))

        held.released.set()
        await _bounded(asyncio.wait({first}))
        assert budget.reserved_usd == 0.0
        assert await _bounded(budget.reserve_before_call(_HOLD)) == _HOLD


class TestPending:
    async def _one_busy_settle(self, ledger: _Ledger, budget: CostBudget) -> None:
        ledger.script("apply", DayLedgerBusyError("busy"))
        await _bounded(budget.settle_usd(3.0))
        ledger.asked.clear()

    @pytest.mark.asyncio
    async def test_it_merges_into_the_next_write_as_one_delta_per_day(self) -> None:
        ledger = _Ledger()
        budget = _budget(ledger)
        await self._one_busy_settle(ledger, budget)

        await _bounded(budget.settle_usd(4.0))

        assert ledger.applied() == [{_DAY: 7.0}]
        assert ledger.days[_DAY] == 7.0
        assert await _bounded(budget.day_spent_usd()) == 7.0

    @pytest.mark.asyncio
    async def test_the_floor_at_zero_applies_once_to_a_merged_delta(self) -> None:
        ledger = _Ledger()
        budget = _budget(ledger)
        reserved = await _bounded(budget.reserve_before_call(5.0))
        ledger.script("apply", DayLedgerBusyError("busy"))
        await _bounded(budget.release_reservation(reserved))
        ledger.asked.clear()
        ledger.days[_DAY] = 2.0

        await _bounded(budget.settle_usd(6.0))

        # -5 then +6 against a total of 2 is one write of +1, not a floor and a charge.
        assert ledger.applied() == [{_DAY: 1.0}]
        assert ledger.days[_DAY] == 3.0

    @pytest.mark.asyncio
    async def test_it_is_written_before_the_next_reserve(self) -> None:
        ledger = _Ledger()
        budget = _budget(ledger)
        await self._one_busy_settle(ledger, budget)

        await _bounded(budget.reserve_before_call(_HOLD))

        assert ledger.members_asked() == ["apply", "reserve"]
        assert ledger.applied() == [{_DAY: 3.0}]

    @pytest.mark.parametrize(
        "failure, refused",
        [
            (DayLedgerBusyError("busy"), DayLedgerBusyError),
            (ConfigurationError("refused"), ConfigurationError),
            (RuntimeError("raw"), ConfigurationError),
        ],
        ids=["busy", "refused", "raw"],
    )
    @pytest.mark.asyncio
    async def test_a_reserve_that_cannot_write_it_refuses_and_keeps_it(
        self, failure: Exception, refused: Any
    ) -> None:
        ledger = _Ledger()
        budget = _budget(ledger)
        await self._one_busy_settle(ledger, budget)
        ledger.script("apply", failure)

        with pytest.raises(refused):
            await _bounded(budget.reserve_before_call(_HOLD))

        assert ledger.members_asked() == ["apply"]
        assert budget.reserved_usd == 0.0
        assert await _bounded(budget.day_spent_usd()) == 3.0
        await _bounded(budget.reserve_before_call(_HOLD))
        assert ledger.days[_DAY] == 3.0 + _HOLD

    @pytest.mark.asyncio
    async def test_a_cancel_while_a_reserve_writes_it_keeps_it_and_holds_nothing(
        self,
    ) -> None:
        ledger = _Ledger()
        budget = _budget(ledger)
        await self._one_busy_settle(ledger, budget)
        held = _Held(then=DayLedgerBusyError("busy"))
        ledger.script("apply", held)

        raised = await _cancel_while_held(held, budget.reserve_before_call(_HOLD))

        assert isinstance(raised, asyncio.CancelledError)
        assert "reserve" not in ledger.members_asked()
        assert budget.reserved_usd == 0.0
        assert await _bounded(budget.day_spent_usd()) == 3.0

    @pytest.mark.asyncio
    async def test_a_write_that_took_effect_under_a_cancel_is_not_written_again(
        self,
    ) -> None:
        ledger = _Ledger()
        budget = _budget(ledger)
        await self._one_busy_settle(ledger, budget)
        held = _Held()
        ledger.script("apply", held)

        raised = await _cancel_while_held(held, budget.reserve_before_call(_HOLD))

        assert isinstance(raised, asyncio.CancelledError)
        assert ledger.days[_DAY] == 3.0
        assert await _bounded(budget.day_spent_usd()) == 3.0
        ledger.asked.clear()
        await _bounded(budget.reserve_before_call(_HOLD))
        assert ledger.applied() == []

    @pytest.mark.asyncio
    async def test_a_failed_write_drops_its_own_delta_and_keeps_what_was_pending(
        self,
    ) -> None:
        ledger = _Ledger()
        budget = _budget(ledger)
        await self._one_busy_settle(ledger, budget)
        ledger.script("apply", ConfigurationError("refused"))

        await _bounded(budget.settle_usd(4.0))

        assert ledger.applied() == [{_DAY: 7.0}]
        assert budget.session_spent_usd == 7.0
        await _bounded(budget.reserve_before_call(0.0))
        assert ledger.applied()[-1] == {_DAY: 3.0}

    @pytest.mark.asyncio
    async def test_a_hold_of_another_day_is_undone_on_that_day(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        ledger = _Ledger()
        budget = _budget(ledger)
        reserved = await _bounded(budget.reserve_before_call(_HOLD))
        monkeypatch.setattr(budget_module, "utc_day_key", lambda: _NEXT_DAY)

        await _bounded(budget.consume_reservation(reserved, _USAGE))

        assert ledger.applied() == [{_DAY: -_HOLD, _NEXT_DAY: _CHARGE}]
        assert ledger.days == {_DAY: 0.0, _NEXT_DAY: _CHARGE}


class TestAFirstCrossing:
    @pytest.mark.asyncio
    async def test_it_is_measured_from_the_total_the_apply_answers(self) -> None:
        ledger = _Ledger()
        ledger.days[_DAY] = 9.5
        bus = AgentEventBus()
        heard: List[BudgetExceededEvent] = []
        bus.subscribe(BudgetExceededEvent, heard.append)
        budget = _budget(ledger, day_usd_ceiling=10.0, events=bus)

        await _bounded(budget.settle_usd(1.0))

        assert [(e.scope, e.observed, e.estimate) for e in heard] == [
            (BudgetScope.DAY, 9.5, 1.0)
        ]
        with pytest.raises(BudgetExceededError):
            await _bounded(budget.gate_before_call(0.0))
        assert len(heard) == 1

    @pytest.mark.asyncio
    async def test_a_day_roll_arms_the_day_event_again_with_no_read(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        ledger = _Ledger()
        ledger.days[_DAY] = 20.0
        bus = AgentEventBus()
        heard: List[BudgetExceededEvent] = []
        bus.subscribe(BudgetExceededEvent, heard.append)
        budget = _budget(ledger, day_usd_ceiling=10.0, events=bus)
        with pytest.raises(BudgetExceededError):
            await _bounded(budget.reserve_before_call(_HOLD))

        monkeypatch.setattr(budget_module, "utc_day_key", lambda: _NEXT_DAY)
        ledger.days[_NEXT_DAY] = 20.0
        ledger.asked.clear()
        assert budget.session_spent_usd == 0.0
        assert ledger.asked == []
        with pytest.raises(BudgetExceededError):
            await _bounded(budget.reserve_before_call(_HOLD))

        assert [e.observed for e in heard] == [20.0, 20.0]

    @pytest.mark.asyncio
    async def test_a_deferred_settle_measures_the_session_and_leaves_the_day_to_the_next_step(
        self,
    ) -> None:
        ledger = _Ledger()
        bus = AgentEventBus()
        heard: List[BudgetExceededEvent] = []
        bus.subscribe(BudgetExceededEvent, heard.append)
        budget = _budget(
            ledger, session_usd_ceiling=1.0, day_usd_ceiling=100.0, events=bus
        )
        ledger.script("apply", DayLedgerBusyError("busy"))

        await _bounded(budget.settle_usd(2.0))

        assert [e.scope for e in heard] == [BudgetScope.SESSION]


class TestTwoBudgetsOnOneLedger:
    @pytest.mark.asyncio
    async def test_each_sees_what_the_other_holds_and_keeps_its_own_session(
        self,
    ) -> None:
        ledger = _Ledger()
        one = _budget(ledger, day_usd_ceiling=2.5)
        two = _budget(ledger, day_usd_ceiling=2.5)

        reserved = await _bounded(one.reserve_before_call(2.0))
        assert await _bounded(two.day_spent_usd()) == 2.0
        with pytest.raises(BudgetExceededError) as refused:
            await _bounded(two.reserve_before_call(1.0))
        assert refused.value.observed == 2.0
        await _bounded(one.consume_reservation(reserved, Usage(prompt_tokens=1)))

        assert await _bounded(two.reserve_before_call(1.0)) == 1.0
        assert one.session_spent_usd == 1.0
        assert two.session_spent_usd == 0.0
        assert ledger.days[_DAY] == 2.0

    @pytest.mark.asyncio
    async def test_one_budgets_pending_is_its_own(self) -> None:
        ledger = _Ledger()
        one = _budget(ledger)
        two = _budget(ledger)
        ledger.script("apply", DayLedgerBusyError("busy"))
        await _bounded(one.settle_usd(3.0))
        ledger.asked.clear()

        await _bounded(two.settle_usd(1.0))

        assert ledger.applied() == [{_DAY: 1.0}]
        assert await _bounded(one.day_spent_usd()) == 4.0
        assert await _bounded(two.day_spent_usd()) == 1.0


class _Named(FakeAdapter):
    def estimate_token_count(self, text: str) -> int:
        return 5


def _model(name: str = "cheap-model") -> ChatModel:
    return ChatModel(
        _Named("a reply", description=ModelDescription("named", name, "fake", {}))
    )


class TestAPricingThatRoutes:
    @staticmethod
    def _router() -> Tuple[Callable[[Usage], Awaitable[float]], List[Usage]]:
        seen: List[Usage] = []

        async def by_model(usage: Usage) -> float:
            seen.append(usage)
            rate = {"cheap-model": 0.01, "dear-model": 1.0}[usage.model or ""]
            return (usage.prompt_tokens or 0) * rate

        return by_model, seen

    @pytest.mark.asyncio
    async def test_a_reserve_is_priced_by_the_models_name(self) -> None:
        by_model, seen = self._router()
        ledger = _Ledger()
        budget = _budget(ledger, pricing=by_model, estimated_completion_tokens=7)

        reserved = await _bounded(budget.reserve_before_model(_model(), _MESSAGES))

        assert seen == [
            Usage(prompt_tokens=5, completion_tokens=7, model="cheap-model")
        ]
        assert reserved == pytest.approx(0.05)
        assert ledger.asked[0][:2] == ("reserve", _DAY)
        assert ledger.asked[0][2] == pytest.approx(0.05)

    @pytest.mark.asyncio
    async def test_a_settle_is_priced_by_the_reported_usages_model(self) -> None:
        by_model, seen = self._router()
        ledger = _Ledger()
        budget = _budget(ledger, pricing=by_model)
        reserved = await _bounded(budget.reserve_before_model(_model(), _MESSAGES))
        used = Usage(prompt_tokens=3, model="dear-model")

        await _bounded(budget.consume_reservation(reserved, used))

        assert seen[-1] is used
        assert budget.session_spent_usd == 3.0

    @pytest.mark.asyncio
    async def test_a_keyword_count_replaces_the_estimate_of_completion_tokens(
        self,
    ) -> None:
        by_model, seen = self._router()
        budget = _budget(_Ledger(), pricing=by_model, estimated_completion_tokens=7)

        await _bounded(
            budget.estimate_call_usd(_model(), _MESSAGES, completion_tokens=9)
        )

        assert seen[0].completion_tokens == 9

    @pytest.mark.asyncio
    async def test_an_estimate_with_no_pricing_is_zero_and_asks_the_model_nothing(
        self,
    ) -> None:
        counted: List[str] = []

        class _Counts(FakeAdapter):
            def estimate_token_count(self, text: str) -> int:
                counted.append(text)
                return 5

        budget = CostBudget()

        assert (
            await budget.estimate_call_usd(ChatModel(_Counts("a reply")), _MESSAGES)
            == 0.0
        )
        assert counted == []


async def _raises_config(usage: Usage) -> float:
    raise ConfigurationError("no price for this model")


async def _raises_raw(usage: Usage) -> float:
    raise RuntimeError("the price list is down")


async def _answers_nan(usage: Usage) -> float:
    return math.nan


async def _answers_infinity(usage: Usage) -> float:
    return math.inf


async def _answers_negative(usage: Usage) -> float:
    return -1.0


async def _answers_text(usage: Usage) -> Any:
    return "a dollar"


def _not_async(usage: Usage) -> float:
    return 1.0


class _GatedPricing:
    """Answers price once released, and counts a cancel that reaches it."""

    def __init__(self, price: float) -> None:
        self.price = price
        self.cancels = 0
        self.reached = asyncio.Event()
        self.released = asyncio.Event()

    async def __call__(self, usage: Usage) -> float:
        self.reached.set()
        try:
            await asyncio.wait_for(self.released.wait(), _BOUND_S)
        except asyncio.CancelledError:
            self.cancels += 1
            raise
        return self.price


_BAD_PRICINGS = [
    _raises_config,
    _raises_raw,
    _answers_nan,
    _answers_infinity,
    _answers_negative,
    _answers_text,
    _not_async,
]
_BAD_IDS = [pricing.__name__ for pricing in _BAD_PRICINGS]


class TestABadPricing:
    @pytest.mark.parametrize("pricing", _BAD_PRICINGS, ids=_BAD_IDS)
    @pytest.mark.asyncio
    async def test_on_a_reserve_it_refuses_typed_before_any_ledger_call(
        self, pricing: Any
    ) -> None:
        ledger = _Ledger()
        budget = _budget(ledger, pricing=pricing)

        with pytest.raises(ConfigurationError):
            await _bounded(budget.reserve_before_model(_model(), _MESSAGES))

        assert ledger.asked == []
        assert budget.reserved_usd == 0.0

    @pytest.mark.parametrize("pricing", _BAD_PRICINGS, ids=_BAD_IDS)
    @pytest.mark.asyncio
    async def test_on_a_settle_it_charges_the_floor_logs_and_the_caller_goes_on(
        self, pricing: Any, caplog: pytest.LogCaptureFixture
    ) -> None:
        ledger = _Ledger()
        budget = _budget(ledger, pricing=pricing)
        reserved = await _bounded(budget.reserve_before_call(_HOLD))

        with caplog.at_level(logging.WARNING, logger="fairlib.core.budget"):
            await _bounded(budget.consume_reservation(reserved, _USAGE))

        assert budget.session_spent_usd == _HOLD
        assert budget.reserved_usd == 0.0
        assert ledger.days[_DAY] == _HOLD
        assert "price" in caplog.text
        with pytest.raises(ConfigurationError):
            await _bounded(budget.reserve_before_model(_model(), _MESSAGES))

    @pytest.mark.parametrize("pricing", _BAD_PRICINGS, ids=_BAD_IDS)
    @pytest.mark.asyncio
    async def test_on_a_settle_with_no_reservation_the_floor_is_zero(
        self, pricing: Any
    ) -> None:
        ledger = _Ledger()
        budget = _budget(ledger, pricing=pricing)

        await _bounded(budget.settle_usage(_USAGE))

        assert budget.session_spent_usd == 0.0
        assert ledger.asked == []

    @pytest.mark.asyncio
    async def test_the_settle_floor_given_is_charged_when_it_cannot_price(self) -> None:
        ledger = _Ledger()
        budget = _budget(ledger, pricing=_raises_raw)

        await _bounded(budget.settle_usage(_USAGE, floor_usd=0.25))

        assert budget.session_spent_usd == 0.25

    @pytest.mark.asyncio
    async def test_a_cancel_while_a_settle_prices_reaches_no_pricing_and_charges_the_price(
        self,
    ) -> None:
        pricing = _GatedPricing(7.0)
        ledger = _Ledger()
        budget = _budget(ledger, pricing=pricing)
        task = asyncio.ensure_future(budget.settle_usage(_USAGE, floor_usd=1.0))
        await _bounded(pricing.reached.wait())

        task.cancel()
        for _ in range(5):
            await asyncio.sleep(0)
        assert not task.done()
        pricing.released.set()
        await _bounded(asyncio.wait({task}))

        assert task.cancelled()
        assert pricing.cancels == 0
        assert budget.session_spent_usd == 7.0
        assert ledger.applied() == [{_DAY: 7.0}]

    @pytest.mark.asyncio
    async def test_a_cancel_while_a_consume_prices_hands_the_hold_back_and_charges_the_price(
        self,
    ) -> None:
        pricing = _GatedPricing(7.0)
        ledger = _Ledger()
        budget = _budget(ledger, pricing=pricing)
        reserved = await _bounded(budget.reserve_before_call(_HOLD))
        task = asyncio.ensure_future(budget.consume_reservation(reserved, _USAGE))
        await _bounded(pricing.reached.wait())

        task.cancel()
        pricing.released.set()
        await _bounded(asyncio.wait({task}))

        assert task.cancelled()
        assert pricing.cancels == 0
        assert budget.reserved_usd == 0.0
        assert budget.session_spent_usd == 7.0
        assert ledger.days[_DAY] == 7.0

    @pytest.mark.asyncio
    async def test_a_pricing_cancelled_of_its_own_with_the_caller_not_cancelled_charges_the_floor(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        async def raises_its_own_cancel(usage: Usage) -> float:
            raise asyncio.CancelledError

        ledger = _Ledger()
        budget = _budget(ledger, pricing=raises_its_own_cancel)

        with caplog.at_level(logging.WARNING, logger="fairlib.core.budget"):
            await _bounded(budget.settle_usage(_USAGE, floor_usd=0.25))

        assert budget.session_spent_usd == 0.25
        assert ledger.applied() == [{_DAY: 0.25}]
        assert "price" in caplog.text

    @pytest.mark.asyncio
    async def test_a_write_begun_after_a_cancel_while_pricing_takes_no_cancel_of_its_own(
        self,
    ) -> None:
        pricing = _GatedPricing(7.0)
        ledger = _Ledger()
        held = _Held()
        ledger.script("apply", held)
        budget = _budget(ledger, pricing=pricing)
        task = asyncio.ensure_future(budget.settle_usage(_USAGE))
        await _bounded(pricing.reached.wait())
        task.cancel()
        pricing.released.set()
        await _bounded(held.entered.wait())

        task.cancel()
        for _ in range(5):
            await asyncio.sleep(0)
        held.released.set()
        await _bounded(asyncio.wait({task}))

        assert task.cancelled()
        assert ledger.days[_DAY] == 7.0
        assert ledger.applied() == [{_DAY: 7.0}]
        assert budget.session_spent_usd == 7.0
        assert await _bounded(budget.day_spent_usd()) == 7.0

    @pytest.mark.asyncio
    async def test_a_usage_with_no_token_count_is_never_priced(self) -> None:
        asked: List[Usage] = []

        async def counts(usage: Usage) -> float:
            asked.append(usage)
            return 9.0

        budget = _budget(_Ledger(), pricing=counts)
        for usage in (None, Usage(), Usage(prompt_tokens=0, completion_tokens=0)):
            await _bounded(budget.settle_usage(usage, floor_usd=0.5))

        assert asked == []
        assert budget.session_spent_usd == 1.5

    @pytest.mark.parametrize(
        "usage",
        [
            Usage(prompt_tokens="2"),  # pyright: ignore[reportArgumentType]
            Usage(prompt_tokens=2.0),  # pyright: ignore[reportArgumentType]
            Usage(completion_tokens=True),
            Usage(prompt_tokens=-3),
            Usage(prompt_tokens=-3, completion_tokens=5),
        ],
        ids=["text", "float", "bool", "negative", "negative-beside-a-good-one"],
    )
    @pytest.mark.asyncio
    async def test_a_settle_over_a_usage_the_rates_refuse_logs_and_charges_the_floor(
        self, usage: Usage, caplog: pytest.LogCaptureFixture
    ) -> None:
        ledger = _Ledger()
        budget = _budget(ledger)
        reserved = await _bounded(budget.reserve_before_call(_HOLD))

        with caplog.at_level(logging.WARNING, logger="fairlib.core.budget"):
            await _bounded(budget.consume_reservation(reserved, usage))

        assert budget.session_spent_usd == _HOLD
        assert budget.reserved_usd == 0.0
        assert ledger.days[_DAY] == _HOLD
        assert "could not price" in caplog.text

    @pytest.mark.asyncio
    async def test_a_reply_with_a_junk_usage_survives_on_the_floor_through_a_model(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        junk = Message.assistant("a reply", usage=Usage(prompt_tokens="2"))  # pyright: ignore[reportArgumentType]
        model = ChatModel(_Named(junk))
        ledger = _Ledger()
        budget = _budget(ledger)

        with (
            caplog.at_level(logging.WARNING, logger="fairlib.core.budget"),
            cost_budget_scope(budget),
        ):
            reply = await _bounded(model.ainvoke(_MESSAGES))

        assert reply.text == "a reply"
        # Five tokens at one USD each, the estimate the reserve held.
        assert budget.session_spent_usd == 5.0
        assert ledger.days[_DAY] == 5.0
        assert budget.reserved_usd == 0.0
        assert "could not price" in caplog.text

    @pytest.mark.asyncio
    async def test_the_callers_own_amount_that_is_not_finite_still_raises(self) -> None:
        ledger = _Ledger()
        budget = _budget(ledger)

        for bad in (math.nan, math.inf):
            with pytest.raises(ConfigurationError):
                await _bounded(budget.settle_usd(bad))
            with pytest.raises(ConfigurationError):
                await _bounded(budget.settle_usage(None, floor_usd=bad))

        assert ledger.asked == []


class _ACount(int):
    """An int whose comparisons a caller cannot trust."""


class TestCostRates:
    @pytest.mark.parametrize(
        "rates",
        [
            {"usd_per_prompt_token": -1.0},
            {"usd_per_completion_token": -1.0},
            {"usd_per_prompt_token": math.nan},
            {"usd_per_prompt_token": math.inf},
            {"usd_per_prompt_token": 1.0, "usd_per_completion_token": math.nan},
            {"usd_per_prompt_token": "1.0"},
            {"usd_per_prompt_token": True},
            {},
            {"usd_per_prompt_token": 0.0, "usd_per_completion_token": 0.0},
        ],
    )
    def test_it_refuses_a_rate_it_cannot_charge(self, rates: Dict[str, Any]) -> None:
        with pytest.raises(ConfigurationError):
            CostRates(**rates)

    @pytest.mark.asyncio
    async def test_it_is_a_pricing(self) -> None:
        rates = CostRates(usd_per_prompt_token=0.5, usd_per_completion_token=2.0)

        assert await rates(Usage(prompt_tokens=2, completion_tokens=3)) == 7.0
        assert await rates(Usage(prompt_tokens=2)) == 1.0
        assert await rates(Usage(completion_tokens=3)) == 6.0
        assert await rates(Usage()) == 0.0
        assert await rates(Usage(prompt_tokens=0, completion_tokens=3)) == 6.0

    @pytest.mark.parametrize("field", ["prompt_tokens", "completion_tokens"])
    @pytest.mark.parametrize(
        "count",
        ["2", 2.0, True, False, -3, 0.0, _ACount(2)],
        ids=["text", "float", "true", "false", "negative", "zero-float", "subclass"],
    )
    @pytest.mark.asyncio
    async def test_it_refuses_a_count_it_cannot_price(
        self, field: str, count: Any
    ) -> None:
        rates = CostRates(usd_per_prompt_token=1.0, usd_per_completion_token=1.0)

        with pytest.raises(ConfigurationError, match=field):
            await rates(Usage(**{field: count}))

    @pytest.mark.asyncio
    async def test_a_count_wider_than_a_machine_word_prices(self) -> None:
        rates = CostRates(usd_per_prompt_token=1.0)

        assert await rates(Usage(prompt_tokens=2**70)) == float(2**70)

    @pytest.mark.asyncio
    async def test_a_count_too_large_for_a_float_is_refused_typed(self) -> None:
        rates = CostRates(usd_per_prompt_token=1e-6)

        with pytest.raises(ConfigurationError, match="too large"):
            await rates(Usage(prompt_tokens=2**5000))

    @pytest.mark.asyncio
    async def test_a_charge_too_large_to_state_is_refused_typed(self) -> None:
        rates = CostRates(usd_per_prompt_token=1e308)

        with pytest.raises(ConfigurationError):
            await rates(Usage(prompt_tokens=10**18))


class TestWiring:
    @pytest.mark.parametrize(
        "bad",
        [object(), "ledger.json", Path("ledger.json"), 0, False],
        ids=["object", "text", "path", "zero", "false"],
    )
    def test_a_ledger_that_is_no_ledger_is_refused(self, bad: Any) -> None:
        with pytest.raises(
            ConfigurationError,
            match=r"^CostBudget\.ledger takes an AbstractCostLedger; got .*\. None is",
        ):
            CostBudget(ledger=bad)

    def test_a_duck_with_the_three_members_is_no_ledger(self) -> None:
        class _Duck:
            async def spent(self, day: str) -> float:
                return 0.0

            async def reserve(
                self, day: str, usd: float, ceiling: float
            ) -> Optional[float]:
                return 0.0

            async def apply(self, deltas: Mapping[str, float]) -> Mapping[str, float]:
                return {}

        with pytest.raises(ConfigurationError, match="AbstractCostLedger"):
            CostBudget(ledger=_Duck())  # pyright: ignore[reportArgumentType]

    @pytest.mark.parametrize("bad", [1.0, "rates", object()])
    def test_a_pricing_that_is_not_callable_is_refused(self, bad: Any) -> None:
        with pytest.raises(ConfigurationError, match="pricing"):
            CostBudget(pricing=bad)

    @pytest.mark.parametrize(
        "build",
        [
            lambda: CostBudget(session_usd_ceiling=1.0),
            lambda: CostBudget(day_usd_ceiling=1.0),
        ],
        ids=["session", "day"],
    )
    def test_a_ceiling_with_no_pricing_is_refused(
        self, build: Callable[[], CostBudget]
    ) -> None:
        with pytest.raises(ConfigurationError, match="pricing"):
            build()

    def test_rates_and_a_path_are_no_keywords(self) -> None:
        for retired in ({"rates": _RATES}, {"day_ledger_path": "x.json"}):
            with pytest.raises(TypeError):
                CostBudget(**retired)  # pyright: ignore[reportArgumentType]

    def test_the_constructor_asks_the_ledger_nothing(self) -> None:
        ledger = _Ledger()

        _budget(ledger, day_usd_ceiling=1.0)

        assert ledger.asked == []

    @pytest.mark.asyncio
    async def test_a_ledger_that_is_refused_is_refused_at_its_first_step(self) -> None:
        ledger = _Ledger()
        budget = _budget(ledger, day_usd_ceiling=1.0)
        ledger.script("reserve", ConfigurationError("stored data refused"))

        with pytest.raises(ConfigurationError, match="stored data refused"):
            await _bounded(budget.reserve_before_call(_HOLD))

    @pytest.mark.parametrize("answer", [math.nan, "many", None, -1.0])
    @pytest.mark.asyncio
    async def test_a_read_that_answers_junk_is_refused_typed(self, answer: Any) -> None:
        class _Junk(_Ledger):
            async def spent(self, day: str) -> float:
                return answer

        budget = _budget(_Junk())

        with pytest.raises(ConfigurationError):
            await _bounded(budget.day_spent_usd())

    @pytest.mark.asyncio
    async def test_a_ledger_that_is_not_async_is_refused_typed_and_holds_nothing(
        self,
    ) -> None:
        class _Sync(_Ledger):
            def reserve(self, day: str, usd: float, ceiling: float) -> Any:
                return usd

        budget = _budget(_Sync())

        with pytest.raises(ConfigurationError):
            await _bounded(budget.reserve_before_call(_HOLD))

        assert budget.reserved_usd == 0.0

    @pytest.mark.asyncio
    async def test_an_apply_whose_answer_is_junk_still_stands(self) -> None:
        class _Junk(_Ledger):
            async def apply(self, deltas: Mapping[str, float]) -> Any:
                await super().apply(deltas)
                return "done"

        ledger = _Junk()
        budget = _budget(ledger, day_usd_ceiling=100.0)

        await _bounded(budget.settle_usd(_CHARGE))

        assert budget.session_spent_usd == _CHARGE
        assert ledger.days[_DAY] == _CHARGE
        assert await _bounded(budget.day_spent_usd()) == _CHARGE


class _NotAnException(BaseException):
    """What a plugin may raise that is no Exception, which asyncio hands to the awaiter."""


class TestTheUndoOfACancelledReserve:
    @pytest.mark.asyncio
    async def test_a_second_cancel_never_reaches_it(self) -> None:
        ledger = _Ledger()
        held = _Held()
        ledger.script("reserve", held)
        undo = _Held()
        ledger.script("apply", undo)
        budget = _budget(ledger)
        task = asyncio.ensure_future(budget.reserve_before_call(5.0))
        await _bounded(held.entered.wait())

        task.cancel()
        for _ in range(5):
            await asyncio.sleep(0)
        held.released.set()
        await _bounded(undo.entered.wait())
        task.cancel()
        for _ in range(5):
            await asyncio.sleep(0)
        assert not task.done()
        undo.released.set()
        await _bounded(asyncio.wait({task}))

        assert task.cancelled()
        assert ledger.days[_DAY] == 0.0
        assert ledger.applied() == [{_DAY: -5.0}]
        assert budget.reserved_usd == 0.0
        assert await _bounded(budget.day_spent_usd()) == 0.0
        # Nothing pending: the next reserve writes nothing first.
        ledger.asked.clear()
        await _bounded(budget.reserve_before_call(_HOLD))
        assert ledger.members_asked() == ["reserve"]


class TestMoneyInFlight:
    async def _a_day_with_pending(
        self, ledger: _Ledger, budget: CostBudget, on_it: float, pending: float
    ) -> None:
        ledger.days[_DAY] = on_it
        ledger.script("apply", DayLedgerBusyError("busy"))
        await _bounded(budget.settle_usd(pending))
        ledger.asked.clear()

    @pytest.mark.asyncio
    async def test_a_charge_being_written_counts_in_the_figure_and_against_a_reserve(
        self,
    ) -> None:
        ledger = _Ledger()
        budget = _budget(ledger, day_usd_ceiling=10.0)
        await self._a_day_with_pending(ledger, budget, 9.0, 0.5)
        held = _Held()
        ledger.script("apply", held)
        settle = asyncio.ensure_future(budget.settle_usd(0.0001))
        await _bounded(held.entered.wait())

        assert await _bounded(budget.day_spent_usd()) == pytest.approx(9.5001)
        with pytest.raises(BudgetExceededError) as refused:
            await _bounded(budget.reserve_before_call(0.8))
        assert refused.value.observed == pytest.approx(9.5001)
        assert ledger.days[_DAY] == 9.0
        asked = [call for call in ledger.asked if call[0] == "reserve"]
        assert asked[-1][3] == pytest.approx(10.0 - 0.5001)

        assert await _bounded(budget.reserve_before_call(0.3)) == 0.3
        held.released.set()
        await _bounded(settle)
        assert ledger.days[_DAY] == pytest.approx(9.8001)
        assert await _bounded(budget.day_spent_usd()) == pytest.approx(9.8001)

    @pytest.mark.parametrize("in_flight", [10.0, 12.0], ids=["all-of-it", "past-it"])
    @pytest.mark.asyncio
    async def test_with_nothing_left_a_reserve_refuses_without_asking(
        self, in_flight: float
    ) -> None:
        ledger = _Ledger()
        budget = _budget(ledger, day_usd_ceiling=10.0)
        held = _Held()
        ledger.script("apply", held)
        settle = asyncio.ensure_future(budget.settle_usd(in_flight))
        await _bounded(held.entered.wait())
        ledger.asked.clear()

        with pytest.raises(BudgetExceededError) as refused:
            await _bounded(budget.reserve_before_call(0.01))

        assert refused.value.scope is BudgetScope.DAY
        assert refused.value.observed == in_flight
        assert "reserve" not in ledger.members_asked()
        assert budget.reserved_usd == 0.0
        held.released.set()
        await _bounded(settle)

    @pytest.mark.asyncio
    async def test_a_release_being_written_is_no_room(self) -> None:
        ledger = _Ledger()
        ledger.days[_DAY] = 4.0
        budget = _budget(ledger, day_usd_ceiling=10.0)
        reserved = await _bounded(budget.reserve_before_call(5.0))
        held = _Held()
        ledger.script("apply", held)
        release = asyncio.ensure_future(budget.release_reservation(reserved))
        await _bounded(held.entered.wait())
        ledger.asked.clear()

        with pytest.raises(BudgetExceededError):
            await _bounded(budget.reserve_before_call(2.0))

        assert [call for call in ledger.asked if call[0] == "reserve"] == [
            ("reserve", _DAY, 2.0, 10.0)
        ]
        held.released.set()
        await _bounded(release)
        assert ledger.days[_DAY] == 4.0
        assert await _bounded(budget.reserve_before_call(2.0)) == 2.0

    @pytest.mark.asyncio
    async def test_a_release_being_written_does_not_offset_a_charge_being_written(
        self,
    ) -> None:
        ledger = _Ledger()
        budget = _budget(ledger, day_usd_ceiling=10.0)
        reserved = await _bounded(budget.reserve_before_call(5.0))
        release_write, charge_write = _Held(), _Held()
        ledger.script("apply", release_write, charge_write)
        release = asyncio.ensure_future(budget.release_reservation(reserved))
        await _bounded(release_write.entered.wait())
        charge = asyncio.ensure_future(budget.settle_usd(3.0))
        await _bounded(charge_write.entered.wait())

        await _bounded(budget.reserve_before_call(_HOLD))

        assert ledger.asked[-1] == ("reserve", _DAY, _HOLD, 7.0)
        release_write.released.set()
        charge_write.released.set()
        await _bounded(asyncio.gather(release, charge))
        assert ledger.days[_DAY] == 3.0 + _HOLD
        assert await _bounded(budget.day_spent_usd()) == 3.0 + _HOLD

    @pytest.mark.asyncio
    async def test_what_went_pending_during_a_reserves_own_write_lowers_its_ceiling(
        self,
    ) -> None:
        ledger = _Ledger()
        budget = _budget(ledger, day_usd_ceiling=10.0)
        await self._a_day_with_pending(ledger, budget, 0.0, 1.0)
        pending_write = _Held()
        ledger.script("apply", pending_write)
        reserve = asyncio.ensure_future(budget.reserve_before_call(0.5))
        await _bounded(pending_write.entered.wait())

        ledger.script("apply", DayLedgerBusyError("busy"))
        await _bounded(budget.settle_usd(2.0))
        pending_write.released.set()
        await _bounded(reserve)

        assert ledger.asked[-1] == ("reserve", _DAY, 0.5, 8.0)
        assert ledger.days[_DAY] == 1.5
        assert await _bounded(budget.day_spent_usd()) == 3.5

    @pytest.mark.asyncio
    async def test_a_write_that_goes_busy_is_pending_and_counted_once(self) -> None:
        ledger = _Ledger()
        budget = _budget(ledger, day_usd_ceiling=10.0)
        held = _Held(then=DayLedgerBusyError("busy"))
        ledger.script("apply", held)
        settle = asyncio.ensure_future(budget.settle_usd(3.0))
        await _bounded(held.entered.wait())
        assert await _bounded(budget.day_spent_usd()) == 3.0

        held.released.set()
        await _bounded(settle)

        assert await _bounded(budget.day_spent_usd()) == 3.0

    @pytest.mark.asyncio
    async def test_a_write_that_fails_counts_for_nothing_of_its_own_afterward(
        self,
    ) -> None:
        ledger = _Ledger()
        budget = _budget(ledger, day_usd_ceiling=10.0)
        held = _Held(then=ConfigurationError("refused"))
        ledger.script("apply", held)
        settle = asyncio.ensure_future(budget.settle_usd(3.0))
        await _bounded(held.entered.wait())

        held.released.set()
        await _bounded(settle)

        assert await _bounded(budget.day_spent_usd()) == 0.0

    @pytest.mark.asyncio
    async def test_with_no_ceiling_nothing_in_flight_makes_one(self) -> None:
        ledger = _Ledger()
        budget = _budget(ledger)
        held = _Held()
        ledger.script("apply", held)
        settle = asyncio.ensure_future(budget.settle_usd(3.0))
        await _bounded(held.entered.wait())

        assert await _bounded(budget.reserve_before_call(_HOLD)) == _HOLD

        assert ledger.asked[-1] == ("reserve", _DAY, _HOLD, 0.0)
        held.released.set()
        await _bounded(settle)


class TestOverlappingSteps:
    @pytest.mark.asyncio
    async def test_a_settle_held_in_apply_beside_another_loses_and_repeats_no_delta(
        self,
    ) -> None:
        ledger = _Ledger()
        budget = _budget(ledger)
        ledger.script("apply", DayLedgerBusyError("busy"))
        await _bounded(budget.settle_usd(3.0))
        ledger.asked.clear()
        held = _Held()
        ledger.script("apply", held)
        first = asyncio.ensure_future(budget.settle_usd(1.0))
        await _bounded(held.entered.wait())

        await _bounded(budget.settle_usd(2.0))
        assert await _bounded(budget.day_spent_usd()) == 6.0
        held.released.set()
        await _bounded(first)

        assert ledger.applied() == [{_DAY: 4.0}, {_DAY: 2.0}]
        assert ledger.days[_DAY] == 6.0
        assert budget.session_spent_usd == 6.0
        assert await _bounded(budget.day_spent_usd()) == 6.0

    @pytest.mark.asyncio
    async def test_a_settle_held_in_apply_that_goes_busy_is_written_once_by_the_next(
        self,
    ) -> None:
        ledger = _Ledger()
        budget = _budget(ledger)
        ledger.script("apply", DayLedgerBusyError("busy"))
        await _bounded(budget.settle_usd(3.0))
        ledger.asked.clear()
        held = _Held(then=DayLedgerBusyError("busy"))
        ledger.script("apply", held)
        first = asyncio.ensure_future(budget.settle_usd(1.0))
        await _bounded(held.entered.wait())

        await _bounded(budget.settle_usd(2.0))
        held.released.set()
        await _bounded(first)
        assert ledger.days[_DAY] == 2.0
        assert await _bounded(budget.day_spent_usd()) == 6.0
        await _bounded(budget.settle_usd(0.5))

        assert ledger.applied() == [{_DAY: 4.0}, {_DAY: 2.0}, {_DAY: 4.5}]
        assert ledger.days[_DAY] == 6.5
        assert budget.session_spent_usd == 6.5

    @pytest.mark.asyncio
    async def test_a_settle_and_a_release_overlapping_leave_nothing_reserved(
        self,
    ) -> None:
        ledger = _Ledger()
        budget = _budget(ledger)
        kept = await _bounded(budget.reserve_before_call(_HOLD))
        released = await _bounded(budget.reserve_before_call(_HOLD))
        held = _Held()
        ledger.script("apply", held)
        consume = asyncio.ensure_future(budget.consume_reservation(kept, _USAGE))
        await _bounded(held.entered.wait())

        await _bounded(budget.release_reservation(released))
        assert budget.reserved_usd == _HOLD
        held.released.set()
        await _bounded(consume)

        assert budget.reserved_usd == 0.0
        assert budget.session_spent_usd == _CHARGE
        assert ledger.days[_DAY] == _CHARGE
        assert await _bounded(budget.day_spent_usd()) == _CHARGE


class TestADayThatRolls:
    @pytest.mark.asyncio
    async def test_a_refusal_landing_on_a_rolled_day_leaves_that_days_crossing_alone(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        ledger = _Ledger()
        ledger.days[_DAY] = 9.5
        bus = AgentEventBus()
        heard: List[BudgetExceededEvent] = []
        bus.subscribe(BudgetExceededEvent, heard.append)
        budget = _budget(ledger, day_usd_ceiling=10.0, events=bus)
        held = _Held()
        ledger.script("reserve", held)
        reserve = asyncio.ensure_future(budget.reserve_before_call(_HOLD))
        await _bounded(held.entered.wait())

        monkeypatch.setattr(budget_module, "utc_day_key", lambda: _NEXT_DAY)
        assert await _bounded(budget.day_spent_usd()) == 0.0
        held.released.set()
        with pytest.raises(BudgetExceededError) as refused:
            await _bounded(reserve)

        assert refused.value.observed == 9.5
        assert [e.observed for e in heard] == [9.5]
        await _bounded(budget.settle_usd(11.0))
        assert [(e.scope, e.observed, e.estimate) for e in heard[1:]] == [
            (BudgetScope.DAY, 0.0, 11.0)
        ]

    @pytest.mark.asyncio
    async def test_a_refusal_on_the_day_it_began_marks_it_once(self) -> None:
        ledger = _Ledger()
        ledger.days[_DAY] = 9.5
        bus = AgentEventBus()
        heard: List[BudgetExceededEvent] = []
        bus.subscribe(BudgetExceededEvent, heard.append)
        budget = _budget(ledger, day_usd_ceiling=10.0, events=bus)

        for _ in range(2):
            with pytest.raises(BudgetExceededError):
                await _bounded(budget.reserve_before_call(_HOLD))

        assert len(heard) == 1

    @pytest.mark.asyncio
    async def test_a_reserve_holds_on_the_day_it_reached_after_writing_what_was_pending(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        ledger = _Ledger()
        budget = _budget(ledger)
        ledger.script("apply", DayLedgerBusyError("busy"))
        await _bounded(budget.settle_usd(3.0))
        ledger.asked.clear()
        held = _Held()
        ledger.script("apply", held)
        reserve = asyncio.ensure_future(budget.reserve_before_call(_HOLD))
        await _bounded(held.entered.wait())

        monkeypatch.setattr(budget_module, "utc_day_key", lambda: _NEXT_DAY)
        held.released.set()
        await _bounded(reserve)

        assert ledger.asked[-1][:2] == ("reserve", _NEXT_DAY)
        assert ledger.days == {_DAY: 3.0, _NEXT_DAY: _HOLD}
        await _bounded(budget.release_reservation(_HOLD))
        assert ledger.days[_NEXT_DAY] == 0.0

    @pytest.mark.asyncio
    async def test_a_reserve_holds_on_the_day_it_reached_after_reading_the_mark_clear(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        ledger = _Ledger()
        budget = _budget(ledger)
        ledger.script("apply", ConfigurationError("refused"))
        await _bounded(budget.settle_usd(_CHARGE))
        held = _Held()
        ledger.script("spent", held)
        ledger.asked.clear()
        reserve = asyncio.ensure_future(budget.reserve_before_call(_HOLD))
        await _bounded(held.entered.wait())

        monkeypatch.setattr(budget_module, "utc_day_key", lambda: _NEXT_DAY)
        held.released.set()
        await _bounded(reserve)

        assert ledger.asked[-1][:2] == ("reserve", _NEXT_DAY)

    @pytest.mark.parametrize(
        "usage, pricing",
        [
            (None, _RATES),
            (Usage(), _RATES),
            (Usage(prompt_tokens=0, completion_tokens=0), _RATES),
            (_USAGE, _raises_raw),
        ],
        ids=["no-usage", "no-counts", "zero-counts", "a-pricing-that-fails"],
    )
    @pytest.mark.asyncio
    async def test_a_consume_on_a_later_day_charges_its_floor_there_and_undoes_the_hold_where_it_is(
        self, monkeypatch: pytest.MonkeyPatch, usage: Optional[Usage], pricing: Any
    ) -> None:
        ledger = _Ledger()
        budget = _budget(ledger, pricing=pricing)
        ledger.days[_DAY] = 2.0
        reserved = await _bounded(budget.reserve_before_call(_HOLD))
        monkeypatch.setattr(budget_module, "utc_day_key", lambda: _NEXT_DAY)

        await _bounded(budget.consume_reservation(reserved, usage))

        assert ledger.applied() == [{_DAY: -_HOLD, _NEXT_DAY: _HOLD}]
        assert ledger.days == {_DAY: 2.0, _NEXT_DAY: _HOLD}
        assert budget.session_spent_usd == _HOLD
        assert budget.reserved_usd == 0.0

    @pytest.mark.asyncio
    async def test_a_later_days_consume_kept_pending_writes_each_day_once(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        ledger = _Ledger()
        budget = _budget(ledger)
        reserved = await _bounded(budget.reserve_before_call(_HOLD))
        monkeypatch.setattr(budget_module, "utc_day_key", lambda: _NEXT_DAY)
        ledger.script("apply", DayLedgerBusyError("busy"))

        await _bounded(budget.consume_reservation(reserved, None))
        assert await _bounded(budget.day_spent_usd()) == _HOLD
        await _bounded(budget.settle_usd(0.5))

        assert ledger.applied()[-1] == {_DAY: -_HOLD, _NEXT_DAY: _HOLD + 0.5}
        assert ledger.days == {_DAY: 0.0, _NEXT_DAY: _HOLD + 0.5}


class TestAFailureThatIsNoException:
    @pytest.mark.asyncio
    async def test_on_a_reserve_the_hold_goes_back_and_it_ends_typed(self) -> None:
        ledger = _Ledger()
        ledger.script("reserve", _NotAnException("no exception for this test"))
        budget = _budget(ledger)

        with pytest.raises(ConfigurationError, match="_NotAnException"):
            await _bounded(budget.reserve_before_call(_HOLD))

        assert budget.reserved_usd == 0.0
        assert await _bounded(budget.reserve_before_call(_HOLD)) == _HOLD


class TestMoneyNotYetOnTheLedger:
    """A release counts once it has landed, on every figure and in every gate."""

    async def _with_a_release_pending(self, ledger: _Ledger) -> CostBudget:
        ledger.days[_DAY] = 7.0
        budget = _budget(ledger, day_usd_ceiling=10.0)
        reserved = await _bounded(budget.reserve_before_call(2.0))
        ledger.script("apply", DayLedgerBusyError("busy for this test"))
        await _bounded(budget.release_reservation(reserved))
        return budget

    @pytest.mark.asyncio
    async def test_the_day_figure_does_not_subtract_it(self) -> None:
        ledger = _Ledger()
        budget = await self._with_a_release_pending(ledger)

        assert await _bounded(budget.day_spent_usd()) == 9.0

    @pytest.mark.asyncio
    async def test_the_advisory_gate_refuses_what_it_would_make_room_for(self) -> None:
        ledger = _Ledger()
        budget = await self._with_a_release_pending(ledger)

        with pytest.raises(BudgetExceededError) as refused:
            await _bounded(budget.gate_before_call(1.5))

        assert refused.value.observed == 9.0

    @pytest.mark.asyncio
    async def test_it_gives_room_once_it_has_landed(self) -> None:
        ledger = _Ledger()
        budget = await self._with_a_release_pending(ledger)

        assert await _bounded(budget.reserve_before_call(1.5)) == 1.5

        assert ledger.days[_DAY] == 8.5
        assert await _bounded(budget.day_spent_usd()) == 8.5

    @pytest.mark.asyncio
    async def test_a_pending_charge_still_counts(self) -> None:
        ledger = _Ledger()
        ledger.days[_DAY] = 7.0
        budget = _budget(ledger, day_usd_ceiling=10.0)
        ledger.script("apply", DayLedgerBusyError("busy for this test"))
        await _bounded(budget.settle_usd(2.0))

        assert await _bounded(budget.day_spent_usd()) == 9.0
        with pytest.raises(BudgetExceededError):
            await _bounded(budget.gate_before_call(1.5))


class TestCostUsd:
    """What a call that has ended is charged: the price, or the floor."""

    @pytest.mark.asyncio
    async def test_a_usage_with_a_count_is_its_price(self) -> None:
        budget = _budget(_Ledger())

        assert await _bounded(budget.cost_usd(_USAGE, floor_usd=9.0)) == _CHARGE

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "usage",
        [None, Usage(), Usage(prompt_tokens=0, completion_tokens=0)],
        ids=["none", "no count", "zero counts"],
    )
    async def test_a_usage_with_no_count_is_the_floor(
        self, usage: Optional[Usage]
    ) -> None:
        budget = _budget(_Ledger())

        assert await _bounded(budget.cost_usd(usage, floor_usd=0.25)) == 0.25
        assert await _bounded(budget.cost_usd(usage)) == 0.0

    @pytest.mark.asyncio
    @pytest.mark.parametrize("answer", [math.nan, -1.0, "junk"], ids=repr)
    async def test_a_price_that_is_no_price_is_the_floor_logged(
        self, answer: Any, caplog: pytest.LogCaptureFixture
    ) -> None:
        async def answers(usage: Usage) -> Any:
            return answer

        budget = _budget(_Ledger(), pricing=answers)

        with caplog.at_level(logging.WARNING):
            assert await _bounded(budget.cost_usd(_USAGE, floor_usd=0.25)) == 0.25

        assert "charging its floor" in caplog.text

    @pytest.mark.asyncio
    async def test_a_pricing_that_raises_is_the_floor_logged(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        async def raises(usage: Usage) -> float:
            raise RuntimeError("down for this test")

        budget = _budget(_Ledger(), pricing=raises)

        with caplog.at_level(logging.WARNING):
            assert await _bounded(budget.cost_usd(_USAGE, floor_usd=0.25)) == 0.25

        assert "RuntimeError" in caplog.text and "down for this test" in caplog.text

    @pytest.mark.asyncio
    async def test_a_count_that_is_no_count_is_the_floor(self) -> None:
        budget = _budget(_Ledger())

        junk = Usage(prompt_tokens="many", completion_tokens=0)  # pyright: ignore[reportArgumentType]
        assert await _bounded(budget.cost_usd(junk, floor_usd=0.25)) == 0.25

    @pytest.mark.asyncio
    async def test_a_cancel_of_the_caller_is_a_cancel_and_no_charge(self) -> None:
        entered, released = asyncio.Event(), asyncio.Event()

        async def waits(usage: Usage) -> float:
            entered.set()
            await asyncio.wait_for(released.wait(), _BOUND_S)
            return 1.0

        budget = _budget(_Ledger(), pricing=waits)
        task = asyncio.ensure_future(budget.cost_usd(_USAGE, floor_usd=0.25))
        await _bounded(entered.wait())
        task.cancel()
        for _ in range(5):
            await asyncio.sleep(0)
        released.set()

        with pytest.raises(asyncio.CancelledError):
            await _bounded(task)

    @pytest.mark.asyncio
    async def test_a_floor_that_is_not_finite_is_refused(self) -> None:
        budget = _budget(_Ledger())

        with pytest.raises(ConfigurationError, match="cost_usd"):
            await _bounded(budget.cost_usd(_USAGE, floor_usd=math.inf))

    @pytest.mark.asyncio
    async def test_a_reserve_still_refuses_a_pricing_that_fails(self) -> None:
        async def raises(usage: Usage) -> float:
            raise RuntimeError("down for this test")

        ledger = _Ledger()
        budget = _budget(ledger, pricing=raises)
        model = ChatModel(FakeAdapter())

        with pytest.raises(ConfigurationError, match="down for this test"):
            await _bounded(budget.reserve_before_model(model, _MESSAGES))

        assert ledger.asked == []


class TestAMergedDeltaOfZero:
    """It is no write: the total does not move."""

    @pytest.mark.asyncio
    async def test_a_charge_equal_to_its_hold_writes_nothing(self) -> None:
        ledger = _Ledger()
        budget = _budget(ledger)
        reserved = await _bounded(budget.reserve_before_call(_CHARGE))

        await _bounded(budget.consume_reservation(reserved, _USAGE))

        assert ledger.applied() == []
        assert ledger.days[_DAY] == _CHARGE
        assert budget.reserved_usd == 0.0
        assert budget.session_spent_usd == _CHARGE

    @pytest.mark.asyncio
    async def test_a_pending_charge_and_an_equal_undo_write_nothing(self) -> None:
        ledger = _Ledger()
        budget = _budget(ledger)
        reserved = await _bounded(budget.reserve_before_call(0.5))
        ledger.script("apply", DayLedgerBusyError("busy for this test"))
        await _bounded(budget.settle_usd(0.5))
        assert len(ledger.applied()) == 1

        await _bounded(budget.release_reservation(reserved))

        assert len(ledger.applied()) == 1
        assert ledger.days[_DAY] == 0.5
        assert await _bounded(budget.day_spent_usd()) == 0.5
        assert await _bounded(budget.reserve_before_call(0.0)) == 0.0
        assert len(ledger.applied()) == 1


class TestWithNoLedger:
    @pytest.mark.asyncio
    async def test_the_day_figure_includes_a_hold(self) -> None:
        budget = CostBudget(pricing=_RATES)

        await _bounded(budget.reserve_before_call(_HOLD))

        assert await _bounded(budget.day_spent_usd()) == _HOLD

    @pytest.mark.asyncio
    async def test_one_path_enforces_the_day_ceiling(self) -> None:
        budget = CostBudget(day_usd_ceiling=1.5, pricing=_RATES)

        reserved = await _bounded(budget.reserve_before_call(_HOLD))
        with pytest.raises(BudgetExceededError) as refused:
            await _bounded(budget.reserve_before_call(_HOLD))

        assert refused.value.scope is BudgetScope.DAY
        assert refused.value.observed == _HOLD
        await _bounded(budget.consume_reservation(reserved, Usage(prompt_tokens=1)))
        assert budget.session_spent_usd == 1.0
        assert await _bounded(budget.day_spent_usd()) == 1.0

    @pytest.mark.asyncio
    async def test_a_day_roll_starts_the_new_day_at_zero(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        budget = CostBudget(pricing=_RATES)
        await _bounded(budget.settle_usd(3.0))

        monkeypatch.setattr(budget_module, "utc_day_key", lambda: _NEXT_DAY)

        assert await _bounded(budget.day_spent_usd()) == 0.0
        assert budget.session_spent_usd == 3.0

    @pytest.mark.asyncio
    async def test_no_pricing_charges_nothing(self) -> None:
        budget = CostBudget()

        await _bounded(budget.settle_usage(_USAGE))

        assert budget.session_spent_usd == 0.0
        assert await _bounded(budget.day_spent_usd()) == 0.0

    def test_from_settings_reads_zero_rates_as_no_pricing_and_no_path_as_no_file(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from fairlib.core import config as config_module

        limits = config_module.settings.limits.budget
        monkeypatch.setattr(limits, "usd_per_prompt_token", 0.0)
        monkeypatch.setattr(limits, "usd_per_completion_token", 0.0)
        monkeypatch.setattr(limits, "session_usd_ceiling", 0.0)
        monkeypatch.setattr(limits, "day_usd_ceiling", 0.0)
        monkeypatch.setattr(limits, "day_ledger_path", None)

        built = CostBudget.from_settings()

        assert built.is_unbounded()

    @pytest.mark.asyncio
    async def test_from_settings_builds_a_file_ledger_from_the_path(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        from fairlib.core import config as config_module

        limits = config_module.settings.limits.budget
        ledger_path = tmp_path / "day.json"
        monkeypatch.setattr(limits, "usd_per_prompt_token", 1.0)
        monkeypatch.setattr(limits, "usd_per_completion_token", 0.0)
        monkeypatch.setattr(limits, "session_usd_ceiling", 0.0)
        monkeypatch.setattr(limits, "day_usd_ceiling", 0.0)
        monkeypatch.setattr(limits, "day_ledger_path", str(ledger_path))

        built = CostBudget.from_settings()
        await _bounded(built.settle_usd(1.5))

        assert ledger_path.is_file()
        assert await _bounded(built.day_spent_usd()) == 1.5


class _ToAThread(AbstractCostLedger):
    """The ledger an adopter writes: each member one plain to_thread, nothing more.

    A call's thread waits for may_end once may_end is set up, so a cancel can land
    while the commit is still ahead of it.
    """

    def __init__(self) -> None:
        self.days: Dict[str, float] = {}
        self.may_end: Optional[threading.Event] = None
        self.entered = threading.Event()

    def _commit(self, change: Callable[[], Any]) -> Any:
        if self.may_end is not None:
            self.entered.set()
            self.may_end.wait(_BOUND_S)
        return change()

    async def spent(self, day: str) -> float:
        return await asyncio.to_thread(self._commit, lambda: self.days.get(day, 0.0))

    async def reserve(self, day: str, usd: float, ceiling: float) -> Optional[float]:
        def change() -> Optional[float]:
            total = self.days.get(day, 0.0) + usd
            if ceiling > 0.0 and total > ceiling:
                return None
            self.days[day] = total
            return total

        return await asyncio.to_thread(self._commit, change)

    async def apply(self, deltas: Mapping[str, float]) -> Mapping[str, float]:
        def change() -> Mapping[str, float]:
            for day, delta in deltas.items():
                self.days[day] = max(0.0, self.days.get(day, 0.0) + delta)
            return {day: self.days[day] for day in deltas}

        return await asyncio.to_thread(self._commit, change)


async def _cancel_during_the_commit(ledger: _ToAThread, call: Awaitable[Any]) -> None:
    """Cancel call while the ledger's thread is ahead of its commit, then let it end."""
    ledger.may_end, ledger.entered = threading.Event(), threading.Event()
    task = asyncio.ensure_future(call)
    assert await asyncio.to_thread(ledger.entered.wait, _BOUND_S)
    task.cancel()
    for _ in range(5):
        await asyncio.sleep(0)
    assert not task.done()
    ledger.may_end.set()
    await _bounded(asyncio.wait({task}))
    ledger.may_end = None
    assert task.cancelled()


class TestACancelOnAPlainLedger:
    @pytest.mark.asyncio
    async def test_a_settle_charges_once(self) -> None:
        ledger = _ToAThread()
        budget = _budget(ledger)

        await _cancel_during_the_commit(ledger, budget.settle_usd(1.0))
        await _bounded(budget.reserve_before_call(0.0))

        assert ledger.days[_DAY] == 1.0
        assert budget.session_spent_usd == 1.0

    @pytest.mark.asyncio
    async def test_a_reserve_is_undone_once_and_nothing_stands(self) -> None:
        ledger = _ToAThread()
        budget = _budget(ledger)

        await _cancel_during_the_commit(ledger, budget.reserve_before_call(1.0))
        await _bounded(budget.reserve_before_call(0.0))

        assert ledger.days[_DAY] == 0.0
        assert budget.reserved_usd == 0.0

    @pytest.mark.asyncio
    async def test_a_release_gives_back_once(self) -> None:
        ledger = _ToAThread()
        budget = _budget(ledger)
        held = await _bounded(budget.reserve_before_call(1.0))

        await _cancel_during_the_commit(ledger, budget.release_reservation(held))
        await _bounded(budget.reserve_before_call(0.0))

        assert ledger.days[_DAY] == 0.0
        assert budget.reserved_usd == 0.0


class _CountsCancels:
    """A plugin call that waits to be released and counts each cancel that reaches it."""

    def __init__(self) -> None:
        self.entered = asyncio.Event()
        self.released = asyncio.Event()
        self.cancels = 0

    async def wait(self) -> None:
        self.entered.set()
        while not self.released.is_set():
            try:
                await asyncio.wait_for(self.released.wait(), _BOUND_S)
            except asyncio.CancelledError:
                self.cancels += 1


class _NoCancelReaches(_Ledger):
    def __init__(self, gate: _CountsCancels, member: str) -> None:
        super().__init__()
        self.gate, self.member = gate, member

    async def _run(self, member: str, effect: Callable[[], Any]) -> Any:
        if member == self.member:
            await self.gate.wait()
        return await super()._run(member, effect)


_CANCELLED_STEPS: Dict[str, Tuple[str, Callable[[CostBudget], Awaitable[Any]]]] = {
    "reserve": ("reserve", lambda budget: budget.reserve_before_call(_HOLD)),
    "settle": ("apply", lambda budget: budget.settle_usd(_CHARGE)),
    "release": ("apply", lambda budget: budget.release_reservation(_HOLD)),
    "a read": ("spent", lambda budget: budget.day_spent_usd()),
    "a gate": ("spent", lambda budget: budget.gate_before_call(_HOLD)),
}


class TestNoCancelReachesAPlugin:
    @pytest.mark.parametrize("step", sorted(_CANCELLED_STEPS))
    @pytest.mark.asyncio
    async def test_a_ledger_call_is_waited_out_under_every_cancel(
        self, step: str
    ) -> None:
        member, begin = _CANCELLED_STEPS[step]
        gate = _CountsCancels()
        ledger = _NoCancelReaches(gate, member)
        budget = _budget(ledger, day_usd_ceiling=100.0)
        if step == "release":
            ledger.member = ""
            await _bounded(budget.reserve_before_call(_HOLD))
            ledger.member = member
        task = asyncio.ensure_future(begin(budget))
        await _bounded(gate.entered.wait())

        for _ in range(3):
            task.cancel()
            for _ in range(5):
                await asyncio.sleep(0)
        assert not task.done()
        gate.released.set()
        await _bounded(asyncio.wait({task}))

        assert task.cancelled()
        assert gate.cancels == 0

    @pytest.mark.parametrize(
        "begin",
        [
            lambda budget: budget.cost_usd(_USAGE),
            lambda budget: budget.settle_usage(_USAGE),
            lambda budget: budget.estimate_call_usd(_chat_model(), _MESSAGES),
        ],
        ids=["cost_usd", "settle_usage", "estimate_call_usd"],
    )
    @pytest.mark.asyncio
    async def test_a_pricing_call_is_waited_out_under_every_cancel(
        self, begin: Callable[[CostBudget], Awaitable[Any]]
    ) -> None:
        gate = _CountsCancels()

        async def pricing(usage: Usage) -> float:
            await gate.wait()
            return 1.0

        budget = _budget(_Ledger(), pricing=pricing)
        task = asyncio.ensure_future(begin(budget))
        await _bounded(gate.entered.wait())

        for _ in range(3):
            task.cancel()
            for _ in range(5):
                await asyncio.sleep(0)
        assert not task.done()
        gate.released.set()
        await _bounded(asyncio.wait({task}))

        assert task.cancelled()
        assert gate.cancels == 0

    @pytest.mark.asyncio
    async def test_a_reserve_cancelled_while_a_pricing_answers_holds_nothing(
        self,
    ) -> None:
        gate = _CountsCancels()

        async def pricing(usage: Usage) -> float:
            await gate.wait()
            return 1.0

        ledger = _Ledger()
        budget = _budget(ledger, pricing=pricing)
        task = asyncio.ensure_future(
            budget.reserve_before_model(_chat_model(), _MESSAGES)
        )
        await _bounded(gate.entered.wait())
        task.cancel()
        for _ in range(5):
            await asyncio.sleep(0)
        gate.released.set()
        await _bounded(asyncio.wait({task}))

        assert task.cancelled()
        assert ledger.asked == []
        assert budget.reserved_usd == 0.0


def _chat_model() -> ChatModel:
    return ChatModel(FakeAdapter("a reply"))


class TestWhatALedgerIsHanded:
    @pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf])
    @pytest.mark.parametrize(
        "step",
        ["reserve_before_call", "settle_usd", "release_reservation"],
    )
    @pytest.mark.asyncio
    async def test_an_amount_not_finite_never_reaches_it(
        self, step: str, bad: float
    ) -> None:
        ledger = _Ledger()
        budget = _budget(ledger)

        with pytest.raises(ConfigurationError):
            await _bounded(getattr(budget, step)(bad))

        assert ledger.asked == []

    @pytest.mark.parametrize(
        "step",
        [
            lambda budget: budget.gate_before_call(-1.0),
            lambda budget: budget.reserve_before_call(-1.0),
            lambda budget: budget.release_reservation(-1.0),
            lambda budget: budget.settle_usd(-1.0),
            lambda budget: budget.settle_usage(None, floor_usd=-1.0),
            lambda budget: budget.consume_reservation(-1.0, None),
            lambda budget: budget.cost_usd(None, floor_usd=-1.0),
        ],
        ids=[
            "gate_before_call",
            "reserve_before_call",
            "release_reservation",
            "settle_usd",
            "settle_usage",
            "consume_reservation",
            "cost_usd",
        ],
    )
    @pytest.mark.asyncio
    async def test_an_amount_below_zero_is_refused_and_never_reaches_it(
        self, step: Callable[[CostBudget], Awaitable[Any]]
    ) -> None:
        ledger = _Ledger()
        budget = _budget(ledger)

        with pytest.raises(ConfigurationError, match="negative"):
            await _bounded(step(budget))

        assert ledger.asked == []
        assert budget.session_spent_usd == 0.0

    @pytest.mark.parametrize("answer", [math.nan, math.inf, -1.0, "1.0"])
    @pytest.mark.asyncio
    async def test_a_price_that_is_no_price_never_reaches_it(self, answer: Any) -> None:
        async def pricing(usage: Usage) -> Any:
            return answer

        ledger = _Ledger()
        budget = _budget(ledger, pricing=pricing)

        with pytest.raises(ConfigurationError):
            await _bounded(budget.reserve_before_model(_chat_model(), _MESSAGES))

        assert ledger.asked == []

    @pytest.mark.asyncio
    async def test_deltas_that_add_past_a_float_never_reach_it(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        ledger = _Ledger()
        budget = _budget(ledger)
        ledger.script("apply", DayLedgerBusyError("busy"))
        await _bounded(budget.settle_usd(1e308))
        ledger.asked.clear()

        with caplog.at_level(logging.WARNING, logger="fairlib.core.budget"):
            await _bounded(budget.settle_usd(1e308))

        assert ledger.asked == []
        assert "marking ledger unusable" in caplog.text
        assert budget.session_spent_usd == math.inf
        assert await _bounded(budget.day_spent_usd()) == 1e308

    @pytest.mark.asyncio
    async def test_a_total_too_large_to_hold_is_refused_at_the_next_answer(
        self,
    ) -> None:
        budget = CostBudget(pricing=_RATES)
        await _bounded(budget.reserve_before_call(1e308))

        with pytest.raises(ConfigurationError, match="reserve must answer"):
            await _bounded(budget.reserve_before_call(1e308))
        with pytest.raises(ConfigurationError, match="spent must answer"):
            await _bounded(budget.day_spent_usd())

        assert list(budget._holds) == [(_DAY, 1e308)]


class _ReserveAnswers(_Ledger):
    def __init__(self, answer: Any) -> None:
        super().__init__()
        self.answer = answer

    async def reserve(self, day: str, usd: float, ceiling: float) -> Any:
        self.asked.append(("reserve", day, usd, ceiling))
        return self.answer


_JUNK_TOTALS = [False, True, "no", "1.0", math.nan, math.inf, -1.0, [], {}]


class TestWhatALedgerAnswers:
    @pytest.mark.parametrize("answer", _JUNK_TOTALS, ids=repr)
    @pytest.mark.asyncio
    async def test_a_reserve_answering_junk_is_refused_with_the_hold_taken_back(
        self, answer: Any
    ) -> None:
        ledger = _ReserveAnswers(answer)
        budget = _budget(ledger, day_usd_ceiling=1.0)

        with pytest.raises(ConfigurationError, match="reserve must answer"):
            await _bounded(budget.reserve_before_call(0.5))

        assert budget.reserved_usd == 0.0
        assert ledger.applied() == []

    @pytest.mark.parametrize("answer", [0, 0.0, 1, 2.5], ids=repr)
    @pytest.mark.asyncio
    async def test_a_reserve_answering_a_total_of_zero_or_more_grants(
        self, answer: Any
    ) -> None:
        budget = _budget(_ReserveAnswers(answer), day_usd_ceiling=1.0)

        assert await _bounded(budget.reserve_before_call(0.5)) == 0.5
        assert budget.reserved_usd == 0.5

    @pytest.mark.asyncio
    async def test_a_cancel_while_a_reserve_answers_junk_is_a_cancel_and_holds_nothing(
        self,
    ) -> None:
        release = asyncio.Event()
        entered = asyncio.Event()

        class _Slow(_ReserveAnswers):
            async def reserve(self, day: str, usd: float, ceiling: float) -> Any:
                entered.set()
                await asyncio.wait_for(release.wait(), _BOUND_S)
                return "no"

        ledger = _Slow("no")
        budget = _budget(ledger)
        task = asyncio.ensure_future(budget.reserve_before_call(0.5))
        await _bounded(entered.wait())
        task.cancel()
        for _ in range(5):
            await asyncio.sleep(0)
        release.set()
        await _bounded(asyncio.wait({task}))

        assert task.cancelled()
        assert budget.reserved_usd == 0.0
        assert ledger.applied() == []

    @pytest.mark.parametrize("answer", _JUNK_TOTALS, ids=repr)
    @pytest.mark.asyncio
    async def test_a_read_answering_junk_leaves_the_mark_standing(
        self, answer: Any
    ) -> None:
        class _ReadsJunk(_Ledger):
            junk = True

            async def spent(self, day: str) -> Any:
                return answer if self.junk else 0.0

        ledger = _ReadsJunk()
        budget = _budget(ledger)
        ledger.script("apply", ConfigurationError("refused"))
        await _bounded(budget.settle_usd(_CHARGE))

        with pytest.raises(ConfigurationError, match="previously failed"):
            await _bounded(budget.reserve_before_call(_HOLD))
        assert budget._ledger_unusable
        assert budget.reserved_usd == 0.0

        ledger.junk = False
        assert await _bounded(budget.reserve_before_call(_HOLD)) == _HOLD
        assert not budget._ledger_unusable


class TestASessionCeilingNeedsNoLedger:
    @pytest.mark.parametrize(
        "failure",
        [ConfigurationError("store refused"), RuntimeError("raw")],
        ids=["typed", "raw"],
    )
    @pytest.mark.asyncio
    async def test_paid_calls_stop_at_it_when_every_write_refuses(
        self, failure: Exception
    ) -> None:
        class _Refuses(_Ledger):
            async def apply(self, deltas: Mapping[str, float]) -> Mapping[str, float]:
                raise failure

        budget = _budget(
            _Refuses(),
            session_usd_ceiling=1.0,
            pricing=CostRates(usd_per_prompt_token=0.1),
        )
        calls = 0
        with pytest.raises(BudgetExceededError) as refused:
            for _ in range(100):
                hold = await _bounded(budget.reserve_before_call(0.2))
                await _bounded(
                    budget.consume_reservation(
                        hold, Usage(prompt_tokens=1, completion_tokens=0)
                    )
                )
                calls += 1

        assert refused.value.scope is BudgetScope.SESSION
        assert calls == 9
        assert budget.session_spent_usd == pytest.approx(0.9)

    @pytest.mark.asyncio
    async def test_a_charge_that_crosses_it_publishes_though_the_write_refused(
        self,
    ) -> None:
        crossings: List[BudgetExceededEvent] = []
        bus = AgentEventBus()
        bus.subscribe(BudgetExceededEvent, crossings.append)
        ledger = _Ledger()
        ledger.script("apply", ConfigurationError("store refused"))
        budget = _budget(ledger, session_usd_ceiling=1.0, events=bus)

        await _bounded(budget.settle_usd(_CHARGE))

        assert budget.session_spent_usd == _CHARGE
        assert [event.scope for event in crossings] == [BudgetScope.SESSION]
        assert budget._ledger_unusable


class _ParksFirstReserve(_Ledger):
    """Holds the first reserve before it takes effect, then answers as told."""

    def __init__(self) -> None:
        super().__init__()
        self.parked = asyncio.Event()
        self.go = asyncio.Event()
        self.first_answer: Any = "effect"

    async def reserve(self, day: str, usd: float, ceiling: float) -> Optional[float]:
        if not self.parked.is_set():
            self.parked.set()
            await asyncio.wait_for(self.go.wait(), _BOUND_S)
            if self.first_answer is None:
                return None
        return await super().reserve(day, usd, ceiling)


class TestAReserveInFlightOverMidnight:
    async def _overtaken(
        self, monkeypatch: pytest.MonkeyPatch, ledger: _ParksFirstReserve
    ) -> Tuple[CostBudget, asyncio.Future[float]]:
        """A reserve parked on the first day, and a later hold on the next day settled."""
        budget = _budget(ledger, day_usd_ceiling=10.0)
        slow = asyncio.ensure_future(budget.reserve_before_call(_HOLD))
        await _bounded(ledger.parked.wait())
        monkeypatch.setattr(budget_module, "utc_day_key", lambda: _NEXT_DAY)
        hold = await _bounded(budget.reserve_before_call(_HOLD))
        await _bounded(budget.consume_reservation(hold, _USAGE))
        return budget, slow

    @pytest.mark.asyncio
    async def test_a_later_settle_leaves_the_day_that_never_received_it(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        ledger = _ParksFirstReserve()
        ledger.days[_DAY] = 5.0
        budget, slow = await self._overtaken(monkeypatch, ledger)

        assert ledger.days == {_DAY: 5.0, _NEXT_DAY: _CHARGE}
        assert budget.reserved_usd == _HOLD
        ledger.go.set()
        await _bounded(asyncio.wait({slow}))

    @pytest.mark.asyncio
    async def test_refused_it_takes_nothing_from_the_new_day(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        ledger = _ParksFirstReserve()
        ledger.days[_DAY] = 5.0
        ledger.first_answer = None
        budget, slow = await self._overtaken(monkeypatch, ledger)
        still_open = await _bounded(budget.reserve_before_call(_HOLD))

        ledger.go.set()
        await _bounded(asyncio.wait({slow}))

        assert isinstance(slow.exception(), BudgetExceededError)
        assert ledger.days == {_DAY: 5.0, _NEXT_DAY: _CHARGE + still_open}
        assert list(budget._holds) == [(_NEXT_DAY, _HOLD)]
        assert budget.reserved_usd == _HOLD

    @pytest.mark.asyncio
    async def test_landed_its_hold_is_undone_on_the_day_that_received_it(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        ledger = _ParksFirstReserve()
        ledger.days[_DAY] = 5.0
        budget, slow = await self._overtaken(monkeypatch, ledger)

        ledger.go.set()
        hold = await _bounded(slow)
        assert list(budget._holds) == [(_DAY, _HOLD)]
        await _bounded(budget.release_reservation(hold))

        assert ledger.days == {_DAY: 5.0, _NEXT_DAY: _CHARGE}
        assert budget.reserved_usd == 0.0

    @pytest.mark.asyncio
    async def test_nothing_at_the_floor_is_lost_or_invented(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        ledger = _ParksFirstReserve()
        budget, slow = await self._overtaken(monkeypatch, ledger)

        ledger.go.set()
        hold = await _bounded(slow)
        await _bounded(budget.consume_reservation(hold, _USAGE))

        assert budget.session_spent_usd == 2 * _CHARGE
        assert budget.reserved_usd == 0.0
        assert sum(ledger.days.values()) == pytest.approx(2 * _CHARGE)
        assert ledger.days[_DAY] == pytest.approx(0.0)

    @pytest.mark.asyncio
    async def test_a_reserve_still_on_its_way_keeps_its_count_past_another_settle(
        self,
    ) -> None:
        ledger = _ParksFirstReserve()
        budget = _budget(ledger)
        slow = asyncio.ensure_future(budget.reserve_before_call(_HOLD))
        await _bounded(ledger.parked.wait())

        hold = await _bounded(budget.reserve_before_call(_HOLD))
        await _bounded(budget.release_reservation(hold))

        assert budget.reserved_usd == _HOLD
        ledger.go.set()
        assert await _bounded(slow) == _HOLD
        assert budget.reserved_usd == _HOLD


class TestAFreeModelKeepsNoHold:
    @pytest.mark.asyncio
    async def test_a_thousand_calls_leave_none(self) -> None:
        budget = CostBudget()
        model = ChatModel(FakeAdapter("a reply"))
        with cost_budget_scope(budget):
            for _ in range(1000):
                await _bounded(model.ainvoke(_MESSAGES))

        assert list(budget._holds) == []
        assert budget.reserved_usd == 0.0

    @pytest.mark.asyncio
    async def test_a_reserve_of_zero_still_asks_the_ledger(self) -> None:
        ledger = _Ledger()
        budget = _budget(ledger, day_usd_ceiling=1.0)
        ledger.days[_DAY] = 2.0

        with pytest.raises(BudgetExceededError):
            await _bounded(budget.reserve_before_call(0.0))

        assert ledger.members_asked()[0] == "reserve"
        assert budget.reserved_usd == 0.0
        assert await _bounded(budget.day_spent_usd()) == 2.0


def _end_the_loop_during(
    ledger: _ToAThread, step: Callable[[], Awaitable[Any]]
) -> None:
    """End an asyncio.run with step's ledger call in its thread, which then commits."""
    may_end, entered = threading.Event(), threading.Event()
    ledger.may_end, ledger.entered = may_end, entered
    timer = threading.Timer(0.1, may_end.set)

    async def main() -> None:
        asyncio.ensure_future(step())
        try:
            assert await asyncio.to_thread(entered.wait, _BOUND_S)
        finally:
            timer.start()

    asyncio.run(main())
    timer.join(_BOUND_S)
    ledger.may_end = None


class _ToAThreadBusyFirst(_ToAThread):
    """A plain ledger whose first apply finds it busy, so the budget keeps a pending delta."""

    def __init__(self) -> None:
        super().__init__()
        self.busy = True

    async def apply(self, deltas: Mapping[str, float]) -> Mapping[str, float]:
        if self.busy:
            self.busy = False
            raise DayLedgerBusyError("busy for this test")
        return await super().apply(deltas)


class TestALoopsEndCutsOffALedgerCall:
    """asyncio.run cancels every task when it ends, the budget's own among them."""

    def test_a_settle_that_landed_is_never_written_again(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        ledger = _ToAThread()
        budget = _budget(ledger)

        with caplog.at_level(logging.WARNING, logger="fairlib.core.budget"):
            _end_the_loop_during(ledger, lambda: budget.settle_usd(1.0))
        asyncio.run(_bounded(budget.reserve_before_call(0.0)))

        assert ledger.days[_DAY] == 1.0
        assert budget.session_spent_usd == 1.0
        assert "marking ledger unusable" in caplog.text
        assert asyncio.run(_bounded(budget.day_spent_usd())) == 1.0

    def test_a_consume_that_landed_is_never_written_again(self) -> None:
        ledger = _ToAThread()
        budget = _budget(ledger)
        held = asyncio.run(_bounded(budget.reserve_before_call(_HOLD)))

        _end_the_loop_during(ledger, lambda: budget.consume_reservation(held, _USAGE))
        asyncio.run(_bounded(budget.reserve_before_call(0.0)))

        assert ledger.days[_DAY] == _CHARGE
        assert budget.session_spent_usd == _CHARGE
        assert budget.reserved_usd == 0.0

    def test_a_release_that_landed_takes_no_other_budgets_money(self) -> None:
        ledger = _ToAThread()
        budget = _budget(ledger)
        held = asyncio.run(_bounded(budget.reserve_before_call(_HOLD)))
        ledger.days[_DAY] += 1.0

        _end_the_loop_during(ledger, lambda: budget.release_reservation(held))
        asyncio.run(_bounded(budget.reserve_before_call(0.0)))

        assert ledger.days[_DAY] == 1.0
        assert budget.reserved_usd == 0.0

    def test_a_reserve_cut_off_is_taken_back_here_and_never_undone_there(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        ledger = _ToAThread()
        budget = _budget(ledger)

        with caplog.at_level(logging.WARNING, logger="fairlib.core.budget"):
            _end_the_loop_during(ledger, lambda: budget.reserve_before_call(_HOLD))
        asyncio.run(_bounded(budget.reserve_before_call(0.0)))

        # The hold that landed stays on the day, on the safe side.
        assert ledger.days[_DAY] == _HOLD
        assert budget.reserved_usd == 0.0
        assert list(budget._holds) == []
        assert "reserve was cancelled" in caplog.text

    def test_what_was_pending_goes_with_the_write_that_carried_it(self) -> None:
        ledger = _ToAThreadBusyFirst()
        budget = _budget(ledger)
        asyncio.run(_bounded(budget.settle_usd(1.0)))

        _end_the_loop_during(ledger, lambda: budget.settle_usd(2.0))
        asyncio.run(_bounded(budget.reserve_before_call(0.0)))

        assert ledger.days[_DAY] == 3.0
        assert budget.session_spent_usd == 3.0
        assert asyncio.run(_bounded(budget.day_spent_usd())) == 3.0

    def test_a_write_of_what_was_pending_is_never_written_again(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        ledger = _ToAThreadBusyFirst()
        budget = _budget(ledger)
        asyncio.run(_bounded(budget.settle_usd(1.0)))

        with caplog.at_level(logging.WARNING, logger="fairlib.core.budget"):
            _end_the_loop_during(ledger, lambda: budget.reserve_before_call(0.0))
        asyncio.run(_bounded(budget.reserve_before_call(0.0)))

        assert ledger.days[_DAY] == 1.0
        assert "marking ledger unusable" in caplog.text

    def test_a_ledger_that_rolls_back_loses_the_charge_and_says_so(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        ledger = _Ledger()
        held = _Held()
        ledger.script("apply", held)
        budget = _budget(ledger)

        async def main() -> None:
            asyncio.ensure_future(budget.settle_usd(1.0))
            await _bounded(held.entered.wait())

        with caplog.at_level(logging.WARNING, logger="fairlib.core.budget"):
            asyncio.run(main())

        assert ledger.days.get(_DAY, 0.0) == 0.0
        assert budget.session_spent_usd == 1.0
        assert "marking ledger unusable" in caplog.text
        ledger.script("spent", ConfigurationError("still refused for this test"))
        with pytest.raises(ConfigurationError, match="previously failed"):
            asyncio.run(_bounded(budget.reserve_before_call(0.0)))
        assert asyncio.run(_bounded(budget.reserve_before_call(0.0))) == 0.0
        # The one apply it was asked: the charge is lost, and never written twice.
        assert ledger.applied() == [{_DAY: 1.0}]
        assert ledger.days.get(_DAY, 0.0) == 0.0


class TestALedgersOwnCancel:
    @pytest.mark.asyncio
    async def test_on_a_write_drops_what_was_pending_too(self) -> None:
        ledger = _Ledger()
        ledger.script(
            "apply", DayLedgerBusyError("busy for this test"), asyncio.CancelledError()
        )
        budget = _budget(ledger)

        await _bounded(budget.settle_usd(1.0))
        await _bounded(budget.settle_usd(2.0))
        assert await _bounded(budget.reserve_before_call(0.0)) == 0.0

        assert ledger.applied() == [{_DAY: 1.0}, {_DAY: 3.0}]
        assert budget.session_spent_usd == 3.0

    @pytest.mark.asyncio
    async def test_on_a_write_of_what_was_pending_reaches_the_caller_and_drops_it(
        self,
    ) -> None:
        ledger = _Ledger()
        ledger.script(
            "apply", DayLedgerBusyError("busy for this test"), asyncio.CancelledError()
        )
        budget = _budget(ledger)
        await _bounded(budget.settle_usd(1.0))

        with pytest.raises(asyncio.CancelledError):
            await _bounded(budget.reserve_before_call(0.0))
        assert await _bounded(budget.reserve_before_call(0.0)) == 0.0

        assert ledger.applied() == [{_DAY: 1.0}, {_DAY: 1.0}]

    @pytest.mark.asyncio
    async def test_on_a_reserve_is_logged_and_nothing_is_undone(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        ledger = _Ledger()
        ledger.script("reserve", asyncio.CancelledError())
        budget = _budget(ledger)

        with caplog.at_level(logging.WARNING, logger="fairlib.core.budget"):
            with pytest.raises(asyncio.CancelledError):
                await _bounded(budget.reserve_before_call(_HOLD))

        assert budget.reserved_usd == 0.0
        assert ledger.applied() == []
        assert "reserve was cancelled" in caplog.text


@pytest.mark.asyncio
async def test_a_landing_that_leaves_no_hold_leaves_exactly_zero_reserved() -> None:
    ledger = _Ledger()
    budget = _budget(ledger)
    await _bounded(budget.reserve_before_call(0.1))
    await _bounded(budget.reserve_before_call(0.2))
    held = _Held()
    ledger.script("reserve", held)
    landing = asyncio.ensure_future(budget.reserve_before_call(0.0))
    await _bounded(held.entered.wait())

    await _bounded(budget.release_reservation(0.1))
    await _bounded(budget.release_reservation(0.2))
    held.released.set()
    await _bounded(landing)

    assert budget.reserved_usd == 0.0


_NOT_AN_AMOUNT = {
    "word": "abc",
    "a_str_that_parses": "1.5",
    "none": None,
    "bool": True,
    "too_large_an_int": 10**400,
    "nan": math.nan,
    "infinity": math.inf,
    "list": [1.0],
}

_STEPS_OF_AN_AMOUNT: Dict[str, Callable[[CostBudget, Any], Awaitable[Any]]] = {
    "reserve_before_call": lambda budget, usd: budget.reserve_before_call(usd),
    "gate_before_call": lambda budget, usd: budget.gate_before_call(usd),
    "release_reservation": lambda budget, usd: budget.release_reservation(usd),
    "settle_usd": lambda budget, usd: budget.settle_usd(usd),
    "settle_usage": lambda budget, usd: budget.settle_usage(None, floor_usd=usd),
    "consume_reservation": lambda budget, usd: budget.consume_reservation(usd, None),
    "cost_usd": lambda budget, usd: budget.cost_usd(None, floor_usd=usd),
}


@pytest.mark.parametrize("amount", _NOT_AN_AMOUNT.values(), ids=_NOT_AN_AMOUNT.keys())
@pytest.mark.parametrize("step", _STEPS_OF_AN_AMOUNT)
@pytest.mark.asyncio
async def test_an_amount_that_is_no_finite_number_is_refused_typed(
    step: str, amount: Any
) -> None:
    ledger = _Ledger()
    budget = _budget(ledger)

    with pytest.raises(ConfigurationError, match="finite number"):
        await _bounded(_STEPS_OF_AN_AMOUNT[step](budget, amount))

    assert ledger.asked == []


def test_counting_a_messages_tokens_is_no_public_name() -> None:
    assert "estimate_messages_tokens" not in budget_module.__all__
    assert not hasattr(budget_module, "estimate_messages_tokens")


@pytest.mark.parametrize("ceiling", ["session_usd_ceiling", "day_usd_ceiling"])
@pytest.mark.parametrize(
    "bad",
    ["1", None, True, [1.0], math.nan, math.inf, 10**400],
    ids=["str", "none", "bool", "list", "nan", "inf", "huge"],
)
def test_a_ceiling_that_is_no_finite_number_is_refused_typed(
    ceiling: str, bad: object
) -> None:
    with pytest.raises(ConfigurationError, match=ceiling):
        CostBudget(**{ceiling: bad})  # pyright: ignore[reportArgumentType]


def test_an_int_ceiling_is_a_ceiling() -> None:
    async def priced(usage: Usage) -> float:
        return 0.0

    assert not CostBudget(session_usd_ceiling=2, pricing=priced).is_unbounded()
