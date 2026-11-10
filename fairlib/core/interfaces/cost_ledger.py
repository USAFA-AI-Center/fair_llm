# <NOT_REVIEWED>
# fairlib/core/interfaces/cost_ledger.py
"""The cost ledger contract: the USD spent per day, shared by whoever charges it."""

from __future__ import annotations

import abc
from typing import Mapping, Optional


class AbstractCostLedger(abc.ABC):
    """The record of USD spent per day, shared by the budgets that charge it.

    A day is a UTC date string such as "2026-11-01". Several budgets, tasks,
    threads and event loops may call one ledger at once: no update is lost, and
    an awaited write is read back by the next spent. Tenancy is the constructor's.

    A call ends one of three ways, and in bounded time. Its answer, having taken
    effect. DayLedgerBusyError, temporarily unavailable, nothing taken effect.
    ConfigurationError, stored data that cannot be trusted, nothing taken effect.
    """

    @abc.abstractmethod
    async def spent(self, day: str) -> float:
        """Return the day's total, which is 0.0 for a day never written.

        The total includes what reserve holds, since a reserve adds to it.
        """

    @abc.abstractmethod
    async def reserve(self, day: str, usd: float, ceiling: float) -> Optional[float]:
        """Add usd to the day and return the new total, as one atomic step.

        When the new total would exceed ceiling, change nothing and return None.
        A total equal to the ceiling is allowed, and a ceiling of 0 means none.
        Reading, checking and then writing as separate steps loses updates across
        hosts. It is handed a usd and a ceiling that are finite numbers of 0 or more.
        """

    @abc.abstractmethod
    async def apply(self, deltas: Mapping[str, float]) -> Mapping[str, float]:
        """Add each day's delta and return the touched days' totals, as one atomic step.

        It is handed finite deltas. A delta may be negative, and it never takes a
        day below 0. An empty mapping changes nothing and returns an empty mapping.
        """
