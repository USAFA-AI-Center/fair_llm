# <NOT_REVIEWED>
"""
Write your own cost ledger by implementing AbstractCostLedger, prove it, then share it between two budgets.

Overview:
    The demo writes SqliteCostLedger, where each call is one transaction on a
    SQLite file, so processes sharing the file lose no update, and runs the
    conformance suite over it. A CostBudget takes the ledger and by_model, a
    pricing that reads the model's name, and one ainvoke and one astream run
    under cost_budget_scope. A second budget on the same ledger starts its own
    session at 0, reads the same day's total, and calls the model until the
    day's ceiling refuses it.

Teaches:
    - AbstractCostLedger: spent, reserve and apply, reserve being one atomic
        check and add
    - CostLedgerCase and check_conformance: make builds a fresh ledger for
        each check, and make_unavailable one that is really busy
    - Pricing: an async callable from a Usage to USD, the Usage a reply carries,
        and on a stream the last chunk that has one
    - CostBudget(day_usd_ceiling=, pricing=, ledger=): the seam both are passed to
    - cost_budget_scope: charges a model call made outside an agent run,
        ainvoke and astream alike
    - BudgetExceededError, BudgetExceededEvent: the typed refusal and its event,
        each with the ledger's total, the estimate and the ceiling

You will see:
    The suite's report, with every check passed. The rates, then what the ainvoke
    and the astream each answered, with the model, tokens and charge, and the
    ledger's total. The second budget's session at 0 beside that total, both totals
    after each further call, the event of the ceiling it reached, and its refusal
    on scope day, with the total and the estimate that cross it.

Prerequisites:
    - Packages: pip install "fair-llm[local]"
    - Hardware: a GPU with about 16 GB
    - Model: qwen25-7b; set FAIR_LLM_DEMO_MODEL to override

Run:
    python demos/usage_telemetry/demo_custom_cost_ledger.py
"""

from __future__ import annotations

import asyncio
import contextlib
import math
import os
import sqlite3
import tempfile
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping, Optional

from fairlib import (
    AbstractCostLedger,
    AgentEventBus,
    BudgetExceededError,
    BudgetExceededEvent,
    ChatModel,
    ConfigurationError,
    CostBudget,
    CostLedgerCase,
    DayLedgerBusyError,
    HuggingFaceAdapter,
    Message,
    Usage,
    check_conformance,
    cost_budget_scope,
)

MODEL_NAME = os.environ.get("FAIR_LLM_DEMO_MODEL", "qwen25-7b")
QUESTION = [Message.user("Reply with exactly the word ok.")]
# USD per prompt token and per completion token, by the name a model reports.
USD_PER_TOKEN = {"Qwen/Qwen2.5-7B-Instruct": (0.001, 0.002)}
DEFAULT_USD_PER_TOKEN = (0.002, 0.004)
# A call here is about 36 prompt and 2 completion tokens, about 0.04 USD. This
# ceiling holds several, and the second budget calls until the ceiling refuses it.
DAY_CEILING_USD = 0.25


class SqliteCostLedger(AbstractCostLedger):
    """One table of day and total in a SQLite file, shared by whoever opens the file."""

    def __init__(self, path: Path, busy_seconds: float = 5.0) -> None:
        self.path = path
        self.busy_seconds = busy_seconds

    async def spent(self, day: str) -> float:
        """The day's total.

        A read takes the writer lock here to stay short, and a database ledger would
        read without it.
        """
        return await self._in_transaction(lambda db: self._total(db, day))

    async def reserve(self, day: str, usd: float, ceiling: float) -> Optional[float]:
        if not (math.isfinite(usd) and math.isfinite(ceiling)) or min(usd, ceiling) < 0:
            raise ConfigurationError("SqliteCostLedger: an amount it cannot record.")

        def add_within_the_ceiling(db: sqlite3.Connection) -> Optional[float]:
            total = self._total(db, day) + usd
            if ceiling > 0 and total > ceiling:
                return None
            self._store(db, day, total)
            return total

        return await self._in_transaction(add_within_the_ceiling)

    async def apply(self, deltas: Mapping[str, float]) -> Mapping[str, float]:
        if not all(math.isfinite(delta) for delta in deltas.values()):
            raise ConfigurationError("SqliteCostLedger: a delta it cannot record.")

        def add_each_day(db: sqlite3.Connection) -> Mapping[str, float]:
            totals = {}
            for day, delta in deltas.items():
                totals[day] = max(0.0, self._total(db, day) + delta)
                self._store(db, day, totals[day])
            return totals

        return await self._in_transaction(add_each_day)

    async def _in_transaction(self, step: Callable[[sqlite3.Connection], Any]) -> Any:
        """Run step on a thread and give its answer, even when this call is cancelled.

        A thread keeps running after its awaiter is cancelled, so a plain await
        could raise CancelledError for a commit that lands anyway. Waiting the
        thread out is the contract's duty: a cancelled call that took effect answers.
        The wait is bounded by busy_seconds, and the budget, not the ledger, raises
        the cancel once it has the answer.
        """
        thread = asyncio.ensure_future(asyncio.to_thread(self._transaction, step))
        while not thread.done():
            try:
                await asyncio.wait({thread})
            except asyncio.CancelledError:
                continue
        return thread.result()

    def _transaction(self, step: Callable[[sqlite3.Connection], Any]) -> Any:
        """One BEGIN IMMEDIATE transaction, so no process comes between read and write."""
        try:
            with contextlib.closing(
                sqlite3.connect(
                    self.path, timeout=self.busy_seconds, isolation_level=None
                )
            ) as db:
                db.execute("BEGIN IMMEDIATE")
                db.execute(
                    "CREATE TABLE IF NOT EXISTS totals (day TEXT PRIMARY KEY, usd REAL NOT NULL)"
                )
                answer = step(db)
                db.execute("COMMIT")
                return answer
        except sqlite3.OperationalError as exc:
            raise DayLedgerBusyError(f"SqliteCostLedger: {exc}") from exc
        except sqlite3.DatabaseError as exc:
            raise ConfigurationError(f"SqliteCostLedger: {exc}") from exc

    def _total(self, db: sqlite3.Connection, day: str) -> float:
        row = db.execute("SELECT usd FROM totals WHERE day = ?", (day,)).fetchone()
        return 0.0 if row is None else row[0]

    def _store(self, db: sqlite3.Connection, day: str, total: float) -> None:
        db.execute("INSERT OR REPLACE INTO totals VALUES (?, ?)", (day, total))


async def by_model(usage: Usage) -> float:
    """The usage's USD at its model's prices, or at the default for an unknown name."""
    per_prompt, per_completion = USD_PER_TOKEN.get(
        usage.model or "", DEFAULT_USD_PER_TOKEN
    )
    prompt, completion = usage.prompt_tokens or 0, usage.completion_tokens or 0
    return prompt * per_prompt + completion * per_completion


def print_charge(usage: Usage, charged: float) -> None:
    """Print a call's usage and charge, enough to work the charge from the rates."""
    print(
        f"  {usage.model}: {usage.prompt_tokens} prompt and "
        f"{usage.completion_tokens} completion tokens, charged {charged:.4f} USD"
    )


def print_event(event: BudgetExceededEvent) -> None:
    """Print the event a budget publishes the first time a ceiling is crossed."""
    print(
        f"BudgetExceededEvent: scope={event.scope.value} limit={event.limit} "
        f"observed={event.observed:.4f} estimate={event.estimate:.4f}"
    )


async def main() -> None:
    with tempfile.TemporaryDirectory() as temporary:
        folder = Path(temporary)

        print("--- The conformance suite over SqliteCostLedger ---")
        # Another connection really holds this database locked, so it is busy.
        locked = folder / "locked.db"
        with contextlib.closing(
            sqlite3.connect(locked, isolation_level=None)
        ) as holder:
            holder.execute("BEGIN EXCLUSIVE")
            report = await check_conformance(
                CostLedgerCase(
                    make=lambda: SqliteCostLedger(folder / f"{uuid.uuid4().hex}.db"),
                    make_unavailable=lambda: SqliteCostLedger(
                        locked, busy_seconds=0.05
                    ),
                )
            )
        print(report.render())

        print(f"\nLoading {MODEL_NAME} via the HuggingFaceAdapter...")
        llm = ChatModel(
            HuggingFaceAdapter(MODEL_NAME, do_sample=False), options={"max_tokens": 32}
        )
        ledger = SqliteCostLedger(folder / "ledger.db")
        today = datetime.now(timezone.utc).date().isoformat()

        print(f"\n--- A budget on the ledger, day ceiling {DAY_CEILING_USD} USD ---")
        print(f"by_model's USD per (prompt, completion) token: {USD_PER_TOKEN}")
        print(f"  and for any other model: {DEFAULT_USD_PER_TOKEN}")
        budget = CostBudget(
            day_usd_ceiling=DAY_CEILING_USD,
            pricing=by_model,
            ledger=ledger,
            estimated_completion_tokens=16,
        )
        with cost_budget_scope(budget):
            reply = await llm.ainvoke(QUESTION)
            print(f"ainvoke answered '{reply.text}'")
            print_charge(reply.usage, budget.session_spent_usd)
            print(f"  ledger total: {await ledger.spent(today):.4f} USD")

            spent_before = budget.session_spent_usd
            usage = None
            print("astream answered '", end="")
            async for chunk in llm.astream(QUESTION):
                print(chunk.text, end="", flush=True)
                if chunk.usage is not None:
                    usage = chunk.usage
            print("'")
            print_charge(usage, budget.session_spent_usd - spent_before)
            print(f"  ledger total: {await ledger.spent(today):.4f} USD")

        print("\n--- A second budget on the same ledger ---")
        bus = AgentEventBus()
        bus.subscribe(BudgetExceededEvent, print_event)
        second = CostBudget(
            day_usd_ceiling=DAY_CEILING_USD,
            pricing=by_model,
            ledger=ledger,
            estimated_completion_tokens=16,
            events=bus,
        )
        print(f"its session spent: {second.session_spent_usd:.4f} USD")
        print(f"its day spent:     {await second.day_spent_usd():.4f} USD")
        with cost_budget_scope(second):
            try:
                while True:
                    await llm.ainvoke(QUESTION)
                    print(
                        f"after a call: its session {second.session_spent_usd:.4f} USD, "
                        f"ledger total {await ledger.spent(today):.4f} USD"
                    )
            except BudgetExceededError as exc:
                print(
                    f"refused on scope {exc.scope.value}: {exc.observed:.4f} USD on the "
                    f"ledger + {exc.estimate:.4f} USD estimated for this call, over "
                    f"the ceiling of {exc.limit} USD"
                )


if __name__ == "__main__":
    asyncio.run(main())
