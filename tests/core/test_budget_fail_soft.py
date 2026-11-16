# tests/core/test_budget_fail_soft.py
"""A settle or release never fails the call it accounts for; the next reserve refuses."""

import ast
import asyncio
import logging
from pathlib import Path
from typing import List

import pytest

import fairlib.core.file_cost_ledger as ledger_module
from fairlib.conformance.partners import MinimalCostLedger
from fairlib.core.budget import (
    CostBudget,
    CostRates,
    cost_budget_scope,
    current_cost_budget,
)
from fairlib.core.chat_model import ChatModel
from fairlib.core.errors import AdapterError, ConfigurationError
from fairlib.core.events import StreamSource
from fairlib.core.file_cost_ledger import FileCostLedger
from fairlib.core.message import Message, Usage
from fairlib.core.model_invocation import ModelInvocation
from fairlib.core.streaming import consume_model_stream
from tests.fake_adapter import FakeAdapter

_CORE = Path(__file__).resolve().parents[2] / "fairlib" / "core"
_BUDGET_METHODS = frozenset(
    {
        "reserve_before_model",
        "consume_reservation",
        "release_reservation",
        "settle_usage",
    }
)


def _messages() -> List[Message]:
    return [Message.user("hi")]


def _refuses_next_reserve(budget: CostBudget) -> bool:
    try:
        asyncio.run(budget.reserve_before_call(0.0))
    except ConfigurationError:
        return True
    return False


class _FourTokens(FakeAdapter):
    def estimate_token_count(self, text: str) -> int:
        return 4


def _rates() -> CostRates:
    return CostRates(usd_per_prompt_token=0.001)


def _corrupted_after_reserve(tmp_path: Path, monkeypatch) -> CostBudget:
    """A ledger budget whose ledger turns unreadable once the reserve has landed."""
    ledger = tmp_path / "day.json"
    file_ledger = FileCostLedger(ledger)
    budget = CostBudget(ledger=file_ledger, pricing=_rates(), day_usd_ceiling=100.0)
    real = file_ledger.reserve

    async def reserve_then_corrupt(day: str, usd: float, ceiling: float) -> object:
        total = await real(day, usd, ceiling)
        ledger.write_text("{not json", encoding="utf-8")
        return total

    monkeypatch.setattr(file_ledger, "reserve", reserve_then_corrupt)
    return budget


class _DuckBudget:
    def __init__(self) -> None:
        self.calls = []
        self.class_reads = 0

    def reserve_before_model(self, llm, messages) -> float:
        self.calls.append("reserve")
        return 1.0

    def consume_reservation(self, amount, usage) -> None:
        self.calls.append("consume")

    def release_reservation(self, amount) -> None:
        self.calls.append("release")


class _SpoofedDuckBudget(_DuckBudget):
    @property
    def __class__(self):  # pyright: ignore[reportIncompatibleMethodOverride]
        self.class_reads += 1
        return CostBudget


class _HostileDuckBudget(_DuckBudget):
    @property
    def __class__(self):  # pyright: ignore[reportIncompatibleMethodOverride]
        self.class_reads += 1
        raise AssertionError("budget must be classified by its real type")


_PAID_USAGE = Usage(prompt_tokens=2, completion_tokens=1)
# Its charge differs from the hold of a four-token estimate, so a settle writes.
_PAID_REPLY = Message.assistant("ok", usage=_PAID_USAGE)


class TestBudgetAdmission:
    @pytest.mark.parametrize(
        "budget_type", [_DuckBudget, _SpoofedDuckBudget, _HostileDuckBudget]
    )
    def test_a_scope_refuses_duck_budget_without_reserving(self, budget_type):
        budget = budget_type()
        with pytest.raises(
            ConfigurationError,
            match=rf"^budget takes a CostBudget; got {budget_type.__name__}\. None is accepted\.$",
        ):
            with cost_budget_scope(budget):
                pytest.fail("the block runs under no refused budget")
        assert current_cost_budget() is None
        assert budget.calls == []
        assert budget.class_reads == 0

    @pytest.mark.parametrize(
        "budget_type", [_DuckBudget, _SpoofedDuckBudget, _HostileDuckBudget]
    )
    def test_invocation_constructor_refuses_duck_budget(self, budget_type):
        budget = budget_type()
        with pytest.raises(
            ConfigurationError,
            match=rf"^budget takes a CostBudget; got {budget_type.__name__}\. None is accepted\.$",
        ):
            ModelInvocation(
                None,
                identity=None,
                messages=_messages(),
                budget=budget,
                llm=ChatModel(FakeAdapter("ok")),
            )
        assert budget.calls == []
        assert budget.class_reads == 0

    @pytest.mark.asyncio
    async def test_a_cost_budget_is_accepted_at_every_entry(self):
        budget = CostBudget()
        llm = ChatModel(FakeAdapter("ok"))
        async with ModelInvocation(
            None, identity=None, messages=_messages(), budget=budget, llm=llm
        ) as call:
            reply = call.completed(await llm.ainvoke(_messages()))
        assert reply.text == "ok"
        with cost_budget_scope(budget):
            assert current_cost_budget() is budget
            result = await consume_model_stream(
                llm, _messages(), events=None, source=StreamSource.PLANNER
            )
        assert result.text == "ok"
        assert current_cost_budget() is None


def _invoke(budget: CostBudget, failure: Exception | None = None) -> None:
    async def _call() -> None:
        async with ModelInvocation(
            None,
            identity=None,
            messages=_messages(),
            budget=budget,
            llm=ChatModel(_FourTokens("ok")),
        ) as call:
            if failure is not None:
                raise failure
            call.completed(_PAID_REPLY)

    asyncio.run(_call())


class TestModelInvocationKeepsItsOutcome:
    def test_a_settle_failure_keeps_the_reply_and_marks_the_ledger(
        self, tmp_path, monkeypatch, caplog
    ):
        budget = _corrupted_after_reserve(tmp_path, monkeypatch)
        with caplog.at_level(logging.WARNING, logger="fairlib.core.budget"):
            _invoke(budget)
        assert "CostBudget settle failed; marking ledger unusable" in caplog.text
        assert _refuses_next_reserve(budget)

    def test_a_release_failure_keeps_the_provider_error(
        self, tmp_path, monkeypatch, caplog
    ):
        budget = _corrupted_after_reserve(tmp_path, monkeypatch)
        with caplog.at_level(logging.WARNING, logger="fairlib.core.budget"):
            with pytest.raises(ValueError, match="provider"):
                _invoke(budget, ValueError("provider failed"))
        assert "CostBudget release failed; marking ledger unusable" in caplog.text
        assert _refuses_next_reserve(budget)


def _stream(budget: CostBudget, llm: ChatModel):
    with cost_budget_scope(budget):
        return asyncio.run(
            consume_model_stream(
                llm, _messages(), events=None, source=StreamSource.PLANNER
            )
        )


class TestStreamKeepsItsOutcome:
    def test_a_settle_failure_keeps_the_stream(self, tmp_path, monkeypatch):
        budget = _corrupted_after_reserve(tmp_path, monkeypatch)
        result = _stream(budget, ChatModel(_FourTokens(_PAID_REPLY)))
        assert result.text == "ok"
        assert budget._ledger_unusable
        assert _refuses_next_reserve(budget)

    def test_a_zero_priced_settle_usage_failure_keeps_the_stream(
        self, tmp_path, caplog
    ):
        # An estimate of no tokens reserves nothing, so the stream settles its
        # usage with no hold to consume.
        class _NoTokens(FakeAdapter):
            def estimate_token_count(self, text: str) -> int:
                return 0

        ledger = tmp_path / "day.json"
        rates = _rates()

        async def corrupt_then_price(usage: Usage) -> float:
            if usage.prompt_tokens:
                ledger.write_text("{not json", encoding="utf-8")
            return await rates(usage)

        budget = CostBudget(
            ledger=FileCostLedger(ledger),
            pricing=corrupt_then_price,
            day_usd_ceiling=100.0,
        )
        llm = ChatModel(_NoTokens(Message.assistant("paid stream", usage=_PAID_USAGE)))
        with caplog.at_level(logging.WARNING, logger="fairlib.core.budget"):
            result = _stream(budget, llm)
        assert result.text == "paid stream"
        assert result.usage == _PAID_USAGE
        assert "CostBudget settle failed; marking ledger unusable" in caplog.text
        assert _refuses_next_reserve(budget)

    def test_a_release_failure_keeps_the_provider_error(self, tmp_path, monkeypatch):
        budget = _corrupted_after_reserve(tmp_path, monkeypatch)
        llm = ChatModel(_FourTokens(AdapterError("provider failed", provider="fake")))
        with pytest.raises(AdapterError, match="provider"):
            _stream(budget, llm)
        assert budget._ledger_unusable
        assert _refuses_next_reserve(budget)


def test_cancellation_is_not_absorbed_by_a_post_call_step() -> None:
    entered: List[bool] = []
    released = asyncio.Event()

    class _WaitsTheFirstTime(MinimalCostLedger):
        async def apply(self, deltas):
            entered.append(True)
            await asyncio.wait_for(released.wait(), 10)
            return await super().apply(deltas)

    budget = CostBudget(ledger=_WaitsTheFirstTime())

    async def _main() -> bool:
        task = asyncio.ensure_future(budget.settle_usd(1.0))
        while not entered:
            await asyncio.sleep(0)
        task.cancel()
        await asyncio.sleep(0)
        released.set()
        await asyncio.wait_for(asyncio.wait({task}), 10)
        return task.cancelled()

    assert asyncio.run(asyncio.wait_for(_main(), 20))
    assert not _refuses_next_reserve(budget)


@pytest.mark.parametrize("module", ["model_invocation.py", "streaming.py"])
def test_the_seam_never_probes_a_budget_method(module):
    tree = ast.parse((_CORE / module).read_text(encoding="utf-8"))
    probes = [
        node.args[1].value
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "getattr"
        and len(node.args) >= 2
        and isinstance(node.args[1], ast.Constant)
        and node.args[1].value in _BUDGET_METHODS
    ]
    assert probes == []


_DEFERRING_CHILD = """
import sys
import time
from pathlib import Path

import asyncio

import fairlib.core.file_cost_ledger as ledger_module
from fairlib.core.budget import CostBudget, CostRates
from fairlib.core.file_cost_ledger import FileCostLedger

ledger_module._DayLedgerFileLock._LOCK_TIMEOUT_S = 0.05
budget = CostBudget(
    day_usd_ceiling=100.0,
    pricing=CostRates(usd_per_prompt_token=0.001),
    ledger=FileCostLedger(Path(sys.argv[1])),
)
asyncio.run(budget.settle_usd(0.75))
print("deferred", flush=True)
time.sleep(120)
"""


def _ledger_budget(ledger: Path) -> CostBudget:
    return CostBudget(
        day_usd_ceiling=100.0,
        pricing=CostRates(usd_per_prompt_token=0.001),
        ledger=FileCostLedger(ledger),
    )


def _transact(ledger: FileCostLedger) -> None:
    from fairlib.core.budget import utc_day_key

    asyncio.run(ledger.apply({utc_day_key(): 0.0}))


def _day_of(ledger: Path) -> float:
    import json

    from fairlib.core.budget import utc_day_key

    return json.loads(ledger.read_text(encoding="utf-8")).get(utc_day_key(), 0.0)


def test_a_settle_past_the_wait_survives_a_process_exit(tmp_path: Path) -> None:
    """A deferred charge outlives its SIGKILLed writer and another process folds it."""
    import os
    import select
    import signal
    import subprocess
    import sys

    fcntl = pytest.importorskip("fcntl")
    ledger = tmp_path / "day.json"
    script = tmp_path / "defer.py"
    script.write_text(_DEFERRING_CHILD, encoding="utf-8")
    env = dict(os.environ)
    env["PYTHONPATH"] = str(_CORE.parents[1])
    holder = (tmp_path / "day.json.lock").open("a+", encoding="utf-8")
    fcntl.flock(holder.fileno(), fcntl.LOCK_EX)
    child = subprocess.Popen(
        [sys.executable, str(script), str(ledger)],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    try:
        assert child.stdout is not None
        ready, _, _ = select.select([child.stdout], [], [], 60)
        assert ready, "the child never reported its deferral"
        assert child.stdout.readline().strip() == b"deferred"
    finally:
        child.send_signal(signal.SIGKILL)
        child.wait(30)
        fcntl.flock(holder.fileno(), fcntl.LOCK_UN)
        holder.close()
    assert child.returncode == -signal.SIGKILL
    assert asyncio.run(_ledger_budget(ledger).day_spent_usd()) == pytest.approx(0.75)
    _transact(FileCostLedger(ledger))
    assert _day_of(ledger) == pytest.approx(0.75)


def test_the_side_file_is_replayed_once(tmp_path: Path) -> None:
    from fairlib.core.budget import utc_day_key

    ledger = tmp_path / "day.json"
    first = FileCostLedger(ledger)
    second = FileCostLedger(ledger)
    asyncio.run(CostBudget(ledger=first).settle_usd(1.0))
    ledger_module._write_side_file(ledger, {utc_day_key(): 0.5})
    assert asyncio.run(_ledger_budget(ledger).day_spent_usd()) == pytest.approx(1.5)
    for held in (first, second, first, second):
        _transact(held)
    assert _day_of(ledger) == pytest.approx(1.5)
    assert asyncio.run(_ledger_budget(ledger).day_spent_usd()) == pytest.approx(1.5)


def test_a_torn_side_file_is_typed(tmp_path: Path) -> None:
    ledger = tmp_path / "day.json"
    held = FileCostLedger(ledger)
    asyncio.run(CostBudget(ledger=held).settle_usd(1.0))
    side = tmp_path / "day.json.deferred"
    side.mkdir()
    (side / ("f" * 32 + ".json")).write_text('{"2026-', encoding="utf-8")
    before = ledger.read_text(encoding="utf-8")
    with pytest.raises(ConfigurationError, match="side file"):
        _transact(held)
    assert ledger.read_text(encoding="utf-8") == before
    with pytest.raises(ConfigurationError, match="side file"):
        asyncio.run(_ledger_budget(ledger).day_spent_usd())
