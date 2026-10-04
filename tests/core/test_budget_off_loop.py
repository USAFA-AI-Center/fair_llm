"""The day ledger's read-modify-write runs in a worker thread on the async paths."""

from __future__ import annotations

import asyncio
import json
import threading
from pathlib import Path
from typing import Any, AsyncIterator, Iterator, List

import pytest

import fairlib.core.budget as budget_module
from fairlib.core.budget import CostBudget, CostRates
from fairlib.core.events import StreamSource
from fairlib.core.generation_options import GENERATION_OPTION_NAMES
from fairlib.core.interfaces.llm import (
    AbstractChatModel,
    ModelCapabilities,
    ModelDescription,
)
from fairlib.core.message import Message, Usage
from fairlib.core.model_invocation import ModelInvocation
from fairlib.core.streaming import consume_model_stream

_MESSAGES = [Message(role="user", content="hello there")]
# 10 prompt tokens at 0.001 USD each.
_USAGE = Usage(prompt_tokens=10, completion_tokens=0)
_CHARGE = 0.01


def _on_a_loop_thread() -> bool:
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return False
    return True


class _StubLLM:
    def estimate_token_count(self, text: str) -> int:
        return 4


class _StreamingLLM(AbstractChatModel):
    """Streams one chunk whose usage the stream settles."""

    def invoke(self, messages: List[Message], **kwargs: Any) -> Message:
        return Message(role="assistant", content="unused")

    async def ainvoke(self, messages: List[Message], **kwargs: Any) -> Message:
        return self.invoke(messages)

    def stream(self, messages: List[Message], **kwargs: Any) -> Iterator[Message]:
        yield self.invoke(messages)

    async def astream(
        self, messages: List[Message], **kwargs: Any
    ) -> AsyncIterator[Message]:
        yield Message(role="assistant", content="streamed", usage=_USAGE)

    def get_model_capabilities(self) -> ModelCapabilities:
        return ModelCapabilities(
            streaming=True,
            tool_calling=False,
            vision=False,
            max_context_window=None,
            generation_options=frozenset(GENERATION_OPTION_NAMES),
            tool_results=False,
            max_stop_sequences=None,
        )

    def describe_config(self) -> ModelDescription:
        return ModelDescription(
            adapter="fake", model_name="fake", provider="fake", adapter_kwargs={}
        )


def _budget(ledger: Path) -> CostBudget:
    return CostBudget(
        day_usd_ceiling=1000.0,
        rates=CostRates(usd_per_prompt_token=0.001),
        estimated_completion_tokens=0,
        day_ledger_path=ledger,
    )


def _day_total(ledger: Path) -> float:
    return sum(json.loads(ledger.read_text(encoding="utf-8")).values())


@pytest.fixture
def ledger_writes(monkeypatch: pytest.MonkeyPatch) -> list[bool]:
    """Whether each ledger write ran on a thread that runs an event loop."""
    seen: list[bool] = []
    real = budget_module.write_text_atomic

    def recording(*args: Any, **kwargs: Any) -> Path:
        seen.append(_on_a_loop_thread())
        return real(*args, **kwargs)

    monkeypatch.setattr(budget_module, "write_text_atomic", recording)
    return seen


async def _one_call(budget: CostBudget) -> None:
    async with ModelInvocation(
        None, identity=None, messages=_MESSAGES, budget=budget, llm=_StubLLM()
    ) as call:
        call.completed(Message(role="assistant", content="ok", usage=_USAGE))


def test_an_async_invocation_writes_the_day_ledger_off_the_event_loop(
    tmp_path: Path, ledger_writes: list[bool]
) -> None:
    ledger = tmp_path / "day.json"
    budget = _budget(ledger)

    asyncio.run(_one_call(budget))

    assert len(ledger_writes) >= 2
    assert not any(ledger_writes)
    assert _day_total(ledger) == pytest.approx(_CHARGE)
    assert budget.reserved_usd == 0.0


def test_a_sync_invocation_still_charges_the_ledger_on_its_own_thread(
    tmp_path: Path, ledger_writes: list[bool]
) -> None:
    ledger = tmp_path / "day.json"
    budget = _budget(ledger)
    caller = threading.get_ident()
    threads: list[int] = []
    real_reserve = budget.reserve_before_call

    def recording_reserve(estimated_usd: float) -> float:
        threads.append(threading.get_ident())
        return real_reserve(estimated_usd)

    budget.reserve_before_call = recording_reserve  # type: ignore[method-assign]
    with ModelInvocation(
        None, identity=None, messages=_MESSAGES, budget=budget, llm=_StubLLM()
    ) as call:
        call.completed(Message(role="assistant", content="ok", usage=_USAGE))

    assert threads == [caller]
    assert _day_total(ledger) == pytest.approx(_CHARGE)


def test_a_consumed_stream_writes_the_day_ledger_off_the_event_loop(
    tmp_path: Path, ledger_writes: list[bool]
) -> None:
    ledger = tmp_path / "day.json"
    budget = _budget(ledger)
    llm = _StreamingLLM()
    llm.bind_cost_budget(budget)

    result = asyncio.run(
        consume_model_stream(
            llm, list(_MESSAGES), events=None, source=StreamSource.PLANNER
        )
    )

    assert result.text == "streamed"
    assert len(ledger_writes) >= 2
    assert not any(ledger_writes)
    assert _day_total(ledger) == pytest.approx(_CHARGE)
    assert budget.reserved_usd == 0.0


def test_concurrent_async_charges_from_two_budgets_on_one_ledger_lose_no_update(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A generous lock wait, so every charge reaches the file rather than
    # waiting in the process for the next lock.
    monkeypatch.setattr(budget_module._DayLedgerFileLock, "_LOCK_TIMEOUT_S", 60.0)
    ledger = tmp_path / "day.json"
    first, second = _budget(ledger), _budget(ledger)

    async def _many() -> None:
        await asyncio.gather(
            *(_one_call(first if index % 2 else second) for index in range(24))
        )

    asyncio.run(_many())

    assert _day_total(ledger) == pytest.approx(24 * _CHARGE)
    assert first.reserved_usd == 0.0 and second.reserved_usd == 0.0
    assert first.session_spent_usd + second.session_spent_usd == pytest.approx(
        24 * _CHARGE
    )


def test_a_call_cancelled_while_its_reserve_runs_hands_the_reservation_back(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ledger = tmp_path / "day.json"
    budget = _budget(ledger)
    entered = threading.Event()
    proceed = threading.Event()
    real = budget_module.write_text_atomic
    writes: list[str] = []

    def gated(path: Any, text: str, **kwargs: Any) -> Path:
        if not writes:
            entered.set()
            proceed.wait(10)
        writes.append(text)
        return real(path, text, **kwargs)

    monkeypatch.setattr(budget_module, "write_text_atomic", gated)
    reached_body: list[bool] = []

    async def _call() -> None:
        async with ModelInvocation(
            None, identity=None, messages=_MESSAGES, budget=budget, llm=_StubLLM()
        ):
            reached_body.append(True)

    async def _main() -> None:
        task = asyncio.ensure_future(_call())
        await asyncio.to_thread(entered.wait, 10)
        task.cancel()
        await asyncio.sleep(0)
        proceed.set()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(_main())

    assert reached_body == []
    assert budget.reserved_usd == 0.0
    assert _day_total(ledger) == pytest.approx(0.0)
