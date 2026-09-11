"""Unit tests for CostBudget pre-call gate and settlement."""

from pathlib import Path

import pytest

from fairlib.core.budget import CostBudget, CostRates
from fairlib.core.errors import BudgetExceededError, ConfigurationError
from fairlib.core.event_bus import AgentEventBus
from fairlib.core.events import (
    BudgetExceededEvent,
    ModelInvocationEvent,
    ModelInvocationOutcome,
)
from fairlib.core.message import Message, Usage


class _StubLLM:
    def estimate_token_count(self, text: str) -> int:
        return len(text) // 4


def test_unlimited_ceilings_never_refuse():
    budget = CostBudget(
        session_usd_ceiling=0.0,
        day_usd_ceiling=0.0,
        rates=CostRates(usd_per_prompt_token=1.0, usd_per_completion_token=1.0),
    )
    budget.gate_before_call(1_000_000.0)
    budget.settle_usd(50.0)
    assert budget.session_spent_usd == 50.0


def test_session_gate_refuses_before_call_and_emits_once():
    bus = AgentEventBus()
    events = []
    bus.subscribe(BudgetExceededEvent, events.append)
    budget = CostBudget(
        session_usd_ceiling=1.0,
        rates=CostRates(usd_per_prompt_token=0.01, usd_per_completion_token=0.02),
        estimated_completion_tokens=0,
        events=bus,
    )
    llm = _StubLLM()
    # 400 chars -> 100 prompt tokens -> 1.0 USD estimate; ceiling is 1.0 so
    # projected == ceiling is allowed; one more token tips it.
    messages = [Message(role="user", content="x" * 404)]
    with pytest.raises(BudgetExceededError) as exc_info:
        budget.gate_before_model(llm, messages)
    err = exc_info.value
    assert err.scope == "session"
    assert err.limit == 1.0
    assert len(events) == 1
    assert events[0].scope == "session"
    # Second refusal does not re-emit.
    with pytest.raises(BudgetExceededError):
        budget.gate_before_model(llm, messages)
    assert len(events) == 1


def test_settle_from_model_invocation_event():
    """Legacy emitters that still place reserved_usd on the event settle once."""
    bus = AgentEventBus()
    budget = CostBudget(
        session_usd_ceiling=10.0,
        rates=CostRates(usd_per_prompt_token=0.001, usd_per_completion_token=0.002),
        events=bus,
    )
    bus.emit(
        ModelInvocationEvent(
            model_name="stub",
            provider="test",
            duration_ms=1.0,
            outcome=ModelInvocationOutcome.COMPLETED,
            request_digest="abc",
            message_count=1,
            usage=Usage(prompt_tokens=100, completion_tokens=50),
            reserved_usd=0.2,
        )
    )
    assert budget.session_spent_usd == pytest.approx(0.2)
    # Telemetry-only events (reserved_usd=0) must not double-charge.
    bus.emit(
        ModelInvocationEvent(
            model_name="stub",
            provider="test",
            duration_ms=1.0,
            outcome=ModelInvocationOutcome.COMPLETED,
            request_digest="abc",
            message_count=1,
            usage=Usage(prompt_tokens=100, completion_tokens=50),
            reserved_usd=0.0,
        )
    )
    assert budget.session_spent_usd == pytest.approx(0.2)


def test_day_ledger_persists(tmp_path: Path):
    ledger = tmp_path / "day.json"
    first = CostBudget(
        day_usd_ceiling=5.0,
        rates=CostRates(usd_per_prompt_token=1.0),
        day_ledger_path=ledger,
    )
    first.settle_usd(1.5)
    second = CostBudget(
        day_usd_ceiling=5.0,
        rates=CostRates(usd_per_prompt_token=1.0),
        day_ledger_path=ledger,
    )
    assert second.day_spent_usd == pytest.approx(1.5)
    with pytest.raises(BudgetExceededError) as exc_info:
        second.gate_before_call(4.0)
    assert exc_info.value.scope == "day"


def test_corrupt_day_ledger_fails_closed(tmp_path: Path):
    ledger = tmp_path / "day.json"
    ledger.write_text("{not-json", encoding="utf-8")
    with pytest.raises(ConfigurationError, match="corrupt|unreadable"):
        CostBudget(
            day_usd_ceiling=5.0,
            rates=CostRates(usd_per_prompt_token=1.0),
            day_ledger_path=ledger,
        )


def test_settle_ledger_failure_keeps_reply_and_fails_closed(tmp_path: Path, monkeypatch):
    """B-6: day-ledger failure at settle must not discard paid output."""
    from fairlib.core.model_invocation import ModelInvocation

    ledger = tmp_path / "day.json"
    budget = CostBudget(
        session_usd_ceiling=10.0,
        day_usd_ceiling=10.0,
        rates=CostRates(usd_per_prompt_token=0.01),
        day_ledger_path=ledger,
        estimated_completion_tokens=0,
    )
    llm = _StubLLM()
    messages = [Message(role="user", content="hello")]

    def _boom(*_a, **_k):
        raise ConfigurationError("day ledger simulated corrupt")

    monkeypatch.setattr(budget, "_persist_day_delta_for_key_locked", _boom)

    with ModelInvocation(
        None, identity=None, messages=messages, budget=budget, llm=llm
    ) as call:
        reply = call.completed(
            Message(
                role="assistant",
                content="paid reply",
                usage=Usage(prompt_tokens=4, completion_tokens=2),
            )
        )
    assert reply.content == "paid reply"
    with pytest.raises(ConfigurationError, match="previously failed"):
        budget.reserve_before_call(0.01)


def test_release_ledger_failure_does_not_mask_provider_error(
    tmp_path: Path, monkeypatch
):
    """B-6: day-ledger failure at release must not replace AdapterError."""
    from fairlib.core.model_invocation import ModelInvocation

    ledger = tmp_path / "day.json"
    budget = CostBudget(
        session_usd_ceiling=10.0,
        day_usd_ceiling=10.0,
        rates=CostRates(usd_per_prompt_token=0.01),
        day_ledger_path=ledger,
        estimated_completion_tokens=0,
    )
    llm = _StubLLM()
    messages = [Message(role="user", content="hello")]

    def _boom(*_a, **_k):
        raise ConfigurationError("day ledger simulated corrupt")

    monkeypatch.setattr(budget, "_persist_day_delta_for_key_locked", _boom)

    with pytest.raises(RuntimeError, match="provider boom"):
        with ModelInvocation(
            None, identity=None, messages=messages, budget=budget, llm=llm
        ):
            raise RuntimeError("provider boom")
    with pytest.raises(ConfigurationError, match="previously failed"):
        budget.reserve_before_call(0.01)


def test_day_ledger_lock_uses_nonblocking_acquire(tmp_path: Path, monkeypatch):
    """S-7: ledger flock is LOCK_NB with bounded retry, not unbounded LOCK_EX."""
    import fairlib.core.budget as budget_mod

    ledger = tmp_path / "day.json"
    budget = CostBudget(
        day_usd_ceiling=5.0,
        rates=CostRates(usd_per_prompt_token=1.0),
        day_ledger_path=ledger,
    )
    seen = []

    real_flock = budget_mod.fcntl.flock

    def _spy(fd, op):
        seen.append(op)
        return real_flock(fd, op)

    monkeypatch.setattr(budget_mod.fcntl, "flock", _spy)
    budget.settle_usd(0.5)
    assert any(op & budget_mod.fcntl.LOCK_NB for op in seen if isinstance(op, int))


def test_negative_ceiling_rejected():
    with pytest.raises(ConfigurationError):
        CostBudget(session_usd_ceiling=-1.0)
