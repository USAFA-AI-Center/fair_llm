"""CostBudget.ledger_fail_soft: the one fail-soft policy for post-call ledger steps."""

import ast
import asyncio
import logging
from pathlib import Path
from typing import Any, AsyncIterator, Iterator, List, Optional

import pytest

from fairlib.core.budget import CostBudget
from fairlib.core.errors import ConfigurationError, DayLedgerBusyError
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

_CORE = Path(__file__).resolve().parents[2] / "fairlib" / "core"
_BUDGET_METHODS = frozenset(
    {
        "reserve_before_model",
        "consume_reservation",
        "release_reservation",
        "mark_ledger_unusable",
        "settle_usage",
    }
)


def _messages() -> List[Message]:
    return [Message(role="user", content="hi")]


def _refuses_next_reserve(budget: CostBudget) -> bool:
    try:
        budget.reserve_before_call(0.0)
    except ConfigurationError:
        return True
    return False


class _FailingBudget(CostBudget):
    """Reserves a fixed amount; consume and release raise the configured errors."""

    def __init__(
        self,
        *,
        consume_error: Optional[Exception] = None,
        release_error: Optional[Exception] = None,
    ) -> None:
        super().__init__()
        self.consume_error = consume_error
        self.release_error = release_error

    def reserve_before_model(self, llm, messages, *, completion_tokens=None) -> float:
        return 1.0

    def consume_reservation(self, reserved_usd: float, usage: Optional[Usage]) -> None:
        if self.consume_error is not None:
            raise self.consume_error

    def release_reservation(self, estimated_usd: float) -> None:
        if self.release_error is not None:
            raise self.release_error


class _StreamModel(AbstractChatModel):
    """Streams one chunk, or raises the configured error before its first chunk."""

    def __init__(self, error: Optional[Exception] = None) -> None:
        self.error = error

    def invoke(self, messages: List[Message], **kwargs: Any) -> Message:
        return Message(role="assistant", content="ok")

    async def ainvoke(self, messages: List[Message], **kwargs: Any) -> Message:
        return self.invoke(messages)

    def stream(self, messages: List[Message], **kwargs: Any) -> Iterator[Message]:
        yield self.invoke(messages)

    async def astream(
        self, messages: List[Message], **kwargs: Any
    ) -> AsyncIterator[Message]:
        if self.error is not None:
            raise self.error
        yield Message(role="assistant", content="ok")

    def get_model_capabilities(self) -> ModelCapabilities:
        return ModelCapabilities(
            streaming=True,
            tool_calling=False,
            vision=False,
            max_context_window=None,
            generation_options=frozenset(GENERATION_OPTION_NAMES),
        )

    def describe_config(self) -> ModelDescription:
        return ModelDescription(
            adapter="fake", model_name="fake", provider="fake", adapter_kwargs={}
        )


class TestPolicy:
    def test_a_clean_step_passes_through(self):
        budget = CostBudget()
        with budget.ledger_fail_soft("settle"):
            pass
        assert not _refuses_next_reserve(budget)

    def test_a_busy_ledger_defers_and_the_budget_stays_open(self, caplog):
        budget = CostBudget()
        with caplog.at_level(logging.WARNING, logger="fairlib.core.budget"):
            with budget.ledger_fail_soft("settle"):
                raise DayLedgerBusyError("flock timed out")
        assert "CostBudget settle deferred on busy day ledger" in caplog.text
        assert not _refuses_next_reserve(budget)

    def test_any_other_failure_marks_the_ledger_unusable(self, caplog):
        budget = CostBudget()
        with caplog.at_level(logging.WARNING, logger="fairlib.core.budget"):
            with budget.ledger_fail_soft("release"):
                raise OSError("disk gone")
        assert "CostBudget release failed; marking ledger unusable" in caplog.text
        assert _refuses_next_reserve(budget)

    def test_cancellation_is_not_absorbed(self):
        budget = CostBudget()
        with pytest.raises(asyncio.CancelledError):
            with budget.ledger_fail_soft("stream release"):
                raise asyncio.CancelledError()
        assert not _refuses_next_reserve(budget)


class TestModelInvocationRoutesThroughThePolicy:
    def test_a_settle_failure_keeps_the_reply_and_marks_the_ledger(self):
        budget = _FailingBudget(consume_error=OSError("disk gone"))
        with ModelInvocation(
            None, identity=None, messages=_messages(), budget=budget, llm=_StreamModel()
        ):
            pass
        assert _refuses_next_reserve(budget)

    def test_a_busy_settle_defers(self):
        budget = _FailingBudget(consume_error=DayLedgerBusyError("busy"))
        with ModelInvocation(
            None, identity=None, messages=_messages(), budget=budget, llm=_StreamModel()
        ):
            pass
        assert not _refuses_next_reserve(budget)

    def test_a_release_failure_keeps_the_provider_error(self):
        budget = _FailingBudget(release_error=OSError("disk gone"))
        with pytest.raises(ValueError, match="provider"):
            with ModelInvocation(
                None,
                identity=None,
                messages=_messages(),
                budget=budget,
                llm=_StreamModel(),
            ):
                raise ValueError("provider failed")
        assert _refuses_next_reserve(budget)


class TestStreamRoutesThroughThePolicy:
    def test_a_stream_settle_failure_keeps_the_stream(self):
        budget = _FailingBudget(consume_error=OSError("disk gone"))
        llm = _StreamModel()
        llm.bind_cost_budget(budget)
        result = asyncio.run(
            consume_model_stream(
                llm, _messages(), events=None, source=StreamSource.PLANNER
            )
        )
        assert result.text == "ok"
        assert _refuses_next_reserve(budget)

    def test_a_busy_stream_settle_defers(self):
        budget = _FailingBudget(consume_error=DayLedgerBusyError("busy"))
        llm = _StreamModel()
        llm.bind_cost_budget(budget)
        result = asyncio.run(
            consume_model_stream(
                llm, _messages(), events=None, source=StreamSource.PLANNER
            )
        )
        assert result.text == "ok"
        assert not _refuses_next_reserve(budget)

    def test_a_stream_release_failure_keeps_the_provider_error(self):
        budget = _FailingBudget(release_error=OSError("disk gone"))
        llm = _StreamModel(error=ValueError("provider failed"))
        llm.bind_cost_budget(budget)
        with pytest.raises(ValueError, match="provider"):
            asyncio.run(
                consume_model_stream(
                    llm, _messages(), events=None, source=StreamSource.PLANNER
                )
            )
        assert _refuses_next_reserve(budget)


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
