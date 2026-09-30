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
            tool_results=False,
            max_stop_sequences=None,
        )

    def describe_config(self) -> ModelDescription:
        return ModelDescription(
            adapter="fake", model_name="fake", provider="fake", adapter_kwargs={}
        )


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
    def __class__(self):
        self.class_reads += 1
        return CostBudget


class _HostileDuckBudget(_DuckBudget):
    @property
    def __class__(self):
        self.class_reads += 1
        raise AssertionError("budget must be classified by its real type")


class _DuckStreamModel:
    """A model whose budget reaches streaming without bind_cost_budget."""

    def __init__(self, budget) -> None:
        self.cost_budget = budget
        self.calls = []
        self.usage = Usage(prompt_tokens=2, completion_tokens=1)

    async def astream(self, messages, **kwargs):
        self.calls.append("provider")
        yield Message(role="assistant", content="paid stream", usage=self.usage)


class TestBudgetAdmission:
    @pytest.mark.parametrize(
        "budget_type", [_DuckBudget, _SpoofedDuckBudget, _HostileDuckBudget]
    )
    def test_bind_refuses_duck_budget_without_reserving(self, budget_type):
        budget = budget_type()
        llm = _StreamModel()
        with pytest.raises(
            ConfigurationError,
            match=f"^budget must be a CostBudget or None; got {budget_type.__name__}$",
        ):
            llm.bind_cost_budget(budget)
        assert llm.cost_budget is None
        assert budget.calls == []
        assert budget.class_reads == 0

    @pytest.mark.parametrize(
        "budget_type", [_DuckBudget, _SpoofedDuckBudget, _HostileDuckBudget]
    )
    def test_invocation_constructor_refuses_duck_budget(self, budget_type):
        budget = budget_type()
        with pytest.raises(
            ConfigurationError,
            match=f"^budget must be a CostBudget or None; got {budget_type.__name__}$",
        ):
            ModelInvocation(
                None,
                identity=None,
                messages=_messages(),
                budget=budget,
                llm=_StreamModel(),
            )
        assert budget.calls == []
        assert budget.class_reads == 0

    @pytest.mark.parametrize(
        "budget_type", [_DuckBudget, _SpoofedDuckBudget, _HostileDuckBudget]
    )
    def test_stream_refuses_duck_budget_before_reserve_or_provider(self, budget_type):
        budget = budget_type()
        llm = _DuckStreamModel(budget)
        with pytest.raises(
            ConfigurationError,
            match=f"^budget must be a CostBudget or None; got {budget_type.__name__}$",
        ):
            asyncio.run(
                consume_model_stream(
                    llm, _messages(), events=None, source=StreamSource.PLANNER
                )
            )
        assert budget.calls == []
        assert budget.class_reads == 0
        assert llm.calls == []

    @pytest.mark.parametrize("budget_type", [CostBudget, _FailingBudget])
    def test_cost_budget_and_subclass_are_accepted_at_every_entry(self, budget_type):
        budget = budget_type()
        llm = _StreamModel()
        llm.bind_cost_budget(budget)
        assert llm.cost_budget is budget
        with ModelInvocation(
            None, identity=None, messages=_messages(), budget=budget, llm=llm
        ) as call:
            reply = call.completed(llm.invoke(_messages()))
        assert reply.content == "ok"
        stream_llm = _DuckStreamModel(budget)
        result = asyncio.run(
            consume_model_stream(
                stream_llm, _messages(), events=None, source=StreamSource.PLANNER
            )
        )
        assert result.text == "paid stream"
        assert stream_llm.calls == ["provider"]
        llm.bind_cost_budget(None)
        assert llm.cost_budget is None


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
    @pytest.mark.parametrize(
        "error, refuses_next",
        [(OSError("disk gone"), True), (DayLedgerBusyError("busy"), False)],
    )
    def test_zero_priced_settle_usage_keeps_the_stream(
        self, error, refuses_next, caplog
    ):
        class SettlingBudget(CostBudget):
            def __init__(self):
                super().__init__()
                self.settled = []

            def settle_usage(self, usage, *, floor_usd=0.0):
                self.settled.append(usage)
                raise error

        budget = SettlingBudget()
        llm = _DuckStreamModel(budget)
        with caplog.at_level(logging.WARNING, logger="fairlib.core.budget"):
            result = asyncio.run(
                consume_model_stream(
                    llm, _messages(), events=None, source=StreamSource.PLANNER
                )
            )
        assert result.text == "paid stream"
        assert result.usage == llm.usage
        assert budget.settled == [llm.usage]
        assert "CostBudget stream settle_usage" in caplog.text
        assert _refuses_next_reserve(budget) is refuses_next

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
