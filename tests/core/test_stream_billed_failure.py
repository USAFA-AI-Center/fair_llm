# <NOT_REVIEWED>
# tests/core/test_stream_billed_failure.py
"""A stream that fails after its first chunk with a billed reply is charged once."""

import asyncio
from typing import List, Optional

import pytest

from fairlib.core.budget import CostBudget, CostRates, cost_budget_scope
from fairlib.core.chat_model import ChatModel
from fairlib.core.errors import DegradedResponse
from fairlib.core.event_bus import AgentEventBus
from fairlib.core.events import (
    ModelInvocationEvent,
    ModelStreamEndEvent,
    StreamFinishReason,
    StreamSource,
)
from fairlib.core.message import Message, Usage
from fairlib.core.model_events import TextDelta
from fairlib.core.streaming import consume_model_stream
from tests.fake_adapter import FakeAdapter

# 1000 prompt tokens at 0.001 and 50 completion tokens at 0.002 cost 1.1 USD.
_BILLED = Usage(prompt_tokens=1000, completion_tokens=50)
_BILLED_USD = 1.1


class _CountingBudget(CostBudget):
    """A CostBudget that counts the charges it takes, by reservation or by usage."""

    def __init__(self) -> None:
        super().__init__(
            session_usd_ceiling=100.0,
            pricing=CostRates(
                usd_per_prompt_token=0.001, usd_per_completion_token=0.002
            ),
            # A reservation of 0.1 USD, so the reserve floor is a charge of its own.
            estimated_completion_tokens=50,
        )
        self.consumed = 0

    async def consume_reservation(
        self, reserved_usd: float, usage: Optional[Usage]
    ) -> None:
        self.consumed += 1
        await super().consume_reservation(reserved_usd, usage)

    async def settle_usage(
        self, usage: Optional[Usage], *, floor_usd: float = 0.0
    ) -> None:
        self.consumed += 1
        await super().settle_usage(usage, floor_usd=floor_usd)


def _run(failure: DegradedResponse):
    # Streams one text chunk, then raises the configured failure.
    llm = ChatModel(FakeAdapter((TextDelta("partial"), failure)))
    budget = _CountingBudget()
    with cost_budget_scope(budget):
        bus = AgentEventBus()
        ends: List[ModelStreamEndEvent] = []
        records: List[ModelInvocationEvent] = []
        bus.subscribe(ModelStreamEndEvent, ends.append)
        bus.subscribe(ModelInvocationEvent, records.append)
        llm.bind_event_bus(bus)
        with pytest.raises(DegradedResponse) as caught:
            asyncio.run(
                consume_model_stream(
                    llm,
                    [Message.user("hi")],
                    events=bus,
                    source=StreamSource.PLANNER,
                )
            )
        assert caught.value is failure
        return budget, ends, records


def test_a_billed_failure_after_the_first_chunk_is_charged_once():
    failure = DegradedResponse.for_kind(
        DegradedResponse.Kind.MALFORMED_RESPONSE,
        "the model refused the call",
        provider="fake",
        usage=_BILLED,
    )
    budget, ends, records = _run(failure)
    assert budget.consumed == 1
    assert budget.session_spent_usd == pytest.approx(_BILLED_USD)
    assert budget.reserved_usd == 0.0
    assert [(e.finish_reason, r.usage) for e, r in zip(ends, records, strict=True)] == [
        (StreamFinishReason.DEGRADED, _BILLED)
    ]


def test_a_failure_stating_no_usage_after_the_first_chunk_is_charged_its_hold():
    failure = DegradedResponse.for_kind(
        DegradedResponse.Kind.MALFORMED_RESPONSE, "the stream broke", provider="fake"
    )
    budget, ends, records = _run(failure)
    assert budget.consumed == 1
    assert budget.session_spent_usd == pytest.approx(0.1)
    assert budget.reserved_usd == 0.0
    assert [(e.finish_reason, r.usage) for e, r in zip(ends, records, strict=True)] == [
        (StreamFinishReason.DEGRADED, Usage())
    ]
