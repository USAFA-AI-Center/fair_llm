# <NOT_REVIEWED>
"""A stream that fails after its first chunk with a billed reply is charged once."""

import asyncio
from typing import Any, AsyncIterator, Iterator, List, Optional

import pytest

from fairlib.core.budget import CostBudget, CostRates, cost_budget_scope
from fairlib.core.errors import DegradedResponse
from fairlib.core.event_bus import AgentEventBus
from fairlib.core.events import (
    ModelStreamEndEvent,
    StreamFinishReason,
    StreamSource,
)
from fairlib.core.generation_options import GENERATION_OPTION_NAMES
from fairlib.core.interfaces.llm import AbstractChatModel
from fairlib.core.message import Message, Usage
from fairlib.core.streaming import consume_model_stream
from fairlib.core.types import ModelCapabilities, ModelDescription

# 1000 prompt tokens at 0.001 and 50 completion tokens at 0.002 cost 1.1 USD.
_BILLED = Usage(prompt_tokens=1000, completion_tokens=50)
_BILLED_USD = 1.1


class _CountingBudget(CostBudget):
    """A CostBudget that counts the charges it takes, by reservation or by usage."""

    def __init__(self) -> None:
        super().__init__(
            session_usd_ceiling=100.0,
            rates=CostRates(usd_per_prompt_token=0.001, usd_per_completion_token=0.002),
        )
        self.consumed = 0

    def consume_reservation(self, reserved_usd: float, usage: Optional[Usage]) -> None:
        self.consumed += 1
        super().consume_reservation(reserved_usd, usage)

    def settle_usage(self, usage: Optional[Usage], *, floor_usd: float = 0.0) -> None:
        self.consumed += 1
        super().settle_usage(usage, floor_usd=floor_usd)


class _FailsMidStream(AbstractChatModel):
    """Streams one text chunk, then raises the configured failure."""

    def __init__(self, failure: DegradedResponse) -> None:
        self.failure = failure

    def invoke(self, messages: List[Message], **kwargs: Any) -> Message:
        return Message.assistant("unused")

    async def ainvoke(self, messages: List[Message], **kwargs: Any) -> Message:
        return self.invoke(messages)

    def stream(self, messages: List[Message], **kwargs: Any) -> Iterator[Message]:
        yield self.invoke(messages)

    async def astream(
        self, messages: List[Message], **kwargs: Any
    ) -> AsyncIterator[Message]:
        yield Message.assistant("partial")
        raise self.failure

    def get_model_capabilities(self) -> ModelCapabilities:
        return ModelCapabilities(
            streaming=True,
            tool_calling=False,
            vision=False,
            max_context_window=None,
            generation_options=frozenset(GENERATION_OPTION_NAMES),
            tool_results=False,
            max_stop_sequences=None,
            guaranteed_concurrent_calls=None,
        )

    def describe_config(self) -> ModelDescription:
        return ModelDescription(
            adapter="fake", model_name="fake", provider="fake", adapter_kwargs={}
        )


def _run(failure: DegradedResponse):
    llm = _FailsMidStream(failure)
    budget = _CountingBudget()
    with cost_budget_scope(budget):
        bus = AgentEventBus()
        ends: List[ModelStreamEndEvent] = []
        bus.subscribe(ModelStreamEndEvent, ends.append)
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
        return budget, ends


def test_a_billed_failure_after_the_first_chunk_is_charged_once():
    failure = DegradedResponse.for_kind(
        DegradedResponse.Kind.MALFORMED_RESPONSE,
        "the model refused the call",
        provider="fake",
        usage=_BILLED,
    )
    budget, ends = _run(failure)
    assert budget.consumed == 1
    assert budget.session_spent_usd == pytest.approx(_BILLED_USD)
    assert budget.reserved_usd == 0.0
    assert [(e.finish_reason, e.usage) for e in ends] == [
        (StreamFinishReason.DEGRADED, _BILLED)
    ]


def test_an_unbilled_failure_after_the_first_chunk_releases_uncharged():
    failure = DegradedResponse.for_kind(
        DegradedResponse.Kind.MALFORMED_RESPONSE, "the stream broke", provider="fake"
    )
    budget, ends = _run(failure)
    assert budget.consumed == 0
    assert budget.session_spent_usd == 0.0
    assert budget.reserved_usd == 0.0
    assert [(e.finish_reason, e.usage) for e in ends] == [
        (StreamFinishReason.DEGRADED, None)
    ]
