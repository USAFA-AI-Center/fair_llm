# <NOT_REVIEWED>
"""A stream that fails after the provider reported usage is charged that usage once.

A streaming adapter yields the usage it has read so far on content-less
chunks; consume_model_stream settles the last usage it saw when the stream
ends in a DegradedResponse that carries none, and its end event carries the
charge.
"""

import asyncio
from typing import Any, AsyncIterator, Iterator, List, Optional

import pytest

from fairlib.core._resilience import Resilience
from fairlib.core.budget import CostBudget, CostRates, cost_budget_scope
from fairlib.core.errors import DegradedResponse
from fairlib.core.event_bus import AgentEventBus
from fairlib.core.events import ModelStreamEndEvent, StreamFinishReason, StreamSource
from fairlib.core.generation_options import GENERATION_OPTION_NAMES
from fairlib.core.interfaces.llm import AbstractChatModel
from fairlib.core.message import DoneReason, Message, Usage
from fairlib.core.streaming import consume_model_stream
from fairlib.core.types import ModelCapabilities, ModelDescription

# 100 prompt tokens at 0.001 and 5 completion tokens at 0.002 cost 0.11 USD.
_PARTIAL = Usage(prompt_tokens=100, completion_tokens=5)
_PARTIAL_USD = 0.11
_FINAL = Usage(prompt_tokens=100, completion_tokens=20, done_reason=DoneReason.STOP)
_FINAL_USD = 0.14
_MESSAGES = [Message.user("hi")]


def _broken() -> DegradedResponse:
    return DegradedResponse.for_kind(
        DegradedResponse.Kind.CONNECTION, "the stream broke", provider="fake"
    )


class _Scripted(AbstractChatModel):
    """Streams the scripted chunks, then raises, stalls, or ends.

    end is "raise" (a DegradedResponse carrying no usage), "stall" (the
    stream waits past a 0.2 s per-chunk deadline) or "complete".
    """

    def __init__(self, chunks: List[Message], end: str) -> None:
        self.chunks = chunks
        self.end = end
        self._resilience = Resilience(provider="fake", timeout=0.2, emit=lambda e: None)

    def invoke(self, messages: List[Message], **kwargs: Any) -> Message:
        return Message.assistant("unused")

    async def ainvoke(self, messages: List[Message], **kwargs: Any) -> Message:
        return self.invoke(messages)

    def stream(self, messages: List[Message], **kwargs: Any) -> Iterator[Message]:
        yield self.invoke(messages)

    async def astream(
        self, messages: List[Message], **kwargs: Any
    ) -> AsyncIterator[Message]:
        async def scripted() -> AsyncIterator[Message]:
            for chunk in self.chunks:
                await asyncio.sleep(0)
                yield chunk
            if self.end == "raise":
                raise _broken()
            if self.end == "stall":
                await asyncio.sleep(10)

        guard = self._resilience
        async for chunk in guard.stream_async(scripted, call=guard.call(per_wait=True)):
            yield chunk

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


def _budget() -> CostBudget:
    return CostBudget(
        session_usd_ceiling=100.0,
        rates=CostRates(usd_per_prompt_token=0.001, usd_per_completion_token=0.002),
        # A reservation of 0.1 USD, so the reserve floor is a charge of its own.
        estimated_completion_tokens=50,
    )


def _text(content: str) -> Message:
    return Message.assistant(content)


def _partial(usage: Usage) -> Message:
    return Message.assistant("", usage=usage)


def _consume(llm: _Scripted) -> tuple:
    """Stream llm through consume_model_stream; the budget, end events and outcome."""
    budget = _budget()
    with cost_budget_scope(budget):
        bus = AgentEventBus()
        ends: List[ModelStreamEndEvent] = []
        bus.subscribe(ModelStreamEndEvent, ends.append)
        outcome: Optional[BaseException] = None
        try:
            asyncio.run(
                consume_model_stream(
                    llm, _MESSAGES, events=bus, source=StreamSource.PLANNER
                )
            )
        except DegradedResponse as exc:
            outcome = exc
        return budget, ends, outcome


def test_a_typed_failure_after_partial_usage_charges_that_usage_once():
    llm = _Scripted([_text("par"), _partial(_PARTIAL), _text("tial")], "raise")
    budget, ends, outcome = _consume(llm)
    assert type(outcome) is DegradedResponse
    assert budget.session_spent_usd == pytest.approx(_PARTIAL_USD)
    assert budget.reserved_usd == 0.0
    assert [e.finish_reason for e in ends] == [StreamFinishReason.DEGRADED]


def test_a_stall_past_the_per_chunk_deadline_after_usage_charges_it():
    llm = _Scripted([_text("par"), _partial(_PARTIAL)], "stall")
    budget, ends, outcome = _consume(llm)
    assert outcome is not None
    assert outcome.kind is DegradedResponse.Kind.TIMEOUT  # type: ignore[attr-defined]
    assert budget.session_spent_usd == pytest.approx(_PARTIAL_USD)
    assert budget.reserved_usd == 0.0
    assert [(e.finish_reason, e.usage) for e in ends] == [
        (StreamFinishReason.DEGRADED, _PARTIAL)
    ]


def test_a_completed_stream_is_charged_its_final_usage_not_a_partial():
    llm = _Scripted(
        [
            _text("par"),
            _partial(_PARTIAL),
            Message.assistant("tial", usage=_FINAL),
        ],
        "complete",
    )
    budget, ends, outcome = _consume(llm)
    assert outcome is None
    assert budget.session_spent_usd == pytest.approx(_FINAL_USD)
    assert budget.reserved_usd == 0.0
    assert [(e.finish_reason, e.usage) for e in ends] == [
        (StreamFinishReason.COMPLETED, _FINAL)
    ]


def test_a_partial_with_no_token_count_settles_at_the_reserve_floor():
    countless = Usage(model="fake")
    llm = _Scripted([_text("par"), _partial(countless)], "raise")
    estimate = _budget().estimate_call_usd(llm, _MESSAGES)
    budget, ends, outcome = _consume(llm)
    assert type(outcome) is DegradedResponse
    assert estimate > 0.0
    assert budget.session_spent_usd == pytest.approx(estimate)
    assert budget.reserved_usd == 0.0
    # The end event carries the usage the floor was charged on, so it reads
    # as charged; None is left to a stream released uncharged.
    assert [(e.finish_reason, e.usage) for e in ends] == [
        (StreamFinishReason.DEGRADED, countless)
    ]


def test_a_failed_stream_that_yielded_no_usage_ends_with_no_usage_on_its_event():
    llm = _Scripted([_text("par")], "raise")
    budget, ends, outcome = _consume(llm)
    assert type(outcome) is DegradedResponse
    assert budget.session_spent_usd == 0.0
    assert budget.reserved_usd == 0.0
    assert [(e.finish_reason, e.usage) for e in ends] == [
        (StreamFinishReason.DEGRADED, None)
    ]


def test_a_cancelled_stream_after_partial_usage_is_released_uncharged():
    llm = _Scripted([_text("par"), _partial(_PARTIAL)], "stall")
    llm._resilience = Resilience(provider="fake", timeout=None, emit=lambda e: None)
    budget = _budget()
    with cost_budget_scope(budget):
        bus = AgentEventBus()
        ends: List[ModelStreamEndEvent] = []
        bus.subscribe(ModelStreamEndEvent, ends.append)

        async def main() -> None:
            task = asyncio.ensure_future(
                consume_model_stream(
                    llm, _MESSAGES, events=bus, source=StreamSource.PLANNER
                )
            )
            await asyncio.sleep(0.1)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task

        asyncio.run(main())
        assert budget.session_spent_usd == 0.0
        assert budget.reserved_usd == 0.0
        assert [e.finish_reason for e in ends] == [StreamFinishReason.CANCELLED]


def test_the_end_event_carries_the_charge_and_the_failure_carries_no_usage():
    llm = _Scripted([_text("par"), _partial(_PARTIAL)], "raise")
    _, ends, outcome = _consume(llm)
    # DegradedResponse.usage is the adapter's billed-refusal record; the
    # charge of a failed stream is recorded on its end event.
    assert outcome.usage is None  # type: ignore[union-attr]
    assert [(e.finish_reason, e.usage) for e in ends] == [
        (StreamFinishReason.DEGRADED, _PARTIAL)
    ]
