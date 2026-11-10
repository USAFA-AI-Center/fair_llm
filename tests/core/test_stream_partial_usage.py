# <NOT_REVIEWED>
# tests/core/test_stream_partial_usage.py
"""A stream that fails after the provider reported usage is charged that usage once.

A streaming adapter yields the usage it has read so far on content-less
chunks; ChatModel.astream charges the last usage it delivered when the stream
ends in a DegradedResponse that carries none, and the ModelInvocationEvent the
stream publishes carries the charge.
"""

import asyncio
from typing import AsyncIterator, List, Optional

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
from fairlib.core.message import DoneReason, Message, Usage
from fairlib.core.model_events import (
    ModelEvent,
    ModelFinished,
    ModelRequest,
    TextDelta,
    UsageDelta,
)
from fairlib.core.model_invocation import stream_charge
from fairlib.core.streaming import consume_model_stream
from tests.fake_adapter import FakeAdapter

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


def _scripted(
    chunks: List[ModelEvent],
    end: str,
    timeout: Optional[float] = 0.2,
    final: Optional[Usage] = None,
) -> ChatModel:
    """Streams the scripted events, then raises, stalls, or ends.

    end is "raise" (a DegradedResponse carrying no usage), "stall" (the
    stream waits past a 0.2 s per-chunk deadline) or "complete".
    """

    async def events(request: ModelRequest) -> AsyncIterator[ModelEvent]:
        for chunk in chunks:
            await asyncio.sleep(0)
            yield chunk
        if end == "raise":
            raise _broken()
        if end == "stall":
            await asyncio.sleep(10)
        yield ModelFinished(Message.assistant(""), final)

    return ChatModel(FakeAdapter(events), timeout=timeout)


def _budget() -> CostBudget:
    return CostBudget(
        session_usd_ceiling=100.0,
        pricing=CostRates(usd_per_prompt_token=0.001, usd_per_completion_token=0.002),
        # A reservation of 0.1 USD, so the reserve floor is a charge of its own.
        estimated_completion_tokens=50,
    )


def _text(content: str) -> TextDelta:
    return TextDelta(content)


def _partial(usage: Usage) -> UsageDelta:
    return UsageDelta(usage)


def _consume(llm: ChatModel) -> tuple:
    """Stream llm through consume_model_stream; the budget, end events, records and outcome."""
    budget = _budget()
    with cost_budget_scope(budget):
        bus = AgentEventBus()
        ends: List[ModelStreamEndEvent] = []
        records: List[ModelInvocationEvent] = []
        bus.subscribe(ModelStreamEndEvent, ends.append)
        bus.subscribe(ModelInvocationEvent, records.append)
        llm.bind_event_bus(bus)
        outcome: Optional[BaseException] = None
        try:
            asyncio.run(
                consume_model_stream(
                    llm, _MESSAGES, events=bus, source=StreamSource.PLANNER
                )
            )
        except DegradedResponse as exc:
            outcome = exc
        return budget, ends, records, outcome


def test_a_typed_failure_after_partial_usage_charges_that_usage_once():
    llm = _scripted([_text("par"), _partial(_PARTIAL), _text("tial")], "raise")
    budget, ends, records, outcome = _consume(llm)
    assert type(outcome) is DegradedResponse
    assert budget.session_spent_usd == pytest.approx(_PARTIAL_USD)
    assert budget.reserved_usd == 0.0
    assert [e.finish_reason for e in ends] == [StreamFinishReason.DEGRADED]


def test_a_stall_past_the_per_chunk_deadline_after_usage_charges_it():
    llm = _scripted([_text("par"), _partial(_PARTIAL)], "stall")
    budget, ends, records, outcome = _consume(llm)
    assert outcome is not None
    assert outcome.kind is DegradedResponse.Kind.TIMEOUT  # type: ignore[attr-defined]
    assert budget.session_spent_usd == pytest.approx(_PARTIAL_USD)
    assert budget.reserved_usd == 0.0
    assert [(e.finish_reason, r.usage) for e, r in zip(ends, records, strict=True)] == [
        (StreamFinishReason.DEGRADED, _PARTIAL)
    ]


def test_a_completed_stream_is_charged_its_final_usage_not_a_partial():
    llm = _scripted(
        [
            _text("par"),
            _partial(_PARTIAL),
            _text("tial"),
        ],
        "complete",
        final=_FINAL,
    )
    budget, ends, records, outcome = _consume(llm)
    assert outcome is None
    assert budget.session_spent_usd == pytest.approx(_FINAL_USD)
    assert budget.reserved_usd == 0.0
    assert [(e.finish_reason, r.usage) for e, r in zip(ends, records, strict=True)] == [
        (StreamFinishReason.COMPLETED, _FINAL)
    ]


def test_a_failed_stream_that_yielded_no_usage_is_charged_its_hold():
    llm = _scripted([_text("par")], "raise")
    budget, ends, records, outcome = _consume(llm)
    assert type(outcome) is DegradedResponse
    assert budget.session_spent_usd == pytest.approx(0.1)
    assert budget.reserved_usd == 0.0
    assert [(e.finish_reason, r.usage) for e, r in zip(ends, records, strict=True)] == [
        (StreamFinishReason.DEGRADED, Usage())
    ]


def test_a_stream_that_failed_before_any_chunk_states_no_usage_on_its_record():
    llm = _scripted([], "raise")
    budget, ends, records, outcome = _consume(llm)
    assert type(outcome) is DegradedResponse
    assert budget.session_spent_usd == 0.0
    assert budget.reserved_usd == 0.0
    assert [(e.finish_reason, r.usage) for e, r in zip(ends, records, strict=True)] == [
        (StreamFinishReason.DEGRADED, None)
    ]


def test_a_cancelled_stream_after_partial_usage_is_charged_it():
    llm = _scripted([_text("par"), _partial(_PARTIAL)], "stall", timeout=None)
    budget = _budget()
    with cost_budget_scope(budget):
        bus = AgentEventBus()
        ends: List[ModelStreamEndEvent] = []
        records: List[ModelInvocationEvent] = []
        bus.subscribe(ModelStreamEndEvent, ends.append)
        bus.subscribe(ModelInvocationEvent, records.append)
        llm.bind_event_bus(bus)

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
        assert budget.session_spent_usd == pytest.approx(_PARTIAL_USD)
        assert budget.reserved_usd == 0.0
        assert [
            (e.finish_reason, r.usage) for e, r in zip(ends, records, strict=True)
        ] == [(StreamFinishReason.CANCELLED, _PARTIAL)]


def test_the_invocation_event_and_the_failure_both_carry_the_charge():
    llm = _scripted([_text("par"), _partial(_PARTIAL)], "raise")
    _, ends, records, outcome = _consume(llm)
    assert outcome.usage == _PARTIAL  # type: ignore[union-attr]
    assert [(e.finish_reason, r.usage) for e, r in zip(ends, records, strict=True)] == [
        (StreamFinishReason.DEGRADED, _PARTIAL)
    ]


@pytest.mark.parametrize(
    ("usage", "budgeted", "charged"),
    [
        (_PARTIAL, True, _PARTIAL),
        (_PARTIAL, False, _PARTIAL),
        (None, True, Usage()),
        (None, False, None),
    ],
    ids=["usage under a budget", "usage alone", "none under a budget", "none alone"],
)
def test_the_charge_of_a_stream_ended_after_a_chunk(
    usage: Optional[Usage], budgeted: bool, charged: Optional[Usage]
) -> None:
    """The last usage seen; with none, a usage with no token count under a budget."""
    assert stream_charge(usage, budgeted=budgeted) == charged
