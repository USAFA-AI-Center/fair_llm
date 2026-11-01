# <NOT_REVIEWED>
"""The turn a planner stores in memory carries the usage of the call that produced it."""

import asyncio
import dataclasses
import json
from typing import Any, AsyncGenerator, List, Optional

import pytest

from fairlib.core import streaming
from fairlib.core.budget import cost_budget_scope, current_cost_budget
from fairlib.core.chat_model import ChatModel
from fairlib.core.errors import DegradedResponse
from fairlib.core.event_bus import AgentEventBus
from fairlib.core.events import ModelStreamEndEvent, StreamSource
from fairlib.core.message import DoneReason, FinalAnswer, Message, ToolCallBatch, Usage
from fairlib.core.model_events import ModelFinished, ModelRequest, TextDelta
from fairlib.core.model_invocation import StreamBudgetHold
from fairlib.core.streaming import StreamResult, consume_model_stream
from fairlib.core.tool_registry import ToolRegistry
from fairlib.core.types import ReplyFormat
from fairlib.modules.planning.react_planner import ReActPlanner
from tests.fake_adapter import FakeAdapter, fake_capabilities

_USAGE = Usage(
    prompt_tokens=11,
    completion_tokens=3,
    model="fake",
    done_reason=DoneReason.LENGTH,
    raw_done_reason="length",
)


def _model_with_usage(text: str) -> ChatModel:
    """Every reply carries _USAGE, the usage these tests check is stored."""
    return ChatModel(
        FakeAdapter(
            Message.assistant(text, usage=_USAGE),
            capabilities=fake_capabilities(streaming=False),
        )
    )


_JSON_FINAL = json.dumps(
    {
        "thought": "done",
        "action": {"tool_name": "final_answer", "tool_input": {"text": "42"}},
    }
)
_KV_FINAL = (
    'Thought: done\nAction:\ntool_name: final_answer\ntool_input: {"text": "42"}'
)
_MULTI_FINAL = json.dumps(
    {
        "thought": "done",
        "actions": [{"tool_name": "final_answer", "tool_input": {"text": "42"}}],
    }
)


@pytest.mark.parametrize(
    "settings, reply",
    [
        ({}, _JSON_FINAL),
        ({"reply_format": ReplyFormat.KEY_VALUE}, _KV_FINAL),
        ({"max_actions_per_turn": 16}, _MULTI_FINAL),
    ],
    ids=["json_action", "key_value", "json_action_batch"],
)
def test_aplan_attaches_usage_and_the_stored_turn_carries_it(settings, reply):
    planner = ReActPlanner(
        llm=_model_with_usage(reply), tool_registry=ToolRegistry(), **settings
    )
    step = asyncio.run(planner.aplan([], "question"))
    assert isinstance(step, FinalAnswer)
    assert step.usage == _USAGE
    stored = planner.format_turn_for_memory(step)
    assert stored.role == "assistant"
    assert stored.usage == _USAGE
    # The round trip through the session shape keeps the record.
    assert Message.from_dict(stored.to_dict()).usage == _USAGE


def test_a_framework_built_step_stores_no_usage():
    planner = ReActPlanner(
        llm=_model_with_usage(_JSON_FINAL), tool_registry=ToolRegistry()
    )
    assert planner.format_turn_for_memory(FinalAnswer(text="x")).usage is None


def test_the_streaming_branch_carries_usage_from_the_final_chunk():
    planner = ReActPlanner(
        llm=_model_with_usage(_JSON_FINAL), tool_registry=ToolRegistry()
    )
    planner._stream = True
    step = asyncio.run(planner.aplan([], "question"))
    assert step.usage == _USAGE


def test_consume_model_stream_returns_text_and_usage_and_ends_with_usage():
    bus = AgentEventBus()
    ends = []
    bus.subscribe(ModelStreamEndEvent, ends.append)
    result = asyncio.run(
        consume_model_stream(
            _model_with_usage("hello world"),
            [Message.user("hi")],
            events=bus,
            source=StreamSource.PLANNER,
        )
    )
    assert result == StreamResult("hello world", _USAGE)
    assert len(ends) == 1
    assert ends[0].usage == _USAGE


def test_consume_model_stream_settles_bound_cost_budget():
    """Native stream path must reserve then consume into a bound CostBudget."""
    from fairlib.core.budget import CostBudget, CostRates

    budget = CostBudget(
        session_usd_ceiling=10.0,
        rates=CostRates(usd_per_prompt_token=0.01, usd_per_completion_token=0.01),
        estimated_completion_tokens=0,
    )
    llm = _model_with_usage("hello world")
    with cost_budget_scope(budget):
        result = asyncio.run(
            consume_model_stream(
                llm,
                [Message.user("hi")],
                events=None,
                source=StreamSource.PLANNER,
            )
        )
        assert result.text == "hello world"
        assert result.usage == _USAGE
        # 11 prompt + 3 completion at 0.01 each = 0.14; reserved hold must be cleared.
        assert budget.session_spent_usd == pytest.approx(0.14)
        assert budget.reserved_usd == pytest.approx(0.0)


def test_tool_call_batch_carries_usage_too():
    from fairlib.core.message import Action, Thought

    batch = ToolCallBatch(
        thought=Thought(text="t"),
        actions=(Action(tool_name="x", tool_input="y"),),
        usage=_USAGE,
    )
    assert batch.usage == _USAGE


class _RaisingUsage(Message):
    """A reply whose usage attribute raises on every read."""

    @property
    def usage(self) -> Usage:
        raise ValueError("hostile usage read")

    @usage.setter
    def usage(self, value: object) -> None:
        pass


def test_the_stored_turn_never_carries_a_usage_the_reply_cannot_vouch_for():
    reply = Message.assistant(_JSON_FINAL, usage="not-a-usage")
    planner = ReActPlanner(
        llm=ChatModel(
            FakeAdapter(reply, capabilities=fake_capabilities(streaming=False))
        ),
        tool_registry=ToolRegistry(),
    )
    step = asyncio.run(planner.aplan([], "question"))
    assert isinstance(step, FinalAnswer)
    assert step.usage is None
    stored = planner.format_turn_for_memory(step)
    assert stored.usage is None
    assert Message.from_dict(stored.to_dict()).usage is None


def test_a_reply_whose_usage_read_raises_is_a_typed_failure():
    planner = ReActPlanner(
        llm=ChatModel(
            FakeAdapter(
                _RaisingUsage.assistant(_JSON_FINAL),
                capabilities=fake_capabilities(streaming=False),
            )
        ),
        tool_registry=ToolRegistry(),
    )
    with pytest.raises(DegradedResponse):
        asyncio.run(planner.aplan([], "question"))


def test_a_stream_chunk_with_a_usage_it_cannot_vouch_for_keeps_the_text_only():
    bus = AgentEventBus()
    ends = []
    bus.subscribe(ModelStreamEndEvent, ends.append)
    model = ChatModel(
        FakeAdapter(
            Message.assistant("hello", usage="not-a-usage"),
            capabilities=fake_capabilities(streaming=False),
        )
    )
    result = asyncio.run(
        consume_model_stream(
            model,
            [Message.user("hi")],
            events=bus,
            source=StreamSource.PLANNER,
        )
    )
    assert result == StreamResult("hello", None)
    assert ends[0].usage is None


def _one_shot_stream_model(
    text: str, calls: int = 1, spend: Optional[float] = None
) -> ChatModel:
    """Builds its stream on its own one-shot calls, as an adapter that delegates does.

    spend, when set, lands on the budget in force after the stream reserved and before
    the one-shot call accounts for itself, the window a concurrent caller on a shared
    budget occupies.
    """
    inner = _model_with_usage(text)

    async def answer(request: ModelRequest) -> AsyncGenerator[object, None]:
        reply = None
        for _ in range(calls):
            if spend is not None:
                budget = current_cost_budget()
                if budget is not None:
                    budget.settle_usd(spend)
            reply = await inner.ainvoke(list(request.messages))
            yield TextDelta(reply.text)
        yield ModelFinished(Message.assistant("", usage=reply.usage))

    return ChatModel(FakeAdapter(answer))


def _delegating_stream_model(inner: ChatModel, inner_budget: Any) -> ChatModel:
    """Streams by delegating to another model, charged to a budget of its own."""

    async def answer(request: ModelRequest) -> Message:
        with cost_budget_scope(inner_budget):
            return await inner.ainvoke(list(request.messages))

    return ChatModel(FakeAdapter(answer))


def _stream_budget(ceiling: float = 10.0):
    from fairlib.core.budget import CostBudget, CostRates

    return CostBudget(
        session_usd_ceiling=ceiling,
        rates=CostRates(usd_per_prompt_token=0.01, usd_per_completion_token=0.01),
        estimated_completion_tokens=0,
    )


def _consume(llm: ChatModel) -> StreamResult:
    return asyncio.run(
        consume_model_stream(
            llm,
            [Message.user("hi")],
            events=None,
            source=StreamSource.PLANNER,
        )
    )


def test_a_stream_built_on_its_own_one_shot_call_is_charged_once():
    budget = _stream_budget()
    llm = _one_shot_stream_model("hello world")
    with cost_budget_scope(budget):
        result = _consume(llm)
        assert result == StreamResult("hello world", _USAGE)
        # 11 prompt + 3 completion at 0.01 each, charged by the one-shot call alone.
        assert budget.session_spent_usd == pytest.approx(0.14)
        assert budget.reserved_usd == pytest.approx(0.0)


def test_a_stream_of_several_one_shot_calls_is_charged_once_per_call():
    budget = _stream_budget()
    llm = _one_shot_stream_model("ab", calls=2)
    with cost_budget_scope(budget):
        assert _consume(llm).text == "abab"
        assert budget.session_spent_usd == pytest.approx(0.28)
        assert budget.reserved_usd == pytest.approx(0.0)


def test_an_invocation_on_another_budget_leaves_the_stream_hold_to_the_stream():
    outer_budget = _stream_budget()
    inner_budget = _stream_budget()
    outer = _delegating_stream_model(_model_with_usage("hello"), inner_budget)
    with cost_budget_scope(outer_budget):
        assert _consume(outer).usage == _USAGE
    assert outer_budget.session_spent_usd == pytest.approx(0.14)
    assert inner_budget.session_spent_usd == pytest.approx(0.14)
    assert outer_budget.reserved_usd == pytest.approx(0.0)
    assert inner_budget.reserved_usd == pytest.approx(0.0)


def test_a_claimed_stream_never_holds_two_reservations_for_one_call():
    messages = [Message.user("word " * 80)]
    llm = _one_shot_stream_model("hello")
    one_reservation = _stream_budget().estimate_call_usd(llm, messages)
    assert one_reservation > 0.0
    # Room for one reservation but not two: the call adopts the stream's
    # reservation, so a second one is never held for the same request.
    budget = _stream_budget(ceiling=one_reservation * 1.5)
    with cost_budget_scope(budget):
        result = asyncio.run(
            consume_model_stream(
                llm, messages, events=None, source=StreamSource.PLANNER
            )
        )
        assert result.text == "hello"
        assert budget.reserved_usd == pytest.approx(0.0)


_SIDE_USAGE = dataclasses.replace(_USAGE, prompt_tokens=1, completion_tokens=0)


def _side_request_stream_model(text: str) -> ChatModel:
    """Makes a side request of its own, then streams the real reply natively."""
    side = ChatModel(FakeAdapter(Message.assistant("", usage=_SIDE_USAGE)))

    async def answer(request: ModelRequest) -> Message:
        await side.ainvoke([Message.user("side")])
        return Message.assistant(text, usage=_USAGE)

    return ChatModel(FakeAdapter(answer))


def test_an_invocation_for_a_side_request_leaves_the_streamed_call_charged():
    budget = _stream_budget()
    llm = _side_request_stream_model("hello world")
    with cost_budget_scope(budget):
        assert _consume(llm) == StreamResult("hello world", _USAGE)
        # 0.14 for the streamed call plus 0.01 for the side request.
        assert budget.session_spent_usd == pytest.approx(0.15)
        assert budget.reserved_usd == pytest.approx(0.0)


def _zero_priced_budget(ceiling: float):
    """Prices a short prompt at zero while the ceiling is real."""
    from fairlib.core.budget import CostBudget, CostRates

    return CostBudget(
        session_usd_ceiling=ceiling,
        rates=CostRates(usd_per_prompt_token=0.001, usd_per_completion_token=0.0),
        estimated_completion_tokens=0,
    )


def test_a_zero_priced_stream_reservation_is_adopted_like_any_other():
    budget = _zero_priced_budget(ceiling=2.0)
    llm = _one_shot_stream_model("hello", spend=5.0)
    with cost_budget_scope(budget):
        messages = [Message.user("hi")]
        assert budget.estimate_call_usd(llm, messages) == pytest.approx(0.0)
        # The stream gated this request at its own reserve. What the estimate
        # priced at does not decide who owns the reservation, so the call
        # inside the stream adopts it and runs, exactly as it would have with a
        # non-zero estimate.
        result = asyncio.run(
            consume_model_stream(
                llm, messages, events=None, source=StreamSource.PLANNER
            )
        )
        assert result.text == "hello"
        assert budget.reserved_usd == pytest.approx(0.0)


class _ClaimInTheWindowHold(StreamBudgetHold):
    """Claims the hold for an invocation as the stream reaches its take.

    A call running in another thread can claim between the stream reading
    who owns the reservation and the stream taking it, so the claim lands
    in that window here and settles the call the way a real invocation
    inside the stream does.
    """

    built: List["_ClaimInTheWindowHold"] = []

    def __init__(self, budget: Any, amount: float, digest: str) -> None:
        super().__init__(budget, amount, digest)
        self._claimant_budget = budget
        self._claimant_digest = digest
        _ClaimInTheWindowHold.built.append(self)

    def take(self) -> float:
        adopted = self.claim(self._claimant_budget, self._claimant_digest)
        if adopted is not None and self._claimant_budget is not None:
            self._claimant_budget.consume_reservation(adopted, _USAGE)
        return super().take()


def test_a_claim_landing_as_the_stream_takes_its_hold_charges_the_call_once(
    monkeypatch,
):
    budget = _stream_budget()
    llm = _model_with_usage("hello world")
    with cost_budget_scope(budget):
        monkeypatch.setattr(streaming, "StreamBudgetHold", _ClaimInTheWindowHold)
        _ClaimInTheWindowHold.built.clear()
        assert _consume(llm) == StreamResult("hello world", _USAGE)
        # The stream built the claiming hold, so the charge below is the
        # outcome of a claim landing in the window and not of a test that
        # quietly stopped reaching the construction site.
        assert _ClaimInTheWindowHold.built
        # The claimant settled the call, so the stream settles nothing further:
        # one provider call, one charge, whenever the claim lands.
        assert budget.session_spent_usd == pytest.approx(0.14)
        assert budget.reserved_usd == pytest.approx(0.0)
