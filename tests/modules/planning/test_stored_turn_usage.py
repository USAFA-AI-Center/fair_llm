# tests/modules/planning/test_stored_turn_usage.py
"""The turn a planner stores in memory carries the usage of the call that produced it."""

import asyncio
import dataclasses
import json
from typing import Any

import pytest

from fairlib.core.budget import cost_budget_scope
from fairlib.core.chat_model import ChatModel
from fairlib.core.errors import DegradedResponse
from fairlib.core.event_bus import AgentEventBus
from fairlib.core.events import ModelInvocationEvent, ModelStreamEndEvent, StreamSource
from fairlib.core.message import (
    DoneReason,
    FinalAnswer,
    Message,
    ThinkingBlock,
    ToolCallBatch,
    Usage,
)
from fairlib.core.model_events import ModelRequest
from fairlib.core.streaming import StreamResult, consume_model_stream
from fairlib.core.tool_registry import ToolRegistry
from fairlib.modules.planning.react_planner import ReActPlanner, ReplyFormat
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
    step = asyncio.run(
        planner.aplan(
            [Message.user("question")],
            Message.user("question"),
            step=0,
            generation_options={},
        )
    )
    assert isinstance(step, FinalAnswer)
    assert step.usage == _USAGE
    stored = planner.render_step(step)
    assert stored.role == "assistant"
    assert stored.usage == _USAGE
    # The round trip through the session shape keeps the record.
    assert Message.from_dict(stored.to_dict()).usage == _USAGE


def test_a_framework_built_step_stores_no_usage():
    planner = ReActPlanner(
        llm=_model_with_usage(_JSON_FINAL), tool_registry=ToolRegistry()
    )
    assert planner.render_step(FinalAnswer(text="x")).usage is None


def test_a_text_planner_reads_no_thinking_and_sends_none_back():
    """ReActPlanner's steps hold no thinking, and a step holding some renders without it."""
    planner = ReActPlanner(
        llm=_model_with_usage(_JSON_FINAL), tool_registry=ToolRegistry()
    )
    step = asyncio.run(
        planner.aplan([Message.user("q")], None, step=0, generation_options={})
    )
    assert step.thinking == ()
    thought = FinalAnswer(text="x", thinking=(ThinkingBlock("why", token="t"),))
    assert planner.render_step(thought) == planner.render_step(FinalAnswer(text="x"))


def test_the_streaming_branch_carries_usage_from_the_final_chunk():
    planner = ReActPlanner(
        llm=_model_with_usage(_JSON_FINAL), tool_registry=ToolRegistry()
    )
    planner._stream = True
    step = asyncio.run(
        planner.aplan(
            [Message.user("question")],
            Message.user("question"),
            step=0,
            generation_options={},
        )
    )
    assert step.usage == _USAGE


def test_consume_model_stream_returns_text_and_usage_and_records_the_usage():
    bus = AgentEventBus()
    ends = []
    records = []
    bus.subscribe(ModelStreamEndEvent, ends.append)
    bus.subscribe(ModelInvocationEvent, records.append)
    model = _model_with_usage("hello world")
    model.bind_event_bus(bus)
    result = asyncio.run(
        consume_model_stream(
            model,
            [Message.user("hi")],
            events=bus,
            source=StreamSource.PLANNER,
        )
    )
    assert result == StreamResult("hello world", _USAGE)
    assert len(ends) == 1
    assert [record.usage for record in records] == [_USAGE]


def test_consume_model_stream_settles_bound_cost_budget():
    """Native stream path must reserve then consume into a bound CostBudget."""
    from fairlib.core.budget import CostBudget, CostRates

    budget = CostBudget(
        session_usd_ceiling=10.0,
        pricing=CostRates(usd_per_prompt_token=0.01, usd_per_completion_token=0.01),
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
    def usage(self, value: object) -> None:  # pyright: ignore[reportIncompatibleVariableOverride]
        pass


def test_the_stored_turn_never_carries_a_usage_the_reply_cannot_vouch_for():
    reply = Message.assistant(_JSON_FINAL, usage="not-a-usage")  # pyright: ignore[reportArgumentType]
    planner = ReActPlanner(
        llm=ChatModel(
            FakeAdapter(reply, capabilities=fake_capabilities(streaming=False))
        ),
        tool_registry=ToolRegistry(),
    )
    step = asyncio.run(
        planner.aplan(
            [Message.user("question")],
            Message.user("question"),
            step=0,
            generation_options={},
        )
    )
    assert isinstance(step, FinalAnswer)
    assert step.usage is None
    stored = planner.render_step(step)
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
        asyncio.run(
            planner.aplan(
                [Message.user("question")],
                Message.user("question"),
                step=0,
                generation_options={},
            )
        )


def test_a_stream_chunk_with_a_usage_it_cannot_vouch_for_keeps_the_text_only():
    bus = AgentEventBus()
    records = []
    bus.subscribe(ModelInvocationEvent, records.append)
    model = ChatModel(
        FakeAdapter(
            Message.assistant("hello", usage="not-a-usage"),  # pyright: ignore[reportArgumentType]
            capabilities=fake_capabilities(streaming=False),
        )
    )
    model.bind_event_bus(bus)
    result = asyncio.run(
        consume_model_stream(
            model,
            [Message.user("hi")],
            events=bus,
            source=StreamSource.PLANNER,
        )
    )
    assert result == StreamResult("hello", None)
    assert [record.usage for record in records] == [None]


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
        pricing=CostRates(usd_per_prompt_token=0.01, usd_per_completion_token=0.01),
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


def test_a_call_inside_a_stream_on_another_budget_charges_that_budget_alone():
    outer_budget = _stream_budget()
    inner_budget = _stream_budget()
    outer = _delegating_stream_model(_model_with_usage("hello"), inner_budget)
    with cost_budget_scope(outer_budget):
        assert _consume(outer).usage == _USAGE
    assert outer_budget.session_spent_usd == pytest.approx(0.14)
    assert inner_budget.session_spent_usd == pytest.approx(0.14)
    assert outer_budget.reserved_usd == pytest.approx(0.0)
    assert inner_budget.reserved_usd == pytest.approx(0.0)


def test_an_adapter_driving_its_own_model_under_one_budget_is_two_calls_and_two_charges():
    budget = _stream_budget()
    reserves: list[float] = []
    charges: list[float] = []
    real_reserve = budget.reserve_before_model
    real_consume = budget.consume_reservation

    async def reserve(*args: Any, **kwargs: Any) -> float:
        reserves.append(await real_reserve(*args, **kwargs))
        return reserves[-1]

    async def consume(reserved_usd: float, usage: Any) -> None:
        charges.append(reserved_usd)
        await real_consume(reserved_usd, usage)

    budget.reserve_before_model = reserve  # type: ignore[method-assign]
    budget.consume_reservation = consume  # type: ignore[method-assign]
    outer = _delegating_stream_model(_model_with_usage("hello"), None)
    with cost_budget_scope(budget):
        assert _consume(outer).usage == _USAGE
    assert len(reserves) == 2
    assert len(charges) == 2
    assert budget.session_spent_usd == pytest.approx(0.28)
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
