"""The turn a planner stores in memory carries the usage of the call that produced it."""

import asyncio
import json
from typing import Any, AsyncIterator, Dict, Iterator, List

import pytest

from fairlib.core.event_bus import AgentEventBus
from fairlib.core.events import ModelStreamEndEvent, StreamSource
from fairlib.core.interfaces.llm import AbstractChatModel, ModelDescription
from fairlib.core.message import DoneReason, FinalAnswer, Message, ToolCallBatch, Usage
from fairlib.core.streaming import StreamResult, consume_model_stream
from fairlib.modules.action.tools.registry import ToolRegistry
from fairlib.modules.planning.multi_action_planner import MultiActionReActPlanner
from fairlib.modules.planning.react_planner import ReActPlanner
from fairlib.modules.planning.simple_react_planner import SimpleReActPlanner

_USAGE = Usage(
    prompt_tokens=11,
    completion_tokens=3,
    model="fake",
    done_reason=DoneReason.LENGTH,
    raw_done_reason="length",
)


class _ReplyModel(AbstractChatModel):
    """Returns a fixed reply carrying usage; streams it in two chunks, usage on the last."""

    def __init__(self, text: str, streams: bool = False) -> None:
        self.text = text
        self.streams = streams

    def invoke(self, messages: List[Message], **kwargs: Any) -> Message:
        return Message(role="assistant", content=self.text, usage=_USAGE)

    async def ainvoke(self, messages: List[Message], **kwargs: Any) -> Message:
        return self.invoke(messages)

    def stream(self, messages: List[Message], **kwargs: Any) -> Iterator[Message]:
        yield self.invoke(messages)

    async def astream(
        self, messages: List[Message], **kwargs: Any
    ) -> AsyncIterator[Message]:
        if not self.streams:
            raise NotImplementedError
        half = len(self.text) // 2
        yield Message(role="assistant", content=self.text[:half])
        yield Message(role="assistant", content=self.text[half:], usage=_USAGE)

    def get_model_capabilities(self) -> Dict[str, Any]:
        return {}

    def describe_config(self) -> ModelDescription:
        return ModelDescription(
            adapter="fake", model_name="fake", provider="fake", adapter_kwargs={}
        )


_JSON_FINAL = json.dumps(
    {"thought": "done", "action": {"tool_name": "final_answer", "tool_input": "42"}}
)
_KV_FINAL = "Thought: done\nAction:\ntool_name: final_answer\ntool_input: 42"
_MULTI_FINAL = json.dumps(
    {"thought": "done", "actions": [{"tool_name": "final_answer", "tool_input": "42"}]}
)


@pytest.mark.parametrize(
    "planner_cls, reply",
    [
        (ReActPlanner, _JSON_FINAL),
        (SimpleReActPlanner, _KV_FINAL),
        (MultiActionReActPlanner, _MULTI_FINAL),
    ],
)
def test_aplan_attaches_usage_and_the_stored_turn_carries_it(planner_cls, reply):
    planner = planner_cls(llm=_ReplyModel(reply), tool_registry=ToolRegistry())
    step = asyncio.run(planner.aplan([], "question"))
    assert isinstance(step, FinalAnswer)
    assert step.usage == _USAGE
    stored = planner.format_turn_for_memory(step)
    assert stored.role == "assistant"
    assert stored.usage == _USAGE
    # The round trip through the session shape keeps the record.
    assert Message.from_dict(stored.to_dict()).usage == _USAGE


def test_a_framework_built_step_stores_no_usage():
    planner = ReActPlanner(llm=_ReplyModel(_JSON_FINAL), tool_registry=ToolRegistry())
    assert planner.format_turn_for_memory(FinalAnswer(text="x")).usage is None


def test_the_streaming_branch_carries_usage_from_the_final_chunk():
    planner = ReActPlanner(
        llm=_ReplyModel(_JSON_FINAL, streams=True), tool_registry=ToolRegistry()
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
            _ReplyModel("hello world", streams=True),
            [Message(role="user", content="hi")],
            events=bus,
            source=StreamSource.PLANNER,
        )
    )
    assert result == StreamResult("hello world", _USAGE)
    assert len(ends) == 1
    assert ends[0].usage == _USAGE


def test_a_simulated_stream_carries_the_replayed_reply_usage():
    bus = AgentEventBus()
    ends = []
    bus.subscribe(ModelStreamEndEvent, ends.append)
    result = asyncio.run(
        consume_model_stream(
            _ReplyModel("hello"),
            [Message(role="user", content="hi")],
            events=bus,
            source=StreamSource.PLANNER,
        )
    )
    assert result.usage == _USAGE
    assert ends[0].simulated is True
    assert ends[0].usage == _USAGE


def test_tool_call_batch_carries_usage_too():
    from fairlib.core.message import Action, Thought

    batch = ToolCallBatch(
        thought=Thought(text="t"),
        actions=(Action(tool_name="x", tool_input="y"),),
        usage=_USAGE,
    )
    assert batch.usage == _USAGE
