# <NOT_REVIEWED>
"""A plan step whose model call stopped on LENGTH is refused, never dispatched as a tool call."""

from __future__ import annotations

import asyncio
import functools
import json
from typing import Any, AsyncIterator, Iterator, List, Optional

import pytest
from pydantic import BaseModel

from fairlib.conformance.partners import ScriptedAdapter
from fairlib.core.chat_model import ChatModel
from fairlib.core.errors import PlannerParseError
from fairlib.core.event_bus import AgentEventBus
from fairlib.core.events import PlannerParseErrorEvent
from fairlib.core.generation_options import GENERATION_OPTION_NAMES
from fairlib.core.interfaces.llm import AbstractChatModel
from fairlib.core.interfaces.tools import AbstractTool
from fairlib.core.message import DoneReason, FinalAnswer, Message, ToolCallBatch, Usage
from fairlib.core.tool_executor import ToolExecutor
from fairlib.core.tool_registry import ToolRegistry
from fairlib.core.types import (
    ModelCapabilities,
    ModelDescription,
    ReplyFormat,
    SideEffect,
    TextResult,
    ToolOutput,
)
from fairlib.modules.action.tools.builtin_tools.write_file import WriteFileInput
from fairlib.modules.agent.simple_agent import SimpleAgent
from fairlib.modules.memory.base import WorkingMemory
from fairlib.modules.planning.react_planner import ReActPlanner

_CUT = Usage(prompt_tokens=20, completion_tokens=8, done_reason=DoneReason.LENGTH)
_STOP = Usage(prompt_tokens=20, completion_tokens=8, done_reason=DoneReason.STOP)


class _UsageModel(AbstractChatModel):
    """Plays scripted (text, usage) replies in order; streams each in two chunks."""

    def __init__(self, replies: List[tuple[str, Optional[Usage]]]) -> None:
        self.replies = replies
        self.calls = 0

    def _next(self) -> tuple[str, Optional[Usage]]:
        self.calls += 1
        return self.replies[self.calls - 1]

    def invoke(self, messages: List[Message], **kwargs: Any) -> Message:
        text, usage = self._next()
        return Message.assistant(text, usage=usage)

    async def ainvoke(self, messages: List[Message], **kwargs: Any) -> Message:
        return self.invoke(messages)

    def stream(self, messages: List[Message], **kwargs: Any) -> Iterator[Message]:
        yield self.invoke(messages)

    async def astream(
        self, messages: List[Message], **kwargs: Any
    ) -> AsyncIterator[Message]:
        text, usage = self._next()
        half = len(text) // 2
        yield Message.assistant(text[:half])
        yield Message.assistant(text[half:], usage=usage)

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
            adapter="scripted",
            model_name="scripted",
            provider="test",
            adapter_kwargs={},
        )


class _RecordingWriteFile(AbstractTool):
    """A write_file-shaped mutating tool that records what it is given."""

    name = "write_file"
    description = "Writes a file."
    input_schema = WriteFileInput
    output_schema = TextResult
    side_effect = SideEffect.MUTATING

    def __init__(self) -> None:
        self.received: List[BaseModel] = []

    async def acall(self, tool_input: WriteFileInput) -> ToolOutput:
        self.received.append(tool_input)
        return TextResult(result="written")


def _registry() -> tuple[ToolRegistry, _RecordingWriteFile]:
    tool = _RecordingWriteFile()
    registry = ToolRegistry()
    registry.register_tool(tool)
    return registry, tool


_KV_CUT_CALL = (
    "Thought: write it\nAction:\ntool_name: write_file\n"
    "tool_input: path: a.py\ncontent:\n  def f():\n      return com"
)


def _call(kind: str, tool_name: str, tool_input: Any) -> str:
    if kind == "key_value":
        return (
            f"Thought: t\nAction:\ntool_name: {tool_name}\n"
            f"tool_input: {tool_input if isinstance(tool_input, str) else json.dumps(tool_input)}"
        )
    action = {"tool_name": tool_name, "tool_input": tool_input}
    if kind == "json_action_batch":
        return json.dumps({"thought": "t", "actions": [action]})
    return json.dumps({"thought": "t", "action": action})


# The configurations: name -> a ReActPlanner constructor that selects it.
_PLANNERS = {
    "key_value": functools.partial(ReActPlanner, reply_format=ReplyFormat.KEY_VALUE),
    "json_action": ReActPlanner,
    "json_action_batch": functools.partial(ReActPlanner, max_actions_per_turn=16),
}

_WRITE = {"path": "a.py", "content": "def f():\n    return 1\n"}


def _plan(kind: str, text: str, usage: Optional[Usage], stream: bool):
    registry, _ = _registry()
    planner = _PLANNERS[kind](
        llm=_UsageModel([(text, usage)]),
        tool_registry=registry,
        stream=stream,
    )
    return asyncio.run(planner.aplan([], "go"))


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("kind", sorted(_PLANNERS))
def test_a_tool_call_cut_off_on_length_carries_its_usage(kind, stream):
    """The planner parses; the step carries the usage the agent judges it by."""
    step = _plan(kind, _call(kind, "write_file", _WRITE), _CUT, stream)
    assert isinstance(step, ToolCallBatch)
    assert step.usage == _CUT


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("kind", ["key_value"])
def test_a_kv_tool_call_with_cut_content_is_refused_carrying_its_usage(kind, stream):
    with pytest.raises(PlannerParseError) as caught:
        _plan(kind, _KV_CUT_CALL, _CUT, stream)
    assert caught.value.usage is not None
    assert caught.value.usage.done_reason is DoneReason.LENGTH


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("kind", sorted(_PLANNERS))
def test_a_tool_call_cut_off_on_length_is_refused_by_the_agent(kind, stream):
    """The cut call never runs; the refusal is a truncated parse error with its usage."""
    registry, tool = _registry()
    cut = _call(kind, "write_file", _WRITE)
    llm = _UsageModel([(cut, _CUT), (cut, _CUT)])
    bus = AgentEventBus()
    errors: List[PlannerParseErrorEvent] = []
    bus.subscribe(PlannerParseErrorEvent, errors.append)
    agent = SimpleAgent(
        llm=llm,
        planner=_PLANNERS[kind](llm, registry, stream=stream),
        tool_executor=ToolExecutor(registry),
        memory=WorkingMemory(),
        events=bus,
    )

    with pytest.raises(PlannerParseError, match="cut off") as caught:
        asyncio.run(agent.arun("Write a.py."))

    assert caught.value.usage == _CUT
    assert tool.received == []
    assert [e.truncated for e in errors] == [True, True]
    assert all("write_file" in (e.raw_output or "") for e in errors)


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("kind", sorted(_PLANNERS))
def test_a_cut_reply_an_adapter_reports_never_reaches_the_tool(kind, stream):
    """End to end: the adapter's DoneReason.LENGTH, through ChatModel, stops the agent's dispatch."""
    registry, tool = _registry()
    cut = Message.assistant(_call(kind, "write_file", _WRITE), usage=_CUT)
    llm = ChatModel(
        ScriptedAdapter(
            [cut, cut],
            capabilities=ModelCapabilities(
                streaming=True,
                tool_calling=False,
                vision=False,
                max_context_window=None,
                generation_options=frozenset(GENERATION_OPTION_NAMES),
                tool_results=False,
                max_stop_sequences=None,
                guaranteed_concurrent_calls=None,
            ),
        )
    )
    agent = SimpleAgent(
        llm=llm,
        planner=_PLANNERS[kind](llm, registry, stream=stream),
        tool_executor=ToolExecutor(registry),
        memory=WorkingMemory(),
    )

    with pytest.raises(PlannerParseError, match="cut off") as caught:
        asyncio.run(agent.arun("Write a.py."))

    assert caught.value.usage == _CUT
    assert tool.received == []


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("kind", sorted(_PLANNERS))
@pytest.mark.parametrize("usage", [_STOP, None])
def test_a_tool_call_that_stopped_normally_is_a_batch(kind, stream, usage):
    step = _plan(kind, _call(kind, "write_file", _WRITE), usage, stream)
    assert isinstance(step, ToolCallBatch)
    assert step.actions[0].tool_name == "write_file"


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("kind", sorted(_PLANNERS))
def test_a_final_answer_cut_off_on_length_is_still_returned(kind, stream):
    """The planner returns a cut final answer with its usage; the agent judges it."""
    step = _plan(kind, _call(kind, "final_answer", {"text": "forty"}), _CUT, stream)
    assert isinstance(step, FinalAnswer)
    assert step.usage == _CUT


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("kind", ["key_value", "json_action"])
def test_a_simple_agent_never_writes_the_cut_content(kind, stream):
    registry, tool = _registry()
    final = _call(kind, "final_answer", {"text": "done"})
    llm = _UsageModel([(_KV_CUT_CALL, _CUT), (final, _STOP)])
    bus = AgentEventBus()
    errors: List[PlannerParseErrorEvent] = []
    bus.subscribe(PlannerParseErrorEvent, errors.append)
    agent = SimpleAgent(
        llm=llm,
        planner=_PLANNERS[kind](llm, registry, stream=stream),
        tool_executor=ToolExecutor(registry),
        memory=WorkingMemory(),
        events=bus,
    )

    answer = asyncio.run(agent.arun("Write a.py."))

    assert answer == "done"
    assert tool.received == []
    assert llm.calls == 2
    assert len(errors) == 1
    assert errors[0].truncated is True


def test_a_json_tool_call_cut_off_through_a_simple_agent_is_retried():
    registry, tool = _registry()
    llm = _UsageModel(
        [
            (_call("json_action_batch", "write_file", _WRITE), _CUT),
            (_call("json_action_batch", "final_answer", {"text": "done"}), _STOP),
        ]
    )
    agent = SimpleAgent(
        llm=llm,
        planner=ReActPlanner(llm, registry, max_actions_per_turn=16, stream=False),
        tool_executor=ToolExecutor(registry),
        memory=WorkingMemory(),
    )
    assert asyncio.run(agent.arun("Write a.py.")) == "done"
    assert tool.received == []


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("kind", sorted(_PLANNERS))
@pytest.mark.parametrize("tool", ["write_file", "final_answer"])
def test_a_step_carries_the_reply_text_it_was_parsed_from(kind, stream, tool):
    """raw_text is the reply the model returned, whole, on a batch and on a final answer."""
    tool_input = _WRITE if tool == "write_file" else {"text": "forty"}
    reply = _call(kind, tool, tool_input)
    step = _plan(kind, reply, _STOP, stream)
    assert isinstance(step, ToolCallBatch if tool == "write_file" else FinalAnswer)
    assert step.raw_text == reply


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("kind", sorted(_PLANNERS))
def test_the_length_refusal_carries_the_models_own_text(kind, stream):
    """The cut batch's PlannerParseError raw_output is the reply the model wrote, not a rendering."""
    registry, _ = _registry()
    cut = _call(kind, "write_file", _WRITE)
    llm = _UsageModel([(cut, _CUT), (cut, _CUT)])
    bus = AgentEventBus()
    errors: List[PlannerParseErrorEvent] = []
    bus.subscribe(PlannerParseErrorEvent, errors.append)
    agent = SimpleAgent(
        llm=llm,
        planner=_PLANNERS[kind](llm, registry, stream=stream),
        tool_executor=ToolExecutor(registry),
        memory=WorkingMemory(),
        events=bus,
    )

    with pytest.raises(PlannerParseError, match="cut off") as caught:
        asyncio.run(agent.arun("Write a.py."))

    assert caught.value.raw_output == cut
    assert [e.raw_output for e in errors] == [cut, cut]


def test_raw_text_is_left_out_of_equality_and_repr():
    """Two steps that say the same thing are equal whatever text they were read from."""
    plain = FinalAnswer(text="done")
    read = FinalAnswer(text="done", raw_text="Thought: t\nAction: ...")
    assert plain == read
    assert "raw_text" not in repr(read)
    assert read.raw_text == "Thought: t\nAction: ..."
