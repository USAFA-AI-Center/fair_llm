# <NOT_REVIEWED>
# tests/conformance/test_planner_partners.py
"""The minimal planner partners: what each plans from a scripted reply, and what it renders."""

from __future__ import annotations

import asyncio
import dataclasses
from typing import Any, List, Sequence, Union

import pytest

from fairlib.conformance.partners import (
    MinimalNativePlanner,
    MinimalPlanner,
    MinimalStreamFilter,
    MinimalTool,
    ScriptedAdapter,
)
from fairlib.core.chat_model import ChatModel
from fairlib.core.errors import ConfigurationError, PlannerParseError
from fairlib.core.interfaces.planner import AbstractPlanner
from fairlib.core.message import (
    Action,
    DoneReason,
    FinalAnswer,
    Message,
    Provenance,
    TextBlock,
    ThinkingBlock,
    Thought,
    ToolCallBatch,
    ToolCallBlock,
    Usage,
    observation_text,
    tool_turn_violation,
)
from fairlib.core.model_events import ModelRequest, PreparedRequest
from fairlib.core.tool_registry import ToolRegistry
from fairlib.core.types import ModelNeeds

_USAGE = Usage(prompt_tokens=5, completion_tokens=3, done_reason=DoneReason.STOP)


class _Recording(ScriptedAdapter):
    """A ScriptedAdapter that keeps every request it was asked to prepare."""

    def __init__(self, steps: Sequence[Union[str, Message]], *, native: bool) -> None:
        capabilities = ScriptedAdapter([]).get_model_capabilities()
        if native:
            capabilities = dataclasses.replace(
                capabilities, tool_calling=True, tool_results=True
            )
        super().__init__(steps, capabilities=capabilities)
        self.requests: List[ModelRequest] = []

    def prepare(self, request: ModelRequest, *, stream: bool) -> PreparedRequest:
        self.requests.append(request)
        return super().prepare(request, stream=stream)


def _planner(kind: Any, *steps: Union[str, Message]) -> tuple:
    adapter = _Recording(steps, native=kind is MinimalNativePlanner)
    registry = ToolRegistry()
    registry.register_tool(MinimalTool())
    return kind(ChatModel(adapter), registry), adapter


def _plan(planner: AbstractPlanner, messages: Sequence[Message]) -> Any:
    request = messages[-1] if messages and messages[-1].role == "user" else None
    return asyncio.run(planner.aplan(messages, request, step=1, generation_options={}))


def _batch(*names: str) -> ToolCallBatch:
    return ToolCallBatch(
        Thought(""),
        tuple(
            Action(name, {"input": "hi"}, call_id=f"c{index}")
            for index, name in enumerate(names)
        ),
    )


@pytest.mark.parametrize("kind", [MinimalPlanner, MinimalNativePlanner])
def test_a_partner_gives_the_objects_it_was_built_with(kind: Any) -> None:
    llm, registry = ChatModel(ScriptedAdapter([])), ToolRegistry()
    planner = kind(llm, registry)
    assert planner.llm is llm
    assert planner.tool_registry is registry


def test_the_text_partner_reads_an_answer_and_carries_its_usage_and_reply() -> None:
    reply = Message.assistant("ANSWER\nforty-two", usage=_USAGE)
    planner, adapter = _planner(MinimalPlanner, reply)
    step = _plan(planner, [Message.user("what is it?")])
    assert step == FinalAnswer("forty-two", usage=_USAGE)
    assert step.raw_text == "ANSWER\nforty-two"
    system = adapter.requests[0].messages[0]
    assert system.role == "system"
    assert "minimal_echo" in system.text and "ANSWER" in system.text


def test_the_text_partner_round_trips_the_call_it_renders() -> None:
    renderer, _ = _planner(MinimalPlanner)
    turn = renderer.render_step(_batch("minimal_echo"))
    planner, _ = _planner(MinimalPlanner, turn.text)
    step = _plan(planner, [Message.user("echo hi")])
    assert [(a.tool_name, a.tool_input) for a in step.actions] == [
        ("minimal_echo", {"input": "hi"})
    ]
    assert planner.max_actions_per_turn == 1


def test_the_text_partner_joins_adjacent_user_turns() -> None:
    planner, adapter = _planner(MinimalPlanner, "ANSWER\ndone")
    observed = Message.user("the result", provenance=Provenance.OBSERVATION)
    _plan(planner, [Message.user("the question"), observed])
    sent = adapter.requests[0].messages
    assert [message.role for message in sent] == ["system", "user"]
    assert sent[1].text == "the question\n\nthe result"


@pytest.mark.parametrize(
    "reply",
    [
        "nonsense",
        "CALL\nnot json",
        'CALL\n{"tool": 7, "input": {}}',
        'CALL\n{"tool": "x"}',
    ],
)
def test_the_text_partner_refuses_a_reply_in_neither_form(reply: str) -> None:
    planner, _ = _planner(MinimalPlanner, Message.assistant(reply, usage=_USAGE))
    with pytest.raises(PlannerParseError, match="ANSWER on the first line") as caught:
        _plan(planner, [Message.user("go")])
    assert caught.value.raw_output == reply
    assert caught.value.usage == _USAGE


def test_the_text_partner_writes_one_call_per_turn() -> None:
    planner, _ = _planner(MinimalPlanner)
    with pytest.raises(ConfigurationError, match="one call per turn"):
        planner.render_step(_batch("minimal_echo", "minimal_echo"))


def test_the_text_partner_renders_an_observation_block_in_a_user_turn() -> None:
    planner, _ = _planner(MinimalPlanner)
    rendered = planner.render_observation("minimal_echo", "hi", "c0")
    assert rendered == Message.user(observation_text("minimal_echo", "hi"))


def test_the_text_partner_streams_the_answer_it_reads() -> None:
    planner, _ = _planner(MinimalPlanner, "ANSWER\nline one\nline two\n")
    answer = _plan(planner, [Message.user("go")])
    first, second = planner.stream_filter(), planner.stream_filter()
    assert first is not second
    assert isinstance(first, MinimalStreamFilter)
    streamed = [first.feed(char) for char in "ANSWER\nline one\nline two\n"]
    assert "".join(streamed) + first.finish() == answer.text


def test_the_native_partner_offers_the_tools_and_reads_their_calls() -> None:
    call = ToolCallBlock("prov-1", "minimal_echo", {"input": "hi"})
    reply = Message("assistant", (call,), usage=_USAGE)
    planner, adapter = _planner(MinimalNativePlanner, reply)
    step = _plan(planner, [Message.user("echo hi")])
    assert step.actions == (
        Action("minimal_echo", {"input": "hi"}, provider_call_id="prov-1"),
    )
    assert step.usage == _USAGE
    assert [tool.name for tool in adapter.requests[0].tools] == ["minimal_echo"]
    assert planner.model_needs == ModelNeeds(tool_calling=True, tool_results=True)


def test_the_native_partner_reads_a_plain_reply_as_the_answer() -> None:
    planner, _ = _planner(MinimalNativePlanner, "forty-two")
    assert _plan(planner, [Message.user("what is it?")]).text == "forty-two"
    assert planner.stream_filter() is None


def test_the_native_partner_renders_a_turn_its_results_answer() -> None:
    planner, _ = _planner(MinimalNativePlanner)
    batch = ToolCallBatch(
        Thought(""),
        (
            Action("minimal_echo", {"input": "a"}, call_id="c0", provider_call_id="p0"),
            Action("minimal_echo", {"input": "b"}, call_id="c1"),
        ),
    )
    turn = planner.render_step(batch)
    assert [block.id for block in turn.content] == ["p0", "c1"]
    results = [
        planner.render_observation("minimal_echo", "a", "p0"),
        planner.render_observation("minimal_echo", "b", "c1"),
    ]
    assert [message.role for message in results] == ["tool", "tool"]
    assert tool_turn_violation([turn, *results]) is None


def test_the_native_partner_keeps_a_replys_thinking_and_renders_it_first() -> None:
    thinking = ThinkingBlock("check the tool", token="sig-1")
    call = ToolCallBlock("prov-1", "minimal_echo", {"input": "hi"})
    reply = Message("assistant", (thinking, call), usage=_USAGE)
    planner, _ = _planner(
        MinimalNativePlanner, reply, Message("assistant", (thinking, TextBlock("done")))
    )
    step = _plan(planner, [Message.user("echo hi")])
    assert step.thinking == (thinking,)
    assert planner.render_step(step).content == (thinking, call)
    answer = _plan(planner, [Message.user("and now?")])
    assert answer.thinking == (thinking,)
    assert planner.render_step(answer).content == (thinking, TextBlock("done"))


def test_the_native_partner_renders_a_step_with_no_thinking_as_its_calls_alone() -> (
    None
):
    planner, _ = _planner(MinimalNativePlanner, "forty-two")
    answer = _plan(planner, [Message.user("what is it?")])
    assert answer.thinking == ()
    assert planner.render_step(answer).content == (TextBlock("forty-two"),)
