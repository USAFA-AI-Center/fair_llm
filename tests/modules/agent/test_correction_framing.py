# <NOT_REVIEWED>
"""The correction SimpleAgent commits after a reply it could not use.

The frame is neutral: it carries the planner's PlannerParseError message,
which is the planner's own correction in its own terms, and adds nothing
about any reply format. A reply cut off by the output budget gets a fixed
sentence that names the budget and no format.
"""

from __future__ import annotations

import asyncio

import pytest

from fairlib.conformance.partners import ScriptedAdapter
from fairlib.core.chat_model import ChatModel
from fairlib.core.errors import PlannerParseError
from fairlib.core.message import DoneReason, Message, Provenance, Usage
from fairlib.core.tool_executor import ToolExecutor
from fairlib.core.tool_registry import ToolRegistry
from fairlib.core.types import ReplyFormat
from fairlib.modules.agent.simple_agent import SimpleAgent
from fairlib.modules.memory.base import WorkingMemory
from fairlib.modules.planning.react_planner import ReActPlanner
from tests.fake_adapter import FakeAdapter

_FINAL = (
    '{"thought": "t", "action": {"tool_name": "final_answer", '
    '"tool_input": {"text": "ok"}}}'
)
_TRUNCATED_SENTENCE = (
    "Your previous response was cut off by the output budget before it was "
    "complete. Reply again, more briefly."
)


def _agent(adapter: FakeAdapter, **planner_options) -> SimpleAgent:
    registry = ToolRegistry()
    model = ChatModel(adapter)
    planner = ReActPlanner(model, registry, stream=False, **planner_options)
    return SimpleAgent(
        model,
        planner,
        WorkingMemory(),
        tool_executor=ToolExecutor(registry),
    )


def _parse_error_text(reply: str, **planner_options) -> str:
    planner = ReActPlanner(
        ChatModel(ScriptedAdapter([])), ToolRegistry(), **planner_options
    )
    with pytest.raises(PlannerParseError) as caught:
        planner._parse_response(reply)
    return str(caught.value)


async def _corrections(agent: SimpleAgent) -> list:
    history = await agent.memory.aget_history()
    return [m for m in history if m.provenance is Provenance.CORRECTION]


@pytest.mark.parametrize(
    "options", [{}, {"reply_format": ReplyFormat.KEY_VALUE}], ids=["json", "kv"]
)
def test_the_correction_is_the_planners_error_after_a_neutral_frame(options):
    adapter = FakeAdapter(["no reply format here", _FINAL])
    agent = _agent(adapter, **options)
    assert asyncio.run(agent.arun("hi")) == "ok"

    (correction,) = asyncio.run(_corrections(agent))
    expected = "Your previous response could not be used:\n" + _parse_error_text(
        "no reply format here", **options
    )
    assert correction.role == "user"
    assert correction.text == expected
    assert adapter.requests[1].messages[-1].text.endswith(expected)


def test_the_frame_adds_nothing_after_the_planners_text():
    adapter = FakeAdapter(["no reply format here", _FINAL])
    agent = _agent(adapter)
    asyncio.run(agent.arun("hi"))
    (correction,) = asyncio.run(_corrections(agent))
    assert "Restate" not in correction.text
    assert "formatting instructions" not in correction.text


def test_a_cut_off_reply_is_told_only_about_the_budget():
    cut = Message.assistant(
        '{"thought": "I am',
        usage=Usage(
            prompt_tokens=10, completion_tokens=3, done_reason=DoneReason.LENGTH
        ),
    )
    adapter = FakeAdapter([cut, _FINAL])
    agent = _agent(adapter)
    assert asyncio.run(agent.arun("hi")) == "ok"
    (correction,) = asyncio.run(_corrections(agent))
    assert correction.text == _TRUNCATED_SENTENCE


def test_a_correction_with_no_observation_reaches_the_model_with_no_continuation():
    """The step after a reply that called no tool answers the correction itself."""
    adapter = FakeAdapter(["no reply format here", _FINAL])
    agent = _agent(adapter)
    assert asyncio.run(agent.arun("hi")) == "ok"
    (correction,) = asyncio.run(_corrections(agent))
    second = adapter.requests[1].messages
    assert [m.role for m in second] == ["system", "user"]
    assert second[1].text == "hi\n\n" + correction.text
