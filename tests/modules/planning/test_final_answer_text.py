"""A final answer's text is a string UTF-8 can encode; a lone surrogate is refused typed."""

from __future__ import annotations

import asyncio

import pytest

from fairlib.core.errors import PlannerParseError
from fairlib.modules.action.tools.registry import ToolRegistry
from fairlib.modules.planning.multi_action_planner import MultiActionReActPlanner
from fairlib.modules.planning.react_planner import ReActPlanner
from fairlib.modules.planning.simple_react_planner import SimpleReActPlanner
from tests.modules.planning.scripted_model import ReplyModel, SchemaReplyModel

# The JSON escape of a lone high surrogate, as a model can write it.
_LONE = '{"text": "a \\ud800 b"}'

_REPLIES = {
    "simple_react": "Thought: t\nAction:\ntool_name: final_answer\ntool_input: "
    + _LONE,
    "react": '{"thought": "t", "action": {"tool_name": "final_answer", "tool_input": '
    + _LONE
    + "}}",
    "multi_action": '{"thought": "t", "actions": [{"tool_name": "final_answer", '
    '"tool_input": ' + _LONE + "}]}",
}


def _planner(kind: str, llm: object) -> object:
    if kind == "simple_react":
        return SimpleReActPlanner(llm=llm, tool_registry=ToolRegistry(), stream=False)
    if kind == "react":
        return ReActPlanner(llm=llm, tool_registry=ToolRegistry(), stream=False)
    return MultiActionReActPlanner(
        llm=llm, tool_registry=ToolRegistry(), max_actions_per_turn=4, stream=False
    )


@pytest.mark.parametrize("kind", sorted(_REPLIES))
def test_a_lone_surrogate_final_answer_is_refused_on_the_text_path(kind):
    planner = _planner(kind, ReplyModel(_REPLIES[kind]))
    with pytest.raises(PlannerParseError):
        asyncio.run(planner.aplan([], "go"))


def test_a_lone_surrogate_final_answer_is_refused_on_the_constrained_path():
    model = SchemaReplyModel(_REPLIES["react"])
    planner = _planner("react", model)
    with pytest.raises(PlannerParseError):
        asyncio.run(planner.aplan([], "go"))
    assert "response_schema" in model.calls[0]
