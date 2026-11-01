# <NOT_REVIEWED>
"""The continuation prompt never asserts how the last step went.

ReActPlanner synthesizes a user turn when the loop continues with no user
input (ReActPlanner._continuation_prompt), so a request never ends on an
observation. Each observation states its own outcome (a rejection, a tool
error and a veto each say what they mean), so the prompt states none: it
only steers the next move, comparing the request with the observations,
fixing what they show is wrong, and answering when they show everything
the request asks for.
"""

from __future__ import annotations

import pytest

from fairlib.conformance.partners import ScriptedAdapter
from fairlib.core.chat_model import ChatModel
from fairlib.core.errors import ToolInvocationError
from fairlib.core.interfaces.planner import AbstractPlanner
from fairlib.core.message import Message
from fairlib.core.tool_registry import ToolRegistry
from fairlib.modules.planning.react_planner import ReActPlanner

REQUEST = Message.user("Fix the failing check and confirm it passes.")
CALL = Message.assistant(
    "Thought: run it\nAction:\ntool_name: shell\ntool_input: run the check"
)


def _observation(text: str) -> Message:
    return AbstractPlanner.format_observation_for_memory(
        ReActPlanner(llm=ChatModel(ScriptedAdapter([])), tool_registry=ToolRegistry()),
        "shell",
        text,
    )


SUCCESS = _observation("All checks passed.")
FAILURE = _observation(
    ToolInvocationError("exit status 1", tool_name="shell").render_observation()
)

HISTORIES = {
    "success": [REQUEST, CALL, SUCCESS],
    "failure": [REQUEST, CALL, FAILURE],
    "mixed": [REQUEST, CALL, SUCCESS, FAILURE],
}


def _continuation(history: list[Message]) -> str:
    planner = ReActPlanner(
        llm=ChatModel(ScriptedAdapter([])), tool_registry=ToolRegistry()
    )
    text = planner._resolve_user_input(history, None)
    assert isinstance(text, str)
    return text


@pytest.mark.parametrize("outcome", sorted(HISTORIES))
def test_the_continuation_asserts_no_outcome(outcome):
    text = _continuation(HISTORIES[outcome]).lower()
    assert "successful" not in text
    assert "succeeded" not in text
    assert "was a success" not in text


def test_the_continuation_is_the_same_whatever_the_last_step_did():
    texts = {_continuation(history) for history in HISTORIES.values()}
    assert len(texts) == 1


def test_the_continuation_only_steers_the_next_move():
    assert _continuation(HISTORIES["failure"]) == (
        "Compare the user's original request with the observations so far. "
        "If an observation shows something is still wrong, fix it with "
        "another tool call. If nothing is still wrong and the user's original "
        "request is done or cannot be completed, call the 'final_answer' tool "
        "and report what the observations show."
    )


def test_the_planner_sends_the_continuation_after_the_last_observation():
    planner = ReActPlanner(
        llm=ChatModel(ScriptedAdapter([])), tool_registry=ToolRegistry()
    )
    history = HISTORIES["failure"]
    assert planner._resolve_user_input(history, None) == _continuation(history)
    messages = planner._prepare_and_build_messages(history, None)
    assert [m.role for m in messages] == ["system", "user", "assistant", "user"]
    assert messages[-1].text == f"{FAILURE.text}\n\n{_continuation(history)}"


def test_the_planner_sends_the_continuation_as_the_last_user_turn():
    planner = ReActPlanner(
        llm=ChatModel(ScriptedAdapter([])), tool_registry=ToolRegistry()
    )
    history = HISTORIES["success"]
    messages = planner._prepare_and_build_messages(history, None)
    assert messages[-1].role == "user"
    assert messages[-1].text.endswith(_continuation(history))
    assert messages[-1].text.startswith(SUCCESS.text)


def test_a_subclass_can_reword_the_continuation():
    class _Reworded(ReActPlanner):
        def _continuation_prompt(self) -> str:
            return "Carry on."

    planner = _Reworded(
        llm=ChatModel(ScriptedAdapter([])), tool_registry=ToolRegistry()
    )
    messages = planner._prepare_and_build_messages(HISTORIES["success"], None)
    assert messages[-1].text == f"{SUCCESS.text}\n\nCarry on."


def test_an_explicit_empty_string_is_not_a_continuation():
    planner = ReActPlanner(
        llm=ChatModel(ScriptedAdapter([])), tool_registry=ToolRegistry()
    )
    assert planner._resolve_user_input(HISTORIES["success"], "") == ""


def test_an_empty_history_gets_no_continuation():
    planner = ReActPlanner(
        llm=ChatModel(ScriptedAdapter([])), tool_registry=ToolRegistry()
    )
    assert planner._resolve_user_input([], None) is None
