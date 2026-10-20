# <NOT_REVIEWED>
"""The continuation prompt never asserts how the last step went.

Every text planner synthesizes a user turn when the loop continues with no
user input (BaseTextPlanner._continuation_prompt), so a request never ends
on an observation. The observations already in history carry each call's outcome
(a failed call's observation is the typed error's own rendering), and a
tool call that ran can still report a failed check in its output, so the
prompt states no outcome of its own: it sends the model to the
observations, says a reported error or failed check is not a success and
has no output to report, and allows a final answer only when the
observations show everything the request asks for, a change confirmation
answering only the request to make the change.
"""

from __future__ import annotations

import pytest

from fairlib.core.errors import ToolInvocationError
from fairlib.core.interfaces.planner import AbstractPlanner
from fairlib.core.message import Message
from fairlib.modules.action.tools.registry import ToolRegistry
from fairlib.modules.planning.multi_action_planner import MultiActionReActPlanner
from fairlib.modules.planning.react_planner import ReActPlanner
from fairlib.modules.planning.simple_react_planner import SimpleReActPlanner

REQUEST = Message(role="user", content="Fix the failing check and confirm it passes.")
CALL = Message(
    role="assistant",
    content="Thought: run it\nAction:\ntool_name: shell\ntool_input: run the check",
)


def _observation(text: str) -> Message:
    return AbstractPlanner.format_observation_for_memory(
        SimpleReActPlanner(llm=None, tool_registry=ToolRegistry()), "shell", text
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
    planner = SimpleReActPlanner(llm=None, tool_registry=ToolRegistry())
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


def test_the_continuation_says_a_reported_failure_is_not_a_success():
    text = _continuation(HISTORIES["failure"])
    assert "error or a failed check" in text
    assert "never describe it as a success" in text
    assert "'final_answer'" in text
    assert "as the observations show it" in text


TEXT_PLANNERS = [ReActPlanner, SimpleReActPlanner, MultiActionReActPlanner]


@pytest.mark.parametrize("planner_class", [ReActPlanner, MultiActionReActPlanner])
def test_every_json_planner_sends_the_continuation(planner_class):
    planner = planner_class(llm=None, tool_registry=ToolRegistry())
    history = HISTORIES["failure"]
    assert planner._resolve_user_input(history, None) == _continuation(history)
    messages = planner._prepare_and_build_messages(history, None)
    assert [m.role for m in messages] == ["system", "user", "assistant", "user"]
    assert messages[-1].content == f"{FAILURE.content}\n\n{_continuation(history)}"


@pytest.mark.parametrize("planner_class", TEXT_PLANNERS)
def test_every_text_planner_sends_the_continuation(planner_class):
    planner = planner_class(llm=None, tool_registry=ToolRegistry())
    history = HISTORIES["success"]
    messages = planner._prepare_and_build_messages(history, None)
    assert messages[-1].role == "user"
    assert messages[-1].content.endswith(_continuation(history))
    assert messages[-1].content.startswith(SUCCESS.content)


def test_a_subclass_can_reword_the_continuation():
    class _Reworded(ReActPlanner):
        def _continuation_prompt(self) -> str:
            return "Carry on."

    planner = _Reworded(llm=None, tool_registry=ToolRegistry())
    messages = planner._prepare_and_build_messages(HISTORIES["success"], None)
    assert messages[-1].content == f"{SUCCESS.content}\n\nCarry on."


@pytest.mark.parametrize("planner_class", TEXT_PLANNERS)
def test_an_explicit_empty_string_is_not_a_continuation(planner_class):
    planner = planner_class(llm=None, tool_registry=ToolRegistry())
    assert planner._resolve_user_input(HISTORIES["success"], "") == ""


def test_an_empty_history_gets_no_continuation():
    planner = ReActPlanner(llm=None, tool_registry=ToolRegistry())
    assert planner._resolve_user_input([], None) is None


def test_the_continuation_names_an_error_before_it_allows_a_final_answer():
    """An error is named first; a model told first to finish reads it as the answer."""
    text = _continuation(HISTORIES["success"])
    assert text.index("error or a failed check") < text.index("'final_answer'")
    assert "never describe it as a success or make up its output" in text
    assert "do not add checks the user did not ask for" in text


def test_a_change_confirmation_is_not_an_answer_to_report():
    """A write confirmation answers only the request to make the change."""
    text = _continuation(HISTORIES["success"])
    assert "only when the observations show everything" in text
    assert "a confirmation that a change was made answers only the request" in text
    assert "must appear in an observation first" in text
