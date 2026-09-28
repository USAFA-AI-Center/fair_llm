"""The continuation prompt never asserts how the last step went.

SimpleReActPlanner synthesizes a user turn when the loop continues with no
user input. The observations already in history carry each call's outcome
(a failed call's observation is the typed error's own rendering), and a
tool call that ran can still report a failed check in its output, so the
prompt states no outcome of its own: it sends the model to the
observations, says a reported error or failed check is not a success, and
asks for a final answer that reports the result as the observations show it.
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


@pytest.mark.parametrize("planner_class", [ReActPlanner, MultiActionReActPlanner])
def test_the_json_planners_add_no_continuation_text(planner_class):
    planner = planner_class(llm=None, tool_registry=ToolRegistry())
    history = HISTORIES["failure"]
    assert planner._resolve_user_input(history, None) is None
    messages = planner._prepare_and_build_messages(history, None)
    assert [m.content for m in messages[1:]] == [m.content for m in history]


def test_the_continuation_leads_with_finishing_and_adds_no_unrequested_checks():
    """Finishing comes first; a model told first to hunt for failures invents checks."""
    text = _continuation(HISTORIES["success"])
    assert text.index("already answer every part") < text.index(
        "error or a failed check"
    )
    assert "do not add checks the user did not ask for" in text
