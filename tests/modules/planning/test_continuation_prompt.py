# tests/modules/planning/test_continuation_prompt.py
"""The continuation prompt never asserts how the last step went.

ReActPlanner synthesizes a user turn when the loop continues with no user
input after an observation (ReActPlanner._continuation_prompt), so a request
never ends on an observation; a step with no observation since the request
gets none. Each observation states its own outcome (a rejection, a tool
error and a veto each say what they mean), so the prompt states none: it
only steers the next move, comparing the request with the observations,
fixing what they show is wrong, and answering when they show everything
the request asks for.
"""

from __future__ import annotations

import dataclasses

import pytest

from fairlib.conformance.partners import ScriptedAdapter
from fairlib.core.chat_model import ChatModel
from fairlib.core.errors import ToolInvocationError
from fairlib.core.message import (
    Message,
    Provenance,
    current_request_index,
    with_context,
)
from fairlib.core.tool_registry import ToolRegistry
from fairlib.modules.planning.react_planner import ReActPlanner
from tests.fake_adapter import FakeAdapter

REQUEST = Message.user("Fix the failing check and confirm it passes.")
CALL = Message.assistant(
    "Thought: run it\nAction:\ntool_name: shell\ntool_input: run the check"
)


def _observation(text: str) -> Message:
    """The observation the agent commits: the planner's turn, stamped."""
    planner = ReActPlanner(
        llm=ChatModel(ScriptedAdapter([])), tool_registry=ToolRegistry()
    )
    turn = planner.render_observation("shell", text, "c1")
    return dataclasses.replace(turn, provenance=Provenance.OBSERVATION)


SUCCESS = _observation("All checks passed.")
FAILURE = _observation(
    ToolInvocationError("exit status 1", tool_name="shell").failure_text()
)

HISTORIES = {
    "success": [REQUEST, CALL, SUCCESS],
    "failure": [REQUEST, CALL, FAILURE],
    "mixed": [REQUEST, CALL, SUCCESS, FAILURE],
}


def _continuation(history: list[Message]) -> str:
    """The text a continuation step adds after the last observation."""
    planner = ReActPlanner(
        llm=ChatModel(ScriptedAdapter([])), tool_registry=ToolRegistry()
    )
    last = planner._prepare_and_build_messages(history, None)[-1]
    head = f"{history[-1].text}\n\n"
    assert last.role == "user" and head in last.text
    return last.text.split(head, 1)[1]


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
    assert _continuation(history) == planner._continuation_prompt()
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


def test_a_step_with_its_request_gets_no_continuation():
    planner = ReActPlanner(
        llm=ChatModel(ScriptedAdapter([])), tool_registry=ToolRegistry()
    )
    request = Message.user("Next question.")
    history = [*HISTORIES["success"], request]
    messages = planner._prepare_and_build_messages(history, request)
    assert messages[-1].text.endswith(request.text)
    assert planner._continuation_prompt() not in messages[-1].text


def test_an_empty_history_gets_no_continuation():
    planner = ReActPlanner(
        llm=ChatModel(ScriptedAdapter([])), tool_registry=ToolRegistry()
    )
    messages = planner._prepare_and_build_messages([], None)
    assert [m.role for m in messages] == ["system"]


@pytest.mark.asyncio
async def test_a_continuation_step_ends_on_the_continuation_turn():
    adapter = FakeAdapter(
        '{"thought": "t", "action": {"tool_name": "final_answer", '
        '"tool_input": {"text": "ok"}}}'
    )
    planner = ReActPlanner(ChatModel(adapter), ToolRegistry(), stream=False)
    request = Message.user("what is 2+2?")
    seen = Message.user("4", provenance=Provenance.OBSERVATION)
    history = [request, Message.assistant("calling"), seen]
    await planner.aplan(history, None, step=1, generation_options={})
    sent = adapter.requests[0].messages
    assert sent[-1].text.endswith(planner._continuation_prompt())
    assert "what is 2+2?" not in sent[-1].text


CORRECTION = Message.user(
    "Your previous response could not be used:\nReply with the JSON object.",
    provenance=Provenance.CORRECTION,
)


def _plain_planner() -> ReActPlanner:
    return ReActPlanner(
        llm=ChatModel(ScriptedAdapter([])), tool_registry=ToolRegistry()
    )


def test_a_correction_with_no_observation_gets_no_continuation():
    planner = _plain_planner()
    messages = planner._prepare_and_build_messages([REQUEST, CORRECTION], None)
    assert [m.role for m in messages] == ["system", "user"]
    assert messages[-1].text == f"{REQUEST.text}\n\n{CORRECTION.text}"
    assert planner._continuation_prompt() not in messages[-1].text


def test_a_correction_after_a_turn_with_no_observation_gets_no_continuation():
    planner = _plain_planner()
    history = [REQUEST, CALL, CORRECTION]
    messages = planner._prepare_and_build_messages(history, None)
    assert messages[-1].text == CORRECTION.text


def test_an_observation_before_the_last_request_does_not_count():
    planner = _plain_planner()
    later = Message.user("Now do the next thing.")
    history = [*HISTORIES["success"], Message.assistant("done"), later, CORRECTION]
    messages = planner._prepare_and_build_messages(history, None)
    assert messages[-1].text == f"{later.text}\n\n{CORRECTION.text}"


def test_a_resumed_request_with_no_observation_gets_no_continuation():
    planner = _plain_planner()
    messages = planner._prepare_and_build_messages([REQUEST], None)
    assert messages[-1].text == REQUEST.text


def test_a_correction_after_an_observation_keeps_the_continuation():
    planner = _plain_planner()
    history = [*HISTORIES["success"], CALL, CORRECTION]
    messages = planner._prepare_and_build_messages(history, None)
    assert messages[-1].text == (
        f"{CORRECTION.text}\n\n{planner._continuation_prompt()}"
    )


def test_an_unstamped_observation_text_does_not_count():
    """The rule reads the provenance the agent stamps, never the text."""
    planner = _plain_planner()
    unstamped = Message.user(SUCCESS.text)
    messages = planner._prepare_and_build_messages([REQUEST, CALL, unstamped], None)
    assert planner._continuation_prompt() not in messages[-1].text


CONTRIBUTION = Message.user(
    "The project uses tabs, never spaces.", provenance=Provenance.CONTEXT
)


def test_a_contribution_before_the_request_starts_no_continuation():
    """A step answering a resumed request reads the contribution joined into it."""
    planner = _plain_planner()
    history = with_context([REQUEST], [CONTRIBUTION])
    messages = planner._prepare_and_build_messages(history, None)
    assert messages[-1].text == f"{CONTRIBUTION.text}\n\n{REQUEST.text}"
    assert planner._continuation_prompt() not in messages[-1].text


def test_a_contribution_is_never_read_as_the_request():
    """The observation after the request still starts the continuation."""
    planner = _plain_planner()
    history = with_context(HISTORIES["success"], [CONTRIBUTION])
    index = current_request_index(history)
    assert index is not None and history[index] is REQUEST
    assert history.index(CONTRIBUTION) == history.index(REQUEST) - 1
    messages = planner._prepare_and_build_messages(history, None)
    assert messages[-1].text.endswith(planner._continuation_prompt())


def test_a_contribution_with_no_request_starts_no_continuation():
    planner = _plain_planner()
    history = with_context([CALL], [CONTRIBUTION])
    messages = planner._prepare_and_build_messages(history, None)
    assert messages[-1].text == CONTRIBUTION.text
