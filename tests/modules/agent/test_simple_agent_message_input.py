# tests/modules/agent/test_simple_agent_message_input.py
# Tests for SimpleAgent.arun accepting a pre-built Message.
#
# A caller that wants to attach Message.importance="pinned" or
# Message.metadata to the user turn must be able to construct the Message
# itself and hand it to the agent. The agent then uses it verbatim in
# the stored user turn instead of constructing a default Message from a string.

import asyncio
from unittest.mock import AsyncMock, MagicMock

import pytest

from fairlib.core.errors import InvalidAgentInputError
from fairlib.core.message import FinalAnswer, Message
from fairlib.core.session_log import TranscriptView


def _set_planner_final(comps, text="OK"):
    comps["planner"].aplan = AsyncMock(return_value=FinalAnswer(text=text))
    comps["planner"].render_step = MagicMock(return_value=Message.assistant(text))


def test_arun_accepts_message_and_preserves_importance_and_metadata(
    agent_components, build_agent
):
    agent = build_agent(agent_components)
    _set_planner_final(agent_components)

    pinned_msg = Message.user(
        "My final answer is 6x + 2",
        metadata={"answer_seen": True, "turn_index": 5},
        importance="pinned",
    )

    result = asyncio.run(agent.arun(pinned_msg))

    assert result == "OK"
    add_calls = [
        message
        for message in TranscriptView(
            agent_components["session_log"], agent_components["planner"]
        ).messages
    ]
    user_msgs = [m for m in add_calls if m.role == "user"]
    assert len(user_msgs) == 1
    assert user_msgs[0] == pinned_msg
    assert user_msgs[0] is not pinned_msg, "the agent keeps a copy of the caller's"
    assert user_msgs[0].importance == "pinned"
    assert user_msgs[0].metadata == {"answer_seen": True, "turn_index": 5}


def test_arun_passes_the_stored_user_message_to_the_planner_as_its_request(
    agent_components, build_agent
):
    agent = build_agent(agent_components)
    captured = {}

    async def fake_aplan(history, current_request, **kwargs):
        captured["current_request"] = current_request
        return FinalAnswer(text="OK")

    agent_components["planner"].aplan = AsyncMock(side_effect=fake_aplan)
    agent_components["planner"].render_step = MagicMock(
        return_value=Message.assistant("OK")
    )

    asyncio.run(
        agent.arun(Message.user("What is the derivative?", importance="pinned"))
    )

    assert captured["current_request"].text == "What is the derivative?"
    assert captured["current_request"].importance == "pinned"


def test_arun_string_input_remains_supported(agent_components, build_agent):
    agent = build_agent(agent_components)
    _set_planner_final(agent_components)

    result = asyncio.run(agent.arun("plain string input"))
    assert result == "OK"

    add_calls = [
        message
        for message in TranscriptView(
            agent_components["session_log"], agent_components["planner"]
        ).messages
    ]
    user_msgs = [m for m in add_calls if m.role == "user"]
    assert len(user_msgs) == 1
    added = user_msgs[0]
    assert added.text == "plain string input"
    assert added.importance == "normal"
    assert added.metadata == {}


def test_arun_message_with_normal_importance_passes_through(
    agent_components, build_agent
):
    agent = build_agent(agent_components)
    _set_planner_final(agent_components)

    msg = Message.user("hi", metadata={"trace_id": "abc"})
    asyncio.run(agent.arun(msg))

    add_calls = [
        message
        for message in TranscriptView(
            agent_components["session_log"], agent_components["planner"]
        ).messages
    ]
    user_msgs = [m for m in add_calls if m.role == "user"]
    assert user_msgs[0].importance == "normal"
    assert user_msgs[0].metadata == {"trace_id": "abc"}


def test_arun_rejects_non_user_role_message(agent_components, build_agent):
    agent = build_agent(agent_components)
    _set_planner_final(agent_components)

    bad = Message.assistant("i am not a user turn")
    with pytest.raises(InvalidAgentInputError, match="role"):
        asyncio.run(agent.arun(bad))
