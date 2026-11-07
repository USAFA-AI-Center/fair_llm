# <NOT_REVIEWED>
"""The one orphan rule over plain messages, as the view reads them.

An observation (a message with Provenance.OBSERVATION) reads only after the
assistant turn holding its call, with nothing but observations between them,
so a planner never reads a malformed history shape. These tests exercise the
rule through the view of a log the messages were committed to.
"""

import asyncio
from typing import List, Sequence

from fairlib.core.message import (
    Message,
    Provenance,
    TextBlock,
)
from fairlib.core.session_log import SessionLog, TranscriptView
from tests.core.compacting_log import commit_of


def read_back(messages: Sequence[Message]) -> List[Message]:
    """Return what a log holding messages, committed as a caller hands them in, reads."""

    async def read() -> List[Message]:
        log = SessionLog()
        if messages:
            await log.append([commit_of(message) for message in messages])
        return list(TranscriptView(log).messages)

    return asyncio.run(read())


def _msg(role, content):
    return Message(role=role, content=(TextBlock(content),))


def _obs(content):
    """An observation as the agent commits it: a stamped user turn."""
    return Message.user(content, provenance=Provenance.OBSERVATION)


class TestTheReadIsPure:
    def test_returns_new_list_does_not_mutate_input(self):
        original = [_msg("user", "hi"), _msg("assistant", "{}")]
        snapshot = list(original)

        cleaned = read_back(original)

        # Input list unchanged.
        assert original == snapshot
        # Output is a fresh list, not the same object.
        assert cleaned is not original

    def test_empty_input_returns_empty_list(self):
        assert read_back([]) == []


class TestObservationOrphanDropping:
    """The core invariant: a message with Provenance.OBSERVATION is
    valid only when immediately preceded by an assistant message (the
    planner's tool-call turn) or a kept observation.
    """

    def test_keeps_paired_assistant_then_observation(self):
        messages = [
            _msg("user", "what is 2+2?"),
            _msg("assistant", '{"action":{"tool_name":"calc"}}'),
            _obs("Observation: 4"),
        ]
        assert read_back(messages) == messages

    def test_drops_observation_at_start_of_history(self):
        messages = [
            _obs("Observation: orphaned"),
            _msg("user", "hi"),
        ]
        assert read_back(messages) == [_msg("user", "hi")]

    def test_drops_observation_after_user_message(self):
        messages = [
            _msg("user", "hi"),
            _obs("Observation: orphaned"),
            _msg("assistant", "ok"),
        ]
        expected = [_msg("user", "hi"), _msg("assistant", "ok")]
        assert read_back(messages) == expected

    def test_drops_observation_after_system_message(self):
        # Two system messages in a row, second is an orphan observation.
        messages = [
            _msg("system", "system note"),
            _obs("Observation: orphan"),
            _msg("user", "hi"),
        ]
        expected = [_msg("system", "system note"), _msg("user", "hi")]
        assert read_back(messages) == expected

    def test_keeps_multiple_paired_assistant_observation_sequences(self):
        messages = [
            _msg("user", "Q"),
            _msg("assistant", '{"action":1}'),
            _obs("Observation: r1"),
            _msg("assistant", '{"action":2}'),
            _obs("Observation: r2"),
            _msg("assistant", "final"),
        ]
        assert read_back(messages) == messages

    def test_keeps_contiguous_observation_run_after_assistant(self):
        # Contract change with multi-tool turns (task 9.5): one assistant
        # turn may legitimately be followed by N observations (one per call,
        # in order), so a contiguous run after an assistant message is
        # paired, not orphaned. Only an observation with no assistant-led
        # run behind it is dropped.
        messages = [
            _msg("assistant", '{"action":1}'),
            _obs("Observation: paired"),
            _obs("Observation: second-of-batch"),
            _msg("assistant", '{"action":2}'),
            _obs("Observation: paired"),
        ]
        assert read_back(messages) == messages


class TestNonObservationSystemMessagesPreserved:
    """Only messages with Provenance.OBSERVATION are subject to the
    pairing check. Other messages (role descriptions, summary anchors,
    text that merely starts with the observation label) flow through
    unchanged.
    """

    def test_keeps_system_summary_messages(self):
        messages = [
            _msg("system", "Summary of earlier turns: ..."),
            _msg("user", "continue"),
        ]
        assert read_back(messages) == messages

    def test_keeps_system_reprompt_messages(self):
        messages = [
            _msg("assistant", "garbage"),
            _msg("system", "Your previous response was empty..."),
            _msg("assistant", '{"action":1}'),
            _obs("Observation: r"),
        ]
        assert read_back(messages) == messages

    def test_does_not_strip_observation_substring_in_non_prefix(self):
        # A message whose content mentions 'Observation:' is not an
        # observation: only the provenance makes one.
        messages = [
            _msg("system", "Reminder: Use Observation: for tool output."),
            _msg("user", "ok"),
        ]
        assert read_back(messages) == messages

    def test_observation_without_trailing_space_is_not_an_observation(self):
        # Text that starts with the observation label is not an
        # observation without the provenance, so it is not subject to the
        # pairing check and is never dropped as an orphan.
        messages = [
            _msg("user", "hi"),
            _msg("system", "Observation:nospace token, not a tool result"),
        ]
        assert read_back(messages) == messages


class TestRoleEdgeCases:
    def test_assistant_directly_followed_by_assistant_keeps_both(self):
        # Not the orphan invariant - the rule only acts on
        # orphaned observations. Other shapes pass through.
        messages = [
            _msg("assistant", "thinking..."),
            _msg("assistant", "more thinking..."),
        ]
        assert read_back(messages) == messages

    def test_user_message_can_immediately_follow_observation(self):
        messages = [
            _msg("assistant", '{"action":1}'),
            _obs("Observation: r"),
            _msg("user", "what about another problem?"),
        ]
        assert read_back(messages) == messages


class TestBatchObservationRuns:
    """A batch turn commits one assistant message then N observations in call
    order; every observation in that contiguous run is paired, not orphaned."""

    def test_contiguous_observation_run_after_assistant_is_kept(self):
        history = [
            Message.user("go"),
            Message.assistant('{"thought": "t", "actions": []}'),
            _obs("Observation: [read_a] obs-a"),
            _obs("Observation: [read_b] obs-b"),
            _obs("Observation: [read_c] obs-c"),
        ]
        cleaned = read_back(history)
        assert len(cleaned) == 5, "no observation of a batch turn may be dropped"

    def test_observation_run_without_assistant_is_still_dropped(self):
        history = [
            Message.user("go"),
            _obs("Observation: orphan-1"),
            _obs("Observation: orphan-2"),
        ]
        cleaned = read_back(history)
        assert [m.role for m in cleaned] == ["user"], (
            "an observation run with no preceding assistant turn is orphaned"
        )

    def test_non_observation_system_message_breaks_the_run(self):
        history = [
            Message.assistant("turn"),
            _obs("Observation: kept-1"),
            Message.system("You are a helpful assistant."),
            _obs("Observation: dropped-orphan"),
        ]
        cleaned = read_back(history)
        contents = [m.text for m in cleaned]
        assert "Observation: kept-1" in contents
        assert "Observation: dropped-orphan" not in contents


def test_a_labelled_system_message_without_the_provenance_is_never_dropped():
    messages = [
        _msg("system", "Observation: text with the label but no provenance"),
        _msg("user", "hi"),
    ]
    assert read_back(messages) == messages
