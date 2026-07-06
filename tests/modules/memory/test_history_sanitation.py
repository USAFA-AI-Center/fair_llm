"""Tests for the _sanitize_history helper in SummarizingMemory (v0.3.4).

_sanitize_history is a pure function over List[Message] that enforces
the planner-action / system-observation pairing invariant. It is the
belt-and-suspenders companion to AbstractPlanner.format_turn_for_memory
(v0.3.1) - even when a buggy planner or a partial-commit code path
leaves orphans behind, the sanitizer keeps history coherent before it
reaches the next planner.aplan call. It runs on every history-returning
path of SummarizingMemory; these tests exercise the helper directly.

Closes the orphaned-observation bug class (the 281 -> 0 parse-error
cascade).
"""

from fairlib.core.message import Message
from fairlib.modules.memory.summarization import _sanitize_history as sanitize_history


def _msg(role, content):
    return Message(role=role, content=content)


class TestSanitizeHistoryIsPure:
    def test_returns_new_list_does_not_mutate_input(self):
        original = [_msg("user", "hi"), _msg("assistant", "{}")]
        snapshot = list(original)

        cleaned = sanitize_history(original)

        # Input list unchanged.
        assert original == snapshot
        # Output is a fresh list, not the same object.
        assert cleaned is not original

    def test_empty_input_returns_empty_list(self):
        assert sanitize_history([]) == []


class TestObservationOrphanDropping:
    """The core invariant: a system message starting with 'Observation: '
    is valid only when immediately preceded by an assistant message
    (the planner's tool-call turn).
    """

    def test_keeps_paired_assistant_then_observation(self):
        messages = [
            _msg("user", "what is 2+2?"),
            _msg("assistant", '{"action":{"tool_name":"calc"}}'),
            _msg("system", "Observation: 4"),
        ]
        assert sanitize_history(messages) == messages

    def test_drops_observation_at_start_of_history(self):
        messages = [
            _msg("system", "Observation: orphaned"),
            _msg("user", "hi"),
        ]
        assert sanitize_history(messages) == [_msg("user", "hi")]

    def test_drops_observation_after_user_message(self):
        messages = [
            _msg("user", "hi"),
            _msg("system", "Observation: orphaned"),
            _msg("assistant", "ok"),
        ]
        expected = [_msg("user", "hi"), _msg("assistant", "ok")]
        assert sanitize_history(messages) == expected

    def test_drops_observation_after_system_message(self):
        # Two system messages in a row, second is an orphan observation.
        messages = [
            _msg("system", "system note"),
            _msg("system", "Observation: orphan"),
            _msg("user", "hi"),
        ]
        expected = [_msg("system", "system note"), _msg("user", "hi")]
        assert sanitize_history(messages) == expected

    def test_keeps_multiple_paired_assistant_observation_sequences(self):
        messages = [
            _msg("user", "Q"),
            _msg("assistant", '{"action":1}'),
            _msg("system", "Observation: r1"),
            _msg("assistant", '{"action":2}'),
            _msg("system", "Observation: r2"),
            _msg("assistant", "final"),
        ]
        assert sanitize_history(messages) == messages

    def test_keeps_contiguous_observation_run_after_assistant(self):
        # Contract change with multi-tool turns (task 9.5): one assistant
        # turn may legitimately be followed by N observations (one per call,
        # in order), so a contiguous run after an assistant message is
        # paired, not orphaned. Only an observation with no assistant-led
        # run behind it is dropped.
        messages = [
            _msg("assistant", '{"action":1}'),
            _msg("system", "Observation: paired"),
            _msg("system", "Observation: second-of-batch"),
            _msg("assistant", '{"action":2}'),
            _msg("system", "Observation: paired"),
        ]
        assert sanitize_history(messages) == messages


class TestNonObservationSystemMessagesPreserved:
    """Only system messages starting with the 'Observation: ' marker
    are subject to the pairing check. Other system messages (corrective
    re-prompts, role descriptions, summary anchors) flow through
    unchanged.
    """

    def test_keeps_system_summary_messages(self):
        messages = [
            _msg("system", "Summary of earlier turns: ..."),
            _msg("user", "continue"),
        ]
        assert sanitize_history(messages) == messages

    def test_keeps_system_reprompt_messages(self):
        messages = [
            _msg("assistant", "garbage"),
            _msg("system", "Your previous response was empty..."),
            _msg("assistant", '{"action":1}'),
            _msg("system", "Observation: r"),
        ]
        assert sanitize_history(messages) == messages

    def test_does_not_strip_observation_substring_in_non_prefix(self):
        # A system message whose content mentions 'Observation:' in the
        # middle is NOT an observation by framework convention - the
        # prefix is what fairlib writes when it builds an observation
        # message in SimpleAgent.
        messages = [
            _msg("system", "Reminder: Use Observation: for tool output."),
            _msg("user", "ok"),
        ]
        assert sanitize_history(messages) == messages

    def test_observation_without_trailing_space_is_not_an_observation(self):
        # _OBSERVATION_PREFIX is the literal "Observation: " including the
        # trailing space - the exact string SimpleAgent writes. A system
        # message starting "Observation:" with no space is not a framework
        # observation, so it is not subject to the pairing check and is
        # never dropped as an orphan.
        messages = [
            _msg("user", "hi"),
            _msg("system", "Observation:nospace token, not a tool result"),
        ]
        assert sanitize_history(messages) == messages


class TestRoleEdgeCases:
    def test_assistant_directly_followed_by_assistant_keeps_both(self):
        # Not the orphan invariant - sanitize_history only acts on
        # orphaned observations. Other shapes pass through.
        messages = [
            _msg("assistant", "thinking..."),
            _msg("assistant", "more thinking..."),
        ]
        assert sanitize_history(messages) == messages

    def test_user_message_can_immediately_follow_observation(self):
        messages = [
            _msg("assistant", '{"action":1}'),
            _msg("system", "Observation: r"),
            _msg("user", "what about another problem?"),
        ]
        assert sanitize_history(messages) == messages


class TestMultiActionObservationRuns:
    """A batch turn commits one assistant message then N observations in call
    order; every observation in that contiguous run is paired, not orphaned."""

    def test_contiguous_observation_run_after_assistant_is_kept(self):
        history = [
            Message(role="user", content="go"),
            Message(role="assistant", content='{"thought": "t", "actions": []}'),
            Message(role="system", content="Observation: [read_a] obs-a"),
            Message(role="system", content="Observation: [read_b] obs-b"),
            Message(role="system", content="Observation: [read_c] obs-c"),
        ]
        cleaned = sanitize_history(history)
        assert len(cleaned) == 5, "no observation of a batch turn may be dropped"

    def test_observation_run_without_assistant_is_still_dropped(self):
        history = [
            Message(role="user", content="go"),
            Message(role="system", content="Observation: orphan-1"),
            Message(role="system", content="Observation: orphan-2"),
        ]
        cleaned = sanitize_history(history)
        assert [m.role for m in cleaned] == ["user"], (
            "an observation run with no preceding assistant turn is orphaned"
        )

    def test_non_observation_system_message_breaks_the_run(self):
        history = [
            Message(role="assistant", content="turn"),
            Message(role="system", content="Observation: kept-1"),
            Message(role="system", content="You are a helpful assistant."),
            Message(role="system", content="Observation: dropped-orphan"),
        ]
        cleaned = sanitize_history(history)
        contents = [m.content for m in cleaned]
        assert "Observation: kept-1" in contents
        assert "Observation: dropped-orphan" not in contents
