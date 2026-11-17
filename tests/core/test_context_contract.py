# tests/core/test_context_contract.py
"""The core pieces a context provider's contribution travels with.

The provenance it carries, where with_context places it, the text that stands
for a contribution the input screen withheld, the event that records it and
the error a provider's failure becomes.
"""

from __future__ import annotations

import dataclasses

import pytest

import fairlib
from fairlib.core.errors import (
    ConfigurationError,
    ContextProviderError,
    FairlibError,
)
from fairlib.core.events import ContextContributedEvent, FairlibEvent
from fairlib.core.message import (
    MediaBlock,
    Message,
    Provenance,
    TextBlock,
    ToolCallBlock,
    coalesce_user_turns,
    contribution_problem,
    current_request_index,
    with_context,
)
from fairlib.core.tool_observations import withheld_context
from fairlib.core.trace import _TRACE_EVENT_TYPES


def _context(text: str) -> Message:
    return Message.user(text, provenance=Provenance.CONTEXT)


class TestTheProvenance:
    def test_context_is_written_as_context(self):
        assert Provenance.CONTEXT.value == "context"
        message = _context("project rules")
        assert message.to_dict()["provenance"] == "context"
        assert Message.from_dict(message.to_dict()) == message

    def test_a_stored_re_ground_provenance_is_refused(self):
        document = Message.user("x").to_dict()
        document["provenance"] = "re_ground"
        with pytest.raises(ConfigurationError, match="provenance"):
            Message.from_dict(document)

    def test_a_contribution_is_never_the_request(self):
        history = [Message.user("the question"), _context("project rules")]
        assert current_request_index(history) == 0


class TestWithContext:
    def test_contributions_go_just_before_the_request(self):
        earlier = Message.user("an earlier question")
        answer = Message.assistant("an earlier answer")
        request = Message.user("the question")
        step = Message.assistant("a step")
        result = Message.user("a result", provenance=Provenance.OBSERVATION)
        rules, facts = _context("project rules"), _context("recalled facts")

        placed = with_context([earlier, answer, request, step, result], [rules, facts])

        assert placed == [earlier, answer, rules, facts, request, step, result]
        assert current_request_index(placed) == 4

    def test_they_join_the_request_turn_when_coalesced(self):
        request = Message.user("the question")
        placed = with_context([request], [_context("project rules")])
        (joined,) = coalesce_user_turns(placed)
        assert joined.text == "project rules\n\nthe question"

    def test_with_no_request_they_go_at_the_end(self):
        answer = Message.assistant("an answer")
        rules = _context("project rules")
        assert with_context([answer], [rules]) == [answer, rules]
        assert with_context([], [rules]) == [rules]

    def test_no_contribution_returns_the_messages_unchanged(self):
        messages = [Message.user("the question")]
        placed = with_context(messages, [])
        assert placed == messages
        assert placed is not messages

    def test_the_input_is_never_mutated(self):
        messages = [Message.user("the question")]
        contributions = [_context("project rules")]
        with_context(messages, contributions)
        assert messages == [Message.user("the question")]
        assert contributions == [_context("project rules")]

    @pytest.mark.parametrize(
        "contribution",
        [
            Message.user("unstamped"),
            Message.user("x", provenance=Provenance.OBSERVATION),
            "a plain string",
        ],
        ids=["no-provenance", "observation", "str"],
    )
    def test_a_contribution_not_stamped_context_is_refused(self, contribution):
        with pytest.raises(ConfigurationError, match="Provenance.CONTEXT"):
            with_context([Message.user("the question")], [contribution])

    def test_it_is_a_root_name(self):
        assert fairlib.with_context is with_context
        assert "with_context" in fairlib.__all__


class _Note(Message):
    """A Message subclass, which a contribution never is."""


class TestContributionProblem:
    def test_user_messages_of_text_and_media_have_none(self):
        image = MediaBlock(media_type="image/png", data=b"\x89PNG")
        answer = [Message.user("notes"), Message("user", (TextBlock("a"), image))]
        assert contribution_problem(answer) == ""
        assert contribution_problem(()) == ""

    @pytest.mark.parametrize(
        ("answer", "words"),
        [
            ("a plain string", "answered a str, not a sequence of user Messages"),
            (7, "answered a int, not a sequence of user Messages"),
            (["text"], "answered a str where a user Message goes"),
            ([_Note("user", (TextBlock("x"),))], "answered a _Note where a user"),
            ([Message.assistant("x")], "answered a Message of role 'assistant'"),
            (
                [Message("user", (ToolCallBlock("c1", "lookup", {}),))],
                "answered a user Message holding a ToolCallBlock",
            ),
        ],
        ids=["str", "int", "str-item", "subclass", "assistant", "tool-block"],
    )
    def test_anything_else_is_named_without_a_provider(self, answer, words):
        problem = contribution_problem(answer)
        assert words in problem
        assert "provider" not in problem


class TestWithheldContext:
    def test_the_text_names_the_provider_and_the_screen_and_never_the_content(self):
        text = withheld_context("project-instructions")
        assert text == (
            "Context from 'project-instructions' for this request is withheld: "
            "it holds text the security screen does not allow."
        )


class TestTheEvent:
    def test_it_carries_what_the_model_read_and_the_screen_reason(self):
        read = (_context(withheld_context("files")),)
        event = ContextContributedEvent(
            run_id="run-1",
            step=2,
            attempt=1,
            provider_id="files",
            messages=read,
            reason="screened",
        )
        assert isinstance(event, FairlibEvent)
        assert event.messages == read
        assert event.reason == "screened"
        assert (
            ContextContributedEvent(
                run_id="run-1", step=0, attempt=2, provider_id="p", messages=()
            ).reason
            is None
        )

    def test_it_is_frozen(self):
        event = ContextContributedEvent(
            run_id="run-1", step=0, attempt=1, provider_id="p", messages=()
        )
        with pytest.raises(dataclasses.FrozenInstanceError):
            event.step = 1  # pyright: ignore[reportAttributeAccessIssue]

    def test_a_trace_records_it(self):
        assert ContextContributedEvent in _TRACE_EVENT_TYPES

    def test_it_is_a_root_name(self):
        assert fairlib.ContextContributedEvent is ContextContributedEvent
        assert "ContextContributedEvent" in fairlib.__all__


class TestTheError:
    def test_it_names_the_provider_and_is_a_fairlib_error(self):
        error = ContextProviderError("the provider raised", provider_id="files")
        assert isinstance(error, FairlibError)
        assert error.provider_id == "files"
        assert str(error) == "the provider raised"

    def test_it_is_a_root_name(self):
        assert fairlib.ContextProviderError is ContextProviderError
        assert "ContextProviderError" in fairlib.__all__
