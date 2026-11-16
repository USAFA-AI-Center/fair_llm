# tests/core/test_planner_contract.py
"""What AbstractPlanner asks of every planner, read from the contract itself."""

import inspect

import pytest

from fairlib.core.interfaces import planner as planner_module
from fairlib.core.interfaces.planner import AbstractPlanner
from fairlib.core.message import FinalAnswer, Message, observation_text
from fairlib.core.types import ModelNeeds


class _NoObservationPlanner(AbstractPlanner):
    model_needs = ModelNeeds()

    async def aplan(self, messages, request, *, step, generation_options):
        return FinalAnswer(text="done")

    def render_step(self, step):
        return Message.assistant("done")


class _LinePlanner(_NoObservationPlanner):
    def render_observation(self, tool_name, observation, call_id=None):
        return Message.user(observation_text(tool_name, observation))


def _contract_doc() -> str:
    """The planner contract's docstring, its whitespace folded to single spaces."""
    doc = inspect.getdoc(AbstractPlanner)
    assert doc is not None
    return " ".join(doc.split())


def test_every_planner_writes_its_own_observation_message() -> None:
    assert "render_observation" in AbstractPlanner.__abstractmethods__
    with pytest.raises(TypeError, match="render_observation"):
        _NoObservationPlanner()  # pyright: ignore[reportAbstractUsage]


def test_a_planner_keeping_the_observation_block_calls_observation_text() -> None:
    message = _LinePlanner().render_observation("clock", "12:00", "c1")
    assert message.role == "user"
    assert message.text == observation_text("clock", "12:00")


def test_the_contract_states_that_a_parse_errors_message_is_the_correction() -> None:
    doc = _contract_doc()
    assert "PlannerParseError when a reply holds nothing usable, its message" in doc
    assert "the correction the model reads" in doc


def test_the_contract_states_which_tool_names_a_planner_must_handle() -> None:
    doc = _contract_doc()
    assert "Handle every name validate_tool_name admits" in doc
    assert "refuse one the format cannot write with ConfigurationError" in doc


def test_the_contract_names_no_reply_format() -> None:
    source = inspect.getsource(planner_module)
    assert "reply_format" not in source
    assert "ReplyFormat" not in source


def test_a_planner_that_does_not_stream_supplies_no_filter() -> None:
    assert "stream_filter" not in AbstractPlanner.__abstractmethods__
    assert _LinePlanner().stream_filter() is None


def test_the_contract_states_that_a_summary_turn_is_history() -> None:
    doc = _contract_doc()
    assert "Provenance.SUMMARY turn, in either role, as history, never as a step" in doc


def test_the_contract_states_that_a_context_turn_joins_the_request() -> None:
    doc = _contract_doc()
    assert "Join adjacent user turns with coalesce_user_turns" in doc
    assert (
        "a Provenance.CONTEXT turn just before the request as part of the "
        "request's turn, never the request itself" in doc
    )


def test_the_contract_states_that_a_degraded_response_passes_through() -> None:
    doc = _contract_doc()
    assert "lets a DegradedResponse through unchanged" in doc
