# <NOT_REVIEWED>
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

    def format_turn_for_memory(self, step):
        return Message.assistant("done")


class _LinePlanner(_NoObservationPlanner):
    def format_observation_for_memory(self, tool_name, observation, call_id=None):
        return Message.user(observation_text(tool_name, observation))


def test_every_planner_writes_its_own_observation_message() -> None:
    assert "format_observation_for_memory" in AbstractPlanner.__abstractmethods__
    with pytest.raises(TypeError, match="format_observation_for_memory"):
        _NoObservationPlanner()


def test_a_planner_keeping_the_observation_block_calls_observation_text() -> None:
    message = _LinePlanner().format_observation_for_memory("clock", "12:00")
    assert message.role == "user"
    assert message.text == observation_text("clock", "12:00")


def test_the_contract_states_that_a_parse_errors_message_is_the_correction() -> None:
    doc = " ".join(inspect.getdoc(AbstractPlanner).split())
    assert "The message of a PlannerParseError is the correction the model reads" in doc


def test_the_contract_states_which_tool_names_a_planner_must_handle() -> None:
    doc = " ".join(inspect.getdoc(AbstractPlanner).split())
    assert "A planner handles every tool name the registry admits" in doc
    assert "refuses one its format cannot write with ConfigurationError" in doc


def test_the_contract_names_no_reply_format() -> None:
    source = inspect.getsource(planner_module)
    assert "reply_format" not in source
    assert "ReplyFormat" not in source


def test_a_planner_that_does_not_stream_supplies_no_filter() -> None:
    assert "stream_filter" not in AbstractPlanner.__abstractmethods__
    assert _LinePlanner().stream_filter() is None


def test_the_contract_states_that_a_summary_turn_is_history() -> None:
    doc = " ".join(inspect.getdoc(AbstractPlanner).split())
    assert (
        "may be a compacted view: a turn of Provenance.SUMMARY, in either role" in doc
    )
    assert "reads it as history, never as one of its own steps" in doc


def test_the_contract_states_that_a_context_turn_joins_the_request() -> None:
    doc = " ".join(inspect.getdoc(AbstractPlanner).split())
    assert "A user turn of Provenance.CONTEXT just before the request" in doc
    assert (
        "is part of the request's user turn, joined with it by "
        "coalesce_user_turns, and never the request itself" in doc
    )


def test_the_contract_states_that_a_degraded_response_passes_through() -> None:
    doc = " ".join(inspect.getdoc(AbstractPlanner).split())
    assert "A DegradedResponse the model raises passes through aplan unchanged" in doc
