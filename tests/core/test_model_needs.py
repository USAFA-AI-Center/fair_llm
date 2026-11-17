# tests/core/test_model_needs.py
"""ModelNeeds: the typed record of what a planner requires of its model."""

from dataclasses import FrozenInstanceError

import pytest

import fairlib
from fairlib.core.errors import ConfigurationError
from fairlib.core.generation_options import CALL_OPTION_NAMES
from fairlib.core.types import ModelNeeds


class _Flag(int):
    """An int subclass, so a bool check by exact type refuses it."""


def test_a_planner_needing_nothing_declares_the_empty_record():
    needs = ModelNeeds()
    assert needs.tool_calling is False
    assert needs.tool_results is False
    assert needs.generation_options == frozenset()


def test_every_field_is_stated_by_keyword():
    needs = ModelNeeds(
        tool_calling=True,
        tool_results=True,
        generation_options=frozenset({"response_schema", "temperature"}),
    )
    assert needs.tool_calling is True
    assert needs.tool_results is True
    assert needs.generation_options == frozenset({"response_schema", "temperature"})


def test_every_neutral_option_name_may_be_needed():
    assert ModelNeeds(generation_options=CALL_OPTION_NAMES).generation_options == (
        CALL_OPTION_NAMES
    )


def test_the_record_is_frozen_and_compares_by_value():
    needs = ModelNeeds(tool_calling=True)
    with pytest.raises(FrozenInstanceError):
        needs.tool_calling = False  # pyright: ignore[reportAttributeAccessIssue]
    assert needs == ModelNeeds(tool_calling=True)
    assert hash(needs) == hash(ModelNeeds(tool_calling=True))


@pytest.mark.parametrize("field", ["tool_calling", "tool_results"])
@pytest.mark.parametrize("value", [1, None, "yes", _Flag(1)])
def test_a_flag_that_is_not_a_bool_is_refused(field, value):
    with pytest.raises(ConfigurationError, match=f"ModelNeeds.{field} must be a bool"):
        ModelNeeds(**{field: value})


@pytest.mark.parametrize(
    "value", [{"temperature"}, ["temperature"], ("temperature",), "temperature"]
)
def test_option_names_that_are_not_a_frozenset_are_refused(value):
    with pytest.raises(ConfigurationError, match="must be a frozenset of str"):
        ModelNeeds(generation_options=value)


def test_an_option_name_outside_the_neutral_vocabulary_is_refused():
    with pytest.raises(ConfigurationError, match="outside the neutral vocabulary"):
        ModelNeeds(generation_options=frozenset({"temperature", "tool_choice"}))


def test_an_option_name_that_is_not_a_str_is_refused():
    with pytest.raises(ConfigurationError, match="outside the neutral vocabulary"):
        ModelNeeds(generation_options=frozenset({3}))  # pyright: ignore[reportArgumentType]


def test_an_unknown_field_is_refused_by_the_record():
    with pytest.raises(TypeError):
        ModelNeeds(streaming=True)  # pyright: ignore[reportCallIssue]


def test_the_record_is_a_root_name():
    assert fairlib.ModelNeeds is ModelNeeds
    assert "ModelNeeds" in fairlib.__all__
