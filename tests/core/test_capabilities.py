# <NOT_REVIEWED>
"""AgentCapability is immutable and stores its sequence fields as tuples."""

import dataclasses

import pytest

from fairlib.core.capabilities import AgentCapability


def test_list_arguments_are_stored_as_tuples():
    capability = AgentCapability(
        name="Calculator",
        primary_function="Runs math.",
        capabilities=["add", "multiply"],
        tools=["safe_calculator"],
    )
    assert capability.capabilities == ("add", "multiply")
    assert capability.tools == ("safe_calculator",)
    assert capability.limitations == ()


def test_a_capability_cannot_be_changed():
    capability = AgentCapability(name="Calculator", primary_function="Runs math.")
    with pytest.raises(dataclasses.FrozenInstanceError):
        capability.name = "Other"
    with pytest.raises(AttributeError):
        capability.capabilities.append("divide")


def test_rendering_reads_the_tuple_fields():
    capability = AgentCapability(
        name="Calculator",
        primary_function="Runs math.",
        capabilities=["add"],
        tools=["safe_calculator"],
    )
    text = capability.to_detailed_description()
    assert "- add" in text
    assert "TOOLS: safe_calculator" in text
    assert capability.to_worker_instruction().name == "Calculator"


@pytest.mark.parametrize("value", ["add", 5, {"add": 1}])
def test_a_field_that_is_not_a_list_is_refused(value):
    from fairlib.core.errors import ConfigurationError

    with pytest.raises(ConfigurationError, match="expected a list of strings"):
        AgentCapability(name="Calculator", primary_function="Runs math.", tools=value)


def test_a_list_whose_iteration_fails_is_refused_typed():
    from fairlib.core.errors import ConfigurationError

    class _BrokenList(list):
        def __iter__(self):
            raise RuntimeError("broken iteration")

    with pytest.raises(ConfigurationError, match="could not be read"):
        AgentCapability(
            name="Calculator", primary_function="Runs math.", tools=_BrokenList(["a"])
        )
