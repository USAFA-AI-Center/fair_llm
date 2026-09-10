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
