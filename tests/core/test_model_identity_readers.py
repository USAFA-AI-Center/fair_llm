# tests/core/test_model_identity_readers.py
"""Whoever needs a model's id reads it from describe_config, on any model."""

from typing import Any, Optional

import pytest

from fairlib.conformance.partners import ScriptedAdapter
from fairlib.core.capability_bag import CapabilityBag
from fairlib.core.chat_model import ChatModel
from fairlib.core.errors import CapabilityDeniedError
from fairlib.core.security_context import (
    enforce_model_capability_for_llm,
    security_manager_scope,
)
from fairlib.core.security_manager import SecurityManager
from fairlib.core.types import ModelDescription
from fairlib.modules.agent.worker_tool import WorkerAgentTool
from fairlib.modules.security.local_workspace import LocalWorkspace


class _Described(ScriptedAdapter):
    """An adapter whose description names description_name, with an attribute that differs."""

    model_name = "attribute-name"

    def __init__(self, description_name: Any) -> None:
        super().__init__(["x"])
        self._name = description_name

    def describe_config(self) -> ModelDescription:
        if isinstance(self._name, Exception):
            raise self._name
        return ModelDescription("Described", self._name, "local", {})


def _plain(description: Any, attribute: Optional[str] = None) -> ChatModel:
    """A model: its description, and a model_name attribute when given one."""
    model = ChatModel(_Described(description))
    if attribute is not None:
        model.model_name = attribute  # pyright: ignore[reportAttributeAccessIssue]
    return model


class _Worker:
    """What a worker tool reads of its worker: its model."""

    def __init__(self, llm: Any) -> None:
        self.llm = llm


def _bag_for(model: str) -> SecurityManager:
    return SecurityManager(
        LocalWorkspace(), capability_bag=CapabilityBag(models=frozenset({model}))
    )


def test_the_model_gate_reads_a_chat_models_description() -> None:
    with security_manager_scope(_bag_for("granted")):
        enforce_model_capability_for_llm(ChatModel(_Described("granted")))


def test_the_model_gate_reads_no_model_name_attribute() -> None:
    model = _plain("denied-by-description", attribute="granted")
    with security_manager_scope(_bag_for("granted")):
        with pytest.raises(CapabilityDeniedError):
            enforce_model_capability_for_llm(model)


def test_a_description_that_raises_is_refused_typed() -> None:
    with security_manager_scope(_bag_for("granted")):
        with pytest.raises(CapabilityDeniedError, match="could not"):
            enforce_model_capability_for_llm(_plain(LookupError("gone")))


def test_an_empty_name_is_refused_typed() -> None:
    with security_manager_scope(_bag_for("granted")):
        with pytest.raises(CapabilityDeniedError, match="could not"):
            enforce_model_capability_for_llm(_plain(""))


def _worker_tool(llm: Any) -> WorkerAgentTool:
    tool = WorkerAgentTool.__new__(WorkerAgentTool)
    tool.worker = _Worker(llm)  # pyright: ignore[reportAttributeAccessIssue]
    tool.name = "helper"
    return tool


def test_a_worker_tool_reads_a_chat_models_description() -> None:
    assert (
        _worker_tool(ChatModel(_Described("described")))._worker_model_id()
        == "described"
    )


def test_a_worker_tool_reads_no_model_name_attribute() -> None:
    model = _plain("from-description", attribute="attribute-name")
    assert _worker_tool(model)._worker_model_id() == "from-description"


def test_a_worker_tool_with_a_description_that_fails_resolves_no_id() -> None:
    assert _worker_tool(_plain(LookupError("gone")))._worker_model_id() is None


def test_a_worker_with_no_model_resolves_no_id() -> None:
    assert _worker_tool(None)._worker_model_id() is None
