"""Planner provider helper."""

from __future__ import annotations

from typing import TYPE_CHECKING

from fairlib.core.model_invocation import resolve_model_identity

if TYPE_CHECKING:
    from fairlib.core.interfaces.llm import AbstractChatModel


def provider_from_llm(llm: AbstractChatModel | None) -> str:
    """Resolve the MAL provider name for audit events from an LLM adapter.

    The description is read through resolve_model_identity, the one place
    the model identity is resolved, so a failure surfaces as
    ConfigurationError at planner construction and never as a raw adapter
    exception.
    """
    if llm is None:
        return "mal"
    return resolve_model_identity(lambda: llm.describe_config())[1]
