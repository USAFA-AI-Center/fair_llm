"""Planner provider and sanitizer settings helpers."""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

from fairlib.core.model_invocation import resolve_model_identity

if TYPE_CHECKING:
    from fairlib.core.interfaces.llm import AbstractChatModel


def provider_from_llm(llm: AbstractChatModel | None) -> str:
    """Resolve the MAL provider name for audit events from an LLM adapter.

    The description is read through resolve_model_identity, the one
    reader of describe_config on the framework's behalf, so a failure
    surfaces as ConfigurationError at planner construction and never as a
    raw adapter exception.
    """
    if llm is None:
        return "mal"
    return resolve_model_identity(lambda: llm.describe_config())[1]


def sanitizer_enabled_from_settings(explicit: Optional[bool] = None) -> bool:
    """Resolve sanitizer enablement from an explicit override or fleet settings."""
    if explicit is not None:
        return explicit
    try:
        from fairlib.core.config import settings

        return settings.sanitizer.enabled
    except (ImportError, FileNotFoundError, AttributeError):
        return False
