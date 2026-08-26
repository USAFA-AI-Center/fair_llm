"""Planner provider and sanitizer settings helpers."""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

if TYPE_CHECKING:
    from fairlib.core.interfaces.llm import AbstractChatModel


def provider_from_llm(llm: AbstractChatModel) -> str:
    """Resolve the MAL provider name for audit events from an LLM adapter."""
    if llm is None:
        return "mal"
    resilience = getattr(llm, "_resilience", None)
    if resilience is not None:
        provider = getattr(resilience, "provider", None)
        if provider:
            return provider
    describe = getattr(llm, "describe_config", None)
    if callable(describe):
        return describe().provider
    return "mal"


def sanitizer_enabled_from_settings(explicit: Optional[bool] = None) -> bool:
    """Resolve sanitizer enablement from an explicit override or fleet settings."""
    if explicit is not None:
        return explicit
    try:
        from fairlib.core.config import settings

        return settings.sanitizer.enabled
    except (ImportError, FileNotFoundError, AttributeError):
        return False
