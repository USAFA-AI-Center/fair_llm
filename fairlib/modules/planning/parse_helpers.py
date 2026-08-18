"""Planner provider and sanitizer settings helpers."""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

if TYPE_CHECKING:
    from fairlib.core.interfaces.llm import AbstractChatModel

_ADAPTER_PROVIDER_NAMES = {
    "OllamaAdapter": "ollama",
    "OpenAIAdapter": "openai",
    "AnthropicAdapter": "anthropic",
    "HuggingFaceAdapter": "huggingface",
    "LoadBalancerAdapter": "load_balancer",
}


def provider_from_llm(llm: AbstractChatModel) -> str:
    """Resolve the MAL provider name for audit events from an LLM adapter."""
    resilience = getattr(llm, "_resilience", None)
    if resilience is not None:
        provider = getattr(resilience, "provider", None)
        if provider:
            return provider
    return _ADAPTER_PROVIDER_NAMES.get(type(llm).__name__, "mal")


def sanitizer_enabled_from_settings(explicit: Optional[bool] = None) -> bool:
    """Resolve sanitizer enablement from an explicit override or fleet settings."""
    if explicit is not None:
        return explicit
    try:
        from fairlib.core.config import settings

        return settings.sanitizer.enabled
    except (ImportError, FileNotFoundError, AttributeError):
        return False
