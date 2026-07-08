"""Shared planner parse helpers."""

from __future__ import annotations

import json
from typing import Any, Optional, TYPE_CHECKING

from fairlib.core.events import DegenerateOutputTrimmedEvent
from fairlib.core.interfaces.event_bus import AbstractEventBus
from fairlib.modules.mal.degenerate_output import sanitize_degenerate_output

if TYPE_CHECKING:
    from fairlib.core.interfaces.llm import AbstractChatModel

_ADAPTER_PROVIDER_NAMES = {
    "OllamaAdapter": "ollama",
    "OpenAIAdapter": "openai",
    "AnthropicAdapter": "anthropic",
    "HuggingFaceAdapter": "huggingface",
    "LoadBalancerAdapter": "load_balancer",
}

_EVENT_TEXT_MAX = 500


def load_json_with_degenerate_fallback(
    response_text: str,
    *,
    sanitizer_enabled: bool,
    provider: str = "mal",
    event_bus: Optional[AbstractEventBus] = None,
) -> Any:
    """Parse JSON from planner text, optionally retrying after degenerate trim.

    Raw text is parsed first. Only on JSONDecodeError, and only when the
    sanitizer is enabled, a trimmed copy is attempted. Successful recovery
    emits DegenerateOutputTrimmedEvent so the intervention is auditable.
    """
    from fairlib.core.json_utils import safe_json_loads

    stripped = response_text.strip()
    try:
        return safe_json_loads(stripped)
    except json.JSONDecodeError:
        if not sanitizer_enabled:
            raise

        cleaned = sanitize_degenerate_output(response_text)
        if cleaned == response_text:
            raise

        data = safe_json_loads(cleaned.strip())

        if event_bus is not None:
            event_bus.emit(
                DegenerateOutputTrimmedEvent(
                    provider=provider,
                    original_length=len(response_text),
                    retained_length=len(cleaned),
                    original_text=response_text[:_EVENT_TEXT_MAX],
                )
            )
        return data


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
