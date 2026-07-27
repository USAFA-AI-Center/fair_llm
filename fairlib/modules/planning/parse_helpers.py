"""Shared planner parse helpers."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any, Optional

from fairlib.core.events import (
    DegenerateOutputTrimmedEvent,
    MarkdownFenceStrippedEvent,
)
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


def strip_markdown_fence(text: str) -> str:
    """Unwrap a response that is a single markdown code fence.

    Small local models often wrap an otherwise contract-conformant JSON
    object in a fence despite the prompt forbidding it. Unwrapping applies
    only when the whole response is one fenced block spanning at least an
    opening-fence line, content, and a closing fence; a single-line fence
    is left alone, and JSON embedded in surrounding prose still fails the
    parse and routes through the planner retry loop. Returns the inner
    content, or the input unchanged when it is not such a block. Callers
    that parse the unwrapped text emit MarkdownFenceStrippedEvent so the
    rewrite stays visible in the event stream.
    """
    stripped = text.strip()
    if not stripped.startswith("```") or not stripped.endswith("```"):
        return text
    inner = stripped[3:-3]
    first_newline = inner.find("\n")
    if first_newline == -1:
        return text
    # The opening-fence line may carry a language tag such as json; the tag
    # line is dropped whether or not it is present.
    return inner[first_newline + 1 :]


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
    A response that is one markdown-fenced block is unwrapped before either
    attempt (see strip_markdown_fence); when the unwrap changed the text,
    MarkdownFenceStrippedEvent fires so that rewrite is auditable too.
    """
    from fairlib.core.json_utils import safe_json_loads

    unfenced = strip_markdown_fence(response_text)
    try:
        data = safe_json_loads(unfenced.strip())
    except json.JSONDecodeError:
        if not sanitizer_enabled:
            raise

        cleaned = sanitize_degenerate_output(unfenced)
        if cleaned == unfenced:
            raise

        data = safe_json_loads(cleaned.strip())

        if event_bus is not None:
            event_bus.emit(
                DegenerateOutputTrimmedEvent(
                    provider=provider,
                    original_length=len(unfenced),
                    retained_length=len(cleaned),
                    original_text=unfenced[:_EVENT_TEXT_MAX],
                )
            )

    # Fired only on a successful parse: a fenced response that still fails
    # surfaces through the parse error itself, but a turn rescued by the
    # unwrap must stay visible in the event stream.
    if unfenced != response_text and event_bus is not None:
        event_bus.emit(
            MarkdownFenceStrippedEvent(
                provider=provider,
                original_length=len(response_text),
                retained_length=len(unfenced),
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
