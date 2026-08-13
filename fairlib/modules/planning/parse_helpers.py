"""Shared planner parse helpers."""

from __future__ import annotations

import json
import re
from typing import TYPE_CHECKING, Any, Optional, Tuple, Union

from fairlib.core.events import (
    DegenerateOutputTrimmedEvent,
    MarkdownFenceStrippedEvent,
)
from fairlib.core.interfaces.event_bus import AbstractEventBus
from fairlib.core.interfaces.tools import StringInput
from fairlib.modules.mal.degenerate_output import sanitize_degenerate_output

if TYPE_CHECKING:
    from fairlib.core.interfaces.llm import AbstractChatModel
    from fairlib.core.interfaces.tools import AbstractToolRegistry

_ADAPTER_PROVIDER_NAMES = {
    "OllamaAdapter": "ollama",
    "OpenAIAdapter": "openai",
    "AnthropicAdapter": "anthropic",
    "HuggingFaceAdapter": "huggingface",
    "LoadBalancerAdapter": "load_balancer",
}

_EVENT_TEXT_MAX = 500

# Small local models sometimes pack several schema fields into one
# tool_input line (host=foo, port=502). Require >=2 pairs before repair.
_KV_FRAGMENT_RE = re.compile(r"(\w+)\s*=\s*([^,]+?)(?=,\s*\w+\s*=|$)")
_NUMERIC_SCALAR_RE = re.compile(r"^-?\d+(\.\d+)?$")

# Non-greedy tool_input so it stops at end-of-line and does not
# consume hallucinated continuations.
_SIMPLE_REACT_KV_RE = re.compile(
    r"Thought:(.*?)(?=Action:|$).*?Action:\s*tool_name:\s*(.*?)\s*tool_input:\s*([^\n]*)",
    re.DOTALL | re.IGNORECASE,
)

def _strip_wrapping_quotes(value: str) -> str:
    return value.strip().strip("'\"")


def _normalize_kv_value(key: str, value: str) -> str:
    """Drop a redundant key= prefix models sometimes nest inside values."""
    cleaned = _strip_wrapping_quotes(value)
    prefix = f"{key}="
    if cleaned.lower().startswith(prefix.lower()):
        return _strip_wrapping_quotes(cleaned[len(prefix) :])
    return cleaned


def _coerce_kv_scalar(value: str) -> Union[str, int, float]:
    cleaned = _strip_wrapping_quotes(value)
    if not _NUMERIC_SCALAR_RE.match(cleaned):
        return cleaned
    if "." in cleaned:
        return float(cleaned)
    return int(cleaned)


def repair_mangled_kv_tool_input(tool_input: object) -> object:
    """Parse comma-separated key=value blobs into a dict when unambiguous.

    Intended for ICS-style scalar fields (host, port, timeout_s). Values that
    contain commas are not reliably recoverable — fields whose values include
    commas may be dropped silently rather than erroring.
    """
    if not isinstance(tool_input, str):
        return tool_input
    stripped = tool_input.strip()
    if not stripped or "=" not in stripped:
        return tool_input
    pairs = _KV_FRAGMENT_RE.findall(stripped)
    if len(pairs) < 2:
        return tool_input
    return {
        key: _coerce_kv_scalar(_normalize_kv_value(key, val))
        for key, val in pairs
    }


def match_simple_react_kv(
    response_text: str,
) -> Optional[Tuple[str, str, str]]:
    """Match Thought/Action/tool_name/tool_input KV lines.

    Returns (thought, tool_name, tool_input) strings when the SimpleReAct
    wire format is present; None when it is not. Raises TypeError when
    response_text is not a string (callers map that to PlannerParseError).
    """
    match = _SIMPLE_REACT_KV_RE.search(response_text)
    if match is None:
        return None
    thought_text, tool_name, tool_input = match.groups()
    return thought_text, tool_name, tool_input


def should_repair_kv_tool_input(
    tool_name: str,
    tool_registry: Optional[AbstractToolRegistry],
) -> bool:
    """Only repair KV blobs for tools with multi-field structured schemas."""
    if tool_registry is None:
        return True
    tool = tool_registry.get_all_tools().get(tool_name)
    if tool is None:
        return False
    if tool.input_schema is StringInput:
        return False
    fields = getattr(tool.input_schema, "model_fields", None)
    return bool(fields and len(fields) >= 2)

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


_CHAT_ROLE_PREFIX_RE = re.compile(
    r"(?is)^(?:\s|assistant|user|system|tool|:|\*)+\n+"
)


def strip_chat_role_prefix(text: str) -> str:
    """Drop leading chat role labels some local adapters echo into content.

    Ollama completions frequently start with a bare ``assistant`` line before
    the planner JSON object. Only prefixes made of role tokens / whitespace
    are removed so mid-response prose is left alone.
    """
    stripped = text.lstrip()
    match = _CHAT_ROLE_PREFIX_RE.match(stripped)
    if match is None:
        return text
    return stripped[match.end() :]


def try_load_leading_json_value(response_text: str) -> Optional[Any]:
    """Parse the first JSON value when the payload starts with ``{`` or ``[``.

    Used by ReActPlanner after a full-string JSON failure so a valid leading
    object is preferred over a trailing SimpleReAct KV block (which would
    otherwise hijack the turn via KV fallback). Returns None when the text
    does not begin with a JSON value or the leading value cannot be decoded.
    Does not invoke the sanitizer path — callers that want auditable
    degenerate trim should keep using load_json_with_degenerate_fallback.
    """
    from fairlib.core.json_utils import safe_json_loads

    unfenced = strip_markdown_fence(response_text)
    candidate = strip_chat_role_prefix(unfenced).strip()
    if not (candidate.startswith("{") or candidate.startswith("[")):
        return None
    try:
        return safe_json_loads(candidate)
    except json.JSONDecodeError:
        try:
            data, _end = json.JSONDecoder().raw_decode(candidate)
            return data
        except (json.JSONDecodeError, ValueError):
            return None


def load_json_with_degenerate_fallback(
    response_text: str,
    *,
    sanitizer_enabled: bool,
    provider: str = "mal",
    event_bus: Optional[AbstractEventBus] = None,
) -> Any:
    """Parse JSON from planner text, optionally retrying after degenerate trim.

    Raw text is parsed first. On JSONDecodeError, a leading chat role prefix
    (e.g. ``assistant``) is stripped and ``JSONDecoder.raw_decode`` recovers
    the first JSON value so trailing sibling objects are ignored. Only when
    that still fails, and only when the sanitizer is enabled, a trimmed copy
    is attempted. Successful recovery emits DegenerateOutputTrimmedEvent so
    the intervention is auditable. A response that is one markdown-fenced
    block is unwrapped before either attempt (see strip_markdown_fence);
    when the unwrap changed the text, MarkdownFenceStrippedEvent fires so
    that rewrite is auditable too.
    """
    from fairlib.core.json_utils import safe_json_loads

    unfenced = strip_markdown_fence(response_text)
    original_error: Optional[json.JSONDecodeError] = None

    def _loads(candidate: str) -> Any:
        return safe_json_loads(candidate.strip())

    def _loads_first_value(candidate: str) -> Any:
        """Parse the first JSON value; ignore trailing siblings."""
        text = candidate.strip()
        try:
            return safe_json_loads(text)
        except json.JSONDecodeError:
            decoder = json.JSONDecoder()
            data, _end = decoder.raw_decode(text)
            return data

    try:
        data = _loads(unfenced)
    except json.JSONDecodeError as exc:
        original_error = exc
        data = None
        role_stripped = strip_chat_role_prefix(unfenced).strip()
        # Only the role-prefix path uses raw_decode: that recovers Ollama's
        # ``assistant\\n\\n{...}`` (and optional trailing sibling) without
        # accepting JSON buried in prose or short-circuiting the sanitizer's
        # auditable recovery for bare duplicated objects.
        if role_stripped != unfenced.strip() and (
            role_stripped.startswith("{") or role_stripped.startswith("[")
        ):
            try:
                data = _loads_first_value(role_stripped)
            except (json.JSONDecodeError, ValueError):
                data = None

        if data is None:
            if not sanitizer_enabled:
                raise original_error
            cleaned = sanitize_degenerate_output(unfenced)
            if cleaned == unfenced:
                raise original_error
            try:
                cleaned_role = strip_chat_role_prefix(cleaned).strip()
                data = _loads_first_value(cleaned_role)
            except (json.JSONDecodeError, ValueError):
                raise original_error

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
