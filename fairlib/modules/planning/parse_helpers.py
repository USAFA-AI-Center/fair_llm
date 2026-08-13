"""Shared planner parse helpers."""

from __future__ import annotations

import json
import re
from typing import TYPE_CHECKING, Any, Optional, Tuple

from fairlib.core.events import (
    DegenerateOutputTrimmedEvent,
    LeadingJsonRecoveredEvent,
    MarkdownFenceStrippedEvent,
    ToolInputRepairedEvent,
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

# Bound KV matching so repeated Thought: tokens cannot stall the event loop.
_SIMPLE_REACT_KV_MAX_CHARS = 65536

# Small local models sometimes pack several schema fields into one
# tool_input line (host=foo, port=502). Require >=2 pairs before repair.
_KV_FRAGMENT_RE = re.compile(r"(\w+)\s*=\s*([^,]+?)(?=,\s*\w+\s*=|$)")
_GAP_ONLY_RE = re.compile(r"^[\s,]*$")


def _strip_wrapping_quotes(value: str) -> str:
    return value.strip().strip("'\"")


def _normalize_kv_value(key: str, value: str) -> str:
    """Drop a redundant key= prefix models sometimes nest inside values."""
    cleaned = _strip_wrapping_quotes(value)
    prefix = f"{key}="
    if cleaned.lower().startswith(prefix.lower()):
        return _strip_wrapping_quotes(cleaned[len(prefix) :])
    return cleaned


def _kv_fragments_cover_input(stripped: str, matches: list[re.Match[str]]) -> bool:
    """True when matched key=value spans cover the whole input (gaps are commas/space)."""
    cursor = 0
    for match in matches:
        gap = stripped[cursor : match.start()]
        if gap and _GAP_ONLY_RE.fullmatch(gap) is None:
            return False
        cursor = match.end()
    trailing = stripped[cursor:]
    return not trailing or _GAP_ONLY_RE.fullmatch(trailing) is not None


def repair_mangled_kv_tool_input(
    tool_input: object,
    *,
    event_bus: Optional[AbstractEventBus] = None,
    provider: str = "mal",
    tool_name: str = "",
) -> object:
    """Parse comma-separated key=value blobs into a dict when unambiguous.

    Intended for ICS-style scalar fields (host, port, timeout_s). Values stay
    strings; Pydantic model_validate owns numeric coercion. When matched
    fragments do not cover the whole input (for example a comma inside a
    value), repair is refused and the original string is returned unchanged.
    Successful rewrites emit ToolInputRepairedEvent when an event bus is
    provided.
    """
    if not isinstance(tool_input, str):
        return tool_input
    stripped = tool_input.strip()
    if not stripped or "=" not in stripped:
        return tool_input
    matches = list(_KV_FRAGMENT_RE.finditer(stripped))
    if len(matches) < 2:
        return tool_input
    if not _kv_fragments_cover_input(stripped, matches):
        return tool_input
    repaired = {
        match.group(1): _normalize_kv_value(match.group(1), match.group(2))
        for match in matches
    }
    if event_bus is not None:
        event_bus.emit(
            ToolInputRepairedEvent(
                provider=provider,
                tool_name=tool_name,
                original_text=stripped[:_EVENT_TEXT_MAX],
                repaired_text=json.dumps(repaired, sort_keys=True)[:_EVENT_TEXT_MAX],
            )
        )
    return repaired


def _find_line_label(text: str, label: str, start: int = 0) -> int:
    """Find label at start-of-line with optional indent, case-insensitive.

    The span from the previous newline (or text start) to the label may
    contain only whitespace. That accepts indented Action blocks while
    rejecting JSON lines such as '    \"thought\": ...' where a quote sits
    between indent and the key name.
    """
    lower = text.lower()
    needle = label.lower()
    pos = start
    while True:
        idx = lower.find(needle, pos)
        if idx < 0:
            return -1
        line_start = text.rfind("\n", 0, idx) + 1
        if text[line_start:idx].strip() == "":
            return idx
        pos = idx + 1


def _find_label_after_ws(text: str, label: str, start: int) -> int:
    """Find label when only whitespace separates start from the label."""
    lower = text.lower()
    needle = label.lower()
    pos = start
    while True:
        idx = lower.find(needle, pos)
        if idx < 0:
            return -1
        if text[start:idx].strip() == "":
            return idx
        pos = idx + 1


def _find_tool_input_label(text: str, start: int) -> int:
    """Find tool_input: after a tool_name: value.

    Accepts a new line (optional indent) or the same-line form
    'tool_name: NAME tool_input: ...'. Rejects mid-line embeddings that are
    not the same-line clause (e.g. prose after a newline).
    """
    lower = text.lower()
    needle = "tool_input:"
    pos = start
    while True:
        idx = lower.find(needle, pos)
        if idx < 0:
            return -1
        line_start = text.rfind("\n", 0, idx) + 1
        if text[line_start:idx].strip() == "":
            return idx
        if "\n" not in text[start:idx]:
            return idx
        pos = idx + 1


def match_simple_react_kv(
    response_text: str,
    *,
    anchored: bool = False,
) -> Optional[Tuple[str, str, str]]:
    """Match Thought/Action/tool_name/tool_input KV lines via linear finds.

    Returns (thought, tool_name, tool_input) strings when the SimpleReAct
    wire format is present; None when it is not. Raises TypeError when
    response_text is not a string (callers map that to PlannerParseError).

    Thought: and Action: must begin a line (optional indent). tool_name:
    may follow Action: across whitespace (including same-line). tool_input:
    follows the tool name on the next line or the same line. When anchored
    is True, a leading chat role prefix is stripped and the remaining text
    must start with Thought: so mid-prose format descriptions cannot
    dispatch tools.
    """
    if not isinstance(response_text, str):
        raise TypeError("response_text must be a str")
    if len(response_text) > _SIMPLE_REACT_KV_MAX_CHARS:
        return None

    text = response_text
    if anchored:
        text = strip_chat_role_prefix(response_text).lstrip()
        if not text.lower().startswith("thought:"):
            return None

    thought_at = 0 if anchored else _find_line_label(text, "Thought:")
    if thought_at < 0:
        return None
    after_thought = thought_at + len("Thought:")
    action_at = _find_line_label(text, "Action:", after_thought)
    if action_at < 0:
        return None
    thought_text = text[after_thought:action_at].strip()

    after_action = action_at + len("Action:")
    tool_name_at = _find_label_after_ws(text, "tool_name:", after_action)
    if tool_name_at < 0:
        return None
    after_tool_name = tool_name_at + len("tool_name:")
    tool_input_at = _find_tool_input_label(text, after_tool_name)
    if tool_input_at < 0:
        return None
    tool_name = text[after_tool_name:tool_input_at].strip()
    after_tool_input = tool_input_at + len("tool_input:")
    rest = text[after_tool_input:]
    if rest.startswith(" "):
        rest = rest[1:]
    newline = rest.find("\n")
    tool_input = rest if newline < 0 else rest[:newline]
    return thought_text, tool_name, tool_input.strip()


def simple_react_kv_tool_input_remainder(
    response_text: str,
    *,
    anchored: bool = False,
) -> Optional[str]:
    """Return all text after tool_input: (for multi-line final_answer bodies)."""
    if not isinstance(response_text, str):
        return None
    if len(response_text) > _SIMPLE_REACT_KV_MAX_CHARS:
        return None
    text = response_text
    if anchored:
        text = strip_chat_role_prefix(response_text).lstrip()
        if not text.lower().startswith("thought:"):
            return None
    thought_at = 0 if anchored else _find_line_label(text, "Thought:")
    if thought_at < 0:
        return None
    after_thought = thought_at + len("Thought:")
    action_at = _find_line_label(text, "Action:", after_thought)
    if action_at < 0:
        return None
    after_action = action_at + len("Action:")
    tool_name_at = _find_label_after_ws(text, "tool_name:", after_action)
    if tool_name_at < 0:
        return None
    after_tool_name = tool_name_at + len("tool_name:")
    tool_input_at = _find_tool_input_label(text, after_tool_name)
    if tool_input_at < 0:
        return None
    rest = text[tool_input_at + len("tool_input:") :]
    if rest.startswith(" "):
        rest = rest[1:]
    if rest.startswith("\n"):
        rest = rest[1:]
    return rest.rstrip("\n")


def should_repair_kv_tool_input(
    tool_name: str,
    tool_registry: Optional[AbstractToolRegistry],
) -> bool:
    """Only repair KV blobs for tools with multiple required schema fields.

    Mirrors ToolExecutor._single_text_target: a schema with one required
    field (and optional defaults) is a free-text tool and must not be
    rewritten into a dict. Registry None refuses repair (callers that need
    repair must construct a real planner with a registry).
    """
    if tool_registry is None:
        return False
    tool = tool_registry.get_all_tools().get(tool_name)
    if tool is None:
        return False
    if tool.input_schema is StringInput:
        return False
    fields = getattr(tool.input_schema, "model_fields", None)
    if not fields:
        return False
    required = [name for name, field in fields.items() if field.is_required()]
    return len(required) >= 2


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


_CHAT_ROLE_PREFIX_RE = re.compile(r"(?is)^(?:\s|assistant|user|system|tool|:|\*)+\n+")
# Leading fence only (opening line + body + closing fence). Trailing text after
# the close fence is ignored so ReAct can prefer fenced JSON over trailing KV.
_LEADING_FENCE_RE = re.compile(r"^```[^\n]*\n(.*?)```", re.DOTALL)


def strip_chat_role_prefix(text: str) -> str:
    """Drop leading chat role labels some local adapters echo into content.

    Ollama completions frequently start with a bare assistant line before
    the planner JSON object. Only prefixes made of role tokens / whitespace
    are removed so mid-response prose is left alone.
    """
    stripped = text.lstrip()
    match = _CHAT_ROLE_PREFIX_RE.match(stripped)
    if match is None:
        return text
    return stripped[match.end() :]


def extract_leading_markdown_fence(text: str) -> Optional[str]:
    """Return inner text of a leading markdown fence, else None.

    Unlike strip_markdown_fence, allows trailing content after the closing
    fence so a fenced ReAct JSON object is recoverable when the model also
    appends SimpleReAct KV scaffolding.
    """
    match = _LEADING_FENCE_RE.match(text.strip())
    if match is None:
        return None
    return match.group(1)


def _emit_leading_json_recovered(
    event_bus: Optional[AbstractEventBus],
    *,
    provider: str,
    original: str,
    retained: str,
) -> None:
    if event_bus is None or retained == original:
        return
    event_bus.emit(
        LeadingJsonRecoveredEvent(
            provider=provider,
            original_length=len(original),
            retained_length=len(retained),
            original_text=original[:_EVENT_TEXT_MAX],
        )
    )


def try_load_leading_json_value(
    response_text: str,
    *,
    event_bus: Optional[AbstractEventBus] = None,
    provider: str = "mal",
) -> Optional[Any]:
    """Parse the first JSON value from a leading object/array or leading fence.

    Used by ReActPlanner after a full-string JSON failure so a valid leading
    object is preferred over a trailing SimpleReAct KV block (which would
    otherwise hijack the turn via KV fallback). Handles:
    - bare {...} / [...] (with optional trailing siblings via raw_decode)
    - leading markdown json fence even when trailing text follows the close fence
    - optional leading chat role label before either shape

    Returns None when no leading JSON value can be decoded. Does not invoke
    the sanitizer path. Emits LeadingJsonRecoveredEvent when retained text
    differs from the original response.
    """
    from fairlib.core.json_utils import safe_json_loads

    original = response_text
    candidate = strip_chat_role_prefix(response_text).strip()
    fenced_inner = extract_leading_markdown_fence(candidate)
    if fenced_inner is not None:
        candidate = fenced_inner.strip()
    else:
        # Whole-response fence (no trailing text) - same as strip_markdown_fence.
        whole = strip_markdown_fence(candidate)
        if whole != candidate:
            candidate = whole.strip()

    if not (candidate.startswith("{") or candidate.startswith("[")):
        return None
    try:
        data = safe_json_loads(candidate)
        _emit_leading_json_recovered(
            event_bus, provider=provider, original=original, retained=candidate
        )
        return data
    except json.JSONDecodeError:
        try:
            data, end = json.JSONDecoder().raw_decode(candidate)
            retained = candidate[:end]
            _emit_leading_json_recovered(
                event_bus, provider=provider, original=original, retained=retained
            )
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
    (e.g. assistant) is stripped and then a whole-response markdown fence
    is unwrapped so assistant + fenced JSON recovers. JSONDecoder.raw_decode
    recovers the first JSON value so trailing sibling objects are ignored.
    Only when that still fails, and only when the sanitizer is enabled, a
    trimmed copy is attempted. Successful recovery emits
    DegenerateOutputTrimmedEvent so the intervention is auditable. When a
    whole-response fence unwrap changed the text, MarkdownFenceStrippedEvent
    fires so that rewrite is auditable too. LeadingJsonRecoveredEvent fires
    when role-prefix strip or raw_decode discards trailing content.
    """
    from fairlib.core.json_utils import safe_json_loads

    unfenced = strip_markdown_fence(response_text)
    original_error: Optional[json.JSONDecodeError] = None
    fence_source_for_event = response_text
    fence_changed = unfenced != response_text
    recovered_retained: Optional[str] = None

    def _loads(candidate: str) -> Any:
        return safe_json_loads(candidate.strip())

    def _loads_first_value(candidate: str) -> Tuple[Any, str]:
        """Parse the first JSON value; ignore trailing siblings."""
        text = candidate.strip()
        try:
            return safe_json_loads(text), text
        except json.JSONDecodeError:
            decoder = json.JSONDecoder()
            data, end = decoder.raw_decode(text)
            return data, text[:end]

    try:
        data = _loads(unfenced)
    except json.JSONDecodeError as exc:
        original_error = exc
        data = None

        # Role prefix first, then whole-response fence: Ollama often emits
        # assistant then a fenced JSON block which does not start with
        # backticks until the role line is dropped.
        # raw_decode is only used after a real role-prefix strip so bare
        # fenced duplicates still reach the sanitizer (auditable trim).
        role_stripped = strip_chat_role_prefix(response_text).strip()
        role_changed = role_stripped != response_text.strip()
        if role_changed:
            role_unfenced = strip_markdown_fence(role_stripped)
            if role_unfenced != role_stripped:
                fence_source_for_event = role_stripped
                unfenced = role_unfenced
                fence_changed = True
            try:
                if role_unfenced.strip().startswith(
                    "{"
                ) or role_unfenced.strip().startswith("["):
                    data, recovered_retained = _loads_first_value(role_unfenced)
                    unfenced = role_unfenced
            except (json.JSONDecodeError, ValueError):
                data = None
        else:
            # Fence already unwrapped from the raw text; try role strip on it
            # (no-op when none). Do not raw_decode here - that would bypass
            # sanitizer recovery for duplicated objects inside one fence.
            role_on_unfenced = strip_chat_role_prefix(unfenced).strip()
            if role_on_unfenced != unfenced.strip() and (
                role_on_unfenced.startswith("{") or role_on_unfenced.startswith("[")
            ):
                try:
                    data, recovered_retained = _loads_first_value(role_on_unfenced)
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
                cleaned_unfenced = strip_markdown_fence(cleaned_role)
                if cleaned_unfenced != cleaned_role:
                    fence_source_for_event = cleaned_role
                    fence_changed = True
                data, recovered_retained = _loads_first_value(cleaned_unfenced)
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

    if recovered_retained is not None:
        _emit_leading_json_recovered(
            event_bus,
            provider=provider,
            original=response_text,
            retained=recovered_retained,
        )

    # Fired only when a fence unwrap actually changed the parse text.
    if fence_changed and event_bus is not None:
        event_bus.emit(
            MarkdownFenceStrippedEvent(
                provider=provider,
                original_length=len(fence_source_for_event),
                retained_length=len(unfenced),
                original_text=fence_source_for_event[:_EVENT_TEXT_MAX],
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
