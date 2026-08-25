"""JSON recovery helpers for planner text (fence, role prefix, raw_decode)."""

from __future__ import annotations

import json
import re
from typing import Any, Optional, Tuple

from fairlib.core.events import (
    DegenerateOutputTrimmedEvent,
    LeadingJsonRecoveredEvent,
    MarkdownFenceStrippedEvent,
)
from fairlib.core.interfaces.event_bus import AbstractEventBus
from fairlib.core.limits import bounded, limit
from fairlib.modules.mal.degenerate_output import sanitize_degenerate_output
from fairlib.modules.planning.simple_react_kv import strip_chat_role_prefix



def _event_text(text: str) -> str:
    """Bound text carried on a repair event by limits.planner.max_event_text_chars."""
    return bounded(text, limit("limits", "planner", "max_event_text_chars"))

# Leading fence only (opening line + body + closing fence). Trailing text after
# the close fence is ignored so ReAct can prefer fenced JSON over trailing KV.
_LEADING_FENCE_RE = re.compile(r"^```[^\n]*\n(.*?)```", re.DOTALL)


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


def emit_leading_json_recovered(
    event_bus: Optional[AbstractEventBus],
    *,
    provider: str,
    original: str,
    retained: str,
) -> None:
    # Suppress whitespace-only deltas (e.g. trailing newline on pure JSON).
    if event_bus is None or retained == original or retained == original.strip():
        return
    event_bus.emit(
        LeadingJsonRecoveredEvent(
            provider=provider,
            original_length=len(original),
            retained_length=len(retained),
            original_text=_event_text(original),
        )
    )


def try_load_leading_json_value(
    response_text: str,
    *,
    event_bus: Optional[AbstractEventBus] = None,
    provider: str = "mal",
    emit_events: bool = True,
) -> Optional[Tuple[Any, str]]:
    """Parse the first JSON value from a leading object/array or leading fence.

    Used by ReActPlanner after a full-string JSON failure so a valid leading
    object is preferred over a trailing SimpleReAct KV block (which would
    otherwise hijack the turn via KV fallback). Handles:
    - bare {...} / [...] (with optional trailing siblings via raw_decode)
    - leading markdown json fence even when trailing text follows the close fence
    - optional leading chat role label before either shape

    Returns (parsed_value, retained_text) when a leading JSON value can be
    decoded, or None. retained_text is the literal substring used for the
    parse (not a re-serialization). Does not invoke the sanitizer path. When
    emit_events is True, emits LeadingJsonRecoveredEvent when retained text
    differs from the original response. Callers that may abandon an unusable
    leading value should pass emit_events=False and emit only after accept.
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
        if emit_events:
            emit_leading_json_recovered(
                event_bus, provider=provider, original=original, retained=candidate
            )
        return data, candidate
    except json.JSONDecodeError:
        try:
            data, end = json.JSONDecoder().raw_decode(candidate)
            retained = candidate[:end]
            if emit_events:
                emit_leading_json_recovered(
                    event_bus, provider=provider, original=original, retained=retained
                )
            return data, retained
        except (json.JSONDecodeError, ValueError):
            return None


def load_json_with_degenerate_fallback(
    response_text: str,
    *,
    sanitizer_enabled: bool,
    provider: str = "mal",
    event_bus: Optional[AbstractEventBus] = None,
) -> Tuple[Any, Optional[str]]:
    """Parse JSON from planner text, optionally retrying after degenerate trim.

    Raw text is parsed first. On JSONDecodeError, a leading chat role prefix
    (e.g. assistant) is stripped and then a whole-response markdown fence
    is unwrapped so assistant + fenced JSON recovers. JSONDecoder.raw_decode
    recovers the first JSON value so trailing sibling objects are ignored.
    Only when that still fails, and only when the sanitizer is enabled, a
    trimmed copy is attempted. Successful recovery emits
    DegenerateOutputTrimmedEvent so the intervention is auditable. When a
    whole-response fence unwrap changed the text, MarkdownFenceStrippedEvent
    fires so that rewrite is auditable too.

    Returns (data, leading_retained). leading_retained is the literal
    substring used when role-prefix strip or raw_decode discarded trailing
    content; otherwise None. This helper does not emit
    LeadingJsonRecoveredEvent - callers that may still reject the value on
    shape checks must emit only after accepting it as a plan step (same
    contract as try_load_leading_json_value(emit_events=False)).
    """
    from fairlib.core.json_utils import safe_json_loads

    unfenced = strip_markdown_fence(response_text)
    original_error: Optional[json.JSONDecodeError] = None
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
            # Always drop the role prefix from unfenced so a later sanitizer
            # bisection is not shifted by a stale assistant/user/system line.
            unfenced = role_unfenced
            if role_unfenced != role_stripped:
                fence_changed = True
            try:
                if role_unfenced.strip().startswith(
                    "{"
                ) or role_unfenced.strip().startswith("["):
                    data, recovered_retained = _loads_first_value(role_unfenced)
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
                        original_text=_event_text(unfenced),
                    )
                )

    # Fired only when a fence unwrap actually changed the parse text.
    if fence_changed and event_bus is not None:
        event_bus.emit(
            MarkdownFenceStrippedEvent(
                provider=provider,
                original_length=len(response_text),
                retained_length=len(unfenced),
                original_text=_event_text(response_text),
            )
        )
    return data, recovered_retained
