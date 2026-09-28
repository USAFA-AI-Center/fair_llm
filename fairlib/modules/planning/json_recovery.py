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


def event_text(text: str) -> str:
    """Bound text carried on a planner repair event.

    The bound is limits.planner.max_event_text_chars (0 = unlimited); a cut
    ends in the cut marker. Every planner that emits recovered or repaired
    text on an event uses this one helper.
    """
    return bounded(text, limit("limits", "planner", "max_event_text_chars"))


# Raw control characters (a literal newline or tab) inside a string are
# accepted, as safe_json_loads accepts them in a JSON response.
_STRING_LITERAL_DECODER = json.JSONDecoder(strict=False)


def json_string_literal_end(text: str) -> Optional[int]:
    """The index just past the JSON string literal text opens with, or None.

    text must start with a double quote; a backslash escapes the character
    after it. None means the literal is not closed within text. The escapes
    themselves are not checked here; json_string_literal_text decodes.
    """
    index = 1
    while index < len(text):
        char = text[index]
        if char == "\\":
            index += 2
            continue
        if char == '"':
            return index + 1
        index += 1
    return None


def json_string_literal_text(text: str) -> Optional[str]:
    """The decoded text when text is exactly one complete JSON string literal, else None.

    Surrounding whitespace is ignored. Anything else - a string that merely
    contains quotes, opens with a quoted word followed by more text, holds
    two literals, is unterminated, carries an invalid escape, or decodes to
    a lone surrogate that cannot be encoded - is not a literal. The value is
    decoded once: a literal whose text is itself quoted keeps its inner
    quotes.
    """
    candidate = text.strip()
    if len(candidate) < 2 or candidate[0] != '"' or candidate[-1] != '"':
        return None
    try:
        value, end = _STRING_LITERAL_DECODER.raw_decode(candidate)
    except ValueError:
        # json.JSONDecodeError is a ValueError subclass.
        return None
    if end != len(candidate) or not isinstance(value, str):
        return None
    try:
        value.encode("utf-8")
    except UnicodeEncodeError:
        return None
    return value


# Leading fence only (opening line + body + closing fence). Trailing text after
# the close fence is ignored so ReAct can prefer fenced JSON over trailing KV.
_LEADING_FENCE_RE = re.compile(r"^```[^\n]*\n(.*?)```", re.DOTALL)


def strip_markdown_fence(text: str) -> str:
    """Unwrap a response that is a single markdown code fence.

    Small local models often fence an otherwise conformant JSON object.
    Unwrapping applies only when the whole response is one fenced block
    with an opening-fence line, content, and a closing fence; anything
    else is returned unchanged. Callers that parse the unwrapped text
    emit MarkdownFenceStrippedEvent.
    """
    stripped = text.strip()
    if not stripped.startswith("```") or not stripped.endswith("```"):
        return text
    inner = stripped[3:-3]
    first_newline = inner.find("\n")
    if first_newline == -1:
        return text
    # The opening-fence line, with or without a language tag, is dropped.
    return inner[first_newline + 1 :]


def extract_leading_markdown_fence(text: str) -> Optional[str]:
    """Return the inner text of a leading markdown fence, else None.

    Unlike strip_markdown_fence, trailing content after the closing fence
    is allowed, so a fenced JSON object is recoverable when the model also
    appends KV scaffolding.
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
    # Whitespace-only deltas, such as a trailing newline, are not recovery.
    if event_bus is None or retained == original or retained == original.strip():
        return
    event_bus.emit(
        LeadingJsonRecoveredEvent(
            provider=provider,
            original_length=len(original),
            retained_length=len(retained),
            original_text=event_text(original),
        )
    )


def try_load_leading_json_value(
    response_text: str,
    *,
    event_bus: Optional[AbstractEventBus] = None,
    provider: str = "mal",
    emit_events: bool = True,
) -> Optional[Tuple[Any, str]]:
    """Parse the first JSON value from a leading object, array, or fence.

    Used after a full-string JSON failure so a valid leading object is
    preferred over a trailing KV block. Accepts a bare object or array
    with optional trailing siblings, a leading markdown fence with
    trailing text after it, and an optional chat role label before either.

    Returns (parsed_value, retained_text), where retained_text is the
    literal substring parsed, or None. Does not invoke the sanitizer.
    When emit_events is True, LeadingJsonRecoveredEvent fires when the
    retained text differs from the original; callers that may abandon the
    value pass emit_events=False and emit only after accepting it.
    """
    from fairlib.core.json_utils import safe_json_loads

    original = response_text
    candidate = strip_chat_role_prefix(response_text).strip()
    fenced_inner = extract_leading_markdown_fence(candidate)
    if fenced_inner is not None:
        candidate = fenced_inner.strip()
    else:
        # Whole-response fence with no trailing text.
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
            data, end = json.JSONDecoder(strict=False).raw_decode(candidate)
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

    Raw text is parsed first. On failure, a leading chat role prefix is
    stripped and a whole-response markdown fence is unwrapped, and
    raw_decode recovers the first JSON value so trailing siblings are
    ignored. Only when that still fails, and only when the sanitizer is
    enabled, a trimmed copy is attempted; success emits
    DegenerateOutputTrimmedEvent. A fence unwrap that changed the text
    emits MarkdownFenceStrippedEvent.

    Returns (data, leading_retained), where leading_retained is the
    literal substring parsed when trailing content was discarded, else
    None. This helper does not emit LeadingJsonRecoveredEvent; callers
    emit it after accepting the value as a plan step.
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
            decoder = json.JSONDecoder(strict=False)
            data, end = decoder.raw_decode(text)
            return data, text[:end]

    try:
        data = _loads(unfenced)
    except json.JSONDecodeError as exc:
        original_error = exc
        data = None

        # Role prefix first, then whole-response fence: a fenced block
        # behind a role line only starts with a fence once the role line is
        # dropped. raw_decode runs only after a real role-prefix strip so
        # bare fenced duplicates still reach the sanitizer.
        role_stripped = strip_chat_role_prefix(response_text).strip()
        role_changed = role_stripped != response_text.strip()
        if role_changed:
            role_unfenced = strip_markdown_fence(role_stripped)
            # Drop the role prefix from unfenced so a later sanitizer pass
            # is not shifted by a stale role line.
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
            # The fence is already unwrapped; try a role strip on it. No
            # raw_decode here, which would bypass sanitizer recovery for
            # duplicated objects inside one fence.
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
                        original_text=event_text(unfenced),
                    )
                )

    # Fired only when a fence unwrap actually changed the parse text.
    if fence_changed and event_bus is not None:
        event_bus.emit(
            MarkdownFenceStrippedEvent(
                provider=provider,
                original_length=len(response_text),
                retained_length=len(unfenced),
                original_text=event_text(response_text),
            )
        )
    return data, recovered_retained
