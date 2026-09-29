"""JSON recovery helpers for planner text (fence, role prefix, first-value read)."""

from __future__ import annotations

import json
from typing import Any, Optional, Tuple

from fairlib.core.events import (
    DegenerateOutputTrimmedEvent,
    LeadingJsonRecoveredEvent,
    MarkdownFenceStrippedEvent,
)
from fairlib.core.interfaces.event_bus import AbstractEventBus
from fairlib.core.json_utils import (
    NO_ESCAPE_MIX,
    EscapeMix,
    read_first_json_value,
    read_json_value,
    read_leading_json,
    strip_markdown_fence,
)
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
    """try_load_leading_json without the escape mix: (parsed_value, retained_text) or None."""
    loaded = try_load_leading_json(
        response_text, event_bus=event_bus, provider=provider, emit_events=emit_events
    )
    return None if loaded is None else (loaded[0], loaded[1])


def try_load_leading_json(
    response_text: str,
    *,
    event_bus: Optional[AbstractEventBus] = None,
    provider: str = "mal",
    emit_events: bool = True,
) -> Optional[Tuple[Any, str, EscapeMix]]:
    """Parse the first JSON value from a leading object, array, or fence.

    Used after a full-string JSON failure so a valid leading object is
    preferred over a trailing KV block. Accepts a bare object or array
    with optional trailing siblings, a leading markdown fence with
    trailing text after it, and an optional chat role label before either.

    The read is lenient (read_leading_json: a raw newline inside a string
    and an invalid backslash escape are accepted, a repeated key is
    refused). Returns (parsed_value, retained_text, escapes), where
    retained_text is the model's own text the value was read from, never
    its sanitized form, and escapes is where the read mixed literal
    backslashes with decoded escapes (EscapeMix), or None when no leading
    value parses. When emit_events is True, LeadingJsonRecoveredEvent fires
    when the retained text differs from the original; callers that may
    abandon the value pass emit_events=False and emit only after accepting
    it.
    """
    original = response_text
    candidate = strip_chat_role_prefix(response_text)
    try:
        data, retained, escapes = read_leading_json(candidate)
    except json.JSONDecodeError:
        return None
    if emit_events:
        emit_leading_json_recovered(
            event_bus, provider=provider, original=original, retained=retained
        )
    return data, retained, escapes


def load_json_with_degenerate_fallback(
    response_text: str,
    *,
    sanitizer_enabled: bool,
    provider: str = "mal",
    event_bus: Optional[AbstractEventBus] = None,
) -> Tuple[Any, Optional[str]]:
    """load_json_response without the escape mix: (data, leading_retained)."""
    data, leading_retained, _ = load_json_response(
        response_text,
        sanitizer_enabled=sanitizer_enabled,
        provider=provider,
        event_bus=event_bus,
    )
    return data, leading_retained


def load_json_response(
    response_text: str,
    *,
    sanitizer_enabled: bool,
    provider: str = "mal",
    event_bus: Optional[AbstractEventBus] = None,
) -> Tuple[Any, Optional[str], EscapeMix]:
    """Parse JSON from planner text, optionally retrying after degenerate trim.

    Raw text is parsed first. On failure, a leading chat role prefix is
    stripped and a whole-response markdown fence is unwrapped, and the
    first-value read (read_first_json_value) recovers the first JSON value
    so trailing siblings are ignored. Only when that still fails, and only when the sanitizer is
    enabled, a trimmed copy is attempted; success emits
    DegenerateOutputTrimmedEvent. A fence unwrap that changed the text
    emits MarkdownFenceStrippedEvent.

    Returns (data, leading_retained, escapes), where leading_retained is
    the model's own text the value was read from when trailing content was
    discarded (never its sanitized form), else None, and escapes is where
    the lenient read mixed literal backslashes with decoded escapes
    (EscapeMix), so a planner can refuse a tool call whose tool_input
    mixes them while a final answer keeps the lenient read. A value the core
    decoder refuses (a repeated key, nesting too deep, a number too long)
    raises its PlannerParseError. This helper does not emit
    LeadingJsonRecoveredEvent; callers emit it after accepting the value as
    a plan step.
    """
    unfenced = strip_markdown_fence(response_text)
    original_error: Optional[json.JSONDecodeError] = None
    fence_changed = unfenced != response_text
    recovered_retained: Optional[str] = None
    escapes = NO_ESCAPE_MIX

    try:
        data, escapes = read_json_value(unfenced.strip())
    except json.JSONDecodeError as exc:
        original_error = exc
        data = None

        # Role prefix first, then whole-response fence: a fenced block
        # behind a role line only starts with a fence once the role line is
        # dropped. The first-value read runs only after a real role-prefix
        # strip so bare fenced duplicates still reach the degenerate-output
        # sanitizer.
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
                    data, recovered_retained, escapes = read_first_json_value(
                        role_unfenced
                    )
            except json.JSONDecodeError:
                data = None
        else:
            # The fence is already unwrapped; try a role strip on it. No
            # first-value read here, which would bypass the degenerate-output
            # sanitizer for duplicated objects inside one fence.
            role_on_unfenced = strip_chat_role_prefix(unfenced).strip()
            if role_on_unfenced != unfenced.strip() and (
                role_on_unfenced.startswith("{") or role_on_unfenced.startswith("[")
            ):
                try:
                    data, recovered_retained, escapes = read_first_json_value(
                        role_on_unfenced
                    )
                except json.JSONDecodeError:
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
                data, recovered_retained, escapes = read_first_json_value(
                    cleaned_unfenced
                )
            except json.JSONDecodeError:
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
    return data, recovered_retained, escapes
