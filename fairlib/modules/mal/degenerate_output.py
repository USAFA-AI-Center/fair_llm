"""Detect and trim degenerate duplicated model output."""

from __future__ import annotations

_MIN_RETAINED_CHARS = 32


def _normalize_half(first: str, second: str) -> tuple[str, str]:
    """Strip whitespace and common boundary punctuation before comparing halves."""
    left = first.strip()
    right = second.strip()
    while left and left[-1] in ",;:":
        left = left[:-1].rstrip()
    while right and right[0] in ",;:":
        right = right[1:].lstrip()
    return left, right


def _trim_once(text: str) -> str:
    """Trim one layer of adjacent exact self-duplication, if present."""
    if not text:
        return text

    stripped = text.strip()
    if len(stripped) < _MIN_RETAINED_CHARS * 2:
        return text

    half = len(stripped) // 2
    if half < _MIN_RETAINED_CHARS:
        return text

    first = stripped[:half]
    second = stripped[half:]
    left, right = _normalize_half(first, second)
    if left == right and len(left) >= _MIN_RETAINED_CHARS:
        return left

    return text


def sanitize_degenerate_output(text: str) -> str:
    """Trim adjacent exact self-duplication in a weak-model completion."""
    if not text:
        return text

    current = text
    while True:
        cleaned = _trim_once(current)
        if cleaned == current:
            return current
        current = cleaned
