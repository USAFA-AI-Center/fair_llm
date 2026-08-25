# fairlib/core/text_hygiene.py
"""Cleaning for untrusted text on its way into a prompt or a log.

Text from outside the process (MCP tool descriptions, ingested filenames,
retrieved document metadata, tool results) can carry invisible characters,
multi-line instruction blocks, or unbounded length. Two transforms cover
the two channels: collapse_untrusted_text renders a prompt line, and
strip_invisible_text cleans a data body while keeping its line structure.
Both are off unless enabled under text_hygiene in settings.yml; log_safe
is the log channel's transform and is applied by the safe_logs switch.
"""

import re
from typing import Optional

from fairlib.core.limits import limit, switch

__all__ = ["collapse_untrusted_text", "log_safe", "strip_invisible_text"]

# Every code point the transforms remove, as inclusive ranges: Unicode
# category Cc (control) except newline, tab, and carriage return; category
# Cf (format: zero-width, bidi overrides); and the Default_Ignorable
# property, which adds variation selectors, fillers, the combining grapheme
# joiner, and reserved code points inside those blocks. The Default_Ignorable
# part is taken whole because Unicode reserves those gaps for future
# invisible characters. Generated for unidata_version 15.0.0; a test pins it
# against the interpreter's tables.
_INVISIBLE_RANGES: tuple[tuple[int, int], ...] = (
    (0x0000, 0x0008),
    (0x000B, 0x000C),
    (0x000E, 0x001F),
    (0x007F, 0x009F),
    (0x00AD, 0x00AD),
    (0x034F, 0x034F),
    (0x0600, 0x0605),
    (0x061C, 0x061C),
    (0x06DD, 0x06DD),
    (0x070F, 0x070F),
    (0x0890, 0x0891),
    (0x08E2, 0x08E2),
    (0x115F, 0x1160),
    (0x17B4, 0x17B5),
    (0x180B, 0x180F),
    (0x200B, 0x200F),
    (0x202A, 0x202E),
    (0x2060, 0x206F),
    (0x3164, 0x3164),
    (0xFE00, 0xFE0F),
    (0xFEFF, 0xFEFF),
    (0xFFA0, 0xFFA0),
    (0xFFF0, 0xFFFB),
    (0x110BD, 0x110BD),
    (0x110CD, 0x110CD),
    (0x13430, 0x1343F),
    (0x1BCA0, 0x1BCA3),
    (0x1D173, 0x1D17A),
    (0xE0000, 0xE0FFF),
)

_INVISIBLE: frozenset[str] = frozenset(
    chr(cp) for lo, hi in _INVISIBLE_RANGES for cp in range(lo, hi + 1)
)

# The same table as one regex character class, so a clean string is
# detected and cleaned at C speed.
_INVISIBLE_RE = re.compile(
    "[" + "".join(f"\\U{lo:08X}-\\U{hi:08X}" for lo, hi in _INVISIBLE_RANGES) + "]"
)

# Unicode line and paragraph separators render as line breaks but hide from
# newline-based scanners; they normalize to a plain newline.
_LINE_SEPARATOR_RE = re.compile("[  ]")


def _is_invisible(ch: str) -> bool:
    """Whether ch is a character the transforms remove."""
    return ch in _INVISIBLE


def _truncate(text: str, max_chars: Optional[int]) -> str:
    """Bound text to max_chars with a trailing ellipsis; 0 or None is unbounded."""
    if not max_chars or max_chars <= 0 or len(text) <= max_chars:
        return text
    if max_chars > 3:
        return text[: max_chars - 3] + "..."
    return text[:max_chars]


def _one_line(text: str) -> str:
    """Remove invisible characters and collapse all whitespace to single spaces."""
    return " ".join(_INVISIBLE_RE.sub("", text).split())


def collapse_untrusted_text(text: object, max_chars: Optional[int]) -> str:
    """Render untrusted text as one bounded line for a prompt.

    The input is coerced with str() so a non-string smuggled through a JSON
    field is still handled. When text_hygiene.collapse_untrusted is on,
    whitespace runs (including newlines) collapse to single spaces and
    invisible characters are removed. The result is then bounded to
    max_chars with a trailing ellipsis; a max_chars of 0 or None leaves it
    unbounded. The result can still read as prose, so callers present it
    as data, never as an instruction.
    """
    source = text if isinstance(text, str) else str(text)
    if switch("text_hygiene", "collapse_untrusted"):
        source = _one_line(source)
    return _truncate(source, max_chars)


def strip_invisible_text(text: str) -> str:
    """Remove invisible characters from a data body, keeping line structure.

    Newlines, tabs, and carriage returns stay; every other Cc character, all
    Cf characters, and the Default_Ignorable characters are removed, and the
    Unicode line and paragraph separators become plain newlines. Removing
    the zero-width joiner and non-joiner degrades joiner-dependent scripts
    and ZWJ emoji, a deliberate trade for closing the invisible-character
    channel. Does nothing unless text_hygiene.strip_invisible is on. No
    length bound; callers own that.
    """
    if not switch("text_hygiene", "strip_invisible"):
        return text
    if not _INVISIBLE_RE.search(text) and not _LINE_SEPARATOR_RE.search(text):
        return text
    return _INVISIBLE_RE.sub("", _LINE_SEPARATOR_RE.sub("\n", text))


def log_safe(text: object, max_chars: Optional[int] = None) -> str:
    """Render untrusted text as one bounded line for a log record.

    A newline inside tool- or document-authored text would otherwise start
    a second log line that reads as a genuine framework record. The text is
    always collapsed to one visible line; the bound is max_chars when given,
    else limits.logging.max_record_chars (0 = unbounded). The safe_logs
    switch applies this to every fairlib log record automatically.
    """
    source = text if isinstance(text, str) else str(text)
    cap = (
        max_chars
        if max_chars is not None
        else limit("limits", "logging", "max_record_chars")
    )
    return _truncate(_one_line(source), cap)
