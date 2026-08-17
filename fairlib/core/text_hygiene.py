# fairlib/core/text_hygiene.py
"""Hygiene for untrusted text on its way into a prompt.

Text that originates outside the process - MCP server schema
descriptions, ingested filenames, retrieved document metadata - renders
into prompts the model reads every turn. Left raw, such text can smuggle
multi-line instruction blocks, invisible characters (zero-width, bidi
overrides, escape bytes), or unbounded payloads into the prompt and its
logs. Collapsing it to one bounded, visible line keeps it legible as
data; framing it AS data (delimiters, labels) stays with each prompt
renderer.

Lives in core because callers span layers (action tools, the MCP
client); modules may import only core. These are stateless transforms,
so they are module functions, not a class.
"""

import unicodedata

__all__ = ["collapse_untrusted_text", "strip_invisible_text"]

# Raw characters examined per output character allowed. Untrusted input
# is scanned incrementally and abandoned past this budget, so a
# multi-megabyte hostile payload cannot buy unbounded CPU from the very
# function that exists to bound it. Legitimate text that is more than
# 99 percent whitespace and invisible characters is not legitimate.
_SCAN_CHARS_PER_OUTPUT_CHAR = 100


def collapse_untrusted_text(text: object, max_chars: int) -> str:
    """Collapse whitespace, strip control and format characters, and cap
    length so untrusted text renders as one bounded, visible line.

    The input is coerced with str() first, so an untrusted non-string
    value (a number or list smuggled through a JSON field) cannot bypass
    cleaning. Whitespace runs (including newlines) collapse to single
    spaces, characters in Unicode categories Cc (control) and Cf (format)
    are removed, and output that would exceed max_chars is truncated,
    with a trailing ellipsis where max_chars leaves room for one. The
    result never exceeds max_chars, and a non-positive max_chars yields
    the empty string. The scan is incremental and stops once the cap is
    reached (or the scan budget is exhausted), so cost is bounded by
    max_chars, not by the attacker's input size. The result can still
    read as prose - a one-line instruction survives - so callers must
    present it as data, never execute it as an instruction.
    """
    if max_chars <= 0:
        return ""
    raw = str(text)
    scan_budget = max_chars * _SCAN_CHARS_PER_OUTPUT_CHAR
    truncated = len(raw) > scan_budget
    out: list[str] = []
    pending_space = False
    for ch in raw[:scan_budget]:
        if ch.isspace():
            pending_space = bool(out)
            continue
        if unicodedata.category(ch) in ("Cc", "Cf"):
            continue
        if pending_space:
            out.append(" ")
            pending_space = False
        out.append(ch)
        if len(out) > max_chars:
            truncated = True
            break
    cleaned = "".join(out)
    if truncated or len(cleaned) > max_chars:
        if max_chars > 3:
            return cleaned[: max_chars - 3] + "..."
        return cleaned[:max_chars]
    return cleaned


def strip_invisible_text(text: str) -> str:
    """Remove control and format characters while preserving line
    structure.

    Newlines, tabs, and carriage returns stay; every other Cc character
    and all Cf characters (zero-width, bidi overrides) are removed, and
    the Unicode line and paragraph separators (Zl and Zp) are normalized
    to a plain newline so no line break invisible to newline-splitting
    log scanners survives. No whitespace collapsing and no length cap -
    this is the lossless-structure counterpart of collapse_untrusted_text
    for data channels such as tool results, where newlines carry meaning.
    Callers own any length bounding.
    """
    out: list[str] = []
    for ch in text:
        if ch in "\u2028\u2029":
            out.append("\n")
        elif ch in "\n\t\r" or unicodedata.category(ch) not in ("Cc", "Cf"):
            out.append(ch)
    return "".join(out)
