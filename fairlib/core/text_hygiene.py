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

import re
import unicodedata

__all__ = ["collapse_untrusted_text", "strip_invisible_text"]

# Fast-path detector for strip_invisible_text: matches any character the
# per-character loop below might act on (Cc other than newline, tab, and
# carriage return; Cf; the Zl/Zp separators). The ranges are a deliberate
# SUPERSET of those categories (unassigned neighbors included), so a miss
# proves the text needs no work and skips the Python-level loop; a false
# positive merely takes the slow path. An exhaustive conformance test
# pins this superset against the running unicodedata tables.
_ACTIONABLE_RE = re.compile(
    "[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f"
    "\u00ad\u0600-\u0605\u061c\u06dd\u070f\u0890-\u089f\u08e2"
    "\u180e\u200b-\u200f\u2028-\u202e\u2060-\u206f\ufeff"
    "\ufff9-\ufffb"
    "\U000110bd\U000110cd\U00013430-\U0001345f\U0001bca0-\U0001bcaf"
    "\U0001d173-\U0001d17a\U000e0000-\U000e00ff]"
)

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
    the empty string. Trailing whitespace is stripped before the scan so
    padding cannot force a false truncation mark. When no visible
    character survives cleaning the result is the empty string, never a
    bare ellipsis, so callers' emptiness guards hold. For a string input
    the scan is incremental and stops once the cap is reached (or the scan
    budget is exhausted), so scan cost is bounded by max_chars, not by the
    input length. A non-string is first coerced with str(), whose cost is
    proportional to the size of that already-materialized value (a parsed
    JSON value is already in memory upstream); only the string path carries
    the input-independent bound. The result can still read as prose - a
    one-line instruction survives - so callers must present it as data,
    never execute it as an instruction.
    """
    if max_chars <= 0:
        return ""
    # rstrip before the length check so trailing padding cannot force a
    # false truncation mark; a str input skips a redundant re-coercion.
    raw = (text if isinstance(text, str) else str(text)).rstrip()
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
    if not cleaned:
        # Nothing visible survived; an ellipsis alone would fabricate
        # content and defeat downstream emptiness guards.
        return ""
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
    log scanners survives. Removing ALL of Cf is a deliberate
    security-over-fidelity tradeoff: it also drops the zero-width
    joiner and non-joiner, degrading joiner-dependent scripts (Persian,
    Arabic, Hindi) and ZWJ emoji sequences, because any allowlisted
    invisible character could be planted inside a token to dodge
    downstream pattern checks such as forged-banner detection. Line
    structure is preserved but the transform is NOT lossless. No
    whitespace collapsing and no length cap - this is the
    structure-preserving counterpart of collapse_untrusted_text for
    data channels such as tool results, where newlines carry meaning.
    Callers own any length bounding.
    """
    if not _ACTIONABLE_RE.search(text):
        return text
    out: list[str] = []
    for ch in text:
        if ch in "\u2028\u2029":
            out.append("\n")
        elif ch in "\n\t\r" or unicodedata.category(ch) not in ("Cc", "Cf"):
            out.append(ch)
    return "".join(out)
