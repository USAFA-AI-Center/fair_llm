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
# carriage return; Cf; the Zl/Zp separators; and the Default_Ignorable
# characters that fall outside those categories - see _DEFAULT_IGNORABLE).
# The ranges are a deliberate SUPERSET of those characters (unassigned
# neighbors included), so a miss proves the text needs no work and skips
# the Python-level loop; a false positive merely takes the slow path. An
# exhaustive conformance test pins this superset against the running
# unicodedata tables.
_ACTIONABLE_RE = re.compile(
    "[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f"
    "\u00ad\u034f\u0600-\u0605\u061c\u06dd\u070f\u0890-\u089f\u08e2"
    "\u115f\u1160\u17b4\u17b5\u180b-\u180f\u200b-\u200f\u2028-\u202e"
    "\u2060-\u206f\u3164\ufe00-\ufe0f\ufeff\uffa0\ufff9-\ufffb"
    "\U000110bd\U000110cd\U00013430-\U0001345f\U0001bca0-\U0001bcaf"
    "\U0001d173-\U0001d17a\U000e0000-\U000e01ef]"
)

# Default_Ignorable_Code_Point characters that Unicode classifies outside
# Cc and Cf, so a category check alone misses them. They render to nothing
# yet survive as bytes, which is exactly the smuggling channel the Cf strip
# exists to close: the variation selectors (U+FE00-U+FE0F and the
# U+E0100-U+E01EF supplement) are the documented alphabet of the Unicode
# "invisible ink" byte-encoding technique, and the rest are equally
# invisible joiners and fillers. These are stripped alongside Cc and Cf
# rather than the whole Mn or Lo categories, so ordinary combining marks
# and letters keep their fidelity. This extends the security-over-fidelity
# stance the docstrings already take for the zero-width joiner and
# non-joiner to every zero-width character, not just the Cf ones.
_DEFAULT_IGNORABLE = frozenset(
    chr(cp)
    for lo, hi in (
        (0x034F, 0x034F),
        (0x115F, 0x1160),
        (0x17B4, 0x17B5),
        (0x180B, 0x180D),
        (0x180F, 0x180F),
        (0x3164, 0x3164),
        (0xFE00, 0xFE0F),
        (0xFFA0, 0xFFA0),
        (0xE0100, 0xE01EF),
    )
    for cp in range(lo, hi + 1)
)


def _is_invisible(ch: str) -> bool:
    """Whether ch is an invisible character both public helpers remove: a
    Cc or Cf character, or a Default_Ignorable character that renders to
    nothing while being neither Cc nor Cf (a variation selector, the
    combining grapheme joiner, a script filler). Newline, tab, and carriage
    return are Cc but are kept by callers before this test is reached.
    """
    return unicodedata.category(ch) in ("Cc", "Cf") or ch in _DEFAULT_IGNORABLE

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
    plus the Default_Ignorable characters that fall outside them (variation
    selectors and the like, see _is_invisible) are removed, and output that
    would exceed max_chars is truncated,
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
    source = text if isinstance(text, str) else str(text)
    scan_budget = max_chars * _SCAN_CHARS_PER_OUTPUT_CHAR
    # rstrip only the bounded prefix, never the whole input. str.rstrip
    # copies the entire unstripped span, so stripping a multi-megabyte
    # hostile string would cost time proportional to its length - the
    # unbounded-CPU vector this budget exists to deny. Padding past the
    # budget is trailing whitespace this scan would collapse anyway.
    raw = source[:scan_budget].rstrip()
    # A truncation mark is due only when real content is dropped: the input
    # ran past the budget and the bounded prefix ended in content rather
    # than the padding rstrip removed. Trailing whitespace shrinks raw below
    # the budget, so it can never force a false mark.
    truncated = len(source) > scan_budget and len(raw) == scan_budget
    out: list[str] = []
    pending_space = False
    for ch in raw:
        if ch.isspace():
            pending_space = bool(out)
            continue
        if _is_invisible(ch):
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

    Newlines, tabs, and carriage returns stay; every other Cc character,
    all Cf characters (zero-width, bidi overrides), and the
    Default_Ignorable characters that fall outside Cc and Cf (variation
    selectors, the combining grapheme joiner, script fillers - see
    _is_invisible) are removed, and the Unicode line and paragraph
    separators (Zl and Zp) are normalized to a plain newline so no line
    break invisible to newline-splitting log scanners survives. Removing
    ALL of Cf and every zero-width Default_Ignorable is a deliberate
    security-over-fidelity tradeoff: it also drops the zero-width
    joiner and non-joiner, degrading joiner-dependent scripts (Persian,
    Arabic, Hindi) and ZWJ emoji sequences, because any allowlisted
    invisible character could be planted inside a token to dodge
    downstream pattern checks such as forged-banner detection. Variation
    selectors are the alphabet of the Unicode invisible-ink byte encoding,
    so leaving them in would reopen that smuggling channel. Line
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
        elif ch in "\n\t\r" or not _is_invisible(ch):
            out.append(ch)
    return "".join(out)
