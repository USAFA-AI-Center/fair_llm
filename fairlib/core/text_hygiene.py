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

__all__ = ["collapse_untrusted_text", "log_safe", "strip_invisible_text"]

# Default length bound for a log record built from untrusted-derived text.
# A log line is a debug trace, not the prompt, so it does not need the full
# tool-result budget; this keeps a hostile result from flooding the log
# while leaving room for a useful trace.
_DEFAULT_LOG_MAX_CHARS = 4096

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
    "\u2060-\u206f\u3164\ufe00-\ufe0f\ufeff\uffa0\ufff0-\ufffb"
    "\U000110bd\U000110cd\U00013430-\U0001345f\U0001bca0-\U0001bcaf"
    "\U0001d173-\U0001d17a\U000e0000-\U000e0fff]"
)

# The complete Unicode Default_Ignorable_Code_Point property, as ranges.
# These render to nothing yet survive as bytes, which is exactly the
# smuggling channel this module closes: the variation selectors
# (U+FE00-U+FE0F and the U+E0100-U+E01EF supplement) are the documented
# alphabet of the "invisible ink" byte-encoding technique. The property is
# deliberately taken WHOLE, including its reserved (unassigned, category Cn)
# code points - U+2065, U+FFF0-U+FFF8, and the gaps in the U+E0000-U+E0FFF
# tag/variation-selector plane - because Unicode reserves those ranges
# precisely so any future assignment there is guaranteed zero-width; a
# category check for Cc/Cf alone misses every Cn one and a hand-picked
# subset misses the rest, both of which reopen the channel. Stripped
# alongside Cc and Cf rather than the whole Mn/Lo/Cn categories, so ordinary
# combining marks and assigned letters keep their fidelity. An exhaustive
# test pins this set against the published property for the running Unicode
# version. Update it when unicodedata.unidata_version advances.
_DEFAULT_IGNORABLE = frozenset(
    chr(cp)
    for lo, hi in (
        (0x00AD, 0x00AD),
        (0x034F, 0x034F),
        (0x061C, 0x061C),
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
        (0xFFF0, 0xFFF8),
        (0x1BCA0, 0x1BCA3),
        (0x1D173, 0x1D17A),
        (0xE0000, 0xE0FFF),
    )
    for cp in range(lo, hi + 1)
)


def _is_invisible(ch: str) -> bool:
    """Whether ch is an invisible character both public helpers remove: a
    Cc or Cf character, or a Default_Ignorable character that renders to
    nothing while being neither Cc nor Cf (a variation selector, the
    combining grapheme joiner, a script filler, or a reserved code point in
    a Default_Ignorable block). Newline, tab, and carriage return are Cc but
    are kept by callers before this test is reached.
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
    whitespace padding, however long, never forces a false truncation mark.
    The truncation mark is best-effort under the CPU bound below: a scan
    budget saturated by invisible-character padding is treated as truncated
    even if nothing visible followed, and visible content buried past more
    than a further budget of padding may go unmarked - correctness of the
    mark is never bought at the cost of the length bound. When no visible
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
    # Mark truncation when real content is abandoned past the budget. Two
    # signals, both bounded: the input ran past the budget AND its prefix
    # stayed full after trailing whitespace was removed (len(raw) ==
    # scan_budget saturated the budget, so more follows), or a visible
    # character survives in a bounded peek just past the budget. The
    # len(source) > scan_budget guard is load-bearing: without it an input
    # whose length is exactly the budget and ends in a visible character
    # saturates raw and would fabricate an ellipsis on complete content.
    # Pure trailing whitespace leaves both signals false, so padding never
    # forces a mark. The within-budget overflow case is caught by the loop
    # below. A payload that buries visible content beyond a further whole
    # budget of padding is degenerate (>99 percent whitespace, which this
    # function treats as illegitimate) and may under-mark; the length bound
    # is never traded for that tail.
    peek = source[scan_budget : scan_budget * 2]
    truncated = (len(source) > scan_budget and len(raw) == scan_budget) or any(
        not ch.isspace() and not _is_invisible(ch) for ch in peek
    )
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


def log_safe(text: object, max_chars: int = _DEFAULT_LOG_MAX_CHARS) -> str:
    """Render untrusted-derived text safe to embed in one log record.

    The log is a different sink from the prompt with a different threat.
    A tool result keeps its newlines for the model (strip_invisible_text
    preserves line structure for the data channel), but those same
    newlines, carriage returns, and control characters let content
    authored by an MCP server or an ingested document forge a whole log
    line - a spoofed timestamp and level a scraper or a human reads as a
    genuine framework record (log injection). This is the log channel's own
    hygiene point: it collapses the text to one bounded visible line, the
    same transform collapse_untrusted_text applies for the prompt, so a
    caller interpolating tool- or document-derived text into logger.*
    cannot be turned into a log-forgery channel. Kept a distinct name so
    the log call sites read as deliberately sanitized and so log-channel
    hygiene can diverge from the prompt's in one place if it ever needs to.
    """
    return collapse_untrusted_text(text, max_chars)
