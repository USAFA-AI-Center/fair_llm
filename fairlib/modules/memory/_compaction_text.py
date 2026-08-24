# fairlib.modules.memory/_compaction_text.py
"""
Shared hygiene for untrusted text that compaction reinjects into memory.

Two compaction paths turn external text into prompt-facing Messages: the
LLM-generated summary body (model output) and re-grounded artifact bodies
(file content read from disk). Both are untrusted data channels and both
are framed by banner lines that the model reads as framework-emitted
structure. This module is the single owner of that banner vocabulary and
of the cleaning every such body passes through, so a sink cannot drift
from the neutralizer that protects it.

Cleaning order is load-bearing: invisible characters are stripped BEFORE
banner matching so a banner split with zero-width characters reconstitutes
to plain text and is then neutralized, rather than slipping past the match
and rendering as a genuine banner once the model tokenizes it.

Scope of the neutralizer, stated plainly: it rewrites the exact banner
phrases in any bar run drawn from Unicode dash punctuation and in their
ASCII spelling variants (British spelling, an inserted article, a plural).
It does not attempt letter confusables, paraphrase, or prose that merely
claims to be a boundary. Model-facing visual forgery is unbounded and no
library transform closes it; the framework's own summary and re-ground
detection keys on Message metadata, never on this text, so the neutralizer
is defense in depth for the model's reading, not a security boundary.
"""

from __future__ import annotations

import re

from fairlib.core.text_hygiene import strip_invisible_text

__all__ = [
    "RE_GROUND_BANNER_CLOSE",
    "RE_GROUND_BANNER_OPEN_PREFIX",
    "SUMMARY_BANNER_CLOSE",
    "SUMMARY_BANNER_OPEN",
    "clean_untrusted_body",
    "neutralize_compaction_banners",
    "scrub_untrusted_body",
]

# Banner lines that frame a compacted summary in the reinjected exchange.
SUMMARY_BANNER_OPEN = "--- Start of Summarized Conversation ---"
SUMMARY_BANNER_CLOSE = "--- End of Summarized Conversation ---"

# Banner lines that frame a re-grounded artifact body. The opening banner
# carries the artifact name after the prefix, so only the prefix is fixed.
RE_GROUND_BANNER_OPEN_PREFIX = "--- Re-grounded artifact"
RE_GROUND_BANNER_CLOSE = "--- End re-grounded artifact ---"

# Unicode general category Pd (dash punctuation) for unidata_version 15.0.0,
# vendored as inclusive ranges the same way core.text_hygiene vendors the
# Default_Ignorable property, so the bar-run class is derived from the
# Unicode property rather than hand-picked. A test compares this table to
# unicodedata so it cannot silently fall behind the interpreter's tables.
_DASH_PUNCTUATION_RANGES: tuple[tuple[int, int], ...] = (
    (0x002D, 0x002D),
    (0x058A, 0x058A),
    (0x05BE, 0x05BE),
    (0x1400, 0x1400),
    (0x1806, 0x1806),
    (0x2010, 0x2015),
    (0x2E17, 0x2E17),
    (0x2E1A, 0x2E1A),
    (0x2E3A, 0x2E3B),
    (0x2E40, 0x2E40),
    (0x2E5D, 0x2E5D),
    (0x301C, 0x301C),
    (0x3030, 0x3030),
    (0x30A0, 0x30A0),
    (0xFE31, 0xFE32),
    (0xFE58, 0xFE58),
    (0xFE63, 0xFE63),
    (0xFF0D, 0xFF0D),
    (0x10EAD, 0x10EAD),
)

# Characters outside Pd that render as a horizontal bar: MINUS SIGN and the
# light and heavy box-drawing horizontals.
_BAR_LOOKALIKES: tuple[int, ...] = (0x2212, 0x2500, 0x2501)

_DASH_CHARS: frozenset[str] = frozenset(
    chr(cp) for lo, hi in _DASH_PUNCTUATION_RANGES for cp in range(lo, hi + 1)
) | frozenset(chr(cp) for cp in _BAR_LOOKALIKES)

# One regex character class covering every bar character above. Used as a
# class, not as a fold, so dashes in ordinary prose are left alone.
_DASH = "[" + "".join(re.escape(ch) for ch in sorted(_DASH_CHARS)) + "]"

# A banner bar run. Bounded (a real banner has exactly three bars) so a body
# that is nothing but dashes, such as a long markdown rule, scans in linear
# time instead of backtracking quadratically at every offset.
_BAR = _DASH + "{2,10}"

_SUMMARIZED = r"(?:the\s+)?summari[sz]ed\s+conversations?"
_RE_GROUNDED = r"re\s*" + _DASH + r"?\s*grounded\s+artifacts?"

# Untrusted text that spells one of the banners is rewritten to a
# hyphen-joined phrase with no bar run, so it can no longer read as a
# framework-emitted boundary. Matching is case-insensitive and tolerant of
# stretched whitespace; the close forms come first so the open-prefix
# pattern cannot split them. The rewrite is lossy on purpose: a legitimate
# file that quotes a banner loses its bars.
_BANNER_REWRITES: tuple[tuple[re.Pattern[str], str], ...] = (
    (
        re.compile(_BAR + r"\s*start\s+of\s+" + _SUMMARIZED + r"\s*" + _BAR, re.I),
        "Start-of-Summarized-Conversation",
    ),
    (
        re.compile(_BAR + r"\s*end\s+of\s+" + _SUMMARIZED + r"\s*" + _BAR, re.I),
        "End-of-Summarized-Conversation",
    ),
    (
        re.compile(
            _BAR + r"\s*end\s+(?:of\s+)?(?:the\s+)?" + _RE_GROUNDED + r"\s*" + _BAR,
            re.I,
        ),
        "End-re-grounded-artifact",
    ),
    (
        re.compile(_BAR + r"\s*" + _RE_GROUNDED, re.I),
        "Re-grounded-artifact",
    ),
)

# Second pass: bars and horizontal whitespace touching a rewritten phrase are
# absorbed into single spaces, so stray bars an attacker places next to the
# banner cannot recombine with the rewrite into a new bar-framed line. The
# pass is a fixed point: applying the neutralizer twice yields the same text.
_REWRITTEN = "|".join(re.escape(token) for _, token in _BANNER_REWRITES)
_ABSORB = re.compile(
    "(?:" + _DASH + r"|[ \t]){0,20}(" + _REWRITTEN + r")(?:" + _DASH + r"|[ \t]){0,20}"
)


def neutralize_compaction_banners(text: str) -> str:
    """Rewrite any compaction banner spelled inside untrusted text."""
    out = text
    for pattern, replacement in _BANNER_REWRITES:
        out = pattern.sub(replacement, out)
    return _ABSORB.sub(r" \1 ", out)


def scrub_untrusted_body(text: str) -> str:
    """Invisible-strip then banner-neutralize an already length-bounded body.

    strip_invisible_text carries no length bound of its own, so callers
    hand this function text they have already capped.
    """
    return neutralize_compaction_banners(strip_invisible_text(text or ""))


def clean_untrusted_body(text: str, max_chars: int) -> str:
    """Bound, invisible-strip, and banner-neutralize an untrusted body.

    The input is sliced to max_chars before any scan so the cost is bounded
    by the cap, not by the length of whatever the model or file produced. A
    body over the cap keeps its head and ends with an ASCII marker naming
    how many characters were dropped. A non-positive max_chars keeps
    nothing but the marker.
    """
    raw = text or ""
    cap = max(0, max_chars)
    if len(raw) <= cap:
        return scrub_untrusted_body(raw)
    omitted = len(raw) - cap
    return f"{scrub_untrusted_body(raw[:cap])}...[truncated {omitted} chars]..."
