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
phrases wherever they appear, in their ASCII spelling variants (British
spelling, an inserted article, a plural) and with any whitespace or the
blank-rendering U+2800 between the words, and it absorbs bar runs drawn
from Unicode dash punctuation that touch a rewritten phrase. It does not
attempt letter confusables, paraphrase, or prose that merely claims to be
a boundary. Model-facing visual forgery is unbounded and no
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
_DASH_CLASS_CHARS = "".join(re.escape(ch) for ch in sorted(_DASH_CHARS))
_DASH = "[" + _DASH_CLASS_CHARS + "]"

# Whitespace inside a banner phrase. Alongside Unicode whitespace this
# accepts U+2800 BRAILLE PATTERN BLANK, which renders as a blank in common
# fonts but is category So, so neither the regex whitespace class nor
# strip_invisible_text treats it as a space. It is the one blank-rendering
# separator outside those two classes; it is folded here, in the banner
# grammar only, rather than stripped globally, so legitimate Braille text
# elsewhere is untouched.
_WS = r"[\s\u2800]"

_SUMMARIZED = r"(?:the" + _WS + r"+)?summari[sz]ed" + _WS + r"+conversations?"

# The joiner between "re" and "grounded" is one bounded character class of
# whitespace or bar characters, never two adjacent optional quantifiers: an
# ambiguous split such as whitespace-optional-dash-whitespace lets a long
# whitespace run after "re" backtrack quadratically.
_RE_GROUNDED = (
    r"re[\s\u2800" + _DASH_CLASS_CHARS + r"]{0,3}grounded" + _WS + r"+artifacts?"
)

# Untrusted text that spells one of the banner phrases is rewritten to a
# hyphen-joined phrase, so it can no longer read as a framework-emitted
# boundary. The phrase patterns do not consume the bars around them: two
# banners sharing one bar run would otherwise race for it, and whichever
# pattern ran second would find its bar already gone and leave its phrase
# untouched. Bars are handled once, afterwards, by the absorb pass. Matching
# is case-insensitive and tolerant of stretched whitespace; the close forms
# come first so the open-prefix pattern cannot split them. The rewrite is
# lossy on purpose: prose that spells a banner phrase loses it too.
_BANNER_REWRITES: tuple[tuple[re.Pattern[str], str], ...] = (
    (
        re.compile(r"\bstart" + _WS + r"+of" + _WS + r"+" + _SUMMARIZED + r"\b", re.I),
        "Start-of-Summarized-Conversation",
    ),
    (
        re.compile(r"\bend" + _WS + r"+of" + _WS + r"+" + _SUMMARIZED + r"\b", re.I),
        "End-of-Summarized-Conversation",
    ),
    (
        re.compile(
            r"\bend"
            + _WS
            + r"+(?:of"
            + _WS
            + r"+)?(?:the"
            + _WS
            + r"+)?"
            + _RE_GROUNDED
            + r"\b",
            re.I,
        ),
        "End-re-grounded-artifact",
    ),
    (
        re.compile(r"\b" + _RE_GROUNDED + r"\b", re.I),
        "Re-grounded-artifact",
    ),
)

# Second pass: bar characters and horizontal blanks touching a rewritten
# phrase are absorbed into single spaces, so a bar run adjacent to the
# phrase cannot recombine with the rewrite into a bar-framed line. The
# absorption is a hand-written linear scan rather than a regex quantifier:
# an unbounded quantifier in front of a literal backtracks quadratically on
# a long bar run, and a bounded one leaves an excess that a later pass would
# erode piecemeal. The scan extends outward from each token over the whole
# adjacent run, whatever its length, so one pass settles every bar run.
_REWRITTEN_RE = re.compile("|".join(re.escape(token) for _, token in _BANNER_REWRITES))
_ABSORBABLE: frozenset[str] = _DASH_CHARS | frozenset(" \t\u2800")


def _absorb(text: str) -> str:
    out: list[str] = []
    last = 0
    for match in _REWRITTEN_RE.finditer(text):
        left = match.start()
        while left > last and text[left - 1] in _ABSORBABLE:
            left -= 1
        right = match.end()
        while right < len(text) and text[right] in _ABSORBABLE:
            right += 1
        out.append(text[last:left])
        out.append(" " + match.group(0) + " ")
        last = right
    out.append(text[last:])
    return "".join(out)


# The absorb pass inserts a space around a rewritten token, and that space
# can supply the word boundary a banner phrase glued to the token lacked, so
# one rewrite-then-absorb pass is not always a fixed point. The neutralizer
# therefore repeats the pass until the text stops changing. Each pass is
# linear in the capped input and can only expose boundaries the previous
# pass created, so the text settles within a few passes; the cap is a guard
# against a future pattern change, not a bound the loop reaches.
_MAX_PASSES = 4


def _neutralize_once(text: str) -> str:
    out = text
    for pattern, replacement in _BANNER_REWRITES:
        out = pattern.sub(replacement, out)
    return _absorb(out)


def neutralize_compaction_banners(text: str) -> str:
    """Rewrite any compaction banner spelled inside untrusted text.

    The result is a fixed point: applying the neutralizer to its own output
    yields the same text.
    """
    out = text
    for _ in range(_MAX_PASSES):
        settled = _neutralize_once(out)
        if settled == out:
            return out
        out = settled
    return out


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
