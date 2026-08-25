# fairlib.modules.memory/_compaction_text.py
"""Banner vocabulary and cleaning for text compaction writes back into memory.

Two compaction paths turn untrusted text into prompt-facing Messages: the
model-written summary and re-grounded artifact bodies read from disk. Both
are framed by banner lines the model reads as framework structure, so this
module owns those banners and the cleaning every body passes through.
Invisible characters are stripped first (so a banner split with zero-width
characters reconstitutes and is then caught), then any spelled-out banner
phrase is rewritten to a hyphenated token. The framework's own detection
of summaries and re-grounded messages keys on Message metadata, never on
this text; the rewrite only keeps the model from reading a fake boundary.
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

# The banner phrases, tolerant of case, stretched whitespace, British
# spelling, an inserted "the", and a plural. Each is rewritten to the
# hyphenated token on the right so it no longer reads as a boundary. The
# close forms come first so the open-prefix pattern cannot split them.
_SUMMARIZED = r"(?:the\s+)?summari[sz]ed\s+conversations?"
_RE_GROUNDED = r"re[\s-]{0,3}grounded\s+artifacts?"
_BANNER_REWRITES: tuple[tuple[re.Pattern[str], str], ...] = (
    (
        re.compile(r"\bstart\s+of\s+" + _SUMMARIZED + r"\b", re.I),
        "Start-of-Summarized-Conversation",
    ),
    (
        re.compile(r"\bend\s+of\s+" + _SUMMARIZED + r"\b", re.I),
        "End-of-Summarized-Conversation",
    ),
    (
        re.compile(r"\bend\s+(?:of\s+)?(?:the\s+)?" + _RE_GROUNDED + r"\b", re.I),
        "End-re-grounded-artifact",
    ),
    (re.compile(r"\b" + _RE_GROUNDED + r"\b", re.I), "Re-grounded-artifact"),
)

# Dashes and blanks touching a rewritten token are absorbed into one space,
# so a bar run cannot recombine with the token into a bar-framed line.
_REWRITTEN_RE = re.compile("|".join(re.escape(token) for _, token in _BANNER_REWRITES))
_ABSORBABLE = frozenset("- \t")


def _absorb(text: str) -> str:
    """Replace the dash and blank run on each side of a rewritten token with one space."""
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


def _neutralize_once(text: str) -> str:
    out = text
    for pattern, replacement in _BANNER_REWRITES:
        out = pattern.sub(replacement, out)
    return _absorb(out)


def neutralize_compaction_banners(text: str) -> str:
    """Rewrite any compaction banner phrase spelled inside untrusted text.

    The absorb step can create the word boundary a phrase glued to a token
    lacked, so the pass repeats until the text stops changing (a few
    passes at most; the cap is a guard). The result is a fixed point.
    """
    out = text
    for _ in range(4):
        settled = _neutralize_once(out)
        if settled == out:
            return out
        out = settled
    return out


def scrub_untrusted_body(text: str) -> str:
    """Invisible-strip then banner-neutralize a body; callers own any length bound."""
    return neutralize_compaction_banners(strip_invisible_text(text or ""))


def clean_untrusted_body(text: str, max_chars: int) -> str:
    """Bound, invisible-strip, and banner-neutralize an untrusted body.

    A body over max_chars keeps its head and ends with an ASCII marker naming
    how many characters were dropped. A max_chars of 0 is unbounded.
    """
    raw = text or ""
    if max_chars <= 0 or len(raw) <= max_chars:
        return scrub_untrusted_body(raw)
    omitted = len(raw) - max_chars
    return f"{scrub_untrusted_body(raw[:max_chars])}...[truncated {omitted} chars]..."
