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

# Untrusted text that looks like one of the banners above is rewritten to a
# hyphen-joined phrase with no bar run, so it can no longer read as a
# framework-emitted boundary. Matching is case-insensitive and tolerant of
# repeated bars and stretched whitespace; the longer close forms come first
# so the open-prefix pattern cannot split them. The rewrite is lossy on
# purpose: a legitimate file that quotes a banner loses its bars.
_BANNER_REWRITES = (
    (
        re.compile(r"-{2,}\s*start\s+of\s+summarized\s+conversation\s*-{2,}", re.I),
        "Start-of-Summarized-Conversation",
    ),
    (
        re.compile(r"-{2,}\s*end\s+of\s+summarized\s+conversation\s*-{2,}", re.I),
        "End-of-Summarized-Conversation",
    ),
    (
        re.compile(r"-{2,}\s*end\s+re-?grounded\s+artifact\s*-{2,}", re.I),
        "End-re-grounded-artifact",
    ),
    (
        re.compile(r"-{2,}\s*re-?grounded\s+artifact", re.I),
        "Re-grounded-artifact",
    ),
)


def neutralize_compaction_banners(text: str) -> str:
    """Rewrite any compaction banner spelled inside untrusted text."""
    out = text
    for pattern, replacement in _BANNER_REWRITES:
        out = pattern.sub(replacement, out)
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
