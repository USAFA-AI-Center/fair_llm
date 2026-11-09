# <NOT_REVIEWED>
# fairlib.modules.memory/_compaction_text.py
"""Banner vocabulary and cleaning for text compaction writes back into memory.

Two paths turn untrusted text into prompt-facing Messages: the summary a
compaction's model writes and the file bodies FileContextProvider reads from
disk. Both are framed by banner lines the model reads as framework
structure, so this module owns those banners and the cleaning every body
passes through.
When text_hygiene.strip_invisible is on, invisible characters are stripped
first (so a banner split with zero-width characters reconstitutes and is
then caught); then any spelled-out banner phrase is rewritten to a
hyphenated token. The framework's own detection of summaries and file
context keys on Message provenance, never on this text; the
rewrite only keeps the model from reading a fake boundary. Visual forgery
is unbounded (lookalike letters, spacing tricks the grammar below does not
model), so this is defense in depth, not a security boundary.
"""

from __future__ import annotations

import re
import unicodedata

from fairlib.core.text_hygiene import strip_invisible_text

__all__ = [
    "FILE_BANNER_CLOSE",
    "FILE_BANNER_OPEN_PREFIX",
    "SUMMARY_BANNER_CLOSE",
    "SUMMARY_BANNER_OPEN",
    "clean_untrusted_body",
    "cut_marker",
    "neutralize_compaction_banners",
    "scrub_untrusted_body",
]

# Banner lines that frame a compacted summary in the reinjected exchange.
SUMMARY_BANNER_OPEN = "--- Start of Summarized Conversation ---"
SUMMARY_BANNER_CLOSE = "--- End of Summarized Conversation ---"

# Banner lines that frame a file body. The opening banner carries the file
# name after the prefix, so only the prefix is fixed.
FILE_BANNER_OPEN_PREFIX = "--- Untrusted file content:"
FILE_BANNER_CLOSE = "--- End of untrusted file content ---"

# Unicode general category Pd (dash punctuation) for unidata_version 16.0.0,
# vendored as inclusive ranges the same way core.text_hygiene vendors the
# Default_Ignorable property, so the bar class is derived from the Unicode
# property rather than hand-picked, and is the same on every Python whatever
# Unicode version its unicodedata carries. A test compares this table to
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
    (0x10D6E, 0x10D6E),
    (0x10EAD, 0x10EAD),
)

# Characters outside Pd that render as a horizontal bar: MINUS SIGN, the
# HORIZONTAL LINE EXTENSION, and every horizontal in the Box Drawing block.
# The block's horizontals are taken from the interpreter's character names
# rather than listed by hand: a name in the block that mentions no UP,
# DOWN, VERTICAL, DIAGONAL, or ARC is a horizontal (solid, dashed, double,
# a half, or a two-weight pair); every other name is a vertical, a corner,
# a tee, or a cross, which cannot frame a line. A test pins the derived set.
_BOX_DRAWING_BLOCK = range(0x2500, 0x2580)
_NOT_A_HORIZONTAL = frozenset({"UP", "DOWN", "VERTICAL", "DIAGONAL", "ARC"})


def _box_drawing_horizontals() -> tuple[int, ...]:
    """Code points in the Box Drawing block that render as a horizontal bar."""
    out = []
    for cp in _BOX_DRAWING_BLOCK:
        name = unicodedata.name(chr(cp), "")
        words = set(name.split())
        if name.startswith("BOX DRAWINGS") and not words & _NOT_A_HORIZONTAL:
            out.append(cp)
    return tuple(out)


_BAR_LOOKALIKES: tuple[int, ...] = (0x2212, 0x23AF, *_box_drawing_horizontals())

_DASH_CHARS: frozenset[str] = frozenset(
    chr(cp) for lo, hi in _DASH_PUNCTUATION_RANGES for cp in range(lo, hi + 1)
) | frozenset(chr(cp) for cp in _BAR_LOOKALIKES)

# The bar characters as one regex character-class body. Used only inside
# the banner grammar, so dashes in ordinary prose are left alone.
_DASH_CLASS_CHARS = "".join(re.escape(ch) for ch in sorted(_DASH_CHARS))

# Whitespace inside a banner phrase. Alongside Unicode whitespace this
# accepts U+2800 BRAILLE PATTERN BLANK, which renders as a blank in common
# fonts but is category So, so neither the regex whitespace class nor
# strip_invisible_text treats it as a space. It is folded here, in the
# banner grammar only, so legitimate Braille text elsewhere is untouched.
_WS = r"[\s\u2800]"

# The banner phrases, tolerant of case, stretched whitespace, British
# spelling, an inserted "the", and a plural. Each is rewritten to the
# hyphenated token on the right so it no longer reads as a boundary. The
# close forms come first so the open-prefix pattern cannot split them.
_SUMMARIZED = r"(?:the" + _WS + r"+)?summari[sz]ed" + _WS + r"+conversations?"

# The joiner between "untrusted" and "file" is one bounded character class
# of whitespace or bar characters, never two adjacent optional quantifiers:
# an ambiguous split such as whitespace-optional-dash-whitespace lets a long
# whitespace run after "untrusted" backtrack quadratically.
_FILE_CONTENT = (
    r"untrusted[\s\u2800" + _DASH_CLASS_CHARS + r"]{0,3}file" + _WS + r"+contents?"
)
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
            + _FILE_CONTENT
            + r"\b",
            re.I,
        ),
        "End-of-untrusted-file-content",
    ),
    (re.compile(r"\b" + _FILE_CONTENT + r"\b", re.I), "Untrusted-file-content"),
)

# Bars and blanks touching a rewritten token are absorbed into one space,
# so a bar run cannot recombine with the token into a bar-framed line.
_REWRITTEN_RE = re.compile("|".join(re.escape(token) for _, token in _BANNER_REWRITES))
_ABSORBABLE: frozenset[str] = _DASH_CHARS | frozenset(" \t\u2800")


def _absorb(text: str) -> str:
    """Replace the bar and blank run on each side of a rewritten token with one space."""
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
    """Banner-neutralize a body, invisible-stripping it first when hygiene is on.

    Callers own any length bound.
    """
    return neutralize_compaction_banners(strip_invisible_text(text or ""))


def cut_marker(omitted: int, unit: str = "chars") -> str:
    """The marker that stands where a cut left out omitted units of a text."""
    return f"...[{omitted} {unit} not shown]..."


def clean_untrusted_body(text: str, max_chars: int) -> str:
    """Bound, then clean, an untrusted body the way scrub_untrusted_body does.

    A body over max_chars keeps its head and ends with the cut_marker naming
    how many characters were left out. A max_chars of 0 is unbounded.
    """
    raw = text or ""
    if max_chars <= 0 or len(raw) <= max_chars:
        return scrub_untrusted_body(raw)
    omitted = len(raw) - max_chars
    return scrub_untrusted_body(raw[:max_chars]) + cut_marker(omitted)
