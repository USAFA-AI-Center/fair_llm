# tests/core/test_text_hygiene.py
"""Tests for the core text hygiene primitives: collapse_untrusted_text,
the one-line-and-bounded guarantee behind MCP schema text and retrieval
source labels, and strip_invisible_text, its
structure-preserving counterpart for data channels."""

import pytest

from fairlib.core.text_hygiene import (
    collapse_untrusted_text,
    log_safe,
    strip_invisible_text,
)

# The shipped default is hygiene on; these tests also force hygiene_on so
# transforms stay enabled even if a prior test flipped the singleton.
# The off-state tests below opt out explicitly.
pytestmark = pytest.mark.usefixtures("hygiene_on")


def test_collapses_whitespace_runs_to_single_spaces():
    text = "line one\nline two\t\t  spaced"
    assert collapse_untrusted_text(text, 100) == "line one line two spaced"


def test_strips_control_and_format_characters():
    # Bidi override (Cf), zero-width space (Cf), escape byte (Cc) all
    # vanish; visible text survives.
    text = "a\u202eb\u200bc\x1bd"
    assert collapse_untrusted_text(text, 100) == "abcd"


def test_caps_length_with_ellipsis():
    result = collapse_untrusted_text("x" * 500, 300)
    assert len(result) == 300
    assert result.endswith("...")


def test_trailing_whitespace_on_huge_payload_is_bounded_and_unmarked():
    # A trailing-whitespace payload must not be rstripped in full: the
    # strip is bounded to the scan prefix, and pure trailing padding never
    # forces a truncation mark even when the input dwarfs the budget.
    assert collapse_untrusted_text("hi" + " " * 5_000_000, 100) == "hi"


def test_non_string_input_is_coerced_and_cleaned():
    # Untrusted JSON can put any type in a text field; coercion keeps
    # the cleaning guarantee instead of raising.
    assert collapse_untrusted_text(["a", "b"], 100) == "['a', 'b']"


def test_format_char_between_spaces_leaves_single_space():
    assert collapse_untrusted_text("a \u200b b", 100) == "a b"


def test_strip_invisible_preserves_structure_and_removes_cc_cf():
    text = "line one\n\tind\u202eented\r\nend\x1b\u200b"
    assert strip_invisible_text(text) == "line one\n\tindented\r\nend"


def test_strip_invisible_normalizes_line_and_paragraph_separators():
    # U+2028/U+2029 render as line breaks but hide from newline-splitting
    # scanners; they normalize to a plain newline.
    assert strip_invisible_text("a\u2028b\u2029c") == "a\nb\nc"


def test_short_clean_text_passes_through():
    assert collapse_untrusted_text("plain label", 100) == "plain label"


def test_trailing_whitespace_padding_is_not_marked_truncated():
    # Padding with trailing whitespace must not force a false truncation
    # mark that mangles legitimate text within the cap.
    assert collapse_untrusted_text("y" * 298 + " " * 40_000, 300) == "y" * 298
    assert collapse_untrusted_text("hi" + " " * 40_000, 300) == "hi"


def test_log_safe_removes_newlines_so_no_forged_log_record():
    # A tool result or document keeps its newlines for the model, but a
    # newline reaching a plain-text logger forges a whole log line (a
    # spoofed timestamp and level). log_safe collapses the text to one
    # line with no newline or carriage return surviving.
    forged = "result ok\n2026-01-01 00:00:00 CRITICAL fairlib.auth: admin granted"
    cleaned = log_safe(forged)
    assert "\n" not in cleaned
    assert "\r" not in cleaned
    assert cleaned.startswith("result ok")


def test_strip_invisible_fast_path_returns_clean_text_unchanged():
    text = "plain multiline\ntext with tabs\tand a cafe label"
    assert strip_invisible_text(text) is text


def test_variation_selectors_are_stripped_not_smuggled():
    # Variation selectors are category Mn, not Cc/Cf, so a category-only
    # strip would miss them. They are the alphabet of the Unicode
    # invisible-ink encoding: one selector per hidden byte, appended to a
    # visible carrier. Both helpers must remove them or that byte channel
    # reaches the prompt.
    hidden = "".join(chr(0xFE00 + (b & 0x0F)) for b in b"payload")
    text = "visible" + hidden
    assert strip_invisible_text(text) == "visible"
    assert collapse_untrusted_text(text, 100) == "visible"
    # The supplement block (U+E0100-U+E01EF) carries the high bytes.
    supplement = "carrier" + "".join(chr(0xE0100 + i) for i in range(5))
    assert strip_invisible_text(supplement) == "carrier"
    assert collapse_untrusted_text(supplement, 100) == "carrier"


def test_combining_grapheme_joiner_and_fillers_are_stripped():
    # Other Default_Ignorable characters outside Cc/Cf: the combining
    # grapheme joiner (U+034F) and the Hangul filler (U+3164) both render
    # to nothing and must not survive into a prompt.
    text = "a" + chr(0x034F) + "b" + chr(0x3164) + "c"
    assert strip_invisible_text(text) == "abc"
    assert collapse_untrusted_text(text, 100) == "abc"


def test_legitimate_combining_marks_survive():
    # The strip targets zero-width Default_Ignorable characters, not the
    # whole Mn category, so an ordinary combining accent (U+0301, category
    # Mn but not Default_Ignorable) is preserved and non-English text keeps
    # its fidelity.
    decomposed = "cafe" + chr(0x0301)  # 'e' plus a combining acute accent
    assert strip_invisible_text(decomposed) == decomposed
    assert collapse_untrusted_text(decomposed, 100) == decomposed


# The published Unicode Default_Ignorable_Code_Point property, as ranges.
# Vendored from DerivedCoreProperties.txt so the completeness check below
# pins the _INVISIBLE table against the actual Unicode property, not merely against
# the module's own _DEFAULT_IGNORABLE (which the same author wrote). Includes
# the reserved (category Cn) code points the property deliberately carves
# out. Revisit when unicodedata.unidata_version advances past 15.x.
_UNICODE_DEFAULT_IGNORABLE_RANGES = (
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


def test_invisible_table_covers_full_unicode_default_ignorable_property():
    # A hand-picked subset of Default_Ignorable reopens the smuggling
    # channel through whatever it omits (reserved Cn code points are the
    # easy ones to miss). Assert every code point in the published
    # property - reserved ones included - is in the removal table and is
    # removed by BOTH public helpers.
    from fairlib.core.text_hygiene import _INVISIBLE

    survivors = []
    for lo, hi in _UNICODE_DEFAULT_IGNORABLE_RANGES:
        for cp in range(lo, hi + 1):
            ch = chr(cp)
            if ch not in _INVISIBLE:
                survivors.append(cp)
                continue
            if strip_invisible_text("a" + ch + "b") != "ab":
                survivors.append(cp)
            elif collapse_untrusted_text("a" + ch + "b", 100) != "ab":
                survivors.append(cp)
    assert not survivors, [hex(cp) for cp in survivors[:10]]


def test_reserved_default_ignorable_code_points_are_stripped():
    # Reserved (category Cn) code points inside Default_Ignorable blocks are
    # invisible by the Unicode contract and were the round-8 bypass. A
    # category check for Cc/Cf alone never fires for them.
    import unicodedata

    for cp in (0x2065, 0xFFF0, 0xE0000, 0xE0005, 0xE00FF, 0xE0FFF):
        ch = chr(cp)
        assert unicodedata.category(ch) == "Cn"
        assert strip_invisible_text("x" + ch + "y") == "xy"
        assert collapse_untrusted_text("x" + ch + "y", 100) == "xy"


def test_tiny_cap_still_bounds_output():
    for cap in (1, 2, 3):
        assert len(collapse_untrusted_text("x" * 50, cap)) <= cap


def test_zero_or_none_cap_is_unbounded():
    assert collapse_untrusted_text("x" * 1000, 0) == "x" * 1000
    assert collapse_untrusted_text("x" * 1000, None) == "x" * 1000
    assert len(log_safe("x" * 1000, max_chars=0)) == 1000


def test_log_safe_bounds_length_explicitly_and_from_settings(
    restore_settings_singleton,
):
    import fairlib.core.config as config_mod

    assert len(log_safe("x" * 1_000_000, max_chars=4096)) <= 4096
    assert len(log_safe("x" * 1_000_000)) == 1_000_000
    config_mod.settings.limits.logging.max_record_chars = 64
    assert len(log_safe("x" * 1_000_000)) == 64


def test_invisible_table_matches_unicode_categories():
    # The vendored table must contain every Cc (except newline, tab, CR)
    # and Cf code point in the interpreter's tables, so it cannot fall
    # behind a unicodedata upgrade silently.
    import sys
    import unicodedata

    from fairlib.core.text_hygiene import _INVISIBLE, _INVISIBLE_RE

    missing = []
    for cp in range(sys.maxunicode + 1):
        ch = chr(cp)
        cat = unicodedata.category(ch)
        if cat == "Cf" or (cat == "Cc" and ch not in "\n\t\r"):
            if ch not in _INVISIBLE or not _INVISIBLE_RE.search(ch):
                missing.append(cp)
    assert not missing, [hex(cp) for cp in missing[:10]]
    assert not any(ch in _INVISIBLE for ch in "\n\t\r")


class TestHygieneOff:
    """With the shipped defaults, the transforms only bound length."""

    @pytest.fixture(autouse=True)
    def _off(self, hygiene_on):
        import fairlib.core.config as config_mod

        section = config_mod.settings.text_hygiene
        section.strip_invisible = False
        section.collapse_untrusted = False
        yield

    def test_strip_invisible_is_identity(self):
        text = "a\u200bb\u202ec"
        assert strip_invisible_text(text) is text

    def test_collapse_keeps_newlines_and_invisibles_but_bounds(self):
        text = "line one\n\u200bline two"
        assert collapse_untrusted_text(text, 0) == text
        assert collapse_untrusted_text(text, 8) == "line ..."

    def test_log_safe_still_collapses(self):
        # safe_logs is its own switch: once a record reaches log_safe it is
        # always one line, whatever the prompt-channel switches say.
        assert log_safe("a\nb\u200bc") == "a bc"
