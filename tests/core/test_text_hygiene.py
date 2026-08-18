# tests/core/test_text_hygiene.py
"""Tests for the core text hygiene primitives: collapse_untrusted_text,
the one-line-and-bounded guarantee behind MCP schema text and retrieval
source labels, and strip_invisible_text, its
structure-preserving counterpart for data channels."""

from fairlib.core.text_hygiene import collapse_untrusted_text, strip_invisible_text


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


def test_tiny_cap_still_bounds_output():
    # A cap too small for the ellipsis must still hold: the bound is the
    # guarantee, the ellipsis is a courtesy.
    for cap in (0, 1, 2, 3):
        assert len(collapse_untrusted_text("x" * 50, cap)) <= cap


def test_non_positive_cap_yields_empty_string():
    # A zero or negative cap must not invert into "nearly everything";
    # the documented never-exceeds-max_chars bound holds everywhere.
    assert collapse_untrusted_text("x" * 1000, 0) == ""
    assert collapse_untrusted_text("x" * 1000, -1) == ""


def test_scan_cost_is_bounded_by_cap_not_input_size():
    # A multi-megabyte hostile payload must not buy unbounded CPU: the
    # scan abandons input past the per-output-char budget and marks the
    # result truncated. All-invisible padding is the worst case.
    payload = "\u200b" * 1_000_000 + "TAIL"
    result = collapse_untrusted_text(payload, 100)
    assert len(result) <= 100
    assert "TAIL" not in result  # abandoned past the scan budget
    # Nothing visible survived, so the result is empty: a bare ellipsis
    # would read as content and defeat downstream emptiness guards.
    assert result == ""
    # With visible text inside the budget, the truncation is marked.
    marked = collapse_untrusted_text("HEAD " + payload, 100)
    assert marked == "HEAD..."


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


def test_fast_path_detector_is_a_superset_of_actionable_categories():
    # strip_invisible_text short-circuits on a precompiled detector; the
    # detector must match every character the slow path would act on
    # (Cc other than newline, tab, carriage return; Cf; Zl; Zp) under the
    # running unicodedata tables, or a character could slip through the
    # fast path unstripped.
    import sys
    import unicodedata

    from fairlib.core.text_hygiene import _ACTIONABLE_RE

    kept = {"\n", "\t", "\r"}
    missed = [
        cp
        for cp in range(sys.maxunicode + 1)
        if chr(cp) not in kept
        and unicodedata.category(chr(cp)) in ("Cc", "Cf", "Zl", "Zp")
        and not _ACTIONABLE_RE.search(chr(cp))
    ]
    assert not missed, [hex(cp) for cp in missed[:10]]


def test_strip_invisible_fast_path_returns_clean_text_unchanged():
    text = "plain multiline\ntext with tabs\tand a cafe label"
    assert strip_invisible_text(text) is text
