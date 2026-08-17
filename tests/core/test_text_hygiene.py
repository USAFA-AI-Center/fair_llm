# tests/core/test_text_hygiene.py
"""Tests for collapse_untrusted_text, the shared one-line-and-bounded
guarantee behind MCP schema text and retrieval source labels."""

from fairlib.core.text_hygiene import collapse_untrusted_text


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


def test_short_clean_text_passes_through():
    assert collapse_untrusted_text("plain label", 100) == "plain label"
