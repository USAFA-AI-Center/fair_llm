"""One JSON string literal, read by the one JSON decoder."""

from __future__ import annotations

import pytest

from fairlib.core.json_utils import json_string_literal_text


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ('"def add(a, b): return a + b"', "def add(a, b): return a + b"),
        ('  "padded"  ', "padded"),
        ('"line\\nbreak"', "line\nbreak"),
        ('"\\d+"', "\\d+"),
        ('"raw\nnewline"', "raw\nnewline"),
        ('"\\"quoted\\""', '"quoted"'),
    ],
)
def test_one_literal_is_its_decoded_value(text, expected):
    assert json_string_literal_text(text) == expected


@pytest.mark.parametrize(
    "text",
    [
        "plain",
        '"a" "b"',
        '"a" and more',
        '"unterminated',
        "{}",
        "12",
        '"\\d+\\n"',
        '"\\ud800"',
    ],
)
def test_anything_else_is_not_a_literal(text):
    assert json_string_literal_text(text) is None
