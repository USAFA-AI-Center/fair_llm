# tests/modules/planning/test_key_value_reply_rules.py
"""The key-value reply format's own rules: the tool names it can write and its correction."""

import time

import pytest

import fairlib.modules.planning.key_value_reply as kv
from fairlib.modules.planning.key_value_reply import (
    KEY_VALUE_REPLY_SHAPE,
    key_value_name_refusal,
    key_value_shape_error_text,
)


@pytest.mark.parametrize(
    ("name", "label"),
    [
        ("transaction:get", "Action:"),
        ("THOUGHT:x", "Thought:"),
        ("my_tool_name:x", "tool_name:"),
        ("x tool_INPUT: y", "tool_input:"),
    ],
)
def test_a_name_holding_a_label_in_any_case_is_refused(name: str, label: str) -> None:
    refusal = key_value_name_refusal(name)
    assert refusal is not None and repr(label) in refusal


@pytest.mark.parametrize("name", ["lookup capital", "ns:get", "thought"])
def test_a_name_with_no_label_is_writable(name: str) -> None:
    assert key_value_name_refusal(name) is None


@pytest.mark.parametrize("missing", [(), ("Action:",), ("tool_name:", "tool_input:")])
def test_the_correction_offers_no_second_format(missing) -> None:
    text = key_value_shape_error_text("Planner", missing, KEY_VALUE_REPLY_SHAPE)
    assert "JSON" not in text
    assert text.endswith(KEY_VALUE_REPLY_SHAPE)
    for label in missing:
        assert repr(label) in text


def test_finding_a_label_behind_a_flood_of_near_misses_is_linear():
    text = ("x" + " " * 40 + "Thought:") * 40_000
    started = time.perf_counter()
    kv._find_line_label(text, "Thought:")
    assert time.perf_counter() - started < 1.0


def _reference_line_label(text, label, start=0):
    lower, needle, pos = text.lower(), label.lower(), start
    while True:
        idx = lower.find(needle, pos)
        if idx < 0:
            return -1
        if text[text.rfind("\n", 0, idx) + 1 : idx].strip() == "":
            return idx
        pos = idx + 1


def _reference_after_ws(text, label, start):
    lower, needle, pos = text.lower(), label.lower(), start
    while True:
        idx = lower.find(needle, pos)
        if idx < 0:
            return -1
        if text[start:idx].strip() == "":
            return idx
        pos = idx + 1


def _reference_tool_input(text, start):
    lower, pos = text.lower(), start
    while True:
        idx = lower.find("tool_input:", pos)
        if idx < 0:
            return -1
        if text[text.rfind("\n", 0, idx) + 1 : idx].strip() == "":
            return idx
        if "\n" not in text[start:idx]:
            return idx
        pos = idx + 1


@pytest.mark.parametrize(
    "text",
    [
        "Thought: a",
        "  \tThought: a",
        "x Thought: a\n Thought: b",
        "a\r\n  THOUGHT: b",
        "tool_name: n tool_input: same line",
        "tool_name: n\n  tool_input: next line",
        "tool_name: n\nx tool_input: embedded\ntool_input: later",
        "Action:   \n\t tool_name: n",
        "",
    ],
)
def test_the_linear_finders_keep_the_line_rules(text):
    for start in range(len(text) + 1):
        assert kv._find_line_label(text, "Thought:", start) == _reference_line_label(
            text, "Thought:", start
        )
        assert kv._find_label_after_ws(text, "tool_name:", start) == (
            _reference_after_ws(text, "tool_name:", start)
        )
        assert kv._find_tool_input_label(text, start) == _reference_tool_input(
            text, start
        )
