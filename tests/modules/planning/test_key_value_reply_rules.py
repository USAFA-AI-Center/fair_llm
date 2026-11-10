# <NOT_REVIEWED>
# tests/modules/planning/test_key_value_reply_rules.py
"""The key-value reply format's own rules: the tool names it can write and its correction."""

import pytest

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
    assert repr(label) in key_value_name_refusal(name)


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
