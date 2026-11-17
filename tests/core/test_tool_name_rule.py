# tests/core/test_tool_name_rule.py
"""The core tool-name rule holds only what every reply format needs."""

import pytest

from fairlib.core.errors import ConfigurationError
from fairlib.core.tool_declarations import tool_name_refusal, validate_tool_name


class _Named:
    def __init__(self, name: str) -> None:
        self.name = name


@pytest.mark.parametrize(
    "name", ["transaction:get", "Thought: x", "ACTION:run", "a tool_input: b"]
)
def test_a_name_holding_a_key_value_label_passes_the_core_rule(name: str) -> None:
    assert tool_name_refusal(name) is None
    validate_tool_name(_Named(name))


@pytest.mark.parametrize(
    ("name", "reason"),
    [
        ("two\nlines", "line break"),
        (" padded", "whitespace"),
        ("half\ud800", "lone surrogate"),
    ],
)
def test_the_core_rule_refuses_what_no_format_can_write(name: str, reason: str) -> None:
    refusal = tool_name_refusal(name)
    assert refusal is not None
    assert reason in refusal
    with pytest.raises(ConfigurationError) as caught:
        validate_tool_name(_Named(name))
    assert reason in str(caught.value)
    assert "key-value" not in str(caught.value)


def test_final_answer_stays_reserved_in_any_case() -> None:
    with pytest.raises(ConfigurationError, match="reserved"):
        validate_tool_name(_Named("Final_Answer"))
