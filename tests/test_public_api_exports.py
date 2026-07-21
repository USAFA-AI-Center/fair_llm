"""Top-level fairlib re-exports for tool extension primitives (capstone #2)."""

from fairlib import SideEffect, StringInput, TextResult, ToolOutput


def test_tool_primitives_importable_from_fairlib() -> None:
    assert SideEffect.READ_ONLY.value == "read_only"
    assert issubclass(ToolOutput, object)
    assert TextResult.__name__ == "TextResult"
    assert StringInput.__name__ == "StringInput"
