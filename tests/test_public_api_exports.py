"""Top-level fairlib re-exports for tool extension primitives."""

from fairlib import (
    NetworkEgressDeniedError,
    SideEffect,
    StringInput,
    TextResult,
    ToolInvocationError,
    ToolOutput,
    configure_settings,
    load_settings,
)


def test_tool_primitives_importable_from_fairlib() -> None:
    assert SideEffect.READ_ONLY.value == "read_only"
    assert SideEffect.EXTERNAL_READ.value == "external_read"
    assert issubclass(TextResult, ToolOutput)
    assert StringInput.__name__ == "StringInput"
    assert issubclass(NetworkEgressDeniedError, ToolInvocationError)
    assert callable(configure_settings)
    assert callable(load_settings)
