# tests/core/test_checked_tool_executor.py
"""The executor's type checks.

checked_tool_executor returns a ToolExecutor and refuses anything else, naming
its owner, and a ToolExecutor refuses a tool_registry that is not a ToolRegistry.
"""

from unittest.mock import MagicMock

import pytest

from fairlib.core.errors import ConfigurationError
from fairlib.core.tool_executor import ToolExecutor, checked_tool_executor
from fairlib.core.tool_registry import ToolRegistry


class _ClaimsToolExecutor:
    """Says it is a ToolExecutor when asked through its __class__."""

    @property
    def __class__(self) -> type:  # pyright: ignore[reportIncompatibleMethodOverride]
        return ToolExecutor


def test_a_tool_executor_is_returned_as_it_is() -> None:
    executor = ToolExecutor(ToolRegistry())
    assert checked_tool_executor(executor, "Worker.tool_executor") is executor


@pytest.mark.parametrize(
    ("value", "shown"),
    [
        (object(), "object"),
        (None, "NoneType"),
        (ToolRegistry(), "ToolRegistry"),
        (_ClaimsToolExecutor(), "_ClaimsToolExecutor"),
        (MagicMock(spec=ToolExecutor), "MagicMock"),
    ],
    ids=["object", "none", "registry", "claims_executor", "spec_mock"],
)
def test_anything_else_is_refused_naming_the_owner_and_the_type_got(
    value: object, shown: str
) -> None:
    with pytest.raises(ConfigurationError) as refused:
        checked_tool_executor(value, "Worker.tool_executor")
    message = str(refused.value)
    assert f"Worker.tool_executor takes a ToolExecutor; got {shown}." in message
    assert "ToolExecutor(registry)" in message


class _ClaimsToolRegistry:
    """Says it is a ToolRegistry when asked through its __class__."""

    @property
    def __class__(self) -> type:  # pyright: ignore[reportIncompatibleMethodOverride]
        return ToolRegistry


@pytest.mark.parametrize(
    ("registry", "shown"),
    [
        ({}, "dict"),
        (None, "NoneType"),
        (_ClaimsToolRegistry(), "_ClaimsToolRegistry"),
        (MagicMock(spec=ToolRegistry), "MagicMock"),
    ],
    ids=["mapping", "none", "claims_registry", "spec_mock"],
)
def test_an_executor_refuses_a_registry_that_is_not_a_tool_registry(
    registry: object, shown: str
) -> None:
    with pytest.raises(ConfigurationError) as refused:
        ToolExecutor(registry)  # pyright: ignore[reportArgumentType]
    assert str(refused.value).startswith(
        f"ToolExecutor takes a ToolRegistry; got {shown}."
    )
