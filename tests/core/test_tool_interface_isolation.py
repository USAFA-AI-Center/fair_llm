"""The isolation declaration and the child-construction hook on AbstractTool."""

import pytest

from fairlib.core.interfaces.tools import (
    AbstractTool,
    SideEffect,
    StringInput,
    TextResult,
)
from fairlib.core.sandbox import IsolationLevel


class _PlainTool(AbstractTool):
    name = "plain"
    description = "declares nothing about isolation"
    input_schema = StringInput
    output_schema = TextResult
    side_effect = SideEffect.READ_ONLY

    async def acall(self, tool_input: StringInput) -> TextResult:
        return TextResult(result=tool_input.input)


class _BoundedTool(_PlainTool):
    name = "bounded"
    isolation = IsolationLevel.BOUNDED


class _RootedTool(_PlainTool):
    name = "rooted"
    isolation = IsolationLevel.BOUNDED

    def __init__(self, root: str) -> None:
        self.root = root

    def bounded_construction(self) -> dict[str, str]:
        return {"root": self.root}


def test_isolation_defaults_to_in_process() -> None:
    assert AbstractTool.isolation is None
    assert _PlainTool().isolation is None


def test_bounded_construction_defaults_to_no_arguments() -> None:
    assert _PlainTool().bounded_construction() == {}
    assert _BoundedTool().bounded_construction() == {}


def test_a_tool_declares_bounded_with_one_attribute() -> None:
    assert _BoundedTool().isolation is IsolationLevel.BOUNDED


def test_a_tool_with_constructor_arguments_returns_them() -> None:
    tool = _RootedTool("/srv/data")
    assert tool.bounded_construction() == {"root": "/srv/data"}
    assert type(tool)(**tool.bounded_construction()).root == "/srv/data"


@pytest.mark.parametrize("level", list(IsolationLevel))
def test_every_isolation_level_is_a_legal_declaration(level: IsolationLevel) -> None:
    class _Declared(_PlainTool):
        isolation = level

    assert _Declared().isolation is level


def test_executables_default_to_none_beyond_the_interpreter() -> None:
    assert AbstractTool.executables == ()
    assert _PlainTool().executables == ()


def test_a_tool_declares_its_host_programs_with_one_attribute() -> None:
    class _Counting(_PlainTool):
        isolation = IsolationLevel.ISOLATED
        executables = ("wc",)

    assert _Counting().executables == ("wc",)
