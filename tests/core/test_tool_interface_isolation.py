# <NOT_REVIEWED>
"""The isolation declaration and the child-construction hook on AbstractTool."""

import pytest

from fairlib.core.interfaces.tools import AbstractTool
from fairlib.core.sandbox import IsolationLevel
from fairlib.core.types import SideEffect, StringInput, TextResult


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


def test_current_isolation_is_none_in_process() -> None:
    from fairlib.core.security_context import current_isolation

    assert current_isolation() is None


@pytest.mark.parametrize("level", list(IsolationLevel))
def test_the_worker_binding_is_what_current_isolation_reads(
    level: IsolationLevel,
) -> None:
    import contextvars

    from fairlib.core.security_context import _bind_isolation, current_isolation

    def bound() -> object:
        _bind_isolation(level)
        return current_isolation()

    assert contextvars.copy_context().run(bound) is level
    assert current_isolation() is None


@pytest.mark.parametrize("value", ["isolated", None, 1])
def test_the_binding_takes_a_level_only(value: object) -> None:
    from fairlib.core.errors import ConfigurationError
    from fairlib.core.security_context import _bind_isolation, current_isolation

    with pytest.raises(ConfigurationError, match="IsolationLevel"):
        _bind_isolation(value)  # type: ignore[arg-type]
    assert current_isolation() is None


def test_current_isolation_is_public_and_its_binding_is_not() -> None:
    from fairlib.core import security_context

    assert "current_isolation" in security_context.__all__
    assert "_bind_isolation" not in security_context.__all__


def test_path_grants_default_to_none() -> None:
    from fairlib.core.sandbox import PathGrants

    assert AbstractTool.path_grants == PathGrants()
    assert _PlainTool().path_grants.read == ()
    assert _PlainTool().path_grants.write == ()
