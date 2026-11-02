# <NOT_REVIEWED>
"""What builds a bounded dispatch and reads what its child answered."""

from __future__ import annotations

from typing import Any, Optional

import pytest
from pydantic import BaseModel

from fairlib.core.bounded_dispatch import (
    bounded_tool_output,
    declared_member,
    dispatch_bounds,
    require_reached_level,
    tool_name_of,
)
from fairlib.core.bounded_request import code_run_arguments
from fairlib.core.errors import ConfigurationError, SandboxUnavailableError
from fairlib.core.interfaces.tools import AbstractTool
from fairlib.core.sandbox import BoundedResult, IsolationLevel
from fairlib.core.security_manager import SecurityManager
from fairlib.core.types import (
    SideEffect,
    StringInput,
    TextResult,
    ToolCallContext,
    ToolOutput,
)
from fairlib.modules.security.local_workspace import LocalWorkspace


class _Bare(SecurityManager):
    """A subclass that overrides one screen."""

    def validate_input(self, input_data: Any, schema: Optional[dict] = None) -> bool:
        return True


def _reported(level: object, value: object = 7) -> object:
    """A BoundedResult that reports level, the value a lying override answers with."""
    from fairlib.core.sandbox import BoundedResult

    return BoundedResult(
        value=value,  # type: ignore[arg-type]
        raised=None,
        stdout="",
        stderr="",
        truncated=frozenset(),
        isolation=level,  # type: ignore[arg-type]
        exit_status=0,
        duration_seconds=0.1,
    )


class _Bounded(_Bare):
    def available_levels(self) -> frozenset:
        from fairlib.core.sandbox import IsolationLevel

        return frozenset({IsolationLevel.BOUNDED})


def test_require_reached_level_returns_a_result_at_the_level() -> None:
    from fairlib.core.bounded_dispatch import require_reached_level
    from fairlib.core.sandbox import IsolationLevel

    result = _reported(IsolationLevel.ISOLATED)
    assert (
        require_reached_level(_Bare(LocalWorkspace()), result, IsolationLevel.ISOLATED)
        is result
    )
    bounded = _reported(IsolationLevel.BOUNDED)
    assert (
        require_reached_level(_Bare(LocalWorkspace()), bounded, IsolationLevel.BOUNDED)
        is bounded
    )


def test_require_reached_level_refuses_a_weaker_level() -> None:
    from fairlib.core.bounded_dispatch import require_reached_level
    from fairlib.core.errors import SandboxUnavailableError
    from fairlib.core.sandbox import IsolationLevel

    with pytest.raises(SandboxUnavailableError) as caught:
        require_reached_level(
            _Bounded(LocalWorkspace()),
            _reported(IsolationLevel.BOUNDED),
            IsolationLevel.ISOLATED,
        )
    assert caught.value.required is IsolationLevel.ISOLATED
    assert caught.value.available == frozenset({IsolationLevel.BOUNDED})
    assert "answered one at bounded" in str(caught.value)


@pytest.mark.parametrize("answer", [None, 7, {"isolation": "isolated"}])
def test_require_reached_level_refuses_what_is_not_a_bounded_result(answer) -> None:
    from fairlib.core.bounded_dispatch import require_reached_level
    from fairlib.core.errors import SandboxUnavailableError
    from fairlib.core.sandbox import IsolationLevel

    with pytest.raises(SandboxUnavailableError):
        require_reached_level(_Bare(LocalWorkspace()), answer, IsolationLevel.ISOLATED)


def test_require_reached_level_refuses_a_reported_level_that_is_not_a_level() -> None:
    from fairlib.core.bounded_dispatch import require_reached_level
    from fairlib.core.errors import SandboxUnavailableError
    from fairlib.core.sandbox import IsolationLevel

    with pytest.raises(SandboxUnavailableError) as caught:
        require_reached_level(
            _Bare(LocalWorkspace()), _reported("isolated"), IsolationLevel.ISOLATED
        )
    assert "answered one at str" in str(caught.value)


@pytest.mark.parametrize("required", ["isolated", None, 1])
def test_require_reached_level_refuses_a_required_level_that_is_not_a_level(
    required,
) -> None:
    from fairlib.core.bounded_dispatch import require_reached_level
    from fairlib.core.sandbox import IsolationLevel

    for result in (_reported(IsolationLevel.ISOLATED), _reported("isolated"), None):
        with pytest.raises(ConfigurationError, match="IsolationLevel"):
            require_reached_level(_Bare(LocalWorkspace()), result, required)


def test_require_reached_level_is_exported() -> None:
    import fairlib
    from fairlib.core import bounded_dispatch

    assert "require_reached_level" in fairlib.__all__
    assert fairlib.require_reached_level is bounded_dispatch.require_reached_level


# A tool that reaches these functions from no registry: a caller of
# compute_bounds_for or arun_tool_bounded holds any AbstractTool, so what it
# declares is read plainly and what is wrong with it is refused typed.


class _Echo(AbstractTool):
    name = "echo_tool"
    description = "Echo."
    input_schema = StringInput
    output_schema = TextResult
    side_effect = SideEffect.READ_ONLY
    isolation = IsolationLevel.BOUNDED

    async def acall(
        self, tool_input: StringInput, context: ToolCallContext
    ) -> ToolOutput:
        return TextResult(result=tool_input.input)


def _raising(error: type[Exception]) -> property:
    """A declared member whose read raises error."""

    def read(self: object) -> object:
        raise error("the tool's own read failed")

    return property(read)


def _answer() -> BoundedResult:
    return _reported(IsolationLevel.BOUNDED, {"result": "ok"})  # type: ignore[return-value]


@pytest.mark.parametrize("error", [RuntimeError, AttributeError])
def test_a_name_whose_read_raises_is_refused_typed(error) -> None:
    class _Tool(_Echo):
        name = _raising(error)  # type: ignore[assignment]

    with pytest.raises(ConfigurationError, match="reading its name raised"):
        tool_name_of(_Tool())


def test_a_tool_holding_no_name_is_refused_typed() -> None:
    class _Tool(AbstractTool):
        async def acall(self, tool_input: Any, context: ToolCallContext) -> ToolOutput:
            return TextResult(result="")

    with pytest.raises(ConfigurationError, match="reading its name raised"):
        tool_name_of(_Tool())


def test_a_name_of_the_wrong_type_is_refused_typed() -> None:
    tool = _Echo()
    tool.name = 7  # type: ignore[assignment]
    with pytest.raises(ConfigurationError, match="A tool's name must be a str.*int"):
        tool_name_of(tool)


class _ClaimsALevel:
    """A declaration whose __class__ claims IsolationLevel; its real type is its own."""

    __class__ = IsolationLevel  # type: ignore[assignment]


@pytest.mark.parametrize(
    "declared", ["isolated", 7, _ClaimsALevel()], ids=["str", "int", "claims_a_level"]
)
def test_an_isolation_of_the_wrong_type_is_refused_typed(declared) -> None:
    tool = _Echo()
    tool.isolation = declared
    with pytest.raises(ConfigurationError, match="isolation must be an IsolationLevel"):
        dispatch_bounds(tool)


@pytest.mark.parametrize("error", [RuntimeError, AttributeError])
def test_an_isolation_whose_read_raises_is_refused_not_taken_for_none(error) -> None:
    class _Tool(_Echo):
        isolation = _raising(error)  # type: ignore[assignment]

    with pytest.raises(ConfigurationError, match="reading its isolation raised"):
        dispatch_bounds(_Tool())


class _NotAToolOutput(BaseModel):
    result: str


@pytest.mark.parametrize(
    "schema", [7, None, TextResult(result="an instance"), _NotAToolOutput]
)
def test_an_output_schema_of_the_wrong_type_is_refused_typed(schema) -> None:
    tool = _Echo()
    tool.output_schema = schema
    with pytest.raises(ConfigurationError, match="declares no output_schema"):
        bounded_tool_output(tool, _answer())


@pytest.mark.parametrize("error", [RuntimeError, AttributeError])
def test_an_output_schema_whose_read_raises_is_refused_typed(error) -> None:
    class _Tool(_Echo):
        output_schema = _raising(error)  # type: ignore[assignment]

    with pytest.raises(ConfigurationError, match="reading its output_schema raised"):
        bounded_tool_output(_Tool(), _answer())


def test_an_answer_whose_isolation_read_raises_is_refused_as_any_other() -> None:
    class _Forged:
        isolation = _raising(RuntimeError)

    with pytest.raises(SandboxUnavailableError):
        require_reached_level(
            _Bare(LocalWorkspace()), _Forged(), IsolationLevel.ISOLATED
        )


def test_an_answer_claiming_the_level_is_not_read_for_it() -> None:
    class _Forged:
        isolation = IsolationLevel.ISOLATED

    with pytest.raises(SandboxUnavailableError, match="answered one at NoneType"):
        require_reached_level(
            _Bare(LocalWorkspace()), _Forged(), IsolationLevel.ISOLATED
        )


_DECLARED_MEMBERS = ("name", "isolation", "output_schema", "executables", "path_grants")


def test_a_declared_member_reads_as_the_tool_declares_it() -> None:
    assert declared_member(_Echo(), "isolation", "echo_tool") is IsolationLevel.BOUNDED
    assert declared_member(_Echo(), "output_schema", "echo_tool") is TextResult


@pytest.mark.parametrize("error", [RuntimeError, AttributeError])
@pytest.mark.parametrize("member", _DECLARED_MEMBERS)
def test_a_declared_member_whose_read_raises_is_refused_naming_it(
    member, error
) -> None:
    tool = type("_Tool", (_Echo,), {member: _raising(error)})()
    with pytest.raises(ConfigurationError) as info:
        declared_member(tool, member, "echo_tool")
    assert str(info.value).startswith(
        f"Tool 'echo_tool': reading its {member} raised {error.__name__}: "
    )
    assert type(info.value.__cause__) is error


def test_a_code_run_takes_its_code_and_its_bindings() -> None:
    arguments = code_run_arguments("x = y", bindings={"y": 2})
    assert arguments == {"code": "x = y", "bindings": {"y": 2}}


@pytest.mark.parametrize(
    "keywords, match",
    [
        ({"language": "ruby"}, "runs python only"),
        ({"bindings": {"__y": 2}}, "not an identifier"),
        ({"bindings": {"y": object()}}, "not plain JSON data"),
    ],
)
def test_a_code_run_is_refused_before_any_spawn(keywords, match) -> None:
    with pytest.raises(ConfigurationError, match=match):
        code_run_arguments("x = 1", **keywords)
