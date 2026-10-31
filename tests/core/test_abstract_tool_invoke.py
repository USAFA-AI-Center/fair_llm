# <NOT_REVIEWED>
"""AbstractTool.invoke matches executor wrap contract."""

import asyncio
from collections.abc import Callable
from typing import Any

import pytest
from pydantic import BaseModel

from fairlib.core.errors import ToolInputValidationError, ToolInvocationError
from fairlib.core.interfaces.tools import AbstractTool
from fairlib.core.types import SideEffect, TextResult, ToolOutput


class _BoomInput(BaseModel):
    msg: str


class _BoomTool(AbstractTool):
    name = "boom"
    description = "raises"
    input_schema = _BoomInput
    output_schema = TextResult
    side_effect = SideEffect.READ_ONLY

    async def acall(self, tool_input: _BoomInput) -> ToolOutput:
        raise ValueError(tool_input.msg)


def test_acall_propagates_raw_exception() -> None:
    tool = _BoomTool()
    with pytest.raises(ValueError, match="kaboom"):
        asyncio.run(tool.acall(_BoomInput(msg="kaboom")))


def test_invoke_wraps_raw_exception() -> None:
    tool = _BoomTool()
    with pytest.raises(ToolInvocationError) as ei:
        asyncio.run(tool.invoke(_BoomInput(msg="kaboom")))
    assert ei.value.tool_name == "boom"
    assert ei.value.kind is ToolInvocationError.Kind.UNKNOWN


class _OkInput(BaseModel):
    msg: str


class _OkTool(AbstractTool):
    name = "ok"
    description = "returns text"
    input_schema = _OkInput
    output_schema = TextResult
    side_effect = SideEffect.READ_ONLY

    async def acall(self, tool_input: _OkInput) -> ToolOutput:
        return TextResult(result=tool_input.msg)


class _BadReturnTool(AbstractTool):
    name = "bad_return"
    description = "returns wrong type"
    input_schema = _OkInput
    output_schema = TextResult
    side_effect = SideEffect.READ_ONLY

    async def acall(self, tool_input: _OkInput) -> ToolOutput:
        return object()  # type: ignore[return-value]


def test_invoke_passes_through_successful_result() -> None:
    tool = _OkTool()
    result = asyncio.run(tool.invoke(_OkInput(msg="hello")))
    assert isinstance(result, TextResult)
    assert result.result == "hello"


def test_invoke_rejects_non_tool_output() -> None:
    tool = _BadReturnTool()
    with pytest.raises(ToolInvocationError, match="not a ToolOutput"):
        asyncio.run(tool.invoke(_OkInput(msg="x")))


class _UnrenderableResult:
    """A return value whose own text methods raise."""

    def __str__(self) -> str:
        raise RuntimeError("hostile __str__")

    def __repr__(self) -> str:
        raise RuntimeError("hostile __repr__")


class _UnrenderableReturnTool(AbstractTool):
    name = "unrenderable_return"
    description = "returns an object whose text methods raise"
    input_schema = _OkInput
    output_schema = TextResult
    side_effect = SideEffect.READ_ONLY

    async def acall(self, tool_input: _OkInput) -> ToolOutput:
        return _UnrenderableResult()  # type: ignore[return-value]


def test_invoke_names_the_type_of_a_result_whose_text_methods_raise() -> None:
    tool = _UnrenderableReturnTool()
    with pytest.raises(ToolInvocationError, match="not a ToolOutput") as ei:
        asyncio.run(tool.invoke(_OkInput(msg="x")))
    assert "_UnrenderableResult" in str(ei.value)
    assert ei.value.tool_name == "unrenderable_return"
    assert ei.value.raw_output is None


class _OtherInput(BaseModel):
    msg: str


class _OkInputChild(_OkInput):
    pass


class _RecordingTool(AbstractTool):
    name = "recording"
    description = "records whether acall ran"
    input_schema = _OkInput
    output_schema = TextResult
    side_effect = SideEffect.READ_ONLY

    def __init__(self) -> None:
        self.calls = 0

    async def acall(self, tool_input: _OkInput) -> ToolOutput:
        self.calls += 1
        return TextResult(result=tool_input.msg)


class _SchemalessTool(AbstractTool):
    name = "schemaless"
    description = "declares no input_schema"
    output_schema = TextResult
    side_effect = SideEffect.READ_ONLY

    def __init__(self) -> None:
        self.calls = 0

    async def acall(self, tool_input: BaseModel) -> ToolOutput:
        self.calls += 1
        return TextResult(result="ran")


class _InstanceCheckRefused(type(BaseModel)):
    def __instancecheck__(cls, instance: object) -> bool:
        raise LookupError("instance check refused")


class _HostileSchema(BaseModel, metaclass=_InstanceCheckRefused):
    msg: str


def _recording_tool_with_schema(schema: object) -> AbstractTool:
    tool = _RecordingTool()
    tool.input_schema = schema  # type: ignore[assignment]
    return tool


_SCHEMA_CASES = {
    "not-a-class": lambda: _recording_tool_with_schema(object()),
    "class-not-a-model": lambda: _recording_tool_with_schema(str),
    "typing-any": lambda: _recording_tool_with_schema(Any),
    "missing": _SchemalessTool,
    "hostile-instance-check": lambda: _recording_tool_with_schema(_HostileSchema),
}


def test_invoke_refuses_an_input_that_is_not_its_input_schema() -> None:
    tool = _RecordingTool()
    with pytest.raises(ToolInputValidationError) as ei:
        asyncio.run(tool.invoke(_OtherInput(msg="x")))
    assert ei.value.tool_name == "recording"
    assert tool.calls == 0


@pytest.mark.parametrize(
    "make_tool", list(_SCHEMA_CASES.values()), ids=list(_SCHEMA_CASES)
)
def test_invoke_refuses_a_tool_without_a_model_input_schema(
    make_tool: Callable[[], AbstractTool],
) -> None:
    tool = make_tool()
    with pytest.raises(ToolInputValidationError) as ei:
        asyncio.run(tool.invoke(_OkInput(msg="x")))
    assert ei.value.tool_name == tool.name
    assert getattr(tool, "calls") == 0


def test_invoke_accepts_a_subclass_of_its_input_schema() -> None:
    tool = _RecordingTool()
    result = asyncio.run(tool.invoke(_OkInputChild(msg="child")))
    assert isinstance(result, TextResult)
    assert result.result == "child"
    assert tool.calls == 1


class _NamelessRaising(AbstractTool):
    description = "raises without a name"
    input_schema = _OkInput
    output_schema = TextResult
    side_effect = SideEffect.READ_ONLY

    async def acall(self, tool_input: _OkInput) -> ToolOutput:
        raise ValueError("boom")


class _NamelessBadReturn(_NamelessRaising):
    async def acall(self, tool_input: _OkInput) -> ToolOutput:
        return object()  # type: ignore[return-value]


class _NonStrName(_NamelessRaising):
    name = 5  # type: ignore[assignment]


class _NameReadRefused(_NamelessRaising):
    @property
    def name(self) -> str:  # type: ignore[override]
        raise ValueError("name read refused")


class _NameReadRefusedBadReturn(_NameReadRefused):
    async def acall(self, tool_input: _OkInput) -> ToolOutput:
        return object()  # type: ignore[return-value]


@pytest.mark.parametrize(
    "tool_class",
    [
        _NamelessRaising,
        _NamelessBadReturn,
        _NonStrName,
        _NameReadRefused,
        _NameReadRefusedBadReturn,
    ],
)
def test_invoke_labels_a_tool_without_a_str_name_by_its_type(
    tool_class: type[AbstractTool],
) -> None:
    with pytest.raises(ToolInvocationError) as ei:
        asyncio.run(tool_class().invoke(_OkInput(msg="x")))
    assert type(ei.value) is ToolInvocationError
    assert ei.value.tool_name == tool_class.__name__


def test_invoke_labels_a_refused_name_read_on_the_input_check() -> None:
    with pytest.raises(ToolInputValidationError) as ei:
        asyncio.run(_NameReadRefused().invoke(_OtherInput(msg="x")))
    assert ei.value.tool_name == "_NameReadRefused"


class _OtherResult(ToolOutput):
    value: str


class _TextResultChild(TextResult):
    pass


class _ReturnsTool(AbstractTool):
    """Declares TextResult and returns whatever result the test hands it."""

    name = "returns"
    description = "returns a given result"
    input_schema = _OkInput
    output_schema = TextResult
    side_effect = SideEffect.READ_ONLY

    def __init__(self, result: object) -> None:
        self.result = result

    async def acall(self, tool_input: _OkInput) -> ToolOutput:
        return self.result  # type: ignore[return-value]


def test_invoke_refuses_a_tool_output_that_is_not_its_declared_schema() -> None:
    tool = _ReturnsTool(_OtherResult(value="x"))
    with pytest.raises(ToolInvocationError) as ei:
        asyncio.run(tool.invoke(_OkInput(msg="x")))
    assert type(ei.value) is ToolInvocationError
    assert ei.value.tool_name == "returns"
    assert str(ei.value) == (
        "Tool 'returns' returned _OtherResult, which is not an instance of its "
        "declared output_schema TextResult."
    )


def test_invoke_passes_a_subclass_of_the_declared_schema() -> None:
    result = _TextResultChild(result="child")
    assert asyncio.run(_ReturnsTool(result).invoke(_OkInput(msg="x"))) is result


class _ClaimsToBeTextResult(_OtherResult):
    """A ToolOutput whose __class__ claims TextResult; its real type is not one."""

    @property  # type: ignore[misc]
    def __class__(self):
        return TextResult


def test_invoke_classifies_the_result_by_its_real_type() -> None:
    tool = _ReturnsTool(_ClaimsToBeTextResult(value="x"))
    with pytest.raises(ToolInvocationError, match="declared output_schema TextResult"):
        asyncio.run(tool.invoke(_OkInput(msg="x")))


class _NoOutputSchemaTool(_ReturnsTool):
    output_schema = None  # type: ignore[assignment]


class _OutputSchemaReadRefused(_ReturnsTool):
    @property
    def output_schema(self) -> type[ToolOutput]:  # type: ignore[override]
        raise ValueError("output_schema read refused")


@pytest.mark.parametrize("tool_class", [_NoOutputSchemaTool, _OutputSchemaReadRefused])
def test_invoke_refuses_a_tool_without_a_tool_output_schema(
    tool_class: type[_ReturnsTool],
) -> None:
    tool = tool_class(TextResult(result="x"))
    with pytest.raises(ToolInvocationError) as ei:
        asyncio.run(tool.invoke(_OkInput(msg="x")))
    assert type(ei.value) is ToolInvocationError
    assert "declares no ToolOutput output_schema" in str(ei.value)
