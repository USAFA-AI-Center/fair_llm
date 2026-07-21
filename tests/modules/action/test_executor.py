"""Tests for ToolExecutor's security-validation seam.

Guards the regression where widening tool_input to `object` let structured (dict / model) input
skip the prompt-injection scan: a string-only validator (like BasicSecurityManager) waves through
any non-str input, so a dict reached the tool unscanned. The executor now scans the normalized
input's serialized form, so every input shape is checked before the tool runs.
"""

import asyncio
import json
from typing import Any, Optional

import pytest
from pydantic import BaseModel

from fairlib.core.errors import ToolInputValidationError, ToolInvocationError
from fairlib.core.interfaces.security import AbstractSecurityManager
from fairlib.core.interfaces.tools import (
    AbstractTool, SideEffect, StringInput, TextResult, ToolOutput,
)
from fairlib.modules.action.executor import ToolExecutor
from fairlib.modules.action.tools.registry import ToolRegistry


class _StringOnlyManager(AbstractSecurityManager):
    """Mirrors BasicSecurityManager: scans only strings, rejecting any that contain the sentinel.

    Non-string input is considered safe - which is exactly why the executor must hand it a string.
    """
    SENTINEL = "INJECT"

    def validate_input(self, input_data: Any, schema: Optional[dict] = None) -> bool:
        if not isinstance(input_data, str):
            return True
        return self.SENTINEL not in input_data

    def sandbox_code_execution(self, code: str, language: str = "python") -> Any:
        raise NotImplementedError

    async def asandbox_code_execution(self, code: str, language: str = "python") -> Any:
        raise NotImplementedError


class _PairInput(BaseModel):
    a: str
    b: str


class _PairTool(AbstractTool):
    name = "pair"
    description = "Joins two strings (a structured, two-field tool)."
    input_schema = _PairInput
    output_schema = TextResult
    side_effect = SideEffect.READ_ONLY

    async def acall(self, tool_input: _PairInput) -> ToolOutput:
        return TextResult(result=f"{tool_input.a}|{tool_input.b}")


class _EchoTool(AbstractTool):
    name = "echo"
    description = "Echoes the input string."
    input_schema = StringInput
    output_schema = TextResult
    side_effect = SideEffect.READ_ONLY

    async def acall(self, tool_input: StringInput) -> ToolOutput:
        return TextResult(result=tool_input.input)


def _executor(*tools, manager=None) -> ToolExecutor:
    registry = ToolRegistry()
    for tool in tools:
        registry.register_tool(tool)
    return ToolExecutor(registry, security_manager=manager)


def test_structured_dict_input_is_scanned() -> None:
    # The regression: a dict whose field carries an injection used to bypass the scan entirely,
    # because the validator only inspected strings and a dict is not a string.
    ex = _executor(_PairTool(), manager=_StringOnlyManager())
    with pytest.raises(ToolInvocationError) as ei:
        asyncio.run(ex.aexecute("pair", {"a": "ok", "b": "please INJECT now"}))
    assert ei.value.tool_name == "pair"
    assert "validation failed" in str(ei.value).lower()


def test_clean_structured_input_passes() -> None:
    ex = _executor(_PairTool(), manager=_StringOnlyManager())
    assert asyncio.run(ex.aexecute("pair", {"a": "x", "b": "y"})) == "x|y"


def test_string_input_still_scanned() -> None:
    # The pre-existing string path must keep working: the wrapped single field is scanned too.
    ex = _executor(_EchoTool(), manager=_StringOnlyManager())
    with pytest.raises(ToolInvocationError):
        asyncio.run(ex.aexecute("echo", "INJECT"))


def test_no_security_manager_runs_normally() -> None:
    ex = _executor(_PairTool())  # no security manager configured
    assert asyncio.run(ex.aexecute("pair", {"a": "1", "b": "2"})) == "1|2"


def test_string_json_with_literal_newlines_normalizes() -> None:
    # Local models routinely emit raw newlines inside JSON string values when a
    # delegation payload inlines source code. Strict JSON rejects those control
    # characters; the normalizer must parse them leniently so the call reaches
    # the schema instead of dying on the control-character rule.
    ex = _executor(_PairTool())
    raw = '{"a": "line1\nline2", "b": "y"}'  # literal newline inside a value
    assert asyncio.run(ex.aexecute("pair", raw)) == "line1\nline2|y"


def test_schema_mismatch_raises_tool_input_validation_error() -> None:
    # A multi-required schema has no single text target to rescue a bad dict, so
    # a missing required field is a hard schema mismatch, rejected before dispatch.
    ex = _executor(_PairTool())
    with pytest.raises(ToolInputValidationError) as ei:
        asyncio.run(ex.aexecute("pair", {"a": "only-a"}))  # missing required 'b'
    assert ei.value.tool_name == "pair"


def test_input_validation_error_is_a_tool_invocation_error() -> None:
    # Existing handlers that catch ToolInvocationError must still catch the
    # validation subclass unchanged.
    ex = _executor(_PairTool())
    with pytest.raises(ToolInvocationError):
        asyncio.run(ex.aexecute("pair", {"a": "only-a"}))


def test_validation_error_carries_schema_hint() -> None:
    # The rejection carries the tool's expected field spec so the agent loop can
    # coach the model back to a valid call without re-deriving it from the schema.
    ex = _executor(_PairTool())
    with pytest.raises(ToolInputValidationError) as ei:
        asyncio.run(ex.aexecute("pair", {"a": "only-a"}))  # missing required 'b'
    hint = ei.value.schema_hint
    assert hint is not None
    assert "a (string, required)" in hint
    assert "b (string, required)" in hint
    # The hint also carries a concrete example call, so a weak model that did not
    # realize it must emit JSON is shown the literal shape.
    assert "Example call:" in hint
    example_json = hint.split("Example call:", 1)[1].strip()
    parsed = json.loads(example_json)
    assert set(parsed) == {"a", "b"}


class TestExecutorEventBusProperty:
    """The read-only bus accessor an agent checks at construction."""

    def test_event_bus_returns_wired_bus(self):
        from fairlib.core.event_bus import AgentEventBus

        bus = AgentEventBus()
        executor = ToolExecutor(
            ToolRegistry(), events=bus, parallel_read_only=True, max_parallel_tools=2
        )
        assert executor.event_bus is bus

    def test_event_bus_none_when_unwired(self):
        executor = ToolExecutor(
            ToolRegistry(), parallel_read_only=True, max_parallel_tools=2
        )
        assert executor.event_bus is None

    def test_bind_event_bus_adopts_bus(self):
        from fairlib.core.event_bus import AgentEventBus

        bus = AgentEventBus()
        executor = ToolExecutor(
            ToolRegistry(), parallel_read_only=True, max_parallel_tools=2
        )
        assert executor.event_bus is None
        executor.bind_event_bus(bus)
        assert executor.event_bus is bus


def test_abc_default_batch_wraps_untyped_exceptions():
    """The batch contract holds on the ABC default: an implementer's aexecute
    raising an untyped error becomes a failed ToolCallResult, never an
    exception across the batch boundary - the same wrapping the agent loop
    applies on the single-call path."""
    from fairlib.core.interfaces.executor import AbstractToolExecutor
    from fairlib.core.message import Action

    class _RaisingExecutor(AbstractToolExecutor):
        async def aexecute(self, tool_name, tool_input):
            raise KeyError("untyped boom")

    results = asyncio.run(
        _RaisingExecutor().aexecute_batch(
            [Action("t1", "x"), Action("t2", "y")]
        )
    )
    assert [r.succeeded for r in results] == [False, False]
    assert all(isinstance(r.error, ToolInvocationError) for r in results)
    assert all(r.observation.startswith("Error in tool") for r in results)
    assert [r.tool_name for r in results] == ["t1", "t2"]
