# test_worker_tool.py
"""Tests for WorkerAgentTool - the worker-as-tool adapter (task 9.8).

Covers the adapter contract in isolation: the wrapped worker's final answer
becomes a TextResult, the conservative EXTERNAL default and per-worker
override, construction-time validation (worker type, side-effect type,
subtask field on a custom schema), and the executor boundary: a bare
planner string normalizes into WorkerSubtaskInput, and a raising worker
becomes a failed ToolCallResult instead of aborting dispatch.
"""

import asyncio

import pytest
from pydantic import BaseModel, Field

from fairlib.core.base_agent import BaseAgent
from fairlib.core.errors import ConfigurationError, ToolInvocationError
from fairlib.core.interfaces.tools import SideEffect, TextResult
from fairlib.core.message import Action
from fairlib.modules.action.executor import ToolExecutor
from fairlib.modules.action.tools.registry import ToolRegistry
from fairlib.modules.agent.worker_tool import WorkerAgentTool, WorkerSubtaskInput


class _EchoWorker(BaseAgent):
    """A worker that records what it was asked and echoes it back."""

    def __init__(self):
        self.seen = []

    async def arun(self, user_input):
        self.seen.append(user_input)
        return f"echo:{user_input}"


class _FailingWorker(BaseAgent):
    async def arun(self, user_input):
        raise ToolInvocationError("worker blew up", tool_name="inner")


def _tool(worker=None, **overrides):
    kwargs = {"name": "echo_worker", "description": "Echoes the subtask."}
    kwargs.update(overrides)
    return WorkerAgentTool(worker if worker is not None else _EchoWorker(), **kwargs)


def test_acall_returns_worker_answer_as_text_result():
    worker = _EchoWorker()
    tool = _tool(worker)

    result = asyncio.run(tool.acall(WorkerSubtaskInput(subtask="add 2 and 2")))

    assert isinstance(result, TextResult)
    assert result.render() == "echo:add 2 and 2"
    assert worker.seen == ["add 2 and 2"]


def test_default_side_effect_is_conservative_external():
    assert _tool().side_effect is SideEffect.EXTERNAL


def test_per_worker_side_effect_override():
    tool = _tool(side_effect=SideEffect.READ_ONLY)
    assert tool.side_effect is SideEffect.READ_ONLY


def test_non_agent_worker_rejected_at_construction():
    with pytest.raises(ConfigurationError):
        WorkerAgentTool(object(), name="w", description="d")


def test_non_side_effect_rejected_at_construction():
    with pytest.raises(ConfigurationError):
        _tool(side_effect="read_only")


def test_custom_schema_without_subtask_field_rejected():
    class _NoSubtask(BaseModel):
        task: str

    with pytest.raises(ConfigurationError):
        _tool(input_schema=_NoSubtask)


def test_custom_schema_with_subtask_and_context_fields_accepted():
    class _WithContext(WorkerSubtaskInput):
        audience: str = Field(default="general")

    tool = _tool(input_schema=_WithContext)

    result = asyncio.run(
        tool.acall(_WithContext(subtask="summarize", audience="cadets"))
    )
    # The default acall forwards the subtask field; extra context fields are
    # for subclasses that override acall.
    assert result.render() == "echo:summarize"


def test_bare_string_input_normalizes_through_real_executor():
    worker = _EchoWorker()
    registry = ToolRegistry()
    registry.register_tool(_tool(worker))
    executor = ToolExecutor(registry)

    results = asyncio.run(executor.aexecute_batch([Action("echo_worker", "hi")]))

    assert results[0].succeeded
    assert results[0].observation == "echo:hi"
    assert results[0].side_effect is SideEffect.EXTERNAL
    assert worker.seen == ["hi"]


def test_raising_worker_becomes_failed_result_not_a_raise():
    registry = ToolRegistry()
    registry.register_tool(_tool(_FailingWorker(), name="fragile"))
    registry.register_tool(_tool(_EchoWorker(), name="sibling"))
    executor = ToolExecutor(registry)

    results = asyncio.run(
        executor.aexecute_batch(
            [Action("fragile", "task a"), Action("sibling", "task b")]
        )
    )

    assert not results[0].succeeded
    assert isinstance(results[0].error, ToolInvocationError)
    # The failing worker never aborts its sibling delegation.
    assert results[1].succeeded
    assert results[1].observation == "echo:task b"
