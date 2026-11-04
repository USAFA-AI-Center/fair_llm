# <NOT_REVIEWED>
"""A tool call's result carries the taint its tool's class declares, or CLEAN when no tool ran."""

from __future__ import annotations

import asyncio
import logging
from typing import Any, List, Optional, Sequence

import pytest
from pydantic import BaseModel

from fairlib.core.authorization import AuthorizationRequest, Decision, Deny
from fairlib.core.errors import (
    ConfigurationError,
    SandboxUnavailableError,
    ToolInvocationError,
)
from fairlib.core.interfaces.authorizer import Authorizer
from fairlib.core.interfaces.tools import AbstractTool
from fairlib.core.interfaces.workspace import AbstractWorkspace
from fairlib.core.message import Action
from fairlib.core.sandbox import (
    ComputeBounds,
    ExecConfinement,
    ExecResult,
    Isolation,
    IsolationLevel,
    ToolRouteKind,
)
from fairlib.core.security_manager import SecurityManager
from fairlib.core.tool_executor import ToolExecutor
from fairlib.core.tool_registry import ToolRegistry
from fairlib.core.types import (
    SideEffect,
    Taint,
    TextResult,
    ToolCallContext,
    ToolCallResult,
    ToolOutput,
)
from fairlib.modules.security.local_workspace import LocalWorkspace

PATIENCE = 5.0
CHILD_PATIENCE = 120.0


class _Input(BaseModel):
    text: str


class _Silent(AbstractTool):
    """Declares no output_taint, so its results read the default."""

    name = "silent"
    description = "Echoes its text."
    input_schema = _Input
    output_schema = TextResult
    side_effect = SideEffect.READ_ONLY

    async def acall(self, tool_input: _Input, context: ToolCallContext) -> ToolOutput:
        if tool_input.text == "fail":
            raise ToolInvocationError("asked to fail", tool_name=self.name)
        return TextResult(result=tool_input.text)


class _Clean(_Silent):
    """Declares CLEAN on its class."""

    name = "clean"
    output_taint = Taint.CLEAN


class _DenyAll(Authorizer):
    name = "deny-all"

    async def authorize(self, request: AuthorizationRequest) -> Decision:
        return Deny("not here")


def _results(
    tool: AbstractTool,
    calls: Sequence[Action],
    *,
    manager: Optional[SecurityManager] = None,
    authorizers: Sequence[Authorizer] = (),
    patience: float = PATIENCE,
) -> List[ToolCallResult]:
    registry = ToolRegistry()
    registry.register_tool(tool)
    executor = ToolExecutor(registry, manager)

    async def drive() -> List[ToolCallResult]:
        async with executor.run(authorizers=authorizers):
            return await executor.aexecute_batch(calls, taint=Taint.CLEAN)

    return asyncio.run(asyncio.wait_for(drive(), patience))


def _call(tool: str, text: str = "hi") -> Action:
    return Action(tool_name=tool, tool_input={"text": text}, call_id="c1")


# The value


def test_a_result_built_by_hand_reads_untrusted() -> None:
    result = ToolCallResult(
        "t", "ok", True, SideEffect.READ_ONLY, output=TextResult(result="ok")
    )
    assert result.taint is Taint.UNTRUSTED


class _ClaimsATaint:
    """A value whose __class__ claims Taint; its real type is its own."""

    __class__ = Taint  # type: ignore[assignment]


@pytest.mark.parametrize(
    "taint", ["clean", None, _ClaimsATaint()], ids=["str", "none", "claimed"]
)
def test_a_result_whose_taint_is_not_a_taint_is_refused(taint: object) -> None:
    with pytest.raises(ConfigurationError, match="taint"):
        ToolCallResult(
            "t",
            "ok",
            True,
            SideEffect.READ_ONLY,
            output=TextResult(result="ok"),
            taint=taint,  # type: ignore[arg-type]
        )


# The executor


@pytest.mark.parametrize(
    ("tool", "taint"),
    [(_Silent(), Taint.UNTRUSTED), (_Clean(), Taint.CLEAN)],
    ids=["silent", "clean"],
)
def test_a_call_that_ran_carries_its_tools_declaration(
    tool: AbstractTool, taint: Taint
) -> None:
    [result] = _results(tool, [_call(tool.name)])
    assert result.succeeded and result.taint is taint


def test_a_call_that_failed_inside_its_tool_carries_the_declaration() -> None:
    [result] = _results(_Silent(), [_call("silent", "fail")])
    assert not result.succeeded and result.dispatched
    assert result.taint is Taint.UNTRUSTED


def test_a_call_to_an_unknown_tool_reads_clean() -> None:
    [result] = _results(_Silent(), [_call("missing")])
    assert not result.dispatched and result.taint is Taint.CLEAN


def test_a_call_whose_input_does_not_validate_reads_clean() -> None:
    call = Action(tool_name="silent", tool_input={"other": 1}, call_id="c1")
    [result] = _results(_Silent(), [call])
    assert not result.dispatched and result.taint is Taint.CLEAN


def test_a_denied_call_reads_clean() -> None:
    [result] = _results(_Silent(), [_call("silent")], authorizers=[_DenyAll()])
    assert not result.dispatched and result.taint is Taint.CLEAN


@pytest.mark.parametrize(
    ("tool", "taint"),
    [(_Silent(), Taint.UNTRUSTED), (_Clean(), Taint.CLEAN)],
    ids=["silent", "clean"],
)
def test_a_call_on_the_bounded_route_carries_the_class_declaration(
    tool: AbstractTool, taint: Taint
) -> None:
    manager = SecurityManager(
        LocalWorkspace(),
        bounded_tools={tool.name: ComputeBounds(wall_seconds=60.0)},
    )
    registry = ToolRegistry()
    registry.register_tool(tool)
    route = ToolExecutor(registry, manager).route_for(tool.name)
    assert route.kind is ToolRouteKind.CHILD and not route.reason
    [result] = _results(
        tool, [_call(tool.name)], manager=manager, patience=CHILD_PATIENCE
    )
    assert result.succeeded, result.observation
    assert result.taint is taint


# The ambient value a loop reads


class _ReadsTheAmbient(_Silent):
    """Records what effective_taint answers from inside its dispatch."""

    name = "reads_ambient"

    def __init__(self, executor_box: List[ToolExecutor]) -> None:
        self.executor_box = executor_box
        self.read: List[Taint] = []

    async def acall(self, tool_input: _Input, context: ToolCallContext) -> ToolOutput:
        self.read.append(self.executor_box[0].effective_taint(Taint.CLEAN))
        return TextResult(result=tool_input.text)


def test_effective_taint_outside_any_dispatch_is_what_the_loop_passes() -> None:
    executor = ToolExecutor(ToolRegistry())
    assert executor.effective_taint(Taint.CLEAN) is Taint.CLEAN
    assert executor.effective_taint(Taint.UNTRUSTED) is Taint.UNTRUSTED


@pytest.mark.parametrize("passed", [Taint.UNKNOWN, Taint.UNTRUSTED])
def test_effective_taint_inside_a_dispatch_is_no_weaker_than_the_dispatch(
    passed: Taint,
) -> None:
    box: List[ToolExecutor] = []
    tool = _ReadsTheAmbient(box)
    registry = ToolRegistry()
    registry.register_tool(tool)
    executor = ToolExecutor(registry)
    box.append(executor)

    async def drive() -> List[ToolCallResult]:
        async with executor.run():
            return await executor.aexecute_batch([_call("reads_ambient")], taint=passed)

    results = asyncio.run(asyncio.wait_for(drive(), PATIENCE))
    assert results[0].succeeded
    assert tool.read == [passed]


def test_effective_taint_refuses_a_value_that_is_not_a_taint() -> None:
    executor = ToolExecutor(ToolRegistry())
    with pytest.raises(ConfigurationError, match="taint"):
        executor.effective_taint("clean")  # type: ignore[arg-type]


# A bounded run whose backend answers below the level it was asked for


class _AnswersBelow(AbstractWorkspace):
    """Declares both levels, runs nothing and answers at the level it is given.

    answer is the level every exec reports.
    """

    def __init__(self, answer: IsolationLevel) -> None:
        self.answer = answer
        self.commands: List[Sequence[str]] = []

    @property
    def isolation(self) -> Isolation:
        return Isolation(
            levels=frozenset({IsolationLevel.BOUNDED, IsolationLevel.ISOLATED}),
            fairlib_inside=True,
        )

    async def exec(
        self,
        command: Sequence[str],
        *,
        cwd: Optional[str],
        stdin: Optional[bytes],
        limits: ComputeBounds,
        required: IsolationLevel,
        confinement: ExecConfinement,
        label: str,
    ) -> ExecResult:
        self.commands.append(tuple(command))
        return ExecResult(
            exit_code=0,
            stdout=b"",
            stderr=b"",
            timed_out=False,
            level=self.answer,
            truncated=frozenset(),
            duration_seconds=0.0,
        )


class _IsolatedSilent(_Silent):
    """Runs in an isolated child, rebuilt there from its class."""

    name = "isolated"
    isolation = IsolationLevel.ISOLATED


class _RunsACommand(_Silent):
    """Runs one command through its workspace at the isolated level, in this process."""

    name = "runs_a_command"
    exec_isolation = IsolationLevel.ISOLATED
    executables = ("true",)

    async def acall(self, tool_input: _Input, context: ToolCallContext) -> ToolOutput:
        await context.workspace.exec(["true"])
        return TextResult(result=tool_input.text)


_BEFORE_ANY_CHILD = "before any child ran"
_BELOW_ITS_LEVEL = (
    "The run this call was sent to did not reach the level the tool needs, so "
    "its result is not used. The tool may have run, and any change it made stands."
)


@pytest.mark.parametrize(
    "tool", [_IsolatedSilent(), _RunsACommand()], ids=["dispatch", "exec"]
)
def test_a_run_answered_below_its_level_after_the_backend_ran_reads_that_it_ran(
    tool: AbstractTool, caplog: pytest.LogCaptureFixture
) -> None:
    backend = _AnswersBelow(IsolationLevel.BOUNDED)
    with caplog.at_level(logging.WARNING, logger="fairlib.core.tool_executor"):
        [result] = _results(tool, [_call(tool.name)], manager=SecurityManager(backend))
    assert len(backend.commands) == 1
    assert not result.succeeded and result.dispatched
    assert result.taint is Taint.UNTRUSTED
    assert result.error is not None and not result.error.refused
    assert _BELOW_ITS_LEVEL in result.observation
    assert "separate process" not in result.observation
    assert "none can be started" not in result.observation
    lines = [r.getMessage() for r in caplog.records]
    assert any(tool.name in line and "may have run" in line for line in lines)
    assert not any(_BEFORE_ANY_CHILD in line for line in lines)


class _OnlyBounded(_AnswersBelow):
    """Declares the bounded level alone, so the driver refuses an isolated run itself."""

    @property
    def isolation(self) -> Isolation:
        return Isolation(
            levels=frozenset({IsolationLevel.BOUNDED}), fairlib_inside=True
        )


def test_an_exec_the_driver_refuses_before_its_backend_reads_that_no_child_ran(
    caplog: pytest.LogCaptureFixture,
) -> None:
    backend = _OnlyBounded(IsolationLevel.ISOLATED)
    tool = _RunsACommand()
    with caplog.at_level(logging.WARNING, logger="fairlib.core.tool_executor"):
        [result] = _results(tool, [_call(tool.name)], manager=SecurityManager(backend))
    assert backend.commands == []
    assert not result.succeeded and result.error is not None
    assert result.error.refused
    lines = [r.getMessage() for r in caplog.records]
    assert any(_BEFORE_ANY_CHILD in line for line in lines), lines


class _RefusesInExec(_AnswersBelow):
    """Refuses every exec typed, as the contract lets a backend refuse, with nothing run."""

    async def exec(self, command: Sequence[str], **fields: Any) -> ExecResult:
        self.commands.append(tuple(command))
        raise SandboxUnavailableError(
            "this host cannot confine the run", required=IsolationLevel.ISOLATED
        )


@pytest.mark.parametrize(
    ("tool", "dispatched"),
    [(_IsolatedSilent(), False), (_RunsACommand(), True)],
    ids=["dispatch", "exec"],
)
def test_a_backends_typed_refusal_reads_that_no_child_ran(
    tool: AbstractTool, dispatched: bool, caplog: pytest.LogCaptureFixture
) -> None:
    backend = _RefusesInExec(IsolationLevel.ISOLATED)
    with caplog.at_level(logging.WARNING, logger="fairlib.core.tool_executor"):
        [result] = _results(tool, [_call(tool.name)], manager=SecurityManager(backend))
    assert len(backend.commands) == 1
    assert not result.succeeded and result.error is not None
    assert result.error.refused
    # An exec tool's own body ran in this process; a dispatch reached no tool.
    assert result.dispatched is dispatched
    assert result.taint is (Taint.UNTRUSTED if dispatched else Taint.CLEAN)
    lines = [r.getMessage() for r in caplog.records]
    assert any(_BEFORE_ANY_CHILD in line for line in lines), lines
