# <NOT_REVIEWED>
"""ToolExecutor.route_for answers how a dispatch of a tool runs, as the dispatch decides it."""

from __future__ import annotations

import asyncio
from typing import Any, Optional, Sequence

import pytest

from fairlib.core.errors import (
    ConfigurationError,
    SandboxUnavailableError,
    ToolInvocationError,
)
from fairlib.core.interfaces.tools import AbstractTool
from fairlib.core.interfaces.workspace import AbstractWorkspace
from fairlib.core.message import Action
from fairlib.core.sandbox import (
    ComputeBounds,
    ExecConfinement,
    ExecResult,
    Isolation,
    IsolationLevel,
    ToolRoute,
    ToolRouteKind,
)
from fairlib.core.security_manager import SecurityManager
from fairlib.core.tool_executor import ToolExecutor
from fairlib.core.tool_registry import ToolRegistry
from fairlib.core.types import (
    SideEffect,
    StringInput,
    TextResult,
    ToolCallContext,
    ToolOutput,
)

BOUNDED = IsolationLevel.BOUNDED
ISOLATED = IsolationLevel.ISOLATED


class _Backend(AbstractWorkspace):
    """A workspace that declares the levels it was given and runs every command at once."""

    def __init__(self, levels: frozenset, *, fairlib_inside: bool = True) -> None:
        self._levels = levels
        self._fairlib_inside = fairlib_inside

    @property
    def isolation(self) -> Isolation:
        return Isolation(levels=self._levels, fairlib_inside=self._fairlib_inside)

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
        return ExecResult(
            exit_code=0,
            stdout=b"ran",
            stderr=b"",
            timed_out=False,
            level=required,
            truncated=frozenset(),
            duration_seconds=0.0,
        )


class _Echo(AbstractTool):
    name = "echo"
    description = "Echo the input."
    input_schema = StringInput
    output_schema = TextResult
    side_effect = SideEffect.READ_ONLY

    def __init__(self) -> None:
        self.calls = 0

    async def acall(
        self, tool_input: StringInput, context: ToolCallContext
    ) -> ToolOutput:
        self.calls += 1
        return TextResult(result=f"echo: {tool_input.input}")


class _Isolated(_Echo):
    isolation = ISOLATED


class _ReadsHost(_Echo):
    reads_host = True


class _Exec(_Echo):
    exec_isolation = ISOLATED

    async def acall(
        self, tool_input: StringInput, context: ToolCallContext
    ) -> ToolOutput:
        self.calls += 1
        result = await context.workspace.exec(["true"])
        return TextResult(result=result.stdout.decode())


def _executor(
    tool: AbstractTool, manager: Optional[SecurityManager] = None
) -> ToolExecutor:
    registry = ToolRegistry()
    registry.register_tool(tool)
    return ToolExecutor(registry, manager)


def _dispatched(executor: ToolExecutor, name: str = "echo") -> Any:
    async def in_a_run():
        async with executor.run():
            (result,) = await executor.aexecute_batch(
                [Action(tool_name=name, tool_input={"input": "hi"})]
            )
            return result

    return asyncio.run(asyncio.wait_for(in_a_run(), 10))


def test_an_in_process_tool_routes_in_process_and_runs_there():
    tool = _Echo()
    executor = _executor(tool)
    assert executor.route_for("echo") == ToolRoute(ToolRouteKind.IN_PROCESS)
    assert _dispatched(executor).succeeded
    assert tool.calls == 1


def test_an_isolated_tool_with_no_manager_routes_to_a_child_it_cannot_reach():
    tool = _Isolated()
    executor = _executor(tool)
    route = executor.route_for("echo")
    assert route.kind is ToolRouteKind.CHILD
    assert "no security manager" in route.reason
    result = _dispatched(executor)
    assert not result.succeeded
    assert isinstance(result.error.__cause__, SandboxUnavailableError)
    assert route.reason in str(result.error.__cause__)
    assert tool.calls == 0


def test_a_child_route_names_a_level_the_manager_does_not_reach():
    executor = _executor(_Isolated(), SecurityManager(_Backend(frozenset({BOUNDED}))))
    route = executor.route_for("echo")
    assert route.kind is ToolRouteKind.CHILD
    assert "isolated" in route.reason and "bounded" in route.reason


def test_a_child_route_the_manager_reaches_has_no_reason():
    executor = _executor(
        _Isolated(), SecurityManager(_Backend(frozenset({BOUNDED, ISOLATED})))
    )
    assert executor.route_for("echo") == ToolRoute(ToolRouteKind.CHILD)


def test_an_instance_weaker_than_its_class_is_refused_as_the_dispatch_refuses_it():
    tool = _Isolated()
    tool.isolation = None
    executor = _executor(tool)
    route = executor.route_for("echo")
    assert route.kind is ToolRouteKind.REFUSED
    assert "never lower it" in route.reason
    result = _dispatched(executor)
    assert not result.succeeded
    assert route.reason in str(result.error.__cause__)
    assert tool.calls == 0


def test_an_exec_tool_routes_through_the_driver_at_its_class_level():
    tool = _Exec()
    executor = _executor(tool, SecurityManager(_Backend(frozenset({ISOLATED}))))
    assert executor.route_for("echo") == ToolRoute(ToolRouteKind.EXEC)
    result = _dispatched(executor)
    assert result.succeeded, result.error
    assert result.observation == "ran"
    assert tool.calls == 1


@pytest.mark.parametrize(
    "manager, fragment",
    [
        (None, "no security manager"),
        (SecurityManager(_Backend(frozenset({BOUNDED}))), "does not reach"),
    ],
)
def test_an_exec_tool_whose_level_is_not_reached_says_why(manager, fragment):
    tool = _Exec()
    executor = _executor(tool, manager)
    route = executor.route_for("echo")
    assert route.kind is ToolRouteKind.EXEC
    assert fragment in route.reason
    result = _dispatched(executor)
    assert not result.succeeded
    assert tool.calls == 1


def test_a_tool_its_workspace_cannot_host_is_refused_by_the_wiring_check():
    manager = SecurityManager(_Backend(frozenset({ISOLATED}), fairlib_inside=False))
    tool = _ReadsHost()
    executor = _executor(tool, manager)
    route = executor.route_for("echo")
    assert route.kind is ToolRouteKind.REFUSED
    assert "reads_host" in route.reason
    with pytest.raises(ConfigurationError) as refused:
        _dispatched(executor)
    assert str(refused.value) == route.reason
    assert tool.calls == 0


def test_an_unknown_name_is_refused():
    route = _executor(_Echo()).route_for("nothing")
    assert route.kind is ToolRouteKind.REFUSED
    assert "nothing" in route.reason


class _BrokenPolicy(SecurityManager):
    def compute_bounds_for(self, tool, *, tool_name=None):
        raise RuntimeError("policy broke")


class _TypedRefusingPolicy(SecurityManager):
    def compute_bounds_for(self, tool, *, tool_name=None):
        raise SandboxUnavailableError(
            "no level here", required=ISOLATED, available=frozenset()
        )


def test_a_refused_route_names_the_type_of_a_raw_raise():
    route = _executor(_Echo(), _BrokenPolicy(_Backend(frozenset()))).route_for("echo")
    assert route.kind is ToolRouteKind.REFUSED
    assert route.reason == "RuntimeError: policy broke"


def test_a_refused_route_reads_a_fairlib_error_by_its_text_alone():
    manager = _TypedRefusingPolicy(_Backend(frozenset()))
    route = _executor(_Echo(), manager).route_for("echo")
    assert route.kind is ToolRouteKind.REFUSED
    assert route.reason.startswith("no level here")


def test_a_route_is_a_frozen_value():
    route = ToolRoute(ToolRouteKind.IN_PROCESS)
    with pytest.raises(Exception):
        route.reason = "changed"  # type: ignore[misc]
    assert route.reason == ""


def test_the_dispatch_refusal_with_no_manager_is_typed():
    executor = _executor(_Isolated())

    async def in_a_run():
        async with executor.run():
            return await executor.aexecute("echo", {"input": "hi"})

    with pytest.raises(ToolInvocationError) as raised:
        asyncio.run(asyncio.wait_for(in_a_run(), 10))
    assert isinstance(raised.value.__cause__, SandboxUnavailableError)
