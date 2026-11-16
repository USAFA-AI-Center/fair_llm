# tests/modules/security/test_an_adopters_exec_tool.py
"""An adopter's exec tool, end to end, on a real backend through a real agent.

The tool declares a level and awaits context.workspace.exec. A scripted model stands
for the language model; the child, its confinement, its exit code and its bytes are
real. Every wait carries a bound.
"""

from __future__ import annotations

import asyncio
import json
import logging
from pathlib import Path
from typing import Any, Callable, List, Optional, Sequence

import pytest

import fairlib.core.config as config_mod
from fairlib.core.capability_bag import CapabilityBag
from fairlib.core.chat_model import ChatModel
from fairlib.core.config_schemas import ComputeToolLimits
from fairlib.core.events import BoundedRunEvent
from fairlib.core.interfaces.tools import AbstractTool
from fairlib.core.sandbox import Bound, ComputeBounds, IsolationLevel, PathGrants
from fairlib.core.security_manager import SecurityManager
from fairlib.core.tool_executor import ToolExecutor
from fairlib.core.tool_registry import ToolRegistry
from fairlib.core.types import (
    ModelDescription,
    SideEffect,
    StringInput,
    TextResult,
    ToolCallContext,
    ToolOutput,
)
from fairlib.modules.agent.simple_agent import SimpleAgent
from fairlib.modules.planning.react_planner import ReActPlanner
from fairlib.modules.security.local_workspace import LocalWorkspace
from tests.fake_adapter import FakeAdapter, fake_capabilities
from tests.modules.conftest import supported_host_only
from tests.modules.security.sandbox_helpers import isolation_supported

_PATIENCE = 60.0
_MODEL = "fake-exec-model"
_AUDIT_LOGGER = "fairlib.core.managed_workspace"
_SAYS = "import sys; sys.stdout.write('out'); sys.stderr.write('err'); sys.exit(3)"
_Outcome = BoundedRunEvent.Outcome


class _IsolatedExec(AbstractTool):
    """What an adopter writes: declarations, and one awaited call of the workspace."""

    name = "adopters_exec"
    description = "Runs one Python one-liner."
    input_schema = StringInput
    output_schema = TextResult
    side_effect = SideEffect.READ_ONLY
    exec_isolation = IsolationLevel.ISOLATED
    executables = ("python3",)

    def __init__(self, grants: Optional[PathGrants] = None) -> None:
        self.path_grants = grants
        self.results: List[Any] = []

    async def acall(
        self, tool_input: StringInput, context: ToolCallContext
    ) -> ToolOutput:
        result = await context.workspace.exec(["python3", "-c", tool_input.input])
        self.results.append(result)
        return TextResult(result=f"exit {result.exit_code}")


class _BoundedExec(_IsolatedExec):
    exec_isolation = IsolationLevel.BOUNDED


class _Adapter(FakeAdapter):
    def __init__(self, replies: Sequence[str]) -> None:
        remaining = list(replies)

        def answer(request: Any) -> str:
            return remaining.pop(0)

        super().__init__(
            answer,
            capabilities=fake_capabilities(streaming=False),
            description=ModelDescription("_scripted", _MODEL, "mal", {}),
        )


def _calls(tool_name: str, code: str) -> str:
    return json.dumps(
        {
            "thought": "call",
            "action": {"tool_name": tool_name, "tool_input": {"input": code}},
        }
    )


_FINAL = json.dumps(
    {
        "thought": "done",
        "action": {"tool_name": "final_answer", "tool_input": {"text": "done"}},
    }
)


def _ran(
    tool: _IsolatedExec, code: str, manager: SecurityManager
) -> tuple[Any, List[BoundedRunEvent]]:
    """One real agent run calling tool once with code: the result and the events."""
    registry = ToolRegistry()
    registry.register_tool(tool)
    llm = ChatModel(_Adapter([_calls(tool.name, code), _FINAL]))
    agent = SimpleAgent(
        llm=llm,
        planner=ReActPlanner(llm, registry),
        tool_executor=ToolExecutor(registry, manager),
        max_steps=3,
    )
    seen: List[BoundedRunEvent] = []
    agent.events.subscribe(BoundedRunEvent, seen.append)
    answer = asyncio.run(asyncio.wait_for(agent.arun("run it"), _PATIENCE))
    assert answer == "done"
    (result,) = tool.results
    return result, seen


def _audit_lines(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [
        record.getMessage()
        for record in caplog.records
        if record.name == _AUDIT_LOGGER and record.levelno == logging.INFO
    ]


def _assert_one_audit_line(
    caplog: pytest.LogCaptureFixture, tool_name: str, level: str, outcome: str
) -> None:
    """The call wrote one audit line, naming its tool, its level and how it ended."""
    (line,) = _audit_lines(caplog)
    assert f"label={tool_name!r}" in line
    assert f"required={level} " in line
    assert f"outcome={outcome} " in line


@pytest.fixture
def audit(caplog: pytest.LogCaptureFixture) -> pytest.LogCaptureFixture:
    caplog.set_level(logging.INFO, logger=_AUDIT_LOGGER)
    return caplog


def _bag(*prefixes: Path) -> CapabilityBag:
    return CapabilityBag.from_grants(
        tools=[_IsolatedExec.name],
        path_prefixes=[str(path) for path in prefixes],
        models=[_MODEL],
    )


@supported_host_only
class TestAnAdoptersExecTool:
    @isolation_supported
    def test_isolated_a_real_child_answers_with_its_exit_code_and_bytes(
        self, audit: pytest.LogCaptureFixture
    ) -> None:
        result, seen = _ran(_IsolatedExec(), _SAYS, SecurityManager(LocalWorkspace()))
        assert result.exit_code == 3
        assert result.stdout == b"out"
        assert result.stderr == b"err"
        assert result.level is IsolationLevel.ISOLATED
        (event,) = seen
        assert event.outcome is _Outcome.COMPLETED
        assert event.tool_name == _IsolatedExec.name
        assert event.achieved is IsolationLevel.ISOLATED
        _assert_one_audit_line(audit, _IsolatedExec.name, "isolated", "completed")
        assert "achieved=isolated " in _audit_lines(audit)[0]

    def test_bounded_a_real_child_answers_with_its_exit_code_and_bytes(
        self, audit: pytest.LogCaptureFixture
    ) -> None:
        result, seen = _ran(_BoundedExec(), _SAYS, SecurityManager(LocalWorkspace()))
        assert result.exit_code == 3
        assert result.stdout == b"out"
        assert result.stderr == b"err"
        assert result.level is IsolationLevel.BOUNDED
        (event,) = seen
        assert event.outcome is _Outcome.COMPLETED
        _assert_one_audit_line(audit, _BoundedExec.name, "bounded", "completed")
        assert "achieved=bounded " in _audit_lines(audit)[0]

    @isolation_supported
    def test_under_a_bag_the_child_reads_only_what_the_cut_left(
        self, tmp_path: Path, audit: pytest.LogCaptureFixture
    ) -> None:
        kept = tmp_path / "kept"
        dropped = tmp_path / "dropped"
        kept.mkdir()
        dropped.mkdir()
        (kept / "note").write_text("kept")
        (dropped / "note").write_text("dropped")
        tool = _IsolatedExec(PathGrants(read=(str(kept), str(dropped))))
        code = (
            f"print(open({str(kept / 'note')!r}).read())\n"
            "try:\n"
            f"    open({str(dropped / 'note')!r})\n"
            "except OSError as exc:\n"
            "    print(type(exc).__name__)\n"
        )
        result, seen = _ran(
            tool, code, SecurityManager(LocalWorkspace(), capability_bag=_bag(kept))
        )
        assert result.exit_code == 0
        assert result.stdout.split() == [b"kept", b"PermissionError"]
        assert [event.outcome for event in seen] == [_Outcome.COMPLETED]
        _assert_one_audit_line(audit, tool.name, "isolated", "completed")

    @isolation_supported
    def test_under_a_bag_a_tool_declaring_no_grants_reads_nothing_it_grants(
        self, tmp_path: Path
    ) -> None:
        (tmp_path / "note").write_text("granted to the bag")
        code = (
            "try:\n"
            f"    open({str(tmp_path / 'note')!r})\n"
            "except OSError as exc:\n"
            "    print(type(exc).__name__)\n"
        )
        result, _ = _ran(
            _IsolatedExec(),
            code,
            SecurityManager(LocalWorkspace(), capability_bag=_bag(tmp_path)),
        )
        assert result.stdout.split() == [b"PermissionError"]

    @pytest.mark.parametrize(
        "tool",
        [_BoundedExec, pytest.param(_IsolatedExec, marks=isolation_supported)],
        ids=["bounded", "isolated"],
    )
    def test_a_wall_bound_from_its_settings_entry_stops_the_run_in_its_tool(
        self,
        compute: Callable[..., None],
        audit: pytest.LogCaptureFixture,
        tool: type[_IsolatedExec],
    ) -> None:
        compute(tools={tool.name: ComputeToolLimits(wall_seconds=1)})
        result, seen = _ran(
            tool(), "import time; time.sleep(600)", SecurityManager(LocalWorkspace())
        )
        assert result.timed_out is True
        assert result.exit_code is None
        (event,) = seen
        assert event.outcome is _Outcome.BOUND_TRIPPED
        assert event.bound is Bound.WALL
        assert event.bounds.wall_seconds == 1
        assert tool.exec_isolation is not None
        _assert_one_audit_line(
            audit, tool.name, tool.exec_isolation.value, "bound_tripped:wall"
        )

    @pytest.mark.parametrize(
        "tool",
        [_BoundedExec, pytest.param(_IsolatedExec, marks=isolation_supported)],
        ids=["bounded", "isolated"],
    )
    def test_a_wall_bound_named_for_it_on_the_manager_stops_the_run_in_its_tool(
        self, audit: pytest.LogCaptureFixture, tool: type[_IsolatedExec]
    ) -> None:
        manager = SecurityManager(
            LocalWorkspace(),
            bounded_tools={tool.name: ComputeBounds(wall_seconds=1, output_bytes=64)},
        )
        result, seen = _ran(tool(), "import time; time.sleep(600)", manager)
        assert result.timed_out is True
        (event,) = seen
        assert event.outcome is _Outcome.BOUND_TRIPPED
        assert event.bound is Bound.WALL
        assert event.tool_name == tool.name
        assert (event.bounds.wall_seconds, event.bounds.output_bytes) == (1, 64)
        assert tool.exec_isolation is not None
        _assert_one_audit_line(
            audit, tool.name, tool.exec_isolation.value, "bound_tripped:wall"
        )

    @isolation_supported
    def test_a_settings_entry_bounds_it_under_a_manager_from_settings(
        self, compute: Callable[..., None], audit: pytest.LogCaptureFixture
    ) -> None:
        compute(
            tools={
                _IsolatedExec.name: ComputeToolLimits(wall_seconds=1, output_bytes=64)
            }
        )
        manager = SecurityManager.from_settings(config_mod.settings, LocalWorkspace())
        result, seen = _ran(_IsolatedExec(), "print('x' * 1000)", manager)
        assert result.exit_code == 0
        assert result.stdout == b"x" * 64
        (event,) = seen
        assert event.outcome is _Outcome.COMPLETED
        assert (event.bounds.wall_seconds, event.bounds.output_bytes) == (1, 64)
        _assert_one_audit_line(audit, _IsolatedExec.name, "isolated", "completed")
