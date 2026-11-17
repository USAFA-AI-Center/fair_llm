# tests/core/test_a_manager_seam_takes_a_security_manager.py
"""Every place an adopter hands fairlib a security manager takes a SecurityManager.

Anything else is refused there, typed, at the line that passes it: a duck with
every method, a mock, an object whose class claims the type. A subclass passes. A
seam that takes no manager of its own (a SimpleAgent and an MCPServer read their
executor's) meets the same refusal on the executor they are given.
"""

from __future__ import annotations

import asyncio
import json
import logging
import subprocess
import sys
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional, Sequence
from unittest.mock import MagicMock

import pytest

from fairlib.conformance.partners import ScriptedAdapter
from fairlib.core.capability_bag import CapabilityBag
from fairlib.core.chat_model import ChatModel
from fairlib.core.config import settings
from fairlib.core.errors import ConfigurationError, SandboxUnavailableError
from fairlib.core.interfaces.agent import AbstractAgent
from fairlib.core.interfaces.tools import AbstractTool
from fairlib.core.interfaces.workspace import AbstractWorkspace
from fairlib.core.sandbox import (
    ComputeBounds,
    ExecConfinement,
    ExecResult,
    Isolation,
    IsolationLevel,
)
from fairlib.core.security_context import (
    current_security_manager,
    reset_security_manager,
    security_manager_scope,
    set_security_manager,
)
from fairlib.core.security_manager import SecurityManager
from fairlib.core.tool_executor import ToolExecutor
from fairlib.core.tool_registry import ToolRegistry
from fairlib.core.types import (
    CheckContext,
    CheckResult,
    ModelDescription,
    SideEffect,
    StringInput,
    TaskSpec,
    TextResult,
    ToolCallContext,
    ToolOutput,
)
from fairlib.evaluation.composition import grid_builder
from fairlib.modules.agent.factory import AgentFactory
from fairlib.modules.agent.simple_agent import SimpleAgent
from fairlib.modules.agent.worker_manager import build_worker_manager
from fairlib.modules.agent.worker_tool import WorkerAgentTool, _host_workspace
from fairlib.modules.mcp.server.mcp_server import MCPServer
from fairlib.modules.planning.react_planner import ReActPlanner
from fairlib.modules.security.local_workspace import LocalWorkspace
from tests.fake_adapter import FakeAdapter, fake_capabilities

_SEAM_MODEL = "fake-seam-model"


def _model() -> ChatModel:
    return ChatModel(ScriptedAdapter(["a reply"] * 4))


def _manager(agent: AbstractAgent) -> SecurityManager:
    """The manager on the agent's executor, which the test expects to be there."""
    assert agent.tool_executor is not None
    manager = agent.tool_executor.security_manager
    assert manager is not None
    return manager


def _agent(executor: ToolExecutor | None = None) -> SimpleAgent:
    llm = _model()
    registry = executor.tool_registry if executor is not None else ToolRegistry()
    return SimpleAgent(llm, ReActPlanner(llm, registry), tool_executor=executor)


def _worker_tools() -> list:
    return [WorkerAgentTool(_agent(), name="Worker", description="Works.")]


def _set_on_an_executor(value: object) -> None:
    ToolExecutor(ToolRegistry()).security_manager = value  # pyright: ignore[reportAttributeAccessIssue]


def _bind(value: object) -> None:
    reset_security_manager(set_security_manager(value))  # pyright: ignore[reportArgumentType]


def _scope(value: object) -> None:
    with security_manager_scope(value):  # pyright: ignore[reportArgumentType]
        pass


@dataclass(frozen=True)
class _Seam:
    owner: str
    passes: Callable[[object], object]
    takes_none: bool = True


_SEAMS = {
    "ToolExecutor": _Seam(
        "ToolExecutor",
        lambda value: ToolExecutor(ToolRegistry(), value),  # pyright: ignore[reportArgumentType]
    ),
    "ToolExecutor.security_manager": _Seam(
        "ToolExecutor",
        _set_on_an_executor,
    ),
    "set_security_manager": _Seam("set_security_manager", _bind),
    "security_manager_scope": _Seam("set_security_manager", _scope),
    "build_worker_manager": _Seam(
        "build_worker_manager",
        lambda value: build_worker_manager(
            _model(),
            _worker_tools(),
            security_manager=value,  # pyright: ignore[reportArgumentType]
        ),
    ),
    "SimpleAgent": _Seam(
        "ToolExecutor",
        lambda value: _agent(ToolExecutor(ToolRegistry(), value)),  # pyright: ignore[reportArgumentType]
    ),
    "MCPServer": _Seam(
        "ToolExecutor",
        lambda value: MCPServer(ToolExecutor(ToolRegistry(), value)),  # pyright: ignore[reportArgumentType]
        takes_none=False,
    ),
}


@pytest.fixture(params=sorted(_SEAMS), ids=sorted(_SEAMS))
def seam(request: pytest.FixtureRequest) -> _Seam:
    return _SEAMS[request.param]


class _Duck:
    """Holds every hook a dispatch reads, and is not a SecurityManager."""

    input_screen = None

    def get_capability_bag(self) -> None:
        return None

    def begin_run(self) -> None:
        return None

    def bind_event_bus(self, events: object) -> None:
        return None

    def available_levels(self) -> frozenset:
        return frozenset()


class _ClaimsSecurityManager:
    """An object whose class attribute claims the type; its real type does not hold it."""

    @property
    def __class__(self) -> type:  # pyright: ignore[reportIncompatibleMethodOverride]
        return SecurityManager


@pytest.mark.parametrize(
    "value, shown",
    [
        (object(), "object"),
        (_Duck(), "_Duck"),
        (MagicMock(spec=SecurityManager), "MagicMock"),
        (_ClaimsSecurityManager(), "_ClaimsSecurityManager"),
        (SecurityManager, "type"),
        (LocalWorkspace(), "LocalWorkspace"),
    ],
    ids=["object", "duck", "mock", "claims", "the_class", "a_workspace"],
)
def test_every_seam_refuses_anything_but_a_security_manager(
    seam: _Seam, value: object, shown: str
) -> None:
    with pytest.raises(ConfigurationError) as caught:
        seam.passes(value)
    assert f"{seam.owner} takes a SecurityManager; got {shown}" in str(caught.value)
    assert "authorizers=, input_screen=" in str(caught.value)
    assert "subclass" not in str(caught.value)


def test_every_seam_takes_a_security_manager(seam: _Seam) -> None:
    seam.passes(SecurityManager(LocalWorkspace()))


def test_every_seam_takes_a_subclass(seam: _Seam) -> None:
    class _Mine(SecurityManager):
        pass

    seam.passes(_Mine(LocalWorkspace()))


def test_every_seam_that_declares_none_takes_none(seam: _Seam) -> None:
    if seam.takes_none:
        seam.passes(None)
        return
    with pytest.raises(ConfigurationError, match="no security manager"):
        seam.passes(None)


def test_a_refused_executor_assignment_leaves_the_manager_it_held() -> None:
    held = SecurityManager(LocalWorkspace())
    executor = ToolExecutor(ToolRegistry(), held)
    with pytest.raises(ConfigurationError):
        executor.security_manager = object()  # pyright: ignore[reportAttributeAccessIssue]
    assert executor.security_manager is held


def test_a_refused_binding_binds_nothing() -> None:
    with pytest.raises(ConfigurationError):
        set_security_manager(object())  # pyright: ignore[reportArgumentType]
    assert current_security_manager() is None


async def _passes(context: CheckContext) -> CheckResult:
    raise AssertionError("the seam row runs no task")


def test_the_evaluation_composition_takes_no_manager_and_builds_a_real_one(
    tmp_path: Path,
) -> None:
    """grid_builder has no manager seam: what it builds runs on a LocalWorkspace."""

    async def built() -> SecurityManager | None:
        build = grid_builder(_model(), "json_action")
        task = TaskSpec(
            task_id="seam",
            prompt="Add one and one.",
            check=_passes,
            tools=("simple_calculator",),
        )
        agent = await asyncio.wait_for(build(task, tmp_path), 30)
        return _manager(agent)

    manager = asyncio.run(built())
    assert type(manager) is SecurityManager
    assert manager.available_levels() == LocalWorkspace().isolation.levels


class _ClaimsWorkspace:
    @property
    def __class__(self) -> type:  # pyright: ignore[reportIncompatibleMethodOverride]
        return AbstractWorkspace


@pytest.mark.parametrize(
    "value, shown",
    [
        (None, "NoneType"),
        (object(), "object"),
        (MagicMock(spec=AbstractWorkspace), "MagicMock"),
        (_ClaimsWorkspace(), "_ClaimsWorkspace"),
        (LocalWorkspace, "ABCMeta"),
    ],
    ids=["none", "object", "mock", "claims", "the_class"],
)
def test_a_workspace_that_is_not_one_is_refused_at_construction(
    value: object, shown: str
) -> None:
    for build in (
        lambda: SecurityManager(value),  # pyright: ignore[reportArgumentType]
        lambda: SecurityManager.from_settings(settings, value),  # pyright: ignore[reportArgumentType]
    ):
        with pytest.raises(ConfigurationError) as caught:
            build()
        assert f"takes an AbstractWorkspace; got {shown}" in str(caught.value)


class _Declares(AbstractWorkspace):
    """A backend of an adopter's that declares no level, to be told apart from a local one."""

    @property
    def isolation(self) -> Isolation:
        return Isolation(levels=frozenset(), fairlib_inside=True)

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
        raise SandboxUnavailableError("no level", required=required, available=())


def _saved_tree(tmp_path: Path) -> Path:
    config = tmp_path / "agent.json"
    config.write_text(
        json.dumps(
            {
                "version": "1.0",
                "type": "agent",
                "agent": {"tools": ["SimpleCalculatorTool"], "max_steps": 3},
            }
        )
    )
    return config


@pytest.mark.asyncio
async def test_a_loaded_agent_runs_on_the_workspace_the_factory_was_given(
    tmp_path: Path,
) -> None:
    agent = await AgentFactory(_model(), workspace=_Declares()).load(
        _saved_tree(tmp_path)  # pyright: ignore[reportArgumentType]
    )
    assert _manager(agent).available_levels() == frozenset()


@pytest.mark.asyncio
async def test_a_loaded_agent_runs_on_this_host_when_the_factory_is_given_none(
    tmp_path: Path,
) -> None:
    agent = await AgentFactory(_model()).load(_saved_tree(tmp_path))  # pyright: ignore[reportArgumentType]
    assert _manager(agent).available_levels() == (LocalWorkspace().isolation.levels)


def test_the_factory_refuses_a_workspace_that_is_not_one() -> None:
    with pytest.raises(
        ConfigurationError,
        match=r"^AgentFactory\.workspace takes an AbstractWorkspace; got .*\. None is",
    ):
        AgentFactory(_model(), workspace=object())  # pyright: ignore[reportArgumentType]


def test_a_derived_manager_keeps_the_workspace() -> None:
    derived = SecurityManager(_Declares()).with_capability_bag(CapabilityBag())
    assert derived.available_levels() == frozenset()


def _agent_doc(**workers: dict) -> dict:
    return {
        "version": "1.0",
        "type": "agent",
        "agent": {"tools": ["SimpleCalculatorTool"], "max_steps": 3},
        "workers": workers,
    }


def _worker_named(agent: SimpleAgent, name: str) -> SimpleAgent:
    tool = agent.tool_executor.tool_registry.get_by_name(name)
    assert isinstance(tool, WorkerAgentTool) and isinstance(tool.worker, SimpleAgent)
    return tool.worker


@pytest.mark.asyncio
async def test_every_level_of_a_nested_factory_tree_runs_on_the_factorys_workspace(
    tmp_path: Path,
) -> None:
    config = tmp_path / "tree.json"
    config.write_text(json.dumps(_agent_doc(Mid=_agent_doc(Leaf=_agent_doc()))))
    backend = _Declares()
    top = await AgentFactory(_model(), workspace=backend).load(config)  # pyright: ignore[reportArgumentType]
    mid = _worker_named(top, "Mid")
    leaf = _worker_named(mid, "Leaf")
    for agent in (top, mid, leaf):
        assert _manager(agent).workspace is backend


@pytest.mark.asyncio
async def test_every_level_of_a_loaded_team_runs_on_the_factorys_workspace(
    tmp_path: Path,
) -> None:
    config = tmp_path / "team.json"
    config.write_text(
        json.dumps(
            {
                "version": "1.0",
                "type": "multi_agent",
                "manager": {
                    "agent": {"tools": []},
                    "workers": {"Mid": _agent_doc(Leaf=_agent_doc())},
                },
            }
        )
    )
    backend = _Declares()
    team = await AgentFactory(_model(), workspace=backend).load_multi(config)  # pyright: ignore[reportArgumentType]
    mid = _worker_named(team, "Mid")
    leaf = _worker_named(mid, "Leaf")
    for agent in (team, mid, leaf):
        assert _manager(agent).workspace is backend


def test_a_nested_team_with_no_manager_takes_the_enclosing_managers_workspace() -> None:
    leaf = _agent(ToolExecutor(ToolRegistry()))
    inner = build_worker_manager(
        _model(), [WorkerAgentTool(leaf, name="Leaf", description="Works.")]
    )
    backend = _Declares()
    outer = build_worker_manager(
        _model(),
        [WorkerAgentTool(inner, name="Inner", description="Works.")],
        security_manager=SecurityManager(backend),
    )
    for agent in (outer, inner, leaf):
        assert _manager(agent).workspace is backend


def test_a_nested_team_built_with_a_bag_and_no_manager_takes_the_enclosing_workspace() -> (
    None
):
    bag = CapabilityBag.from_grants(tools=["Leaf"])
    leaf = _agent(ToolExecutor(ToolRegistry()))
    inner = build_worker_manager(
        _model(),
        [WorkerAgentTool(leaf, name="Leaf", description="Works.")],
        capability_bag=bag,
    )
    backend = _Declares()
    outer = build_worker_manager(
        _model(),
        [WorkerAgentTool(inner, name="Inner", description="Works.")],
        security_manager=SecurityManager(backend),
    )
    for agent in (outer, inner, leaf):
        assert _manager(agent).workspace is backend
    assert _manager(inner).get_capability_bag() is bag


def test_a_team_built_with_a_bag_and_no_manager_runs_on_this_host_alone() -> None:
    team = build_worker_manager(
        _model(),
        _worker_tools(),
        capability_bag=CapabilityBag.from_grants(tools=["Worker"]),
    )
    assert isinstance(_manager(team).workspace, LocalWorkspace)


def test_a_workers_own_manager_keeps_its_own_workspace_under_an_enclosing_team() -> (
    None
):
    own = SecurityManager(LocalWorkspace())
    worker = _agent(ToolExecutor(ToolRegistry(), own))
    build_worker_manager(
        _model(),
        [WorkerAgentTool(worker, name="Worker", description="Works.")],
        security_manager=SecurityManager(_Declares()),
    )
    assert worker.tool_executor.security_manager is own


_KEEPS = "keeps its executor's own security manager"


def _worker_logs(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [
        record.getMessage()
        for record in caplog.records
        if record.name == "fairlib.modules.agent.worker_manager"
    ]


_SLOT = "fairlib.modules.agent.worker_tool._HOST_WORKSPACE"


@pytest.fixture
def a_fresh_host_workspace(monkeypatch: pytest.MonkeyPatch) -> None:
    """Each process holds one; these rows count the build, so they start with none held."""
    monkeypatch.setattr(_SLOT, None)


def test_a_tree_with_no_manager_anywhere_builds_one_workspace(
    a_fresh_host_workspace: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    built = []
    build = LocalWorkspace.__init__

    def counted(self: LocalWorkspace) -> None:
        built.append(self)
        build(self)

    monkeypatch.setattr(LocalWorkspace, "__init__", counted)
    bag = CapabilityBag.from_grants(tools=["Leaf"])
    teams = []
    for _ in range(3):
        leaf = _agent(ToolExecutor(ToolRegistry()))
        teams.append(
            build_worker_manager(
                _model(),
                [WorkerAgentTool(leaf, name="Leaf", description="Works.")],
                capability_bag=bag,
            )
        )
        teams.append(leaf)
    assert len(built) == 1
    for agent in teams:
        assert _manager(agent).workspace is built[0]


def test_threads_at_the_first_call_all_get_the_one_workspace(
    a_fresh_host_workspace: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    for _ in range(50):
        monkeypatch.setattr(_SLOT, None)
        got: list[AbstractWorkspace] = []
        barrier = threading.Barrier(8)

        def call() -> None:
            barrier.wait(timeout=30)
            got.append(_host_workspace())

        threads = [threading.Thread(target=call, daemon=True) for _ in range(8)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=30)
        assert len(got) == 8
        assert len({id(workspace) for workspace in got}) == 1


def test_a_worker_with_no_manager_anywhere_runs_on_the_one_workspace() -> None:
    child = CapabilityBag()
    bare = WorkerAgentTool(
        _agent(ToolExecutor(ToolRegistry())), name="W", description="Works."
    )
    _, manager = bare._derive_child_manager(child)
    assert manager.workspace is _host_workspace()
    assert _manager(bare.worker) is manager


def test_a_worker_with_no_executor_and_no_manager_runs_on_the_one_workspace() -> None:
    worker = MagicMock()
    worker.tool_executor = None
    tool = WorkerAgentTool(_agent(), name="W", description="Works.")
    tool.worker = worker
    _, manager = tool._derive_child_manager(CapabilityBag())
    assert manager.workspace is _host_workspace()


def test_importing_the_team_builder_builds_no_workspace() -> None:
    code = (
        "from fairlib.modules.agent.worker_manager import build_worker_manager\n"
        "from fairlib.modules.agent.worker_tool import _HOST_WORKSPACE\n"
        "print(_HOST_WORKSPACE)\n"
    )
    done = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, timeout=120
    )
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip() == "None"


def test_an_adopters_own_local_workspace_stays_theirs_under_an_implicit_team() -> None:
    own = SecurityManager(LocalWorkspace())
    worker = _agent(ToolExecutor(ToolRegistry(), own))
    build_worker_manager(
        _model(),
        [WorkerAgentTool(worker, name="Worker", description="Works.")],
        capability_bag=CapabilityBag.from_grants(tools=["Worker"]),
    )
    assert worker.tool_executor.security_manager is own


def test_a_team_around_a_team_on_the_one_workspace_replaces_its_implicit_manager() -> (
    None
):
    bag = CapabilityBag.from_grants(tools=["Leaf"])
    leaf = _agent(ToolExecutor(ToolRegistry()))
    tool = WorkerAgentTool(leaf, name="Leaf", description="Works.")
    first = build_worker_manager(_model(), [tool], capability_bag=bag)
    held_by_first = _manager(leaf)
    second = build_worker_manager(_model(), [tool], capability_bag=bag)
    assert leaf.tool_executor.security_manager is not held_by_first
    assert _manager(leaf).get_capability_bag() == (held_by_first.get_capability_bag())
    assert _manager(first).workspace is (_manager(second).workspace)


def test_a_team_built_a_second_time_under_its_manager_says_nothing_of_keeping(
    caplog: pytest.LogCaptureFixture,
) -> None:
    leaf = _agent(ToolExecutor(ToolRegistry()))
    tool = WorkerAgentTool(leaf, name="Leaf", description="Works.")
    manager = SecurityManager(_Declares())
    with caplog.at_level(logging.INFO, logger="fairlib.modules.agent.worker_manager"):
        build_worker_manager(_model(), [tool], security_manager=manager)
        held = leaf.tool_executor.security_manager
        build_worker_manager(_model(), [tool], security_manager=manager)
    assert not any(_KEEPS in line for line in _worker_logs(caplog))
    assert leaf.tool_executor.security_manager is held


def test_a_nested_team_built_a_second_time_says_nothing_of_keeping(
    caplog: pytest.LogCaptureFixture,
) -> None:
    leaf = _agent(ToolExecutor(ToolRegistry()))
    inner = build_worker_manager(
        _model(),
        [WorkerAgentTool(leaf, name="Leaf", description="Works.")],
        capability_bag=CapabilityBag.from_grants(tools=["Leaf"]),
    )
    tool = WorkerAgentTool(inner, name="Inner", description="Works.")
    backend = _Declares()
    manager = SecurityManager(backend)
    with caplog.at_level(logging.INFO, logger="fairlib.modules.agent.worker_manager"):
        build_worker_manager(_model(), [tool], security_manager=manager)
        build_worker_manager(_model(), [tool], security_manager=manager)
    assert not any(_KEEPS in line for line in _worker_logs(caplog))
    for agent in (inner, leaf):
        assert _manager(agent).workspace is backend


@pytest.mark.asyncio
async def test_a_loaded_team_says_nothing_of_keeping(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    config = tmp_path / "team.json"
    config.write_text(
        json.dumps(
            {
                "version": "1.0",
                "type": "multi_agent",
                "manager": {
                    "agent": {"tools": []},
                    "workers": {"Mid": _agent_doc(Leaf=_agent_doc())},
                },
            }
        )
    )
    with caplog.at_level(logging.INFO, logger="fairlib.modules.agent.worker_manager"):
        await AgentFactory(_model(), workspace=_Declares()).load_multi(config)  # pyright: ignore[reportArgumentType]
    assert not any(_KEEPS in line for line in _worker_logs(caplog))


def test_a_workers_own_manager_on_another_workspace_is_said_to_be_kept(
    caplog: pytest.LogCaptureFixture,
) -> None:
    worker = _agent(ToolExecutor(ToolRegistry(), SecurityManager(_Declares())))
    tool = WorkerAgentTool(worker, name="Worker", description="Works.")
    with caplog.at_level(logging.INFO, logger="fairlib.modules.agent.worker_manager"):
        build_worker_manager(
            _model(), [tool], security_manager=SecurityManager(_Declares())
        )
    assert any("keeps its executor" in line for line in _worker_logs(caplog))


def test_a_workers_own_manager_on_the_same_workspace_stays_its_own() -> None:
    backend = _Declares()
    own = SecurityManager(backend, external_call_ceiling=1)
    worker = _agent(ToolExecutor(ToolRegistry(), own))
    build_worker_manager(
        _model(),
        [WorkerAgentTool(worker, name="Worker", description="Works.")],
        security_manager=SecurityManager(backend),
    )
    assert worker.tool_executor.security_manager is own


class _Sees(AbstractTool):
    """Records the workspace of the manager its call runs under, and what its driver reads."""

    name = "sees"
    description = "Sees."
    input_schema = StringInput
    output_schema = TextResult
    side_effect = SideEffect.READ_ONLY

    def __init__(self) -> None:
        self.workspaces: list[Optional[AbstractWorkspace]] = []
        self.levels: list[frozenset] = []

    async def acall(
        self, tool_input: StringInput, context: ToolCallContext
    ) -> ToolOutput:
        bound = current_security_manager()
        self.workspaces.append(None if bound is None else bound.workspace)
        self.levels.append(context.workspace.isolation.levels)
        return TextResult(result="seen")


def _reply(tool_name: str, **tool_input: str) -> str:
    return json.dumps(
        {
            "thought": "next",
            "action": {"tool_name": tool_name, "tool_input": tool_input},
        }
    )


def _scripted(*replies: str) -> ChatModel:
    return ChatModel(
        FakeAdapter(
            lambda _request, remaining=list(replies): remaining.pop(0),
            capabilities=fake_capabilities(streaming=False),
            description=ModelDescription("_scripted", _SEAM_MODEL, "mal", {}),
        )
    )


def _worker_with_no_manager(tool: _Sees) -> SimpleAgent:
    llm = _scripted(_reply("sees", input="x"), _reply("final_answer", text="done"))
    registry = ToolRegistry()
    registry.register_tool(tool)
    return SimpleAgent(
        llm,
        ReActPlanner(llm, registry),
        tool_executor=ToolExecutor(registry),
    )


def _delegate(worker_tool: WorkerAgentTool, manager: Optional[SecurityManager]) -> str:
    """Run a parent whose one tool is worker_tool to its final answer."""
    llm = _scripted(
        _reply(worker_tool.name, subtask="x"), _reply("final_answer", text="finished")
    )
    registry = ToolRegistry()
    registry.register_tool(worker_tool)
    parent = SimpleAgent(
        llm,
        ReActPlanner(llm, registry),
        tool_executor=ToolExecutor(registry, manager),
    )
    result = asyncio.run(asyncio.wait_for(parent.arun("go"), 30))
    assert isinstance(result, str)
    return result


def _granted() -> CapabilityBag:
    return CapabilityBag.from_grants(
        tools=["Worker", "sees", "final_answer"], models=[_SEAM_MODEL]
    )


def test_a_workers_executor_with_no_manager_runs_on_the_parents_workspace() -> None:
    tool = _Sees()
    backend = _Declares()
    worker_tool = WorkerAgentTool(
        _worker_with_no_manager(tool), name="Worker", description="Works."
    )
    assert _delegate(worker_tool, SecurityManager(backend)) == "finished"
    assert tool.workspaces == [backend]
    assert tool.levels == [frozenset()]


def test_a_workers_executor_with_no_manager_under_a_bag_keeps_the_parents_workspace() -> (
    None
):
    tool = _Sees()
    backend = _Declares()
    worker = _worker_with_no_manager(tool)
    worker_tool = WorkerAgentTool(
        worker,
        name="Worker",
        description="Works.",
        parent_bag=_granted(),
        worker_bag=_granted(),
    )
    manager = SecurityManager(backend, capability_bag=_granted())
    assert _delegate(worker_tool, manager) == "finished"
    assert tool.workspaces == [backend]
    assert tool.levels == [frozenset()]
    assert worker.tool_executor.security_manager is None


def test_a_worker_under_a_bag_with_no_manager_anywhere_gets_one_over_this_host() -> (
    None
):
    tool = _Sees()
    worker = _worker_with_no_manager(tool)
    worker_tool = WorkerAgentTool(
        worker,
        name="Worker",
        description="Works.",
        parent_bag=_granted(),
        worker_bag=_granted(),
    )
    assert _delegate(worker_tool, None) == "finished"
    (seen,) = tool.workspaces
    assert isinstance(seen, LocalWorkspace)
    assert tool.levels == [seen.isolation.levels]


def test_the_workspace_is_required_and_comes_first() -> None:
    with pytest.raises(TypeError):
        SecurityManager()  # pyright: ignore[reportCallIssue]
    with pytest.raises(TypeError):
        SecurityManager.from_settings(settings)  # pyright: ignore[reportCallIssue]
    kwdefaults = SecurityManager.__init__.__kwdefaults__
    assert kwdefaults is not None and "workspace" not in kwdefaults
