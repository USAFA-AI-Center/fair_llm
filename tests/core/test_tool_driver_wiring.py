# tests/core/test_tool_driver_wiring.py
"""What a tool's call holds of its manager's workspace, and the wiring refusal.

The executor builds a driver per dispatch from the manager the dispatch runs under,
and refuses a tool whose declarations can never work the moment the tool first
becomes visible in a run. A recording backend stands for any backend. Every wait
carries a bound.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any, Callable, Coroutine, List, Optional, Sequence

import pytest

from fairlib.conformance.partners import MinimalToolSource, MinimalWorkspace
from fairlib.core.capability_bag import CapabilityBag
from fairlib.core.chat_model import ChatModel
from fairlib.core.errors import (
    ConfigurationError,
    SandboxUnavailableError,
    SandboxWorkerError,
    ToolInvocationError,
)
from fairlib.core.event_bus import AgentEventBus
from fairlib.core.events import BoundedRunEvent, ToolCallPostEvent, ToolCallPreEvent
from fairlib.core.interfaces.tool_source import ToolSource
from fairlib.core.interfaces.tools import AbstractTool
from fairlib.core.interfaces.workspace import AbstractWorkspace
from fairlib.core.managed_workspace import ManagedWorkspace
from fairlib.core.message import Action
from fairlib.core.sandbox import (
    ComputeBounds,
    ExecConfinement,
    ExecResult,
    Isolation,
    IsolationLevel,
    PathGrants,
    ToolRouteKind,
)
from fairlib.core.security_context import security_manager_scope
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
    ToolRunContext,
)
from fairlib.modules.action.tools.advanced_calculus_tool import AdvancedCalculusTool
from fairlib.modules.action.tools.builtin_tools.read_file import ReadFileTool
from fairlib.modules.action.tools.builtin_tools.shell_tool import ShellTool
from fairlib.modules.action.tools.builtin_tools.simple_calculator import (
    SimpleCalculatorTool,
)
from fairlib.modules.action.tools.builtin_tools.write_file import WriteFileTool
from fairlib.modules.action.tools.code_execution_tool import CodeExecutionTool
from fairlib.modules.action.tools.run_python_tool import RunPythonTool
from fairlib.modules.agent.simple_agent import SimpleAgent
from fairlib.modules.agent.worker_manager import build_worker_manager
from fairlib.modules.agent.worker_tool import WorkerAgentTool
from fairlib.modules.planning.react_planner import ReActPlanner
from fairlib.modules.security.sandbox_selftest import SelftestTool
from tests.fake_adapter import FakeAdapter, fake_capabilities

BOUNDED = IsolationLevel.BOUNDED
ISOLATED = IsolationLevel.ISOLATED

_PATIENCE = 30.0
_MODEL = "fake-wiring-model"


def _run(call: Coroutine[Any, Any, Any]) -> Any:
    return asyncio.run(asyncio.wait_for(call, _PATIENCE))


class _Backend(AbstractWorkspace):
    """A backend that runs nothing and records what it was told, on a declaration it holds."""

    def __init__(
        self,
        *,
        fairlib_inside: bool = True,
        levels: Sequence[IsolationLevel] = (BOUNDED, ISOLATED),
    ) -> None:
        self.fairlib_inside = fairlib_inside
        self.levels = frozenset(levels)
        self.calls: list[dict[str, Any]] = []

    @property
    def isolation(self) -> Isolation:
        return Isolation(levels=self.levels, fairlib_inside=self.fairlib_inside)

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
        self.calls.append(
            {
                "limits": limits,
                "required": required,
                "confinement": confinement,
                "label": label,
            }
        )
        return ExecResult(
            exit_code=0,
            stdout=b"ran",
            stderr=b"",
            timed_out=False,
            level=required,
            truncated=frozenset(),
            duration_seconds=0.01,
        )


class _Counting(_Backend):
    """A backend counting how often its declaration is read."""

    def __init__(self) -> None:
        super().__init__()
        self.reads = 0

    @property
    def isolation(self) -> Isolation:
        self.reads += 1
        return Isolation(levels=frozenset({BOUNDED, ISOLATED}), fairlib_inside=True)


class _Plain(AbstractTool):
    """A tool that declares nothing a backend could refuse, and counts its starts."""

    name = "plain"
    description = "Answers."
    input_schema = StringInput
    output_schema = TextResult
    side_effect = SideEffect.READ_ONLY

    def __init__(self, name: Optional[str] = None) -> None:
        if name is not None:
            self.name = name
        self.starts: list[str] = []

    async def on_run_start(self, context: ToolRunContext) -> None:
        self.starts.append(context.run_id)

    async def acall(
        self, tool_input: StringInput, context: ToolCallContext
    ) -> ToolOutput:
        return TextResult(result="plain")


class _Execs(_Plain):
    """A tool whose acall stays here and whose one command goes through its driver."""

    name = "execs"
    side_effect = SideEffect.READ_ONLY
    exec_isolation = ISOLATED

    async def acall(
        self, tool_input: StringInput, context: ToolCallContext
    ) -> ToolOutput:
        result = await context.workspace.exec(["sh"])
        return TextResult(result=result.stdout.decode())


class _ReadsHost(_Plain):
    name = "reads_host_tool"
    reads_host = True


class _DeclaresIsolation(_Plain):
    name = "isolated_tool"
    isolation = ISOLATED


class _Bounded(_Plain):
    name = "bounded_tool"
    isolation = BOUNDED


class _DeclaresGrants(_Plain):
    name = "granted_tool"

    def __init__(self, grants: PathGrants) -> None:
        super().__init__()
        self.path_grants = grants


class _DeclaresBoth(_Plain):
    name = "both_tool"
    isolation = BOUNDED
    exec_isolation = BOUNDED


def _executor(
    tools: Sequence[AbstractTool], manager: Optional[SecurityManager] = None
) -> ToolExecutor:
    registry = ToolRegistry()
    for tool in tools:
        registry.register_tool(tool)
    return ToolExecutor(registry, manager)


async def _enters(executor: ToolExecutor) -> None:
    async with executor.run():
        pass


_SHIPPED = {
    "read_file": ReadFileTool,
    "write_file": WriteFileTool,
    "shell": ShellTool,
    "run_python": lambda root: RunPythonTool(root, wall_seconds=5.0),
    "code_execution": lambda root: CodeExecutionTool(root, wall_seconds=5.0),
    "advanced_calculus": lambda root: AdvancedCalculusTool(),
    "simple_calculator": lambda root: SimpleCalculatorTool(),
}


async def _dispatch(executor: ToolExecutor, name: str) -> str:
    async with executor.run():
        return await executor.aexecute(name, {"input": "x"})


class TestTheExecutorBuildsTheDriver:
    def test_it_holds_the_managers_workspace_bus_bag_and_named_bounds(
        self, tmp_path: Path
    ) -> None:
        kept = tmp_path / "kept"
        dropped = tmp_path / "dropped"
        kept.mkdir()
        dropped.mkdir()

        class Granted(_Execs):
            path_grants = PathGrants(read=(str(kept), str(dropped)))

        bus = AgentEventBus()
        seen: List[BoundedRunEvent] = []
        bus.subscribe(BoundedRunEvent, seen.append)
        backend = _Backend()
        manager = SecurityManager(
            backend,
            events=bus,
            capability_bag=CapabilityBag.from_grants(
                tools=["execs"], path_prefixes=[str(kept)]
            ),
            compute_bounds=ComputeBounds(wall_seconds=9),
            bounded_tools={
                "execs": ComputeBounds(wall_seconds=4, memory_bytes=1 << 30)
            },
        )
        assert _run(_dispatch(_executor([Granted()], manager), "execs")) == "ran"
        (call,) = backend.calls
        assert call["limits"].wall_seconds == 4
        assert call["limits"].memory_bytes == 1 << 30
        assert call["confinement"].paths.read == (str(kept.resolve()),)
        assert [event.tool_name for event in seen] == ["execs"]

    def test_the_managers_ceiling_clamps_the_call(self) -> None:
        backend = _Backend()
        manager = SecurityManager(backend, compute_bounds=ComputeBounds(wall_seconds=3))
        _run(_dispatch(_executor([_Execs()], manager), "execs"))
        assert backend.calls[0]["limits"].wall_seconds == 3

    def test_an_executor_with_no_manager_runs_under_the_one_around_it(self) -> None:
        backend = _Backend()
        around = SecurityManager(backend)

        async def inside() -> str:
            with security_manager_scope(around):
                return await _dispatch(_executor([_Execs()]), "execs")

        assert _run(inside()) == "ran"
        assert len(backend.calls) == 1

    def test_with_no_manager_the_call_holds_no_backend(self) -> None:
        with pytest.raises(ToolInvocationError) as caught:
            _run(_dispatch(_executor([_Execs()]), "execs"))
        assert type(caught.value.__cause__) is SandboxUnavailableError
        assert "No bounded run can start here" in str(caught.value.__cause__)
        assert "must run in a separate process" in str(caught.value)

    def test_the_bounds_key_on_the_name_the_registry_dispatches_under(self) -> None:
        tool = _Execs()
        backend = _Backend()
        manager = SecurityManager(
            backend,
            bounded_tools={
                "execs": ComputeBounds(wall_seconds=4),
                "renamed": ComputeBounds(wall_seconds=8),
            },
        )
        executor = _executor([tool], manager)
        tool.name = "renamed"
        assert _run(_dispatch(executor, "execs")) == "ran"
        (call,) = backend.calls
        assert call["limits"].wall_seconds == 4
        assert call["label"] == "execs"

    def test_the_manager_says_what_a_tools_driver_is(self) -> None:
        backend = _Backend()
        driver = SecurityManager(backend).workspace_for(_Execs())
        assert type(driver) is ManagedWorkspace
        assert driver.isolation == backend.isolation

    def test_a_driver_with_a_tool_takes_no_required_level(self) -> None:
        with pytest.raises(ConfigurationError, match="no required"):
            ManagedWorkspace(None, _Execs(), required=BOUNDED)

    def test_a_refused_manager_bag_refuses_the_dispatch_not_the_run_entry(self) -> None:
        class RefusedBag(SecurityManager):
            def get_capability_bag(self) -> Any:
                raise ConfigurationError("the bag cannot be read")

        tool = _Plain()
        executor = _executor([tool], RefusedBag(_Backend()))

        async def enters() -> list[str]:
            async with executor.run():
                return tool.starts

        assert len(_run(enters())) == 1


class TestTheHintSaysWhatSuppliesABackend:
    def test_no_backend_names_the_manager_that_supplies_one(self) -> None:
        with pytest.raises(SandboxUnavailableError) as caught:
            _run(ManagedWorkspace(None, _Execs()).exec(["sh"]))
        assert "SecurityManager(LocalWorkspace())" in str(caught.value)


class TestADerivedManager:
    def test_a_workers_inner_executor_reaches_the_tool_with_the_workspace(
        self, tmp_path: Path
    ) -> None:
        kept = tmp_path / "kept"
        dropped = tmp_path / "dropped"
        kept.mkdir()
        dropped.mkdir()

        class Granted(_Execs):
            name = "granted_exec"
            path_grants = PathGrants(read=(str(kept), str(dropped)))

        class NoGrants(_Execs):
            name = "ungranted_exec"

        llm = _scripted(
            [
                _delegates("helper", "run it"),
                _calls("granted_exec"),
                _calls("ungranted_exec"),
                _final("ran"),
                json.dumps(
                    {
                        "thought": "done",
                        "actions": [
                            {
                                "tool_name": "final_answer",
                                "tool_input": {"text": "done"},
                            }
                        ],
                    }
                ),
            ]
        )
        registry = ToolRegistry()
        registry.register_tool(Granted())
        registry.register_tool(NoGrants())
        worker = SimpleAgent(
            llm=llm,
            planner=ReActPlanner(llm, registry),
            tool_executor=ToolExecutor(registry),
            max_steps=4,
        )
        tool = WorkerAgentTool(
            worker,
            name="helper",
            description="Runs it.",
            worker_bag=CapabilityBag.from_grants(
                tools=["granted_exec", "ungranted_exec"],
                path_prefixes=[str(kept)],
                models=[_MODEL],
            ),
        )
        backend = _Backend()
        bag = CapabilityBag.from_grants(
            tools=["helper", "granted_exec", "ungranted_exec"],
            path_prefixes=[str(kept)],
            models=[_MODEL],
        )
        team = build_worker_manager(
            llm,
            [tool],
            security_manager=SecurityManager(backend, capability_bag=bag),
            capability_bag=bag,
        )
        assert _run(team.arun("run it")) == "done"
        granted, ungranted = backend.calls
        assert granted["label"] == "granted_exec"
        assert granted["confinement"].paths.read == (str(kept.resolve()),)
        assert ungranted["confinement"].paths == PathGrants()


class TestTheWiringRefusal:
    def test_two_runs_at_once_under_one_id_check_and_start_it_once(self) -> None:
        class Held(_Plain):
            """Holds its start until the run that overlaps it has reached its body."""

            name = "held"
            reads_host = True

            def __init__(self) -> None:
                super().__init__()
                self.starting = asyncio.Event()
                self.second_began = asyncio.Event()

            async def on_run_start(self, context: ToolRunContext) -> None:
                self.starting.set()
                await asyncio.wait_for(self.second_began.wait(), _PATIENCE)
                await super().on_run_start(context)

        tool = Held()
        backend = _Counting()
        executor = _executor([tool], SecurityManager(backend))

        async def first() -> None:
            async with executor.run(run_id="one"):
                pass

        async def second() -> None:
            await asyncio.wait_for(tool.starting.wait(), _PATIENCE)
            async with executor.run(run_id="one"):
                tool.second_began.set()

        async def both() -> None:
            await asyncio.wait_for(asyncio.gather(first(), second()), _PATIENCE)

        _run(both())
        assert tool.starts == ["one"]
        assert backend.reads == 1

    @pytest.mark.parametrize(
        "manager",
        [
            None,
            SecurityManager(_Backend()),
            SecurityManager(_Backend(fairlib_inside=False)),
        ],
        ids=["no manager", "fairlib inside", "fairlib not inside"],
    )
    def test_a_tool_declaring_both_is_refused_on_any_backend(
        self, manager: Optional[SecurityManager]
    ) -> None:
        tool = _DeclaresBoth()
        executor = _executor([tool], manager)

        async def enters() -> None:
            async with executor.run():
                pytest.fail("the run's body ran")

        with pytest.raises(ConfigurationError) as caught:
            _run(enters())
        assert type(caught.value) is ConfigurationError
        assert "both_tool" in str(caught.value)
        assert "isolation" in str(caught.value)
        assert "exec_isolation" in str(caught.value)
        assert tool.starts == []

    @pytest.mark.parametrize(
        ("make", "declaration"),
        [
            (_ReadsHost, "reads_host"),
            (_DeclaresIsolation, "isolation"),
            (lambda: _DeclaresGrants(PathGrants(read=("/usr/lib",))), "path_grants"),
        ],
        ids=["reads_host", "isolation", "path_grants"],
    )
    def test_a_backend_without_fairlib_inside_refuses_a_host_declaration(
        self, make: Callable[[], _Plain], declaration: str
    ) -> None:
        tool = make()
        executor = _executor([tool], SecurityManager(_Backend(fairlib_inside=False)))

        async def enters() -> None:
            async with executor.run():
                pytest.fail("the run's body ran")

        with pytest.raises(ConfigurationError) as caught:
            _run(enters())
        assert type(caught.value) is ConfigurationError
        assert tool.name in str(caught.value)
        assert declaration in str(caught.value)
        assert "fairlib_inside=False" in str(caught.value)
        assert tool.starts == []

    @pytest.mark.parametrize(
        "make",
        [
            _ReadsHost,
            _DeclaresIsolation,
            lambda: _DeclaresGrants(PathGrants(read=("/usr/lib",))),
            _Execs,
            _Plain,
        ],
        ids=["reads_host", "isolation", "path_grants", "exec_isolation", "plain"],
    )
    def test_a_backend_with_fairlib_inside_refuses_none_of_them(
        self, make: Callable[[], _Plain]
    ) -> None:
        tool = make()
        executor = _executor([tool], SecurityManager(_Backend()))

        async def enters() -> None:
            async with executor.run():
                pass

        _run(enters())
        assert len(tool.starts) == 1

    @pytest.mark.parametrize(
        "make",
        [_Execs, _Plain, lambda: _DeclaresGrants(PathGrants())],
        ids=["exec_isolation", "plain", "empty path_grants"],
    )
    def test_without_fairlib_inside_a_tool_declaring_no_host_use_starts(
        self, make: Callable[[], _Plain]
    ) -> None:
        tool = make()
        executor = _executor([tool], SecurityManager(_Backend(fairlib_inside=False)))

        async def enters() -> None:
            async with executor.run():
                pass

        _run(enters())
        assert len(tool.starts) == 1

    @pytest.mark.parametrize(
        ("make", "levels", "named", "required"),
        [
            (_Execs, [BOUNDED], False, ISOLATED),
            (_DeclaresIsolation, [BOUNDED], False, ISOLATED),
            (_Bounded, [], True, BOUNDED),
            (_Bounded, [], False, None),
            (_Plain, [], False, None),
        ],
        ids=["exec_isolation", "isolation", "named", "bounded in-process", "plain"],
    )
    def test_a_level_the_backend_does_not_declare_is_refused_at_entry(
        self,
        make: Callable[[], _Plain],
        levels: List[IsolationLevel],
        named: bool,
        required: Optional[IsolationLevel],
    ) -> None:
        tool = make()
        bounds = {tool.name: ComputeBounds(wall_seconds=5.0)} if named else None
        manager = SecurityManager(_Backend(levels=levels), bounded_tools=bounds)
        executor = _executor([tool], manager)
        if required is None:
            _run(_enters(executor))
            assert len(tool.starts) == 1
            return
        with pytest.raises(SandboxUnavailableError) as caught:
            _run(_enters(executor))
        assert f"'{tool.name}' needs the {required.value} level" in str(caught.value)
        assert caught.value.required is required
        assert caught.value.available == frozenset(levels)
        assert tool.starts == []

    @pytest.mark.parametrize(
        ("kind", "backend", "refusal"),
        [
            *[
                (kind, _Backend(fairlib_inside=False), ConfigurationError)
                for kind in (
                    "read_file",
                    "write_file",
                    "shell",
                    "run_python",
                    "code_execution",
                    "advanced_calculus",
                )
            ],
            ("simple_calculator", _Backend(fairlib_inside=False, levels=()), None),
            ("advanced_calculus", _Backend(levels=()), None),
            *[
                (kind, _Backend(levels=[BOUNDED]), SandboxUnavailableError)
                for kind in ("shell", "run_python", "code_execution")
            ],
        ],
    )
    def test_a_shipped_tool_meets_its_backend_at_run_entry(
        self, kind: str, backend: _Backend, refusal: Optional[type], tmp_path: Path
    ) -> None:
        executor = _executor([_SHIPPED[kind](tmp_path)], SecurityManager(backend))
        if refusal is None:
            _run(_enters(executor))
            return
        with pytest.raises(ConfigurationError) as caught:
            _run(_enters(executor))
        assert type(caught.value) is refusal

    def test_an_instance_cannot_hide_what_its_type_declares(self) -> None:
        tool = _ReadsHost()
        tool.reads_host = False
        executor = _executor([tool], SecurityManager(_Backend(fairlib_inside=False)))

        async def enters() -> None:
            async with executor.run():
                pytest.fail("the run's body ran")

        with pytest.raises(ConfigurationError, match="reads_host"):
            _run(enters())

    def test_a_declaration_set_on_the_instance_counts(self) -> None:
        tool = _Plain()
        tool.reads_host = True
        executor = _executor([tool], SecurityManager(_Backend(fairlib_inside=False)))

        async def enters() -> None:
            async with executor.run():
                pytest.fail("the run's body ran")

        with pytest.raises(ConfigurationError, match="reads_host"):
            _run(enters())

    def test_a_declaration_read_that_raises_is_refused_at_registration(self) -> None:
        class Junk(_Plain):
            name = "junk"

            @property
            def isolation(self) -> Any:  # pyright: ignore[reportIncompatibleVariableOverride]
                raise OSError("no reading this")

        with pytest.raises(
            ConfigurationError, match="isolation.*reading it raised: no reading this"
        ):
            _executor([Junk()], SecurityManager(_Backend(fairlib_inside=False)))

    def test_a_refusal_unmarks_as_a_failed_start_does(self) -> None:
        tool = _ReadsHost()
        backend = _Backend(fairlib_inside=False)
        executor = _executor([tool], SecurityManager(backend))

        async def enters() -> None:
            async with executor.run(run_id="one"):
                pass

        with pytest.raises(ConfigurationError):
            _run(enters())
        backend.fairlib_inside = True
        _run(enters())
        assert tool.starts == ["one"]

    def test_the_same_run_is_not_checked_again_and_a_second_run_is(self) -> None:
        tool = _ReadsHost()
        backend = _Backend()
        executor = _executor([tool], SecurityManager(backend))

        async def first() -> None:
            async with executor.run(run_id="one"):
                backend.fairlib_inside = False
                await executor.refresh_tools(1)

        async def second() -> None:
            async with executor.run(run_id="two"):
                pytest.fail("the run's body ran")

        _run(first())
        assert tool.starts == ["one"]
        with pytest.raises(ConfigurationError, match="reads_host"):
            _run(second())
        assert tool.starts == ["one"]

    def test_two_instances_of_one_class_are_each_checked(self) -> None:
        clean = _Plain("first")
        hosted = _Plain("second")
        hosted.reads_host = True
        executor = _executor(
            [clean, hosted], SecurityManager(_Backend(fairlib_inside=False))
        )

        async def enters() -> None:
            async with executor.run(run_id="one"):
                pytest.fail("the run's body ran")

        with pytest.raises(ConfigurationError, match="second"):
            _run(enters())


class _AddsAtStep(MinimalToolSource):
    """The partner source listing one tool from a given step on, counting its closes."""

    closed = 0

    async def close(self) -> None:
        self.closed += 1


class _Adapter(FakeAdapter):
    """Replays scripted turns and keeps every request it saw."""

    def __init__(self, replies: List[str]) -> None:
        remaining = list(replies)
        self.seen: List[str] = []

        def answer(request: Any) -> str:
            self.seen.append(repr(request))
            return remaining.pop(0)

        super().__init__(
            answer,
            capabilities=fake_capabilities(streaming=False),
            description=ModelDescription("_scripted", _MODEL, "mal", {}),
        )


def _scripted(replies: List[str]) -> ChatModel:
    return ChatModel(_Adapter(replies))


def _calls(tool_name: str) -> str:
    return json.dumps(
        {
            "thought": "call",
            "action": {"tool_name": tool_name, "tool_input": {"input": "x"}},
        }
    )


def _delegates(worker: str, subtask: str) -> str:
    return json.dumps(
        {
            "thought": "delegate",
            "actions": [{"tool_name": worker, "tool_input": {"subtask": subtask}}],
        }
    )


def _delegates_nothing(text: str) -> str:
    return json.dumps(
        {
            "thought": "done",
            "actions": [{"tool_name": "final_answer", "tool_input": {"text": text}}],
        }
    )


def _final(text: str) -> str:
    return json.dumps(
        {
            "thought": "done",
            "action": {"tool_name": "final_answer", "tool_input": {"text": text}},
        }
    )


class TestARealAgentMeetsTheRefusal:
    def _agent(
        self, source: ToolSource, adapter: _Adapter, manager: SecurityManager
    ) -> SimpleAgent:
        registry = ToolRegistry()
        registry.register_tool(_Plain())
        registry.add_source(source)
        llm = ChatModel(adapter)
        return SimpleAgent(
            llm=llm,
            planner=ReActPlanner(llm, registry),
            tool_executor=ToolExecutor(registry, manager),
            max_steps=8,
        )

    @pytest.mark.parametrize(
        ("kind", "backend", "refusal", "words"),
        [
            (
                "read_file",
                _Backend(fairlib_inside=False),
                ConfigurationError,
                "reads_host",
            ),
            ("shell", _Backend(levels=[BOUNDED]), SandboxUnavailableError, "isolated"),
        ],
        ids=["fairlib not inside", "level not declared"],
    )
    def test_a_source_adding_a_rooted_tool_at_step_three(
        self,
        kind: str,
        backend: _Backend,
        refusal: type,
        words: str,
        tmp_path: Path,
    ) -> None:
        rooted = _SHIPPED[kind](tmp_path)
        source = _AddsAtStep((rooted,), from_step=3)
        adapter = _Adapter([_calls("plain")] * 3 + [_final("never read")])
        agent = self._agent(source, adapter, SecurityManager(backend))
        pre: List[ToolCallPreEvent] = []
        post: List[ToolCallPostEvent] = []
        agent.events.subscribe(ToolCallPreEvent, pre.append)
        agent.events.subscribe(ToolCallPostEvent, post.append)

        with pytest.raises(ConfigurationError) as caught:
            _run(agent.arun("go"))

        assert type(caught.value) is refusal
        assert rooted.name in str(caught.value)
        assert words in str(caught.value)
        # Three steps planned and dispatched; the fourth never reached the model.
        assert len(adapter.seen) == 3
        assert [event.tool_name for event in pre] == ["plain"] * 3
        assert all(event.tool_name == "plain" for event in post)
        assert not any(words in request for request in adapter.seen)
        assert source.closed == 1

    def test_the_same_source_on_a_backend_with_fairlib_inside_runs_on(
        self, tmp_path: Path
    ) -> None:
        source = _AddsAtStep((ReadFileTool(tmp_path),), from_step=3)
        adapter = _Adapter([_calls("plain")] * 3 + [_final("finished")])
        agent = self._agent(source, adapter, SecurityManager(_Backend()))
        assert _run(agent.arun("go")) == "finished"

    @pytest.mark.parametrize(
        ("tool", "manager", "refusal"),
        [
            (_DeclaresBoth(), None, ConfigurationError),
            (
                _Execs(),
                SecurityManager(_Backend(levels=[BOUNDED])),
                SandboxUnavailableError,
            ),
        ],
        ids=["declaring both", "level not declared"],
    )
    def test_an_unwireable_tool_ends_the_agents_run_before_a_model_call(
        self, tool: _Plain, manager: Optional[SecurityManager], refusal: type
    ) -> None:
        adapter = _Adapter([_final("never read")])
        registry = ToolRegistry()
        registry.register_tool(tool)
        llm = ChatModel(adapter)
        agent = SimpleAgent(
            llm=llm,
            planner=ReActPlanner(llm, registry),
            tool_executor=ToolExecutor(registry, manager),
            max_steps=2,
        )
        with pytest.raises(ConfigurationError, match=tool.name) as caught:
            _run(agent.arun("go"))
        assert type(caught.value) is refusal
        assert adapter.seen == []


class _Reached(_ReadsHost):
    """A tool declaring reads_host that counts each call reaching it."""

    def __init__(self, side_effect: SideEffect = SideEffect.READ_ONLY) -> None:
        super().__init__()
        self.side_effect = side_effect
        self.reached = 0

    async def acall(
        self, tool_input: StringInput, context: ToolCallContext
    ) -> ToolOutput:
        self.reached += 1
        return TextResult(result="reached")


class _SwapsTheManager(_Plain):
    """A tool that swaps its executor's manager for one on another backend, in a run."""

    name = "swaps"

    def __init__(self, replacement: SecurityManager) -> None:
        super().__init__()
        self.replacement = replacement
        self.executor: Optional[ToolExecutor] = None

    async def acall(
        self, tool_input: StringInput, context: ToolCallContext
    ) -> ToolOutput:
        assert self.executor is not None
        self.executor.security_manager = self.replacement
        return TextResult(result="swapped")


class _RaisesOnALaterRead(_Backend):
    """A backend whose declaration raises outside its contract after its first read."""

    def __init__(self) -> None:
        super().__init__()
        self.reads = 0

    @property
    def isolation(self) -> Isolation:
        self.reads += 1
        if self.reads > 1:
            raise RuntimeError("a read of the declaration failed")
        return Isolation(levels=frozenset({BOUNDED, ISOLATED}), fairlib_inside=True)


class TestADispatchIsHeldToItsDriver:
    """The wiring refusal stands at every dispatch, not only at a tool's first visibility."""

    def _refused(
        self, result: Any, refusal: type = ConfigurationError, words: str = "reads_host"
    ) -> None:
        assert result.succeeded is False
        assert type(result.security_refusal) is refusal
        assert words in str(result.security_refusal)

    def test_a_body_that_catches_the_refresh_refusal_is_refused_at_dispatch(
        self,
    ) -> None:
        tool = _Reached()
        registry = ToolRegistry()
        registry.register_tool(_Plain())
        executor = ToolExecutor(
            registry, SecurityManager(_Backend(fairlib_inside=False))
        )

        async def body() -> None:
            async with executor.run():
                registry.register_tool(tool)
                with pytest.raises(ConfigurationError, match="reads_host"):
                    await executor.refresh_tools(1)
                with pytest.raises(ConfigurationError, match="reads_host"):
                    await executor.aexecute(tool.name, {"input": "x"})

        _run(body())
        assert tool.reached == 0

    @pytest.mark.parametrize(
        ("make", "backend", "refusal", "words"),
        [
            (
                _Reached,
                _Backend(fairlib_inside=False),
                ConfigurationError,
                "reads_host",
            ),
            (_Execs, _Backend(levels=[BOUNDED]), SandboxUnavailableError, "isolated"),
        ],
        ids=["fairlib not inside", "level not declared"],
    )
    def test_a_tool_registered_after_entry_with_no_refresh_is_refused(
        self, make: Callable[[], _Plain], backend: _Backend, refusal: type, words: str
    ) -> None:
        tool = make()
        registry = ToolRegistry()
        registry.register_tool(_Plain())
        executor = ToolExecutor(registry, SecurityManager(backend))

        async def body() -> list[Any]:
            async with executor.run():
                registry.register_tool(tool)
                return await executor.aexecute_batch(
                    [Action(tool.name, {"input": "x"}), Action("plain", {"input": "x"})]
                )

        refused, plain = _run(body())
        self._refused(refused, refusal, words)
        assert tool.starts == [] and backend.calls == []
        assert plain.succeeded is True

    def test_a_manager_swapped_in_a_run_holds_a_started_tool_to_its_workspace(
        self,
    ) -> None:
        tool = _Reached()
        executor = _executor([tool], SecurityManager(_Backend()))

        async def body() -> list[Any]:
            async with executor.run():
                executor.security_manager = SecurityManager(
                    _Backend(fairlib_inside=False)
                )
                return await executor.aexecute_batch(
                    [Action(tool.name, {"input": "x"})]
                )

        (result,) = _run(body())
        self._refused(result)
        assert tool.reached == 0

    def test_a_tool_declaring_both_is_refused_at_dispatch_with_no_manager(self) -> None:
        tool = _DeclaresBoth()
        registry = ToolRegistry()
        registry.register_tool(_Plain())
        executor = ToolExecutor(registry)

        async def body() -> None:
            async with executor.run():
                registry.register_tool(tool)
                with pytest.raises(ConfigurationError, match="both_tool"):
                    await executor.aexecute(tool.name, {"input": "x"})

        _run(body())

    @pytest.mark.parametrize(
        "side_effect", [SideEffect.EXTERNAL, SideEffect.EXTERNAL_READ]
    )
    def test_a_refused_dispatch_charges_no_budget(
        self, side_effect: SideEffect
    ) -> None:
        tool = _Reached(side_effect)
        manager = SecurityManager(
            _Backend(fairlib_inside=False), external_call_ceiling=5
        )
        registry = ToolRegistry()
        registry.register_tool(_Plain())
        executor = ToolExecutor(registry, manager)

        async def body() -> list[Any]:
            async with executor.run():
                registry.register_tool(tool)
                return await executor.aexecute_batch(
                    [Action(tool.name, {"input": "x"})]
                )

        (result,) = _run(body())
        self._refused(result)
        assert tool.reached == 0
        assert manager.get_external_tool_count() == 0

    def test_the_same_dispatch_on_a_backend_sharing_this_host_is_charged_and_runs(
        self,
    ) -> None:
        tool = _Reached(SideEffect.EXTERNAL)
        manager = SecurityManager(_Backend(), external_call_ceiling=5)
        executor = _executor([tool], manager)
        assert _run(_dispatch(executor, tool.name)) == "reached"
        assert tool.reached == 1
        assert manager.get_external_tool_count() == 1

    def test_a_spent_ceiling_does_not_hide_the_refusal(self) -> None:
        tool = _Reached(SideEffect.EXTERNAL)
        manager = SecurityManager(
            _Backend(fairlib_inside=False), external_call_ceiling=1
        )
        registry = ToolRegistry()
        registry.register_tool(_Plain())
        executor = ToolExecutor(registry, manager)

        async def body() -> list[Any]:
            async with executor.run():
                manager.record_external_tool_call()
                registry.register_tool(tool)
                return await executor.aexecute_batch(
                    [Action(tool.name, {"input": "x"})]
                )

        (result,) = _run(body())
        self._refused(result)

    def test_a_denied_capability_does_not_hide_the_refusal(self) -> None:
        tool = _Reached()
        manager = SecurityManager(
            _Backend(fairlib_inside=False), capability_bag=CapabilityBag()
        )
        registry = ToolRegistry()
        registry.register_tool(_Plain())
        executor = ToolExecutor(registry, manager)

        async def body() -> list[Any]:
            async with executor.run():
                registry.register_tool(tool)
                return await executor.aexecute_batch(
                    [Action(tool.name, {"input": "x"})]
                )

        (result,) = _run(body())
        self._refused(result)
        assert tool.reached == 0

    def test_the_same_tool_on_a_backend_sharing_this_host_is_denied_its_capability(
        self,
    ) -> None:
        tool = _Reached()
        manager = SecurityManager(_Backend(), capability_bag=CapabilityBag())
        registry = ToolRegistry()
        registry.register_tool(_Plain())
        executor = ToolExecutor(registry, manager)

        async def body() -> list[Any]:
            async with executor.run():
                registry.register_tool(tool)
                return await executor.aexecute_batch(
                    [Action(tool.name, {"input": "x"})]
                )

        (result,) = _run(body())
        assert result.security_refusal is None
        assert result.error.kind is ToolInvocationError.Kind.CAPABILITY_DENIED
        assert tool.reached == 0

    def test_a_backend_raising_at_dispatch_fails_the_call_and_charges_nothing(
        self,
    ) -> None:
        tool = _Reached(SideEffect.EXTERNAL)
        manager = SecurityManager(_RaisesOnALaterRead(), external_call_ceiling=5)
        executor = _executor([tool], manager)

        async def body() -> list[Any]:
            async with executor.run():
                return await executor.aexecute_batch(
                    [Action(tool.name, {"input": "x"})]
                )

        (result,) = _run(body())
        assert result.succeeded is False
        assert result.security_refusal is None
        assert type(result.error.__cause__) is SandboxWorkerError
        assert tool.reached == 0
        assert manager.get_external_tool_count() == 0

    def test_a_real_agent_ends_its_run_with_the_refusal_and_the_model_never_reads_it(
        self,
    ) -> None:
        reached = _Reached()
        swaps = _SwapsTheManager(SecurityManager(_Backend(fairlib_inside=False)))
        registry = ToolRegistry()
        registry.register_tool(reached)
        registry.register_tool(swaps)
        executor = ToolExecutor(registry, SecurityManager(_Backend()))
        swaps.executor = executor
        adapter = _Adapter(
            [_calls(swaps.name), _calls(reached.name), _final("never read")]
        )
        llm = ChatModel(adapter)
        agent = SimpleAgent(
            llm=llm,
            planner=ReActPlanner(llm, registry),
            tool_executor=executor,
            max_steps=8,
        )
        with pytest.raises(ConfigurationError, match="reads_host") as caught:
            _run(agent.arun("go"))
        assert type(caught.value) is ConfigurationError
        assert reached.reached == 0
        assert len(adapter.seen) == 2
        assert not any("fairlib_inside" in request for request in adapter.seen)


class TestARefusalInAWorkerEndsTheTeamsRun:
    def _team(
        self,
        registry: ToolRegistry,
        manager_adapter: _Adapter,
        worker_adapter: _Adapter,
    ) -> SimpleAgent:
        llm = ChatModel(worker_adapter)
        worker = SimpleAgent(
            llm=llm,
            planner=ReActPlanner(llm, registry),
            tool_executor=ToolExecutor(
                registry, SecurityManager(_Backend(fairlib_inside=False))
            ),
            max_steps=6,
        )
        return build_worker_manager(
            ChatModel(manager_adapter),
            [WorkerAgentTool(worker, name="helper", description="Helps.")],
        )

    def _ended_by_the_refusal(
        self, team: SimpleAgent, manager_adapter: _Adapter
    ) -> None:
        with pytest.raises(ConfigurationError) as caught:
            _run(team.arun("go"))
        assert type(caught.value) is ConfigurationError
        assert "reads_host" in str(caught.value)
        assert len(manager_adapter.seen) == 1
        assert not any("fairlib_inside" in request for request in manager_adapter.seen)
        assert not any("reads_host" in request for request in manager_adapter.seen)

    def test_a_tool_first_visible_at_a_workers_later_step(self, tmp_path: Path) -> None:
        registry = ToolRegistry()
        registry.register_tool(_Plain())
        registry.add_source(_AddsAtStep((ReadFileTool(tmp_path),), from_step=1))
        manager_adapter = _Adapter(
            [_delegates("helper", "go"), _delegates_nothing("goes on")]
        )
        worker_adapter = _Adapter([_calls("plain"), _final("worker")])
        team = self._team(registry, manager_adapter, worker_adapter)
        self._ended_by_the_refusal(team, manager_adapter)
        assert len(worker_adapter.seen) == 1

    def test_a_tool_visible_when_the_worker_starts(self, tmp_path: Path) -> None:
        registry = ToolRegistry()
        registry.register_tool(ReadFileTool(tmp_path))
        manager_adapter = _Adapter(
            [_delegates("helper", "go"), _delegates_nothing("goes on")]
        )
        worker_adapter = _Adapter([_final("worker")])
        team = self._team(registry, manager_adapter, worker_adapter)
        self._ended_by_the_refusal(team, manager_adapter)
        assert worker_adapter.seen == []

    def test_an_agents_caller_still_gets_it_unwrapped(self, tmp_path: Path) -> None:
        registry = ToolRegistry()
        registry.register_tool(ReadFileTool(tmp_path))
        llm = ChatModel(_Adapter([_final("never read")]))
        agent = SimpleAgent(
            llm=llm,
            planner=ReActPlanner(llm, registry),
            tool_executor=ToolExecutor(
                registry, SecurityManager(_Backend(fairlib_inside=False))
            ),
            max_steps=2,
        )
        with pytest.raises(ConfigurationError) as caught:
            _run(agent.arun("go"))
        assert type(caught.value) is ConfigurationError
        assert caught.value.__cause__ is None
        assert "reads_host" in str(caught.value)

    def test_a_tools_own_start_failure_stays_a_tool_failure(self) -> None:
        class FailsToStart(_Plain):
            name = "fails_to_start"

            async def on_run_start(self, context: Any) -> None:
                raise ConfigurationError("The tool's own setup failed.")

        registry = ToolRegistry()
        registry.register_tool(FailsToStart())
        manager_adapter = _Adapter(
            [_delegates("helper", "go"), _delegates_nothing("goes on")]
        )
        team = self._team(registry, manager_adapter, _Adapter([_final("worker")]))
        assert _run(team.arun("go")) == "goes on"
        assert any("own setup failed" in request for request in manager_adapter.seen)


class TestOneLessMethodOnTheManager:
    def test_the_manager_reads_out_the_workspace_it_was_given(self) -> None:
        backend = _Backend()
        assert SecurityManager(backend).workspace is backend

    def test_a_derived_manager_reads_out_the_same_one(self) -> None:
        backend = _Backend()
        derived = SecurityManager(backend).with_capability_bag(None)
        assert derived.workspace is backend

    def test_the_workspace_cannot_be_set(self) -> None:
        manager = SecurityManager(_Backend())
        with pytest.raises(AttributeError):
            manager.workspace = _Backend()  # pyright: ignore[reportAttributeAccessIssue]

    def test_the_manager_holds_no_wiring_check_of_its_own(self) -> None:
        assert not hasattr(SecurityManager, "check_wiring")


class TestTheDriversBus:
    def _bus(self) -> tuple[AgentEventBus, list[BoundedRunEvent]]:
        bus = AgentEventBus()
        seen: list[BoundedRunEvent] = []
        bus.subscribe(BoundedRunEvent, seen.append)
        return bus, seen

    def test_a_call_publishes_on_the_executors_bus_when_the_manager_holds_none(
        self,
    ) -> None:
        bus, seen = self._bus()
        registry = ToolRegistry()
        registry.register_tool(_Execs())
        executor = ToolExecutor(registry, SecurityManager(_Backend()), events=bus)
        assert _run(_dispatch(executor, "execs")) == "ran"
        assert [event.outcome for event in seen] == [BoundedRunEvent.Outcome.COMPLETED]

    def test_a_call_publishes_on_the_managers_bus_when_it_holds_one(self) -> None:
        on_executor, seen_on_executor = self._bus()
        on_manager, seen_on_manager = self._bus()
        registry = ToolRegistry()
        registry.register_tool(_Execs())
        executor = ToolExecutor(
            registry,
            SecurityManager(_Backend(), events=on_manager),
            events=on_executor,
        )
        assert _run(_dispatch(executor, "execs")) == "ran"
        assert [event.outcome for event in seen_on_manager] == [
            BoundedRunEvent.Outcome.COMPLETED
        ]
        assert seen_on_executor == []

    def test_workspace_for_takes_the_bus_it_is_given_only_when_it_holds_none(
        self,
    ) -> None:
        given, seen_given = self._bus()
        own, seen_own = self._bus()
        tool = _Execs()
        _run(SecurityManager(_Backend()).workspace_for(tool, events=given).exec(["sh"]))
        assert len(seen_given) == 1
        _run(
            SecurityManager(_Backend(), events=own)
            .workspace_for(tool, events=given)
            .exec(["sh"])
        )
        assert len(seen_own) == 1
        assert len(seen_given) == 1

    def _child_dispatch(
        self,
        manager_bus: Optional[AgentEventBus],
        executor_bus: Optional[AgentEventBus],
    ) -> str:
        """One dispatch of a tool its manager runs in a child, on a real backend."""
        name = SelftestTool.name
        registry = ToolRegistry()
        registry.register_tool(SelftestTool())
        manager = SecurityManager(
            MinimalWorkspace(),
            events=manager_bus,
            bounded_tools={name: ComputeBounds(wall_seconds=60)},
        )
        executor = ToolExecutor(registry, manager, events=executor_bus)
        assert executor.route_for(name).kind is ToolRouteKind.CHILD

        async def dispatched() -> str:
            async with executor.run():
                return await executor.aexecute(name, {"input": "echo:from the child"})

        return asyncio.run(asyncio.wait_for(dispatched(), 120))

    def test_a_child_dispatch_publishes_on_the_executors_bus_when_the_manager_holds_none(
        self,
    ) -> None:
        bus, seen = self._bus()
        assert "from the child" in self._child_dispatch(None, bus)
        assert [event.outcome for event in seen] == [BoundedRunEvent.Outcome.COMPLETED]
        assert seen[0].tool_name == SelftestTool.name

    def test_a_child_dispatch_publishes_on_the_managers_bus_when_it_holds_one(
        self,
    ) -> None:
        on_executor, seen_on_executor = self._bus()
        on_manager, seen_on_manager = self._bus()
        assert "from the child" in self._child_dispatch(on_manager, on_executor)
        assert [event.outcome for event in seen_on_manager] == [
            BoundedRunEvent.Outcome.COMPLETED
        ]
        assert seen_on_executor == []


def test_a_dispatch_of_an_exec_tool_never_routes_to_a_child_by_its_name() -> None:
    """A named entry feeds an exec tool's limits; the tool itself stays in the parent."""
    backend = _Backend()
    manager = SecurityManager(
        backend, bounded_tools={"execs": ComputeBounds(wall_seconds=4)}
    )
    tool = _Execs()
    assert manager.compute_bounds_for(tool) is None
    executor = _executor([tool], manager)
    result = _run(_one(executor, Action("execs", {"input": "x"})))
    assert result.succeeded is True
    assert backend.calls[0]["limits"].wall_seconds == 4


async def _one(executor: ToolExecutor, action: Action) -> Any:
    async with executor.run():
        (result,) = await executor.aexecute_batch([action])
        return result
