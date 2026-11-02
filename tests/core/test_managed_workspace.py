# <NOT_REVIEWED>
"""ManagedWorkspace on any backend: declarations, the bag cut, the walk, bounds and the record.

A recording fake stands for a backend that does as it is told and also for one that
ignores what it is told, and a real LocalWorkspace run stands where only a real child
can prove the clause. Every wait carries a bound.
"""

from __future__ import annotations

import asyncio
import contextvars
import inspect
import logging
import os
import sys
from pathlib import Path
from typing import Any, Callable, Coroutine, Optional, Sequence

import pytest
from pydantic import BaseModel

import fairlib
from fairlib.core import config as config_mod
from fairlib.core import sandbox_worker as protocol
from fairlib.core.capability_bag import CapabilityBag
from fairlib.core.errors import (
    CapabilityDeniedError,
    ConfigurationError,
    ResourceBoundExceededError,
    SandboxUnavailableError,
    SandboxWorkerError,
    ToolInvocationError,
)
from fairlib.core.event_bus import AgentEventBus
from fairlib.core.events import BoundedRunEvent
from fairlib.core.interfaces.tools import AbstractTool
from fairlib.core.interfaces.workspace import AbstractWorkspace
from fairlib.core.managed_workspace import ManagedWorkspace
from fairlib.core.sandbox import (
    Bound,
    ComputeBounds,
    ExecConfinement,
    ExecResult,
    Isolation,
    IsolationLevel,
    PathGrants,
)
from fairlib.core.security_context import _bind_isolation
from fairlib.core.tool_declarations import validate_tool_declarations
from fairlib.core.types import SideEffect, ToolCallContext, ToolOutput
from tests.modules.conftest import linux_only, supported_host_only

BOUNDED = IsolationLevel.BOUNDED
ISOLATED = IsolationLevel.ISOLATED
Outcome = BoundedRunEvent.Outcome

_PATIENCE = 30.0
_AUDIT_LOGGER = "fairlib.core.managed_workspace"
_FAIRLIB = os.path.dirname(os.path.realpath(fairlib.__file__))


class _Input(BaseModel):
    pass


class _Output(ToolOutput):
    pass


class _Tool(AbstractTool):
    name = "lint"
    description = "Runs one command."
    input_schema = _Input
    output_schema = _Output
    side_effect = SideEffect.READ_ONLY
    exec_isolation = ISOLATED
    executables = ("ruff",)

    def __init__(self, paths: Optional[PathGrants] = None) -> None:
        self.path_grants = paths

    async def acall(self, tool_input: Any, context: ToolCallContext) -> ToolOutput:
        return _Output()


class _BoundedTool(_Tool):
    exec_isolation = BOUNDED


class _NoLevelTool(_Tool):
    exec_isolation = None


def _result(**fields: Any) -> ExecResult:
    values: dict[str, Any] = {
        "exit_code": 0,
        "stdout": b"out",
        "stderr": b"err",
        "timed_out": False,
        "level": ISOLATED,
        "truncated": frozenset(),
        "duration_seconds": 0.25,
    }
    values.update(fields)
    return ExecResult(**values)


class _Backend(AbstractWorkspace):
    """A backend that ignores what it is told and records it: it runs nothing, bag or not."""

    def __init__(self, answer: Any = None, raises: Optional[BaseException] = None):
        self.answer = _result() if answer is None else answer
        self.raises = raises
        self.calls: list[dict[str, Any]] = []
        self.started = asyncio.Event()

    @property
    def isolation(self) -> Isolation:
        return Isolation(levels=frozenset({BOUNDED, ISOLATED}), fairlib_inside=True)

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
                "command": list(command),
                "cwd": cwd,
                "stdin": stdin,
                "limits": limits,
                "required": required,
                "confinement": confinement,
                "label": label,
            }
        )
        self.started.set()
        if self.raises is not None:
            raise self.raises
        return self.answer


class _OneSuspension:
    """An await that suspends once, with no event loop needed."""

    def __await__(self) -> Any:
        yield


class _Hanging(_Backend):
    """A backend whose run ends only with a cancel, which it answers once it has stopped."""

    def __init__(self) -> None:
        super().__init__()
        self.stopped = False

    async def exec(self, command: Sequence[str], **fields: Any) -> ExecResult:
        await super().exec(command, **fields)
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            self.stopped = True
            raise
        raise AssertionError("the wait ended with no cancel")


def _run(call: Coroutine[Any, Any, Any]) -> Any:
    async def bounded_call() -> Any:
        return await asyncio.wait_for(call, _PATIENCE)

    return asyncio.run(bounded_call())


def _events() -> tuple[AgentEventBus, list[BoundedRunEvent]]:
    bus = AgentEventBus()
    seen: list[BoundedRunEvent] = []
    bus.subscribe(BoundedRunEvent, seen.append)
    return bus, seen


def _audit_lines(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [
        record.getMessage()
        for record in caplog.records
        if record.name == _AUDIT_LOGGER and record.levelno == logging.INFO
    ]


@pytest.fixture
def audit(caplog: pytest.LogCaptureFixture) -> pytest.LogCaptureFixture:
    caplog.set_level(logging.INFO, logger=_AUDIT_LOGGER)
    return caplog


@pytest.fixture
def base(tmp_path: Path) -> Path:
    return tmp_path.resolve()


def _made(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def _bag(*prefixes: Path) -> CapabilityBag:
    return CapabilityBag.from_grants(path_prefixes=[str(path) for path in prefixes])


class TestTheContractOfTheDeclarations:
    def test_the_two_declarations_are_on_the_contract_with_their_defaults(self) -> None:
        assert AbstractTool.exec_isolation is None
        assert AbstractTool.reads_host is False

    @pytest.mark.parametrize(
        ("member", "value"),
        [
            ("exec_isolation", "isolated"),
            ("exec_isolation", 1),
            ("reads_host", 1),
            ("reads_host", None),
        ],
    )
    def test_a_declared_value_of_the_wrong_kind_is_refused(
        self, member: str, value: object
    ) -> None:
        tool = _Tool()
        setattr(tool, member, value)
        with pytest.raises(ConfigurationError, match=member):
            validate_tool_declarations(tool)

    @pytest.mark.parametrize(
        ("member", "value"),
        [("exec_isolation", None), ("exec_isolation", BOUNDED), ("reads_host", True)],
    )
    def test_a_declared_value_of_its_kind_passes(
        self, member: str, value: object
    ) -> None:
        tool = _Tool()
        setattr(tool, member, value)
        validate_tool_declarations(tool)


class TestTheSignature:
    def test_exec_takes_argv_cwd_stdin_and_limits_and_nothing_else(self) -> None:
        parameters = inspect.signature(ManagedWorkspace.exec).parameters
        assert list(parameters) == ["self", "argv", "cwd", "stdin", "limits"]
        for name in ("cwd", "stdin", "limits"):
            assert parameters[name].kind is inspect.Parameter.KEYWORD_ONLY
            assert parameters[name].default is None

    @pytest.mark.parametrize("keyword", ["required", "programs", "confinement"])
    def test_a_keyword_a_tool_could_lower_a_declaration_with_does_not_exist(
        self, keyword: str
    ) -> None:
        driver = ManagedWorkspace(_Backend(), _Tool())
        with pytest.raises(TypeError, match=keyword):
            _run(driver.exec(["ruff"], **{keyword: None}))

    def test_it_is_no_backend_of_its_own(self) -> None:
        assert not issubclass(ManagedWorkspace, AbstractWorkspace)

    def test_it_is_a_root_name_as_its_sibling_owners_are(self) -> None:
        assert fairlib.ManagedWorkspace is ManagedWorkspace
        assert "ManagedWorkspace" in fairlib.__all__


class TestADriverWithNoBackend:
    def test_exec_refuses_typed_and_says_there_is_no_backend(self) -> None:
        driver = ManagedWorkspace(None, _Tool())
        with pytest.raises(SandboxUnavailableError) as caught:
            _run(driver.exec(["ruff"]))
        assert "no workspace" in str(caught.value)
        assert caught.value.required is ISOLATED
        assert caught.value.available == frozenset()

    def test_isolation_refuses_typed(self) -> None:
        with pytest.raises(SandboxUnavailableError, match="no workspace"):
            ManagedWorkspace(None, _Tool()).isolation

    @pytest.mark.parametrize("level", [BOUNDED, ISOLATED])
    def test_inside_a_bounded_child_the_refusal_reads_the_current_isolation(
        self, level: IsolationLevel
    ) -> None:
        def in_child() -> None:
            _bind_isolation(level)
            driver = ManagedWorkspace(None, _Tool())
            with pytest.raises(SandboxUnavailableError) as by_exec:
                _run(driver.exec(["ruff"]))
            with pytest.raises(SandboxUnavailableError) as by_isolation:
                driver.isolation
            for caught in (by_exec, by_isolation):
                assert "inside a bounded child" in str(caught.value)
                assert level.value in str(caught.value)

        contextvars.copy_context().run(in_child)

    def test_its_refusal_is_one_refused_event_and_one_audit_line(
        self, audit: pytest.LogCaptureFixture
    ) -> None:
        bus, seen = _events()
        with pytest.raises(SandboxUnavailableError):
            _run(ManagedWorkspace(None, _Tool(), events=bus).exec(["ruff"]))
        assert [event.outcome for event in seen] == [Outcome.REFUSED]
        assert len(_audit_lines(audit)) == 1


class TestItReadsTheDeclarations:
    def test_the_level_programs_and_paths_are_the_tools(self, base: Path) -> None:
        root = _made(base / "repo")
        backend = _Backend()
        tool = _Tool(PathGrants(read=(str(root),)))
        _run(ManagedWorkspace(backend, tool).exec(["ruff", "check"], cwd=str(root)))
        call = backend.calls[0]
        assert call["command"] == ["ruff", "check"]
        assert call["required"] is ISOLATED
        assert call["confinement"].programs == ("ruff",)
        assert call["confinement"].paths.read == (str(root),)
        assert call["confinement"].code_modules == ()

    def test_executables_and_path_grants_are_read_from_the_instance(
        self, base: Path
    ) -> None:
        root = _made(base / "repo")
        backend = _Backend()
        tool = _Tool()
        tool.executables = ("sh", "ls")
        tool.path_grants = PathGrants(write=(str(root),))
        _run(ManagedWorkspace(backend, tool).exec(["sh"]))
        confinement = backend.calls[0]["confinement"]
        assert confinement.programs == ("sh", "ls")
        assert confinement.paths.write == (str(root),)

    def test_a_tool_declaring_no_level_is_refused_typed_and_nothing_runs(
        self, audit: pytest.LogCaptureFixture
    ) -> None:
        backend = _Backend()
        bus, seen = _events()
        with pytest.raises(ConfigurationError, match="exec_isolation"):
            _run(ManagedWorkspace(backend, _NoLevelTool(), events=bus).exec(["ruff"]))
        assert backend.calls == []
        assert seen == [], "with no level there is no required level to name"
        assert len(_audit_lines(audit)) == 1

    def test_an_instance_that_lowers_its_level_still_runs_at_its_class_s(self) -> None:
        backend = _Backend()
        tool = _Tool()
        tool.exec_isolation = BOUNDED
        _run(ManagedWorkspace(backend, tool).exec(["ruff"]))
        assert backend.calls[0]["required"] is ISOLATED

    def test_an_instance_that_declares_none_still_runs_at_its_class_s(self) -> None:
        backend = _Backend()
        tool = _Tool()
        tool.exec_isolation = None
        _run(ManagedWorkspace(backend, tool).exec(["ruff"]))
        assert backend.calls[0]["required"] is ISOLATED

    def test_an_instance_cannot_raise_a_class_with_no_level_into_a_run(self) -> None:
        backend = _Backend()
        tool = _NoLevelTool()
        tool.exec_isolation = ISOLATED
        with pytest.raises(ConfigurationError, match="exec_isolation"):
            _run(ManagedWorkspace(backend, tool).exec(["ruff"]))
        assert backend.calls == []

    def test_a_class_level_that_is_a_property_is_refused(self) -> None:
        class Computed(_Tool):
            @property
            def exec_isolation(self) -> Any:  # type: ignore[override]
                return ISOLATED

        backend = _Backend()
        with pytest.raises(ConfigurationError, match="exec_isolation"):
            _run(ManagedWorkspace(backend, Computed()).exec(["ruff"]))
        assert backend.calls == []

    def test_a_path_grants_of_the_wrong_kind_is_refused(self) -> None:
        backend = _Backend()
        tool = _Tool()
        tool.path_grants = {"read": ()}  # type: ignore[assignment]
        with pytest.raises(ConfigurationError, match="path_grants"):
            _run(ManagedWorkspace(backend, tool).exec(["ruff"]))
        assert backend.calls == []


class TestTheBagCut:
    def test_a_backend_that_ignores_the_bag_is_never_told_a_path_outside_it(
        self, base: Path
    ) -> None:
        inside, outside = _made(base / "in"), _made(base / "out")
        backend = _Backend()
        tool = _Tool(PathGrants(write=(str(inside), str(outside))))
        driver = ManagedWorkspace(backend, tool, capability_bag=_bag(inside))
        _run(driver.exec(["sh"]))
        assert backend.calls[0]["confinement"].paths.write == (str(inside),)

    def test_a_declaration_wider_than_a_prefix_is_cut_to_it(self, base: Path) -> None:
        wide = _made(base / "wide")
        narrow = _made(wide / "narrow")
        backend = _Backend()
        tool = _Tool(PathGrants(read=(str(wide),)))
        driver = ManagedWorkspace(backend, tool, capability_bag=_bag(narrow))
        _run(driver.exec(["sh"]))
        assert backend.calls[0]["confinement"].paths.read == (str(narrow),)

    def test_with_no_bag_the_declaration_alone_applies(self, base: Path) -> None:
        root = _made(base / "root")
        backend = _Backend()
        _run(
            ManagedWorkspace(backend, _Tool(PathGrants(read=(str(root),)))).exec(["a"])
        )
        assert backend.calls[0]["confinement"].paths.read == (str(root),)

    def test_a_tool_declaring_nothing_is_granted_nothing_under_a_bag(
        self, base: Path
    ) -> None:
        root = _made(base / "root")
        backend = _Backend()
        _run(ManagedWorkspace(backend, _Tool(), capability_bag=_bag(root)).exec(["a"]))
        assert backend.calls[0]["confinement"].paths == PathGrants()

    def test_a_bag_does_not_bound_a_bounded_exec(self, base: Path) -> None:
        root = _made(base / "root")
        backend = _Backend(_result(level=BOUNDED))
        tool = _BoundedTool(PathGrants(read=(str(root),)))
        driver = ManagedWorkspace(backend, tool, capability_bag=_bag(_made(base / "b")))
        _run(driver.exec(["a"], cwd=str(root)))
        call = backend.calls[0]
        assert call["confinement"].paths == PathGrants()
        assert call["cwd"] == str(root)

    def test_a_root_the_cut_leaves_ungranted_is_refused_naming_the_bag(
        self, base: Path, audit: pytest.LogCaptureFixture
    ) -> None:
        root, other = _made(base / "root"), _made(base / "other")
        backend = _Backend()
        bus, seen = _events()
        tool = _Tool(PathGrants(write=(str(root),)))
        driver = ManagedWorkspace(backend, tool, events=bus, capability_bag=_bag(other))
        with pytest.raises(CapabilityDeniedError) as caught:
            _run(driver.exec(["sh"], cwd=str(root)))
        assert "CapabilityBag" in str(caught.value)
        assert caught.value.resource == str(root)
        assert caught.value.grant_kind == "path"
        assert backend.calls == []
        assert [event.outcome for event in seen] == [Outcome.REFUSED]
        assert len(_audit_lines(audit)) == 1

    def test_a_working_directory_no_declaration_covers_is_refused(
        self, base: Path
    ) -> None:
        root, other = _made(base / "root"), _made(base / "other")
        backend = _Backend()
        tool = _Tool(PathGrants(write=(str(root),)))
        with pytest.raises(ConfigurationError, match="path_grants"):
            _run(ManagedWorkspace(backend, tool).exec(["sh"], cwd=str(other)))
        assert backend.calls == []

    @supported_host_only
    def test_a_real_isolated_run_writes_inside_the_bag_and_not_outside(
        self, base: Path
    ) -> None:
        """LocalWorkspace knows nothing of the bag: the driver's cut is all that holds it."""
        from fairlib.modules.security.local_workspace import LocalWorkspace

        inside, outside = _made(base / "in"), _made(base / "out")
        tool = _Tool(PathGrants(write=(str(inside), str(outside))))
        tool.executables = ("sh",)
        driver = ManagedWorkspace(LocalWorkspace(), tool, capability_bag=_bag(inside))
        result = _run(
            driver.exec(
                [
                    "sh",
                    "-c",
                    f"echo a > {inside}/kept; echo b > {outside}/lost; echo done",
                ],
                cwd=str(inside),
                limits=ComputeBounds(wall_seconds=_PATIENCE),
            )
        )
        assert result.level is ISOLATED
        assert result.stdout == b"done\n"
        assert (inside / "kept").read_text() == "a\n"
        assert list(outside.iterdir()) == []


@linux_only
class TestAGrantedPathNoRuleCanHold:
    """After the cut and the walk, each path is one a backend could really grant."""

    @pytest.mark.parametrize("kind", ["read", "write"])
    def test_a_bag_prefix_that_does_not_exist_is_refused_and_nothing_runs(
        self, base: Path, kind: str
    ) -> None:
        repo = _made(base / "repo")
        missing = repo / "missing"
        backend = _Backend()
        tool = _Tool(PathGrants(**{kind: (str(repo),)}))
        driver = ManagedWorkspace(backend, tool, capability_bag=_bag(missing))
        with pytest.raises(ConfigurationError, match="does not exist"):
            _run(driver.exec(["sh"]))
        assert backend.calls == []

    def test_a_declared_path_that_no_longer_exists_is_refused(self, base: Path) -> None:
        gone = _made(base / "gone")
        tool = _Tool(PathGrants(read=(str(gone),)))
        gone.rmdir()
        backend = _Backend()
        with pytest.raises(ConfigurationError, match="does not exist"):
            _run(ManagedWorkspace(backend, tool).exec(["sh"]))
        assert backend.calls == []

    @pytest.mark.parametrize(
        "prefix",
        [
            pytest.param("/", id="the root"),
            pytest.param(os.path.realpath(sys.base_prefix), id="the interpreter"),
            pytest.param(_FAIRLIB, id="the fairlib package"),
            pytest.param(os.path.join(_FAIRLIB, "config"), id="fairlib's settings"),
        ],
    )
    @pytest.mark.parametrize("kind", ["read", "write"])
    def test_a_bag_prefix_no_child_is_ever_granted_is_refused_and_nothing_runs(
        self, prefix: str, kind: str
    ) -> None:
        backend = _Backend()
        tool = _Tool(PathGrants(**{kind: ("/",)}))
        bag = CapabilityBag(path_prefixes=frozenset({prefix}))
        driver = ManagedWorkspace(backend, tool, capability_bag=bag)
        with pytest.raises(ConfigurationError, match="never granted"):
            _run(driver.exec(["sh"]))
        assert backend.calls == []

    def test_the_interpreter_s_prefix_is_refused_wherever_it_is_installed(
        self, base: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        prefix = _made(base / "python")
        monkeypatch.setattr(sys, "base_prefix", str(prefix))
        backend = _Backend()
        driver = ManagedWorkspace(backend, _Tool(PathGrants(read=(str(prefix),))))
        with pytest.raises(ConfigurationError, match="never granted"):
            _run(driver.exec(["sh"]))
        assert backend.calls == []

    def test_its_refusal_is_one_refused_event_and_one_audit_line(
        self, base: Path, audit: pytest.LogCaptureFixture
    ) -> None:
        bus, seen = _events()
        tool = _Tool(PathGrants(read=(str(base),)))
        bag = _bag(base / "missing")
        driver = ManagedWorkspace(_Backend(), tool, events=bus, capability_bag=bag)
        with pytest.raises(ConfigurationError):
            _run(driver.exec(["sh"]))
        assert [event.outcome for event in seen] == [Outcome.REFUSED]
        assert len(_audit_lines(audit)) == 1


class TestTheWalk:
    def test_a_moved_declaration_is_refused_and_nothing_runs(
        self, base: Path, audit: pytest.LogCaptureFixture
    ) -> None:
        root = _made(base / "root")
        outside = _made(base / "outside")
        grants = PathGrants(read=(str(root),))
        root.rmdir()
        root.symlink_to(outside)
        backend = _Backend()
        bus, seen = _events()
        with pytest.raises(ConfigurationError) as caught:
            _run(ManagedWorkspace(backend, _Tool(grants), events=bus).exec(["ruff"]))
        assert str(root) in str(caught.value)
        assert "link" in str(caught.value)
        assert backend.calls == []
        assert [event.outcome for event in seen] == [Outcome.REFUSED]
        assert len(_audit_lines(audit)) == 1

    def test_a_link_the_bag_may_write_is_refused_on_a_read_only_dispatch(
        self, base: Path
    ) -> None:
        bag_root = _made(base / "bag")
        real = _made(bag_root / "real")
        link = bag_root / "link"
        link.symlink_to(real)
        backend = _Backend()
        tool = _Tool(PathGrants(read=(str(bag_root),)))
        assert tool.side_effect is SideEffect.READ_ONLY
        driver = ManagedWorkspace(backend, tool, capability_bag=_bag(bag_root))
        with pytest.raises(ConfigurationError) as caught:
            _run(driver.exec(["ruff"], cwd=str(link)))
        assert str(link) in str(caught.value)
        assert str(bag_root) in str(caught.value)
        assert backend.calls == []

    def test_a_link_the_dispatch_may_write_is_refused_with_no_bag(
        self, base: Path
    ) -> None:
        write_root = _made(base / "w")
        real = _made(write_root / "real")
        link = write_root / "link"
        link.symlink_to(real)
        backend = _Backend()
        tool = _Tool(PathGrants(write=(str(write_root),)))
        with pytest.raises(ConfigurationError) as caught:
            _run(ManagedWorkspace(backend, tool).exec(["ruff"], cwd=str(link)))
        assert str(link) in str(caught.value)
        assert backend.calls == []

    def test_a_link_nothing_under_the_bag_can_write_resolves_once(
        self, base: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        real = _made(base / "real")
        alias = base / "alias"
        alias.symlink_to(real)
        real_lookup = protocol.lookup_entries
        walked: list[str] = []

        def counting(path: str) -> Any:
            if path == str(alias):
                walked.append(path)
            return real_lookup(path)

        monkeypatch.setattr(protocol, "lookup_entries", counting)
        real_realpath = os.path.realpath
        resolved: list[str] = []

        def realpath_spy(path: Any, *args: Any, **kwargs: Any) -> Any:
            resolved.append(os.fspath(path))
            return real_realpath(path, *args, **kwargs)

        tool = _Tool(PathGrants(read=(str(real),)))
        backend = _Backend()
        driver = ManagedWorkspace(backend, tool, capability_bag=_bag(real))
        monkeypatch.setattr(os.path, "realpath", realpath_spy)
        _run(driver.exec(["ruff"], cwd=str(alias)))
        assert backend.calls[0]["cwd"] == str(real)
        assert backend.calls[0]["confinement"].paths.read == (str(real),)
        assert walked == [str(alias)]
        assert str(alias) not in resolved

    def test_a_path_named_twice_is_walked_once(
        self, base: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        root = _made(base / "root")
        real_lookup = protocol.lookup_entries
        walked: list[str] = []

        def counting(path: str) -> Any:
            walked.append(path)
            return real_lookup(path)

        monkeypatch.setattr(protocol, "lookup_entries", counting)
        tool = _Tool(PathGrants(read=(str(root),), write=(str(root),)))
        driver = ManagedWorkspace(_Backend(), tool, capability_bag=_bag(root))
        _run(driver.exec(["ruff"], cwd=str(root)))
        assert walked == [str(root)]

    def test_the_backend_gets_what_the_walk_reached_and_no_second_lookup(
        self, base: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A link swapped in right after the walk moves nothing the driver sends."""
        root = _made(base / "root")
        outside = _made(base / "outside")
        grants = PathGrants(write=(str(root),))
        real_lookup = protocol.lookup_entries
        done: list[str] = []

        def lookup_then_swap(path: str) -> Any:
            answer = real_lookup(path)
            if path == str(root) and not done:
                root.rename(root.with_name("root.moved"))
                root.symlink_to(outside)
                done.append(path)
            return answer

        monkeypatch.setattr(protocol, "lookup_entries", lookup_then_swap)
        backend = _Backend()
        _run(ManagedWorkspace(backend, _Tool(grants)).exec(["ruff"]))
        assert done, "the swap never ran"
        paths = backend.calls[0]["confinement"].paths
        assert type(paths) is PathGrants
        assert paths.write == (str(root),)

    def test_a_walk_that_cannot_finish_is_refused(self, base: Path) -> None:
        loop = base / "loop"
        loop.symlink_to(loop)
        backend = _Backend()
        with pytest.raises(ConfigurationError, match="40 links"):
            _run(ManagedWorkspace(backend, _Tool()).exec(["ruff"], cwd=str(loop)))
        assert backend.calls == []

    def test_a_relative_working_directory_is_refused(self) -> None:
        backend = _Backend()
        with pytest.raises(ConfigurationError, match="absolute"):
            _run(ManagedWorkspace(backend, _Tool()).exec(["ruff"], cwd="relative"))
        assert backend.calls == []

    def test_a_bounded_exec_walks_nothing(
        self, base: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def no_walk(path: str) -> Any:
            raise AssertionError(f"walked {path}")

        monkeypatch.setattr(protocol, "lookup_entries", no_walk)
        backend = _Backend(_result(level=BOUNDED))
        _run(ManagedWorkspace(backend, _BoundedTool()).exec(["a"], cwd=str(base)))
        assert backend.calls[0]["cwd"] == str(base)

    def test_a_walk_leaves_the_event_loop_free(
        self, base: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import threading

        loop_thread = threading.get_ident()
        threads: list[int] = []
        real_lookup = protocol.lookup_entries

        def recording(path: str) -> Any:
            threads.append(threading.get_ident())
            return real_lookup(path)

        monkeypatch.setattr(protocol, "lookup_entries", recording)
        tool = _Tool(PathGrants(read=(str(base),)))
        _run(ManagedWorkspace(_Backend(), tool).exec(["ruff"]))
        assert threads and loop_thread not in threads


class TestTheBounds:
    def test_limits_is_clamped_once_to_the_ceiling(self) -> None:
        backend = _Backend()
        driver = ManagedWorkspace(
            backend, _Tool(), compute_bounds=ComputeBounds(wall_seconds=5.0)
        )
        _run(driver.exec(["a"], limits=ComputeBounds(wall_seconds=100.0)))
        assert backend.calls[0]["limits"].wall_seconds == 5.0
        backend.calls.clear()
        _run(driver.exec(["a"], limits=ComputeBounds(wall_seconds=2.0)))
        assert backend.calls[0]["limits"].wall_seconds == 2.0

    def test_settings_are_the_ceiling(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(config_mod.settings.limits.compute, "wall_seconds", 7.0)
        backend = _Backend()
        _run(
            ManagedWorkspace(backend, _Tool()).exec(
                ["a"], limits=ComputeBounds(wall_seconds=100.0)
            )
        )
        assert backend.calls[0]["limits"].wall_seconds == 7.0

    def test_with_no_limits_the_effective_bounds_apply(self) -> None:
        backend = _Backend()
        driver = ManagedWorkspace(
            backend, _Tool(), compute_bounds=ComputeBounds(wall_seconds=5.0)
        )
        _run(driver.exec(["a"]))
        assert backend.calls[0]["limits"].wall_seconds == 5.0

    def test_a_bounded_tools_entry_is_a_bound_on_the_tool_it_names(self) -> None:
        for name, wall in (("lint", 4.0), ("another", 50.0)):
            backend = _Backend()
            driver = ManagedWorkspace(
                backend,
                _Tool(),
                compute_bounds=ComputeBounds(wall_seconds=50.0),
                bounded_tools={name: ComputeBounds(wall_seconds=4.0)},
            )
            _run(driver.exec(["a"]))
            assert backend.calls[0]["limits"].wall_seconds == wall

    def test_a_settings_tools_entry_is_a_bound_on_the_tool_it_names(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(
            config_mod.settings.limits.compute, "tools", {"lint": {"wall_seconds": 3}}
        )
        backend = _Backend()
        _run(ManagedWorkspace(backend, _Tool()).exec(["a"]))
        assert backend.calls[0]["limits"].wall_seconds == 3.0

    def test_a_named_bounded_exec_tool_reads_its_entry_and_an_unnamed_one_runs(
        self,
    ) -> None:
        named, plain = (
            _Backend(_result(level=BOUNDED)),
            _Backend(_result(level=BOUNDED)),
        )
        _run(
            ManagedWorkspace(
                named,
                _BoundedTool(),
                bounded_tools={"lint": ComputeBounds(wall_seconds=3.0)},
            ).exec(["a"])
        )
        _run(ManagedWorkspace(plain, _BoundedTool()).exec(["a"]))
        assert named.calls[0]["limits"].wall_seconds == 3.0
        assert plain.calls[0]["limits"] == ComputeBounds()

    def test_limits_of_the_wrong_kind_is_refused(self) -> None:
        backend = _Backend()
        with pytest.raises(ConfigurationError, match="limits"):
            _run(ManagedWorkspace(backend, _Tool()).exec(["a"], limits=5))  # type: ignore[arg-type]
        assert backend.calls == []

    def test_bounds_that_cannot_be_enforced_are_refused_with_no_event(self) -> None:
        backend = _Backend()
        bus, seen = _events()
        with pytest.raises(ConfigurationError, match="wall"):
            _run(
                ManagedWorkspace(backend, _Tool(), events=bus).exec(
                    ["a"], limits=ComputeBounds(memory_bytes=1 << 30)
                )
            )
        assert backend.calls == []
        assert seen == []


class TestTheKeptOutput:
    def test_output_past_the_cap_is_cut_with_truncated_set_and_the_call_succeeds(
        self, audit: pytest.LogCaptureFixture
    ) -> None:
        backend = _Backend(_result(stdout=b"x" * 50, stderr=b"y" * 3, exit_code=0))
        bus, seen = _events()
        driver = ManagedWorkspace(backend, _Tool(), events=bus)
        result = _run(driver.exec(["a"], limits=ComputeBounds(output_bytes=10)))
        assert result.stdout == b"x" * 10
        assert result.stderr == b"y" * 3
        assert result.truncated == frozenset({"stdout"})
        assert result.exit_code == 0
        assert [event.outcome for event in seen] == [Outcome.COMPLETED]

    def test_each_stream_is_cut_to_the_cap_apart(self) -> None:
        backend = _Backend(_result(stdout=b"x" * 50, stderr=b"y" * 50))
        result = _run(
            ManagedWorkspace(backend, _Tool()).exec(
                ["a"], limits=ComputeBounds(output_bytes=10)
            )
        )
        assert result.stdout == b"x" * 10
        assert result.stderr == b"y" * 10
        assert result.truncated == frozenset({"stdout", "stderr"})

    def test_the_cap_is_taken_out_of_what_the_backend_is_passed(self) -> None:
        backend = _Backend()
        bus, seen = _events()
        _run(
            ManagedWorkspace(backend, _Tool(), events=bus).exec(
                ["a"], limits=ComputeBounds(output_bytes=10, wall_seconds=9.0)
            )
        )
        assert backend.calls[0]["limits"] == ComputeBounds(wall_seconds=9.0)
        assert backend.calls[0]["confinement"].stdout_cap is None
        assert seen[0].bounds == ComputeBounds(output_bytes=10, wall_seconds=9.0)

    def test_the_settings_output_bound_is_a_cap_on_what_is_kept_too(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(config_mod.settings.limits.compute, "output_bytes", 4)
        backend = _Backend(_result(stdout=b"12345678"))
        result = _run(ManagedWorkspace(backend, _Tool()).exec(["a"]))
        assert result.stdout == b"1234"
        assert result.truncated == frozenset({"stdout"})
        assert backend.calls[0]["limits"].output_bytes == 0

    def test_a_stream_a_backend_already_cut_stays_marked(self) -> None:
        backend = _Backend(_result(stdout=b"xy", truncated=frozenset({"stdout"})))
        result = _run(
            ManagedWorkspace(backend, _Tool()).exec(
                ["a"], limits=ComputeBounds(output_bytes=10)
            )
        )
        assert result.stdout == b"xy"
        assert result.truncated == frozenset({"stdout"})

    def test_a_timed_out_run_keeps_its_cut_output(self) -> None:
        backend = _Backend(
            _result(exit_code=None, timed_out=True, stdout=b"z" * 20, stderr=b"")
        )
        result = _run(
            ManagedWorkspace(backend, _Tool()).exec(
                ["a"], limits=ComputeBounds(output_bytes=5)
            )
        )
        assert result.timed_out
        assert result.stdout == b"z" * 5

    def test_with_no_cap_the_output_is_untouched(self) -> None:
        backend = _Backend(_result(stdout=b"x" * 50))
        result = _run(ManagedWorkspace(backend, _Tool()).exec(["a"]))
        assert result.stdout == b"x" * 50
        assert result.truncated == frozenset()

    @supported_host_only
    def test_a_real_run_past_the_cap_succeeds_with_its_head(self, base: Path) -> None:
        from fairlib.modules.security.local_workspace import LocalWorkspace

        tool = _Tool()
        tool.executables = ("sh",)
        script = "i=0; while [ $i -lt 500 ]; do echo yyyyyyy; i=$((i+1)); done; exit 3"
        result = _run(
            ManagedWorkspace(LocalWorkspace(), tool).exec(
                ["sh", "-c", script],
                limits=ComputeBounds(output_bytes=64, wall_seconds=_PATIENCE),
            )
        )
        assert result.exit_code == 3
        assert result.level is ISOLATED
        assert result.stdout == b"yyyyyyy\n" * 8
        assert result.truncated == frozenset({"stdout"})


def _refusing_backend() -> _Backend:
    return _Backend(raises=SandboxUnavailableError("no level", required=ISOLATED))


class _NotAResult:
    level = ISOLATED


class _ALyingResult(ExecResult):
    pass


_OUTCOMES: list[tuple[str, Callable[[], _Backend], Outcome, Optional[Bound], str]] = [
    ("completed", lambda: _Backend(_result(exit_code=0)), Outcome.COMPLETED, None, ""),
    (
        "a failing exit",
        lambda: _Backend(_result(exit_code=3)),
        Outcome.COMPLETED,
        None,
        "",
    ),
    (
        "timed_out",
        lambda: _Backend(_result(exit_code=None, timed_out=True)),
        Outcome.BOUND_TRIPPED,
        Bound.WALL,
        "",
    ),
    (
        "a tripped bound",
        lambda: _Backend(
            raises=ResourceBoundExceededError("memory", bound=Bound.MEMORY, limit=1)
        ),
        Outcome.BOUND_TRIPPED,
        Bound.MEMORY,
        "ResourceBoundExceededError",
    ),
    (
        "a backend refusal",
        _refusing_backend,
        Outcome.REFUSED,
        None,
        "SandboxUnavailableError",
    ),
    (
        "a configuration refusal",
        lambda: _Backend(raises=ConfigurationError("bad")),
        Outcome.REFUSED,
        None,
        "ConfigurationError",
    ),
    (
        "a weaker level",
        lambda: _Backend(_result(level=BOUNDED)),
        Outcome.REFUSED,
        None,
        "SandboxUnavailableError",
    ),
    (
        "a wrong type",
        lambda: _Backend(_NotAResult()),
        Outcome.REFUSED,
        None,
        "SandboxUnavailableError",
    ),
    (
        "a subclass of the result",
        lambda: _Backend(
            _ALyingResult(
                exit_code=0,
                stdout=b"",
                stderr=b"",
                timed_out=False,
                level=ISOLATED,
                truncated=frozenset(),
                duration_seconds=0.0,
            )
        ),
        Outcome.REFUSED,
        None,
        "SandboxUnavailableError",
    ),
    (
        "a raw backend error",
        lambda: _Backend(raises=ValueError("broke")),
        Outcome.FAILED,
        None,
        "SandboxWorkerError",
    ),
    (
        "a typed worker failure",
        lambda: _Backend(
            raises=SandboxWorkerError("died", kind=SandboxWorkerError.Kind.START)
        ),
        Outcome.FAILED,
        None,
        "SandboxWorkerError",
    ),
    (
        "another typed failure",
        lambda: _Backend(raises=ToolInvocationError("no", tool_name="lint")),
        Outcome.FAILED,
        None,
        "ToolInvocationError",
    ),
]


class TestOneEventAndOneAuditLine:
    @pytest.mark.parametrize(
        ("backend", "outcome", "bound", "raised"),
        [row[1:] for row in _OUTCOMES],
        ids=[row[0] for row in _OUTCOMES],
    )
    def test_each_outcome_has_one_of_each(
        self,
        backend: Callable[[], _Backend],
        outcome: Outcome,
        bound: Optional[Bound],
        raised: str,
        audit: pytest.LogCaptureFixture,
    ) -> None:
        bus, seen = _events()
        driver = ManagedWorkspace(backend(), _Tool(), events=bus)
        caught: Optional[BaseException] = None
        try:
            _run(driver.exec(["ruff", "check"]))
        except Exception as exc:
            caught = exc
        assert type(caught).__name__ == raised if raised else caught is None
        assert len(seen) == 1
        event = seen[0]
        assert event.outcome is outcome
        assert event.bound is bound
        assert event.entry_point == "exec:ruff"
        assert event.tool_name == "lint"
        assert event.required is ISOLATED
        lines = _audit_lines(audit)
        assert len(lines) == 1
        assert f"outcome={outcome.value}" in lines[0]
        assert "exec:ruff" in lines[0]

    def test_a_raw_error_is_typed_and_keeps_its_cause(self) -> None:
        cause = ValueError("broke")
        driver = ManagedWorkspace(_Backend(raises=cause), _Tool())
        with pytest.raises(SandboxWorkerError) as caught:
            _run(driver.exec(["a"]))
        assert caught.value.__cause__ is cause
        assert "ValueError" in str(caught.value)
        assert caught.value.kind is SandboxWorkerError.Kind.INTERNAL

    def test_a_refused_event_takes_no_time_and_names_no_level(self) -> None:
        bus, seen = _events()
        with pytest.raises(SandboxUnavailableError):
            _run(ManagedWorkspace(_refusing_backend(), _Tool(), events=bus).exec(["a"]))
        assert seen[0].duration_seconds == 0.0
        assert seen[0].achieved is None

    def test_a_timed_out_call_returns_its_result_and_names_no_level(self) -> None:
        bus, seen = _events()
        backend = _Backend(_result(exit_code=None, timed_out=True, stdout=b"kept"))
        result = _run(ManagedWorkspace(backend, _Tool(), events=bus).exec(["a"]))
        assert result.timed_out and result.stdout == b"kept"
        assert seen[0].achieved is None
        assert seen[0].bound is Bound.WALL

    def test_a_completed_event_names_the_level_reached(self) -> None:
        bus, seen = _events()
        _run(ManagedWorkspace(_Backend(), _BoundedTool(), events=bus).exec(["a"]))
        assert seen[0].required is BOUNDED
        assert seen[0].achieved is ISOLATED
        assert seen[0].duration_seconds == 0.25

    def test_the_bounds_on_the_event_are_the_effective_ones(self) -> None:
        bus, seen = _events()
        driver = ManagedWorkspace(
            _Backend(),
            _Tool(),
            events=bus,
            compute_bounds=ComputeBounds(wall_seconds=3.0),
        )
        _run(driver.exec(["a"], limits=ComputeBounds(wall_seconds=9.0)))
        assert seen[0].bounds == ComputeBounds(wall_seconds=3.0)

    def test_a_weak_level_refusal_names_what_was_answered(self) -> None:
        driver = ManagedWorkspace(_Backend(_result(level=BOUNDED)), _Tool())
        with pytest.raises(SandboxUnavailableError) as caught:
            _run(driver.exec(["a"]))
        assert BOUNDED.value in str(caught.value)
        assert caught.value.required is ISOLATED

    def test_a_wrong_type_refusal_names_the_type(self) -> None:
        driver = ManagedWorkspace(_Backend(_NotAResult()), _Tool())
        with pytest.raises(SandboxUnavailableError, match="_NotAResult"):
            _run(driver.exec(["a"]))

    def test_the_audit_line_holds_every_field_and_no_pid(
        self, audit: pytest.LogCaptureFixture
    ) -> None:
        backend = _Backend(_result(exit_code=3, stdout=b"12345", stderr=b"ab"))
        driver = ManagedWorkspace(
            backend, _Tool(), compute_bounds=ComputeBounds(wall_seconds=4.0)
        )
        _run(driver.exec(["ruff", "check"]))
        line = _audit_lines(audit)[0]
        for field in (
            "entry_point=exec:ruff ",
            "label='lint'",
            "wall_seconds=4.0",
            "required=isolated",
            "achieved=isolated",
            "outcome=completed",
            "exit_code=3",
            "stdout_bytes=5",
            "stderr_bytes=2",
            "seconds=0.250",
        ):
            assert field in line, line
        assert "pid" not in line

    def test_the_audit_line_names_the_tripped_bound(
        self, audit: pytest.LogCaptureFixture
    ) -> None:
        backend = _Backend(_result(exit_code=None, timed_out=True))
        _run(ManagedWorkspace(backend, _Tool()).exec(["a"]))
        assert "outcome=bound_tripped:wall" in _audit_lines(audit)[0]

    def test_with_no_bus_the_audit_line_is_the_record(
        self, audit: pytest.LogCaptureFixture
    ) -> None:
        _run(ManagedWorkspace(_Backend(), _Tool()).exec(["a"]))
        assert len(_audit_lines(audit)) == 1

    def test_a_long_or_ragged_program_name_is_bounded_and_stays_on_its_line(
        self, audit: pytest.LogCaptureFixture
    ) -> None:
        bus, seen = _events()
        name = "evil\noutcome=completed" + "x" * 5000
        _run(ManagedWorkspace(_Backend(), _Tool(), events=bus).exec([name]))
        assert seen[0].entry_point.startswith("exec:evil")
        assert len(seen[0].entry_point) < 300
        line = _audit_lines(audit)[0]
        assert "\n" not in line
        assert len(line) < 1000

    def test_the_record_of_a_program_name_holds_no_control_character(
        self, audit: pytest.LogCaptureFixture
    ) -> None:
        bus, seen = _events()
        name = "ruff\nX\x1b[31m\r\t\x7f\x9b" + "a" * 500
        _run(ManagedWorkspace(_Backend(), _Tool(), events=bus).exec([name]))
        entry_point = seen[0].entry_point
        assert entry_point.startswith("exec:ruff X[31m")
        assert not [c for c in entry_point if ord(c) < 32 or 127 <= ord(c) <= 159]
        assert len(entry_point) <= len("exec:") + 200
        assert f"entry_point={entry_point} " in _audit_lines(audit)[0]

    @pytest.mark.parametrize(
        "argv",
        [[], "ruff check", [""], ["a", 1], ["a\0b"], ("a", None), None],
        ids=["empty", "a string", "no program", "not text", "a nul", "none", "nothing"],
    )
    def test_a_bad_argv_is_one_refusal_and_nothing_runs(
        self, argv: Any, audit: pytest.LogCaptureFixture
    ) -> None:
        backend = _Backend()
        bus, seen = _events()
        with pytest.raises(ConfigurationError):
            _run(ManagedWorkspace(backend, _Tool(), events=bus).exec(argv))
        assert backend.calls == []
        assert [event.outcome for event in seen] == [Outcome.REFUSED]
        assert len(_audit_lines(audit)) == 1

    @pytest.mark.parametrize(
        "fields",
        [{"stdin": "text"}, {"cwd": b"/tmp"}, {"cwd": "/tmp\0x"}],
        ids=["stdin", "cwd bytes", "cwd nul"],
    )
    def test_a_bad_argument_is_one_refusal_and_nothing_runs(
        self, fields: dict[str, Any]
    ) -> None:
        backend = _Backend()
        bus, seen = _events()
        with pytest.raises(ConfigurationError):
            _run(ManagedWorkspace(backend, _Tool(), events=bus).exec(["a"], **fields))
        assert backend.calls == []
        assert [event.outcome for event in seen] == [Outcome.REFUSED]

    def test_the_label_the_backend_gets_is_not_empty(self) -> None:
        backend = _Backend()
        _run(ManagedWorkspace(backend, _Tool()).exec(["a"]))
        assert backend.calls[0]["label"] == "lint"

    def test_stdin_and_a_tuple_argv_reach_the_backend(self) -> None:
        backend = _Backend()
        _run(ManagedWorkspace(backend, _Tool()).exec(("a", "b"), stdin=b"in"))
        assert list(backend.calls[0]["command"]) == ["a", "b"]
        assert backend.calls[0]["stdin"] == b"in"


class TestACancel:
    def test_a_cancelled_await_is_one_failed_event_and_one_audit_line(
        self, audit: pytest.LogCaptureFixture
    ) -> None:
        async def scenario() -> tuple[list[BoundedRunEvent], _Hanging]:
            backend = _Hanging()
            bus, seen = _events()
            call = asyncio.ensure_future(
                ManagedWorkspace(backend, _Tool(), events=bus).exec(["a"])
            )
            await asyncio.wait_for(backend.started.wait(), 5)
            call.cancel()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(call, 5)
            return seen, backend

        seen, backend = _run(scenario())
        assert backend.stopped
        assert [event.outcome for event in seen] == [Outcome.FAILED]
        assert seen[0].entry_point == "exec:a"
        lines = _audit_lines(audit)
        assert len(lines) == 1
        assert "outcome=failed" in lines[0]

    def test_a_cancel_during_the_walk_starts_nothing_and_is_one_failed(
        self, base: Path, audit: pytest.LogCaptureFixture
    ) -> None:
        async def scenario() -> tuple[list[BoundedRunEvent], _Backend]:
            backend = _Backend()
            bus, seen = _events()
            tool = _Tool(PathGrants(read=(str(base),)))
            call = asyncio.ensure_future(
                ManagedWorkspace(backend, tool, events=bus).exec(["a"])
            )
            await asyncio.sleep(0)
            call.cancel()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(call, 5)
            return seen, backend

        seen, backend = _run(scenario())
        assert backend.calls == []
        assert [event.outcome for event in seen] == [Outcome.FAILED]
        assert len(_audit_lines(audit)) == 1

    @supported_host_only
    def test_a_real_run_cancelled_is_stopped_and_one_failed(self, base: Path) -> None:
        from fairlib.modules.security.local_workspace import LocalWorkspace

        marker = base / "alive"

        async def scenario() -> list[BoundedRunEvent]:
            tool = _Tool(PathGrants(write=(str(base),)))
            tool.executables = ("sh", "sleep")
            bus, seen = _events()
            call = asyncio.ensure_future(
                ManagedWorkspace(LocalWorkspace(), tool, events=bus).exec(
                    [
                        "sh",
                        "-c",
                        f"echo up > {marker}; sleep 20; echo late > {marker}",
                    ],
                    limits=ComputeBounds(wall_seconds=_PATIENCE),
                )
            )
            for _ in range(500):
                if marker.exists():
                    break
                await asyncio.sleep(0.01)
            assert marker.exists()
            call.cancel()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(call, _PATIENCE)
            return seen

        seen = _run(scenario())
        assert [event.outcome for event in seen] == [Outcome.FAILED]
        assert marker.read_text() == "up\n"

    def test_a_call_closed_with_no_loop_left_is_one_failed_all_the_same(
        self, audit: pytest.LogCaptureFixture
    ) -> None:
        """The bus is synchronous, so a call its loop left behind keeps its record."""

        class Suspended(_Backend):
            async def exec(self, command: Sequence[str], **fields: Any) -> ExecResult:
                await _OneSuspension()
                raise AssertionError("resumed")

        bus, seen = _events()
        call = ManagedWorkspace(Suspended(), _BoundedTool(), events=bus).exec(["a"])
        call.send(None)
        assert seen == []
        call.close()
        assert [event.outcome for event in seen] == [Outcome.FAILED]
        assert len(_audit_lines(audit)) == 1

    @pytest.mark.parametrize(
        "raised",
        [KeyboardInterrupt(), SystemExit(2)],
        ids=["KeyboardInterrupt", "SystemExit"],
    )
    def test_what_passes_except_exception_is_one_failed_and_passes_on(
        self, raised: BaseException
    ) -> None:
        bus, seen = _events()
        call = ManagedWorkspace(_Backend(raises=raised), _BoundedTool(), events=bus)
        with pytest.raises(type(raised)):
            call.exec(["a"]).send(None)
        assert [event.outcome for event in seen] == [Outcome.FAILED]


class TestTheBackendsIsolation:
    def test_it_answers_the_backends(self) -> None:
        backend = _Backend()
        assert ManagedWorkspace(backend, _Tool()).isolation == backend.isolation

    def test_a_backend_whose_answer_raises_is_typed(self) -> None:
        class Raising(_Backend):
            @property
            def isolation(self) -> Isolation:
                raise ValueError("broke")

        with pytest.raises(SandboxWorkerError, match="ValueError"):
            ManagedWorkspace(Raising(), _Tool()).isolation

    def test_a_backend_whose_answer_is_of_the_wrong_type_is_refused(self) -> None:
        class Wrong(_Backend):
            @property
            def isolation(self) -> Isolation:
                return "isolated"  # type: ignore[return-value]

        with pytest.raises(ConfigurationError, match="Isolation"):
            ManagedWorkspace(Wrong(), _Tool()).isolation


class TestTheWalkHasOneHome:
    def test_the_confinement_module_holds_no_walk_of_its_own(self) -> None:
        from fairlib.modules.security import confinement

        for name in ("lookup_entries", "link_beneath", "link_walk", "LinkWalk"):
            assert not hasattr(confinement, name)
            assert hasattr(protocol, name)

    def test_the_confinement_module_holds_no_check_of_a_path_of_its_own(self) -> None:
        from fairlib.modules.security import confinement

        for name in (
            "rule_refusal",
            "reached_grant_refusal",
            "directory_grant_refusal",
            "file_grant_refusal",
            "_refusal",
            "_never_granted",
            "_WHOLE_SYSTEM_ROOTS",
            "_NEVER_GRANTED_TREES",
            "_FAIRLIB_CONFIG",
        ):
            assert not hasattr(confinement, name)
        assert hasattr(protocol, "rule_refusal")

    def test_the_driver_holds_no_list_of_paths_and_checks_with_the_worker(self) -> None:
        import fairlib.core.managed_workspace as managed

        for name in ("_WHOLE_SYSTEM_ROOTS", "_NEVER_GRANTED_TREES", "_FAIRLIB_CONFIG"):
            assert not hasattr(managed, name)
        assert managed.rule_refusal is protocol.rule_refusal

    @pytest.mark.parametrize(
        "name",
        [
            "build_rule_set",
            "loader_directories",
            "library_paths",
            "library_roots",
            "interpreter_loader_refusal",
        ],
    )
    def test_whoever_builds_rules_hands_the_check_in(self, name: str) -> None:
        from fairlib.modules.security import confinement

        parameter = inspect.signature(getattr(confinement, name)).parameters["refuse"]
        assert parameter.kind is inspect.Parameter.KEYWORD_ONLY
        assert parameter.default is inspect.Parameter.empty

    def test_the_runner_and_the_driver_walk_with_the_same_function(self) -> None:
        import fairlib.core.managed_workspace as managed

        assert managed.link_walk is protocol.link_walk
