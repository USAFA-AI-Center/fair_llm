# <NOT_REVIEWED>
"""ManagedWorkspace on any backend: declarations, the bag cut, the walk, bounds and the record.

A recording fake stands for a backend that does as it is told and also for one that
ignores what it is told, and a real LocalWorkspace run stands where only a real child
can prove the clause. Every wait carries a bound.
"""

from __future__ import annotations

import asyncio
import contextvars
import importlib
import inspect
import logging
import os
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable, Coroutine, Iterator, Mapping, Optional, Sequence

import pytest
from pydantic import BaseModel

import fairlib
from fairlib.core import config as config_mod
from fairlib.core import sandbox_worker as protocol
from fairlib.core.capability_bag import CapabilityBag, bag_to_wire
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
    BOUNDED_TOOL_ENTRY_POINT,
    CODE_RUN_STDOUT,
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
from tests.modules.conftest import _pid_alive, linux_only, supported_host_only
from tests.modules.security.sandbox_helpers import isolation_supported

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


class _HeldPayload(Mapping[str, Any]):
    """A payload whose reading, which runs on the worker thread, waits for a release."""

    def __init__(self, values: dict[str, Any], release: threading.Event) -> None:
        self._values = values
        self._release = release

    def __getitem__(self, key: str) -> Any:
        return self._values[key]

    def __len__(self) -> int:
        return len(self._values)

    def __iter__(self) -> Iterator[str]:
        assert self._release.wait(_PATIENCE)
        return iter(self._values)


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
        self,
        base: Path,
        audit: pytest.LogCaptureFixture,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """The walk's thread is held, so the cancel lands while the walk runs.

        A thread left to itself may finish inside its own submit, and on Python
        3.14 the call then reaches the backend without suspending once.
        """
        entered = threading.Event()
        release = threading.Event()
        walked = ManagedWorkspace._walked

        def held_walk(
            self: ManagedWorkspace, label: str, cwd: Optional[str]
        ) -> tuple[PathGrants, Optional[str]]:
            entered.set()
            assert release.wait(_PATIENCE)
            return walked(self, label, cwd)

        monkeypatch.setattr(ManagedWorkspace, "_walked", held_walk)

        async def scenario() -> tuple[list[BoundedRunEvent], _Backend]:
            backend = _Backend()
            bus, seen = _events()
            tool = _Tool(PathGrants(read=(str(base),)))
            call = asyncio.ensure_future(
                ManagedWorkspace(backend, tool, events=bus).exec(["a"])
            )
            assert await asyncio.to_thread(entered.wait, 5)
            call.cancel()
            release.set()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(call, 5)
            return seen, backend

        try:
            seen, backend = _run(scenario())
        finally:
            release.set()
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


class _LacksIsolated(_Backend):
    """A backend reaching BOUNDED only, which may say why."""

    def __init__(self, reason: Optional[str] = None) -> None:
        super().__init__()
        self.reason = reason

    @property
    def isolation(self) -> Isolation:
        if self.reason is None:
            return Isolation(levels=frozenset({BOUNDED}), fairlib_inside=True)
        return Isolation(
            levels=frozenset({BOUNDED}),
            fairlib_inside=True,
            unavailable_reason=self.reason,
        )


class TestALevelRefusalSaysWhy:
    def test_the_reason_defaults_to_none(self) -> None:
        declared = Isolation(levels=frozenset(), fairlib_inside=True)
        assert declared.unavailable_reason == ""

    @pytest.mark.parametrize("value", [None, 1, b"text", type("S", (str,), {})("x")])
    def test_a_reason_that_is_not_a_plain_str_is_refused(self, value: Any) -> None:
        with pytest.raises(ConfigurationError, match="unavailable_reason"):
            Isolation(levels=frozenset(), fairlib_inside=True, unavailable_reason=value)

    def test_an_exec_refusal_names_the_backends_reason(self) -> None:
        backend = _LacksIsolated("Landlock is not available in this kernel.")
        with pytest.raises(SandboxUnavailableError) as caught:
            _run(ManagedWorkspace(backend, _Tool()).exec(["ruff"]))
        assert "Landlock is not available in this kernel." in str(caught.value)
        assert caught.value.required is ISOLATED
        assert backend.calls == []

    def test_a_named_run_refusal_names_the_backends_reason(self) -> None:
        backend = _LacksIsolated("Landlock is not available in this kernel.")
        driver = ManagedWorkspace(backend, None, required=ISOLATED)
        with pytest.raises(SandboxUnavailableError, match="Landlock is not available"):
            _run(driver.run_entry_point("os:getcwd", {}))
        assert backend.calls == []

    @pytest.mark.parametrize("reason", [None, ""], ids=["left out", "empty"])
    def test_with_no_reason_the_refusal_says_nothing_extra(
        self, reason: Optional[str]
    ) -> None:
        backend = _LacksIsolated(reason)
        with pytest.raises(SandboxUnavailableError) as caught:
            _run(ManagedWorkspace(backend, _Tool()).exec(["ruff"]))
        assert str(caught.value).endswith(
            "Run it on a workspace that reaches that level."
        )

    def test_a_long_reason_is_cut_as_other_refusal_text_is(self) -> None:
        reason = "x" * 100_000
        with pytest.raises(SandboxUnavailableError) as caught:
            _run(ManagedWorkspace(_LacksIsolated(reason), _Tool()).exec(["ruff"]))
        text = str(caught.value)
        assert text.endswith("x...")
        assert 400 < len(text) < 1000


class TestAReasonIsExternalText:
    def test_a_newline_and_an_escape_do_not_reach_the_refusal(self) -> None:
        reason = "Landlock is gone.\nINFO forged record\x1b[31m red"
        with pytest.raises(SandboxUnavailableError) as caught:
            _run(ManagedWorkspace(_LacksIsolated(reason), _Tool()).exec(["ruff"]))
        text = str(caught.value)
        assert "\n" not in text
        assert "\x1b" not in text
        assert "Landlock is gone." in text
        assert "forged record" in text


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


# What follows runs a named entry point through the driver. A scripted reply stands
# for the worker, so these rows read the record and the call, and the frames themselves
# are tested in test_stream_run.py.

_SELFTEST = "fairlib.modules.security.sandbox_selftest"
_ECHO = f"{_SELFTEST}:echo"
_CODE_RUN = "fairlib.modules.security.code_run:run_code"


def _frame_of(**fields: Any) -> bytes:
    frame = protocol.encode_frame(fields)
    assert frame is not None
    return frame


def _reply(level: IsolationLevel = BOUNDED, **result_fields: Any) -> bytes:
    handshake = _frame_of(
        **{
            protocol.FIELD_FRAME: protocol.FRAME_HANDSHAKE,
            protocol.FIELD_PROTOCOL: protocol.PROTOCOL_VERSION,
            protocol.FIELD_ISOLATION: level.value,
            protocol.FIELD_PID: 1,
            protocol.FIELD_GROUP_LEADER: True,
            protocol.FIELD_DUMPABLE: 0,
        }
    )
    values: dict[str, Any] = {
        protocol.FIELD_FRAME: protocol.FRAME_RESULT,
        protocol.FIELD_STATUS: protocol.STATUS_OK,
        protocol.FIELD_VALUE: 3,
    }
    values.update(result_fields)
    return handshake + _frame_of(**values)


def _replied(level: IsolationLevel = BOUNDED) -> _Backend:
    return _Backend(_result(stdout=_reply(level), stderr=b"", level=level))


def _raised_reply(level: IsolationLevel = BOUNDED) -> ExecResult:
    return _result(
        stdout=_reply(
            level,
            **{
                protocol.FIELD_STATUS: protocol.STATUS_RAISED,
                protocol.FIELD_VALUE: None,
                protocol.FIELD_RAISED: {
                    protocol.FIELD_TYPE_NAME: "ValueError",
                    protocol.FIELD_TEXT: "no",
                },
            },
        ),
        exit_code=protocol.EXIT_CODES[protocol.STATUS_RAISED],
        level=level,
    )


def _no_tool(
    backend: Optional[AbstractWorkspace],
    required: Optional[IsolationLevel] = BOUNDED,
    *,
    tool_name: Optional[str] = None,
    **fields: Any,
) -> ManagedWorkspace:
    return ManagedWorkspace(
        backend, None, required=required, tool_name=tool_name, **fields
    )


class _IsolationTool(_Tool):
    """A tool whose body runs in the child, as a tool declaring isolation has."""

    exec_isolation = None
    isolation = BOUNDED
    executables = ()


class _ExecBoundedTool(_Tool):
    exec_isolation = BOUNDED
    executables = ()


class TestRunEntryPointSignature:
    def test_it_takes_the_entry_the_payload_and_limits_and_nothing_else(self) -> None:
        parameters = inspect.signature(ManagedWorkspace.run_entry_point).parameters
        assert list(parameters) == ["self", "entry", "payload", "limits"]
        assert parameters["limits"].kind is inspect.Parameter.KEYWORD_ONLY
        assert parameters["limits"].default is None
        assert inspect.iscoroutinefunction(ManagedWorkspace.run_entry_point)

    def test_it_is_not_on_the_contract(self) -> None:
        assert not hasattr(AbstractWorkspace, "run_entry_point")


class TestADriverWithNoTool:
    def test_it_serves_a_named_run_at_the_level_it_was_built_with(self) -> None:
        backend = _replied(ISOLATED)
        result = _run(_no_tool(backend, ISOLATED).run_entry_point(_ECHO, {"value": 3}))
        assert result.value == 3
        assert result.isolation is ISOLATED
        assert backend.calls[0]["required"] is ISOLATED

    def test_exec_refuses_typed_with_one_audit_line_and_no_event(
        self, audit: pytest.LogCaptureFixture
    ) -> None:
        bus, seen = _events()
        backend = _Backend()
        driver = _no_tool(backend, events=bus)
        with pytest.raises(ConfigurationError, match="no tool"):
            _run(driver.exec(["ruff"]))
        assert backend.calls == []
        assert seen == []
        assert len(_audit_lines(audit)) == 1

    def test_a_run_with_no_level_is_refused_typed(self) -> None:
        backend = _Backend()
        with pytest.raises(ConfigurationError, match="IsolationLevel"):
            _run(ManagedWorkspace(backend, None).run_entry_point(_ECHO, {}))
        assert backend.calls == []

    def test_a_level_of_the_wrong_kind_is_refused_typed(self) -> None:
        backend = _Backend()
        driver = ManagedWorkspace(backend, None, required="isolated")  # type: ignore[arg-type]
        with pytest.raises(ConfigurationError, match="IsolationLevel"):
            _run(driver.run_entry_point(_ECHO, {}))
        assert backend.calls == []

    def test_a_tool_name_of_the_wrong_kind_is_refused_typed(self) -> None:
        backend = _Backend()
        driver = _no_tool(backend, tool_name=3)  # type: ignore[arg-type]
        with pytest.raises(ConfigurationError, match="tool_name"):
            _run(driver.run_entry_point(_ECHO, {}))
        assert backend.calls == []

    def test_a_driver_with_a_tool_takes_no_level(self) -> None:
        with pytest.raises(ConfigurationError, match="tool"):
            ManagedWorkspace(_Backend(), _Tool(), required=BOUNDED)

    def test_a_driver_with_a_tool_is_named_by_the_name_it_is_given(self) -> None:
        backend = _Backend()
        _run(ManagedWorkspace(backend, _Tool(), tool_name="other").exec(["ruff"]))
        assert backend.calls[0]["label"] == "other"

    def test_its_isolation_is_still_the_backend_s(self) -> None:
        backend = _Backend()
        assert ManagedWorkspace(backend, None).isolation is not None

    def test_the_run_is_named_by_its_tool_name_when_it_has_one(self) -> None:
        bus, seen = _events()
        backend = _replied()
        _run(
            _no_tool(backend, tool_name="grep", events=bus).run_entry_point(
                _ECHO, {"value": 3}
            )
        )
        assert backend.calls[0]["label"] == "tool 'grep'"
        assert seen[0].tool_name == "grep"

    def test_the_run_is_named_by_its_entry_point_with_no_tool_name(self) -> None:
        bus, seen = _events()
        backend = _replied()
        _run(_no_tool(backend, events=bus).run_entry_point(_ECHO, {"value": 3}))
        assert backend.calls[0]["label"] == _ECHO
        assert seen[0].tool_name is None


class TestNamedRunBounds:
    def test_with_no_limits_the_settings_apply(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        bus, seen = _events()
        monkeypatch.setattr(config_mod.settings.limits.compute, "wall_seconds", 9.0)
        backend = _replied()
        _run(_no_tool(backend, events=bus).run_entry_point(_ECHO, {"value": 3}))
        assert seen[0].bounds.wall_seconds == 9.0
        assert backend.calls[0]["limits"].wall_seconds == 9.0

    def test_limits_clamp_once_to_the_settings(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        bus, seen = _events()
        monkeypatch.setattr(config_mod.settings.limits.compute, "wall_seconds", 9.0)
        backend = _replied()
        _run(
            _no_tool(backend, events=bus).run_entry_point(
                _ECHO, {"value": 3}, limits=ComputeBounds(wall_seconds=100)
            )
        )
        assert seen[0].bounds.wall_seconds == 9.0

    def test_the_driver_s_ceiling_clamps_them_too(self) -> None:
        bus, seen = _events()
        backend = _replied()
        driver = _no_tool(
            backend, events=bus, compute_bounds=ComputeBounds(wall_seconds=4)
        )
        _run(driver.run_entry_point(_ECHO, {"value": 3}, limits=ComputeBounds()))
        assert seen[0].bounds.wall_seconds == 4

    def test_a_no_tool_run_reads_no_entry_under_its_name(self) -> None:
        bus, seen = _events()
        backend = _replied()
        driver = _no_tool(
            backend,
            tool_name="named",
            events=bus,
            bounded_tools={"named": ComputeBounds(wall_seconds=4)},
        )
        _run(driver.run_entry_point(_ECHO, {"value": 3}))
        assert seen[0].bounds.wall_seconds == 0

    def test_a_tool_s_run_reads_its_entry(self) -> None:
        bus, seen = _events()
        backend = _replied(ISOLATED)
        driver = ManagedWorkspace(
            backend,
            _Tool(),
            events=bus,
            bounded_tools={"lint": ComputeBounds(wall_seconds=4)},
        )
        _run(driver.run_entry_point(_ECHO, {"value": 3}))
        assert seen[0].bounds.wall_seconds == 4
        assert backend.calls[0]["limits"].wall_seconds == 4

    def test_limits_of_the_wrong_kind_is_refused_with_no_event(self) -> None:
        bus, seen = _events()
        driver = _no_tool(_Backend(), events=bus)
        with pytest.raises(ConfigurationError, match="ComputeBounds"):
            _run(driver.run_entry_point(_ECHO, {}, limits=3))  # type: ignore[arg-type]
        assert seen == []

    def test_there_is_one_clamp_so_the_output_bound_stays_the_bound(self) -> None:
        backend = _replied()
        _run(
            _no_tool(backend).run_entry_point(
                _ECHO, {"value": 3}, limits=ComputeBounds(output_bytes=512)
            )
        )
        assert backend.calls[0]["limits"].output_bytes == 512


class TestTheLevelOfANamedRun:
    def test_a_tool_declaring_exec_isolation_runs_at_it(self) -> None:
        backend = _replied(ISOLATED)
        _run(ManagedWorkspace(backend, _Tool()).run_entry_point(_ECHO, {"value": 3}))
        assert backend.calls[0]["required"] is ISOLATED

    def test_a_tool_declaring_isolation_runs_at_it(self) -> None:
        backend = _replied(BOUNDED)
        _run(
            ManagedWorkspace(backend, _IsolationTool()).run_entry_point(
                _ECHO, {"value": 3}
            )
        )
        assert backend.calls[0]["required"] is BOUNDED

    def test_a_tool_declaring_neither_is_refused_and_nothing_runs(self) -> None:
        backend = _Backend()
        with pytest.raises(ConfigurationError, match="declares"):
            _run(ManagedWorkspace(backend, _NoLevelTool()).run_entry_point(_ECHO, {}))
        assert backend.calls == []


class TestANamedRunWithNoBackend:
    def test_it_refuses_typed_with_one_refused_event(
        self, audit: pytest.LogCaptureFixture
    ) -> None:
        bus, seen = _events()
        with pytest.raises(SandboxUnavailableError, match="no workspace"):
            _run(_no_tool(None, events=bus).run_entry_point(_ECHO, {}))
        assert [event.outcome for event in seen] == [Outcome.REFUSED]
        assert seen[0].entry_point == _ECHO
        assert len(_audit_lines(audit)) == 1

    @pytest.mark.parametrize("level", [BOUNDED, ISOLATED])
    def test_inside_a_bounded_child_it_is_the_nested_refusal(
        self, level: IsolationLevel
    ) -> None:
        def in_child() -> None:
            _bind_isolation(level)
            with pytest.raises(SandboxUnavailableError) as caught:
                _run(ManagedWorkspace(None, _Tool()).run_entry_point(_ECHO, {}))
            assert "bounded child" in str(caught.value)
            assert level.value in str(caught.value)

        contextvars.copy_context().run(in_child)

    def test_inside_a_bounded_child_a_driver_with_a_backend_refuses_too(self) -> None:
        backend = _replied()

        def in_child() -> None:
            _bind_isolation(BOUNDED)
            with pytest.raises(SandboxUnavailableError, match="bounded child"):
                _run(_no_tool(backend).run_entry_point(_ECHO, {"value": 3}))

        contextvars.copy_context().run(in_child)
        assert backend.calls == []


class TestTheCodeRunBelowIsolated:
    def test_it_is_refused_with_one_refused_event_and_nothing_runs(self) -> None:
        bus, seen = _events()
        backend = _Backend()
        driver = _no_tool(backend, BOUNDED, events=bus)
        with pytest.raises(ConfigurationError, match="runs only at"):
            _run(driver.run_entry_point(_CODE_RUN, {"code": "1", "bindings": {}}))
        assert backend.calls == []
        assert [event.outcome for event in seen] == [Outcome.REFUSED]

    def test_a_tool_declaring_bounded_is_refused_too(self) -> None:
        backend = _Backend()
        with pytest.raises(ConfigurationError, match="runs only at"):
            _run(
                ManagedWorkspace(backend, _ExecBoundedTool()).run_entry_point(
                    _CODE_RUN, {"code": "1", "bindings": {}}
                )
            )
        assert backend.calls == []

    def test_it_runs_at_the_isolated_level(self) -> None:
        backend = _replied(ISOLATED)
        _run(
            _no_tool(backend, ISOLATED).run_entry_point(
                _CODE_RUN, {"code": "1", "bindings": {}}
            )
        )
        assert backend.calls[0]["required"] is ISOLATED


class TestTheCodeModules:
    def test_a_plain_entry_names_its_own_module_alone(self) -> None:
        backend = _replied()
        _run(_no_tool(backend).run_entry_point(_ECHO, {"value": 3}))
        assert backend.calls[0]["confinement"].code_modules == (_SELFTEST,)

    def test_a_calling_tool_s_module_is_never_named_with_exec_isolation(self) -> None:
        backend = _replied(ISOLATED)
        _run(ManagedWorkspace(backend, _Tool()).run_entry_point(_ECHO, {"value": 3}))
        assert backend.calls[0]["confinement"].code_modules == (_SELFTEST,)

    def test_a_tool_declaring_isolation_is_named_with_the_entry(self) -> None:
        backend = _replied(BOUNDED)
        _run(
            ManagedWorkspace(backend, _IsolationTool()).run_entry_point(
                _ECHO, {"value": 3}
            )
        )
        assert backend.calls[0]["confinement"].code_modules == (
            _SELFTEST,
            _IsolationTool.__module__,
        )

    def test_a_tool_dispatch_names_the_module_its_payload_names(self) -> None:
        backend = _replied(BOUNDED)
        _run(
            _no_tool(backend).run_entry_point(
                BOUNDED_TOOL_ENTRY_POINT,
                {
                    "tool": f"{_SELFTEST}:SelftestTool",
                    "construction": {},
                    "tool_input": {},
                },
            )
        )
        assert backend.calls[0]["confinement"].code_modules == (
            BOUNDED_TOOL_ENTRY_POINT.partition(":")[0],
            _SELFTEST,
        )

    @pytest.mark.parametrize("tool", [3, "no colon", None])
    def test_a_dispatch_that_names_no_tool_is_refused(self, tool: Any) -> None:
        backend = _Backend()
        with pytest.raises(SandboxWorkerError, match="names its tool") as caught:
            _run(
                _no_tool(backend).run_entry_point(
                    BOUNDED_TOOL_ENTRY_POINT, {"tool": tool}
                )
            )
        assert caught.value.kind is SandboxWorkerError.Kind.REQUEST
        assert backend.calls == []

    def test_a_plain_exec_still_sends_none(self) -> None:
        backend = _Backend()
        _run(ManagedWorkspace(backend, _Tool()).exec(["ruff"]))
        assert backend.calls[0]["confinement"].code_modules == ()


class TestADispatchPayload:
    """What a tool dispatch's request carries for the backend never reaches the entry."""

    def _dispatch(self, **fields: Any) -> dict[str, Any]:
        return {
            "tool": f"{_SELFTEST}:SelftestTool",
            "construction": {},
            "tool_input": {},
            **fields,
        }

    def _sent(self, backend: _Backend) -> dict[str, Any]:
        frames = protocol.FrameDecoder().feed(backend.calls[0]["stdin"])
        return frames[0][protocol.FIELD_ARGUMENTS]

    @pytest.mark.parametrize("level", [BOUNDED, ISOLATED])
    def test_programs_move_to_the_confinement(self, level: IsolationLevel) -> None:
        backend = _replied(level)
        _run(
            _no_tool(backend, level).run_entry_point(
                BOUNDED_TOOL_ENTRY_POINT, self._dispatch(executables=["ruff", "git"])
            )
        )
        assert backend.calls[0]["confinement"].programs == ("ruff", "git")
        assert "executables" not in self._sent(backend)

    def test_path_grants_move_to_the_confinement(self, base: Path) -> None:
        tree = _made(base / "tree")
        backend = _replied(ISOLATED)
        _run(
            _no_tool(backend, ISOLATED).run_entry_point(
                BOUNDED_TOOL_ENTRY_POINT,
                self._dispatch(path_grants={"read": [str(tree)], "write": []}),
            )
        )
        assert backend.calls[0]["confinement"].paths == PathGrants(read=(str(tree),))
        assert "path_grants" not in self._sent(backend)

    def test_a_plain_entry_keeps_arguments_of_those_names(self) -> None:
        backend = _replied()
        _run(
            _no_tool(backend).run_entry_point(
                _ECHO, {"executables": ["x"], "path_grants": 3}
            )
        )
        sent = self._sent(backend)
        assert sent == {"executables": ["x"], "path_grants": 3}
        assert backend.calls[0]["confinement"].programs == ()

    def test_path_grants_cut_to_the_bag_the_payload_carries(self, base: Path) -> None:
        inside = _made(base / "bag" / "inside")
        outside = _made(base / "outside")
        backend = _replied(ISOLATED)
        _run(
            _no_tool(backend, ISOLATED).run_entry_point(
                BOUNDED_TOOL_ENTRY_POINT,
                self._dispatch(
                    path_grants={"read": [str(inside), str(outside)], "write": []},
                    capability_bag=bag_to_wire(_bag(base / "bag")),
                ),
            )
        )
        assert backend.calls[0]["confinement"].paths == PathGrants(read=(str(inside),))
        assert self._sent(backend)["capability_bag"] is not None

    def test_no_declaration_reads_the_bag_for_a_tool_that_reads(
        self, base: Path
    ) -> None:
        root = _made(base / "bag")
        backend = _replied(ISOLATED)
        _run(
            _no_tool(backend, ISOLATED).run_entry_point(
                BOUNDED_TOOL_ENTRY_POINT,
                self._dispatch(capability_bag=bag_to_wire(_bag(root))),
            )
        )
        assert backend.calls[0]["confinement"].paths == PathGrants(read=(str(root),))

    def test_no_declaration_writes_the_bag_for_a_tool_that_mutates(
        self, base: Path
    ) -> None:
        root = _made(base / "bag")
        backend = _replied(ISOLATED)
        payload = self._dispatch(capability_bag=bag_to_wire(_bag(root)))
        payload["tool"] = f"{__name__}:_MutatingIsolationTool"
        _run(
            _no_tool(backend, ISOLATED).run_entry_point(
                BOUNDED_TOOL_ENTRY_POINT, payload
            )
        )
        assert backend.calls[0]["confinement"].paths == PathGrants(write=(str(root),))

    def test_no_declaration_and_no_bag_grants_nothing(self) -> None:
        backend = _replied(ISOLATED)
        _run(
            _no_tool(backend, ISOLATED).run_entry_point(
                BOUNDED_TOOL_ENTRY_POINT, self._dispatch()
            )
        )
        assert backend.calls[0]["confinement"].paths == PathGrants()

    def test_a_bag_a_child_could_not_rebuild_is_refused(self) -> None:
        backend = _Backend()
        with pytest.raises(SandboxWorkerError, match="rebuild") as caught:
            _run(
                _no_tool(backend, ISOLATED).run_entry_point(
                    BOUNDED_TOOL_ENTRY_POINT, self._dispatch(capability_bag={"x": 1})
                )
            )
        assert caught.value.kind is SandboxWorkerError.Kind.REQUEST
        assert backend.calls == []

    @pytest.mark.parametrize(
        "carried",
        [
            pytest.param(3, id="not a mapping"),
            pytest.param({"read": []}, id="a key short"),
            pytest.param({"read": "x", "write": []}, id="not a list"),
            pytest.param({"read": ["rel"], "write": []}, id="relative"),
        ],
    )
    def test_path_grants_of_the_wrong_shape_are_refused(self, carried: Any) -> None:
        backend = _Backend()
        with pytest.raises(ConfigurationError, match="path_grants"):
            _run(
                _no_tool(backend, ISOLATED).run_entry_point(
                    BOUNDED_TOOL_ENTRY_POINT, self._dispatch(path_grants=carried)
                )
            )
        assert backend.calls == []

    def test_below_the_isolated_level_nothing_is_walked(self, base: Path) -> None:
        missing = base / "gone"
        backend = _replied()
        _run(
            _no_tool(backend).run_entry_point(
                BOUNDED_TOOL_ENTRY_POINT,
                self._dispatch(path_grants={"read": [str(missing)], "write": []}),
            )
        )
        assert backend.calls[0]["confinement"].paths == PathGrants()


class _MutatingIsolationTool(_IsolationTool):
    side_effect = SideEffect.MUTATING


class TestTheWalkOfANamedRun:
    def _carrying(self, tool: str, *prefixes: Path) -> dict[str, Any]:
        """A dispatch under a bag whose prefixes cross as named, links and all."""
        return {
            "tool": tool,
            "construction": {},
            "tool_input": {},
            "capability_bag": {
                "tools": [],
                "path_prefixes": sorted(str(path) for path in prefixes),
                "hosts": [],
                "models": [],
            },
        }

    _READER = f"{_SELFTEST}:SelftestTool"
    _WRITER = f"{__name__}:_MutatingIsolationTool"

    def test_a_link_the_bag_may_write_is_refused_on_a_reading_dispatch(
        self, base: Path
    ) -> None:
        root = _made(base / "w")
        outside = _made(base / "outside")
        link = root / "out"
        link.symlink_to(outside)
        backend = _Backend()
        with pytest.raises(ConfigurationError) as caught:
            _run(
                _no_tool(backend, ISOLATED).run_entry_point(
                    BOUNDED_TOOL_ENTRY_POINT, self._carrying(self._READER, root, link)
                )
            )
        assert str(link) in str(caught.value)
        assert str(root) in str(caught.value)
        assert not isinstance(caught.value, SandboxUnavailableError)
        assert backend.calls == []

    def test_a_link_a_write_grant_holds_is_refused(self, base: Path) -> None:
        root = _made(base / "w")
        outside = _made(base / "outside")
        link = root / "via"
        link.symlink_to(outside)
        (outside / "inner").mkdir()
        backend = _Backend()
        with pytest.raises(ConfigurationError) as caught:
            _run(
                _no_tool(backend, ISOLATED).run_entry_point(
                    BOUNDED_TOOL_ENTRY_POINT,
                    self._carrying(self._WRITER, root, link / "inner"),
                )
            )
        assert str(link) in str(caught.value)
        assert backend.calls == []

    def test_a_host_link_nothing_writes_is_resolved_once_to_its_real_path(
        self, base: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        real = _made(base / "real")
        alias = base / "alias"
        alias.symlink_to(real)
        walked: list[str] = []
        lookup = protocol.lookup_entries

        def counting(path: str) -> Any:
            if path == str(alias):
                walked.append(path)
            return lookup(path)

        monkeypatch.setattr(protocol, "lookup_entries", counting)
        backend = _replied(ISOLATED)
        _run(
            _no_tool(backend, ISOLATED).run_entry_point(
                BOUNDED_TOOL_ENTRY_POINT, self._carrying(self._WRITER, alias)
            )
        )
        assert backend.calls[0]["confinement"].paths == PathGrants(write=(str(real),))
        assert len(walked) == 1

    def test_a_declared_path_that_now_passes_a_link_is_refused(
        self, base: Path
    ) -> None:
        real = _made(base / "real")
        alias = base / "alias"
        alias.symlink_to(real)
        backend = _Backend()
        with pytest.raises(ConfigurationError, match="now reached through a link"):
            _run(
                _no_tool(backend, ISOLATED).run_entry_point(
                    BOUNDED_TOOL_ENTRY_POINT,
                    {
                        "tool": self._READER,
                        "construction": {},
                        "tool_input": {},
                        "path_grants": {"read": [str(alias)], "write": []},
                    },
                )
            )
        assert backend.calls == []

    def test_a_grant_that_does_not_exist_is_refused_naming_its_source(
        self, base: Path
    ) -> None:
        backend = _Backend()
        with pytest.raises(ConfigurationError, match="capability bag grants"):
            _run(
                _no_tool(backend, ISOLATED).run_entry_point(
                    BOUNDED_TOOL_ENTRY_POINT,
                    self._carrying(self._READER, base / "gone"),
                )
            )
        with pytest.raises(ConfigurationError, match="declares the path grant"):
            _run(
                _no_tool(backend, ISOLATED).run_entry_point(
                    BOUNDED_TOOL_ENTRY_POINT,
                    {
                        "tool": self._READER,
                        "construction": {},
                        "tool_input": {},
                        "path_grants": {"read": [str(base / "gone")], "write": []},
                    },
                )
            )
        assert backend.calls == []

    def test_a_bag_prefix_no_child_is_granted_is_refused_naming_the_bag(self) -> None:
        backend = _Backend()
        with pytest.raises(ConfigurationError, match="capability bag of .* never"):
            _run(
                _no_tool(backend, ISOLATED).run_entry_point(
                    BOUNDED_TOOL_ENTRY_POINT,
                    {
                        "tool": self._READER,
                        "construction": {},
                        "tool_input": {},
                        "capability_bag": bag_to_wire(_bag(Path("/"))),
                    },
                )
            )
        assert backend.calls == []

    def test_a_tool_module_through_a_link_the_bag_holds_is_named_as_the_module(
        self, base: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        shared = _made(base / "shared")
        project = _made(base / "project")
        (project / "lib").symlink_to(shared)
        (shared / "linked_driver_tool.py").write_text("VALUE = 1\n")
        monkeypatch.syspath_prepend(str(project / "lib"))
        importlib.invalidate_caches()
        backend = _Backend()
        with pytest.raises(ConfigurationError) as caught:
            _run(
                _no_tool(backend, ISOLATED).run_entry_point(
                    BOUNDED_TOOL_ENTRY_POINT,
                    self._carrying("linked_driver_tool:SomeTool", project),
                )
            )
        text = str(caught.value)
        assert "the tool's module path" in text
        assert "import the tool from its real path" in text
        assert str(project / "lib") in text
        assert backend.calls == []

    def test_an_exec_tool_declaring_nothing_is_granted_nothing_under_a_bag(
        self, base: Path
    ) -> None:
        root = _made(base / "bag")
        backend = _replied(ISOLATED)
        driver = ManagedWorkspace(backend, _Tool(), capability_bag=_bag(root))
        _run(driver.run_entry_point(_ECHO, {"value": 3}))
        assert backend.calls[0]["confinement"].paths == PathGrants()

    def test_an_exec_tool_s_declaration_is_cut_to_the_bag(self, base: Path) -> None:
        inside = _made(base / "bag" / "inside")
        outside = _made(base / "outside")
        backend = _replied(ISOLATED)
        driver = ManagedWorkspace(
            backend,
            _Tool(PathGrants(read=(str(inside), str(outside)))),
            capability_bag=_bag(base / "bag"),
        )
        _run(driver.run_entry_point(_ECHO, {"value": 3}))
        assert backend.calls[0]["confinement"].paths == PathGrants(read=(str(inside),))

    def test_a_tool_declaring_isolation_with_nothing_declared_reads_the_bag(
        self, base: Path
    ) -> None:
        root = _made(base / "bag")
        backend = _replied(ISOLATED)
        tool = _IsolationTool()
        tool.isolation = ISOLATED
        driver = ManagedWorkspace(backend, tool, capability_bag=_bag(root))
        _run(driver.run_entry_point(_ECHO, {"value": 3}))
        assert backend.calls[0]["confinement"].paths == PathGrants(read=(str(root),))

    def test_the_walk_leaves_the_event_loop_free(
        self, base: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import threading

        loop_thread = threading.current_thread()
        seen: list[threading.Thread] = []
        lookup = protocol.lookup_entries

        def recording(path: str) -> Any:
            seen.append(threading.current_thread())
            return lookup(path)

        monkeypatch.setattr(protocol, "lookup_entries", recording)
        root = _made(base / "bag")
        backend = _replied(ISOLATED)
        _run(
            _no_tool(backend, ISOLATED).run_entry_point(
                BOUNDED_TOOL_ENTRY_POINT, self._carrying(self._READER, root)
            )
        )
        assert seen
        assert all(thread is not loop_thread for thread in seen)


class TestTheRecordOfANamedRun:
    def _one(
        self,
        backend: _Backend,
        audit: pytest.LogCaptureFixture,
        *,
        raises: Any = None,
        entry: str = _ECHO,
        limits: Optional[ComputeBounds] = None,
    ) -> tuple[BoundedRunEvent, str]:
        bus, seen = _events()
        call = _no_tool(backend, events=bus).run_entry_point(
            entry, {"value": 3}, limits=limits
        )
        if raises is None:
            _run(call)
        else:
            with pytest.raises(raises):
                _run(call)
        assert len(seen) == 1, seen
        lines = _audit_lines(audit)
        assert len(lines) == 1, lines
        return seen[0], lines[0]

    def test_a_returned_value_is_completed_naming_the_level(
        self, audit: pytest.LogCaptureFixture
    ) -> None:
        event, line = self._one(_replied(), audit)
        assert event.outcome is Outcome.COMPLETED
        assert event.entry_point == _ECHO
        assert event.achieved is BOUNDED
        assert event.required is BOUNDED
        assert event.duration_seconds == 0.25
        assert event.bound is None
        assert f"entry_point={_ECHO}" in line
        assert "outcome=completed" in line
        assert "exit_code=0" in line
        assert "seconds=0.250" in line

    def test_a_raise_is_raised_naming_the_level(
        self, audit: pytest.LogCaptureFixture
    ) -> None:
        event, line = self._one(_Backend(_raised_reply()), audit)
        assert event.outcome is Outcome.RAISED
        assert event.achieved is BOUNDED
        assert "outcome=raised" in line
        assert "achieved=bounded" in line

    @pytest.mark.parametrize(
        "bound, limits, fields",
        [
            pytest.param(
                Bound.WALL,
                ComputeBounds(wall_seconds=2),
                {"exit_code": None, "timed_out": True},
                id="wall",
            ),
            pytest.param(
                Bound.CPU,
                ComputeBounds(cpu_seconds=2),
                {"exit_code": -24},
                id="cpu",
            ),
            pytest.param(
                Bound.FILE_SIZE,
                ComputeBounds(file_bytes=16),
                {"exit_code": -25},
                id="file",
            ),
        ],
    )
    def test_a_bound_reported_in_the_answer_is_bound_tripped(
        self,
        audit: pytest.LogCaptureFixture,
        bound: Bound,
        limits: ComputeBounds,
        fields: dict[str, Any],
    ) -> None:
        backend = _Backend(_result(stdout=b"", **fields))
        event, line = self._one(
            backend, audit, raises=ResourceBoundExceededError, limits=limits
        )
        assert event.outcome is Outcome.BOUND_TRIPPED
        assert event.bound is bound
        assert event.achieved is None
        assert f"outcome=bound_tripped:{bound.value}" in line

    def test_a_memory_bound_is_bound_tripped(
        self, audit: pytest.LogCaptureFixture
    ) -> None:
        handshake = _frame_of(
            **{
                protocol.FIELD_FRAME: protocol.FRAME_HANDSHAKE,
                protocol.FIELD_PROTOCOL: protocol.PROTOCOL_VERSION,
                protocol.FIELD_ISOLATION: "bounded",
                protocol.FIELD_ADDRESS_SPACE_BYTES: 1 << 20,
            }
        )
        status = _frame_of(
            **{
                protocol.FIELD_FRAME: protocol.FRAME_RESULT,
                protocol.FIELD_STATUS: protocol.STATUS_MEMORY,
                protocol.FIELD_TEXT: "out",
            }
        )
        backend = _Backend(
            _result(
                stdout=handshake + status,
                exit_code=protocol.EXIT_CODES[protocol.STATUS_MEMORY],
            )
        )
        event, _ = self._one(
            backend,
            audit,
            raises=ResourceBoundExceededError,
            limits=ComputeBounds(memory_bytes=1 << 20, wall_seconds=30),
        )
        assert event.outcome is Outcome.BOUND_TRIPPED
        assert event.bound is Bound.MEMORY

    def test_an_output_bound_the_backend_raised_is_bound_tripped(
        self, audit: pytest.LogCaptureFixture
    ) -> None:
        backend = _Backend(
            raises=ResourceBoundExceededError(
                "tripped", bound=Bound.OUTPUT, limit=512, stdout="raw", stderr="kept"
            )
        )
        event, _ = self._one(
            backend,
            audit,
            raises=ResourceBoundExceededError,
            limits=ComputeBounds(output_bytes=512),
        )
        assert event.outcome is Outcome.BOUND_TRIPPED
        assert event.bound is Bound.OUTPUT

    def test_a_refused_reply_is_failed(self, audit: pytest.LogCaptureFixture) -> None:
        backend = _Backend(_result(stdout=b"not a frame at all", exit_code=0))
        event, line = self._one(backend, audit, raises=SandboxWorkerError)
        assert event.outcome is Outcome.FAILED
        assert event.achieved is None
        assert "outcome=failed" in line
        assert "exit_code=0" in line

    def test_a_death_is_failed(self, audit: pytest.LogCaptureFixture) -> None:
        backend = _Backend(_result(stdout=b"", exit_code=-11))
        event, line = self._one(backend, audit, raises=SandboxWorkerError)
        assert event.outcome is Outcome.FAILED
        assert "exit_code=-11" in line

    def test_a_malformed_entry_is_failed(self, audit: pytest.LogCaptureFixture) -> None:
        event, _ = self._one(
            _Backend(), audit, raises=SandboxWorkerError, entry="no colon"
        )
        assert event.outcome is Outcome.FAILED
        assert event.entry_point == "no colon"

    def test_a_backend_s_refusal_is_refused_taking_no_time(
        self, audit: pytest.LogCaptureFixture
    ) -> None:
        backend = _Backend(
            raises=SandboxUnavailableError(
                "unreachable", required=BOUNDED, available=frozenset()
            )
        )
        event, _ = self._one(backend, audit, raises=SandboxUnavailableError)
        assert event.outcome is Outcome.REFUSED
        assert event.duration_seconds == 0.0

    def test_a_raw_error_from_a_backend_is_failed(
        self, audit: pytest.LogCaptureFixture
    ) -> None:
        event, _ = self._one(
            _Backend(raises=ValueError("boom")), audit, raises=SandboxWorkerError
        )
        assert event.outcome is Outcome.FAILED

    def test_it_never_goes_through_exec_so_there_is_one_event(
        self, audit: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def refuse(*args: Any, **fields: Any) -> Any:
            raise AssertionError("a named run went through the driver's exec")

        monkeypatch.setattr(ManagedWorkspace, "exec", refuse)
        event, _ = self._one(_replied(), audit)
        assert event.entry_point == _ECHO

    def test_the_audit_line_names_no_pid(self, audit: pytest.LogCaptureFixture) -> None:
        _, line = self._one(_replied(), audit)
        assert "pid" not in line

    def test_the_audit_line_keeps_a_hostile_entry_on_one_line(
        self, audit: pytest.LogCaptureFixture
    ) -> None:
        _, line = self._one(
            _Backend(), audit, raises=SandboxWorkerError, entry="a\nb:c"
        )
        assert "\n" not in line


class TestAWeakerAnswerToANamedRun:
    def test_a_backend_answering_a_weaker_level_is_refused(
        self, audit: pytest.LogCaptureFixture
    ) -> None:
        bus, seen = _events()
        backend = _Backend(_result(stdout=_reply(ISOLATED), level=BOUNDED))
        with pytest.raises(SandboxUnavailableError, match="answered"):
            _run(
                _no_tool(backend, ISOLATED, events=bus).run_entry_point(
                    _ECHO, {"value": 3}
                )
            )
        assert [event.outcome for event in seen] == [Outcome.REFUSED]
        assert seen[0].achieved is None
        assert len(_audit_lines(audit)) == 1

    def test_a_backend_answering_a_wrong_type_is_refused(self) -> None:
        bus, seen = _events()
        backend = _Backend("a text")
        with pytest.raises(SandboxUnavailableError, match="answered"):
            _run(
                _no_tool(backend, ISOLATED, events=bus).run_entry_point(
                    _ECHO, {"value": 3}
                )
            )
        assert [event.outcome for event in seen] == [Outcome.REFUSED]


class _NoFairlibInside(_Backend):
    """A backend that shares no filesystem with this host, as it declares."""

    @property
    def isolation(self) -> Isolation:
        return Isolation(levels=frozenset({BOUNDED, ISOLATED}), fairlib_inside=False)


class TestABackendWithNoFairlibInside:
    @pytest.mark.parametrize("level", [BOUNDED, ISOLATED])
    def test_a_named_run_is_refused_with_nothing_sent_to_the_backend(
        self, audit: pytest.LogCaptureFixture, level: IsolationLevel
    ) -> None:
        bus, seen = _events()
        backend = _NoFairlibInside(_result(stdout=_reply(level), level=level))
        with pytest.raises(
            SandboxUnavailableError, match="fairlib_inside=False"
        ) as info:
            _run(
                _no_tool(backend, level, events=bus).run_entry_point(
                    _ECHO, {"value": 3}
                )
            )
        assert "_NoFairlibInside" in str(info.value)
        assert info.value.required is level
        assert info.value.available == frozenset({BOUNDED, ISOLATED})
        assert backend.calls == []
        assert [event.outcome for event in seen] == [Outcome.REFUSED]
        assert seen[0].achieved is None
        assert len(_audit_lines(audit)) == 1

    def test_a_tool_declaring_isolation_is_refused_the_same_way(self) -> None:
        bus, seen = _events()
        backend = _NoFairlibInside()
        with pytest.raises(SandboxUnavailableError, match="fairlib_inside=False"):
            _run(
                ManagedWorkspace(backend, _IsolationTool(), events=bus).run_entry_point(
                    _ECHO, {"value": 3}
                )
            )
        assert backend.calls == []
        assert [event.outcome for event in seen] == [Outcome.REFUSED]

    def test_a_refusal_comes_before_a_path_is_looked_at(self, base: Path) -> None:
        """The grant is gone from the disk, which a walk would refuse otherwise."""
        gone = _made(base / "gone")
        tool = _Tool(PathGrants(read=(str(gone),)))
        gone.rmdir()
        backend = _NoFairlibInside()
        with pytest.raises(SandboxUnavailableError, match="fairlib_inside=False"):
            _run(ManagedWorkspace(backend, tool).run_entry_point(_ECHO, {"value": 3}))
        assert backend.calls == []

    def test_a_command_needs_no_fairlib_and_still_goes_to_the_backend(self) -> None:
        backend = _NoFairlibInside(_result(level=BOUNDED))
        result = _run(ManagedWorkspace(backend, _BoundedTool()).exec(["true"]))
        assert result.exit_code == 0
        assert len(backend.calls) == 1


class TestAWallTheBackendReports:
    def test_with_no_wall_bound_it_names_no_bound_of_zero(
        self, audit: pytest.LogCaptureFixture
    ) -> None:
        bus, seen = _events()
        backend = _Backend(
            _result(stdout=_reply(), timed_out=True, exit_code=None, level=BOUNDED)
        )
        with pytest.raises(ResourceBoundExceededError) as info:
            _run(_no_tool(backend, events=bus).run_entry_point(_ECHO, {"value": 3}))
        text = str(info.value)
        assert "bound of" not in text
        assert "no wall bound" in text
        assert info.value.bound is Bound.WALL
        assert info.value.limit == 0
        assert [event.bound for event in seen] == [Bound.WALL]

    def test_with_a_wall_bound_it_names_that_bound(self) -> None:
        backend = _Backend(
            _result(stdout=_reply(), timed_out=True, exit_code=None, level=BOUNDED)
        )
        with pytest.raises(
            ResourceBoundExceededError, match=r"reached its wall bound of 7\.0 seconds"
        ):
            _run(
                _no_tool(backend).run_entry_point(
                    _ECHO, {"value": 3}, limits=ComputeBounds(wall_seconds=7.0)
                )
            )


class TestACancelOfANamedRun:
    def test_while_the_backend_runs_it_returns_once_stopped_with_one_event(
        self,
    ) -> None:
        bus, seen = _events()
        order: list[str] = []
        backend = _Hanging()
        bus.subscribe(BoundedRunEvent, lambda event: order.append(str(backend.stopped)))

        async def main() -> None:
            task = asyncio.create_task(
                _no_tool(backend, events=bus).run_entry_point(_ECHO, {"value": 3})
            )
            await asyncio.wait_for(backend.started.wait(), _PATIENCE)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(task, _PATIENCE)

        asyncio.run(main())
        assert [event.outcome for event in seen] == [Outcome.FAILED]
        assert order == ["True"]

    def test_before_the_backend_is_reached_it_is_one_event_and_nothing_runs(
        self,
    ) -> None:
        """The payload holds the worker thread, so the cancel lands before the backend.

        A thread left to itself may finish inside its own submit, and on Python
        3.14 the task then reaches the backend without suspending once.
        """
        bus, seen = _events()
        backend = _Backend()
        release = threading.Event()

        async def main() -> None:
            task = asyncio.create_task(
                _no_tool(backend, events=bus).run_entry_point(
                    _ECHO, _HeldPayload({"value": 3}, release)
                )
            )
            await asyncio.sleep(0)
            task.cancel()
            release.set()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(task, _PATIENCE)

        try:
            asyncio.run(main())
        finally:
            release.set()
        assert backend.calls == []
        assert [event.outcome for event in seen] == [Outcome.FAILED]

    def test_a_cancel_before_the_first_step_is_no_run_and_no_record(self) -> None:
        bus, seen = _events()
        backend = _Backend()

        async def main() -> None:
            task = asyncio.create_task(
                _no_tool(backend, events=bus).run_entry_point(_ECHO, {"value": 3})
            )
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(task, _PATIENCE)

        asyncio.run(main())
        assert backend.calls == []
        assert seen == []

    def test_a_second_cancel_while_it_stops_is_still_one_event(self) -> None:
        bus, seen = _events()
        release = asyncio.Event

        class _SlowToStop(_Backend):
            def __init__(self) -> None:
                super().__init__()
                self.release = release()

            async def exec(self, command: Sequence[str], **fields: Any) -> ExecResult:
                await super().exec(command, **fields)
                try:
                    await asyncio.Event().wait()
                except asyncio.CancelledError:
                    while not self.release.is_set():
                        try:
                            await self.release.wait()
                        except asyncio.CancelledError:
                            continue
                    raise
                raise AssertionError("the wait ended with no cancel")

        backend = _SlowToStop()

        async def main() -> None:
            task = asyncio.create_task(
                _no_tool(backend, events=bus).run_entry_point(_ECHO, {"value": 3})
            )
            await asyncio.wait_for(backend.started.wait(), _PATIENCE)
            task.cancel()
            await asyncio.sleep(0)
            task.cancel()
            await asyncio.sleep(0)
            assert seen == []
            backend.release.set()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(task, _PATIENCE)

        asyncio.run(main())
        assert [event.outcome for event in seen] == [Outcome.FAILED]

    @supported_host_only
    @isolation_supported
    def test_a_real_run_cancelled_is_dead_at_return_with_one_event(
        self, base: Path
    ) -> None:
        from fairlib.modules.security.local_workspace import LocalWorkspace

        bus, seen = _events()
        pid_file = base / "pid"
        code = (
            "import os, time\n"
            f"with open({str(pid_file) + '.tmp'!r}, 'w') as file:\n"
            "    file.write(str(os.getpid()))\n"
            f"os.rename({str(pid_file) + '.tmp'!r}, {str(pid_file)!r})\n"
            "time.sleep(300)\n"
        )

        async def main() -> int:
            driver = ManagedWorkspace(
                LocalWorkspace(), _Tool(PathGrants(write=(str(base),))), events=bus
            )
            task = asyncio.create_task(
                driver.run_entry_point(_CODE_RUN, {"code": code, "bindings": {}})
            )
            deadline = time.monotonic() + _PATIENCE
            while not pid_file.exists():
                assert time.monotonic() < deadline, "the run never started"
                await asyncio.sleep(0.02)
            pid = int(pid_file.read_text())
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(task, _PATIENCE)
            return pid

        pid = asyncio.run(main())
        assert not _pid_alive(pid)
        assert [event.outcome for event in seen] == [Outcome.FAILED]

    @supported_host_only
    def test_a_real_run_cancelled_at_the_bounded_level_is_dead_at_return(self) -> None:
        from fairlib.modules.security.local_workspace import LocalWorkspace

        bus, seen = _events()

        async def main() -> None:
            task = asyncio.create_task(
                _no_tool(LocalWorkspace(), events=bus).run_entry_point(
                    f"{_SELFTEST}:sleep", {"seconds": 300.0}
                )
            )
            await asyncio.sleep(1.0)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(task, _PATIENCE)

        started = time.monotonic()
        asyncio.run(main())
        assert time.monotonic() - started < _PATIENCE
        assert [event.outcome for event in seen] == [Outcome.FAILED]


_WRITER = "fairlib.modules.action.tools.builtin_tools.write_file:WriteFileTool"
_READER = "fairlib.modules.security.sandbox_selftest:SelftestTool"


def _carrying(tool: str, *prefixes: str) -> dict[str, Any]:
    return {
        "tool": tool,
        "construction": {},
        "tool_input": {},
        "capability_bag": {
            "tools": [],
            "path_prefixes": sorted(prefixes),
            "hosts": [],
            "models": [],
        },
    }


def _walked(payload: Mapping[str, Any]) -> ExecConfinement:
    """What a backend is sent for an isolated dispatch of payload, once the driver's walk took it."""
    backend = _replied(ISOLATED)
    _run(
        _no_tool(backend, ISOLATED).run_entry_point(
            BOUNDED_TOOL_ENTRY_POINT,
            payload,
            limits=ComputeBounds(wall_seconds=_PATIENCE),
        )
    )
    return backend.calls[0]["confinement"]


def _refused_walk(payload: Mapping[str, Any]) -> ConfigurationError:
    """The driver's refusal of an isolated dispatch of payload, with nothing sent to a backend."""
    backend = _replied(ISOLATED)
    with pytest.raises(ConfigurationError) as info:
        _run(
            _no_tool(backend, ISOLATED).run_entry_point(
                BOUNDED_TOOL_ENTRY_POINT,
                payload,
                limits=ComputeBounds(wall_seconds=_PATIENCE),
            )
        )
    assert backend.calls == []
    return info.value


@pytest.fixture
def linked_grants(tmp_path: Path) -> dict[str, Path]:
    """A granted root /w, and a directory outside every grant a link can name."""
    base = tmp_path.resolve()
    root = _made(base / "w")
    outside = _made(base / "outside")
    (outside / "file.txt").write_text("outside\n")
    return {"base": base, "w": root, "outside": outside}


@pytest.fixture
def writer_imported() -> None:
    """Import the writer tool's module, as the parent has when it builds a request.

    The driver reads a dispatch's side effect from the tool class already imported, so a
    writer dispatch whose module is not imported reads as a reading one.
    """
    importlib.import_module(_WRITER.partition(":")[0])


@linux_only
class TestALinkOnAGrantsPath:
    """A link on the way to a grant that the same dispatch may write is refused."""

    @pytest.mark.usefixtures("writer_imported")
    def test_a_directory_link_that_is_itself_a_nested_grant(self, linked_grants):
        root, outside = linked_grants["w"], linked_grants["outside"]
        link = root / "out"
        link.symlink_to(outside)
        error = _refused_walk(_carrying(_WRITER, str(root), str(link)))
        assert str(link) in str(error)
        assert str(root) in str(error)
        assert not isinstance(error, SandboxUnavailableError)
        assert list(outside.iterdir()) == [outside / "file.txt"]

    def test_a_reading_dispatch_under_the_same_bag_is_refused_too(self, linked_grants):
        root, outside = linked_grants["w"], linked_grants["outside"]
        link = root / "out"
        link.symlink_to(outside)
        importlib.import_module(_READER.partition(":")[0])
        error = _refused_walk(_carrying(_READER, str(root), str(link)))
        assert str(link) in str(error)
        assert str(root) in str(error)

    @pytest.mark.usefixtures("writer_imported")
    def test_a_file_link_that_is_a_nested_grant(self, linked_grants):
        root, outside = linked_grants["w"], linked_grants["outside"]
        link = root / "file.txt"
        link.symlink_to(outside / "file.txt")
        assert str(link) in str(_refused_walk(_carrying(_WRITER, str(root), str(link))))

    @pytest.mark.usefixtures("writer_imported")
    def test_a_directory_link_in_the_middle_of_a_nested_grant(self, linked_grants):
        root, outside = linked_grants["w"], linked_grants["outside"]
        _made(outside / "inner")
        link = root / "via"
        link.symlink_to(outside)
        error = _refused_walk(_carrying(_WRITER, str(root), str(link / "inner")))
        assert str(link) in str(error)

    @pytest.mark.usefixtures("writer_imported")
    def test_a_nested_grant_that_is_a_real_directory_is_accepted(self, linked_grants):
        root = linked_grants["w"]
        nested = _made(root / "out")
        sent = _walked(_carrying(_WRITER, str(root), str(nested)))
        assert sent.paths.write == (str(root), str(nested))

    @pytest.mark.usefixtures("writer_imported")
    def test_a_host_link_the_dispatch_cannot_write_is_resolved_once(
        self, linked_grants
    ):
        """A link outside every write grant is followed by the parent, and the real path sent."""
        base, root = linked_grants["base"], linked_grants["w"]
        alias = base / "alias"
        alias.symlink_to(root)
        assert _walked(_carrying(_WRITER, str(alias))).paths.write == (str(root),)

    def test_a_read_grant_is_sent_as_its_real_path(self, linked_grants):
        base, outside = linked_grants["base"], linked_grants["outside"]
        alias = base / "alias"
        alias.symlink_to(outside)
        assert _walked(_carrying(_READER, str(alias))).paths.read == (str(outside),)


def _swap_after_lookup(
    monkeypatch: pytest.MonkeyPatch, swapped: Path, target: Path
) -> list[str]:
    """Replace swapped with a link to target right after the driver's first lookup of it."""
    real_lookup = protocol.lookup_entries
    done: list[str] = []

    def lookup_then_swap(path: str) -> object:
        answer = real_lookup(path)
        if path == str(swapped) and not done:
            os.rename(swapped, swapped.with_name(swapped.name + ".moved"))
            os.symlink(target, swapped)
            done.append(path)
        return answer

    monkeypatch.setattr(protocol, "lookup_entries", lookup_then_swap)
    return done


@linux_only
class TestTheParentSendsThePathItsCheckedWalkReached:
    """No path the driver sends comes from a lookup after the one it checked."""

    @pytest.mark.usefixtures("writer_imported")
    def test_a_write_grant_swapped_for_a_link_after_its_walk_sends_the_reached_path(
        self, linked_grants, monkeypatch
    ):
        root, outside = linked_grants["w"], linked_grants["outside"]
        nested = _made(root / "out")
        done = _swap_after_lookup(monkeypatch, nested, outside)
        sent = _walked(_carrying(_WRITER, str(root), str(nested)))
        assert done, "the swap never ran"
        for path in (*sent.paths.read, *sent.paths.write):
            assert not (path == str(outside) or path.startswith(str(outside) + "/"))
        assert sent.paths.write == (str(root), str(nested))

    def test_a_tool_module_swapped_for_a_link_after_its_walk_sends_the_reached_path(
        self, tmp_path, monkeypatch
    ):
        """A module crosses by name, so its path reaches a backend from no lookup here."""
        base = tmp_path.resolve()
        real = _made(base / "real-project")
        outside = _made(base / "outside")
        module = real / "swapped_origin_tool.py"
        module.write_text("VALUE = 1\n")
        (outside / "swapped_origin_tool.py").write_text("VALUE = 2\n")
        monkeypatch.syspath_prepend(str(real))
        importlib.invalidate_caches()
        real_lookup = protocol.lookup_entries
        done: list[str] = []

        def lookup_then_swap(path: str) -> object:
            answer = real_lookup(path)
            if path == str(module) and not done:
                module.unlink()
                module.symlink_to(outside / "swapped_origin_tool.py")
                done.append(path)
            return answer

        monkeypatch.setattr(protocol, "lookup_entries", lookup_then_swap)
        try:
            sent = _walked(
                {
                    "tool": "swapped_origin_tool:SomeTool",
                    "construction": {},
                    "tool_input": {},
                }
            )
        finally:
            sys.modules.pop("swapped_origin_tool", None)
        assert done, "the swap never ran"
        assert "swapped_origin_tool" in sent.code_modules
        assert sent.paths == PathGrants()

    @isolation_supported
    @pytest.mark.usefixtures("writer_imported")
    def test_the_startup_and_temp_checks_read_the_reached_write_grants(
        self, linked_grants, monkeypatch
    ):
        from fairlib.modules.security import bounded_runner
        from fairlib.modules.security.local_workspace import LocalWorkspace

        base, root = linked_grants["base"], linked_grants["w"]
        alias = base / "alias"
        alias.symlink_to(root)
        checked: list[tuple[str, ...]] = []
        real_refusal = bounded_runner._dependency_refusal

        def spy(dependencies: Any, write_grants: Any) -> Any:
            checked.append(tuple(write_grants))
            return real_refusal(dependencies, write_grants)

        monkeypatch.setattr(bounded_runner, "_dependency_refusal", spy)
        _run(
            _no_tool(LocalWorkspace(), ISOLATED).run_entry_point(
                BOUNDED_TOOL_ENTRY_POINT,
                _carrying(_WRITER, str(alias)),
                limits=ComputeBounds(wall_seconds=_PATIENCE),
            )
        )
        assert checked, "no dependency check ran"
        for grants in checked:
            assert grants == (str(root),), checked

    def test_a_host_link_no_bag_path_holds_is_walked_once_and_its_reached_path_sent(
        self, linked_grants, monkeypatch
    ):
        base, outside = linked_grants["base"], linked_grants["outside"]
        alias = base / "alias"
        alias.symlink_to(outside)
        real_lookup = protocol.lookup_entries
        walked: list[str] = []

        def counting(path: str) -> object:
            if path == str(alias):
                walked.append(path)
            return real_lookup(path)

        monkeypatch.setattr(protocol, "lookup_entries", counting)
        real_realpath = os.path.realpath
        resolved: list[str] = []

        def realpath_spy(path: Any, *args: Any, **kwargs: Any) -> Any:
            resolved.append(os.fspath(path))
            return real_realpath(path, *args, **kwargs)

        monkeypatch.setattr(os.path, "realpath", realpath_spy)
        sent = _walked(_carrying(_READER, str(alias)))
        assert sent.paths.read == (str(outside),)
        assert walked == [str(alias)]
        assert str(alias) not in resolved

    def test_a_path_whose_walk_cannot_finish_is_refused_with_nothing_writable(
        self, monkeypatch
    ):
        module = importlib.import_module(_READER.partition(":")[0])
        origin = os.path.dirname(os.path.realpath(module.__file__ or ""))
        real_lookup = protocol.lookup_entries

        def unfinished_for_the_origin(path: str) -> object:
            if path == origin:
                return f"{path} passes through more than 40 links"
            return real_lookup(path)

        monkeypatch.setattr(protocol, "lookup_entries", unfinished_for_the_origin)
        error = _refused_walk(_carrying(_READER))
        assert "the tool's module path" in str(error)
        assert "cannot be checked" in str(error)
        assert "more than 40 links" in str(error)


class TestTheAuditLineOfANamedRun:
    """Frames are not output, so the line counts what the run itself wrote."""

    def test_the_frames_are_not_counted_as_output(
        self, audit: pytest.LogCaptureFixture
    ) -> None:
        frames = protocol.encode_frame({"frame": "handshake"})
        backend = _Backend(_result(exit_code=0, stdout=frames, stderr=b"said"))
        with pytest.raises(SandboxWorkerError):
            _run(_no_tool(backend).run_entry_point(_ECHO, {"value": 3}))
        line = _audit_lines(audit)[0]
        assert "stdout_bytes=0" in line
        assert "stderr_bytes=4" in line

    def test_a_tripped_bound_counts_the_partial_output_it_kept(
        self, audit: pytest.LogCaptureFixture
    ) -> None:
        backend = _Backend(
            raises=ResourceBoundExceededError(
                "tripped",
                bound=Bound.OUTPUT,
                limit=16,
                stdout="raw frames",
                stderr="kept text",
            )
        )
        with pytest.raises(ResourceBoundExceededError):
            _run(
                _no_tool(backend).run_entry_point(
                    _ECHO, {"value": 3}, limits=ComputeBounds(output_bytes=16)
                )
            )
        line = _audit_lines(audit)[0]
        assert "outcome=bound_tripped:output" in line
        assert "stdout_bytes=0" in line
        assert "stderr_bytes=9" in line


@supported_host_only
class TestANamedRunOnARealWorkspace:
    def test_a_plain_entry_runs_and_is_recorded(
        self, audit: pytest.LogCaptureFixture
    ) -> None:
        from fairlib.modules.security.local_workspace import LocalWorkspace

        bus, seen = _events()
        result = _run(
            _no_tool(LocalWorkspace(), events=bus).run_entry_point(_ECHO, {"value": 3})
        )
        assert result.value == 3
        assert [event.outcome for event in seen] == [Outcome.COMPLETED]
        assert len(_audit_lines(audit)) == 1

    @isolation_supported
    def test_a_grant_reads_inside_it_and_not_outside(self, base: Path) -> None:
        from fairlib.modules.security.local_workspace import LocalWorkspace

        inside = _made(base / "inside")
        outside = _made(base / "outside")
        (inside / "note.txt").write_text("in")
        (outside / "note.txt").write_text("out")
        code = (
            f"print(open({str(inside / 'note.txt')!r}).read())\n"
            "try:\n"
            f"    open({str(outside / 'note.txt')!r})\n"
            "except OSError as exc:\n"
            "    print(type(exc).__name__)\n"
        )
        driver = ManagedWorkspace(
            LocalWorkspace(), _Tool(PathGrants(read=(str(inside),)))
        )
        result = _run(driver.run_entry_point(_CODE_RUN, {"code": code, "bindings": {}}))
        assert result.completed, result.stderr
        assert isinstance(result.value, dict)
        assert result.value[CODE_RUN_STDOUT].split() == ["in", "PermissionError"]


class TestExecInsideABoundedChild:
    @pytest.mark.parametrize("level", [BOUNDED, ISOLATED])
    def test_a_backend_a_driver_holds_is_not_reached(
        self, audit: pytest.LogCaptureFixture, level: IsolationLevel
    ) -> None:
        backend = _Backend()
        bus, seen = _events()

        def in_child() -> None:
            _bind_isolation(level)
            with pytest.raises(SandboxUnavailableError) as caught:
                _run(ManagedWorkspace(backend, _Tool(), events=bus).exec(["ruff"]))
            assert "inside a bounded child" in str(caught.value)

        contextvars.copy_context().run(in_child)
        assert backend.calls == []
        assert [event.outcome for event in seen] == [Outcome.REFUSED]
        assert len(_audit_lines(audit)) == 1


class _WouldHaveRun(_Backend):
    """A backend that runs what it is sent, whatever levels it declares."""

    def __init__(self, levels: frozenset[IsolationLevel]) -> None:
        super().__init__()
        self.levels = levels

    @property
    def isolation(self) -> Isolation:
        return Isolation(levels=self.levels, fairlib_inside=True)


_EXEC_TOOL_AT = {BOUNDED: _BoundedTool, ISOLATED: _Tool}


class TestALevelTheBackendDoesNotDeclareIsRefused:
    @pytest.mark.parametrize("level", [BOUNDED, ISOLATED])
    def test_exec_with_no_level_declared(
        self, audit: pytest.LogCaptureFixture, level: IsolationLevel
    ) -> None:
        backend = _WouldHaveRun(frozenset())
        bus, seen = _events()
        driver = ManagedWorkspace(backend, _EXEC_TOOL_AT[level](), events=bus)
        with pytest.raises(SandboxUnavailableError) as caught:
            _run(driver.exec(["ruff"]))
        assert caught.value.required is level
        assert caught.value.available == frozenset()
        assert backend.calls == []
        assert [event.outcome for event in seen] == [Outcome.REFUSED]
        assert len(_audit_lines(audit)) == 1

    @pytest.mark.parametrize("level", [BOUNDED, ISOLATED])
    def test_a_named_run_with_no_level_declared(
        self, audit: pytest.LogCaptureFixture, level: IsolationLevel
    ) -> None:
        backend = _WouldHaveRun(frozenset())
        bus, seen = _events()
        driver = _no_tool(backend, required=level, events=bus)
        with pytest.raises(SandboxUnavailableError) as caught:
            _run(driver.run_entry_point(_ECHO, {"value": 3}))
        assert caught.value.required is level
        assert caught.value.available == frozenset()
        assert backend.calls == []
        assert [event.outcome for event in seen] == [Outcome.REFUSED]
        assert len(_audit_lines(audit)) == 1

    def test_exec_at_a_level_other_than_the_one_declared(self) -> None:
        backend = _WouldHaveRun(frozenset({BOUNDED}))
        driver = ManagedWorkspace(backend, _Tool())
        with pytest.raises(SandboxUnavailableError) as caught:
            _run(driver.exec(["ruff"]))
        assert caught.value.required is ISOLATED
        assert caught.value.available == frozenset({BOUNDED})
        assert type(backend).__name__ in str(caught.value)
        assert backend.calls == []

    def test_a_named_run_at_a_level_other_than_the_one_declared(self) -> None:
        backend = _WouldHaveRun(frozenset({BOUNDED}))
        driver = _no_tool(backend, required=ISOLATED)
        with pytest.raises(SandboxUnavailableError) as caught:
            _run(driver.run_entry_point(_ECHO, {"value": 3}))
        assert caught.value.available == frozenset({BOUNDED})
        assert backend.calls == []

    def test_a_backend_declaring_the_stronger_level_serves_the_weaker(self) -> None:
        backend = _WouldHaveRun(frozenset({ISOLATED}))
        result = _run(ManagedWorkspace(backend, _BoundedTool()).exec(["ruff"]))
        assert result.exit_code == 0
        assert len(backend.calls) == 1

    def test_a_backend_that_declares_the_level_still_refuses_for_itself(self) -> None:
        backend = _Backend(
            raises=SandboxUnavailableError("gone", required=BOUNDED, available=())
        )
        with pytest.raises(SandboxUnavailableError, match="gone"):
            _run(ManagedWorkspace(backend, _BoundedTool()).exec(["ruff"]))
        assert len(backend.calls) == 1
