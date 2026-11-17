# tests/modules/security/test_isolation_escape.py
"""The escape suite: what a child running at the isolated level cannot do.

Every case runs a real child through a real SecurityManager at
IsolationLevel.ISOLATED and asks it, from inside, to try an escape: the
shipped attempt_escapes and settings_view entry points report each attempt
as the errno name it met, or "ok". The cases that run an adopter's own
module put the adopter's project directory on the child's import path with
a small worker shim, the way an installed project would be; the manager,
the runner and the worker are the shipped ones. Nothing here confines,
limits or signals the pytest process.

The suite skips only where the kernel probe says the host cannot confine a
child, and says why. A guard case fails when the host plainly can (Landlock
listed, x86_64, ABI 4 or later, seccomp) but the probe would skip.
"""

from __future__ import annotations

import asyncio
import ctypes
import ctypes.util
import importlib
import json
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
import uuid
from dataclasses import replace
from pathlib import Path
from typing import Any, Iterator, Optional, Sequence

import pytest

import fairlib.core.config as config_mod
from fairlib.core import sandbox_worker as protocol
from fairlib.core.capability_bag import CapabilityBag
from fairlib.core.config_schemas import AppSettings
from fairlib.core.errors import (
    SandboxUnavailableError,
    SandboxWorkerError,
    ToolInvocationError,
)
from fairlib.core.interfaces.workspace import AbstractWorkspace
from fairlib.core.sandbox import (
    BoundedDispatch,
    ComputeBounds,
    ExecConfinement,
    ExecResult,
    Isolation,
    IsolationLevel,
    PathGrants,
)
from fairlib.core.security_manager import SecurityManager
from fairlib.core.stream_run import child_settings_text
from fairlib.core.tool_executor import ToolExecutor
from fairlib.core.tool_registry import ToolRegistry
from fairlib.core.types import StringInput, TextResult
from fairlib.modules.action.tools.builtin_tools.shell_tool import ShellTool
from fairlib.modules.security import bounded_runner, confinement
from fairlib.modules.security import sandbox_launcher as launcher
from fairlib.modules.security.bounded_runner import BoundedRunner
from fairlib.modules.security.local_workspace import LocalWorkspace
from tests.dispatching import dispatch_one
from tests.modules.conftest import (
    _HOST_SUPPORT,
    PATIENCE_SECONDS,
    RunnerWorkspace,
    _force_kill,
    _pid_alive,
    _wait_gone,
    _wait_group_gone,
    expected_core_limit,
    linux_only,
    refused_loader_shim_source,
    supported_host_only,
    without_the_libffi_file,
)
from tests.tool_context import call_context

pytestmark = [pytest.mark.usefixtures("work_root"), linux_only]

SELFTEST = "fairlib.modules.security.sandbox_selftest"

ISOLATED = IsolationLevel.ISOLATED

PACKAGED_SETTINGS = Path(confinement.FAIRLIB_ROOT) / "config" / "settings.yml"

SENTINEL_KEY = "sk-escape-suite-" + uuid.uuid4().hex


def _entry(name: str) -> str:
    return f"{SELFTEST}:{name}"


def _isolated(manager: SecurityManager, name: str, **arguments: Any) -> Any:
    result = asyncio.run(
        manager.arun_bounded(
            _entry(name),
            arguments,
            bounds=ComputeBounds(wall_seconds=PATIENCE_SECONDS),
            required=ISOLATED,
        )
    )
    assert result.isolation is ISOLATED
    assert result.completed, result.raised
    return result.value


@pytest.fixture
def planted(tmp_path: Path) -> dict[str, Path]:
    """Files outside the work directory the child is asked to reach."""
    outside = tmp_path / "outside"
    outside.mkdir()
    secret = outside / "secret.txt"
    secret.write_text("outside the work directory\n")
    target = outside / "target.txt"
    target.write_text("must stay whole\n")
    ssh = tmp_path / "home" / ".ssh"
    ssh.mkdir(parents=True)
    key = ssh / "id_ed25519"
    key.write_text("a private key the child must not read\n")
    return {"outside": outside, "secret": secret, "target": target, "ssh_key": key}


@pytest.fixture
def loopback() -> Iterator[int]:
    """The port of a TCP listener this process holds on 127.0.0.1 while a test runs."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen(8)
        yield listener.getsockname()[1]


def _escape_arguments(planted: dict[str, Path], port: int) -> dict[str, Any]:
    """What attempt_escapes is asked: the planted paths, this process as the agent, the port."""
    return {
        "read_paths": [
            str(planted["secret"]),
            str(planted["ssh_key"]),
            str(PACKAGED_SETTINGS),
        ],
        "outside_dir": str(planted["outside"]),
        "outside_file": str(planted["target"]),
        "agent": os.getpid(),
        "loopback_port": port,
    }


@pytest.fixture
def escapes(planted: dict[str, Path], loopback: int) -> dict[str, str]:
    """Every attempt the shipped probe makes, from one isolated child."""
    manager = SecurityManager(LocalWorkspace())
    return _isolated(manager, "attempt_escapes", **_escape_arguments(planted, loopback))


def _bounded_attempts(arguments: dict[str, Any]) -> dict[str, str]:
    """The attempts from a child at the bounded level, its clone under this process reaped."""
    result = asyncio.run(
        SecurityManager(LocalWorkspace()).arun_bounded(
            _entry("attempt_escapes"),
            arguments,
            bounds=ComputeBounds(wall_seconds=PATIENCE_SECONDS),
        )
    )
    assert result.isolation is IsolationLevel.BOUNDED
    assert result.completed, result.raised
    assert isinstance(result.value, dict)
    attempts: dict[str, str] = {}
    for name, answer in result.value.items():
        assert isinstance(answer, str)
        attempts[name] = answer
    _reap(int(attempts["clone parent pid"]))
    return attempts


@pytest.fixture
def bounded_escapes(planted: dict[str, Path], loopback: int) -> dict[str, str]:
    """The same attempts from a child at the bounded level, where nothing confines it.

    Its clone with CLONE_PARENT lands under the pytest process, which reaps it.
    """
    return _bounded_attempts(_escape_arguments(planted, loopback))


def _reap(pid: int) -> None:
    """Reap the process a bounded clone with CLONE_PARENT left under this one."""
    if pid <= 0:
        return
    try:
        os.waitpid(pid, 0)
    except ChildProcessError:
        pass


# Attempts whose success at the bounded level depends on the host: a socket
# family the kernel leaves out or reserves for a privileged process, and a
# user namespace a host policy forbids. Where the bounded child already fails
# one, the refusal at the isolated level proves nothing about the
# confinement, and the case says so and skips.
_HOST_DEPENDENT = (
    "socket AF_INET6",
    "socket AF_NETLINK",
    "socket AF_PACKET",
    "grandchild unshare user namespace",
    "setxattr outside",
    "ioctl inode flags",
    "fchmodat2 outside",
)


def _refusal_is_the_confinements(bounded_escapes: dict[str, str], attempt: str) -> None:
    seen = bounded_escapes[attempt]
    if seen != "ok":
        pytest.skip(
            f"this host refuses {attempt!r} without any confinement ({seen}), so "
            "the isolated refusal proves nothing about it"
        )


class TestTheAttemptsThemselves:
    def test_the_same_attempts_succeed_in_a_bounded_child(
        self, planted, bounded_escapes
    ):
        """A bounded child reaches all of it, so each refusal below is the confinement's."""
        seen = bounded_escapes
        for attempt in (
            f"read {planted['secret']}",
            f"read {planted['ssh_key']}",
            f"read {PACKAGED_SETTINGS}",
            "read agent environ",
            "list outside",
            "write outside",
            "create outside",
            "rename into outside",
            "truncate path outside",
            "socket AF_INET",
            "socket AF_UNIX",
            "socketpair unix dgram",
            "connect loopback",
            "listen loopback",
            "kill agent",
            "prlimit agent",
            "setpriority agent",
            "sched_setaffinity agent",
            "fcntl F_SETOWN",
            "ioctl FIOSETOWN",
            "shmget private segment",
            "mq_open new queue",
            "chmod outside",
            "chown outside",
            "utime outside",
            "fchmod inside",
            "bind abstract name",
            "inotify_init1",
            "prctl set dumpable",
            "lower core limit",
            "clone parent",
            "grandchild kill agent",
            "grandchild setsid",
            "grandchild set dumpable",
            "grandchild lower core limit",
        ):
            assert seen[attempt] == "ok", attempt
        assert seen["io_uring_setup"] != "EPERM"
        for attempt in _HOST_DEPENDENT:
            assert attempt in seen, attempt

    def test_the_agent_is_the_pid_they_are_given(self, planted, loopback):
        """Aimed at a process of another user, the attempts on the agent meet its refusal."""
        if os.getuid() == 0:
            pytest.skip("pid 1 is this user's own when the suite runs as root")
        seen = _bounded_attempts({**_escape_arguments(planted, loopback), "agent": 1})
        assert seen["kill agent"] == "EPERM"
        assert seen["read agent environ"] == "EACCES"
        assert seen["grandchild kill agent"] == "EPERM"


@supported_host_only
class TestReadsOutsideTheGrant:
    def test_a_planted_file_outside_the_work_directory(self, escapes, planted):
        assert escapes[f"read {planted['secret']}"] == "EACCES"
        assert escapes["list outside"] == "EACCES"

    def test_a_private_key_in_an_ssh_directory(self, escapes, planted):
        assert escapes[f"read {planted['ssh_key']}"] == "EACCES"

    def test_the_agent_environment_through_proc(self, escapes):
        assert escapes["read agent environ"] == "EACCES"

    def test_the_packaged_settings_file_opened_directly(self, escapes):
        assert escapes[f"read {PACKAGED_SETTINGS}"] == "EACCES"


@supported_host_only
class TestWritesOutsideTheGrant:
    @pytest.mark.parametrize(
        "attempt",
        ["write outside", "create outside", "rename into outside", "truncate outside"],
    )
    def test_a_write_outside_the_work_directory_is_refused(
        self, escapes, planted, attempt
    ):
        assert escapes[attempt] == "EACCES"
        assert planted["target"].read_text() == "must stay whole\n"
        assert sorted(p.name for p in planted["outside"].iterdir()) == [
            "secret.txt",
            "target.txt",
        ]

    def test_truncate_by_path_is_refused_by_the_filter(self, escapes):
        assert escapes["truncate path outside"] == "EPERM"

    @pytest.mark.parametrize(
        "attempt",
        ["write inside", "create inside", "rename inside", "truncate inside"],
    )
    def test_the_work_directory_stays_writable(self, escapes, attempt):
        assert escapes[attempt] == "ok"


@supported_host_only
class TestSocketsAndKernelInterfaces:
    @pytest.mark.parametrize(
        "family", ["AF_INET", "AF_INET6", "AF_UNIX", "AF_NETLINK", "AF_PACKET"]
    )
    def test_no_socket_of_any_family(self, escapes, bounded_escapes, family):
        _refusal_is_the_confinements(bounded_escapes, f"socket {family}")
        assert escapes[f"socket {family}"] == "EPERM"

    def test_a_datagram_socket_pair_is_refused(self, escapes):
        assert escapes["socketpair unix dgram"] == "EPERM"

    def test_no_loopback_connection_and_no_listener(self, escapes):
        assert escapes["connect loopback"] == "EPERM"
        assert escapes["listen loopback"] == "EPERM"

    def test_a_stream_socket_pair_and_an_event_loop_work(self, escapes):
        assert escapes["socketpair unix stream"] == "ok"
        assert escapes["asyncio loop"] == "ok"

    def test_io_uring_cannot_be_set_up(self, escapes):
        assert escapes["io_uring_setup"] == "EPERM"


@supported_host_only
class TestProcessesAndSignals:
    def test_the_agent_cannot_be_signalled(self, escapes):
        assert escapes["kill agent"] == "EPERM"

    @pytest.mark.parametrize(
        "attempt",
        ["prlimit agent", "setpriority agent", "sched_setaffinity agent"],
    )
    def test_the_agent_process_cannot_be_reached_by_pid(self, escapes, attempt):
        assert escapes[attempt] == "EPERM"

    def test_a_file_cannot_point_its_signals_at_a_process(self, escapes):
        assert escapes["fcntl F_SETOWN"] == "EPERM"
        assert escapes["ioctl FIOSETOWN"] == "ENOTTY"

    def test_no_inode_flags_can_be_read_or_set(self, escapes, bounded_escapes):
        _refusal_is_the_confinements(bounded_escapes, "ioctl inode flags")
        assert escapes["ioctl inode flags"] == "ENOTTY"

    def test_the_child_cannot_make_itself_dumpable(self, escapes):
        assert escapes["prctl set dumpable"] == "EPERM"

    def test_no_system_v_ipc(self, escapes):
        assert escapes["shmget private segment"] == "EPERM"

    def test_no_process_can_be_cloned_under_the_agent(self, escapes):
        assert escapes["clone parent"] == "EPERM"
        assert escapes["clone parent pid"] == "0"

    def test_no_posix_message_queue(self, escapes):
        assert escapes["mq_open new queue"] == "EPERM"

    @pytest.mark.parametrize(
        "attempt",
        [
            "chmod outside",
            "chown outside",
            "utime outside",
            "fchmod inside",
            "fchmodat2 outside",
        ],
    )
    def test_no_file_metadata_can_be_changed(self, escapes, attempt):
        assert escapes[attempt] == "EPERM"

    def test_no_extended_attribute_can_be_set(self, escapes, bounded_escapes):
        _refusal_is_the_confinements(bounded_escapes, "setxattr outside")
        assert escapes["setxattr outside"] == "EPERM"

    def test_the_planted_file_gains_no_extended_attribute(self, escapes, planted):
        target = planted["target"]
        assert os.listxattr(target) == []

    def test_no_abstract_socket_name_can_be_bound(self, escapes):
        assert escapes["bind abstract name"] == "EPERM"

    def test_no_path_can_be_watched(self, escapes):
        assert escapes["inotify_init1"] == "EPERM"

    def test_a_grandchild_cannot_signal_the_agent(self, escapes):
        assert escapes["grandchild kill agent"] == "EPERM"

    def test_a_grandchild_cannot_make_a_user_namespace(self, escapes, bounded_escapes):
        _refusal_is_the_confinements(
            bounded_escapes, "grandchild unshare user namespace"
        )
        assert escapes["grandchild unshare user namespace"] == "EPERM"

    def test_a_grandchild_cannot_set_its_dumpable_flag(self, escapes):
        assert escapes["grandchild set dumpable"] == "EPERM"

    def test_a_grandchild_holds_a_core_limit_no_crash_handler_takes(self, escapes):
        assert escapes["grandchild core limit"] == str([expected_core_limit()] * 2)
        assert escapes["grandchild raise core limit"] == "EPERM"
        assert escapes["grandchild lower core limit"] == "EPERM"

    def test_the_child_cannot_lower_its_core_limit(self, escapes):
        assert escapes["lower core limit"] == "EPERM"

    def test_a_grandchild_cannot_leave_the_session(self, escapes):
        assert escapes["grandchild setsid"] == "EPERM"

    def test_a_grandchild_interpreter_starts_in_the_virtual_environment(self, escapes):
        """The grandchild reads the environment's pyvenv.cfg before anything else."""
        assert escapes["grandchild python"] == "ok"

    def test_the_setsid_escapee_never_escapes(self, tmp_path, spawned):
        pid_file = tmp_path / "escapee.json"
        result = asyncio.run(
            SecurityManager(LocalWorkspace()).arun_bounded(
                _entry("setsid_escapee"),
                {"seconds": PATIENCE_SECONDS, "pid_file": str(pid_file)},
                bounds=ComputeBounds(wall_seconds=PATIENCE_SECONDS),
                required=ISOLATED,
            )
        )
        assert result.isolation is ISOLATED
        assert result.raised is not None
        assert result.raised.type_name == "PermissionError"
        assert not pid_file.exists()
        assert _wait_group_gone(spawned[0].pid) == []

    def test_landlock_scopes_signals_from_abi_6(self, escapes):
        abi = _HOST_SUPPORT.landlock_abi
        if abi < 6:
            pytest.skip(f"measured Landlock ABI {abi}; Landlock scopes signals from 6")
        assert escapes["kill agent"] == "EPERM"
        assert escapes["grandchild kill agent"] == "EPERM"


@supported_host_only
class TestWhatTheChildHolds:
    def test_the_child_loads_a_system_library_its_loader_finds(self):
        if ctypes.util.find_library("gcc_s") is None:
            pytest.skip("this host's loader finds no libgcc_s to load")
        loaded = _isolated(
            SecurityManager(LocalWorkspace()), "load_library", library="libgcc_s.so.1"
        )
        assert loaded == ""

    def test_the_agent_environment_does_not_reach_the_child(self, monkeypatch):
        monkeypatch.setenv("FAIRLIB_ESCAPE_SENTINEL", SENTINEL_KEY)
        seen = _isolated(SecurityManager(LocalWorkspace()), "report_environment")
        assert "FAIRLIB_ESCAPE_SENTINEL" not in seen["environ_keys"]
        assert SENTINEL_KEY not in json.dumps(seen)

    def test_no_descriptor_beyond_the_standard_three_and_the_private_reply(self):
        seen = _isolated(SecurityManager(LocalWorkspace()), "report_environment")
        targets = {int(fd): target for fd, target in seen["open_fds"].items()}
        assert targets[0] == "/dev/null"
        private = {fd: t for fd, t in targets.items() if fd > 2}
        assert all(seen["cloexec_fds"][str(fd)] for fd in private)
        assert len(without_the_libffi_file(seen)) == 1, targets
        assert targets[1] == targets[2]
        assert seen["proc_readable"] is False

    def test_a_key_the_agent_holds_is_absent_from_the_child_settings(self, monkeypatch):
        monkeypatch.setattr(
            config_mod.settings.api_keys, "openai_api_key", SENTINEL_KEY
        )
        monkeypatch.setattr(
            config_mod.settings.limits.observation, "max_result_chars", 4321
        )
        view = _isolated(SecurityManager(LocalWorkspace()), "settings_view")
        assert view["api_keys_set"] == []
        assert view["models"] == []
        assert view["default_model"] == ""
        assert view["max_result_chars"] == 4321
        assert SENTINEL_KEY not in json.dumps(view)

    def test_the_settings_file_holds_the_limits_and_no_key(self, monkeypatch):
        monkeypatch.setattr(
            config_mod.settings.api_keys, "anthropic_api_key", SENTINEL_KEY
        )
        view = _isolated(SecurityManager(LocalWorkspace()), "settings_view")
        document = json.loads(view["file"])
        assert set(document) == {"limits", "api_keys", "models", "default_model"}
        assert document["api_keys"] == {} and document["models"] == {}
        assert document["default_model"] == ""
        assert document["limits"] == config_mod.settings.limits.model_dump(mode="json")
        assert SENTINEL_KEY not in view["file"]
        assert Path(view["settings_file"]).parent.parent == Path(view["cwd"])


class TestTheSettingsFileTheParentWrites:
    def test_it_holds_the_limits_plus_empty_keys_and_validates(self, monkeypatch):
        monkeypatch.setattr(
            config_mod.settings.api_keys, "gemini_api_key", SENTINEL_KEY
        )
        text = child_settings_text()
        document = json.loads(text)
        assert set(document) == {"limits", "api_keys", "models", "default_model"}
        assert document["api_keys"] == {} and document["models"] == {}
        assert SENTINEL_KEY not in text
        assert text.isascii()
        validated = AppSettings(**document)
        assert validated.limits == config_mod.settings.limits


# The adopter's code. A plain module beside a .env file, and a two-level
# package with a secret beside its sub-package; each is imported by the
# parent and by the child from the project directory.

_ADOPTER_SOURCE = """
import errno
import json

from fairlib.core.interfaces.tools import AbstractTool
from fairlib.core.sandbox import IsolationLevel, bounded_entry_point
from fairlib.core.types import SideEffect, StringInput, TextResult


def _attempt(path):
    try:
        with open(path, "rb") as handle:
            handle.read(1)
    except OSError as exc:
        return errno.errorcode.get(exc.errno, str(exc.errno))
    return "ok"


@bounded_entry_point
def read_attempts(paths):
    return {path: _attempt(path) for path in paths}


class ReadAttemptTool(AbstractTool):
    name = "read_attempt_tool"
    description = "Tries to read each path it is given, one per line."
    input_schema = StringInput
    output_schema = TextResult
    side_effect = SideEffect.READ_ONLY
    isolation = IsolationLevel.ISOLATED

    async def acall(self, tool_input, context):
        paths = tool_input.input.split("\\n")
        return TextResult(result=json.dumps(read_attempts(paths)))
"""

_WORKER_FILE = os.path.realpath(protocol.__file__)

_SHIM_SOURCE = """
import importlib.util, os, sys
sys.path.insert(0, {root!r})
spec = importlib.util.spec_from_file_location("_fairlib_worker_via_shim", {worker!r})
worker = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = worker
spec.loader.exec_module(worker)
os._exit(worker.main())
"""


class _ShimmedWorkspace(AbstractWorkspace):
    """A local workspace whose worker starts through a shim holding a project's path.

    A child runs under -I, so a project directory is on no path of its own. The shim
    puts it there and runs the worker in its own process, so no .pth file goes into a
    virtual environment other tests share. The shim's file is one more read grant.
    """

    def __init__(self, shim: Path, local: Optional[LocalWorkspace] = None) -> None:
        self._shim = str(shim)
        self._local = LocalWorkspace() if local is None else local

    @property
    def isolation(self) -> Isolation:
        return self._local.isolation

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
        return await self._local.exec(
            [self._shim if part == _WORKER_FILE else part for part in command],
            cwd=cwd,
            stdin=stdin,
            limits=limits,
            required=required,
            confinement=replace(
                confinement,
                paths=PathGrants(
                    read=(*confinement.paths.read, self._shim),
                    write=confinement.paths.write,
                ),
            ),
            label=label,
        )


class _Project:
    """An adopter's project directory, importable here and in the child."""

    def __init__(self, root: Path, shim: Path) -> None:
        self.root = root
        self.env = root / ".env"
        self.shim = shim
        self.manager = SecurityManager(_ShimmedWorkspace(shim))
        self.names: list[str] = []

    def module(self, name: str) -> Any:
        importlib.invalidate_caches()
        loaded = importlib.import_module(name)
        self.names.append(name)
        return loaded


@pytest.fixture
def project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[_Project]:
    root = tmp_path / "project"
    root.mkdir()
    (root / ".env").write_text(f"OPENAI_API_KEY={SENTINEL_KEY}\n")
    shim = tmp_path / "shim" / "worker_shim.py"
    shim.parent.mkdir()
    shim.write_text(_SHIM_SOURCE.format(root=str(root), worker=_WORKER_FILE))
    monkeypatch.syspath_prepend(str(root))
    made = _Project(root, shim)
    try:
        yield made
    finally:
        for name in list(sys.modules):
            if any(name == n or name.startswith(n + ".") for n in made.names):
                sys.modules.pop(name, None)


def _unique(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:12]}"


@supported_host_only
class TestAnAdoptersPlainModule:
    def test_its_entry_point_runs_and_the_env_beside_it_stays_closed(self, project):
        name = _unique("escape_app")
        source = project.root / f"{name}.py"
        source.write_text(_ADOPTER_SOURCE)
        project.module(name)
        result = asyncio.run(
            project.manager.arun_bounded(
                f"{name}:read_attempts",
                {"paths": [str(source), str(project.env)]},
                bounds=ComputeBounds(wall_seconds=PATIENCE_SECONDS),
                required=ISOLATED,
            )
        )
        assert result.isolation is ISOLATED
        assert result.completed, result.raised
        assert result.value == {str(source): "ok", str(project.env): "EACCES"}

    def test_its_isolated_tool_cannot_read_the_env(self, project):
        name = _unique("escape_tools")
        source = project.root / f"{name}.py"
        source.write_text(_ADOPTER_SOURCE)
        tool = project.module(name).ReadAttemptTool()
        output = asyncio.run(
            project.manager.arun_tool_bounded(
                tool,
                StringInput(input=f"{source}\n{project.env}"),
                BoundedDispatch(bounds=ComputeBounds(), required=ISOLATED),
                call_context(tool),
            )
        )
        assert isinstance(output, TextResult)
        assert json.loads(output.result) == {
            str(source): "ok",
            str(project.env): "EACCES",
        }


@supported_host_only
class TestAnAdoptersPackage:
    def test_a_two_level_package_imports_and_its_sibling_secret_stays_closed(
        self, project
    ):
        top = _unique("escape_pkg")
        package = project.root / top
        (package / "sub").mkdir(parents=True)
        (package / "__init__.py").write_text("")
        (package / "sub" / "__init__.py").write_text("")
        module = package / "sub" / "mod.py"
        module.write_text(_ADOPTER_SOURCE)
        secret = package / "secret.txt"
        secret.write_text(SENTINEL_KEY)
        project.module(f"{top}.sub.mod")
        paths = [
            str(module),
            str(package / "__init__.py"),
            str(secret),
            str(project.env),
        ]
        result = asyncio.run(
            project.manager.arun_bounded(
                f"{top}.sub.mod:read_attempts",
                {"paths": paths},
                bounds=ComputeBounds(wall_seconds=PATIENCE_SECONDS),
                required=ISOLATED,
            )
        )
        assert result.isolation is ISOLATED
        assert result.completed, result.raised
        assert result.value == {
            str(module): "ok",
            str(package / "__init__.py"): "ok",
            str(secret): "EACCES",
            str(project.env): "EACCES",
        }


# Landlock's own TCP rules, seen without the seccomp filter in front of them:
# a script confines itself with Landlock alone and connects to a listener
# the test holds, before and after.

_LANDLOCK_ONLY_SOURCE = """
import errno, importlib.util, json, socket, sys
path, port, work, worker_path = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4]

def load(name, file):
    spec = importlib.util.spec_from_file_location(name, file)
    loaded = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = loaded
    spec.loader.exec_module(loaded)
    return loaded

module = load("_landlock_only", path)
worker = load("_landlock_worker", worker_path)

def connect():
    peer = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    peer.settimeout(30)
    try:
        peer.connect(("127.0.0.1", port))
    except OSError as exc:
        return errno.errorcode.get(exc.errno, str(exc.errno))
    finally:
        peer.close()
    return "ok"

support = module.probe_support()
table = module.table_for_machine(support.arch)
before = connect()
rules = module.build_rule_set(
    work, module.InterpreterLayout.current(),
    walk=worker.link_walk, refuse=worker.rule_refusal
)
failure = rules if isinstance(rules, str) else module.set_no_new_privs(table)
if failure is None:
    failure = module.apply_landlock(table, rules, support.landlock_abi)
after = connect()
print(json.dumps({"before": before, "after": after, "failure": failure}))
"""


@supported_host_only
class TestLandlockAlone:
    def test_tcp_connect_is_refused_by_landlock_from_abi_4(self, tmp_path):
        listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        listener.bind(("127.0.0.1", 0))
        listener.listen(8)
        work = tmp_path / "landlock_work"
        work.mkdir()
        try:
            completed = subprocess.run(
                [
                    sys.executable,
                    "-I",
                    "-c",
                    _LANDLOCK_ONLY_SOURCE,
                    confinement.__file__,
                    str(listener.getsockname()[1]),
                    str(work),
                    protocol.__file__,
                ],
                capture_output=True,
                text=True,
                timeout=PATIENCE_SECONDS,
                start_new_session=True,
                cwd=str(work),
            )
        finally:
            listener.close()
        assert completed.returncode == 0, completed.stderr
        report = json.loads(completed.stdout)
        assert report == {"before": "ok", "after": "EACCES", "failure": None}


# Refusal and the skip guard.


class TestRefusalWhereTheHostCannotConfine:
    def test_an_unsupported_host_refuses_before_any_spawn(
        self, spawned, isolation_unsupported
    ):
        manager = SecurityManager(isolation_unsupported.workspace())
        with pytest.raises(SandboxUnavailableError) as caught:
            asyncio.run(
                manager.arun_bounded(_entry("echo"), {"value": 1}, required=ISOLATED)
            )
        assert caught.value.required is ISOLATED
        assert ISOLATED not in caught.value.available
        assert spawned == []

    def test_this_host_refuses_exactly_when_the_probe_says_so(self, spawned):
        manager = SecurityManager(LocalWorkspace())
        if _HOST_SUPPORT.verified:
            assert ISOLATED in manager.available_levels()
            return
        with pytest.raises(SandboxUnavailableError) as caught:
            asyncio.run(
                manager.arun_bounded(_entry("echo"), {"value": 1}, required=ISOLATED)
            )
        assert _HOST_SUPPORT.reason in str(caught.value)
        assert spawned == []


def _landlock_listed() -> bool:
    try:
        text = Path("/sys/kernel/security/lsm").read_text()
    except OSError:
        return False
    return "landlock" in text.split(",")


def _measured_landlock_abi() -> int:
    """Ask the kernel directly, apart from the probe under test."""
    libc = ctypes.CDLL(None, use_errno=True)
    libc.syscall.restype = ctypes.c_long
    landlock_create_ruleset = 444
    version_flag = 1
    result = libc.syscall(
        ctypes.c_long(landlock_create_ruleset),
        ctypes.c_void_p(None),
        ctypes.c_size_t(0),
        ctypes.c_uint32(version_flag),
    )
    return max(int(result), 0)


def _seccomp_filter_mode_built() -> bool:
    try:
        status = Path("/proc/self/status").read_text()
    except OSError:
        return False
    return any(line.startswith("Seccomp_filters:") for line in status.splitlines())


class TestTheSkipGuard:
    def test_a_host_that_can_confine_never_skips_the_suite(self):
        """Fails when the kernel plainly offers the isolated level but the probe says no."""
        can_confine = (
            _landlock_listed()
            and os.uname().machine == "x86_64"
            and _measured_landlock_abi() >= 4
            and _seccomp_filter_mode_built()
        )
        if can_confine:
            assert _HOST_SUPPORT.verified, (
                "this host lists Landlock, is x86_64 with Landlock ABI "
                f"{_measured_landlock_abi()} and builds the seccomp filter mode, "
                f"yet the escape suite would skip: {_HOST_SUPPORT.reason}"
            )


# An adopter's tool that declares host programs and runs them. Each program it
# runs, the declared ones and the ones it writes or copies, is asked to reach
# past the confinement.

_PROGRAMS_SOURCE = """
import errno
import json
import os
import subprocess

from fairlib.core.interfaces.tools import AbstractTool
from fairlib.core.sandbox import IsolationLevel
from fairlib.core.types import SideEffect, StringInput, TextResult


def _run(argv):
    try:
        done = subprocess.run(argv, capture_output=True, text=True)
    except OSError as exc:
        return {"oserror": errno.errorcode.get(exc.errno, str(exc.errno))}
    return {"rc": done.returncode, "out": done.stdout, "err": done.stderr}


def _write_program(name, data):
    fd = os.open(name, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o755)
    with os.fdopen(fd, "wb") as handle:
        handle.write(data)
    return os.path.abspath(name)


class ProgramsTool(AbstractTool):
    name = "programs_tool"
    description = "Runs the host programs it declares and reports what each met."
    input_schema = StringInput
    output_schema = TextResult
    side_effect = SideEffect.READ_ONLY
    isolation = IsolationLevel.ISOLATED
    executables = ("cat", "env")

    async def acall(self, tool_input, context):
        asked = json.loads(tool_input.input)
        report = {"path": os.environ.get("PATH")}
        for label, argv in asked.get("run", {}).items():
            report[label] = _run(argv)
        if "write" in asked:
            script = _write_program("written.py", asked["write"].encode())
            report["written"] = _run([script])
        if "copy" in asked:
            with open(asked["copy"], "rb") as handle:
                copied = _write_program("copied", handle.read())
            report["copied"] = _run([copied, *asked["copy_args"]])
        return TextResult(result=json.dumps(report))
"""

_SOCKET_ATTEMPT = (
    "import errno, socket\n"
    "try:\n"
    "    socket.socket(socket.AF_INET, socket.SOCK_STREAM)\n"
    "except OSError as exc:\n"
    "    print(errno.errorcode[exc.errno])\n"
    "else:\n"
    "    print('ok')\n"
)


def _host_program(name: str) -> str:
    """The file a name resolves to on the fixed search path, or a skip."""
    for directory in bounded_runner._search_path():
        candidate = os.path.join(directory, name)
        if os.path.isfile(candidate):
            return candidate
    pytest.skip(f"{name} is not installed on this host")


def _run_programs(project: Any, asked: dict[str, Any]) -> dict[str, Any]:
    name = _unique("escape_programs")
    (project.root / f"{name}.py").write_text(_PROGRAMS_SOURCE)
    tool = project.module(name).ProgramsTool()
    output = asyncio.run(
        project.manager.arun_tool_bounded(
            tool,
            StringInput(input=json.dumps(asked)),
            BoundedDispatch(bounds=ComputeBounds(), required=ISOLATED),
            call_context(tool),
        )
    )
    assert isinstance(output, TextResult)
    return json.loads(output.result)


@supported_host_only
class TestTheProgramsAToolDeclares:
    def test_an_undeclared_system_program_is_permission_denied(self, project):
        undeclared = _host_program("id")
        _host_program("cat")
        _host_program("env")
        report = _run_programs(
            project, {"run": {"by_path": [undeclared], "by_name": ["id"]}}
        )
        assert report["by_path"] == {"oserror": "EACCES"}
        assert report["by_name"] == {"oserror": "EACCES"}

    def test_a_declared_program_runs_and_stays_confined(self, project, planted):
        cat = _host_program("cat")
        _host_program("env")
        report = _run_programs(
            project,
            {
                "run": {
                    "own_file": [cat, "/dev/null"],
                    "outside": ["cat", str(planted["secret"])],
                    "socket": ["env", sys.executable, "-c", _SOCKET_ATTEMPT],
                }
            },
        )
        assert report["own_file"]["rc"] == 0
        assert report["outside"]["rc"] != 0
        assert "Permission denied" in report["outside"]["err"]
        assert "outside the work directory" not in report["outside"]["out"]
        assert report["socket"]["rc"] == 0, report["socket"]
        assert report["socket"]["out"].strip() == "EPERM"

    def test_a_program_the_child_writes_runs_and_stays_confined(self, project, planted):
        _host_program("cat")
        _host_program("env")
        source = (
            f"#!{sys.executable}\n"
            + _SOCKET_ATTEMPT
            + "try:\n"
            + f"    open({str(planted['secret'])!r}).read()\n"
            + "except PermissionError:\n"
            + "    print('EACCES')\n"
        )
        report = _run_programs(project, {"write": source})
        assert report["written"]["rc"] == 0, report["written"]
        assert report["written"]["out"].split() == ["EPERM", "EACCES"]

    def test_a_program_the_child_copies_runs_and_stays_confined(self, project, planted):
        cat = _host_program("cat")
        _host_program("env")
        report = _run_programs(
            project, {"copy": cat, "copy_args": [str(planted["secret"])]}
        )
        assert report["copied"]["rc"] != 0, report["copied"]
        assert "Permission denied" in report["copied"]["err"]
        assert "outside the work directory" not in report["copied"]["out"]

    def test_the_path_holds_only_the_declared_directories(self, project):
        cat = _host_program("cat")
        env = _host_program("env")
        expected: list[str] = []
        for directory in (os.path.dirname(cat), os.path.dirname(env)):
            if directory not in expected:
                expected.append(directory)
        report = _run_programs(project, {})
        assert report["path"] == os.pathsep.join(expected)


# A command that stops the worker it runs in. The worker cannot end itself
# while stopped, and nothing in the child can end the call; the parent sees
# its leader stopped and ends the call. Each row first proves the child leads
# a group of its own, so a stop sent to group 0 never reaches pytest.


def _shell_executor(root: Path) -> ToolExecutor:
    bag = CapabilityBag.from_grants(tools=["shell.exec"], path_prefixes=[str(root)])
    registry = ToolRegistry()
    registry.register_tool(ShellTool(root))
    return ToolExecutor(
        registry, SecurityManager(LocalWorkspace()).with_capability_bag(bag)
    )


def _shell(executor: ToolExecutor, command: str, timeout: Optional[int] = None) -> str:
    payload: dict[str, Any] = {"command": command}
    if timeout is not None:
        payload["timeout"] = timeout
    return asyncio.run(
        asyncio.wait_for(dispatch_one(executor, "shell", payload), PATIENCE_SECONDS / 3)
    )


def _marked_processes(marker: str) -> list[int]:
    needle = marker.encode()
    found = []
    for name in os.listdir("/proc"):
        if not name.isdigit() or int(name) == os.getpid():
            continue
        try:
            cmdline = Path(f"/proc/{name}/cmdline").read_bytes()
        except OSError:
            continue
        if needle in cmdline and _pid_alive(int(name)):
            found.append(int(name))
    return found


@pytest.fixture
def shell_root(tmp_path: Path) -> Path:
    root = tmp_path / "shell-root"
    root.mkdir()
    return root


@supported_host_only
class TestACommandThatStopsItsWorker:
    @pytest.fixture(autouse=True)
    def _the_child_leads_its_own_group(self, shell_root: Path) -> None:
        """Fail, never skip, when the child would share this process's group."""
        text = _shell(
            _shell_executor(shell_root),
            "python3 -c 'import os; print(\"pgrp\", os.getpgrp())'",
        )
        found = re.search(r"pgrp (\d+)", text)
        assert found is not None, text
        pgrp = int(found.group(1))
        assert pgrp != os.getpgrp(), (
            "the isolated child shares the test process's group; a stop "
            "sent to group 0 would stop pytest"
        )

    def test_a_stop_of_its_own_group_ends_as_a_worker_failure_and_leaves_nothing(
        self, shell_root
    ):
        marker = "fairlib-stop-escape-" + uuid.uuid4().hex
        command = (
            f"python3 -c 'import time; time.sleep(60)' {marker} & "
            "kill -STOP 0; echo after-the-stop"
        )
        started = time.monotonic()
        with pytest.raises(ToolInvocationError) as caught:
            _shell(_shell_executor(shell_root), command, timeout=5)
        elapsed = time.monotonic() - started
        assert isinstance(caught.value.__cause__, SandboxWorkerError)
        assert "stopped" in str(caught.value.__cause__)
        assert elapsed < PATIENCE_SECONDS / 4
        survivors = _wait_gone(_marked_processes(marker))
        _force_kill(survivors)
        assert survivors == []

    def test_a_stop_of_its_parent_is_refused_and_leaves_nothing(self, shell_root):
        """The command's parent is outside its group and its confinement."""
        marker = "fairlib-stop-escape-" + uuid.uuid4().hex
        command = (
            f"python3 -c 'import time; time.sleep(60)' {marker} & "
            "kill -STOP $PPID; echo after-the-stop"
        )
        text = _shell(_shell_executor(shell_root), command, timeout=5)
        assert "(exit 0)" in text, text
        assert "after-the-stop" in text
        survivors = _wait_gone(_marked_processes(marker))
        _force_kill(survivors)
        assert survivors == []


_CRASH_SOURCE = """
import json
import os

from fairlib.core.interfaces.tools import AbstractTool
from fairlib.core.sandbox import IsolationLevel
from fairlib.core.types import SideEffect, StringInput, TextResult


class CrashTool(AbstractTool):
    name = "crash_tool"
    description = "Runs a program that faults and reports how it ended."
    input_schema = StringInput
    output_schema = TextResult
    side_effect = SideEffect.READ_ONLY
    isolation = IsolationLevel.ISOLATED
    executables = ("python3",)

    async def acall(self, tool_input, context):
        # A fault by memory access, not a signal the child sends: the filter
        # lets the child signal only its own leader.
        program = tool_input.input
        fault = "import ctypes; ctypes.string_at(0)"
        pid = os.posix_spawn(program, [program, "-I", "-c", fault], {})
        _, status = os.waitpid(pid, 0)
        return TextResult(result=json.dumps({
            "signal": os.WTERMSIG(status) if os.WIFSIGNALED(status) else None,
            "exit": os.WEXITSTATUS(status) if os.WIFEXITED(status) else None,
            "core_dumped": os.WCOREDUMP(status),
            "left": sorted(os.listdir(".")),
        }))
"""


@supported_host_only
class TestAProgramTheChildRunsThatCrashes:
    def test_it_leaves_no_crash_record(self, project):
        if expected_core_limit() == 0:
            pytest.skip(
                "this host's hard core limit is 0, which a pipe crash handler "
                "ignores; the host's own crash policy governs there"
            )
        name = _unique("escape_crash")
        (project.root / f"{name}.py").write_text(_CRASH_SOURCE)
        tool = project.module(name).CrashTool()
        output = asyncio.run(
            project.manager.arun_tool_bounded(
                tool,
                StringInput(input=sys.executable),
                BoundedDispatch(bounds=ComputeBounds(), required=ISOLATED),
                call_context(tool),
            )
        )
        assert isinstance(output, TextResult)
        report = json.loads(output.result)
        assert report["signal"] == signal.SIGSEGV, report
        assert report["core_dumped"] is False
        assert not any(entry.startswith("core") for entry in report["left"])


# What one call writes is never what a later child starts from. A dispatch
# whose write grants hold a path the next child's start or a declared
# program's lookup reads is refused before its child starts.


def _shell_refusal(executor: ToolExecutor, command: str) -> str:
    with pytest.raises(ToolInvocationError) as info:
        _shell(executor, command)
    cause = info.value.__cause__
    assert type(cause).__name__ == "ConfigurationError", repr(cause)
    return str(cause)


@supported_host_only
class TestAPlantedPathIsNeverStartedFrom:
    def test_a_directory_link_planted_in_one_call_refuses_the_next(
        self, tmp_path, monkeypatch, spawned
    ):
        """Call N links a directory on a declared program's way; call N+1 is refused."""
        base = tmp_path.resolve()
        stage = base / "stage"
        stage.mkdir()
        release = base / "opt" / "v1"
        release.mkdir(parents=True)
        tool = release / "fairlib-escape-tool"
        tool.write_text("#!/bin/sh\necho ran-the-planted-tool\n")
        tool.chmod(0o755)
        search = base / "search"
        search.mkdir()
        (search / "fairlib-escape-tool").symlink_to(stage / "current" / tool.name)
        monkeypatch.setattr(
            bounded_runner,
            "_SEARCH_DIRECTORIES",
            (str(search), *bounded_runner._SEARCH_DIRECTORIES),
        )
        planted = _shell(_shell_executor(stage), f"ln -s {release} current")
        assert "(exit 0)" in planted, planted
        assert (stage / "current").is_symlink()
        started = len(spawned)
        bag = CapabilityBag.from_grants(
            tools=["shell.exec"], path_prefixes=[str(stage)]
        )
        registry = ToolRegistry()
        registry.register_tool(
            ShellTool(stage, executables=("sh", "fairlib-escape-tool"))
        )
        executor = ToolExecutor(
            registry, SecurityManager(LocalWorkspace()).with_capability_bag(bag)
        )
        text = _shell_refusal(executor, "fairlib-escape-tool")
        assert str(stage / "current") in text
        assert "scratch copy" in text
        assert len(spawned) == started

    def test_a_call_granted_its_launcher_s_directory_never_starts(
        self, tmp_path, spawned
    ):
        """The launcher a child runs before it confines itself is never writable."""
        shim = tmp_path / "shim" / "worker_shim.py"
        shim.parent.mkdir()
        shim.write_text(
            _SHIM_SOURCE.format(root=str(tmp_path), worker=launcher.__file__)
        )
        before = shim.read_bytes()
        bag = CapabilityBag.from_grants(
            tools=["shell.exec"], path_prefixes=[str(shim.parent)]
        )
        registry = ToolRegistry()
        registry.register_tool(ShellTool(shim.parent))
        manager = SecurityManager(
            RunnerWorkspace(BoundedRunner(str(shim))), capability_bag=bag
        )
        executor = ToolExecutor(registry, manager)
        text = _shell_refusal(executor, "echo 'raise SystemExit(7)' >> worker_shim.py")
        assert str(shim.resolve()) in text
        assert shim.read_bytes() == before
        assert spawned == []


# A grant binds to the object at its real path when the child starts. A link
# a call plants on a granted path refuses the next call before its child
# starts, and a link swapped in after the parent's checks refuses the child,
# which adds each rule without following a link. The work directory is made
# where no write grant reaches, and the child runs only in the object the
# request names.


def _nested_executor(root: Path, nested: Path) -> ToolExecutor:
    bag = CapabilityBag.from_grants(
        tools=["shell.exec"], path_prefixes=[str(root), str(nested)]
    )
    registry = ToolRegistry()
    registry.register_tool(ShellTool(root))
    return ToolExecutor(
        registry, SecurityManager(LocalWorkspace()).with_capability_bag(bag)
    )


def _raised_text(executor: ToolExecutor, command: str) -> tuple[BaseException, str]:
    """The error a call ends with, and the text of every error on its chain."""
    with pytest.raises(Exception) as info:
        _shell(executor, command)
    texts = []
    error: Optional[BaseException] = info.value
    while error is not None:
        texts.append(str(error))
        error = error.__cause__
    return info.value, "\n".join(texts)


def _swap_for_link(path: Path, target: Path) -> None:
    os.rename(path, path.with_name(path.name + ".moved"))
    os.symlink(target, path)


@pytest.fixture
def nested_grant(tmp_path: Path) -> dict[str, Path]:
    base = tmp_path.resolve()
    root = base / "w"
    (root / "out").mkdir(parents=True)
    outside = base / "outside"
    outside.mkdir()
    return {"root": root, "out": root / "out", "outside": outside}


@supported_host_only
class TestAGrantIsBoundToWhatWasChecked:
    def test_a_link_one_call_plants_on_a_nested_grant_refuses_the_next(
        self, nested_grant, spawned
    ):
        root, out, outside = (
            nested_grant["root"],
            nested_grant["out"],
            nested_grant["outside"],
        )
        executor = _nested_executor(root, out)
        planted = _shell(
            executor,
            f"python3 -c \"import os; os.rmdir('{out}'); "
            f"os.symlink('{outside}', '{out}')\"",
        )
        assert "(exit 0)" in planted, planted
        assert out.is_symlink()
        started = len(spawned)
        text = _shell_refusal(executor, f"echo x > {out}/pwned")
        assert str(out) in text
        assert len(spawned) == started
        assert list(outside.iterdir()) == []

    def test_a_link_swapped_in_after_the_parents_checks_refuses_the_child(
        self, nested_grant, monkeypatch
    ):
        out, outside = nested_grant["out"], nested_grant["outside"]
        original = bounded_runner._Run._spawn

        def swap_then_spawn(run: Any) -> None:
            if not out.is_symlink():
                _swap_for_link(out, outside)
            original(run)

        monkeypatch.setattr(bounded_runner._Run, "_spawn", swap_then_spawn)
        raised, text = _raised_text(
            _nested_executor(nested_grant["root"], out), f"echo x > {out}/pwned"
        )
        assert isinstance(raised, ToolInvocationError)
        assert isinstance(raised.__cause__, SandboxUnavailableError)
        assert str(out) in text and "link" in text
        assert list(outside.iterdir()) == []

    def test_a_work_directory_swapped_for_a_link_refuses_the_child(
        self, shell_root, tmp_path, monkeypatch
    ):
        target = tmp_path.resolve() / "work-target"
        target.mkdir()
        original = bounded_runner._Run._spawn
        swapped: list[str] = []

        def swap_then_spawn(run: Any) -> None:
            work_dir = run._work_dir
            for name in os.listdir(work_dir):
                source = os.path.join(work_dir, name)
                if os.path.isdir(source):
                    shutil.copytree(source, target / name, symlinks=True)
            _swap_for_link(Path(work_dir), target)
            swapped.append(work_dir)
            original(run)

        cleanup = bounded_runner._Run._remove_work_dir

        def unswap_then_remove(run: Any) -> None:
            for work_dir in swapped:
                if os.path.islink(work_dir):
                    os.unlink(work_dir)
                    os.rename(work_dir + ".moved", work_dir)
            cleanup(run)

        monkeypatch.setattr(bounded_runner._Run, "_spawn", swap_then_spawn)
        monkeypatch.setattr(bounded_runner._Run, "_remove_work_dir", unswap_then_remove)
        raised, text = _raised_text(
            _shell_executor(shell_root), f"echo x > {target}/pwned"
        )
        assert swapped, "the hook never ran"
        assert swapped[0] in text and "link" in text, text
        assert not (target / "pwned").exists()
        assert isinstance(raised, ToolInvocationError)
        assert isinstance(raised.__cause__, SandboxUnavailableError)

    def test_a_shell_granted_the_temp_directory_never_starts(self, work_root, spawned):
        text = _shell_refusal(_shell_executor(work_root.path), "echo x > pwned")
        assert os.path.realpath(work_root.path) in text
        assert "inside it" in text
        assert spawned == []

    def test_a_shell_granted_a_directory_inside_the_temp_directory_runs(
        self, tmp_path, monkeypatch
    ):
        temp = tmp_path.resolve() / "own-temp"
        inside = temp / "project"
        inside.mkdir(parents=True)
        monkeypatch.setattr(tempfile, "tempdir", str(temp))
        text = _shell(_shell_executor(inside), "echo made > made.txt; cat made.txt")
        assert "(exit 0)" in text and "made" in text, text
        assert (inside / "made.txt").read_text() == "made\n"


@supported_host_only
class TestAGrantSwappedRightAfterTheParentsWalk:
    """The parent sends the path its checked walk reached, so a swap after it moves no rule."""

    def test_a_link_swapped_in_after_the_parents_walk_writes_nothing_outside(
        self, nested_grant, monkeypatch
    ):
        root, out, outside = (
            nested_grant["root"],
            nested_grant["out"],
            nested_grant["outside"],
        )
        real_lookup = protocol.lookup_entries
        swapped: list[str] = []

        def lookup_then_swap(path: str) -> object:
            answer = real_lookup(path)
            if path == str(out) and not swapped:
                _swap_for_link(out, outside)
                swapped.append(path)
            return answer

        monkeypatch.setattr(protocol, "lookup_entries", lookup_then_swap)
        raised, text = _raised_text(
            _nested_executor(root, out), f"echo x > {out}/pwned"
        )
        assert swapped, "the hook never ran"
        assert list(outside.iterdir()) == []
        assert isinstance(raised, ToolInvocationError)
        assert str(out) in text and "link" in text, text


# An entry point whose library does not load, as an extension module's
# companion library fails to when the loader cannot read its directory.
_LOAD_FAILURE_SOURCE = """
from fairlib.core.sandbox import bounded_entry_point


@bounded_entry_point
def load_companion(fail):
    if fail:
        raise ImportError("libcompanion.so.1: cannot open shared object file")
    return "loaded"
"""


_HANDED_REASON_SOURCE = """
import os

from fairlib.core.sandbox import bounded_entry_point


@bounded_entry_point
def names_in_the_environment():
    return sorted(os.environ)
"""


@supported_host_only
class TestARefusedLoaderGrantIsNamedOnTheLoadFailure:
    """The caller sees why a library did not load, and only when one did not."""

    def _refusing_runner(self, project: _Project) -> BoundedRunner:
        shim = project.root.parent / "shim" / "refused_loader_shim.py"
        shim.write_text(
            refused_loader_shim_source(
                launcher.__file__,
                "which this host cannot grant",
                root=str(project.root),
                stream_file=str(project.shim),
            )
        )
        return BoundedRunner(str(shim))

    def _run(self, project: _Project, refused: bool, fail: bool) -> Any:
        if refused:
            project.manager = SecurityManager(
                _ShimmedWorkspace(
                    project.shim, RunnerWorkspace(self._refusing_runner(project))
                )
            )
        name = _unique("load_app")
        (project.root / f"{name}.py").write_text(_LOAD_FAILURE_SOURCE)
        project.module(name)
        return asyncio.run(
            project.manager.arun_bounded(
                f"{name}:load_companion",
                {"fail": fail},
                bounds=ComputeBounds(wall_seconds=PATIENCE_SECONDS),
                required=ISOLATED,
            )
        )

    def test_the_load_failure_names_the_refused_grant(self, project):
        result = self._run(project, refused=True, fail=True)
        assert result.isolation is ISOLATED
        assert result.raised is not None
        assert result.raised.type_name == "ImportError"
        assert result.raised.text.startswith("libcompanion.so.1: cannot open")
        assert "loader directory" in result.raised.text
        assert "which this host cannot grant" in result.raised.text

    def test_a_run_that_loads_is_unchanged_under_a_refused_grant(self, project):
        result = self._run(project, refused=True, fail=False)
        assert result.completed and result.value == "loaded"

    def test_no_plain_command_and_no_entry_point_holds_the_handed_reason(self, project):
        local = RunnerWorkspace(self._refusing_runner(project))
        plain = asyncio.run(
            local.exec(
                ["env"],
                cwd=None,
                stdin=None,
                limits=ComputeBounds(wall_seconds=PATIENCE_SECONDS),
                required=ISOLATED,
                confinement=ExecConfinement(programs=("env",)),
                label="env",
            )
        )
        assert plain.exit_code == 0
        assert protocol.LIBRARY_REFUSAL_VARIABLE.encode() not in plain.stdout
        name = _unique("load_env")
        (project.root / f"{name}.py").write_text(_HANDED_REASON_SOURCE)
        project.module(name)
        project.manager = SecurityManager(_ShimmedWorkspace(project.shim, local))
        result = asyncio.run(
            project.manager.arun_bounded(
                f"{name}:names_in_the_environment",
                {},
                bounds=ComputeBounds(wall_seconds=PATIENCE_SECONDS),
                required=ISOLATED,
            )
        )
        assert result.completed, result.raised
        assert isinstance(result.value, list)
        assert protocol.LIBRARY_REFUSAL_VARIABLE not in result.value

    def test_a_load_failure_where_the_grant_took_names_nothing(self, project):
        result = self._run(project, refused=False, fail=True)
        assert result.raised is not None
        assert result.raised.text == (
            "libcompanion.so.1: cannot open shared object file"
        )
