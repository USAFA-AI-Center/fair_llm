# <NOT_REVIEWED>
"""LocalWorkspace.exec, each duty of the contract at each level it applies to.

Every run here starts a real child. Every wait carries a bound, and every process
a test starts leads a group of its own, so nothing here signals the pytest
process.
"""

from __future__ import annotations

import ast
import asyncio
import contextvars
import ctypes
import errno
import inspect
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Iterator, Optional, Sequence

import pytest

from fairlib.core import sandbox_worker as protocol
from fairlib.core.errors import (
    ConfigurationError,
    ResourceBoundExceededError,
    SandboxUnavailableError,
    SandboxWorkerError,
)
from fairlib.core.interfaces.workspace import AbstractWorkspace
from fairlib.core.managed_workspace import ManagedWorkspace
from fairlib.core.sandbox import (
    CODE_RUN_STDOUT,
    CODE_RUN_VALUE,
    Bound,
    ComputeBounds,
    ExecConfinement,
    ExecResult,
    Isolation,
    IsolationLevel,
    PathGrants,
)
from fairlib.core.security_context import _bind_isolation
from fairlib.modules.security import (
    bounded_runner,
    confinement,
    local_workspace,
)
from fairlib.modules.security import sandbox_launcher as launcher
from fairlib.modules.security.bounded_runner import (
    BoundedRunner,
    _program_format,
)
from fairlib.modules.security.local_workspace import LocalWorkspace
from tests.modules.conftest import (
    PATIENCE_SECONDS,
    RunnerWorkspace,
    _pid_alive,
    linux_only,
    run_named,
)
from tests.modules.security.sandbox_helpers import (
    SELFTEST_MODULE,
    SHORT_WAIT,
    WORKER,
    decoded,
    group_members,
    isolation_supported,
    named_run_frame,
    result_of,
    wait_for,
)

pytestmark = linux_only

BOUNDED = IsolationLevel.BOUNDED
ISOLATED = IsolationLevel.ISOLATED
WALL = ComputeBounds(wall_seconds=PATIENCE_SECONDS)
PLAIN = ExecConfinement()
CODE_RUN_MODULE = "fairlib.modules.security.code_run"
CODE_RUN = f"{CODE_RUN_MODULE}:run_code"
SHELL_PROGRAMS = ("sh", "cat", "sleep", "echo", "ls", "pwd", "env", "mv", "rm", "kill")
PYTHON = (sys.executable, "-I", "-c")
SLOW_TO_DIE_BYTES = 128 << 20
SLOW_TO_DIE_WALL_SECONDS = 3.0
PR_SET_CHILD_SUBREAPER = 36
WORKER_COMMAND = [
    sys.executable,
    "-I",
    "-B",
    str(WORKER),
    protocol.BACKEND_HOLDS_LEVEL_ARGUMENT,
]

both_levels = pytest.mark.parametrize(
    "level",
    [
        pytest.param(BOUNDED, id="bounded"),
        pytest.param(ISOLATED, id="isolated", marks=isolation_supported),
    ],
)


def _shell_confinement(
    level: IsolationLevel,
    *,
    write: tuple[str, ...] = (),
    read: tuple[str, ...] = (),
    programs: tuple[str, ...] = SHELL_PROGRAMS,
    **fields: Any,
) -> ExecConfinement:
    """A shell's confinement; only the isolated level reads its programs and paths."""
    if level is BOUNDED:
        return ExecConfinement(**fields)
    resolved = tuple(os.path.realpath(path) for path in write)
    return ExecConfinement(
        programs=programs,
        paths=PathGrants(
            read=tuple(os.path.realpath(path) for path in read), write=resolved
        ),
        **fields,
    )


def _run(
    workspace: LocalWorkspace,
    command: Sequence[str],
    *,
    cwd: Optional[str] = None,
    stdin: Optional[bytes] = None,
    limits: ComputeBounds = WALL,
    required: IsolationLevel = BOUNDED,
    confinement_value: ExecConfinement = PLAIN,
    label: str = "the test's run",
) -> ExecResult:
    async def call() -> ExecResult:
        return await asyncio.wait_for(
            workspace.exec(
                command,
                cwd=cwd,
                stdin=stdin,
                limits=limits,
                required=required,
                confinement=confinement_value,
                label=label,
            ),
            PATIENCE_SECONDS * 2,
        )

    return asyncio.run(call())


def _sh(
    workspace: LocalWorkspace,
    level: IsolationLevel,
    script: str,
    *,
    write: tuple[str, ...] = (),
    read: tuple[str, ...] = (),
    programs: tuple[str, ...] = SHELL_PROGRAMS,
    cwd: Optional[str] = None,
    stdin: Optional[bytes] = None,
    limits: ComputeBounds = WALL,
    label: str = "the test's run",
    **fields: Any,
) -> ExecResult:
    return _run(
        workspace,
        ["sh", "-c", script],
        cwd=cwd,
        stdin=stdin,
        limits=limits,
        required=level,
        confinement_value=_shell_confinement(
            level, write=write, read=read, programs=programs, **fields
        ),
        label=label,
    )


@pytest.fixture(autouse=True)
def _no_directory_left_behind(tmp_path: Path, monkeypatch) -> Iterator[None]:
    """Every run's work directory lands in a place this test can look at, and is gone after."""
    scratch = Path(os.path.realpath(tmp_path)).parent / f"{tmp_path.name}-work"
    scratch.mkdir()
    monkeypatch.setenv("TMPDIR", str(scratch))
    monkeypatch.setattr("tempfile.tempdir", None)
    yield
    left = [path.name for path in scratch.iterdir()]
    shutil.rmtree(scratch, ignore_errors=True)
    assert left == []


@pytest.fixture
def workspace() -> LocalWorkspace:
    return LocalWorkspace()


@pytest.fixture
def real_tmp(tmp_path: Path) -> Path:
    return Path(os.path.realpath(tmp_path))


class TestTheContract:
    def test_isolation_and_exec_are_the_abstract_members(self):
        assert AbstractWorkspace.__abstractmethods__ == frozenset({"exec", "isolation"})
        assert isinstance(vars(AbstractWorkspace)["isolation"], property)

    def test_every_keyword_of_exec_is_required(self):
        signature = inspect.signature(AbstractWorkspace.exec)
        names = list(signature.parameters)
        assert names == [
            "self",
            "command",
            "cwd",
            "stdin",
            "limits",
            "required",
            "confinement",
            "label",
        ]
        for name in names[2:]:
            parameter = signature.parameters[name]
            assert parameter.kind is inspect.Parameter.KEYWORD_ONLY
            assert parameter.default is inspect.Parameter.empty
        assert inspect.iscoroutinefunction(AbstractWorkspace.exec)

    def test_a_backend_implements_it_with_a_class_attribute_or_a_property(self):
        levels = frozenset({BOUNDED})
        declared = Isolation(levels=levels, fairlib_inside=False)

        class WithAttribute(AbstractWorkspace):
            isolation = declared

            async def exec(
                self, command, *, cwd, stdin, limits, required, confinement, label
            ):
                raise NotImplementedError

        class WithProperty(AbstractWorkspace):
            @property
            def isolation(self) -> Isolation:
                return declared

            async def exec(
                self, command, *, cwd, stdin, limits, required, confinement, label
            ):
                raise NotImplementedError

        assert WithAttribute().isolation is declared
        assert WithProperty().isolation is declared
        assert isinstance(vars(LocalWorkspace)["isolation"], property)

    def test_a_backend_with_no_exec_cannot_be_built(self):
        class NoExec(AbstractWorkspace):
            isolation = Isolation(levels=frozenset(), fairlib_inside=False)

        with pytest.raises(TypeError):
            NoExec()

    def test_a_backend_with_no_isolation_cannot_be_built(self):
        class NoIsolation(AbstractWorkspace):
            async def exec(
                self, command, *, cwd, stdin, limits, required, confinement, label
            ):
                raise NotImplementedError

        with pytest.raises(TypeError, match="isolation"):
            NoIsolation()

    def test_a_backend_with_neither_cannot_be_built(self):
        class Neither(AbstractWorkspace):
            pass

        with pytest.raises(TypeError, match="exec.*isolation|isolation.*exec"):
            Neither()

    def test_the_docstring_says_a_backend_that_lies_cannot_be_caught(self):
        text = " ".join((AbstractWorkspace.__doc__ or "").split())
        assert "cannot be caught at run time" in text

    def test_local_workspace_signature_is_the_contracts(self):
        assert inspect.signature(LocalWorkspace.exec) == inspect.signature(
            AbstractWorkspace.exec
        )


class TestThePool:
    """The pool bounded runs share belongs to the runner, so a backend imports no manager."""

    def test_the_workspace_module_imports_no_manager(self):
        tree = ast.parse(Path(local_workspace.__file__).read_text(encoding="utf-8"))
        imported: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported.update(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom):
                imported.add(node.module or "")
                imported.update(f"{node.module}.{alias.name}" for alias in node.names)
        assert "fairlib.modules.security.bounded_runner" in imported
        assert "fairlib.core.security_manager" not in imported

    def test_the_workspace_takes_the_runners_pool(self):
        assert local_workspace.bounded_pool is bounded_runner.bounded_pool

    def test_it_stays_out_of_the_public_names(self):
        assert "bounded_pool" not in bounded_runner.__all__


class TestTheWorkspace:
    def test_isolation_holds_the_levels_this_host_reaches_with_fairlib_inside(
        self, workspace
    ):
        isolation = workspace.isolation
        assert isolation.fairlib_inside is True
        assert BOUNDED in isolation.levels
        assert (ISOLATED in isolation.levels) == confinement.probe_support().verified

    def test_a_host_the_probe_refuses_says_why_through_the_driver(self, monkeypatch):
        why = "Landlock is not available in this kernel."
        monkeypatch.setattr(
            confinement,
            "probe_support",
            lambda: confinement.ConfinementSupport(
                arch="x86_64", landlock_abi=0, seccomp=False, reason=why
            ),
        )
        workspace = LocalWorkspace()
        assert ISOLATED not in workspace.isolation.levels
        assert workspace.isolation.unavailable_reason == why
        driver = ManagedWorkspace(workspace, None, required=ISOLATED)
        with pytest.raises(SandboxUnavailableError) as caught:
            asyncio.run(asyncio.wait_for(driver.run_entry_point("os:getcwd", {}), 30))
        assert why in str(caught.value)

    def test_a_platform_with_no_level_says_why(self, monkeypatch):
        monkeypatch.setattr(bounded_runner, "_platform_supports_bounds", lambda: False)
        workspace = LocalWorkspace()
        assert workspace.isolation.levels == frozenset()
        assert "cannot run a bounded child" in workspace.isolation.unavailable_reason

    @isolation_supported
    def test_a_host_reaching_every_level_has_no_reason(self):
        workspace = LocalWorkspace()
        assert ISOLATED in workspace.isolation.levels
        assert workspace.isolation.unavailable_reason == ""

    def test_the_loop_stays_free_while_a_run_goes_on(self, workspace):
        async def main() -> tuple[int, float]:
            task = asyncio.create_task(
                workspace.exec(
                    ["sh", "-c", "sleep 0.5"],
                    cwd=None,
                    stdin=None,
                    limits=WALL,
                    required=BOUNDED,
                    confinement=PLAIN,
                    label="sleeper",
                )
            )
            turns = 0
            longest = 0.0
            before = time.monotonic()
            while not task.done():
                await asyncio.sleep(0.01)
                now = time.monotonic()
                longest = max(longest, now - before)
                before = now
                turns += 1
            await task
            return turns, longest

        turns, longest = asyncio.run(asyncio.wait_for(main(), PATIENCE_SECONDS))
        assert turns >= 5
        # The turns say the loop kept running. A loaded host may stall any one
        # of them for a while, so this bound is only that no turn hung.
        assert longest < PATIENCE_SECONDS / 4

    def test_two_runs_at_once_do_not_wait_for_each_other(self, workspace, real_tmp):
        async def one(name: str, other: str) -> ExecResult:
            script = (
                f"echo here > {real_tmp}/{name}; n=0; "
                f'while [ ! -e {real_tmp}/{other} ] && [ "$n" -lt 2000 ]; do '
                "sleep 0.01; n=$((n+1)); done; "
                f"[ -e {real_tmp}/{other} ]"
            )
            return await workspace.exec(
                ["sh", "-c", script],
                cwd=None,
                stdin=None,
                limits=WALL,
                required=BOUNDED,
                confinement=PLAIN,
                label=name,
            )

        async def main() -> list[ExecResult]:
            return list(await asyncio.gather(one("a", "b"), one("b", "a")))

        results = asyncio.run(asyncio.wait_for(main(), PATIENCE_SECONDS))
        assert [result.exit_code for result in results] == [0, 0]


@both_levels
class TestACleanRun:
    """What a run gets at every level."""

    def test_the_environment_holds_none_of_the_agents(
        self, workspace, level, monkeypatch
    ):
        monkeypatch.setenv("AGENT_ONLY_VARIABLE", "the agent's value")
        result = _sh(workspace, level, "env")
        assert result.exit_code == 0, result.stderr
        names = {line.split(b"=")[0].decode() for line in result.stdout.splitlines()}
        assert b"the agent's value" not in result.stdout
        assert names <= {
            *bounded_runner._SCRATCH_VARIABLES,
            *protocol.PINNED_THREAD_VARIABLES,
            "PATH",
            "PWD",
            "LC_CTYPE",
            "_",
            "OLDPWD",
        }

    def test_home_and_the_temp_directory_are_the_runs_own(self, workspace, level):
        result = _sh(workspace, level, 'echo "$HOME"; echo "$TMPDIR"; pwd')
        home, temp, work = result.stdout.decode().split("\n")[:3]
        assert home == temp == os.path.join(work, ".cache")

    def test_only_the_three_standard_descriptors_are_inherited(self, workspace, level):
        code = (
            "import os, json\n"
            "print(json.dumps([fd for fd in range(3, 256) if _open(fd)]))\n"
        )
        prelude = (
            "import os\n"
            "def _open(fd):\n"
            "    try:\n"
            "        os.fstat(fd)\n"
            "        return True\n"
            "    except OSError:\n"
            "        return False\n"
        )
        result = _run(
            workspace,
            [*PYTHON, prelude + code],
            stdin=b"held open by a pipe",
            required=level,
        )
        assert result.exit_code == 0, result.stderr
        assert json.loads(result.stdout) == []

    def test_a_wait_with_no_children_is_refused_at_once(self, workspace, level):
        code = (
            "import os\n"
            "try:\n"
            "    print(os.wait())\n"
            "except ChildProcessError:\n"
            "    print('no child')\n"
        )
        result = _run(workspace, [*PYTHON, code], required=level)
        assert result.stdout == b"no child\n", result.stderr

    def test_no_stdin_is_an_immediate_end_of_file(self, workspace, level):
        result = _sh(workspace, level, "cat; echo end")
        assert result.stdout == b"end\n", result.stderr

    def test_empty_stdin_is_an_immediate_end_of_file(self, workspace, level):
        result = _sh(workspace, level, "cat; echo end", stdin=b"")
        assert result.stdout == b"end\n", result.stderr

    def test_three_mebibytes_of_stdin_come_back_whole(self, workspace, level):
        data = bytes(range(256)) * (3 << 12)
        result = _sh(workspace, level, "cat; echo end", stdin=data)
        assert result.stdout == data + b"end\n", result.stderr

    def test_stdin_a_command_never_reads_holds_nothing(self, workspace, level):
        result = _sh(workspace, level, "exit 7", stdin=b"x" * (3 << 20))
        assert result.exit_code == 7

    def test_stdout_is_byte_exact_and_apart_from_stderr(self, workspace, level):
        code = (
            "import os\n"
            "out = bytes(range(256)) * 1024\n"
            "err = bytes(reversed(range(256))) * 1024\n"
            "for chunk in range(0, len(out), 4099):\n"
            "    os.write(1, out[chunk:chunk + 4099])\n"
            "    os.write(2, err[chunk:chunk + 4099])\n"
        )
        result = _run(workspace, [*PYTHON, code], required=level)
        assert result.exit_code == 0, result.stderr[:300]
        assert result.stdout == bytes(range(256)) * 1024
        assert result.stderr == bytes(reversed(range(256))) * 1024
        assert result.truncated == frozenset()

    def test_the_result_says_the_level_and_how_long_it_took(self, workspace, level):
        result = _sh(workspace, level, "exit 3")
        assert result.level is level
        assert result.exit_code == 3
        assert result.timed_out is False
        assert 0 < result.duration_seconds < PATIENCE_SECONDS

    def test_a_signal_that_ends_the_leader_is_its_exit(self, workspace, level):
        result = _sh(workspace, level, "echo before; kill -9 $$")
        assert result.exit_code == -signal.SIGKILL
        assert result.stdout == b"before\n"


@both_levels
class TestAProcessLeftBehind:
    """A background process holding a pipe does not hold the call, and dies at return."""

    def test_a_background_process_holding_the_pipes_does_not_hang_the_call(
        self, workspace, level
    ):
        started = time.monotonic()
        result = _sh(workspace, level, "sleep 300 & echo $!; exit 4")
        assert result.exit_code == 4
        assert time.monotonic() - started < 150
        background = int(result.stdout)
        assert not _pid_alive(background)

    def test_a_double_forked_process_dies_at_return_too(self, workspace, level):
        result = _sh(workspace, level, "(sleep 300 & echo $!) ; exit 0")
        assert result.exit_code == 0
        assert not _pid_alive(int(result.stdout))

    def test_output_written_before_the_leader_exits_is_kept(self, workspace, level):
        result = _sh(workspace, level, "echo kept; sleep 300 & exit 0")
        assert result.stdout == b"kept\n"

    def test_a_background_process_with_stdin_left_to_write_does_not_hang(
        self, workspace, level
    ):
        result = _sh(workspace, level, "sleep 300 & exit 0", stdin=b"x" * (3 << 20))
        assert result.exit_code == 0

    def test_the_whole_group_is_dead_when_the_run_ends_by_its_wall(
        self, workspace, level, real_tmp
    ):
        script = f"sleep 300 & echo $! > {real_tmp}/bg; echo $$ > {real_tmp}/me; wait"
        result = _sh(
            workspace,
            level,
            script,
            write=(str(real_tmp),),
            limits=ComputeBounds(wall_seconds=1),
        )
        assert result.timed_out is True
        background = int((real_tmp / "bg").read_text())
        assert not _pid_alive(background)
        assert group_members(int((real_tmp / "me").read_text())) == []


def _slow_to_die(after_ready: str) -> str:
    """A leader whose child holds enough memory that its kernel teardown takes a while.

    A killed process stays runnable until the kernel has unmapped its memory, so this
    child is alive for many milliseconds after its SIGKILL, on an idle host too.
    """
    return (
        "import os, time\n"
        "ready, told = os.pipe()\n"
        "pid = os.fork()\n"
        "if pid == 0:\n"
        f"    held = b'x' * {SLOW_TO_DIE_BYTES}\n"
        "    os.write(told, b'1')\n"
        "    time.sleep(300)\n"
        "    os._exit(0)\n"
        "os.read(ready, 1)\n"
        f"{after_ready}"
    )


@both_levels
class TestAProcessSlowToDie:
    """The group is dead at return, not only signalled, however the run ended."""

    def test_when_the_leader_exits(self, workspace, level):
        code = _slow_to_die("print(pid, flush=True)\n")
        result = _run(workspace, [*PYTHON, code], required=level)
        assert result.exit_code == 0, result.stderr
        assert not _pid_alive(int(result.stdout))

    def test_when_the_wall_clock_ends_it(self, workspace, level):
        """A wall that ends before the pid is printed proves nothing, so it doubles."""
        code = _slow_to_die("print(pid, flush=True)\ntime.sleep(300)\n")
        wall = SLOW_TO_DIE_WALL_SECONDS
        while True:
            result = _run(
                workspace,
                [*PYTHON, code],
                required=level,
                limits=ComputeBounds(wall_seconds=wall),
            )
            assert result.timed_out is True, result.stderr
            if result.stdout or wall >= PATIENCE_SECONDS:
                break
            wall = min(wall * 2, PATIENCE_SECONDS)
        assert not _pid_alive(int(result.stdout))

    def test_when_the_await_is_cancelled(self, workspace, level, real_tmp):
        marker = real_tmp / "pid"
        code = _slow_to_die(
            f"open({str(marker)!r}, 'w').write(str(pid) + '\\n')\ntime.sleep(300)\n"
        )

        async def main() -> None:
            task = asyncio.create_task(
                workspace.exec(
                    [*PYTHON, code],
                    cwd=None,
                    stdin=None,
                    limits=WALL,
                    required=level,
                    confinement=_shell_confinement(level, write=(str(real_tmp),)),
                    label="the cancelled run",
                )
            )
            pid = int(await _until_file(marker))
            await _cancelled(task)
            assert not _pid_alive(pid)

        asyncio.run(main())

    def test_when_its_main_thread_has_exited(self, workspace, level):
        """The kernel calls such a process a zombie while its other thread still runs."""
        code = (
            "import ctypes, os, threading, time\n"
            "ready, told = os.pipe()\n"
            "pid = os.fork()\n"
            "if pid == 0:\n"
            f"    held = b'x' * {SLOW_TO_DIE_BYTES}\n"
            "    threading.Thread(target=time.sleep, args=(300,)).start()\n"
            "    os.write(told, b'1')\n"
            "    ctypes.CDLL(None).pthread_exit(0)\n"
            "os.read(ready, 1)\n"
            "time.sleep(1)\n"
            "print(pid, flush=True)\n"
        )
        result = _run(workspace, [*PYTHON, code], required=level)
        assert result.exit_code == 0, result.stderr
        assert not _pid_alive(int(result.stdout))


def _members_of(group: int) -> list[tuple[int, str]]:
    """Each process of a group with its state, read from /proc, zombies included."""
    members = []
    for name in os.listdir("/proc"):
        if name.isdigit():
            try:
                with open(f"/proc/{name}/stat", encoding="ascii") as file:
                    fields = file.read().rpartition(")")[2].split()
            except OSError:
                continue
            if int(fields[2]) == group:
                members.append((int(name), fields[0]))
    return members


class TestTheWaitForTheGroup:
    def test_a_zombie_with_another_thread_is_alive_until_that_thread_is_gone(self):
        """The state of a process is its main thread's, and /proc/pid/task lists the rest."""
        code = (
            "import ctypes, threading, time\n"
            "threading.Thread(target=time.sleep, args=(300,)).start()\n"
            "ctypes.CDLL(None).pthread_exit(0)\n"
        )
        child = subprocess.Popen([*PYTHON, code], start_new_session=True)
        group = child.pid
        try:
            assert wait_for(lambda: _members_of(group) == [(group, "Z")])
            assert bounded_runner._has_a_live_member(group)
            assert _pid_alive(group)
            assert group_members(group) == [group]
            os.killpg(group, signal.SIGKILL)
            assert wait_for(lambda: not bounded_runner._has_a_live_member(group))
            assert _members_of(group) == [(group, "Z")]
            assert not _pid_alive(group)
            assert group_members(group) == []
        finally:
            os.killpg(group, signal.SIGKILL)
            child.wait(PATIENCE_SECONDS)

    def test_a_dead_process_its_reaper_never_takes_does_not_hold_the_call(
        self, workspace
    ):
        """On a host whose init reaps no orphan, the kernel lists the group for good."""
        libc = ctypes.CDLL(None, use_errno=True)
        code = (
            "import os, time\n"
            "pid = os.fork()\n"
            "if pid == 0:\n"
            "    time.sleep(300)\n"
            "    os._exit(0)\n"
            "print(os.getpgrp(), pid, flush=True)\n"
        )
        assert libc.prctl(PR_SET_CHILD_SUBREAPER, 1, 0, 0, 0) == 0
        try:
            started = time.monotonic()
            result = _run(workspace, [*PYTHON, code])
            took = time.monotonic() - started
        finally:
            libc.prctl(PR_SET_CHILD_SUBREAPER, 0, 0, 0, 0)
        group, orphan = (int(part) for part in result.stdout.split())
        members = _members_of(group)
        try:
            assert result.exit_code == 0, result.stderr
            assert (orphan, "Z") in members
            assert {state for _, state in members} == {"Z"}
            assert took < PATIENCE_SECONDS / 2
        finally:
            for pid, _ in members:
                os.waitpid(pid, 0)

    def test_a_process_that_outlasts_the_bound_fails_the_call_typed(
        self, workspace, monkeypatch
    ):
        """A process the kernel holds past the bound is said, and never hangs the call."""
        monkeypatch.setattr(bounded_runner, "_REAP_SECONDS", 0.2)
        monkeypatch.setattr(bounded_runner, "_has_a_live_member", lambda group: True)
        real_killpg = os.killpg

        def killpg(group: int, number: int) -> None:
            if number != 0:
                real_killpg(group, number)

        monkeypatch.setattr(os, "killpg", killpg)
        started = time.monotonic()
        with pytest.raises(SandboxWorkerError, match="still alive") as caught:
            _run(workspace, [*PYTHON, "print('done')"])
        assert caught.value.kind is SandboxWorkerError.Kind.INTERNAL
        assert time.monotonic() - started < PATIENCE_SECONDS / 2

    @pytest.mark.parametrize("alive", [True, False], ids=["alive", "dead"])
    def test_a_process_no_signal_of_ours_reaches_is_not_waited_for(
        self, workspace, monkeypatch, alive
    ):
        """A process under another user cannot be killed, so waiting would change nothing."""
        monkeypatch.setattr(bounded_runner, "_has_a_live_member", lambda group: alive)
        real_killpg = os.killpg

        def killpg(group: int, number: int) -> None:
            if number != 0:
                real_killpg(group, number)
                return
            raise PermissionError(errno.EPERM, "Operation not permitted")

        monkeypatch.setattr(os, "killpg", killpg)
        started = time.monotonic()
        if alive:
            with pytest.raises(SandboxWorkerError, match="another user"):
                _run(workspace, [*PYTHON, "print('done')"])
        else:
            assert _run(workspace, [*PYTHON, "print('done')"]).exit_code == 0
        assert time.monotonic() - started < bounded_runner._REAP_SECONDS / 2


class TestAnEscapee:
    def test_below_the_isolated_level_a_new_session_leaves_the_group(self, workspace):
        code = (
            "import os, time\n"
            "if os.fork() == 0:\n"
            "    os.setsid()\n"
            "    print(os.getpid(), flush=True)\n"
            "    os.close(1)\n"
            "    os.close(2)\n"
            "    time.sleep(2)\n"
            "    os._exit(0)\n"
            "time.sleep(0.5)\n"
        )
        result = _run(workspace, [*PYTHON, code])
        assert result.exit_code == 0, result.stderr
        assert wait_for(lambda: not _pid_alive(int(result.stdout)), SHORT_WAIT)

    @isolation_supported
    def test_at_the_isolated_level_a_new_session_is_refused_or_dies_at_return(
        self, workspace
    ):
        code = (
            "import os, time\n"
            "pid = os.fork()\n"
            "if pid == 0:\n"
            "    try:\n"
            "        os.setsid()\n"
            "    except OSError:\n"
            "        pass\n"
            "    time.sleep(300)\n"
            "    os._exit(0)\n"
            "print(pid, flush=True)\n"
        )
        result = _run(workspace, [*PYTHON, code], required=ISOLATED)
        assert result.exit_code == 0, result.stderr
        assert not _pid_alive(int(result.stdout))


class TestABoundThisBackendCannotHold:
    def test_a_task_bound_with_no_scope_is_refused_and_nothing_runs(
        self, workspace, real_tmp, monkeypatch
    ):
        monkeypatch.setattr(bounded_runner, "_task_scope", lambda: "no scope here")
        marker = real_tmp / "ran"
        with pytest.raises(SandboxUnavailableError, match="the labelled run"):
            _sh(
                workspace,
                BOUNDED,
                f"echo ran > {marker}",
                limits=ComputeBounds(wall_seconds=30, max_tasks=8),
                label="the labelled run",
            )
        assert not marker.exists()

    def test_a_task_bound_a_scope_can_hold_stops_a_fork(self, workspace):
        if isinstance(bounded_runner._task_scope(), str):
            pytest.skip("no user systemd scope on this host")
        code = (
            "import os, time\n"
            "started, failure = 0, 0\n"
            "for _ in range(100):\n"
            "    try:\n"
            "        pid = os.fork()\n"
            "    except OSError as exc:\n"
            "        failure = exc.errno\n"
            "        break\n"
            "    if pid == 0:\n"
            "        time.sleep(30)\n"
            "        os._exit(0)\n"
            "    started += 1\n"
            "print(started, failure)\n"
        )
        result = _run(
            workspace,
            [*PYTHON, code],
            limits=ComputeBounds(wall_seconds=30, max_tasks=16),
        )
        started, failure = result.stdout.split()
        assert int(failure) == errno.EAGAIN, result.stderr
        assert 0 < int(started) < 16


class TestWhereARunRuns:
    def test_a_missing_directory_is_refused_and_nothing_runs(self, workspace, real_tmp):
        marker = real_tmp / "ran"
        with pytest.raises(ConfigurationError, match="not a directory"):
            _sh(
                workspace,
                BOUNDED,
                f"echo ran > {marker}",
                cwd=str(real_tmp / "missing"),
            )
        assert not marker.exists()

    @pytest.mark.parametrize("cwd", ["relative/path", "/tmp/nul\0byte", 3, b"/tmp"])
    def test_a_directory_that_is_no_absolute_path_is_refused(self, workspace, cwd):
        with pytest.raises(ConfigurationError, match="absolute path"):
            _sh(workspace, BOUNDED, "true", cwd=cwd)

    def test_a_file_is_refused(self, workspace, real_tmp):
        path = real_tmp / "file"
        path.write_text("x")
        with pytest.raises(ConfigurationError, match="not a directory"):
            _sh(workspace, BOUNDED, "true", cwd=str(path))

    def test_the_run_is_in_the_directory_named_through_its_links(
        self, workspace, real_tmp
    ):
        target = real_tmp / "target"
        target.mkdir()
        link = real_tmp / "link"
        link.symlink_to(target)
        result = _sh(workspace, BOUNDED, "pwd -P", cwd=str(link))
        assert result.stdout.decode().strip() == str(target)

    @both_levels
    def test_no_directory_is_a_fresh_one_the_backend_removes(self, workspace, level):
        script = "echo made > made.txt; cat made.txt; pwd; ls -a"
        first = _sh(workspace, level, script)
        second = _sh(workspace, level, script)
        assert first.stdout.startswith(b"made\n"), first.stderr
        one, other = (r.stdout.decode().split("\n")[1] for r in (first, second))
        assert one != other
        assert not os.path.exists(one)
        assert not os.path.exists(other)

    @isolation_supported
    def test_an_ungranted_directory_is_refused_at_the_isolated_level(
        self, workspace, real_tmp
    ):
        marker = real_tmp / "ran"
        with pytest.raises(ConfigurationError, match="not granted"):
            _sh(workspace, ISOLATED, f"echo ran > {marker}", cwd=str(real_tmp))
        assert not marker.exists()

    @isolation_supported
    def test_a_granted_directory_runs_at_the_isolated_level(self, workspace, real_tmp):
        (real_tmp / "in.txt").write_text("inside")
        read = _sh(
            workspace,
            ISOLATED,
            "cat in.txt; pwd",
            cwd=str(real_tmp),
            read=(str(real_tmp),),
        )
        assert read.stdout == f"inside{real_tmp}\n".encode(), read.stderr
        written = _sh(
            workspace,
            ISOLATED,
            "echo there > out.txt",
            cwd=str(real_tmp),
            write=(str(real_tmp),),
        )
        assert written.exit_code == 0, written.stderr
        assert (real_tmp / "out.txt").read_text() == "there\n"

    @isolation_supported
    def test_an_ungranted_directory_below_a_grant_runs(self, workspace, real_tmp):
        below = real_tmp / "a" / "b"
        below.mkdir(parents=True)
        result = _sh(
            workspace, ISOLATED, "pwd", cwd=str(below), read=(str(real_tmp / "a"),)
        )
        assert result.stdout.decode().strip() == str(below), result.stderr


class TestWhatAnIsolatedRunReaches:
    def test_programs_are_not_enforced_below_the_isolated_level(self, workspace):
        result = _sh(workspace, BOUNDED, "cat /dev/null; echo ran", programs=())
        assert result.stdout == b"ran\n", result.stderr

    def test_a_bounded_run_looks_programs_up_where_the_isolated_level_does(
        self, workspace
    ):
        result = _run(
            workspace,
            ["python3", "-I", "-c", "import sys; print(sys.prefix)"],
        )
        assert result.stdout.decode().strip() == sys.prefix, result.stderr

    def test_paths_are_not_enforced_below_the_isolated_level(self, workspace, real_tmp):
        (real_tmp / "secret.txt").write_text("the secret")
        result = _sh(workspace, BOUNDED, f"cat {real_tmp}/secret.txt")
        assert result.stdout == b"the secret"

    @isolation_supported
    def test_programs_are_an_allowlist(self, workspace):
        result = _sh(
            workspace,
            ISOLATED,
            "cat /dev/null; echo cat=$?; sleep 0; echo sleep=$?",
            programs=("sh", "cat", "echo"),
        )
        lines = result.stdout.decode().split()
        assert lines[0] == "cat=0", result.stderr
        assert lines[1] in ("sleep=126", "sleep=127"), result.stderr

    @isolation_supported
    def test_a_program_by_its_path_is_held_to_the_allowlist_too(self, workspace):
        sleep = shutil.which("sleep")
        result = _sh(workspace, ISOLATED, f"{sleep} 0; echo $?", programs=("sh",))
        assert result.stdout.strip() in (b"126", b"127"), result.stderr

    @isolation_supported
    def test_a_top_level_program_not_granted_cannot_start(self, workspace):
        with pytest.raises(SandboxWorkerError) as info:
            _run(
                workspace,
                ["sleep", "0"],
                required=ISOLATED,
                confinement_value=ExecConfinement(programs=("sh",)),
            )
        assert info.value.kind is SandboxWorkerError.Kind.START

    @isolation_supported
    def test_a_program_that_does_not_resolve_is_refused_before_anything_starts(
        self, workspace
    ):
        with pytest.raises(ConfigurationError, match="no-such-program"):
            _sh(workspace, ISOLATED, "true", programs=("sh", "no-such-program"))

    @isolation_supported
    def test_each_path_is_granted_and_nothing_else(self, workspace, real_tmp):
        readable = real_tmp / "readable"
        writable = real_tmp / "writable"
        outside = real_tmp / "outside"
        for directory in (readable, writable, outside):
            directory.mkdir()
            (directory / "file.txt").write_text(f"in {directory.name}")
        script = (
            f"cat {readable}/file.txt; echo; "
            f"cat {writable}/file.txt; echo; "
            f"cat {outside}/file.txt; echo outside-read=$?; "
            f"echo x > {readable}/new; echo readable-write=$?; "
            f"echo x > {writable}/new; echo writable-write=$?; "
            f"echo x > {outside}/new; echo outside-write=$?; "
            f"mv {writable}/file.txt {outside}/moved; echo rename-out=$?"
        )
        result = _sh(
            workspace,
            ISOLATED,
            script,
            read=(str(readable),),
            write=(str(writable),),
        )
        words = result.stdout.decode().split("\n")
        assert words[0] == "in readable", result.stderr
        assert words[1] == "in writable"
        assert words[2] == "outside-read=1"
        assert words[3] != "readable-write=0"
        assert words[4] == "writable-write=0"
        assert words[5] != "outside-write=0"
        assert words[6] != "rename-out=0"
        assert not (outside / "new").exists()
        assert not (outside / "moved").exists()
        assert (writable / "new").exists()

    @isolation_supported
    def test_a_link_out_of_a_write_grant_reaches_nothing_outside_it(
        self, workspace, real_tmp
    ):
        granted = real_tmp / "granted"
        granted.mkdir()
        outside = real_tmp / "outside"
        outside.mkdir()
        (outside / "secret.txt").write_text("the secret")
        (granted / "held").symlink_to(outside)
        result = _sh(
            workspace,
            ISOLATED,
            f"cat {granted}/held/secret.txt; echo read=$?; "
            f"echo x > {granted}/held/new; echo write=$?; "
            f"ln -s {outside} {granted}/made; echo link=$?; "
            f"cat {granted}/made/secret.txt; echo through=$?",
            write=(str(granted),),
            programs=(*SHELL_PROGRAMS, "ln"),
        )
        text = result.stdout.decode()
        assert "read=1" in text, result.stderr
        assert "write=0" not in text
        assert "link=0" in text
        assert "through=1" in text
        assert b"the secret" not in result.stdout
        assert not (outside / "new").exists()

    @isolation_supported
    def test_a_file_path_is_a_rule_of_its_own(self, workspace, real_tmp):
        granted = real_tmp / "granted.txt"
        granted.write_text("granted")
        (real_tmp / "beside.txt").write_text("beside")
        result = _sh(
            workspace,
            ISOLATED,
            f"cat {granted}; echo; cat {real_tmp}/beside.txt; echo $?",
            read=(str(granted),),
        )
        assert result.stdout.decode().split("\n")[:2] == ["granted", "1"], result.stderr

    @isolation_supported
    def test_a_path_that_does_not_exist_is_refused_before_anything_starts(
        self, workspace, real_tmp
    ):
        with pytest.raises(ConfigurationError, match="does not exist"):
            _sh(workspace, ISOLATED, "true", read=(str(real_tmp / "missing"),))

    @isolation_supported
    def test_a_path_that_now_passes_a_link_is_refused(self, workspace, real_tmp):
        target = real_tmp / "target"
        target.mkdir()
        moved = real_tmp / "moved"
        moved.mkdir()
        paths = PathGrants(read=(str(moved),))
        moved.rmdir()
        moved.symlink_to(target)
        with pytest.raises(ConfigurationError, match="link"):
            _run(
                workspace,
                ["sh", "-c", "true"],
                required=ISOLATED,
                confinement_value=ExecConfinement(programs=("sh",), paths=paths),
            )

    @pytest.mark.parametrize(
        "grant",
        [
            pytest.param("/", id="the filesystem root"),
            pytest.param(sys.prefix, id="the interpreter's prefix"),
            pytest.param(
                os.path.dirname(os.path.dirname(os.path.dirname(protocol.__file__))),
                id="the checkout above fairlib",
            ),
        ],
    )
    @isolation_supported
    def test_a_write_grant_over_what_a_child_starts_from_is_refused(
        self, workspace, real_tmp, grant
    ):
        marker = real_tmp / "ran"
        with pytest.raises(ConfigurationError):
            _run(
                workspace,
                ["sh", "-c", f"echo ran > {marker}"],
                required=ISOLATED,
                confinement_value=ExecConfinement(
                    programs=("sh",), paths=PathGrants(write=(grant,))
                ),
            )
        assert not marker.exists()

    @isolation_supported
    def test_the_packaged_settings_and_the_proc_tree_stay_closed(self, workspace):
        settings = Path(protocol.__file__).parents[1] / "config" / "settings.yml"
        result = _sh(
            workspace,
            ISOLATED,
            f"cat {settings}; echo settings=$?; "
            "cat /proc/$PPID/environ; echo parent=$?; "
            f"cat /proc/{os.getpid()}/environ; echo agent=$?",
        )
        text = result.stdout.decode()
        assert "settings=1" in text, result.stderr
        assert "parent=1" in text
        assert "agent=1" in text

    @isolation_supported
    def test_no_socket_family_opens(self, workspace):
        code = (
            "import socket, json\n"
            "opened = []\n"
            "for name in ('AF_INET', 'AF_INET6', 'AF_UNIX', 'AF_NETLINK', 'AF_PACKET'):\n"
            "    for kind in (socket.SOCK_STREAM, socket.SOCK_DGRAM, socket.SOCK_RAW):\n"
            "        try:\n"
            "            socket.socket(getattr(socket, name), kind).close()\n"
            "            opened.append([name, int(kind)])\n"
            "        except OSError:\n"
            "            pass\n"
            "print(json.dumps(opened))\n"
        )
        result = _run(workspace, [*PYTHON, code], required=ISOLATED)
        assert json.loads(result.stdout) == [], result.stderr

    @isolation_supported
    def test_a_signal_reaches_nothing_outside_the_group(self, workspace):
        sibling = subprocess.Popen(["sleep", "300"], start_new_session=True)
        try:
            result = _sh(
                workspace,
                ISOLATED,
                f"kill -TERM {sibling.pid}; echo sibling=$?; "
                f"kill -0 {os.getpid()}; echo agent=$?",
            )
            text = result.stdout.decode()
            assert "sibling=0" not in text, result.stderr
            assert "agent=0" not in text
            assert sibling.poll() is None
        finally:
            sibling.kill()
            sibling.wait(PATIENCE_SECONDS)

    def test_below_the_isolated_level_the_same_signal_arrives(self, workspace):
        sibling = subprocess.Popen(["sleep", "300"], start_new_session=True)
        try:
            result = _sh(workspace, BOUNDED, f"kill -TERM {sibling.pid}; echo $?")
            assert result.stdout == b"0\n", result.stderr
            assert sibling.wait(PATIENCE_SECONDS) == -signal.SIGTERM
        finally:
            sibling.kill()
            sibling.wait(PATIENCE_SECONDS)


class TestAPythonRun:
    """A run whose code_modules is not empty reads what the interpreter starts from."""

    @isolation_supported
    def test_it_reads_and_executes_what_the_interpreter_starts_from(self, workspace):
        modules = (SELFTEST_MODULE,)
        loader = _program_format(os.path.realpath(sys.executable)).loader
        assert loader is not None
        import fairlib.modules.security.sandbox_selftest as selftest

        reads = {
            "interpreter": os.path.realpath(sys.executable),
            # A file sys.prefix always holds: a venv's own, or the standard library's.
            "prefix": os.path.join(sys.prefix, "pyvenv.cfg")
            if sys.prefix != sys.base_prefix
            else os.__file__,
            "fairlib": os.path.join(
                os.path.dirname(os.path.dirname(protocol.__file__)), "__init__.py"
            ),
            "module": selftest.__file__,
        }
        # A host with no such file gets no rule for it, and nothing to read.
        if os.path.exists("/etc/ld.so.cache"):
            reads["ld.so.cache"] = "/etc/ld.so.cache"
        code = (
            "import json, subprocess, sys\n"
            f"reads = {reads!r}\n"
            "seen = {}\n"
            "for name, path in reads.items():\n"
            "    with open(path, 'rb') as file:\n"
            "        seen[name] = len(file.read(1))\n"
            "with open('/dev/null', 'wb') as file:\n"
            "    seen['null'] = file.write(b'x')\n"
            f"seen['loader'] = subprocess.run([{loader!r}, '--help'],"
            " stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode\n"
            "print(json.dumps(seen))\n"
        )
        result = _run(
            workspace,
            [*PYTHON, code],
            required=ISOLATED,
            confinement_value=ExecConfinement(code_modules=modules),
        )
        assert result.exit_code == 0, result.stderr
        seen = json.loads(result.stdout)
        assert seen == {**dict.fromkeys(reads, 1), "null": 1, "loader": 0}

    @isolation_supported
    def test_a_named_module_is_read_and_its_sibling_is_not(
        self, workspace, real_tmp, monkeypatch
    ):
        code_dir = real_tmp / "adopter_code"
        code_dir.mkdir()
        (code_dir / "exec_probe_named.py").write_text("VALUE = 'read'\n")
        (code_dir / "exec_probe_sibling.py").write_text("VALUE = 'not read'\n")
        monkeypatch.syspath_prepend(str(code_dir))
        code = (
            f"import sys\nsys.path.insert(0, {str(code_dir)!r})\n"
            "import exec_probe_named\n"
            "print(exec_probe_named.VALUE)\n"
            "try:\n"
            "    import exec_probe_sibling\n"
            "    print('sibling read')\n"
            "except PermissionError:\n"
            "    print('sibling closed')\n"
        )
        result = _run(
            workspace,
            [*PYTHON, code],
            required=ISOLATED,
            confinement_value=ExecConfinement(code_modules=("exec_probe_named",)),
        )
        assert result.stdout == b"read\nsibling closed\n", result.stderr

    @isolation_supported
    def test_a_plain_exec_reads_no_file_of_a_module_it_does_not_name(
        self, workspace, real_tmp
    ):
        code_dir = real_tmp / "adopter_code"
        code_dir.mkdir()
        module = code_dir / "exec_probe_unnamed.py"
        module.write_text("VALUE = 'read'\n")
        code = (
            "try:\n"
            f"    open({str(module)!r}).read()\n"
            "    print('read')\n"
            "except PermissionError:\n"
            "    print('closed')\n"
        )
        result = _run(workspace, [*PYTHON, code], required=ISOLATED)
        assert result.stdout == b"closed\n", result.stderr

    @isolation_supported
    def test_a_module_no_interpreter_finds_is_refused_before_anything_starts(
        self, workspace
    ):
        with pytest.raises(SandboxWorkerError, match="the labelled run"):
            _run(
                workspace,
                ["sh", "-c", "true"],
                required=ISOLATED,
                confinement_value=ExecConfinement(code_modules=("no.such.module",)),
                label="the labelled run",
            )


@both_levels
class TestTheWallClock:
    def test_it_is_the_field_with_the_output_read_by_then(self, workspace, level):
        result = _sh(
            workspace,
            level,
            "echo partial; echo warned >&2; sleep 300",
            limits=ComputeBounds(wall_seconds=1),
        )
        assert result.timed_out is True
        assert result.exit_code is None
        assert result.stdout == b"partial\n"
        assert result.stderr == b"warned\n"
        assert result.level is level
        assert 1 <= result.duration_seconds < 30

    def test_a_command_that_ignores_sigterm_ends_all_the_same(self, workspace, level):
        result = _sh(
            workspace,
            level,
            "trap '' TERM; echo partial; sleep 300",
            limits=ComputeBounds(wall_seconds=1),
        )
        assert result.timed_out is True
        assert result.stdout == b"partial\n"

    def test_a_grace_gives_a_command_its_term_and_a_flush(
        self, workspace, level, compute
    ):
        compute(kill_grace_seconds=20.0)
        result = _sh(
            workspace,
            level,
            "trap 'echo flushed; exit 9' TERM; echo partial; sleep 300 & wait",
            limits=ComputeBounds(wall_seconds=1),
        )
        assert result.timed_out is True
        assert result.exit_code is None
        assert result.stdout == b"partial\nflushed\n"

    def test_one_that_ends_before_the_handshake_reads_the_same_and_nothing_ran(
        self, workspace, level, real_tmp
    ):
        marker = real_tmp / "ran"
        result = _sh(
            workspace,
            level,
            f"echo ran > {marker}",
            write=(str(real_tmp),),
            limits=ComputeBounds(wall_seconds=0.001),
        )
        assert result.timed_out is True
        assert result.exit_code is None
        assert result.stdout == b""
        assert result.level is level
        assert not marker.exists()

    def test_a_program_of_the_same_length_is_not_timed_out(self, workspace, level):
        result = _sh(workspace, level, "exit 0", limits=ComputeBounds(wall_seconds=60))
        assert result.timed_out is False
        assert result.exit_code == 0


@both_levels
class TestAnOutputBound:
    def test_it_raises_with_what_was_read(self, workspace, level):
        with pytest.raises(ResourceBoundExceededError) as info:
            _run(
                workspace,
                [
                    *PYTHON,
                    "import os\nos.write(2, b'E')\nwhile True: os.write(1, b'x' * 65536)",
                ],
                required=level,
                limits=ComputeBounds(wall_seconds=60, output_bytes=1 << 16),
                label="the labelled run",
            )
        error = info.value
        assert error.bound is Bound.OUTPUT
        assert error.limit == 1 << 16
        assert error.stdout == "x" * (1 << 16)
        assert "the labelled run" in str(error)

    def test_it_bounds_stderr_too(self, workspace, level):
        with pytest.raises(ResourceBoundExceededError) as info:
            _run(
                workspace,
                [*PYTHON, "import os\nwhile True: os.write(2, b'x' * 65536)"],
                required=level,
                limits=ComputeBounds(wall_seconds=60, output_bytes=1 << 16),
            )
        assert info.value.bound is Bound.OUTPUT
        assert info.value.stderr == "x" * (1 << 16)

    def test_output_exactly_at_the_bound_passes(self, workspace, level):
        result = _run(
            workspace,
            [*PYTHON, "import os\nos.write(1, b'x' * 1024)"],
            required=level,
            limits=ComputeBounds(wall_seconds=60, output_bytes=1024),
        )
        assert result.stdout == b"x" * 1024
        assert result.truncated == frozenset()

    def test_stdout_cap_replaces_it_for_stdout_alone(self, workspace, level):
        result = _run(
            workspace,
            [*PYTHON, "import os\nos.write(1, b'x' * 40000)\nos.write(2, b'y' * 1024)"],
            required=level,
            limits=ComputeBounds(wall_seconds=60, output_bytes=1024),
            confinement_value=ExecConfinement(stdout_cap=40000),
        )
        assert result.stdout == b"x" * 40000
        assert result.stderr == b"y" * 1024

    def test_stderr_stays_under_the_bound_stdout_cap_replaces(self, workspace, level):
        with pytest.raises(ResourceBoundExceededError) as info:
            _run(
                workspace,
                [
                    *PYTHON,
                    "import os\nos.write(2, b'y' * 2048)\nimport time\ntime.sleep(300)",
                ],
                required=level,
                limits=ComputeBounds(wall_seconds=60, output_bytes=1024),
                confinement_value=ExecConfinement(stdout_cap=40000),
            )
        assert info.value.limit == 1024

    def test_stdout_cap_trips_as_itself(self, workspace, level):
        with pytest.raises(ResourceBoundExceededError) as info:
            _run(
                workspace,
                [
                    *PYTHON,
                    "import os\nos.write(1, b'x' * 2048)\nimport time\ntime.sleep(300)",
                ],
                required=level,
                limits=WALL,
                confinement_value=ExecConfinement(stdout_cap=1024),
            )
        assert info.value.bound is Bound.OUTPUT
        assert info.value.limit == 1024

    def test_a_stdout_cap_of_zero_lifts_the_bound_from_stdout(self, workspace, level):
        result = _run(
            workspace,
            [*PYTHON, "import os\nos.write(1, b'x' * 4096)"],
            required=level,
            limits=ComputeBounds(wall_seconds=60, output_bytes=1024),
            confinement_value=ExecConfinement(stdout_cap=0),
        )
        assert result.stdout == b"x" * 4096


@both_levels
class TestARetainedHead:
    @pytest.mark.parametrize("stream, fd", [("stdout", 1), ("stderr", 2)])
    def test_a_stream_past_the_head_is_read_and_dropped_and_the_run_ends(
        self, workspace, level, monkeypatch, stream, fd
    ):
        monkeypatch.setattr(bounded_runner, "_COMMAND_HEAD_BYTES", 1 << 16)
        code = (
            "import os\n"
            f"os.write({fd}, b'h' * (1 << 16))\n"
            f"for _ in range(40): os.write({fd}, b't' * 65536)\n"
            "os.write(1 if " + str(fd) + " == 2 else 2, b'whole')\n"
        )
        result = _run(workspace, [*PYTHON, code], required=level)
        assert result.exit_code == 0, result.stderr[:200]
        assert getattr(result, stream) == b"h" * (1 << 16)
        assert result.truncated == frozenset({stream})
        other = "stderr" if stream == "stdout" else "stdout"
        assert getattr(result, other) == b"whole"

    def test_eighty_megabytes_with_no_bound_end_with_a_bounded_head(
        self, workspace, level
    ):
        code = "import os\nfor _ in range(1280): os.write(1, b'x' * 65536)\n"
        result = _run(workspace, [*PYTHON, code], required=level)
        assert result.exit_code == 0
        assert len(result.stdout) == bounded_runner._COMMAND_HEAD_BYTES
        assert result.truncated == frozenset({"stdout"})


class TestALevelNotReached:
    @pytest.fixture
    def refusing(self, monkeypatch) -> LocalWorkspace:
        monkeypatch.setattr(
            confinement,
            "probe_support",
            lambda: confinement.ConfinementSupport(
                arch="x86_64", landlock_abi=0, seccomp=False, reason="this test refuses"
            ),
        )
        return LocalWorkspace()

    def test_a_host_that_cannot_reach_it_says_so(self, refusing):
        assert refusing.isolation.levels == frozenset({BOUNDED})

    def test_it_raises_and_nothing_runs(self, refusing, real_tmp):
        marker = real_tmp / "ran"
        with pytest.raises(SandboxUnavailableError, match="this test refuses") as info:
            _run(
                refusing,
                ["sh", "-c", f"echo ran > {marker}"],
                required=ISOLATED,
                confinement_value=ExecConfinement(programs=("sh",)),
            )
        assert info.value.required is ISOLATED
        assert not marker.exists()

    def test_a_level_that_is_no_level_is_refused(self, workspace):
        with pytest.raises(ConfigurationError, match="IsolationLevel"):
            _run(workspace, ["sh", "-c", "true"], required="isolated")

    def test_an_exec_inside_a_bounded_child_is_refused(self, workspace, real_tmp):
        marker = real_tmp / "ran"
        context = contextvars.copy_context()

        def nested() -> ExecResult:
            _bind_isolation(ISOLATED)
            return _run(workspace, ["sh", "-c", f"echo ran > {marker}"])

        with pytest.raises(SandboxUnavailableError, match="inside a bounded child"):
            context.run(nested)
        assert not marker.exists()


def _forged_workspace(
    home: Path, old: str, new: str, *more: tuple[str, str]
) -> RunnerWorkspace:
    """A workspace on a copy of the launcher, worker and confinement module, with these edits.

    Each edit's text is in exactly one of the three files.
    """
    source = Path(protocol.__file__).resolve().parents[1]
    edited = {edit: 0 for edit in ((old, new), *more)}
    for name in (
        "modules/security/sandbox_launcher.py",
        "modules/security/confinement.py",
        "core/sandbox_worker.py",
    ):
        target = home / name
        target.parent.mkdir(parents=True, exist_ok=True)
        text = (source / name).read_text()
        for edit in edited:
            if edit[0] in text:
                text = text.replace(*edit)
                edited[edit] += 1
        target.write_text(text)
    assert set(edited.values()) == {1}
    return RunnerWorkspace(
        BoundedRunner(str(home / "modules/security/sandbox_launcher.py"))
    )


class TestAChildThatCannotBeBelieved:
    @isolation_supported
    def test_a_confinement_that_does_not_take_is_refused_and_nothing_runs(
        self, real_tmp
    ):
        forged = _forged_workspace(
            real_tmp / "forged",
            '        if not sys.platform.startswith("linux"):\n'
            '            return "The isolated level runs on Linux only."\n',
            '        return "forced: a step of the confinement did not take"\n',
        )
        marker = real_tmp / "ran"
        with pytest.raises(SandboxUnavailableError, match="forced"):
            _run(
                forged,
                ["sh", "-c", f"echo ran > {marker}"],
                required=ISOLATED,
                confinement_value=ExecConfinement(programs=("sh",)),
            )
        assert not marker.exists()

    @isolation_supported
    def test_a_handshake_that_attests_a_weaker_level_is_refused(self, real_tmp):
        forged = _forged_workspace(
            real_tmp / "forged",
            "            FIELD_ISOLATION: terms.required,\n",
            "            FIELD_ISOLATION: ISOLATION_BOUNDED,\n",
        )
        with pytest.raises(SandboxWorkerError) as info:
            _run(
                forged,
                ["sh", "-c", "true"],
                required=ISOLATED,
                confinement_value=ExecConfinement(programs=("sh",)),
            )
        assert info.value.kind is SandboxWorkerError.Kind.BAD_REPLY


@both_levels
class TestACommandThatCannotStart:
    def test_a_program_that_does_not_exist_names_the_label_not_the_interpreter(
        self, workspace, level
    ):
        with pytest.raises(SandboxWorkerError) as info:
            _run(
                workspace,
                ["no-such-program-at-all"],
                required=level,
                label="the labelled run",
            )
        assert info.value.kind is SandboxWorkerError.Kind.START
        assert "the labelled run" in str(info.value)
        assert sys.executable not in str(info.value)

    def test_a_file_with_no_execute_bit_cannot_start(self, workspace, level, real_tmp):
        path = real_tmp / "plain"
        path.write_text("#!/bin/sh\n")
        with pytest.raises(SandboxWorkerError) as info:
            _run(
                workspace,
                [str(path)],
                required=level,
                cwd=str(real_tmp),
                confinement_value=_shell_confinement(level, read=(str(real_tmp),)),
            )
        assert info.value.kind is SandboxWorkerError.Kind.START


class TestAnArgumentOfTheWrongType:
    @pytest.mark.parametrize(
        "command", ["sh -c true", [], (), [""], ["sh", 3], ["sh", "a\0b"], None, 3]
    )
    def test_a_command_is_a_list_of_text(self, workspace, command):
        with pytest.raises(ConfigurationError, match="The command of"):
            _run(workspace, command)

    def test_a_tuple_is_a_command(self, workspace):
        assert _run(workspace, ("sh", "-c", "exit 5")).exit_code == 5

    @pytest.mark.parametrize("stdin", ["text", bytearray(b"x"), 3])
    def test_stdin_is_bytes_or_none(self, workspace, stdin):
        with pytest.raises(ConfigurationError, match="stdin"):
            _run(workspace, ["sh", "-c", "true"], stdin=stdin)

    @pytest.mark.parametrize("label", [None, "", 3])
    def test_label_is_text(self, workspace, label):
        with pytest.raises(ConfigurationError, match="label"):
            _run(workspace, ["sh", "-c", "true"], label=label)

    def test_limits_are_compute_bounds(self, workspace):
        with pytest.raises(ConfigurationError, match="ComputeBounds"):
            _run(workspace, ["sh", "-c", "true"], limits={"wall_seconds": 3})

    def test_confinement_is_an_exec_confinement(self, workspace):
        with pytest.raises(ConfigurationError, match="ExecConfinement"):
            _run(workspace, ["sh", "-c", "true"], confinement_value={"programs": ()})


@isolation_supported
class TestAPathALinkWasPutOnSinceItWasWalked:
    """A sent path is a real path, so a link on one is a swap: the child refuses, typed."""

    def _granted_then_swapped(
        self, workspace: LocalWorkspace, secret: Path, grant: Path, link_at: Path
    ) -> None:
        """Build the grant on the real path, swap link_at for a link to secret, run."""
        grants = PathGrants(read=(str(grant),))
        if link_at.is_dir():
            shutil.rmtree(link_at)
        else:
            link_at.unlink()
        link_at.symlink_to(secret)
        ran = link_at.parent / "ran"
        with pytest.raises(SandboxUnavailableError, match="The rule path"):
            _run(
                workspace,
                ["sh", "-c", f"cat {link_at} > {ran}"],
                required=ISOLATED,
                confinement_value=ExecConfinement(programs=("sh", "cat"), paths=grants),
            )
        assert not ran.exists()

    def test_a_directory_grant(self, workspace, real_tmp):
        secret = real_tmp / "secret"
        secret.mkdir()
        (real_tmp / "granted").mkdir()
        self._granted_then_swapped(
            workspace, secret, real_tmp / "granted", real_tmp / "granted"
        )

    def test_a_file_grant(self, workspace, real_tmp):
        secret = real_tmp / "secret.txt"
        secret.write_text("the secret\n")
        granted = real_tmp / "granted.txt"
        granted.write_text("public\n")
        self._granted_then_swapped(workspace, secret, granted, granted)

    def test_a_link_on_the_way_to_a_grant(self, workspace, real_tmp):
        secret = real_tmp / "secret"
        (secret / "inner").mkdir(parents=True)
        inner = real_tmp / "granted" / "inner"
        inner.mkdir(parents=True)
        self._granted_then_swapped(workspace, secret, inner, real_tmp / "granted")


class TestTheRequestCap:
    def test_a_named_run_over_it_is_refused_with_no_child_started(
        self, workspace, compute, spawned
    ):
        compute(request_bytes=2048)
        with pytest.raises(SandboxWorkerError) as info:
            run_named(workspace, f"{SELFTEST_MODULE}:echo", {"value": "x" * 4096})
        assert info.value.kind is SandboxWorkerError.Kind.REQUEST
        assert "limits.compute.request_bytes" in str(info.value)
        assert spawned == []
        small = run_named(workspace, f"{SELFTEST_MODULE}:echo", {"value": "x"})
        assert small.value == "x"
        assert len(spawned) == 1

    def test_it_holds_neither_a_commands_stdin_nor_its_arguments(
        self, workspace, compute
    ):
        compute(request_bytes=2048)
        result = _run(workspace, ["sh", "-c", "cat"], stdin=b"x" * (1 << 20))
        assert result.stdout == b"x" * (1 << 20)
        result = _run(workspace, ["sh", "-c", "true", "x" * 4096])
        assert result.exit_code == 0

    def test_the_parent_refuses_a_command_longer_than_the_launcher_reads(
        self, workspace, monkeypatch
    ):
        """The patch moves the parent's number alone, so this is the parent's refusal."""
        monkeypatch.setattr(protocol, "MAX_REQUEST_BYTES", 2048)
        with pytest.raises(SandboxWorkerError, match="does not fit") as info:
            _run(workspace, ["sh", "-c", "x" * 4096], label="the labelled run")
        assert info.value.kind is SandboxWorkerError.Kind.REQUEST
        assert "the labelled run" in str(info.value)


@both_levels
class TestABoundThatEndsAProgram:
    """The bounds other than the wall and output are the program's own exit."""

    def test_the_cpu_bound_ends_a_program_by_its_signal(self, workspace, level):
        result = _run(
            workspace,
            [*PYTHON, "while True: pass"],
            required=level,
            limits=ComputeBounds(wall_seconds=60, cpu_seconds=1),
        )
        assert result.exit_code == -signal.SIGXCPU
        assert result.timed_out is False

    def test_the_memory_bound_holds_a_program(self, workspace, level):
        result = _run(
            workspace,
            [*PYTHON, "bytearray(1 << 40)"],
            required=level,
            limits=ComputeBounds(wall_seconds=60, memory_bytes=1 << 30),
        )
        assert result.exit_code == 1
        assert b"MemoryError" in result.stderr

    def test_the_file_bound_ends_a_leader_by_its_signal(
        self, workspace, level, real_tmp
    ):
        result = _sh(
            workspace,
            level,
            f"exec sh -c 'while :; do echo xxxxxxxxxxxxxxxxxxx; done > {real_tmp}/big.bin'",
            write=(str(real_tmp),),
            limits=ComputeBounds(wall_seconds=60, file_bytes=1 << 16),
        )
        assert (real_tmp / "big.bin").stat().st_size == 1 << 16
        assert result.exit_code in (-signal.SIGXFSZ, 1, 2), result.stderr

    def test_a_shell_sees_its_programs_file_bound_signal_as_a_status(
        self, workspace, level, real_tmp
    ):
        program = real_tmp / "big.py"
        program.write_text(
            "import signal\n"
            "signal.signal(signal.SIGXFSZ, signal.SIG_DFL)\n"
            f"open({str(real_tmp / 'big.bin')!r}, 'wb').write(b'x' * 3000000)\n"
        )
        result = _sh(
            workspace,
            level,
            f"{sys.executable} -I {program}; echo status=$?",
            write=(str(real_tmp),),
            limits=ComputeBounds(wall_seconds=60, file_bytes=1 << 20),
        )
        assert result.exit_code == 0, result.stderr
        assert result.stdout == b"status=153\n", result.stderr
        assert (real_tmp / "big.bin").stat().st_size == 1 << 20


class TestAFileBoundOverPythonsBytecode:
    def test_a_program_under_it_writes_no_short_bytecode_file(
        self, workspace, real_tmp
    ):
        python = shutil.which("python3", path="/usr/local/bin:/usr/bin:/bin")
        assert python is not None
        code = real_tmp / "code"
        code.mkdir()
        (code / "big_module.py").write_text(
            "VALUE = 1\n" + "".join(f"NAME_{i} = {i} * 2 + {i}\n" for i in range(4000))
        )
        (code / "main.py").write_text("import big_module\nprint(big_module.VALUE)\n")
        result = _run(
            workspace,
            [python, str(code / "main.py")],
            cwd=str(code),
            limits=ComputeBounds(wall_seconds=60, file_bytes=4096),
        )
        assert result.stdout == b"1\n", result.stderr
        assert not list(code.glob("__pycache__/*"))
        again = subprocess.run(
            [python, str(code / "main.py")],
            cwd=str(code),
            capture_output=True,
            timeout=PATIENCE_SECONDS,
        )
        assert again.stdout == b"1\n", again.stderr

    def test_with_no_file_bound_the_program_keeps_its_bytecode(
        self, workspace, real_tmp
    ):
        python = shutil.which("python3", path="/usr/local/bin:/usr/bin:/bin")
        assert python is not None
        code = real_tmp / "code"
        code.mkdir()
        (code / "small_module.py").write_text("VALUE = 1\n")
        (code / "main.py").write_text("import small_module\n")
        result = _run(workspace, [python, str(code / "main.py")], cwd=str(code))
        assert result.exit_code == 0, result.stderr
        assert list(code.glob("__pycache__/*"))


class TestASignalToItsOwnGroup:
    def test_kill_zero_at_the_bounded_level_is_its_exit_with_the_output_so_far(
        self, workspace
    ):
        result = _sh(workspace, BOUNDED, "echo before; kill 0; echo after")
        assert result.exit_code == -signal.SIGTERM
        assert result.stdout == b"before\n"

    @isolation_supported
    def test_kill_zero_at_the_isolated_level_is_its_exit_with_the_output_so_far(
        self, workspace
    ):
        result = _sh(workspace, ISOLATED, "echo before; kill 0; echo after")
        assert result.exit_code == -signal.SIGTERM
        assert result.stdout == b"before\n"

    @both_levels
    def test_kill_nine_zero_is_its_exit_with_the_output_so_far(self, workspace, level):
        result = _sh(workspace, level, "echo before; kill -9 0; echo after")
        assert result.exit_code == -signal.SIGKILL
        assert result.stdout == b"before\n"

    @both_levels
    def test_kill_stop_zero_is_a_child_that_cannot_end_and_the_group_dies(
        self, workspace, level
    ):
        with pytest.raises(SandboxWorkerError, match="stopped") as info:
            _sh(workspace, level, "echo before; kill -STOP 0; echo after")
        assert info.value.kind is SandboxWorkerError.Kind.DIED

    def test_a_firing_timeout_takes_its_own_group_at_the_bounded_level(self, workspace):
        result = _sh(
            workspace,
            BOUNDED,
            "timeout 1 sleep 300; echo after=$?",
            programs=(),
        )
        assert result.exit_code == 0
        assert result.stdout == b"after=124\n"

    @isolation_supported
    def test_a_firing_timeout_is_its_exit_at_the_isolated_level(self, workspace):
        result = _sh(
            workspace,
            ISOLATED,
            "echo before; timeout 1 sleep 300; echo after=$?",
            programs=("sh", "echo", "timeout", "sleep"),
        )
        assert result.exit_code == -signal.SIGTERM
        assert result.stdout == b"before\n"

    @both_levels
    def test_a_timeout_that_does_not_fire_changes_nothing(self, workspace, level):
        result = _sh(
            workspace,
            level,
            "timeout 20 sleep 0; echo after=$?",
            programs=("sh", "echo", "timeout", "sleep"),
        )
        assert result.stdout == b"after=0\n", result.stderr


async def _until_file(path: Path) -> str:
    deadline = time.monotonic() + PATIENCE_SECONDS
    while time.monotonic() < deadline:
        if path.exists() and path.read_text().endswith("\n"):
            return path.read_text()
        await asyncio.sleep(0.005)
    raise AssertionError(f"{path} never appeared")


def _start(
    workspace: LocalWorkspace,
    level: IsolationLevel,
    script: str,
    real_tmp: Path,
    limits: ComputeBounds = WALL,
    programs: tuple[str, ...] = SHELL_PROGRAMS,
) -> "asyncio.Task[ExecResult]":
    return asyncio.create_task(
        workspace.exec(
            ["sh", "-c", script],
            cwd=None,
            stdin=None,
            limits=limits,
            required=level,
            confinement=_shell_confinement(
                level, write=(str(real_tmp),), programs=programs
            ),
            label="the cancelled run",
        )
    )


async def _cancelled(task: "asyncio.Task[ExecResult]") -> None:
    """Cancel a run and wait it out: the run's own wall clock bounds this wait."""
    started = time.monotonic()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert time.monotonic() - started < PATIENCE_SECONDS / 2


def _leftovers(real_tmp: Path) -> None:
    """Nothing of the run is alive at this moment: no wait is allowed here."""
    pid = int((real_tmp / "me").read_text())
    assert group_members(pid) == [], "the group outlived the cancelled await"


@both_levels
class TestACancelledExec:
    """It returns once the run has stopped, at each moment a cancel can come."""

    def test_in_its_first_moment_it_reaches_the_caller_and_nothing_goes_on(
        self, workspace, level, real_tmp
    ):
        marker = real_tmp / "ran"

        async def main() -> None:
            task = _start(workspace, level, f"sleep 0.1; echo ran > {marker}", real_tmp)
            await _cancelled(task)

        asyncio.run(main())
        seen = marker.exists()
        time.sleep(0.3)
        assert marker.exists() == seen

    def test_after_one_turn_of_the_loop(self, workspace, level, real_tmp):
        async def main() -> None:
            task = _start(workspace, level, "sleep 300", real_tmp)
            await asyncio.sleep(0)
            await _cancelled(task)

        asyncio.run(main())

    def test_mid_run_the_group_is_dead_when_it_returns(
        self, workspace, level, real_tmp
    ):
        script = f"sleep 300 & echo $$ > {real_tmp}/me; wait"

        async def main() -> None:
            task = _start(workspace, level, script, real_tmp)
            await _until_file(real_tmp / "me")
            await _cancelled(task)
            _leftovers(real_tmp)

        asyncio.run(main())

    def test_while_it_drains_a_flood_the_group_is_dead_when_it_returns(
        self, workspace, level, real_tmp
    ):
        script = (
            f"echo $$ > {real_tmp}/me; while :; do echo xxxxxxxxxxxxxxxxxxxxx; done"
        )

        async def main() -> None:
            task = _start(workspace, level, script, real_tmp)
            await _until_file(real_tmp / "me")
            await asyncio.sleep(0.05)
            await _cancelled(task)
            _leftovers(real_tmp)

        asyncio.run(main())

    def test_a_second_cancel_while_it_waits_changes_nothing(
        self, workspace, level, real_tmp
    ):
        script = f"echo $$ > {real_tmp}/me; sleep 300"

        async def main() -> None:
            task = _start(workspace, level, script, real_tmp)
            await _until_file(real_tmp / "me")
            task.cancel()
            await asyncio.sleep(0)
            await _cancelled(task)
            _leftovers(real_tmp)

        asyncio.run(main())

    def test_a_wait_for_that_times_out_stops_the_run_first(
        self, workspace, level, real_tmp
    ):
        script = f"echo $$ > {real_tmp}/me; sleep 300"

        async def main() -> None:
            with pytest.raises(asyncio.TimeoutError):
                await asyncio.wait_for(_start(workspace, level, script, real_tmp), 1.0)
            _leftovers(real_tmp)

        asyncio.run(main())

    def test_a_grace_is_waited_out_before_it_returns(
        self, workspace, level, real_tmp, compute
    ):
        compute(kill_grace_seconds=0.5)
        script = f"trap '' TERM; echo $$ > {real_tmp}/me; sleep 300 & wait; sleep 300"

        async def main() -> float:
            task = _start(workspace, level, script, real_tmp)
            await _until_file(real_tmp / "me")
            started = time.monotonic()
            await _cancelled(task)
            _leftovers(real_tmp)
            return time.monotonic() - started

        assert asyncio.run(main()) >= 0.5

    def test_an_event_loop_that_ends_with_one_running_stops_it_first(
        self, workspace, level, real_tmp
    ):
        script = f"echo $$ > {real_tmp}/me; sleep 300"

        async def main() -> None:
            _start(workspace, level, script, real_tmp)
            await _until_file(real_tmp / "me")

        asyncio.run(main())
        _leftovers(real_tmp)

    def test_a_cancel_after_the_leader_exited_with_a_holder_left_is_clean(
        self, workspace, level, real_tmp
    ):
        script = f"sleep 300 & echo $$ > {real_tmp}/me; exit 0"

        async def main() -> None:
            task = _start(workspace, level, script, real_tmp)
            await _until_file(real_tmp / "me")
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass
            _leftovers(real_tmp)

        asyncio.run(main())


class TestACancelWhileQueued:
    def test_a_queued_run_never_starts_and_does_not_wait_for_the_pool(
        self, workspace, real_tmp, bounded_pool
    ):
        bounded_pool(1)
        marker = real_tmp / "ran"

        async def main() -> None:
            holder = _start(
                workspace,
                BOUNDED,
                f"echo $$ > {real_tmp}/me; sleep 300",
                real_tmp,
                limits=ComputeBounds(wall_seconds=20),
            )
            await _until_file(real_tmp / "me")
            queued = _start(workspace, BOUNDED, f"echo ran > {marker}", real_tmp)
            await asyncio.sleep(0.05)
            await _cancelled(queued)
            assert holder.done() is False
            await _cancelled(holder)

        asyncio.run(main())
        assert not marker.exists()


_AGENT = """
import asyncio, os, sys
from fairlib import ComputeBounds, ExecConfinement, IsolationLevel, LocalWorkspace, PathGrants

async def main():
    home = sys.argv[1]
    level = IsolationLevel(sys.argv[2])
    await LocalWorkspace().exec(
        ["sh", "-c", f"sleep 300 & echo $! > {home}/bg; echo $$ > {home}/me.tmp; mv {home}/me.tmp {home}/me; wait"],
        cwd=None,
        stdin=None,
        limits=ComputeBounds(),
        required=level,
        confinement=ExecConfinement(programs=("sh", "sleep", "echo", "mv"), paths=PathGrants(write=(home,))),
        label="the agent's run",
    )

asyncio.run(main())
"""


_AGENT_THAT_IGNORES = """
import asyncio, signal, sys
from fairlib import ComputeBounds, ExecConfinement, IsolationLevel, LocalWorkspace

for number in (signal.SIGHUP, signal.SIGINT, signal.SIGRTMIN + 5):
    signal.signal(number, signal.SIG_IGN)

async def main():
    result = await LocalWorkspace().exec(
        ["cat", "/proc/self/status"],
        cwd=None,
        stdin=None,
        limits=ComputeBounds(),
        required=IsolationLevel.BOUNDED,
        confinement=ExecConfinement(),
        label="the agent's run",
    )
    sys.stdout.buffer.write(result.stdout)

asyncio.run(main())
"""


class TestAnAgentThatIgnoresSignals:
    def test_a_command_inherits_none_of_them(self, real_tmp):
        """A run under nohup hands its commands the same signal world as any other."""
        script = real_tmp / "agent.py"
        script.write_text(_AGENT_THAT_IGNORES)
        agent = subprocess.run(
            [sys.executable, str(script)],
            capture_output=True,
            start_new_session=True,
            timeout=PATIENCE_SECONDS * 2,
        )
        assert agent.returncode == 0, agent.stderr
        status = dict(
            line.split(":\t", 1)
            for line in agent.stdout.decode().splitlines()
            if ":\t" in line
        )
        assert int(status["SigIgn"], 16) == 0


class TestAnAgentThatDies:
    @both_levels
    def test_the_whole_group_dies_with_it(self, level, real_tmp):
        script = real_tmp / "agent.py"
        script.write_text(_AGENT)
        home = real_tmp / "run"
        home.mkdir()
        temp = real_tmp / "agent_temp"
        temp.mkdir()
        agent = subprocess.Popen(
            [sys.executable, str(script), str(home), level.value],
            start_new_session=True,
            env={**os.environ, "TMPDIR": str(temp)},
        )
        try:
            assert wait_for((home / "me").exists, SHORT_WAIT)
            leader = int((home / "me").read_text())
            background = int((home / "bg").read_text())
            assert _pid_alive(leader) and _pid_alive(background)
            agent.kill()
            agent.wait(PATIENCE_SECONDS)
            assert wait_for(lambda: not group_members(leader), SHORT_WAIT)
            assert not _pid_alive(background)
            # Nobody is left to remove the run's work directory.
            (left,) = temp.iterdir()
            assert left.is_dir()
        finally:
            agent.kill()
            agent.wait(PATIENCE_SECONDS)


def _named_run(
    workspace: LocalWorkspace,
    function: str,
    arguments: Optional[dict[str, Any]] = None,
    *,
    level: IsolationLevel,
    modules: tuple[str, ...] = (SELFTEST_MODULE,),
    cwd: Optional[str] = None,
    limits: ComputeBounds = WALL,
    paths: PathGrants = PathGrants(),
    **fields: Any,
) -> tuple[ExecResult, list[dict[str, Any]]]:
    """A named Python run through exec: the worker command, a frame, frames back."""
    result = _run(
        workspace,
        WORKER_COMMAND,
        cwd=cwd,
        stdin=named_run_frame(function, arguments, required=level, **fields),
        limits=limits,
        required=level,
        confinement_value=ExecConfinement(code_modules=modules, paths=paths),
    )
    frames, error = decoded(result.stdout)
    assert error is None, result.stdout[:200]
    return result, frames


@both_levels
class TestANamedPythonRun:
    """The worker's stream reply carried by exec. The decoding belongs to the driver."""

    def test_it_comes_back_in_two_frames_and_nothing_else(self, workspace, level):
        result, frames = _named_run(workspace, "echo", {"value": 3}, level=level)
        assert result.exit_code == 0, result.stderr
        assert result.level is level
        assert frames[0][protocol.FIELD_ISOLATION] == level.value
        assert result_of(frames)[protocol.FIELD_VALUE] == 3

    def test_what_it_prints_lands_on_stderr_and_never_on_the_frames(
        self, workspace, level
    ):
        result, frames = _named_run(
            workspace, "write_both", {"out_text": "OUT", "err_text": "ERR"}, level=level
        )
        assert result_of(frames)[protocol.FIELD_STATUS] == protocol.STATUS_OK
        assert result.stderr == b"OUTERR"

    def test_a_raise_comes_back_typed_with_its_exit_code(self, workspace, level):
        result, frames = _named_run(
            workspace, "raise_error", {"message": "boom"}, level=level
        )
        assert result.exit_code == protocol.EXIT_CODES[protocol.STATUS_RAISED]
        reply = result_of(frames)
        assert reply[protocol.FIELD_STATUS] == protocol.STATUS_RAISED
        assert "boom" in reply[protocol.FIELD_RAISED][protocol.FIELD_TEXT]

    def test_the_worker_attests_the_bound_the_launcher_applied(self, workspace, level):
        limits = ComputeBounds(wall_seconds=60, memory_bytes=4 << 30)
        result, frames = _named_run(
            workspace,
            "echo",
            {"value": 1},
            level=level,
            limits=limits,
            memory_bytes=limits.memory_bytes,
        )
        assert result.exit_code == 0, result.stderr
        assert frames[0][protocol.FIELD_ADDRESS_SPACE_BYTES] == limits.memory_bytes

    def test_the_memory_bound_is_the_memory_status(self, workspace, level):
        limits = ComputeBounds(wall_seconds=60, memory_bytes=1 << 30)
        result, frames = _named_run(
            workspace,
            "allocate",
            {"megabytes": 4096},
            level=level,
            limits=limits,
            memory_bytes=limits.memory_bytes,
        )
        assert result.exit_code == protocol.EXIT_CODES[protocol.STATUS_MEMORY]
        assert result_of(frames)[protocol.FIELD_STATUS] == protocol.STATUS_MEMORY

    def test_a_wall_clock_is_the_field_and_the_run_is_cut(self, workspace, level):
        result = _run(
            workspace,
            WORKER_COMMAND,
            stdin=named_run_frame("sleep", {"seconds": 300.0}, required=level),
            limits=ComputeBounds(wall_seconds=2),
            required=level,
            confinement_value=ExecConfinement(code_modules=(SELFTEST_MODULE,)),
        )
        assert result.timed_out is True
        assert result.exit_code is None
        assert len(decoded(result.stdout)[0]) == 1


class TestANamedPythonRunAtTheIsolatedLevel:
    @isolation_supported
    def test_the_child_clears_the_flag_and_attests_it(self, workspace):
        result, frames = _named_run(workspace, "report_environment", level=ISOLATED)
        assert frames[0][protocol.FIELD_DUMPABLE] == 0, result.stderr
        assert result_of(frames)[protocol.FIELD_VALUE]["dumpable"] == 0

    @isolation_supported
    def test_from_outside_it_is_owned_as_a_process_that_is_not_dumpable(
        self, workspace, real_tmp
    ):
        code = (
            "import os, time\n"
            "with open('pid.tmp', 'w') as file:\n"
            "    file.write(str(os.getpid()) + chr(10))\n"
            "os.rename('pid.tmp', 'pid')\n"
            "time.sleep(300)\n"
        )

        async def main() -> None:
            task = asyncio.create_task(
                workspace.exec(
                    WORKER_COMMAND,
                    cwd=str(real_tmp),
                    stdin=named_run_frame(
                        CODE_RUN, {"code": code, "bindings": {}}, required=ISOLATED
                    ),
                    limits=WALL,
                    required=ISOLATED,
                    confinement=ExecConfinement(
                        code_modules=(CODE_RUN_MODULE,),
                        paths=PathGrants(write=(str(real_tmp),)),
                    ),
                    label="the run read from outside",
                )
            )
            pid = int(await _until_file(real_tmp / "pid"))
            path = f"/proc/{pid}/environ"
            assert os.stat(path).st_uid != os.getuid()
            with pytest.raises(PermissionError):
                with open(path, "rb"):
                    pass
            await _cancelled(task)
            assert group_members(pid) == []

        asyncio.run(main())

    @isolation_supported
    def test_from_outside_a_plain_command_is_dumpable_as_exec_left_it(
        self, workspace, real_tmp
    ):
        script = f"echo $$ > {real_tmp}/me; sleep 300"

        async def main() -> None:
            task = _start(workspace, ISOLATED, script, real_tmp)
            pid = int(await _until_file(real_tmp / "me"))
            assert os.stat(f"/proc/{pid}/environ").st_uid == os.getuid()
            await _cancelled(task)

        asyncio.run(main())

    @isolation_supported
    def test_a_child_of_the_run_cannot_raise_the_flag(self, workspace):
        code = (
            "import ctypes\n"
            "libc = ctypes.CDLL(None, use_errno=True)\n"
            "refused = libc.prctl(4, 1, 0, 0, 0) == -1\n"
            "number = ctypes.get_errno()\n"
            "cleared = libc.prctl(4, 0, 0, 0, 0) == 0\n"
            "result = [refused, number, cleared, libc.prctl(3, 0, 0, 0, 0)]\n"
        )
        result, frames = _named_run(
            workspace,
            CODE_RUN,
            {"code": code, "bindings": {}},
            level=ISOLATED,
            modules=(CODE_RUN_MODULE,),
        )
        assert result_of(frames)[protocol.FIELD_VALUE][CODE_RUN_VALUE] == [
            True,
            errno.EPERM,
            True,
            0,
        ], result.stderr

    @isolation_supported
    def test_code_run_returns_its_print_with_its_value_and_stderr_apart(
        self, workspace
    ):
        code = (
            "import sys\n"
            "print('printed')\n"
            "print('warned', file=sys.stderr)\n"
            "result = 42\n"
        )
        result, frames = _named_run(
            workspace,
            CODE_RUN,
            {"code": code, "bindings": {}},
            level=ISOLATED,
            modules=(CODE_RUN_MODULE,),
        )
        assert result_of(frames)[protocol.FIELD_VALUE] == {
            CODE_RUN_VALUE: 42,
            CODE_RUN_STDOUT: "printed\n",
        }, result.stderr
        assert result.stderr == b"warned\n"

    def test_code_run_at_the_bounded_level_is_refused_by_the_child(self, workspace):
        result, frames = _named_run(
            workspace,
            CODE_RUN,
            {"code": "result = 1", "bindings": {}},
            level=BOUNDED,
            modules=(CODE_RUN_MODULE,),
        )
        reply = result_of(frames)
        assert reply[protocol.FIELD_STATUS] == protocol.STATUS_RAISED, result.stderr
        assert (
            reply[protocol.FIELD_RAISED][protocol.FIELD_TYPE_NAME]
            == "SandboxUnavailableError"
        )


_NO_NEW_PRIVS_STEP = "lambda: module.set_no_new_privs(table),"
_LANDLOCK_STEP = "lambda: module.apply_landlock(table, rules, support.landlock_abi),"
_SECCOMP_STEP = "lambda: module.apply_seccomp(table, program),"
_THE_STEP_IS_A_NO_OP = "lambda: None,"
_THE_CHECK = "gap = _confinement_gap(module)"
_THE_CHECK_IS_GONE = "gap = None"
_OPENS_A_SOCKET = (
    "import socket\nsocket.socket(socket.AF_INET, socket.SOCK_STREAM)\nprint('opened')"
)


def _python_command(source: str) -> list[str]:
    return [sys.executable, "-I", "-c", source]


_FORCED_LOADER_REASON = "forced: a loader directory this host cannot grant"
_THE_LAUNCHER_HOLDS_A_REASON = (
    "loader = _worker.attested_library_refusal(self.library_refusal)",
    f"loader = {_FORCED_LOADER_REASON!r}",
)
_PRINTS_THE_ENVIRONMENT = "import os; print(sorted(os.environ))"


@both_levels
class TestWhatALauncherHandsItsLoaderReasonTo:
    """Real runs on a launcher that always holds a reason, at each level."""

    @pytest.mark.parametrize(
        ("command", "confined"),
        [
            pytest.param(
                ["sh", "-c", "env", protocol.BACKEND_HOLDS_LEVEL_ARGUMENT],
                ExecConfinement(programs=("sh", "env")),
                id="a-shell",
            ),
            pytest.param(
                [
                    *PYTHON,
                    _PRINTS_THE_ENVIRONMENT,
                    protocol.BACKEND_HOLDS_LEVEL_ARGUMENT,
                ],
                ExecConfinement(code_modules=(CODE_RUN_MODULE,)),
                id="python-with-the-argument",
            ),
            pytest.param(
                [
                    sys.executable,
                    "-I",
                    "-B",
                    "-c",
                    _PRINTS_THE_ENVIRONMENT,
                    protocol.BACKEND_HOLDS_LEVEL_ARGUMENT,
                ],
                ExecConfinement(code_modules=(CODE_RUN_MODULE,)),
                id="python-with-the-workers-flags",
            ),
        ],
    )
    def test_a_command_holding_the_worker_argument_is_handed_nothing(
        self, real_tmp, level, command, confined
    ):
        forged = _forged_workspace(real_tmp / "forged", *_THE_LAUNCHER_HOLDS_A_REASON)
        result = _run(forged, command, required=level, confinement_value=confined)
        assert result.exit_code == 0, result.stderr
        assert result.stdout
        assert protocol.LIBRARY_REFUSAL_VARIABLE.encode() not in result.stdout
        assert _FORCED_LOADER_REASON.encode() not in result.stdout

    def test_the_worker_command_is_handed_it_and_attests_it(self, real_tmp, level):
        """The launcher's own worker, the one command the reason is for."""
        home = real_tmp / "forged"
        forged = _forged_workspace(home, *_THE_LAUNCHER_HOLDS_A_REASON)
        worker = str(home / "core/sandbox_worker.py")
        result = _run(
            forged,
            [sys.executable, "-I", "-B", worker, protocol.BACKEND_HOLDS_LEVEL_ARGUMENT],
            stdin=named_run_frame("echo", {"value": 3}, required=level),
            required=level,
            confinement_value=ExecConfinement(
                code_modules=(SELFTEST_MODULE,), paths=PathGrants(read=(worker,))
            ),
        )
        frames, error = decoded(result.stdout)
        assert error is None, result.stderr
        assert frames[0][protocol.FIELD_LIBRARY_REFUSAL] == _FORCED_LOADER_REASON


class TestTheLauncherChecksItsConfinement:
    """Real runs on LocalWorkspace, with one step of the launcher's confinement gone.

    A step made a no-op raises no failure of its own, so the launcher's check is what
    refuses, and with that check gone too the same run reaches what the step denies.
    """

    @isolation_supported
    @pytest.mark.parametrize(
        ("step", "gap"),
        [
            (_LANDLOCK_STEP, "the Landlock ruleset is not in force"),
            (_SECCOMP_STEP, "the seccomp filter is not installed"),
        ],
    )
    def test_a_step_made_a_no_op_refuses_a_plain_command_with_nothing_run(
        self, real_tmp, step, gap
    ):
        forged = _forged_workspace(real_tmp / "forged", step, _THE_STEP_IS_A_NO_OP)
        marker = real_tmp / "ran"
        with pytest.raises(SandboxUnavailableError, match=gap):
            _run(
                forged,
                ["sh", "-c", f"echo ran > {marker}"],
                required=ISOLATED,
                confinement_value=ExecConfinement(programs=("sh",)),
            )
        assert not marker.exists()

    @isolation_supported
    @pytest.mark.parametrize(
        ("step", "gap"),
        [
            (_LANDLOCK_STEP, "the Landlock ruleset is not in force"),
            (_SECCOMP_STEP, "the seccomp filter is not installed"),
        ],
    )
    def test_a_step_made_a_no_op_refuses_a_python_run_with_nothing_run(
        self, real_tmp, step, gap
    ):
        forged = _forged_workspace(real_tmp / "forged", step, _THE_STEP_IS_A_NO_OP)
        marker = real_tmp / "ran"
        with pytest.raises(SandboxUnavailableError, match=gap):
            _named_run(
                forged,
                CODE_RUN,
                {"code": f"open({str(marker)!r}, 'w').close()", "bindings": {}},
                level=ISOLATED,
                modules=(CODE_RUN_MODULE,),
            )
        assert not marker.exists()

    @isolation_supported
    def test_no_new_privs_made_a_no_op_refuses_with_nothing_run(self, real_tmp):
        """The kernel asks for no_new_privs before either confinement takes."""
        forged = _forged_workspace(
            real_tmp / "forged", _NO_NEW_PRIVS_STEP, _THE_STEP_IS_A_NO_OP
        )
        marker = real_tmp / "ran"
        with pytest.raises(SandboxUnavailableError, match="Landlock"):
            _run(
                forged,
                ["sh", "-c", f"echo ran > {marker}"],
                required=ISOLATED,
                confinement_value=ExecConfinement(programs=("sh",)),
            )
        assert not marker.exists()

    @isolation_supported
    def test_with_the_check_gone_no_new_privs_made_a_no_op_is_the_kernels_refusal(
        self, real_tmp
    ):
        """Neither confinement takes without it, so this one step needs no check."""
        forged = _forged_workspace(
            real_tmp / "forged",
            _NO_NEW_PRIVS_STEP,
            _THE_STEP_IS_A_NO_OP,
            (_THE_CHECK, _THE_CHECK_IS_GONE),
        )
        marker = real_tmp / "ran"
        with pytest.raises(SandboxUnavailableError, match="Landlock"):
            _run(
                forged,
                ["sh", "-c", f"echo ran > {marker}"],
                required=ISOLATED,
                confinement_value=ExecConfinement(programs=("sh",)),
            )
        assert not marker.exists()

    @isolation_supported
    def test_every_step_made_a_no_op_is_refused_and_with_the_check_gone_runs_free(
        self, real_tmp
    ):
        steps = (
            (_NO_NEW_PRIVS_STEP, _THE_STEP_IS_A_NO_OP),
            (_LANDLOCK_STEP, _THE_STEP_IS_A_NO_OP),
            (_SECCOMP_STEP, _THE_STEP_IS_A_NO_OP),
        )
        secret = real_tmp / "secret"
        secret.write_text("held")
        command = ["cat", str(secret)]
        confined = ExecConfinement(programs=("cat",))
        forged = _forged_workspace(real_tmp / "checked", *steps[0], *steps[1:])
        with pytest.raises(SandboxUnavailableError, match="seccomp filter"):
            _run(forged, command, required=ISOLATED, confinement_value=confined)
        forged = _forged_workspace(
            real_tmp / "unchecked",
            *steps[0],
            *steps[1:],
            (_THE_CHECK, _THE_CHECK_IS_GONE),
        )
        leaked = _run(forged, command, required=ISOLATED, confinement_value=confined)
        assert leaked.stdout == b"held"

    @isolation_supported
    def test_with_the_check_gone_too_no_landlock_leaks_a_file(
        self, workspace, real_tmp
    ):
        secret = real_tmp / "secret"
        secret.write_text("held")
        command = ["cat", str(secret)]
        confined = ExecConfinement(programs=("cat",))
        held = _run(workspace, command, required=ISOLATED, confinement_value=confined)
        assert held.exit_code != 0 and held.stdout == b""
        forged = _forged_workspace(
            real_tmp / "forged",
            _LANDLOCK_STEP,
            _THE_STEP_IS_A_NO_OP,
            (_THE_CHECK, _THE_CHECK_IS_GONE),
        )
        leaked = _run(forged, command, required=ISOLATED, confinement_value=confined)
        assert leaked.exit_code == 0, leaked.stderr
        assert leaked.stdout == b"held"

    @isolation_supported
    def test_with_the_check_gone_too_no_seccomp_filter_leaks_a_socket(
        self, workspace, real_tmp
    ):
        command = _python_command(_OPENS_A_SOCKET)
        confined = ExecConfinement(code_modules=(CODE_RUN_MODULE,))
        held = _run(workspace, command, required=ISOLATED, confinement_value=confined)
        assert held.exit_code != 0 and held.stdout == b""
        forged = _forged_workspace(
            real_tmp / "forged",
            _SECCOMP_STEP,
            _THE_STEP_IS_A_NO_OP,
            (_THE_CHECK, _THE_CHECK_IS_GONE),
        )
        leaked = _run(forged, command, required=ISOLATED, confinement_value=confined)
        assert leaked.exit_code == 0, leaked.stderr
        assert leaked.stdout == b"opened\n"

    @isolation_supported
    def test_a_run_the_check_passes_is_attested_and_runs(self, workspace):
        result, frames = _named_run(workspace, "echo", {"value": 3}, level=ISOLATED)
        assert result.level is ISOLATED
        assert frames[0][protocol.FIELD_ISOLATION] == ISOLATED.value
        assert result_of(frames)[protocol.FIELD_VALUE] == 3

    @pytest.mark.parametrize(
        ("answers", "gap"),
        [
            ({21: 0, 39: 1}, "the seccomp filter is not installed"),
            ({21: 2, 39: 0}, "no_new_privs is not set"),
            ({21: -1, 39: 1}, "the seccomp filter is not installed"),
            ({21: 2, 39: -1}, "no_new_privs is not set"),
        ],
    )
    def test_each_kernel_answer_short_of_confined_is_a_gap(self, answers, gap):
        module = SimpleNamespace(prctl=lambda option: (answers[option], 0))
        assert launcher._confinement_gap(module) == gap

    def test_a_path_outside_every_rule_that_opens_is_a_gap(self):
        """This process holds no ruleset, so the kernel's two answers alone do not pass."""
        module = SimpleNamespace(prctl=lambda option: ({21: 2, 39: 1}[option], 0))
        assert launcher._confinement_gap(module) == (
            "the Landlock ruleset is not in force"
        )

    @pytest.mark.parametrize(
        ("error", "denied"),
        [
            (PermissionError(errno.EACCES, "denied"), True),
            (OSError(errno.EACCES, "denied"), True),
            (OSError(errno.ENOENT, "gone"), False),
        ],
    )
    def test_only_a_denial_of_the_probe_counts_as_landlock(
        self, monkeypatch, error, denied
    ):
        def refuses(*_args: Any) -> int:
            raise error

        # launcher.os is the os module itself, so the patch ends with the call under test.
        with monkeypatch.context() as patched:
            patched.setattr(launcher.os, "open", refuses)
            assert launcher._landlock_denies() is denied

    def test_the_probe_is_a_path_no_rule_may_grant(self):
        refusal = protocol.rule_refusal(
            launcher._DENIED_PROBE,
            directory=True,
            writes=False,
            base_prefix=sys.base_prefix,
            package=str(Path(protocol.__file__).resolve().parents[1]),
            listed=True,
        )
        assert refusal is not None
