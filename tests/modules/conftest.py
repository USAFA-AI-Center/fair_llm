# <NOT_REVIEWED>
# tests/modules/conftest.py
"""Shared infrastructure for the process tests under tests/modules.

The bounded-run tests in security/ and action/tools/ start real child
processes through the shipped worker. Everything they share lives here: the
patience constants, the Linux-only mark, the /proc helpers that watch a
process group die, and the fixtures that record every process a test
starts, put the work directory under the test's own directory, set
limits.compute for one test, give one test a bounded pool of its own, and
give a runner or a manager an isolation probe that refuses the isolated
level, with the mark for the twins that need a host able to confine and
the mark for the tests that need a host able to start a task scope.
Every process a test starts leads its own group and is force-killed when
the test ends; nothing here limits, signals or confines the pytest process.
"""

from __future__ import annotations

import asyncio
import os
import platform
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Callable, Iterator, Mapping, Optional

import pytest

import fairlib.core.config as config_mod
from fairlib.core.interfaces.workspace import AbstractWorkspace
from fairlib.core.managed_workspace import ManagedWorkspace
from fairlib.core.sandbox import BoundedResult, ComputeBounds, Isolation, IsolationLevel
from fairlib.modules.security import bounded_runner, confinement
from fairlib.modules.security.bounded_runner import BoundedRunner
from fairlib.modules.security.local_workspace import LocalWorkspace

# Generous on purpose: a loaded machine must not fail a test that is about
# what happened, not how fast.
PATIENCE_SECONDS = 60.0

# Longer than any test waits, so a process that is still there was not ended
# by its own timer.
OUTLIVES_THE_TEST = PATIENCE_SECONDS * 4

linux_only = pytest.mark.skipif(
    not sys.platform.startswith("linux"),
    reason="bounded runs are verified on Linux only: they need POSIX rlimits, "
    "process groups and /proc",
)

# What this host offers the isolated level, asked once: the probe only asks
# the kernel and changes nothing in the pytest process.
_HOST_SUPPORT = confinement.probe_support()

supported_host_only = pytest.mark.skipif(
    not _HOST_SUPPORT.verified,
    reason="the isolated level needs a verified architecture, Landlock ABI 4 or "
    "later and the seccomp filter mode: " + _HOST_SUPPORT.reason,
)

# Whether this host can start a task scope, asked once: the answer reads the
# environment and the cgroup files only, and starts nothing.
_TASK_SCOPE = bounded_runner._task_scope()

task_scope_only = pytest.mark.skipif(
    isinstance(_TASK_SCOPE, str),
    reason="the task bound needs a user systemd session with the pids "
    f"controller: {_TASK_SCOPE}",
)


def _stat_fields(pid: int) -> Optional[list[str]]:
    """The fields of /proc/pid/stat after the command name: state, ppid, pgrp, ..."""
    try:
        text = Path(f"/proc/{pid}/stat").read_text(encoding="ascii", errors="replace")
    except OSError:
        return None
    return text.rsplit(")", 1)[1].split()


def _fields_say_alive(pid: int, fields: list[str]) -> bool:
    """Whether a process is alive; a zombie is dead only when it has no other task.

    The state is the main thread's, so a process whose main thread has exited
    reads Z while its other threads run, and a dead one its reaper holds has one task.
    """
    if fields[0] != "Z":
        return fields[0] != "X"
    try:
        return len(os.listdir(f"/proc/{pid}/task")) > 1
    except OSError:
        return False


def _pid_alive(pid: int) -> bool:
    fields = _stat_fields(pid)
    return fields is not None and _fields_say_alive(pid, fields)


def _group_members(pgid: int) -> list[int]:
    """Every live process whose process group is pgid."""
    members = []
    for name in os.listdir("/proc"):
        if not name.isdigit():
            continue
        fields = _stat_fields(int(name))
        if (
            fields is not None
            and int(fields[2]) == pgid
            and _fields_say_alive(int(name), fields)
        ):
            members.append(int(name))
    return members


def _wait_gone(pids: list[int], timeout: float = PATIENCE_SECONDS) -> list[int]:
    """Wait until no pid is alive; return the ones still alive at the deadline."""
    deadline = time.monotonic() + timeout
    alive = [pid for pid in pids if _pid_alive(pid)]
    while alive and time.monotonic() < deadline:
        time.sleep(0.05)
        alive = [pid for pid in alive if _pid_alive(pid)]
    return alive


def _wait_group_gone(pgid: int, timeout: float = PATIENCE_SECONDS) -> list[int]:
    deadline = time.monotonic() + timeout
    members = _group_members(pgid)
    while members and time.monotonic() < deadline:
        time.sleep(0.05)
        members = _group_members(pgid)
    return members


def _force_kill(pids: list[int]) -> None:
    for pid in pids:
        try:
            os.kill(pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass


class RunnerWorkspace(LocalWorkspace):
    """A LocalWorkspace on a runner a test built: a forged launcher, or a chosen probe.

    It reaches LocalWorkspace's private fields on purpose. BoundedRunner is nothing an
    adopter holds, so no public argument takes one, and a test that must swap the
    launcher does it here and nowhere else.
    """

    def __init__(self, runner: BoundedRunner) -> None:
        self._runner = runner
        self._isolation = Isolation(
            levels=self._runner.available_levels(), fairlib_inside=True
        )


# The launcher's confinement steps as its source spells them, a step made a
# no-op, and the launcher's check that each step took, with that check gone.
_NO_NEW_PRIVS_STEP = "lambda: module.set_no_new_privs(table),"
_LANDLOCK_STEP = "lambda: module.apply_landlock(table, rules, support.landlock_abi),"
_SECCOMP_STEP = "lambda: module.apply_seccomp(table, program),"
_THE_STEP_IS_A_NO_OP = "lambda: None,"
_THE_CHECK = "gap = _confinement_gap(module)"
_THE_CHECK_IS_GONE = "gap = None"


def forged_launcher(home: Path, *edits: tuple[str, str]) -> str:
    """Copy the launcher, the worker and the confinement module under home, with these edits.

    Each edit's text is in exactly one of the three files. Returns the copied
    launcher's path, for a BoundedRunner a test builds.
    """
    source = Path(confinement.FAIRLIB_ROOT)
    edited = {edit: 0 for edit in edits}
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
    return str(home / "modules/security/sandbox_launcher.py")


def run_named(
    target: "BoundedRunner | AbstractWorkspace",
    entry: str,
    arguments: Mapping[str, Any],
    bounds: Optional[ComputeBounds] = None,
    *,
    required: IsolationLevel = IsolationLevel.BOUNDED,
    label: Optional[str] = None,
    patience: Optional[float] = None,
) -> BoundedResult:
    """Run entry the way a tool's run goes: the driver over a backend, its exec beneath.

    target is a backend, or a runner a test built, which a RunnerWorkspace wraps. The
    call has a bound of its own, patience, so a run that never ends fails its test and
    is stopped rather than holding the session. Left unset it is PATIENCE_SECONDS past
    the run's wall, so a wall that never trips reads as a failure of the row that set
    it, and OUTLIVES_THE_TEST for a run with no wall of its own.
    """
    backend = RunnerWorkspace(target) if isinstance(target, BoundedRunner) else target
    driver = ManagedWorkspace(backend, None, required=required, tool_name=label)
    wall = bounds.wall_seconds if isinstance(bounds, ComputeBounds) else 0
    limit = patience
    if limit is None:
        limit = wall + PATIENCE_SECONDS if wall else OUTLIVES_THE_TEST

    async def bounded_call() -> BoundedResult:
        return await asyncio.wait_for(
            driver.run_entry_point(entry, arguments, limits=bounds), limit
        )

    return asyncio.run(bounded_call())


class _IsolationHost:
    """A host whose isolation probe gives the answer the test chose.

    runner() builds a BoundedRunner through its private isolation_probe
    parameter, and workspace() a backend holding such a runner, which a
    manager-level test passes as workspace=. calls counts the probe's answers.
    """

    def __init__(self, support: confinement.ConfinementSupport) -> None:
        self.support = support
        self.calls = 0

    def probe(self) -> confinement.ConfinementSupport:
        self.calls += 1
        return self.support

    def runner(self, worker_path: Optional[str] = None) -> BoundedRunner:
        return BoundedRunner(worker_path, isolation_probe=self.probe)

    def workspace(self) -> RunnerWorkspace:
        return RunnerWorkspace(self.runner())


@pytest.fixture
def isolation_unsupported() -> _IsolationHost:
    """A host that cannot confine a child: the isolated level is refused.

    A test that uses the isolated level as its refusal trigger takes this,
    so it keeps refusing on a host that can confine. Its runner or its
    workspace sees a probe naming a kernel without Landlock.
    """
    return _IsolationHost(confinement.assess_support(platform.machine(), 0, False))


class _WorkRoot:
    """Where a test's work directories go, and whether one may be left behind."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.expect_leak = False


@pytest.fixture
def work_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[_WorkRoot]:
    """Put every work directory under the test's directory and demand none is left.

    Not autouse: a module whose every test starts children applies it with a
    module-level usefixtures mark, and a test that must leave one behind sets
    expect_leak.
    """
    root = _WorkRoot(tmp_path / "work")
    root.path.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(root.path))
    yield root
    left = sorted(item.name for item in root.path.iterdir())
    if root.expect_leak:
        for item in root.path.iterdir():
            os.chmod(item, 0o700)
            shutil.rmtree(item, ignore_errors=True)
    else:
        assert left == []


@pytest.fixture
def spawned(monkeypatch: pytest.MonkeyPatch) -> Iterator[list[subprocess.Popen]]:
    """Record every process started during the test; force-kill each group at the end."""
    started: list[subprocess.Popen] = []
    real = subprocess.Popen

    def recording(*args: Any, **kwargs: Any) -> subprocess.Popen:
        process = real(*args, **kwargs)
        started.append(process)
        return process

    monkeypatch.setattr(subprocess, "Popen", recording)
    try:
        yield started
    finally:
        for process in started:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                pass


@pytest.fixture
def compute(monkeypatch: pytest.MonkeyPatch) -> Callable[..., None]:
    """Set fields of limits.compute for one test."""

    def configure(**fields: Any) -> None:
        for name, value in fields.items():
            monkeypatch.setattr(config_mod.settings.limits.compute, name, value)

    return configure


@pytest.fixture
def bounded_pool(monkeypatch: pytest.MonkeyPatch) -> Iterator[Callable[[int], None]]:
    """Give one test a fresh process-wide pool of a chosen size; end its threads after.

    The pool is created lazily on the first async call after this fixture
    sets its size. Afterwards it is shut down without waiting, its queued
    work cancelled, and every pool thread that appeared during the test is
    joined under a deadline: a thread still busy then fails the test with
    its name rather than hanging the session or leaking into later tests.
    Threads of a pool an earlier test created carry the same names, so the
    threads of this test's pool are told apart by identity.
    """
    before = {thread.ident for thread in threading.enumerate()}

    def configure(threads: int) -> None:
        monkeypatch.setattr(bounded_runner, "_POOL_THREADS", threads)
        monkeypatch.setattr(bounded_runner, "_POOL", None)

    configure(4)
    yield configure
    pool = bounded_runner._POOL
    if pool is None:
        return
    pool.shutdown(wait=False, cancel_futures=True)
    deadline = time.monotonic() + PATIENCE_SECONDS
    for thread in threading.enumerate():
        if thread.ident in before:
            continue
        if not thread.name.startswith(bounded_runner._POOL_THREAD_PREFIX):
            continue
        thread.join(max(0.0, deadline - time.monotonic()))
        if thread.is_alive():
            pytest.fail(
                f"bounded pool thread {thread.name} was still running "
                f"{PATIENCE_SECONDS} seconds after the test ended"
            )


def expected_core_limit() -> int:
    """The core size limit a bounded child sets: 1, or 0 where the host's hard
    limit is 0 and the child cannot raise it."""
    import resource

    return 0 if resource.getrlimit(resource.RLIMIT_CORE)[1] == 0 else 1


def without_the_libffi_file(seen: dict[str, Any]) -> dict[int, str]:
    """A child's descriptors above 2, less the one file libffi holds, from its report.

    The worker needs ctypes for prctl and close_range, and a libffi that maps
    its trampolines from a file keeps that file open for the life of the
    process, since it maps the file again as closures are made: closing it
    fails the next table of closures, and a reused number maps another file
    as code. It is one of two files. It is the interpreter's executable, named
    by device and inode and open read-only, or, in an isolated child, which
    cannot read its own maps to find that, an unnamed owner-only file libffi
    made and writes. Each is close-on-exec. At most one is accepted, and any
    other file stays in the answer for the row's count to catch.
    """
    status = os.stat(os.path.realpath(sys.executable))
    interpreter = f"file:[{status.st_dev}:{status.st_ino}]"
    files = seen["regular_files"]
    private = {int(fd): t for fd, t in seen["open_fds"].items() if int(fd) > 2}

    def libffi_holds(fd: int, target: str) -> bool:
        details = files.get(str(fd))
        if details is None:
            return False
        if target == interpreter:
            return details["access"] == os.O_RDONLY
        return (
            details["access"] == os.O_RDWR
            and details["links"] == 0
            and details["mode"] == 0o700
        )

    held = [fd for fd, target in private.items() if libffi_holds(fd, target)]
    assert len(held) <= 1, seen
    assert all(seen["cloexec_fds"][str(fd)] is True for fd in held), seen
    return {fd: target for fd, target in private.items() if fd not in held}


def host_loader() -> str:
    """The dynamic loader mapped into this process, resolved.

    It is read from /proc/self/maps, apart from confinement's ELF reader,
    so a test can check that reader against it. It is the loader the
    running interpreter's file names, whatever the interpreter's layout.
    """
    try:
        maps = Path("/proc/self/maps").read_text().splitlines()
    except OSError:
        pytest.skip("this host has no /proc/self/maps to read the loader from")
    for line in maps:
        fields = line.split(maxsplit=5)
        path = fields[5] if len(fields) == 6 else ""
        if os.path.basename(path).startswith("ld-") and ".so" in path:
            return path
    pytest.skip("no dynamic loader is mapped into this process")


_REFUSED_LOADER_SHIM_SOURCE = """
import importlib.util, os, sys
WORKER, REASON, ROOT, STREAM_FILE = {worker!r}, {reason!r}, {root!r}, {stream_file!r}
if ROOT is not None:
    sys.path.insert(0, ROOT)
spec = importlib.util.spec_from_file_location("bounded_worker_under_test", WORKER)
worker = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = worker
spec.loader.exec_module(worker)
if STREAM_FILE is not None:
    arguments = worker._worker.STREAM_WORKER_ARGUMENTS
    worker._worker.STREAM_WORKER_ARGUMENTS = (*arguments[:2], STREAM_FILE, *arguments[3:])
real_load = worker._load_confinement

def load():
    module = real_load()
    if not isinstance(module, str):
        def refusal(layout, refuse):
            return "it is loaded by " + str(layout.loader) + ", " + REASON
        module.interpreter_loader_refusal = refusal
    return module

worker._load_confinement = load
os._exit(worker.main())
"""


def refused_loader_shim_source(
    worker: str,
    reason: str,
    root: Optional[str] = None,
    stream_file: Optional[str] = None,
) -> str:
    """Source that runs the worker at worker as a child whose loader grant reads as refused.

    Only the reason the child attests is replaced, by one that ends in
    reason; the directories the child is granted are the host's real ones,
    so the child loads what it needs on any interpreter layout. root, when
    given, leads the child's import path. stream_file, when given, is the file a
    test backend starts its stream worker from in the worker file's place, which
    the launcher then takes as that worker's command.
    """
    return _REFUSED_LOADER_SHIM_SOURCE.format(
        worker=worker, reason=reason, root=root, stream_file=stream_file
    )
