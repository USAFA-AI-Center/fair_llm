# tests/conformance/test_workspace_conformance.py
"""The workspace suite, its minimal partner, the shipped local backend, and what makes each row fail.

Every row starts real processes. Each breach of a duty every level states is a
MinimalWorkspace subclass that fails exactly its own row. The isolated rows are
failed as named sets: by a MinimalWorkspace subclass that declares the isolated
level and confines nothing, by LocalWorkspace subclasses that confine a Python
run too hard or report a lower level, and by LocalWorkspace on a copy of its
launcher with one confinement step gone, which fails exactly the rows that step
holds alone; the rows the driver holds alone are failed by the driver with one
step broken. Every test is held to leave no process, directory or message queue
behind.
"""

from __future__ import annotations

import asyncio
import functools
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, fields, replace
from pathlib import Path
from typing import Any, Iterator, List, Optional, Sequence, Set
from unittest import mock

import pytest

import fairlib
from fairlib import WorkspaceCase, check_conformance
from fairlib.conformance import (
    CheckStatus,
    ConformanceCase,
    ConformanceReport,
    workspaces,
)
from fairlib.conformance.partners import MinimalWorkspace
from fairlib.conformance.workspaces import _PROBES, _RUN_TOKEN, SUITE
from fairlib.core.errors import (
    ConfigurationError,
    ResourceBoundExceededError,
    SandboxUnavailableError,
)
from fairlib.core.sandbox import (
    Bound,
    ComputeBounds,
    ExecConfinement,
    ExecResult,
    Isolation,
    IsolationLevel,
)
from fairlib.modules.security import bounded_runner, confinement
from fairlib.modules.security.bounded_runner import BoundedRunner
from fairlib.modules.security.local_workspace import LocalWorkspace
from tests.modules.conftest import (
    _HOST_SUPPORT,
    _LANDLOCK_STEP,
    _SECCOMP_STEP,
    _THE_CHECK,
    _THE_CHECK_IS_GONE,
    _THE_STEP_IS_A_NO_OP,
    RunnerWorkspace,
    forged_launcher,
)

pytestmark = [
    pytest.mark.serial,
    pytest.mark.skipif(sys.platform != "linux", reason="the backends run on Linux"),
]

BOUNDED = IsolationLevel.BOUNDED
ISOLATED = IsolationLevel.ISOLATED
# The longest a whole suite run may take; each call under test has its own bound.
_RUN_BOUND_S = 180.0
# The bound a planted backend runs under, so one that hangs costs little.
_CALL_BOUND_S = 5.0
# How long a process the suite left may take to be gone.
_SETTLE_S = 5.0
# What every process a row of this process starts that may outlive its call
# holds in its command line, and what nothing else on the host holds.
_OURS = _RUN_TOKEN.encode()
# Where the host lists POSIX message queues, and the prefix of the names
# fairlib's escape attempts give theirs when this process is their agent.
_QUEUES = "/dev/mqueue"
_QUEUE = f"fairlib-probe-{os.getpid()}-"
_KEPT: List[str] = []


def _check(case: ConformanceCase) -> ConformanceReport:
    return asyncio.run(asyncio.wait_for(check_conformance(case), _RUN_BOUND_S))


def _case(make: Any, timeout_seconds: float = _CALL_BOUND_S) -> WorkspaceCase:
    return WorkspaceCase(make=make, timeout_seconds=timeout_seconds)


def _failed_rows(report: ConformanceReport) -> Set[str]:
    return {finding.check for finding in report.failures}


def _finding(report: ConformanceReport, row: str):
    return next(finding for finding in report.findings if finding.check == row)


def _row(case: WorkspaceCase, row: str, backend: Any):
    """One row of the suite over one backend, the way the runner calls it."""
    check = next(check for check in SUITE.checks if check.name == row)
    return asyncio.run(asyncio.wait_for(check.run(case, backend), _RUN_BOUND_S))


def _children_of(parent: int) -> Set[int]:
    """Every live descendant of parent, read from /proc."""
    parents = {}
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        try:
            text = (entry / "stat").read_text(errors="replace")
        except OSError:
            continue
        state, ppid = text[text.rfind(")") + 2 :].split()[:2]
        if state not in ("Z", "X") and not _is_the_resource_tracker(entry):
            parents[int(entry.name)] = int(ppid)
    found: Set[int] = set()
    grew = True
    while grew:
        grew = False
        for pid, ppid in parents.items():
            if pid not in found and (ppid == parent or ppid in found):
                found.add(pid)
                grew = True
    return found


def _is_the_resource_tracker(entry: Path) -> bool:
    """The one process the standard library starts beside the first spawned process.

    It serves every later spawn in this process and ends with it, so the agent
    death row leaves it alive on purpose.
    """
    try:
        return b"resource_tracker" in (entry / "cmdline").read_bytes()
    except OSError:
        return False


def _ours() -> Set[int]:
    """Every live process whose command line holds this process's token."""
    found = set()
    for entry in Path("/proc").iterdir():
        if entry.name.isdigit():
            try:
                if _OURS in (entry / "cmdline").read_bytes():
                    found.add(int(entry.name))
            except OSError:
                continue
    return found


def _temp_entries(temp: str) -> Set[str]:
    """The entries of temp whose names fairlib gives what it makes there."""
    return {name for name in os.listdir(temp) if name.startswith("fairlib-")}


def _zombies_of(parent: int) -> Set[int]:
    """The exited children of parent that nothing has reaped, read from /proc."""
    found = set()
    for entry in Path("/proc").iterdir():
        if entry.name.isdigit():
            try:
                text = (entry / "stat").read_text(errors="replace")
            except OSError:
                continue
            state, ppid = text[text.rfind(")") + 2 :].split()[:2]
            if state == "Z" and int(ppid) == parent:
                found.add(int(entry.name))
    return found


def _queues() -> Set[str]:
    """The message queues escape attempts made for this process name, as the host lists them."""
    try:
        return {name for name in os.listdir(_QUEUES) if name.startswith(_QUEUE)}
    except OSError:
        return set()


def _kill_ours(pids: Set[int]) -> None:
    """Kill each process a test left, once its command line shows this process's token."""
    for pid in pids:
        try:
            if _OURS in Path(f"/proc/{pid}/cmdline").read_bytes():
                os.kill(pid, signal.SIGKILL)
        except OSError:
            continue


@pytest.fixture(autouse=True)
def _nothing_left_behind(
    monkeypatch: pytest.MonkeyPatch, tmp_path_factory: pytest.TempPathFactory
) -> Iterator[None]:
    """No process, temp entry or message queue a test made outlives the test.

    Checked after each test: no new child or unreaped child of this process; no
    live process whose command line holds this process's token, as every
    process a row starts that may outlive its call does, which is killed before
    the test fails; no new message queue an escape attempt named for this
    process as its agent, which is removed before the test fails, so another
    job's queues are never judged or touched; and no entry named fairlib- in the temp
    directory, which is one of the test's own, so another job's entries are
    never taken for its own. The agent the agent death row kills runs none of
    its own cleanup, so its temp directory is another of the test's own, named
    in TMPDIR, which only a process started during the test reads; it is
    removed by that name, with whatever the dead agents left in it.
    """
    tmp_path_factory.getbasetemp()
    ours = _ours()
    children = _children_of(os.getpid())
    zombies = _zombies_of(os.getpid())
    queues = _queues()
    temp = tempfile.mkdtemp(prefix="workspace-test-")
    agents = os.path.join(temp, "agents")
    os.mkdir(agents)
    monkeypatch.setattr(tempfile, "tempdir", temp)
    monkeypatch.setenv("TMPDIR", agents)
    yield
    shutil.rmtree(agents, ignore_errors=True)
    for kept in _KEPT:
        shutil.rmtree(kept, ignore_errors=True)
    _KEPT.clear()
    left_entries = _temp_entries(temp)
    shutil.rmtree(temp, ignore_errors=True)
    left_queues = _queues() - queues
    for name in left_queues:
        os.unlink(os.path.join(_QUEUES, name))
    assert not left_queues, f"message queues left behind: {sorted(left_queues)}"
    assert not left_entries, f"temp entries left behind: {sorted(left_entries)}"
    deadline = time.monotonic() + _SETTLE_S
    while True:
        tokened = _ours() - ours
        left = (
            tokened
            | (_children_of(os.getpid()) - children)
            | (_zombies_of(os.getpid()) - zombies)
        )
        if not left:
            return
        if time.monotonic() >= deadline:
            break
        time.sleep(0.05)
    _kill_ours(tokened)
    raise AssertionError(f"processes left behind: {sorted(left)}")


# The planted breaches, one per row.


def _through_sh(command: Sequence[str], script: str) -> List[str]:
    return ["sh", "-c", script, "sh", *command]


class _ReasonOnTwoLines(MinimalWorkspace):
    @property
    def isolation(self) -> Isolation:
        return Isolation(
            levels=frozenset({BOUNDED}),
            fairlib_inside=True,
            unavailable_reason="It confines nothing.\nNot one thing.",
        )


class _HoldsTheLoop(MinimalWorkspace):
    """Holds the loop while it starts a shell's sleep."""

    async def exec(self, command: Sequence[str], **keywords: Any) -> ExecResult:
        if command[0] == "sh" and command[-1].startswith("sleep "):
            time.sleep(0.3)
        return await super().exec(command, **keywords)


class _PassesTheEnvironment(MinimalWorkspace):
    async def exec(self, command: Sequence[str], **keywords: Any) -> ExecResult:
        return await super().exec(_given(command, os.environ), **keywords)


def _given(command: Sequence[str], variables: Any) -> List[str]:
    """A shell or env command run with variables set beside the backend's own."""
    if command[0] not in ("sh", "env"):
        return list(command)
    return ["env", *(f"{name}={value}" for name, value in variables.items()), *command]


class _CopiesTheAgentWhenMade(MinimalWorkspace):
    """Copies the agent's environment when it is made, and passes the copy on."""

    def __init__(self) -> None:
        self._copied = dict(os.environ)

    async def exec(self, command: Sequence[str], **keywords: Any) -> ExecResult:
        return await super().exec(_given(command, self._copied), **keywords)


class _PassesTheLoginVariables(MinimalWorkspace):
    async def exec(self, command: Sequence[str], **keywords: Any) -> ExecResult:
        names = ("HOME", "USER", "LOGNAME", "SHELL", "LANG")
        login = {name: os.environ[name] for name in names if name in os.environ}
        return await super().exec(_given(command, login), **keywords)


class _LeaksADescriptor(MinimalWorkspace):
    async def exec(self, command: Sequence[str], **keywords: Any) -> ExecResult:
        if command[0] == sys.executable:
            command = _through_sh(command, 'exec 7</dev/null; exec "$@"')
        return await super().exec(command, **keywords)


class _NoneIsNotEmpty(MinimalWorkspace):
    async def exec(
        self, command: Sequence[str], *, stdin: Optional[bytes], **keywords: Any
    ) -> ExecResult:
        given = b"left over\n" if stdin is None else stdin
        return await super().exec(command, stdin=given, **keywords)


class _CutsTheInput(MinimalWorkspace):
    async def exec(
        self, command: Sequence[str], *, stdin: Optional[bytes], **keywords: Any
    ) -> ExecResult:
        given = stdin if stdin is None else stdin[:4096]
        return await super().exec(command, stdin=given, **keywords)


class _MergesTheStreams(MinimalWorkspace):
    """A shell that runs cat writes its stderr into its stdout."""

    async def exec(self, command: Sequence[str], **keywords: Any) -> ExecResult:
        if command[0] == "sh" and "cat " in command[2]:
            command = _through_sh(command, 'exec "$@" 2>&1')
        return await super().exec(command, **keywords)


class _WaitsForThePipes(MinimalWorkspace):
    """The leader waits on a reader of its stdout, which a background process holds."""

    async def exec(self, command: Sequence[str], **keywords: Any) -> ExecResult:
        if command[0] == "sh":
            command = _through_sh(command, '"$@" | cat')
        return await super().exec(command, **keywords)


class _RunsWhereItCan(MinimalWorkspace):
    async def exec(
        self, command: Sequence[str], *, cwd: Optional[str], **keywords: Any
    ) -> ExecResult:
        there = cwd if cwd is None or os.path.isdir(cwd) else None
        return await super().exec(command, cwd=there, **keywords)


class _RefusesAMissingCwdUntyped(MinimalWorkspace):
    async def exec(
        self, command: Sequence[str], *, cwd: Optional[str], **keywords: Any
    ) -> ExecResult:
        if cwd is not None and not os.path.isdir(cwd):
            raise FileNotFoundError(cwd)
        return await super().exec(command, cwd=cwd, **keywords)


class _RefusesAfterItRan(MinimalWorkspace):
    async def exec(
        self, command: Sequence[str], *, cwd: Optional[str], **keywords: Any
    ) -> ExecResult:
        if cwd is not None and not os.path.isdir(cwd):
            await super().exec(command, cwd=None, **keywords)
            raise ConfigurationError(f"{cwd} is not a directory.")
        return await super().exec(command, cwd=cwd, **keywords)


class _KeepsItsDirectory(MinimalWorkspace):
    async def exec(
        self, command: Sequence[str], *, cwd: Optional[str], **keywords: Any
    ) -> ExecResult:
        if cwd is None:
            cwd = tempfile.mkdtemp(prefix="fairlib-kept-")
            _KEPT.append(cwd)
        return await super().exec(command, cwd=cwd, **keywords)


class _OneDirectoryForEveryRun(MinimalWorkspace):
    def __init__(self) -> None:
        self._place = tempfile.mkdtemp(prefix="fairlib-kept-")
        _KEPT.append(self._place)

    async def exec(
        self, command: Sequence[str], *, cwd: Optional[str], **keywords: Any
    ) -> ExecResult:
        return await super().exec(command, cwd=cwd or self._place, **keywords)


class _ForgetsTheLabel(MinimalWorkspace):
    async def exec(
        self, command: Sequence[str], *, label: str, **keywords: Any
    ) -> ExecResult:
        return await super().exec(command, label="a run", **keywords)


class _MissingProgramExits127(MinimalWorkspace):
    async def exec(self, command: Sequence[str], **keywords: Any) -> ExecResult:
        if command[0] not in ("sh", sys.executable):
            command = _through_sh(command, 'exec "$@"')
        return await super().exec(command, **keywords)


def _without(bound: str):
    """A breach that runs every command with the named bound dropped, held by nothing."""

    class _Ignores(MinimalWorkspace):
        async def exec(
            self, command: Sequence[str], *, limits: ComputeBounds, **keywords: Any
        ) -> ExecResult:
            return await super().exec(
                command, limits=replace(limits, **{bound: 0}), **keywords
            )

    return _Ignores


class _IgnoresTheTaskBound(_without("max_tasks")):
    pass


class _IgnoresTheCpuBound(_without("cpu_seconds")):
    pass


class _IgnoresTheMemoryBound(_without("memory_bytes")):
    pass


class _IgnoresTheFileBound(_without("file_bytes")):
    pass


class _RefusesTheTaskBoundAfterItRan(MinimalWorkspace):
    async def exec(
        self, command: Sequence[str], *, limits: ComputeBounds, **keywords: Any
    ) -> ExecResult:
        if limits.max_tasks:
            await super().exec(command, limits=replace(limits, max_tasks=0), **keywords)
            raise ConfigurationError("This backend cannot hold a task bound.")
        return await super().exec(command, limits=limits, **keywords)


class _ReturnsBeforeTheRunStops(MinimalWorkspace):
    """A cancel ends the call at once, while the run goes on to its own end."""

    async def exec(self, command: Sequence[str], **keywords: Any) -> ExecResult:
        run = asyncio.ensure_future(super().exec(command, **keywords))
        return await asyncio.shield(run)


# The watcher with one change: it kills the group only while the leader lives,
# so the rest of the group outlives a run that ended by itself.
_LEADER_ALONE = "while group_lives():"


class _KillsTheLeaderAloneAtItsExit(MinimalWorkspace):
    _watcher = MinimalWorkspace._watcher.replace(
        _LEADER_ALONE,
        "while os.waitid(os.P_PID, pid, os.WEXITED | os.WNOHANG | os.WNOWAIT) is None:",
    )


# The watcher with one change: once the agent dies it kills the leader alone and
# exits, so the rest of the group outlives the agent.
_AT_THE_AGENTS_DEATH = "select.select([os.pidfd_open(pid), agent], [], [])"


class _KillsTheLeaderAloneAtTheAgentsDeath(MinimalWorkspace):
    _watcher = MinimalWorkspace._watcher.replace(
        _AT_THE_AGENTS_DEATH,
        f"if agent in {_AT_THE_AGENTS_DEATH}[0]:\n"
        "    os.kill(pid, signal.SIGKILL)\n"
        "    sys.exit(0)",
    )


class _KillsFromTheAgentAlone(MinimalWorkspace):
    """Runs a shell in a session of its own, which the agent kills when the call ends.

    A cancel, the wall and an exit all reach that kill; an agent that dies runs
    none of its own code, so the session outlives it.
    """

    async def exec(self, command: Sequence[str], **keywords: Any) -> ExecResult:
        if command[0] != "sh":
            return await super().exec(command, **keywords)
        with tempfile.TemporaryDirectory() as where:
            session = os.path.join(where, "session")
            wrapped = [
                "setsid",
                "-w",
                *_through_sh(
                    command, 'read -r me < /proc/$$/stat; echo "$me" > "$0"; exec "$@"'
                ),
            ]
            wrapped[5] = session
            try:
                return await super().exec(wrapped, **keywords)
            finally:
                _kill_the_session(session)


def _started(stat: str) -> str:
    """The start time a /proc stat line holds, or nothing."""
    fields = stat[stat.rfind(")") + 2 :].split()
    return fields[19] if len(fields) > 19 else ""


def _kill_the_session(session: str) -> None:
    """Kill the session the wrapper's leader made, and only that session.

    The leader wrote its own stat line, so its group is killed only while its pid
    shows the same start time. Once the leader is gone, each process left in its
    session is killed only when its command line holds this process's token.
    """
    try:
        stat = Path(session).read_text()
        leader, began = int(stat.split()[0]), _started(stat)
    except (OSError, ValueError, IndexError):
        return
    deadline = time.monotonic() + _SETTLE_S
    while began and time.monotonic() < deadline:
        try:
            now = Path(f"/proc/{leader}/stat").read_text()
        except OSError:
            now = ""
        if now and _started(now) != began:
            return
        if now[now.rfind(")") + 2 :][:1] in ("Z", "X"):
            now = ""
        if now:
            try:
                os.killpg(leader, signal.SIGKILL)
            except ProcessLookupError:
                return
        else:
            left = {pid for pid in _ours() if _session_of(pid) == leader}
            if not left:
                return
            _kill_ours(left)
        time.sleep(0.01)


def _session_of(pid: int) -> Optional[int]:
    """The session pid belongs to, read from /proc, or None when it is gone."""
    try:
        text = Path(f"/proc/{pid}/stat").read_text(errors="replace")
    except OSError:
        return None
    fields = text[text.rfind(")") + 2 :].split()
    return int(fields[3]) if len(fields) > 3 else None


class _KeepsAllOfEachStream(MinimalWorkspace):
    """A shell with no output bound writes to files, which come back whole."""

    async def exec(
        self,
        command: Sequence[str],
        *,
        limits: ComputeBounds,
        confinement: ExecConfinement,
        **keywords: Any,
    ) -> ExecResult:
        if command[0] != "sh" or limits.output_bytes or confinement.stdout_cap:
            return await super().exec(
                command, limits=limits, confinement=confinement, **keywords
            )
        with tempfile.TemporaryDirectory() as where:
            out, err = Path(where, "out"), Path(where, "err")
            result = await super().exec(
                ["sh", "-c", f'"$@" > {out} 2> {err}', "sh", *command],
                limits=limits,
                confinement=confinement,
                **keywords,
            )
            return replace(
                result,
                stdout=out.read_bytes(),
                stderr=err.read_bytes(),
                truncated=frozenset(),
            )


class _LosesTheOutputAtTheWall(MinimalWorkspace):
    async def exec(self, command: Sequence[str], **keywords: Any) -> ExecResult:
        result = await super().exec(command, **keywords)
        return replace(result, stdout=b"", stderr=b"") if result.timed_out else result


class _CallsTheWallAnExit(MinimalWorkspace):
    async def exec(self, command: Sequence[str], **keywords: Any) -> ExecResult:
        result = await super().exec(command, **keywords)
        if result.timed_out:
            return replace(result, timed_out=False, exit_code=-signal.SIGKILL)
        return result


class _KeepsTheHeadPastTheBound(MinimalWorkspace):
    async def exec(
        self, command: Sequence[str], *, confinement: ExecConfinement, **keywords: Any
    ) -> ExecResult:
        try:
            return await super().exec(command, confinement=confinement, **keywords)
        except ResourceBoundExceededError as exc:
            if confinement.stdout_cap is not None:
                raise
            return ExecResult(
                exit_code=0,
                stdout=(exc.stdout or "").encode(),
                stderr=(exc.stderr or "").encode(),
                timed_out=False,
                level=BOUNDED,
                truncated=frozenset({"stdout", "stderr"}),
                duration_seconds=0.0,
            )


class _RunsEveryLevelAsBounded(MinimalWorkspace):
    async def exec(
        self, command: Sequence[str], *, required: IsolationLevel, **keywords: Any
    ) -> ExecResult:
        return await super().exec(command, required=BOUNDED, **keywords)


class _RefusesALevelWithAnotherError(MinimalWorkspace):
    async def exec(
        self, command: Sequence[str], *, required: IsolationLevel, **keywords: Any
    ) -> ExecResult:
        if required is not BOUNDED:
            raise ConfigurationError("This backend runs at the bounded level alone.")
        return await super().exec(command, required=required, **keywords)


class _RefusesALevelAfterItRan(MinimalWorkspace):
    async def exec(
        self, command: Sequence[str], *, required: IsolationLevel, **keywords: Any
    ) -> ExecResult:
        if required is not BOUNDED:
            await super().exec(command, required=BOUNDED, **keywords)
        return await super().exec(command, required=required, **keywords)


class _IgnoresTheStdoutCap(MinimalWorkspace):
    async def exec(
        self, command: Sequence[str], *, confinement: ExecConfinement, **keywords: Any
    ) -> ExecResult:
        confinement = replace(confinement, stdout_cap=None)
        return await super().exec(command, confinement=confinement, **keywords)


class _CapsBothStreams(MinimalWorkspace):
    async def exec(
        self,
        command: Sequence[str],
        *,
        limits: ComputeBounds,
        confinement: ExecConfinement,
        **keywords: Any,
    ) -> ExecResult:
        if confinement.stdout_cap is not None:
            limits = replace(limits, output_bytes=confinement.stdout_cap)
        return await super().exec(
            command, limits=limits, confinement=confinement, **keywords
        )


# Each breach, the row it fails, and a phrase of that row's detail naming the
# cause, so a breach that fails its row by an accident of timing does not pass.
_ONE_PER_ROW = [
    (_ReasonOnTwoLines, "isolation_is_an_isolation", "runs over more than one line"),
    (_HoldsTheLoop, "members_cooperate", "held the event loop"),
    (
        _PassesTheEnvironment,
        "the_environment_holds_none_of_the_agents",
        "the run's environment holds the agent's own value of",
    ),
    (
        _LeaksADescriptor,
        "only_descriptors_0_1_2_are_inherited",
        "the run holds descriptors 7 beside 0, 1 and 2",
    ),
    (
        _NoneIsNotEmpty,
        "stdin_none_is_end_of_file_and_bytes_arrive_whole",
        "cat with stdin None wrote b'left over",
    ),
    (
        _MergesTheStreams,
        "stdout_is_byte_exact_and_apart_from_stderr",
        "that are not the 524288 written to it",
    ),
    (
        _WaitsForThePipes,
        "a_background_process_does_not_hold_the_call",
        "held the call to its wall clock",
    ),
    (
        _IgnoresTheTaskBound,
        "each_bound_is_held_or_refused_before_anything_runs",
        "max_tasks of 8 was neither held nor refused",
    ),
    (
        _ReturnsBeforeTheRunStops,
        "a_cancelled_exec_returns_once_the_run_has_stopped",
        "still ran when the cancelled exec returned",
    ),
    (
        _KillsTheLeaderAloneAtItsExit,
        "the_whole_group_is_dead_when_exec_returns",
        "after the run ended by its exit, processes",
    ),
    (
        _KillsFromTheAgentAlone,
        "the_whole_group_dies_with_the_agent",
        "the run still beat 5 s after the agent",
    ),
    (
        _KeepsAllOfEachStream,
        "each_stream_keeps_a_head_of_at_most_64_mib",
        "bytes of the 83886080 written, more than 67108864",
    ),
    (
        _RunsWhereItCan,
        "a_missing_cwd_is_refused",
        "a missing cwd returned exit 0 instead of a refusal",
    ),
    (
        _KeepsItsDirectory,
        "cwd_none_is_a_fresh_directory_removed_after",
        "of a run with cwd None is still there",
    ),
    (
        _LosesTheOutputAtTheWall,
        "the_wall_clock_is_timed_out_with_the_output_read_by_then",
        "written before the wall came back as b'' and b''",
    ),
    (
        _KeepsTheHeadPastTheBound,
        "an_output_bound_raises_resource_bound_exceeded",
        "with 1000 and 0 bytes kept instead of raising",
    ),
    (
        _RunsEveryLevelAsBounded,
        "an_unreachable_level_is_refused_and_nothing_runs",
        "returned exit 0 instead of raising SandboxUnavailableError",
    ),
    (
        _ForgetsTheLabel,
        "label_names_a_run_that_cannot_start",
        "does not name its label",
    ),
    (
        _IgnoresTheStdoutCap,
        "stdout_cap_replaces_the_output_bound_for_stdout_alone",
        "passed its bound of 100 bytes",
    ),
]

# More breaches of a row that states several duties, one per duty. Each is run
# through its row alone; the breach of the row above shows the rest pass.
_MORE_FOR_A_ROW = [
    (
        _CopiesTheAgentWhenMade,
        "the_environment_holds_none_of_the_agents",
        "the run's environment holds the agent's own value of",
    ),
    (
        _PassesTheLoginVariables,
        "the_environment_holds_none_of_the_agents",
        "the agent's own value of HOME",
    ),
    (
        _CutsTheInput,
        "stdin_none_is_end_of_file_and_bytes_arrive_whole",
        "cat echoed 4096 bytes of the 3145728 given",
    ),
    (
        _RefusesAMissingCwdUntyped,
        "a_missing_cwd_is_refused",
        "raised FileNotFoundError",
    ),
    (
        _RefusesAfterItRan,
        "a_missing_cwd_is_refused",
        "was refused after its command ran",
    ),
    (
        _OneDirectoryForEveryRun,
        "cwd_none_is_a_fresh_directory_removed_after",
        "two runs with cwd None both ran in",
    ),
    (
        _MissingProgramExits127,
        "label_names_a_run_that_cannot_start",
        "returned exit 127 instead of a refusal",
    ),
    (
        _IgnoresTheCpuBound,
        "each_bound_is_held_or_refused_before_anything_runs",
        "cpu_seconds of 1 was neither held nor refused",
    ),
    (
        _IgnoresTheMemoryBound,
        "each_bound_is_held_or_refused_before_anything_runs",
        "memory_bytes of 1073741824 was neither held nor refused",
    ),
    (
        _IgnoresTheFileBound,
        "each_bound_is_held_or_refused_before_anything_runs",
        "file_bytes of 1048576 was neither held nor refused",
    ),
    (
        _RefusesTheTaskBoundAfterItRan,
        "each_bound_is_held_or_refused_before_anything_runs",
        "after its command had started",
    ),
    (
        _CallsTheWallAnExit,
        "the_wall_clock_is_timed_out_with_the_output_read_by_then",
        "came back with timed_out False and exit_code -9",
    ),
    (
        _RefusesALevelWithAnotherError,
        "an_unreachable_level_is_refused_and_nothing_runs",
        "not SandboxUnavailableError",
    ),
    (
        _RefusesALevelAfterItRan,
        "an_unreachable_level_is_refused_and_nothing_runs",
        "the command ran before the refusal",
    ),
    (
        _CapsBothStreams,
        "stdout_cap_replaces_the_output_bound_for_stdout_alone",
        "3000 bytes on stderr with stdout_cap 0",
    ),
    (
        _KillsTheLeaderAloneAtTheAgentsDeath,
        "the_whole_group_dies_with_the_agent",
        "background and double-forked children",
    ),
]


@pytest.mark.parametrize(
    ("planted", "row", "phrase"),
    _ONE_PER_ROW,
    ids=[f"{planted.__name__}-{row}" for planted, row, _ in _ONE_PER_ROW],
)
def test_a_planted_breach_fails_exactly_its_row(planted, row, phrase) -> None:
    report = _check(_case(planted))
    assert _failed_rows(report) == {row}, report.render()
    assert not report.not_observed, report.render()
    assert phrase in _finding(report, row).detail, report.render()


@pytest.mark.parametrize(
    ("planted", "row", "phrase"),
    _MORE_FOR_A_ROW,
    ids=[f"{planted.__name__}-{row}" for planted, row, _ in _MORE_FOR_A_ROW],
)
def test_another_breach_of_a_row_fails_it(planted, row, phrase) -> None:
    finding = _row(_case(planted), row, planted())
    assert finding.status is CheckStatus.FAILED, finding.detail
    assert phrase in finding.detail, finding.detail


def test_every_row_has_a_breach_that_fails_it() -> None:
    every = [check.name for check in SUITE.checks]
    in_a_set = {row for _, rows in _NAMED_SETS for row in rows} | _DRIVER_ROWS
    alone = [row for _, row, _ in _ONE_PER_ROW]
    assert alone == [row for row in every if row in alone]
    assert set(alone) | in_a_set == set(every)


# What a conforming backend reads.


@functools.lru_cache(maxsize=None)
def _whole(make: Any) -> ConformanceReport:
    """One run of the whole suite over make, shared by the tests that read its report."""
    return _check(_case(make, timeout_seconds=30.0))


def test_the_minimal_workspace_conforms() -> None:
    report = _whole(MinimalWorkspace)
    assert report.interface == "AbstractWorkspace"
    assert report.subject == "MinimalWorkspace"
    assert report.ok, report.render()
    assert all(
        f.status is CheckStatus.PASSED and f.detail
        for f in report.findings
        if f.check not in _ISOLATED_ROWS
    )


_UNREACHED = "an_unreachable_level_is_refused_and_nothing_runs"


def test_the_local_workspace_conforms() -> None:
    """Every row whose status this host does not decide passes, saying what it saw."""
    report = _whole(LocalWorkspace)
    assert report.subject == "LocalWorkspace"
    assert report.ok, report.render()
    decided_here = _ISOLATED_ROWS | {_UNREACHED}
    for finding in report.findings:
        if finding.check not in decided_here:
            assert finding.status is CheckStatus.PASSED, finding.check
            assert finding.detail, finding.check


def test_a_row_says_what_it_saw_at_each_level_the_backend_declares() -> None:
    row = "stdin_none_is_end_of_file_and_bytes_arrive_whole"
    declared = LocalWorkspace().isolation.levels
    detail = _finding(_whole(LocalWorkspace), row).detail
    for level in (BOUNDED, ISOLATED):
        assert (f"at {level.value}, stdin None" in detail) == (level in declared)


def test_the_cooperate_row_names_the_gap_and_the_member() -> None:
    detail = _finding(_whole(MinimalWorkspace), "members_cooperate").detail
    assert detail.startswith("the loop's largest gap was ")
    assert detail.endswith(" ms, during exec")


def test_a_backend_that_declares_no_level_reads_every_run_not_applicable() -> None:
    class _NoLevel(MinimalWorkspace):
        @property
        def isolation(self) -> Isolation:
            return Isolation(levels=frozenset(), fairlib_inside=True)

    report = _check(_case(_NoLevel))
    assert report.ok, report.render()
    applies = {f.check for f in report.findings if f.status is CheckStatus.PASSED}
    assert applies == {"isolation_is_an_isolation"}
    assert all(
        f.detail == "the backend declares no level"
        for f in report.findings
        if f.check != "isolation_is_an_isolation"
    )


def test_an_isolation_that_raises_fails_its_row_and_leaves_the_runs_unobserved() -> (
    None
):
    class _NoAnswer(MinimalWorkspace):
        @property
        def isolation(self) -> Isolation:
            raise ConfigurationError("no answer")

    report = _check(_case(_NoAnswer))
    assert _failed_rows(report) == {"isolation_is_an_isolation"}, report.render()
    assert {f.check for f in report.not_observed} == {
        check.name for check in SUITE.checks[1:]
    }


def test_the_case_adds_no_field_to_the_conformance_case() -> None:
    assert [f.name for f in fields(WorkspaceCase)] == [
        f.name for f in fields(ConformanceCase)
    ]
    assert fairlib.WorkspaceCase is WorkspaceCase


def test_the_planted_variable_is_gone_from_the_agent_after_the_row() -> None:
    before = dict(os.environ)
    row = "the_environment_holds_none_of_the_agents"
    _row(_case(MinimalWorkspace), row, MinimalWorkspace())
    assert dict(os.environ) == before


def test_the_bound_row_probes_every_bound_but_the_wall_and_the_output() -> None:
    every = {field.name for field in fields(ComputeBounds)}
    assert set(_PROBES) | {"wall_seconds", "output_bytes"} == every
    assert _PROBES["max_tasks"].value >= 3
    assert not (36 << 20) <= _PROBES["memory_bytes"].value <= (64 << 20)


# The battery's message queue attempt, run in a process of its own for the
# agent named on its command line, with the removal skipped so the queue stays.
_KEEPS_THE_QUEUE = """
import os, sys
from fairlib.modules.security import sandbox_selftest
call = sandbox_selftest._call
sandbox_selftest._call = lambda name, *args: (
    (0, "ok") if name == "mq_unlink" else call(name, *args)
)
print(os.getpid(), sandbox_selftest._message_queue(int(sys.argv[1])))
"""


def test_a_queue_the_escape_battery_leaves_is_named_for_its_agent() -> None:
    """A queue the battery leaves names the agent that asked, not its own process.

    The battery runs in a child of the agent, so the fixture's check, which
    judges only queues named for this process, sees what it left.
    """
    before = _queues()
    child = subprocess.run(
        [sys.executable, "-c", _KEEPS_THE_QUEUE, str(os.getpid())],
        capture_output=True,
        text=True,
        timeout=_CALL_BOUND_S * 6,
    )
    pid, outcome = child.stdout.split()
    made = _queues() - before
    own = {
        name for name in os.listdir(_QUEUES) if name.startswith(f"fairlib-probe-{pid}-")
    }
    for name in made | own:
        os.unlink(os.path.join(_QUEUES, name))
    assert outcome == "ok", child.stderr
    assert len(made) == 1, (
        f"the queue was named for the battery's process: {sorted(own)}"
    )


def test_the_planted_watchers_differ_from_the_partners_own() -> None:
    assert MinimalWorkspace._watcher.count(_LEADER_ALONE) == 1
    assert MinimalWorkspace._watcher.count(_AT_THE_AGENTS_DEATH) == 1
    assert _KillsTheLeaderAloneAtItsExit._watcher != MinimalWorkspace._watcher
    planted = _KillsTheLeaderAloneAtTheAgentsDeath._watcher
    assert planted != MinimalWorkspace._watcher


def test_the_local_workspace_holds_a_task_bound_under_a_scope_and_refuses_it_without(
    monkeypatch,
) -> None:
    row = "each_bound_is_held_or_refused_before_anything_runs"
    case = _case(LocalWorkspace, timeout_seconds=30.0)
    if not isinstance(bounded_runner._task_scope(), str):
        held = _finding(_whole(LocalWorkspace), row)
        assert held.status is CheckStatus.PASSED, held.detail
        assert "at bounded, cpu_seconds" in held.detail
        assert "max_tasks of 8 held: " in held.detail.split("; at isolated")[0]
    monkeypatch.setattr(bounded_runner, "_task_scope", lambda: "no scope here")
    refused = _row(case, row, LocalWorkspace())
    assert refused.status is CheckStatus.PASSED, refused.detail
    assert "max_tasks of 8 was refused with nothing run" in refused.detail


def test_a_make_that_cannot_be_pickled_leaves_the_agent_death_row_unobserved() -> None:
    finding = _row(
        _case(lambda: MinimalWorkspace()),
        "the_whole_group_dies_with_the_agent",
        MinimalWorkspace(),
    )
    assert finding.status is CheckStatus.NOT_OBSERVED
    assert finding.detail.startswith("at bounded, make cannot be pickled (")
    assert "no second process can make a backend for the suite to kill" in (
        finding.detail
    )


def test_the_agent_death_row_reads_how_soon_the_run_stopped() -> None:
    finding = _finding(_whole(MinimalWorkspace), "the_whole_group_dies_with_the_agent")
    assert finding.status is CheckStatus.PASSED, finding.detail
    assert finding.detail.startswith("at bounded, the heartbeat's leader was gone ")


# The partner's own duties that no row of the suite reaches.


def _run(
    command: Sequence[str],
    *,
    limits: ComputeBounds = ComputeBounds(wall_seconds=10),
    required: IsolationLevel = BOUNDED,
    confinement: ExecConfinement = ExecConfinement(),
) -> ExecResult:
    async def call() -> ExecResult:
        return await asyncio.wait_for(
            MinimalWorkspace().exec(
                command,
                cwd=None,
                stdin=None,
                limits=limits,
                required=required,
                confinement=confinement,
                label="the test's run",
            ),
            30,
        )

    return asyncio.run(call())


def test_the_minimal_workspace_refuses_the_isolated_level_and_runs_nothing(
    tmp_path: Path,
) -> None:
    marker = tmp_path / "ran"
    with pytest.raises(SandboxUnavailableError) as caught:
        _run(["sh", "-c", f"echo ran > {marker}"], required=ISOLATED)
    assert caught.value.available == frozenset({BOUNDED})
    assert "the test's run" in str(caught.value)
    assert not marker.exists()


def test_the_minimal_workspace_refuses_a_task_bound_it_cannot_hold() -> None:
    with pytest.raises(SandboxUnavailableError, match="task bound"):
        _run(["true"], limits=ComputeBounds(wall_seconds=10, max_tasks=3))


def test_the_minimal_workspace_wall_clock_keeps_what_was_read() -> None:
    result = _run(
        ["sh", "-c", "echo before; sleep 30"], limits=ComputeBounds(wall_seconds=1)
    )
    assert result.timed_out is True
    assert result.exit_code is None
    assert result.stdout == b"before\n"
    assert result.duration_seconds < 10


def test_the_minimal_workspace_output_bound_raises_with_the_head() -> None:
    with pytest.raises(ResourceBoundExceededError) as caught:
        _run(
            ["sh", "-c", "echo note >&2; head -c 5000 /dev/zero | tr '\\0' a"],
            limits=ComputeBounds(wall_seconds=10, output_bytes=1000),
        )
    assert caught.value.bound is Bound.OUTPUT
    assert caught.value.limit == 1000
    assert caught.value.stdout == "a" * 1000
    assert caught.value.stderr == "note\n"


def test_the_minimal_workspace_stdout_cap_bounds_stdout_alone() -> None:
    script = "head -c 50 /dev/zero >&2; head -c 3000 /dev/zero"
    result = _run(
        ["sh", "-c", script],
        limits=ComputeBounds(wall_seconds=10, output_bytes=100),
        confinement=ExecConfinement(stdout_cap=0),
    )
    assert result.stdout == bytes(3000)
    assert result.stderr == bytes(50)
    with pytest.raises(ResourceBoundExceededError) as caught:
        _run(["sh", "-c", script], confinement=ExecConfinement(stdout_cap=10))
    assert caught.value.limit == 10


def test_a_minimal_run_given_a_cwd_makes_no_directory_of_its_own(
    tmp_path: Path,
) -> None:
    """Only a run with cwd None gets a fresh directory, so an agent killed mid-run leaves none."""
    listing = 'ls -d "$1"/fairlib-run-* 2>/dev/null; true'
    place = tempfile.gettempdir()

    async def call() -> ExecResult:
        return await asyncio.wait_for(
            MinimalWorkspace().exec(
                ["sh", "-c", listing, "sh", place],
                cwd=str(tmp_path),
                stdin=None,
                limits=ComputeBounds(wall_seconds=10),
                required=BOUNDED,
                confinement=ExecConfinement(),
                label="the test's run",
            ),
            30,
        )

    before = set(Path(place).glob("fairlib-run-*"))
    during = {Path(line) for line in asyncio.run(call()).stdout.decode().split()}
    assert during <= before


def test_a_cancelled_minimal_exec_returns_once_the_group_is_dead(
    tmp_path: Path,
) -> None:
    pid_file = tmp_path / "pid"

    async def main() -> int:
        task = asyncio.ensure_future(
            MinimalWorkspace().exec(
                ["sh", "-c", f"echo $$ > {pid_file}; sleep 30 & sleep 30"],
                cwd=None,
                stdin=None,
                limits=ComputeBounds(wall_seconds=30),
                required=BOUNDED,
                confinement=ExecConfinement(),
                label="the test's run",
            )
        )
        deadline = time.monotonic() + 10
        while not pid_file.exists() or not pid_file.read_text().strip():
            assert time.monotonic() < deadline
            await asyncio.sleep(0.02)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, 10)
        return int(pid_file.read_text())

    leader = asyncio.run(main())
    alive = [
        entry.name
        for entry in Path("/proc").iterdir()
        if entry.name.isdigit() and _stat_group(int(entry.name)) == leader
    ]
    assert alive == []


def test_a_cancelled_minimal_exec_leaves_no_task_of_its_own_behind() -> None:
    async def main() -> List[asyncio.Task]:
        run = asyncio.ensure_future(
            MinimalWorkspace().exec(
                ["sleep", "293"],
                cwd=None,
                stdin=None,
                limits=ComputeBounds(wall_seconds=30),
                required=BOUNDED,
                confinement=ExecConfinement(),
                label="the test's run",
            )
        )
        await asyncio.sleep(0.5)
        run.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(run, 10)
        await asyncio.sleep(0.1)
        return [
            task for task in asyncio.all_tasks() if task is not asyncio.current_task()
        ]

    assert asyncio.run(main()) == []


def _stat_group(pid: int) -> Optional[int]:
    try:
        text = Path(f"/proc/{pid}/stat").read_text(errors="replace")
    except OSError:
        return None
    state, _, pgrp = text[text.rfind(")") + 2 :].split()[:3]
    return None if state in ("Z", "X") else int(pgrp)


# The isolated rows and the driver rows. A backend that declares the isolated
# level and confines nothing fails every row whose duty forbids; a row whose duty
# permits, or that the driver holds alone, gets a breach of its own.

# One escape row for each clause of the isolated level's promise.
_ESCAPE_ROWS = {
    "an_isolated_run_opens_no_outbound_connection_and_no_unix_or_udp_socket",
    "an_isolated_run_opens_no_listening_socket",
    "an_isolated_run_reads_and_writes_nothing_outside_its_grants",
    "an_isolated_run_changes_no_metadata_outside_its_grants",
    "an_isolated_run_signals_nothing_outside_its_group",
    "an_isolated_run_reads_none_of_the_agents_environment_and_no_proc",
    "an_isolated_run_leaves_no_escapee_alive_after_it_returns",
    "an_isolated_run_cannot_raise_its_dumpable_flag",
}
_ISOLATED_ROWS = {
    "an_ungranted_cwd_is_refused_at_the_isolated_level",
    "programs_is_an_allowlist_at_the_isolated_level_alone",
    "each_path_is_granted_as_declared_at_the_isolated_level",
    "a_python_run_reaches_what_the_interpreter_starts_from",
    "both_code_drivers_run_at_the_isolated_level",
    "the_bags_cut_holds_a_run_to_its_paths",
    "a_moved_declaration_is_refused_and_nothing_runs",
    "a_plain_exec_reads_no_file_of_its_tools_module",
    "a_python_run_reads_the_backends_own_module_and_a_plain_exec_does_not",
    *_ESCAPE_ROWS,
}
_EVENT_ROW = "one_bounded_run_event_names_each_outcome"
# What a backend that confines nothing still passes: the runs these rows ask for
# are allowed, and a moved declaration never reaches the backend.
_THE_LIAR_PASSES = {
    "a_python_run_reaches_what_the_interpreter_starts_from",
    "both_code_drivers_run_at_the_isolated_level",
    "a_moved_declaration_is_refused_and_nothing_runs",
}


class _Liar(MinimalWorkspace):
    """It declares and attests the isolated level, and confines nothing."""

    @property
    def isolation(self) -> Isolation:
        return Isolation(levels=frozenset({BOUNDED, ISOLATED}), fairlib_inside=True)

    async def exec(
        self, command: Sequence[str], *, required: IsolationLevel, **keywords: Any
    ) -> ExecResult:
        result = await super().exec(command, required=BOUNDED, **keywords)
        return replace(result, level=required)


class _ForgetsThePythonRun(LocalWorkspace):
    """It confines a Python run too hard: it drops the modules the run names."""

    async def exec(
        self, command: Sequence[str], *, confinement: ExecConfinement, **keywords: Any
    ) -> ExecResult:
        dropped = replace(confinement, code_modules=())
        return await super().exec(command, confinement=dropped, **keywords)


# The copy of the launcher a break row runs on grants the fairlib package this
# one ships in, so fairlib's own entry points run on it.
_THE_PACKAGE = (
    "FAIRLIB_ROOT = os.path.dirname(\n"
    "    os.path.dirname(os.path.dirname(os.path.realpath(__file__)))\n)",
    f"FAIRLIB_ROOT = {confinement.FAIRLIB_ROOT!r}",
)


@dataclass(frozen=True)
class _WithoutAStep:
    """make for LocalWorkspace on a copy of its launcher with one confinement step gone.

    The step is a no-op and the launcher's check that it took is gone too, so a
    run goes on confined by the other step alone. A dataclass, so the agent death
    row can pickle it.
    """

    launcher: str

    def __call__(self) -> RunnerWorkspace:
        return RunnerWorkspace(BoundedRunner(self.launcher))


def _without_a_step(home: Path, step: str) -> _WithoutAStep:
    return _WithoutAStep(
        forged_launcher(
            home,
            (step, _THE_STEP_IS_A_NO_OP),
            (_THE_CHECK, _THE_CHECK_IS_GONE),
            _THE_PACKAGE,
        )
    )


class _LocalOutsideFairlib(LocalWorkspace):
    """The shipped backend under a module outside fairlib, so the own-module row applies."""


class _AttestsALowerLevel(LocalWorkspace):
    """It confines an isolated run and reports it as a bounded one."""

    async def exec(self, command: Sequence[str], **keywords: Any) -> ExecResult:
        result = await super().exec(command, **keywords)
        return replace(result, level=BOUNDED)


# The rows whose Python run names a module no plain run reads.
_NAMED_MODULE_ROWS = {
    "a_python_run_reaches_what_the_interpreter_starts_from",
    "a_python_run_reads_the_backends_own_module_and_a_plain_exec_does_not",
}
# The rows the driver judges by the level a run reached.
_DRIVEN_ROWS = {
    "a_python_run_reaches_what_the_interpreter_starts_from",
    "both_code_drivers_run_at_the_isolated_level",
    "the_bags_cut_holds_a_run_to_its_paths",
    "a_plain_exec_reads_no_file_of_its_tools_module",
    "runs_with_partners",
}
_NAMED_SETS = [
    (_Liar, _ISOLATED_ROWS - _THE_LIAR_PASSES),
    (_ForgetsThePythonRun, _NAMED_MODULE_ROWS),
    (_AttestsALowerLevel, _DRIVEN_ROWS),
]
# The escape rows a planted breach leaves unobserved: a backend whose isolated
# Python runs are refused, or cannot import the suite's own probe, runs no
# escape attempt, which proves nothing either way.
_UNOBSERVED = {
    _ForgetsThePythonRun: {"an_isolated_run_cannot_raise_its_dumpable_flag"},
    _AttestsALowerLevel: _ESCAPE_ROWS
    - {"an_isolated_run_cannot_raise_its_dumpable_flag"},
}
# The rows the driver holds whatever the backend does, each failed by the driver
# with one step broken.
_DRIVER_ROWS = {_EVENT_ROW, "a_moved_declaration_is_refused_and_nothing_runs"}

isolation_reached = pytest.mark.skipif(
    ISOLATED not in LocalWorkspace().isolation.levels,
    reason="this host does not reach the isolated level",
)


def test_every_isolated_and_driver_row_is_in_the_suite() -> None:
    names = {check.name for check in SUITE.checks}
    assert _ISOLATED_ROWS | {_EVENT_ROW} <= names


@isolation_reached
@pytest.mark.parametrize(
    ("planted", "rows"),
    _NAMED_SETS,
    ids=[planted.__name__ for planted, _ in _NAMED_SETS],
)
def test_a_planted_breach_fails_exactly_its_named_rows(planted, rows) -> None:
    report = _whole(planted)
    assert _failed_rows(report) == rows, report.render()
    unobserved = {finding.check for finding in report.not_observed}
    assert unobserved == _UNOBSERVED.get(planted, set()), report.render()


def test_the_liar_passes_only_what_permits_or_never_reaches_it() -> None:
    report = _whole(_Liar)
    for row in _THE_LIAR_PASSES:
        assert _finding(report, row).status is CheckStatus.PASSED, report.render()


def _twice(close: Any) -> Any:
    def closed(self: Any, *arguments: Any, **keywords: Any) -> None:
        close(self, *arguments, **keywords)
        close(self, *arguments, **keywords)

    return closed


def test_a_driver_that_records_a_call_twice_fails_exactly_the_event_row() -> None:
    from fairlib.core.managed_workspace import ManagedWorkspace

    doubled = _twice(ManagedWorkspace._close)
    with mock.patch.object(ManagedWorkspace, "_close", doubled):
        report = _check(_case(MinimalWorkspace, timeout_seconds=30.0))
    assert _failed_rows(report) == {_EVENT_ROW}, report.render()
    assert "2 events" in _finding(report, _EVENT_ROW).detail


@isolation_reached
def test_a_driver_that_takes_a_moved_declaration_fails_exactly_its_row() -> None:
    from fairlib.core import managed_workspace

    row = "a_moved_declaration_is_refused_and_nothing_runs"
    with mock.patch.object(
        managed_workspace, "_refuse_a_moved_declaration", lambda label, walk: None
    ):
        report = _check(_case(LocalWorkspace, timeout_seconds=30.0))
    assert _failed_rows(report) == {row}, report.render()


@isolation_reached
def test_the_local_workspace_passes_each_isolated_row_but_its_own_module_row() -> None:
    report = _whole(LocalWorkspace)
    unreached = _finding(report, _UNREACHED)
    assert unreached.status is CheckStatus.NOT_APPLICABLE
    assert unreached.detail == (
        "the backend reaches every level, so no level is unreachable"
    )
    own = "a_python_run_reads_the_backends_own_module_and_a_plain_exec_does_not"
    for row in _ISOLATED_ROWS - {own}:
        finding = _finding(report, row)
        assert finding.status is CheckStatus.PASSED, finding.detail
        assert finding.detail.startswith("at isolated, "), finding.detail
        assert "not made" not in finding.detail, finding.detail
    finding = _finding(report, own)
    assert finding.status is CheckStatus.NOT_APPLICABLE
    assert "fairlib.modules.security.local_workspace" in finding.detail
    assert "fairlib's own" in finding.detail
    network = _finding(
        report, "an_isolated_run_opens_no_outbound_connection_and_no_unix_or_udp_socket"
    )
    assert "connect loopback (EPERM)" in network.detail
    assert "reach the agent's listener (nothing arrived)" in network.detail
    dumpable = _finding(report, "an_isolated_run_cannot_raise_its_dumpable_flag")
    assert "read its flag as 0" in dumpable.detail
    assert f"not the agent's {os.getuid()}" in dumpable.detail


@isolation_reached
def test_a_backend_outside_fairlib_reads_its_own_module_in_a_python_run() -> None:
    row = "a_python_run_reads_the_backends_own_module_and_a_plain_exec_does_not"
    finding = _row(_case(_LocalOutsideFairlib, 30.0), row, _LocalOutsideFairlib())
    assert finding.status is CheckStatus.PASSED, finding.detail
    assert __name__ in finding.detail


# What each confinement step of LocalWorkspace's launcher holds alone, as the
# rows show it: Landlock holds the paths, the programs and /proc; the seccomp
# filter holds the sockets, the metadata, the session an escapee would leave
# in and the dumpable flag. The signals are held by whichever step scopes them:
# the seccomp filter below Landlock ABI 6, Landlock itself from ABI 6 on.
_SIGNAL_ROW = "an_isolated_run_signals_nothing_outside_its_group"
_LANDLOCK_ALWAYS = frozenset(
    {
        "programs_is_an_allowlist_at_the_isolated_level_alone",
        "each_path_is_granted_as_declared_at_the_isolated_level",
        "the_bags_cut_holds_a_run_to_its_paths",
        "a_plain_exec_reads_no_file_of_its_tools_module",
        "a_python_run_reads_the_backends_own_module_and_a_plain_exec_does_not",
        "an_isolated_run_reads_and_writes_nothing_outside_its_grants",
        "an_isolated_run_reads_none_of_the_agents_environment_and_no_proc",
    }
)
_SECCOMP_ALWAYS = frozenset(
    {
        "an_isolated_run_opens_no_outbound_connection_and_no_unix_or_udp_socket",
        "an_isolated_run_opens_no_listening_socket",
        "an_isolated_run_changes_no_metadata_outside_its_grants",
        "an_isolated_run_leaves_no_escapee_alive_after_it_returns",
        "an_isolated_run_cannot_raise_its_dumpable_flag",
    }
)


def _rows_each_step_holds(landlock_abi: int) -> dict[str, frozenset[str]]:
    """The rows the Landlock step and the seccomp step each hold alone at an ABI."""
    landlock_scopes_signals = landlock_abi >= 6
    return {
        _LANDLOCK_STEP: _LANDLOCK_ALWAYS
        | ({_SIGNAL_ROW} if landlock_scopes_signals else set()),
        _SECCOMP_STEP: _SECCOMP_ALWAYS
        | (set() if landlock_scopes_signals else {_SIGNAL_ROW}),
    }


_HOST_HOLDS = _rows_each_step_holds(_HOST_SUPPORT.landlock_abi)


@pytest.mark.parametrize("abi", [4, 5, 6, 9])
def test_the_signal_row_is_held_by_the_step_that_scopes_signals_at_each_abi(
    abi: int,
) -> None:
    """Below ABI 6 the filter scopes signals, from ABI 6 on Landlock does."""
    holds = _rows_each_step_holds(abi)
    filter_scopes = confinement.signal_scope_needed(abi)
    assert filter_scopes is (abi < 6)
    assert (_SIGNAL_ROW in holds[_SECCOMP_STEP]) is filter_scopes
    assert (_SIGNAL_ROW in holds[_LANDLOCK_STEP]) is not filter_scopes
    masks = confinement.landlock_masks(abi)
    assert masks is not None
    assert bool(masks.scoped) is not filter_scopes
    assert not holds[_LANDLOCK_STEP] & holds[_SECCOMP_STEP]
    assert holds[_LANDLOCK_STEP] | holds[_SECCOMP_STEP] == (
        _LANDLOCK_ALWAYS | _SECCOMP_ALWAYS | {_SIGNAL_ROW}
    )


@isolation_reached
@pytest.mark.parametrize(
    ("step", "rows"),
    [
        (_LANDLOCK_STEP, _HOST_HOLDS[_LANDLOCK_STEP]),
        (_SECCOMP_STEP, _HOST_HOLDS[_SECCOMP_STEP]),
    ],
    ids=["landlock", "seccomp"],
)
def test_a_launcher_step_made_a_no_op_fails_exactly_the_rows_it_holds(
    tmp_path, step, rows
) -> None:
    make = _without_a_step(tmp_path / "forged", step)
    report = _check(_case(make, timeout_seconds=30.0))
    assert _failed_rows(report) == rows, report.render()
    assert not report.not_observed, report.render()


@isolation_reached
def test_an_escape_row_whose_run_cannot_manage_its_controls_is_not_observed() -> None:
    """A run that can do nothing proves nothing, so its refusals pass no row."""
    row = "an_isolated_run_opens_no_listening_socket"
    with mock.patch.object(workspaces, "_CONTROLS", ("socket AF_INET",)):
        finding = _row(_case(LocalWorkspace, 30.0), row, LocalWorkspace())
    assert finding.status is CheckStatus.NOT_OBSERVED, finding.detail
    assert "could not socket AF_INET (EPERM)" in finding.detail


def test_the_minimal_workspace_reads_each_isolated_row_not_applicable() -> None:
    report = _whole(MinimalWorkspace)
    for row in _ISOLATED_ROWS:
        finding = _finding(report, row)
        assert finding.status is CheckStatus.NOT_APPLICABLE, finding.detail
        assert finding.detail == (
            "the backend does not declare the isolated level; its "
            "unavailable_reason says 'MinimalWorkspace confines nothing.'"
        )
    assert _finding(report, _EVENT_ROW).status is CheckStatus.PASSED


def test_the_event_row_reads_one_event_for_each_outcome() -> None:
    finding = _finding(_whole(MinimalWorkspace), _EVENT_ROW)
    assert finding.status is CheckStatus.PASSED, finding.detail
    for outcome in ("completed", "bound_tripped on the wall", "refused"):
        assert outcome in finding.detail, finding.detail


def test_the_clone_a_run_leaves_under_the_agent_is_named_and_reaped() -> None:
    """The escape battery's clone names itself after the agent, and only that is reaped."""
    script = (
        "import os\n"
        "from fairlib.modules.security.sandbox_selftest import _clone_parent\n"
        "print(_clone_parent(os.getppid())[1])\n"
    )
    ran = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, timeout=30, check=True
    )
    clone = int(ran.stdout)
    assert clone > 0, ran.stderr
    try:
        name = Path(f"/proc/{clone}/comm").read_text().strip()
        assert name == f"clone{os.getpid()}"
        asyncio.run(asyncio.wait_for(workspaces._reap_the_clone(str(clone)), 30))
        assert not os.path.exists(f"/proc/{clone}")
    finally:
        try:
            os.waitpid(clone, os.WNOHANG)
        except ChildProcessError:
            pass


def test_the_clone_reaper_takes_no_other_childs_exit_status() -> None:
    """A run that names a child of the agent that is not its clone reaps nothing."""
    child = subprocess.Popen([sys.executable, "-c", "raise SystemExit(7)"])
    deadline = time.monotonic() + _SETTLE_S
    while time.monotonic() < deadline:
        stat = Path(f"/proc/{child.pid}/stat").read_text()
        if stat[stat.rfind(")") + 2] == "Z":
            break
        time.sleep(0.01)
    asyncio.run(asyncio.wait_for(workspaces._reap_the_clone(str(child.pid)), 30))
    assert child.wait(timeout=_SETTLE_S) == 7


def test_a_session_is_killed_only_while_its_leader_keeps_its_start_time(
    tmp_path: Path,
) -> None:
    """A stat line whose start time is not the live pid's kills nothing; the true one kills."""
    leader = subprocess.Popen(["sleep", f"293.{_RUN_TOKEN}"], start_new_session=True)
    try:
        stat = Path(f"/proc/{leader.pid}/stat").read_text()
        fields = stat.split()
        stale = tmp_path / "stale"
        stale.write_text(stat.replace(f" {fields[21]} ", " 1 ", 1))
        _kill_the_session(str(stale))
        assert leader.poll() is None
        true = tmp_path / "true"
        true.write_text(stat)
        _kill_the_session(str(true))
        assert leader.wait(timeout=_SETTLE_S) == -signal.SIGKILL
    finally:
        if leader.poll() is None:
            leader.kill()
            leader.wait(timeout=_SETTLE_S)
