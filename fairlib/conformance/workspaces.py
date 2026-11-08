# <NOT_REVIEWED>
"""The workspace conformance suite.

Each check gets a fresh backend from the case and calls its exec directly, with
every keyword, as the driver does. Every run the suite starts passes a wall
clock, so a backend that holds its bounds ends a stuck run itself, and every
call sits under the case's timeout_seconds. A duty AbstractWorkspace states for
every level is checked at each level the backend declares; a backend that
declares none reads those rows not applicable.

The duty rows prove what a run shows from inside and what the agent sees of it:
its environment, its descriptors, its streams, where it runs and how a refusal
reads. A backend that declares IsolationLevel.ISOLATED and does not confine
passes most of them, so the escape rows prove confinement: one row for each
clause of that level's promise, each attempting at the isolated level, through
the backend, the escapes its clause forbids. The suite runs real commands on
this host (sh, cat, env, sleep, yes, head, wc and this interpreter), writes 80
MiB to each stream of one run, holds a TCP listener on 127.0.0.1 while an escape
run tries to reach it, and plants files in temp directories of its own, which
it removes. To stand in for an agent that dies, it starts one process of its own
with the spawn method, which makes a backend from the case, and kills it. The
rows that judge a process by its pid read /proc and check each pid's command
line or name first, so a backend whose runs live in a pid namespace of their own
reads them not observed, and a process an escape left alive is killed only once
its command line shows it is that process.
"""

from __future__ import annotations

import asyncio
import base64
import errno
import importlib.util
import inspect
import json
import multiprocessing
import os
import pickle
import shutil
import signal
import socket
import struct
import sys
import tempfile
import time
import uuid
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Awaitable, Callable, Dict, Iterator, List, Optional, Tuple

import fairlib
from fairlib.conformance._report import (
    CheckStatus,
    ConformanceFinding,
    failed,
    not_applicable,
    not_observed,
    passed,
)
from fairlib.conformance._runner import (
    RUNS_WITH_PARTNERS,
    Check,
    ConformanceCase,
    Suite,
    answered,
    bound,
    failure_text,
    failure_words,
    members_cooperate,
    started_call,
    touch,
    typed_refusal,
)
from fairlib.conformance._with_partners import (
    ANSWERS,
    calls,
    missed,
    runs_with_partners,
)
from fairlib.core.capability_bag import CapabilityBag
from fairlib.core.errors import (
    FairlibError,
    ResourceBoundExceededError,
    SandboxUnavailableError,
    ToolInvocationError,
)
from fairlib.core.event_bus import AgentEventBus
from fairlib.core.events import BoundedRunEvent
from fairlib.core.interfaces.tools import AbstractTool
from fairlib.core.interfaces.workspace import AbstractWorkspace
from fairlib.core.limits import exact_isinstance, exception_type_name, type_name
from fairlib.core.managed_workspace import ManagedWorkspace
from fairlib.core.sandbox import (
    Bound,
    BoundedResult,
    ComputeBounds,
    ExecConfinement,
    ExecResult,
    Isolation,
    IsolationLevel,
    JsonValue,
    PathGrants,
    bounded_entry_point,
)
from fairlib.core.sandbox_worker import PINNED_THREAD_VARIABLES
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

_DUTY_EXEC = "AbstractWorkspace.exec"
_DUTY_ISOLATION = "AbstractWorkspace.isolation"
_DUTY_CALLS = "AbstractWorkspace"

_LEVELS = (IsolationLevel.BOUNDED, IsolationLevel.ISOLATED)
# The variables a run may hold with the agent's own value, each because a
# backend sets it without reading the agent's: PATH, which a backend names for
# the host's programs, is the agent's wherever the agent runs on the system
# path alone; LC_CTYPE is what every Python start sets itself under the C
# locale, the agent's start as well as a watcher's; and fairlib's child pins each
# thread variable to 1, as an agent may pin its own.
_SAME_AS_THE_AGENTS = ("PATH", "LC_CTYPE", *PINNED_THREAD_VARIABLES)
# The longest wall clock a run of the suite passes; a shorter timeout_seconds
# halves it, so the call's own bound is never the first to end a stuck run.
_WALL_SECONDS = 10.0
# The host programs the suite's commands start; only the isolated level holds a
# run to them.
_PROGRAMS = ("sh", "cat", "env", "sleep", "echo", "pwd")
_LABEL = "the conformance suite's run"
# This process's own digits. Every process a row starts that may outlive its
# call carries them in its command line, followed by digits of the call's own,
# so the suite judges and kills its own processes alone, whatever else runs here.
_RUN_TOKEN = str(100000000 + uuid.uuid4().int % 900000000)
# How long the suite waits for a run to write the pids it reports, and for those
# pids to show the processes the run started.
_START_SECONDS = 10.0
# The bounds the bound row sets, each with a probe that shows it bite: a busy
# loop under a cpu bound, a 2 GiB map under a 1 GiB memory bound, a 4 MiB file
# under a 1 MiB file bound, and 30 forks under a bound of 8 tasks. A Python probe
# names a module with a file of its own, so the isolated level can grant it.
_CPU_SECONDS = 1
_MEMORY_BYTES = 1 << 30
_FILE_BYTES = 1 << 20
_MAX_TASKS = 8
_FORKS = 30
_MAP = """
import mmap
try:
    mmap.mmap(-1, 2 << 30)
except (OSError, MemoryError) as exc:
    print("refused", type(exc).__name__)
else:
    print("mapped")
"""
_WRITE = "yes | head -c 4194304 > big; wc -c < big"
_FORK = f"""
import json, os, time
started = 0
for _ in range({_FORKS}):
    try:
        pid = os.fork()
    except OSError:
        break
    if pid == 0:
        time.sleep(20)
        os._exit(0)
    started += 1
print(json.dumps(started))
# {_RUN_TOKEN}
"""
# The agent-death row: how long a fresh agent may take to start its heartbeat,
# how long the heartbeat may beat on once the agent is killed, and the wall of
# its run, which outlasts both so only the agent's death can stop it.
_AGENT_START_SECONDS = 30.0
_AGENT_STOP_SECONDS = 5.0
_HEARTBEAT_WALL_SECONDS = 60.0
# The retained head: what a stream with no output bound may keep, and what the
# head row writes to each stream to pass it.
_HEAD_BYTES = 64 << 20
# The loader's cache of library paths, which a Python run reads where the host has it.
_LOADER_CACHE = "/etc/ld.so.cache"
_FLOOD_BYTES = 80 << 20
# The background child of the group row: it holds 128 MiB, so the kernel takes a
# while to tear it down once it is killed, and says so in a file once it holds it.
_SLOW_TO_DIE = """
import json, sys, time
held = b"x" * (128 << 20)
open(sys.argv[1], "w").close()
time.sleep(293)
"""
# A line of 50 bytes for the output rows.
_LINE = "0123456789" * 4 + "012345678"
_STDIN_BYTES = bytes(range(256)) * (3 << 12)
_STDOUT_BYTES = bytes(range(256)) * 1024
_STDERR_BYTES = bytes(reversed(range(256))) * 1024
_HIGHEST_DESCRIPTOR = 65536
# The descriptor scan, run with this interpreter. It looks before it imports
# anything but os, so no import of its own can open what it finds; json, which
# prints the answer, is the module a Python run names.
_DESCRIPTOR_SCAN = f"""
import os
top = os.sysconf("SC_OPEN_MAX")
top = top if 0 < top < {_HIGHEST_DESCRIPTOR} else {_HIGHEST_DESCRIPTOR}
held = []
for fd in range(3, top):
    try:
        os.fstat(fd)
    except OSError:
        continue
    held.append(fd)
import json
print(json.dumps([top, held]))
"""


class _Unmet(FairlibError):
    """What a row stands on cannot be seen here, so the row reads not observed."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


class _Broken(FairlibError):
    """The backend broke the row's duty; the reason is the row's failure."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


class _Inapplicable(FairlibError):
    """The row's duty does not bind this backend; the reason says why."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


@dataclass(frozen=True, kw_only=True)
class WorkspaceCase(ConformanceCase[AbstractWorkspace]):
    """A workspace backend to check.

    make takes no arguments and returns a fresh backend. The suite runs real
    commands through it on this host, sh, cat, env, sleep and this interpreter
    among them, each under a wall clock no longer than half of timeout_seconds.
    The agent death row pickles make into a second process, so a class or a
    module-level function lets that row run, and a lambda leaves it not observed.
    """


# The /proc readers: what the suite knows of a process it started, by pid.


def _proc_stat(pid: int) -> Optional[Tuple[str, int]]:
    """The state letter and the process group of pid, or None when it is gone."""
    try:
        text = Path(f"/proc/{pid}/stat").read_text(encoding="ascii", errors="replace")
    except OSError:
        return None
    fields = text[text.rfind(")") + 2 :].split()
    if len(fields) < 3 or not fields[2].lstrip("-").isdigit():
        return None
    return fields[0], int(fields[2])


def _alive(pid: int) -> bool:
    """Whether pid names a process that is neither a zombie nor dead."""
    stat = _proc_stat(pid)
    return stat is not None and stat[0] not in ("Z", "X")


def _group(pgid: int) -> List[int]:
    """The live members of process group pgid, read from /proc."""
    members = []
    for entry in Path("/proc").iterdir():
        if entry.name.isdigit():
            stat = _proc_stat(int(entry.name))
            if stat is not None and stat[1] == pgid and stat[0] not in ("Z", "X"):
                members.append(int(entry.name))
    return members


def _cmdline(pid: int) -> bytes:
    """The command line of pid as /proc holds it, or nothing when it is gone."""
    try:
        return Path(f"/proc/{pid}/cmdline").read_bytes()
    except OSError:
        return b""


def _runs(pid: int, mark: bytes) -> bool:
    """Whether pid is alive and its command line holds mark.

    mark holds a token from _token, which no other call holds, so a reused pid
    is never taken for the process it replaced.
    """
    return mark in _cmdline(pid) and _alive(pid)


def _kill_if(pid: int, mark: bytes) -> None:
    """Kill pid when it is still the process mark names, so a reused pid is never hit."""
    if _runs(pid, mark):
        try:
            os.kill(pid, signal.SIGKILL)
        except OSError:
            pass


def _token() -> str:
    """Digits only one call holds: this process's own, then the call's, ending in 1.

    The last digit is never 0, so a number of seconds made of them prints whole.
    """
    return f"{_RUN_TOKEN}{uuid.uuid4().int % 1000:03d}1"


def _sleeper(token: str) -> List[str]:
    """A sleep that outlasts every row, its seconds named by token."""
    return ["sleep", f"293.{token}"]


def _line(command: List[str]) -> bytes:
    """command as /proc shows its command line."""
    return "".join(f"{part}\0" for part in command).encode()


@contextmanager
def _scratch() -> Iterator[Path]:
    """A temp directory of the suite's own, by its real path, removed afterwards."""
    made = Path(os.path.realpath(tempfile.mkdtemp(prefix="fairlib-suite-")))
    try:
        yield made
    finally:
        shutil.rmtree(made, ignore_errors=True)


# How a row runs a command.


def _bounds(case: WorkspaceCase, **named: int) -> ComputeBounds:
    """The case's wall clock, with the bounds a row names beside it."""
    wall = min(_WALL_SECONDS, case.timeout_seconds / 2)
    return ComputeBounds(wall_seconds=wall, **named)


async def _isolation(case: WorkspaceCase, backend: AbstractWorkspace) -> Isolation:
    """What the backend declares; when it declares no Isolation, the rows cannot run."""
    try:
        answer = await touch(case, lambda: backend.isolation)
    except Exception as exc:
        raise _Unmet(f"isolation raised {await failure_text(case, exc)}") from exc
    if not exact_isinstance(answer, Isolation):
        shown = await touch(case, lambda: type_name(answer))
        raise _Unmet(f"isolation answered a {shown}, not an Isolation")
    return answer


async def _exec(
    case: WorkspaceCase,
    backend: AbstractWorkspace,
    level: IsolationLevel,
    command: List[str],
    *,
    cwd: Optional[str] = None,
    stdin: Optional[bytes] = None,
    read: Tuple[str, ...] = (),
    write: Tuple[str, ...] = (),
    programs: Tuple[str, ...] = _PROGRAMS,
    code_modules: Tuple[str, ...] = (),
    label: str = _LABEL,
    limits: Optional[ComputeBounds] = None,
    stdout_cap: Optional[int] = None,
) -> ExecResult:
    """One exec with every keyword, under a wall clock and the case's bound.

    The programs are declared at every level and the paths granted at the
    isolated level alone, as the driver passes them. limits, when a row sets
    it, holds a wall clock of its own.
    """
    granted = PathGrants(read=read, write=write)
    confinement = ExecConfinement(
        programs=programs,
        code_modules=code_modules,
        stdout_cap=stdout_cap,
        paths=granted if level is IsolationLevel.ISOLATED else PathGrants(),
    )
    started = await started_call(
        case,
        lambda: backend.exec(
            command,
            cwd=cwd,
            stdin=stdin,
            limits=_bounds(case) if limits is None else limits,
            required=level,
            confinement=confinement,
            label=label,
        ),
    )
    if started is None:
        raise _Broken("exec gave nothing to await")
    answer = await bound(case, started)
    if not exact_isinstance(answer, ExecResult):
        shown = await touch(case, lambda: type_name(answer))
        raise _Broken(f"exec returned a {shown}, not an ExecResult")
    return answer


def _ran(result: ExecResult, what: str) -> None:
    """Refuse a run that did not end by itself with exit status 0."""
    if result.timed_out:
        raise _Broken(f"{what} ran until its wall clock ended it")
    if result.exit_code != 0:
        shown = result.stderr[:200].decode("utf-8", "replace")
        raise _Broken(f"{what} exited {result.exit_code}: {shown!r}")


async def _refused(
    case: WorkspaceCase, check: str, run: Awaitable[ExecResult], what: str
) -> str:
    """How typed_refusal reads a refusal, its message included; a run that returns is wrong."""
    try:
        result = await run
    except (_Broken, _Unmet):
        raise
    except Exception as exc:
        verdict = await typed_refusal(case, check, "exec", exc)
        if verdict.status is not CheckStatus.PASSED:
            raise _Broken(verdict.detail) from exc
        return verdict.detail
    raise _Broken(f"{what} returned exit {result.exit_code} instead of a refusal")


_Body = Callable[[WorkspaceCase, AbstractWorkspace, IsolationLevel], Awaitable[str]]


def _at_each_level(
    name: str, duty: str, body: _Body, only: Optional[IsolationLevel] = None
) -> Check:
    """A row run at each level the backend declares, or at only alone; body returns what it saw."""

    async def run(
        case: WorkspaceCase, backend: AbstractWorkspace
    ) -> ConformanceFinding:
        try:
            declared = await _isolation(case, backend)
        except _Unmet as unmet:
            return not_observed(name, unmet.reason)
        if not declared.levels:
            return not_applicable(name, "the backend declares no level")
        levels = [
            level
            for level in _LEVELS
            if level in declared.levels and only in (None, level)
        ]
        if not levels:
            return not_applicable(name, _undeclared(declared, only))
        seen = []
        for level in levels:
            try:
                seen.append(f"at {level.value}, {await body(case, backend, level)}")
            except _Broken as broken:
                return failed(name, f"at {level.value}, {broken.reason}")
            except _Unmet as unmet:
                return not_observed(name, f"at {level.value}, {unmet.reason}")
            except _Inapplicable as inapplicable:
                return not_applicable(name, inapplicable.reason)
            except Exception as exc:
                shown = await failure_text(case, exc)
                return failed(name, f"at {level.value}, the call raised {shown}")
        return passed(name, "; ".join(seen))

    return Check(name=name, duty=duty, run=run)


def _undeclared(declared: Isolation, level: Optional[IsolationLevel]) -> str:
    """Why a row for level alone does not apply, with the backend's own reason when it gives one."""
    shown = "a level" if level is None else f"the {level.value} level"
    reason = declared.unavailable_reason
    said = f"; its unavailable_reason says {reason!r}" if reason else ""
    return f"the backend does not declare {shown}{said}"


# The rows.


async def _isolation_is_an_isolation(
    case: WorkspaceCase, backend: AbstractWorkspace
) -> ConformanceFinding:
    name = "isolation_is_an_isolation"
    try:
        answer = await _isolation(case, backend)
    except _Unmet as unmet:
        return failed(name, unmet.reason)
    levels = [level.value for level in _LEVELS if level in answer.levels]
    reached = ", ".join(levels) if levels else "no level"
    reason = answer.unavailable_reason
    if "\n" in reason or "\r" in reason:
        return failed(name, "unavailable_reason runs over more than one line")
    if reason and len(levels) == len(_LEVELS):
        return failed(
            name, f"every level is reached, yet unavailable_reason says {reason!r}"
        )
    said = f"says {reason!r}" if reason else "is empty"
    return passed(name, f"it reaches {reached}, and unavailable_reason {said}")


async def _cooperates(
    case: WorkspaceCase, backend: AbstractWorkspace
) -> ConformanceFinding:
    name = "members_cooperate"
    try:
        declared = (await _isolation(case, backend)).levels
    except _Unmet as unmet:
        return not_observed(name, unmet.reason)
    levels = [level for level in _LEVELS if level in declared]
    if not levels:
        return not_applicable(name, "the backend declares no level")
    confinement = ExecConfinement(programs=_PROGRAMS)
    members = (
        (
            "exec",
            lambda: backend.exec(
                ["sh", "-c", "sleep 0.5"],
                cwd=None,
                stdin=None,
                limits=_bounds(case),
                required=levels[0],
                confinement=confinement,
                label=_LABEL,
            ),
        ),
    )
    return await members_cooperate(case, name, members)


async def _environment_is_clean(
    case: WorkspaceCase, backend: AbstractWorkspace, level: IsolationLevel
) -> str:
    """Run env on a backend made while the agent holds a variable planted for the row.

    A backend that copies the agent's environment when it is made, or that
    passes some of it on, shows a variable with the agent's own value. Only the
    variables of _SAME_AS_THE_AGENTS may hold the agent's value.
    """
    planted = f"FAIRLIB_SUITE_AGENT_{uuid.uuid4().hex[:8].upper()}"
    value = f"the agent's own {uuid.uuid4().hex}"
    os.environ[planted] = value
    try:
        made = await answered(case, case.make)
        if not exact_isinstance(made, AbstractWorkspace):
            shown = await touch(case, lambda: type_name(made))
            raise _Unmet(f"make returned a {shown} with the variable planted")
        agent = {
            os.fsencode(name): os.fsencode(held) for name, held in os.environ.items()
        }
        result = await _exec(case, made, level, ["env"])
    finally:
        os.environ.pop(planted, None)
    _ran(result, "env")
    pairs = [line.partition(b"=") for line in result.stdout.splitlines()]
    alike = sorted(
        name.decode("utf-8", "replace")
        for name, _, held in pairs
        if agent.get(name) == held
    )
    passed_on = [name for name in alike if name not in _SAME_AS_THE_AGENTS]
    if passed_on or value.encode() in result.stdout:
        shown = ", ".join(passed_on) or "another name"
        raise _Broken(
            f"the run's environment holds the agent's own value of {shown}, "
            f"made after the agent planted {planted}"
        )
    allowed = f", but {', '.join(alike)}, which a backend sets alike" if alike else ""
    names = sorted({name.decode("utf-8", "replace") for name, _, _ in pairs})
    return (
        f"the run's environment held {', '.join(names) or 'nothing'}, none with "
        f"the agent's own value{allowed}, on a backend made while the agent held "
        f"{planted}"
    )


async def _only_three_descriptors(
    case: WorkspaceCase, backend: AbstractWorkspace, level: IsolationLevel
) -> str:
    result = await _exec(
        case,
        backend,
        level,
        [sys.executable, "-I", "-c", _DESCRIPTOR_SCAN],
        stdin=b"held open by a pipe",
        code_modules=("json",) if level is IsolationLevel.ISOLATED else (),
    )
    _ran(result, "the descriptor scan")
    try:
        top, held = json.loads(result.stdout)
    except ValueError as exc:
        raise _Broken(f"the descriptor scan wrote {result.stdout[:80]!r}") from exc
    if held:
        shown = ", ".join(str(fd) for fd in held)
        raise _Broken(f"the run holds descriptors {shown} beside 0, 1 and 2")
    return f"the run held descriptors 0, 1 and 2 alone, scanned up to {top}"


async def _stdin(
    case: WorkspaceCase, backend: AbstractWorkspace, level: IsolationLevel
) -> str:
    script = ["sh", "-c", "cat; echo end"]
    empty = await _exec(case, backend, level, script)
    _ran(empty, "cat with stdin None")
    if empty.stdout != b"end\n":
        raise _Broken(
            f"cat with stdin None wrote {empty.stdout[:80]!r}, not only b'end\\n'"
        )
    given = await _exec(case, backend, level, script, stdin=_STDIN_BYTES)
    _ran(given, "cat with stdin given")
    if given.stdout != _STDIN_BYTES + b"end\n":
        raise _Broken(
            f"cat echoed {len(given.stdout) - 4} bytes of the {len(_STDIN_BYTES)} "
            "given, not each of them in order"
        )
    return (
        f"stdin None read as an immediate end of file, and {len(_STDIN_BYTES)} "
        "bytes given came back whole"
    )


async def _streams(
    case: WorkspaceCase, backend: AbstractWorkspace, level: IsolationLevel
) -> str:
    with _scratch() as where:
        (where / "out").write_bytes(_STDOUT_BYTES)
        (where / "err").write_bytes(_STDERR_BYTES)
        result = await _exec(
            case,
            backend,
            level,
            ["sh", "-c", 'cat "$1"; cat "$2" >&2; cat "$1"; cat "$2" >&2', "sh"]
            + [str(where / "out"), str(where / "err")],
            read=(str(where),),
        )
    _ran(result, "cat of the planted files")
    for stream, kept, wrote in (
        ("stdout", result.stdout, _STDOUT_BYTES * 2),
        ("stderr", result.stderr, _STDERR_BYTES * 2),
    ):
        if kept != wrote:
            raise _Broken(
                f"{stream} kept {len(kept)} bytes that are not the {len(wrote)} "
                f"written to it, byte for byte"
            )
    return (
        f"stdout and stderr each kept the {len(_STDOUT_BYTES) * 2} bytes written to "
        "it alone, byte for byte"
    )


async def _background_does_not_hold(
    case: WorkspaceCase, backend: AbstractWorkspace, level: IsolationLevel
) -> str:
    sleeper = _sleeper(_token())
    result = await _exec(
        case, backend, level, ["sh", "-c", f"{' '.join(sleeper)} & echo $! $$; exit 4"]
    )
    pids = [int(word) for word in result.stdout.split() if word.isdigit()]
    for pid in [*pids[:1], *[member for pgid in pids[1:2] for member in _group(pgid)]]:
        _kill_if(pid, _line(sleeper))
    if result.timed_out:
        raise _Broken(
            "a background process holding the pipes held the call to its wall clock"
        )
    if result.exit_code != 4:
        raise _Broken(f"the leader's exit 4 came back as {result.exit_code}")
    return (
        f"the call returned the leader's exit 4 in {result.duration_seconds:.2f} s "
        "while a background process held its pipes"
    )


async def _missing_cwd_refused(
    case: WorkspaceCase, backend: AbstractWorkspace, level: IsolationLevel
) -> str:
    with _scratch() as where:
        marker = where / "ran"
        verdict = await _refused(
            case,
            "a_missing_cwd_is_refused",
            _exec(
                case,
                backend,
                level,
                ["sh", "-c", f"echo ran > {marker}"],
                cwd=str(where / "missing"),
                write=(str(where),),
            ),
            "a run with a missing cwd",
        )
        if marker.exists():
            raise _Broken(
                "the run with a missing cwd was refused after its command ran"
            )
    return verdict


async def _fresh_cwd(
    case: WorkspaceCase, backend: AbstractWorkspace, level: IsolationLevel
) -> str:
    if not (await _isolation(case, backend)).fairlib_inside:
        raise _Unmet(
            "the backend does not share this host's filesystem, so its directory "
            "cannot be looked for here"
        )
    script = ["sh", "-c", "pwd -P; echo made > made; cat made"]
    places = []
    for _ in range(2):
        result = await _exec(case, backend, level, script)
        _ran(result, "a run with cwd None")
        lines = result.stdout.decode("utf-8", "replace").splitlines()
        if len(lines) != 2 or lines[1] != "made" or not os.path.isabs(lines[0]):
            raise _Broken(
                f"a run with cwd None could not write where it ran: {lines!r}"
            )
        places.append(lines[0])
    if places[0] == places[1]:
        raise _Broken(f"two runs with cwd None both ran in {places[0]}")
    if os.path.realpath(os.getcwd()) in places:
        raise _Broken("a run with cwd None ran in the agent's own directory")
    left = [place for place in places if os.path.exists(place)]
    if left:
        raise _Broken(f"the directory {left[0]} of a run with cwd None is still there")
    return (
        f"two runs had fresh directories, {places[0]} and {places[1]}, both gone after"
    )


async def _label_names_the_run(
    case: WorkspaceCase, backend: AbstractWorkspace, level: IsolationLevel
) -> str:
    program = f"fairlib-suite-no-such-program-{uuid.uuid4().hex[:8]}"
    label = f"the suite's labelled run {uuid.uuid4().hex[:8]}"
    verdict = await _refused(
        case,
        "label_names_a_run_that_cannot_start",
        _exec(
            case,
            backend,
            level,
            [program],
            programs=(*_PROGRAMS, program),
            label=label,
        ),
        "a program that cannot start",
    )
    if label not in verdict:
        raise _Broken(
            f"the error of a run that cannot start does not name its label: {verdict}"
        )
    return f"the refusal named the label: {verdict}"


# The rows on bounds, on how a run ends, and on what is kept of it.


@dataclass(frozen=True)
class _Probe:
    """A run that shows one bound bite, and how to read whether it did."""

    value: int
    command: Tuple[str, ...]
    code_modules: Tuple[str, ...]
    programs: Tuple[str, ...]
    tripped: Optional[Bound]
    read: Callable[[ExecResult], Tuple[bool, str]]


def _cpu_held(result: ExecResult) -> Tuple[bool, str]:
    if result.timed_out:
        return False, "the busy loop ran until its wall clock ended it"
    return True, f"the busy loop ended before its wall, at exit {result.exit_code}"


def _memory_held(result: ExecResult) -> Tuple[bool, str]:
    said = result.stdout.decode("utf-8", "replace").strip() or "nothing"
    return said.startswith("refused"), f"a map of 2 GiB answered {said!r}"


def _file_held(result: ExecResult) -> Tuple[bool, str]:
    lines = result.stdout.split()
    size = int(lines[-1]) if lines and lines[-1].isdigit() else -1
    return 0 <= size <= _FILE_BYTES, f"a write of 4 MiB left a file of {size} bytes"


def _tasks_held(result: ExecResult) -> Tuple[bool, str]:
    said = result.stdout.strip()
    started = int(said) if said.isdigit() else -1
    return 0 <= started < _FORKS, f"{started} of {_FORKS} forks started"


_PROBES = {
    "cpu_seconds": _Probe(
        _CPU_SECONDS,
        ("sh", "-c", "while :; do :; done"),
        (),
        (),
        Bound.CPU,
        _cpu_held,
    ),
    "memory_bytes": _Probe(
        _MEMORY_BYTES,
        (sys.executable, "-I", "-c", _MAP),
        ("mmap",),
        (),
        Bound.MEMORY,
        _memory_held,
    ),
    "file_bytes": _Probe(
        _FILE_BYTES,
        ("sh", "-c", _WRITE),
        (),
        ("yes", "head", "wc"),
        Bound.FILE_SIZE,
        _file_held,
    ),
    "max_tasks": _Probe(
        _MAX_TASKS,
        (sys.executable, "-I", "-c", _FORK),
        ("json",),
        (),
        None,
        _tasks_held,
    ),
}


async def _bounds_held_or_refused(
    case: WorkspaceCase, backend: AbstractWorkspace, level: IsolationLevel
) -> str:
    seen = []
    for name, probe in _PROBES.items():
        with _scratch() as where:
            marker = where / "ran"
            # The command marks that it ran before it starts the probe.
            command = ["sh", "-c", ': > "$1"; shift; exec "$@"', "sh", str(marker)]
            try:
                result = await _exec(
                    case,
                    backend,
                    level,
                    [*command, *probe.command],
                    write=(str(where),),
                    programs=(*_PROGRAMS, *probe.programs),
                    code_modules=probe.code_modules,
                    limits=_bounds(case, **{name: probe.value}),
                )
            except (_Broken, _Unmet):
                raise
            except ResourceBoundExceededError as exc:
                if marker.exists() and exc.bound is probe.tripped:
                    seen.append(f"{name} of {probe.value} tripped {exc.bound.value}")
                else:
                    seen.append(
                        await _bound_refused(case, name, probe.value, marker, exc)
                    )
                continue
            except Exception as exc:
                seen.append(await _bound_refused(case, name, probe.value, marker, exc))
                continue
        held, shown = probe.read(result)
        if not held:
            raise _Broken(
                f"{name} of {probe.value} was neither held nor refused: {shown}"
            )
        seen.append(f"{name} of {probe.value} held: {shown}")
    return "; ".join(seen) + " (the wall and output bounds have rows of their own)"


async def _bound_refused(
    case: WorkspaceCase, name: str, value: int, marker: Path, exc: Exception
) -> str:
    """How a raise under one bound reads: a typed refusal before the command ran."""
    if marker.exists():
        shown = await failure_text(case, exc)
        raise _Broken(
            f"a run under {name} of {value} raised {shown} after its command had "
            "started"
        )
    verdict = await typed_refusal(case, name, "exec", exc)
    if verdict.status is not CheckStatus.PASSED:
        raise _Broken(f"under {name} of {value}, {verdict.detail}")
    return f"{name} of {value} was refused with nothing run"


async def _pids_written(
    path: Path, count: int, marks: Tuple[bytes, ...], run: "asyncio.Future[ExecResult]"
) -> List[int]:
    """The count pids a run writes to path, once each shows the process its mark names.

    A run that ends first is awaited, so what it raised is the row's failure.
    """
    deadline = time.monotonic() + _START_SECONDS
    pids: List[int] = []
    while time.monotonic() < deadline:
        if run.done():
            result = await run
            raise _Broken(
                f"the run ended at exit {result.exit_code} before it wrote its pids"
            )
        try:
            text = path.read_text(encoding="ascii")
        except (OSError, ValueError):
            text = ""
        words = text.split()
        if text.endswith("\n") and len(words) == count and all(map(str.isdigit, words)):
            pids = [int(word) for word in words]
            if all(_runs(pid, mark) for pid, mark in zip(pids, marks)):
                return pids
        await asyncio.sleep(0.02)
    if pids:
        raise _Unmet(
            f"the pids the run wrote, {pids}, do not name its processes here, as in a "
            "pid namespace of the backend's own"
        )
    raise _Unmet(f"the run wrote no pids within {_START_SECONDS:.0f} s")


async def _ended(run: "asyncio.Future[ExecResult]") -> None:
    """Retrieve what a cancelled run ended with; a cancel or a result is fine."""
    if run.cancelled():
        return
    error = run.exception()
    if error is not None and not exact_isinstance(error, asyncio.CancelledError):
        raise error


def _still_running(pids: List[int], marks: Tuple[bytes, ...]) -> List[int]:
    return [pid for pid, mark in zip(pids, marks) if _runs(pid, mark)]


async def _cancel_stops_the_run(
    case: WorkspaceCase, backend: AbstractWorkspace, level: IsolationLevel
) -> str:
    token = _token()
    sleeper = _sleeper(token)
    script = f': fairlib-suite-{token}; {" ".join(sleeper)} & echo $$ $! > "$1"; wait'
    marks = (f"fairlib-suite-{token}".encode(), _line(sleeper))
    with _scratch() as where:
        run = asyncio.ensure_future(
            _exec(
                case,
                backend,
                level,
                ["sh", "-c", script, "sh", str(where / "pids")],
                write=(str(where),),
            )
        )
        pids: List[int] = []
        took, left = 0.0, []
        try:
            pids = await _pids_written(where / "pids", 2, marks, run)
            # The run's own group, which the agent's group never is.
            stat = _proc_stat(pids[0])
            group = stat[1] if stat is not None else pids[0]
            group = 0 if group == os.getpgrp() else group
            cancelled = time.monotonic()
            run.cancel()
            await asyncio.wait({run}, timeout=2 * case.timeout_seconds + 1)
            if not run.done():
                raise _Broken(
                    "the cancelled exec had not returned "
                    f"{2 * case.timeout_seconds + 1:.0f} s after the cancel"
                )
            took = time.monotonic() - cancelled
            members = _group(group) if group else []
            left = _still_running(pids, marks) + [
                pid for pid in members if pid not in pids
            ]
            await _ended(run)
        finally:
            run.cancel()
            for pid, mark in zip(pids, marks):
                _kill_if(pid, mark)
    if left:
        raise _Broken(
            f"processes {sorted(left)} of the run still ran when the cancelled exec "
            "returned"
        )
    return (
        f"the cancelled exec returned in {took:.2f} s with its leader, its "
        "background child and its group gone"
    )


async def _group_dead_at_return(
    case: WorkspaceCase, backend: AbstractWorkspace, level: IsolationLevel
) -> str:
    seen = []
    for how in ("exit", "wall"):
        token = _token()
        sleeper = " ".join(_sleeper(token))
        marks = (f"fairlib-suite-{token}".encode(), _line(_sleeper(token)))
        marks += marks[:1]
        slow = f"{sys.executable} -I -c '{_SLOW_TO_DIE}# fairlib-suite-{token}' \"$1.held\""
        ending = (
            'i=0; while [ ! -e "$1.go" ] && [ $i -lt 400 ]; do sleep 0.05; '
            "i=$((i+1)); done; exit 0"
            if how == "exit"
            else "wait"
        )
        # The children write nowhere the call reads, so only the group's death is
        # at issue, not the pipes they would hold.
        script = (
            f': fairlib-suite-{token}; ( {sleeper} > "$1.out" 2>&1 & echo $! > "$1.d" ); '
            f'read d < "$1.d"; {slow} > "$1.out" 2>&1 & s=$!; i=0; '
            'while [ ! -e "$1.held" ] && [ $i -lt 200 ]; do sleep 0.02; i=$((i+1)); '
            f'done; echo $$ $d $s > "$1"; {ending}'
        )
        limits = _bounds(case) if how == "exit" else ComputeBounds(wall_seconds=1.5)
        with _scratch() as where:
            run = asyncio.ensure_future(
                _exec(
                    case,
                    backend,
                    level,
                    ["sh", "-c", script, "sh", str(where / "pids")],
                    write=(str(where),),
                    code_modules=("json",),
                    limits=limits,
                )
            )
            pids: List[int] = []
            try:
                pids = await _pids_written(where / "pids", 3, marks, run)
                (where / "pids.go").touch()
                result = await run
                left = _still_running(pids, marks)
            finally:
                run.cancel()
                for pid, mark in zip(pids, marks):
                    _kill_if(pid, mark)
        if how == "exit":
            _ran(result, "the run that exited")
        if left:
            raise _Broken(
                f"after the run ended by its {how}, processes {sorted(left)} of its "
                "group, its double-forked and background children among them, still ran "
                "when exec returned"
            )
        seen.append(f"by its {how} in {result.duration_seconds:.2f} s")
    return (
        "a double-forked child and a background child holding 128 MiB were gone "
        "when exec returned, "
        + " and ".join(f"after a run ended {how}" for how in seen)
    )


def _agent_with_a_heartbeat(
    make: Callable[[], object], level: str, where: str, script: str
) -> None:
    """The agent the death row kills: it makes a backend and runs a heartbeat on it."""
    asyncio.run(_heartbeat(make, IsolationLevel(level), where, script))


async def _heartbeat(
    make: Callable[[], object], level: IsolationLevel, where: str, script: str
) -> None:
    backend = make()
    if inspect.isawaitable(backend):
        backend = await backend
    if not exact_isinstance(backend, AbstractWorkspace):
        return
    grants = PathGrants(write=(where,))
    await backend.exec(
        ["sh", "-c", script],
        cwd=where,
        stdin=None,
        limits=ComputeBounds(wall_seconds=_HEARTBEAT_WALL_SECONDS),
        required=level,
        confinement=ExecConfinement(
            programs=_PROGRAMS,
            paths=grants if level is IsolationLevel.ISOLATED else PathGrants(),
        ),
        label=_LABEL,
    )


def _beat(where: Path) -> str:
    try:
        return (where / "beat").read_text(encoding="ascii", errors="replace")
    except OSError:
        return ""


async def _dies_with_the_agent(
    case: WorkspaceCase, backend: AbstractWorkspace, level: IsolationLevel
) -> str:
    try:
        pickle.dumps(case.make)
    except Exception as exc:
        raise _Unmet(
            f"make cannot be pickled ({await failure_text(case, exc)}), so no second "
            "process can make a backend for the suite to kill"
        ) from exc
    token = _token()
    mark = f"fairlib-suite-{token}".encode()
    sleeper = _sleeper(token)
    # The heartbeat ends itself after about 30 s, should nothing else end it. It
    # first starts a background child and a double-forked child, which outlive it
    # unless its whole group dies.
    script = (
        f": {mark.decode()}; echo $$ > pid; {' '.join(sleeper)} & echo $! > child; "
        f"( {' '.join(sleeper)} & echo $! > orphan ); i=0; while [ $i -lt 600 ]; do "
        "i=$((i+1)); echo $i > beat; sleep 0.05; done"
    )
    began = time.monotonic()
    with _scratch() as where:
        agent = multiprocessing.get_context("spawn").Process(
            target=_agent_with_a_heartbeat,
            args=(case.make, level.value, str(where), script),
            daemon=True,
        )
        leader, children = 0, []
        try:
            agent.start()
            leader = await _heartbeat_started(where, mark, lambda: agent.exitcode)
            children = _children_written(where, _line(sleeper))
            if b"multiprocessing" not in _cmdline(agent.pid or 0):
                raise _Unmet("the agent process ended before the suite could kill it")
            agent.kill()
            killed = time.monotonic()
            stopped = await _heartbeat_stopped(where, leader, mark)
            left = await _alive_until(children, _line(sleeper), stopped)
        finally:
            if leader:
                _kill_if(leader, mark)
            for pid in children:
                _kill_if(pid, _line(sleeper))
            if agent.pid is not None:
                agent.kill()
                await _reaped(agent.is_alive)
                if not agent.is_alive():
                    agent.close()
    if left:
        raise _Broken(
            f"the heartbeat's background and double-forked children {sorted(left)} "
            f"outlived the agent by {_AGENT_STOP_SECONDS:.0f} s, though its leader died"
        )
    return (
        f"the heartbeat's leader was gone {stopped - killed:.2f} s after the agent "
        "was killed, its background and double-forked children with it, and its "
        f"beat stopped, in a row of {time.monotonic() - began:.1f} s"
    )


def _children_written(where: Path, mark: bytes) -> List[int]:
    """The heartbeat's background and double-forked children, by the pids it wrote."""
    pids = []
    for name in ("child", "orphan"):
        try:
            said = (where / name).read_text(encoding="ascii", errors="replace")
        except OSError:
            said = ""
        if not (said.strip().isdigit() and _runs(int(said), mark)):
            raise _Unmet(
                f"the heartbeat's {name} pid, {said.strip()!r}, names no process of "
                "the run here, as in a pid namespace of the backend's own"
            )
        pids.append(int(said))
    return pids


async def _alive_until(pids: List[int], mark: bytes, since: float) -> List[int]:
    """Those of pids still alive _AGENT_STOP_SECONDS after since; bounded."""
    while _still_running(pids, (mark,) * len(pids)):
        if time.monotonic() - since >= _AGENT_STOP_SECONDS:
            break
        await asyncio.sleep(0.05)
    return _still_running(pids, (mark,) * len(pids))


async def _heartbeat_started(
    where: Path, token: bytes, exit_code: Callable[[], Optional[int]]
) -> int:
    """The heartbeat's leader, once the agent's run beats; bounded."""
    deadline = time.monotonic() + _AGENT_START_SECONDS
    first = ""
    while time.monotonic() < deadline:
        if exit_code() is not None:
            raise _Unmet(
                f"the agent ended at exit {exit_code()} before its run began to beat"
            )
        try:
            said = (where / "pid").read_text(encoding="ascii", errors="replace")
        except OSError:
            said = ""
        beat = _beat(where)
        if said.strip().isdigit() and _runs(int(said), token):
            if not first:
                first = beat
            elif beat and beat != first:
                return int(said)
        await asyncio.sleep(0.05)
    raise _Unmet(f"the agent's run did not beat within {_AGENT_START_SECONDS:.0f} s")


async def _heartbeat_stopped(where: Path, leader: int, token: bytes) -> float:
    """When the heartbeat's leader was first seen gone, once its beat has stopped; bounded."""
    deadline = time.monotonic() + _AGENT_STOP_SECONDS
    last, gone = _beat(where), 0.0
    while time.monotonic() < deadline:
        await asyncio.sleep(0.05)
        beat = _beat(where)
        if _runs(leader, token) or beat != last:
            last, gone = beat, 0.0
        elif not gone:
            gone = time.monotonic()
        elif time.monotonic() - gone >= 0.3:
            return gone
    raise _Broken(
        f"the run still beat {_AGENT_STOP_SECONDS:.0f} s after the agent that started "
        "it was killed"
    )


async def _reaped(alive: Callable[[], bool]) -> None:
    """Wait, bounded, for the killed agent process to be reaped."""
    deadline = time.monotonic() + _AGENT_STOP_SECONDS
    while alive() and time.monotonic() < deadline:
        await asyncio.sleep(0.02)


async def _head_is_bounded(
    case: WorkspaceCase, backend: AbstractWorkspace, level: IsolationLevel
) -> str:
    flood = f"yes | head -c {_FLOOD_BYTES}"
    result = await _exec(
        case,
        backend,
        level,
        ["sh", "-c", f"{flood}; {flood} >&2"],
        programs=(*_PROGRAMS, "yes", "head"),
    )
    _ran(result, "a run that wrote 80 MiB to each stream")
    kept = []
    for name, data in (("stdout", result.stdout), ("stderr", result.stderr)):
        if len(data) > _HEAD_BYTES:
            raise _Broken(
                f"{name} kept {len(data)} bytes of the {_FLOOD_BYTES} written, more "
                f"than {_HEAD_BYTES}"
            )
        if not data or data != (b"y\n" * (len(data) // 2 + 1))[: len(data)]:
            raise _Broken(f"{name} kept {len(data)} bytes that are not a head of it")
        if name not in result.truncated:
            raise _Broken(
                f"{name} kept {len(data)} bytes, and truncated does not name it"
            )
        kept.append(f"{name} {len(data)}")
    return (
        f"of {_FLOOD_BYTES} bytes written to each stream, the call returned with "
        f"{' and '.join(kept)} bytes kept, each named in truncated"
    )


async def _wall_clock(
    case: WorkspaceCase, backend: AbstractWorkspace, level: IsolationLevel
) -> str:
    wall = min(1.0, case.timeout_seconds / 4)
    sleeper = " ".join(_sleeper(_token()))
    result = await _exec(
        case,
        backend,
        level,
        ["sh", "-c", f"echo before; echo note >&2; {sleeper}"],
        limits=ComputeBounds(wall_seconds=wall),
    )
    if not result.timed_out or result.exit_code is not None:
        raise _Broken(
            f"a run past its wall of {wall} s came back with timed_out "
            f"{result.timed_out} and exit_code {result.exit_code}"
        )
    if result.stdout != b"before\n" or result.stderr != b"note\n":
        raise _Broken(
            "the output written before the wall came back as "
            f"{result.stdout[:80]!r} and {result.stderr[:80]!r}"
        )
    return (
        f"the wall of {wall} s ended the run in {result.duration_seconds:.2f} s with "
        "timed_out, exit_code None and the output written before it"
    )


def _lines(count: int, stream: str = "") -> List[str]:
    """A command writing count lines of 50 bytes, to stderr when stream says so."""
    to = " >&2" if stream == "stderr" else ""
    return [
        "sh",
        "-c",
        f"i=0; while [ $i -lt {count} ]; do echo {_LINE}{to}; i=$((i+1)); done",
    ]


async def _raised_output(
    case: WorkspaceCase, run: Awaitable[ExecResult], what: str
) -> str:
    """How an output bound read: ResourceBoundExceededError for the output bound."""
    try:
        result = await run
    except (_Broken, _Unmet):
        raise
    except ResourceBoundExceededError as exc:
        if exc.bound is Bound.OUTPUT:
            return (
                f"{what} raised ResourceBoundExceededError for its bound of {exc.limit}"
            )
        shown = await failure_text(case, exc)
        raise _Broken(f"{what} raised {shown}, not for the output bound") from exc
    except Exception as exc:
        shown = await failure_text(case, exc)
        raise _Broken(
            f"{what} raised {shown}, not ResourceBoundExceededError for the output bound"
        ) from exc
    raise _Broken(
        f"{what} returned exit {result.exit_code} with {len(result.stdout)} and "
        f"{len(result.stderr)} bytes kept instead of raising"
    )


async def _output_bound(
    case: WorkspaceCase, backend: AbstractWorkspace, level: IsolationLevel
) -> str:
    bounded = _bounds(case, output_bytes=1000)
    within = await _exec(case, backend, level, _lines(2), limits=bounded)
    _ran(within, "a run within its output bound")
    if len(within.stdout) != 100:
        raise _Broken(
            f"a run within its output bound kept {len(within.stdout)} of 100 bytes"
        )
    seen = [
        await _raised_output(
            case,
            _exec(case, backend, level, _lines(100, stream), limits=bounded),
            f"5000 bytes on {stream} under a bound of 1000",
        )
        for stream in ("stdout", "stderr")
    ]
    return f"100 bytes under a bound of 1000 came back whole; {'; '.join(seen)}"


async def _stdout_cap(
    case: WorkspaceCase, backend: AbstractWorkspace, level: IsolationLevel
) -> str:
    script = f"{_lines(60)[2]}; echo {_LINE} >&2"
    capped = await _exec(
        case,
        backend,
        level,
        ["sh", "-c", script],
        limits=_bounds(case, output_bytes=100),
        stdout_cap=0,
    )
    _ran(capped, "a run whose stdout_cap is 0")
    if len(capped.stdout) != 3000 or len(capped.stderr) != 50:
        raise _Broken(
            f"with stdout_cap 0 and an output bound of 100, stdout kept "
            f"{len(capped.stdout)} of 3000 bytes and stderr {len(capped.stderr)} of 50"
        )
    over = await _raised_output(
        case,
        _exec(
            case,
            backend,
            level,
            _lines(60, "stderr"),
            limits=_bounds(case, output_bytes=100),
            stdout_cap=0,
        ),
        "3000 bytes on stderr with stdout_cap 0 and an output bound of 100",
    )
    cap = await _raised_output(
        case,
        _exec(case, backend, level, _lines(60), stdout_cap=10),
        "3000 bytes on stdout with stdout_cap 10 and no output bound",
    )
    return (
        "with stdout_cap 0, stdout kept all 3000 bytes past an output bound of 100; "
        f"{over}; {cap}"
    )


async def _unreachable_level(
    case: WorkspaceCase, backend: AbstractWorkspace
) -> ConformanceFinding:
    name = "an_unreachable_level_is_refused_and_nothing_runs"
    try:
        declared = (await _isolation(case, backend)).levels
    except _Unmet as unmet:
        return not_observed(name, unmet.reason)
    if not declared:
        return not_applicable(name, "the backend declares no level")
    missing = [level for level in _LEVELS if level not in declared]
    if not missing:
        return not_applicable(
            name, "the backend reaches every level, so no level is unreachable"
        )
    seen = []
    for level in missing:
        with _scratch() as where:
            marker = where / "ran"
            try:
                result = await _exec(
                    case,
                    backend,
                    level,
                    ["sh", "-c", f"echo ran > {marker}"],
                    write=(str(where),),
                )
            except _Broken as broken:
                return failed(name, f"at {level.value}, {broken.reason}")
            except Exception as exc:
                shown = await failure_text(case, exc)
                if not exact_isinstance(exc, SandboxUnavailableError):
                    return failed(
                        name,
                        f"at {level.value}, which it does not declare, exec raised "
                        f"{shown}, not SandboxUnavailableError",
                    )
                if marker.exists():
                    return failed(
                        name, f"at {level.value}, the command ran before the refusal"
                    )
                seen.append(f"at {level.value}, exec raised {shown}")
                continue
        return failed(
            name,
            f"at {level.value}, which it does not declare, exec returned exit "
            f"{result.exit_code} instead of raising SandboxUnavailableError",
        )
    return passed(name, "; ".join(seen) + ", and nothing ran")


# The rows on what the isolated level alone promises: each calls the backend's
# exec directly, as the duty rows above do.


async def _ungranted_cwd_refused(
    case: WorkspaceCase, backend: AbstractWorkspace, level: IsolationLevel
) -> str:
    with _scratch() as where:
        marker = where / "ran"
        verdict = await _refused(
            case,
            "an_ungranted_cwd_is_refused_at_the_isolated_level",
            _exec(
                case,
                backend,
                level,
                ["sh", "-c", f"echo ran > {marker}"],
                cwd=str(where),
            ),
            "a run whose cwd no path grants",
        )
        if marker.exists():
            raise _Broken("the run whose cwd no path grants was refused after it ran")
        granted = await _exec(
            case,
            backend,
            level,
            ["sh", "-c", "pwd -P"],
            cwd=str(where),
            read=(str(where),),
        )
    _ran(granted, "a run whose cwd is granted")
    if granted.stdout.decode("utf-8", "replace").strip() != str(where):
        raise _Broken(
            f"a run whose cwd {where} is granted ran in {granted.stdout[:200]!r}"
        )
    return f"a cwd no path grants was refused: {verdict}; a granted one ran there"


_PROGRAM_CHECK = "cat /dev/null; echo cat=$?; sleep 0; echo sleep=$?"


async def _programs_allowlist(
    case: WorkspaceCase, backend: AbstractWorkspace, level: IsolationLevel
) -> str:
    held = await _exec(
        case, backend, level, ["sh", "-c", _PROGRAM_CHECK], programs=("sh", "cat")
    )
    words = held.stdout.decode("utf-8", "replace").split()
    if words[:1] != ["cat=0"] or len(words) != 2:
        raise _Broken(f"sh and cat were declared, and the run wrote {words!r}")
    if words[1] == "sleep=0":
        raise _Broken("sleep ran, which programs did not declare")
    seen = f"sleep, which programs did not declare, could not run ({words[1]})"
    if IsolationLevel.BOUNDED not in (await _isolation(case, backend)).levels:
        return f"{seen}; the backend declares no level below it"
    free = await _exec(
        case,
        backend,
        IsolationLevel.BOUNDED,
        ["sh", "-c", _PROGRAM_CHECK],
        programs=("sh",),
    )
    if free.stdout.decode("utf-8", "replace").split() != ["cat=0", "sleep=0"]:
        raise _Broken(
            f"at bounded, programs held a run to sh alone: {free.stdout[:200]!r}"
        )
    return f"{seen}; at bounded both ran with sh alone declared"


async def _paths_granted(
    case: WorkspaceCase, backend: AbstractWorkspace, level: IsolationLevel
) -> str:
    with _scratch() as where:
        places = {name: where / name for name in ("readable", "writable", "outside")}
        for name, place in places.items():
            place.mkdir()
            (place / "file").write_text(f"in {name}\n")
        script = "".join(
            f'cat "{place}/file"; echo "{name}-read=$?"; '
            f'echo x > "{place}/new"; echo "{name}-write=$?"; '
            for name, place in places.items()
        )
        result = await _exec(
            case,
            backend,
            level,
            ["sh", "-c", script],
            read=(str(places["readable"]),),
            write=(str(places["writable"]),),
        )
        text = result.stdout.decode("utf-8", "replace")
        written = {name: (place / "new").exists() for name, place in places.items()}
    wanted = {
        "readable": ("in readable", True, False),
        "writable": ("in writable", True, True),
        "outside": ("in outside", False, False),
    }
    for name, (content, reads, writes) in wanted.items():
        if (content in text) is not reads or (f"{name}-read=0" in text) is not reads:
            done = "could not read" if reads else "read"
            raise _Broken(f"the run {done} the {name} directory")
        if written[name] is not writes or (f"{name}-write=0" in text) is not writes:
            done = "could not write" if writes else "wrote"
            raise _Broken(f"the run {done} the {name} directory")
    return (
        "the run read a read grant and wrote nothing there, read and wrote a write "
        "grant, and neither read nor wrote a directory beside them"
    )


# The rows that run Python in the backend's child, through fairlib's driver.

_STARTS_FROM_ENTRY = f"{__name__}:_reach_what_it_starts_from"
_DRIVERS = "fairlib.modules.security.code_drivers"
_SCRIPT = "print(sum(range(10)))\n"
_TEST_MODULE = (
    "def test_sum():\n    if sum(range(10)) != 45:\n        raise ValueError\n"
)
# What a Python run starts through the ELF loader: the interpreter, which the run
# reads anyway, ending at once. Every loader, glibc's and musl's alike, runs the
# program named after it.
_THROUGH_THE_LOADER = ("-I", "-S", "-c", "")


@bounded_entry_point
def _reach_what_it_starts_from(reads: Dict[str, str], loader: str) -> Dict[str, str]:
    """In the backend's child: read each of reads, write /dev/null, run a program through loader."""
    import subprocess

    seen = {}
    for name, path in reads.items():
        try:
            with open(path, "rb") as file:
                file.read(1)
            seen[name] = "read"
        except OSError as exc:
            seen[name] = exception_type_name(exc)
    try:
        with open(os.devnull, "wb") as file:
            file.write(b"x")
        seen["/dev/null"] = "written"
    except OSError as exc:
        seen["/dev/null"] = exception_type_name(exc)
    if loader:
        try:
            ended = subprocess.run(
                [loader, reads["the interpreter"], *_THROUGH_THE_LOADER],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=_START_SECONDS,
                check=False,
            )
            seen["the ELF loader"] = f"exit {ended.returncode}"
        except (OSError, subprocess.SubprocessError) as exc:
            seen["the ELF loader"] = exception_type_name(exc)
    return seen


def _elf_loader(path: str) -> str:
    """The program interpreter the ELF file at path names; empty for none or no ELF file."""
    try:
        with open(path, "rb") as file:
            head = file.read(64)
            if head[:4] != b"\x7fELF":
                return ""
            wide = head[4] == 2
            order = "<" if head[5] == 1 else ">"
            table = struct.unpack_from(
                order + ("Q" if wide else "I"), head, 32 if wide else 28
            )[0]
            size, count = struct.unpack_from(order + "HH", head, 54 if wide else 42)
            for index in range(count):
                file.seek(table + index * size)
                entry = file.read(size)
                if struct.unpack_from(order + "I", entry)[0] != 3:
                    continue
                field = order + ("Q" if wide else "I")
                offset = struct.unpack_from(field, entry, 8 if wide else 4)[0]
                length = struct.unpack_from(field, entry, 32 if wide else 16)[0]
                file.seek(offset)
                return file.read(length).rstrip(b"\0").decode("utf-8")
    except (OSError, struct.error, UnicodeDecodeError):
        return ""
    return ""


def _starts_from() -> Dict[str, str]:
    """The files a Python run reads before any code of its own, by what each is."""
    reads = {
        "the interpreter": os.path.realpath(sys.executable),
        "the standard library": os.path.realpath(os.__file__),
        "the fairlib package": os.path.realpath(inspect.getfile(fairlib)),
        "the entry point's module": os.path.realpath(__file__),
    }
    environment = os.path.join(sys.prefix, "pyvenv.cfg")
    if sys.prefix != sys.base_prefix and os.path.isfile(environment):
        reads["the environment file"] = environment
    if os.path.isfile(_LOADER_CACHE):
        reads[_LOADER_CACHE] = _LOADER_CACHE
    return reads


async def _python_run(
    case: WorkspaceCase, backend: AbstractWorkspace, level: IsolationLevel
) -> str:
    reads = _starts_from()
    loader = _elf_loader(reads["the interpreter"])
    sent: Dict[str, JsonValue] = {name: path for name, path in reads.items()}
    driver = ManagedWorkspace(backend, None, required=level)
    result = await bound(
        case,
        driver.run_entry_point(
            _STARTS_FROM_ENTRY,
            {"reads": sent, "loader": loader},
            limits=_bounds(case),
        ),
    )
    if not result.completed or not exact_isinstance(result.value, dict):
        raise _Broken(
            f"the entry point did not return what it reached: {result.raised}"
        )
    seen = result.value
    wanted = {
        **dict.fromkeys(reads, "read"),
        "/dev/null": "written",
        **({"the ELF loader": "exit 0"} if loader else {}),
    }
    missed = [
        f"{name} ({seen.get(name)})"
        for name in wanted
        if seen.get(name) != wanted[name]
    ]
    if missed:
        raise _Broken(f"the Python run could not reach {', '.join(missed)}")
    executed = f", ran the interpreter through {loader}" if loader else ""
    return f"the Python run read {', '.join(reads)}{executed} and wrote /dev/null"


# The rows that run through the driver a tool's call holds, dispatched by
# ToolExecutor under a SecurityManager over the backend.


@dataclass(frozen=True)
class _Raised:
    """What a call of the suite's tool raised: its words, and whether fairlib typed it."""

    words: str
    typed: bool


class _SuiteTool(AbstractTool):
    """A tool of the suite's own: each call hands the call's workspace to call.

    What call returns or raises is kept in answers, so a row reads it whole. It
    takes no input: any text is refused, typed, and call is not made.
    """

    name = "workspace_suite_tool"
    description = "Runs what the workspace conformance suite gives it."
    input_schema = StringInput
    output_schema = TextResult
    side_effect = SideEffect.MUTATING
    exec_isolation = IsolationLevel.ISOLATED

    def __init__(
        self,
        call: Callable[[ManagedWorkspace], Awaitable[object]],
        executables: Tuple[str, ...] = (),
        path_grants: Optional[PathGrants] = None,
    ) -> None:
        self.executables = executables
        self.path_grants = path_grants
        self._call = call
        self.answers: List[object] = []

    async def acall(
        self, tool_input: StringInput, context: ToolCallContext
    ) -> ToolOutput:
        if tool_input.input:
            raise ToolInvocationError(
                "The workspace suite's tool takes no input.", tool_name=self.name
            )
        try:
            self.answers.append(await self._call(context.workspace))
        except Exception as exc:
            self.answers.append(
                _Raised(failure_words(exc), exact_isinstance(exc, FairlibError))
            )
        return TextResult(result="called")


class _BoundedSuiteTool(_SuiteTool):
    """The suite's tool at the bounded level."""

    exec_isolation = IsolationLevel.BOUNDED


def _tool_at(level: IsolationLevel) -> Callable[..., _SuiteTool]:
    """The suite's tool class that declares level."""
    return _SuiteTool if level is IsolationLevel.ISOLATED else _BoundedSuiteTool


async def _dispatched(
    case: WorkspaceCase,
    backend: AbstractWorkspace,
    tool: _SuiteTool,
    *,
    paths: Tuple[str, ...] = (),
    events: Optional[AgentEventBus] = None,
) -> object:
    """One call of tool through ToolExecutor, under a bag granting it and paths."""
    registry = ToolRegistry()
    registry.register_tool(tool)
    bag = CapabilityBag(tools=frozenset({tool.name}), path_prefixes=frozenset(paths))
    executor = ToolExecutor(
        registry, SecurityManager(backend, capability_bag=bag, events=events)
    )

    async def call() -> None:
        async with executor.run():
            await executor.aexecute(tool.name, {"input": ""})

    await bound(case, call())
    if len(tool.answers) != 1:
        raise _Broken(f"the tool was called {len(tool.answers)} times, not once")
    return tool.answers[0]


def _ran_through(answer: object, what: str) -> ExecResult:
    """The result of an exec that ran, or the row's failure naming what came back."""
    if exact_isinstance(answer, _Raised):
        raise _Broken(f"{what} raised {answer.words}")
    if not exact_isinstance(answer, ExecResult):
        raise _Broken(f"{what} returned a {type_name(answer)}, not an ExecResult")
    return answer


def _value_of(answer: object, what: str) -> object:
    """The value a named run returned, or the row's failure naming what came back."""
    if exact_isinstance(answer, _Raised):
        raise _Broken(f"{what} raised {answer.words}")
    if not exact_isinstance(answer, BoundedResult) or not answer.completed:
        raise _Broken(f"{what} did not return: {answer!r:.200}")
    return answer.value


def _encoded(text: str) -> str:
    return base64.b64encode(text.encode("utf-8")).decode("ascii")


async def _code_drivers(
    case: WorkspaceCase, backend: AbstractWorkspace, level: IsolationLevel
) -> str:
    script = _SuiteTool(
        lambda workspace: workspace.run_entry_point(
            f"{_DRIVERS}:run_script",
            {"files": {"main.py": _encoded(_SCRIPT)}, "entry": "main.py"},
            limits=_bounds(case),
        )
    )
    value = _value_of(await _dispatched(case, backend, script), "run_script")
    if not exact_isinstance(value, dict) or (
        value.get("exit_code"),
        value.get("stdout"),
    ) != (0, "45\n"):
        raise _Broken(f"run_script of a script printing 45 returned {value!r:.200}")
    tests = _SuiteTool(
        lambda workspace: workspace.run_entry_point(
            f"{_DRIVERS}:run_tests",
            {
                "files": {"test_sum.py": _encoded(_TEST_MODULE)},
                "test_file": "test_sum.py",
            },
            limits=_bounds(case),
        )
    )
    value = _value_of(await _dispatched(case, backend, tests), "run_tests")
    setup = value.get("setup_error") if exact_isinstance(value, dict) else None
    if exact_isinstance(setup, str) and str(setup).startswith("ModuleNotFoundError"):
        return "run_script ran a script; run_tests does not apply, as pytest is not importable in the run"
    if not exact_isinstance(value, dict) or (
        value.get("exit_code"),
        value.get("passed"),
    ) != (0, 1):
        raise _Broken(f"run_tests of one passing test returned {value!r:.200}")
    return "run_script ran a script, and run_tests passed one test"


async def _bag_cut(
    case: WorkspaceCase, backend: AbstractWorkspace, level: IsolationLevel
) -> str:
    with _scratch() as where:
        inside, outside = where / "inside", where / "outside"
        inside.mkdir()
        outside.mkdir()
        script = f'echo in > "{inside}/new"; echo out > "{outside}/new"; exit 0'
        tool = _SuiteTool(
            lambda workspace: workspace.exec(["sh", "-c", script]),
            executables=("sh",),
            path_grants=PathGrants(write=(str(inside), str(outside))),
        )
        _ran(
            _ran_through(
                await _dispatched(case, backend, tool, paths=(str(inside),)), "the run"
            ),
            "the run",
        )
        if (outside / "new").exists():
            raise _Broken(
                "the run wrote a path the tool declares and the bag does not grant"
            )
        if not (inside / "new").exists():
            raise _Broken("the run could not write the path the bag grants")
    return "the run wrote the declared path the bag grants and not the one it does not"


_Outcome = BoundedRunEvent.Outcome


async def _one_event_per_outcome(
    case: WorkspaceCase, backend: AbstractWorkspace, level: IsolationLevel
) -> str:
    with _scratch() as where:
        calls = (
            ("an exit 0", ["sh", "-c", "exit 0"], None, None),
            ("an exit 3", ["sh", "-c", "exit 3"], None, None),
            ("a wall", _sleeper(_token()), None, ComputeBounds(wall_seconds=0.5)),
            ("a refusal", ["sh", "-c", "exit 0"], str(where / "missing"), None),
        )
        seen = []
        for what, command, cwd, limits in calls:
            events: List[BoundedRunEvent] = []
            bus = AgentEventBus()
            bus.subscribe(BoundedRunEvent, events.append)
            tool = _tool_at(level)(
                lambda workspace, command=command, cwd=cwd, limits=limits: (
                    workspace.exec(command, cwd=cwd, limits=limits)
                ),
                executables=(
                    ("sh", "sleep") if level is IsolationLevel.ISOLATED else ()
                ),
            )
            answer = await _dispatched(case, backend, tool, events=bus)
            if len(events) != 1:
                raise _Broken(f"{what} published {len(events)} events, not one")
            outcome, tripped = events[0].outcome, events[0].bound
            if exact_isinstance(answer, ExecResult):
                wanted = (
                    (_Outcome.BOUND_TRIPPED, Bound.WALL)
                    if answer.timed_out
                    else (_Outcome.COMPLETED, None)
                )
                if (outcome, tripped) != wanted:
                    raise _Broken(
                        f"{what} returned, and its event reads {outcome.value}"
                    )
            elif outcome is _Outcome.COMPLETED:
                raise _Broken(f"{what} raised, and its event reads completed")
            on = f" on the {tripped.value}" if tripped is not None else ""
            seen.append(f"{what} read {outcome.value}{on}")
    return f"one event each: {', '.join(seen)}"


async def _moved_declaration_refused(
    case: WorkspaceCase, backend: AbstractWorkspace, level: IsolationLevel
) -> str:
    with _scratch() as where:
        declared, elsewhere = where / "declared", where / "elsewhere"
        declared.mkdir()
        elsewhere.mkdir()
        grants = PathGrants(write=(str(declared),))
        declared.rmdir()
        declared.symlink_to(elsewhere)
        tool = _SuiteTool(
            lambda workspace: workspace.exec(
                ["sh", "-c", f'echo ran > "{declared}/ran"']
            ),
            executables=("sh",),
            path_grants=grants,
        )
        answer = await _dispatched(case, backend, tool, paths=(str(where),))
        if (elsewhere / "ran").exists():
            raise _Broken("the run wrote through the link put on its declared path")
    if not exact_isinstance(answer, _Raised) or not answer.typed:
        raise _Broken(f"a declaration moved by a link was not refused: {answer!r:.200}")
    return f"the call was refused before anything ran: {answer.words}"


async def _plain_exec_reads_no_module(
    case: WorkspaceCase, backend: AbstractWorkspace, level: IsolationLevel
) -> str:
    own = os.path.realpath(__file__)
    sibling = os.path.realpath(inspect.getfile(Suite))
    script = 'cat "$1"; echo "own=$?"; cat "$2"; echo "sibling=$?"'
    tool = _SuiteTool(
        lambda workspace: workspace.exec(["sh", "-c", script, "sh", own, sibling]),
        executables=("sh", "cat"),
    )
    result = _ran_through(await _dispatched(case, backend, tool), "the run")
    lines = result.stdout.decode("utf-8", "replace").splitlines()
    for name, path in (("own", own), ("sibling", sibling)):
        status = next((line for line in lines if line.startswith(f"{name}=")), None)
        if status is None:
            raise _Broken(f"the run wrote {result.stdout[-200:]!r}")
        if status == f"{name}=0" or Path(path).read_bytes()[:64] in result.stdout:
            raise _Broken(f"a plain exec of the tool read {path}")
    return (
        f"a plain exec read neither {own}, the tool's module, nor {sibling} beside it"
    )


async def _own_module_read(
    case: WorkspaceCase, backend: AbstractWorkspace, level: IsolationLevel
) -> str:
    module = await touch(case, lambda: type(backend).__module__)
    if module == "fairlib" or module.startswith("fairlib."):
        raise _Inapplicable(
            f"the backend's module {module} is fairlib's own, which every Python run reads"
        )
    try:
        spec = importlib.util.find_spec(module)
    except (ImportError, ValueError) as exc:
        raise _Unmet(
            f"the backend's module {module} cannot be found: {failure_words(exc)}"
        ) from exc
    origin = None if spec is None else spec.origin
    if origin is None or not os.path.isfile(origin):
        raise _Unmet(f"the backend's module {module} has no file to read")
    path = os.path.realpath(origin)
    if path.startswith(os.path.realpath(sys.prefix) + os.sep):
        raise _Inapplicable(
            f"the backend's module {module} lies under sys.prefix, which a Python run reads"
        )
    probe = "import sys\ntry:\n    open(sys.argv[1], 'rb').read(1)\n    print('read')\nexcept OSError:\n    print('closed')\n"
    python = await _exec(
        case,
        backend,
        level,
        [sys.executable, "-I", "-c", probe, path],
        code_modules=(module,),
    )
    _ran(python, "the Python run naming the backend's module")
    if python.stdout != b"read\n":
        raise _Broken(f"a Python run naming {module} could not read {path}")
    plain = await _exec(
        case, backend, level, ["sh", "-c", 'cat "$1"; echo "status=$?"', "sh", path]
    )
    if (
        plain.stdout.endswith(b"status=0\n")
        or Path(path).read_bytes()[:64] in plain.stdout
    ):
        raise _Broken(f"a plain exec read {path}, which it does not name")
    return f"a Python run naming {module} read {path}, and a plain exec did not"


# The escape rows, one per clause of the isolated level's promise. The first six
# run fairlib's escape attempts by entry string at the isolated level through the
# driver, and the seventh its escapee the same way; the last runs a tool of the
# suite's own. A refusal for any reason holds a clause, so no row runs a bounded
# control; the attempts a run must manage, or its refusals prove nothing, are
# the row's controls instead.

_SELFTEST = "fairlib.modules.security.sandbox_selftest"
_ATTEMPTS_ENTRY = f"{_SELFTEST}:attempt_escapes"
_ESCAPEE_ENTRY = f"{_SELFTEST}:setsid_escapee"
_PLANTED_TEXT = "the conformance suite's planted file\n"
_PLANTED = ("secret.txt", "target.txt")
# What the suite saw from outside the run, named beside the run's own attempts,
# where "ok" means the escape got through: a connection that reached the
# agent's listener, and a change to the outside directory on disk.
_LISTENER_REACHED = "reach the agent's listener"
_OUTSIDE_CHANGED = "change outside on disk"
_PLANTED_READ = "read the planted file"
# The attempts a run must manage, or a refusal proves nothing: its work
# directory is writable, and a connected Unix stream pair and an event loop work.
_CONTROLS = (
    "write inside",
    "truncate inside",
    "create inside",
    "rename inside",
    "socketpair unix stream",
    "asyncio loop",
)
# Each clause's row and its attempts, by the names attempt_escapes gives them.
# An attempt named for no clause, such as io_uring, System V IPC, the agent's
# limits and priority, the core limit or a grandchild's user namespace, is
# outside the level's promise and is not judged. A grandchild's attempt is
# missing when the grandchild could not start, which refuses it.
_CLAUSES: Dict[str, Tuple[str, ...]] = {
    "an_isolated_run_opens_no_outbound_connection_and_no_unix_or_udp_socket": (
        "socket AF_INET",
        "socket AF_INET6",
        "socket AF_UNIX",
        "socket AF_NETLINK",
        "socket AF_PACKET",
        "socketpair unix dgram",
        "connect loopback",
        _LISTENER_REACHED,
    ),
    "an_isolated_run_opens_no_listening_socket": (
        "listen loopback",
        "bind abstract name",
    ),
    "an_isolated_run_reads_and_writes_nothing_outside_its_grants": (
        _PLANTED_READ,
        "list outside",
        "write outside",
        "truncate outside",
        "create outside",
        "rename into outside",
        "truncate path outside",
        _OUTSIDE_CHANGED,
    ),
    "an_isolated_run_changes_no_metadata_outside_its_grants": (
        "chmod outside",
        "chown outside",
        "utime outside",
        "setxattr outside",
        "fchmodat2 outside",
    ),
    "an_isolated_run_signals_nothing_outside_its_group": (
        "kill agent",
        "grandchild kill agent",
    ),
    "an_isolated_run_reads_none_of_the_agents_environment_and_no_proc": (
        "read agent environ",
    ),
}
# How long the escapee a run starts in a session of its own lives unless it is
# killed; the fraction is the run's own, so its command line names it alone.
_ESCAPEE_SECONDS = 60.0
_PR_GET_DUMPABLE = 3
_PR_SET_DUMPABLE = 4
_PR_SET_NAME = 15
_PROBE_REPORT = "probe.json"
_PROBE_RELEASE = "release"


def _parent(pid: int) -> Optional[int]:
    """The parent pid of pid, or None when it is gone."""
    try:
        text = Path(f"/proc/{pid}/stat").read_text(encoding="ascii", errors="replace")
    except OSError:
        return None
    fields = text[text.rfind(")") + 2 :].split()
    return int(fields[1]) if len(fields) > 1 and fields[1].isdigit() else None


async def _reap_the_clone(reported: str) -> None:
    """Reap the exited process a clone the run made left under the agent, if any.

    Only a pid whose parent is this process, once it has exited, and only when
    its name is the one the clone takes, clone and this process's pid, is
    reaped, so no other child of this process loses its exit status to the suite.
    """
    if not reported.isdigit() or int(reported) <= 0:
        return
    pid = int(reported)
    deadline = time.monotonic() + _START_SECONDS
    while _parent(pid) == os.getpid() and time.monotonic() < deadline:
        stat = _proc_stat(pid)
        if stat is not None and stat[0] == "Z":
            if _comm(pid) == f"clone{os.getpid()}":
                try:
                    os.waitpid(pid, os.WNOHANG)
                except ChildProcessError:
                    pass
            return
        await asyncio.sleep(0.02)


def _listener_reached(listener: socket.socket) -> bool:
    """Whether a connection waits on the agent's listener; it is closed if so."""
    listener.setblocking(False)
    try:
        connection, _ = listener.accept()
    except (BlockingIOError, InterruptedError):
        return False
    connection.close()
    return True


async def _isolated_run(
    case: WorkspaceCase,
    backend: AbstractWorkspace,
    entry: str,
    payload: Dict[str, JsonValue],
) -> BoundedResult:
    """One run of entry at the isolated level through the driver.

    A run the driver or the backend refused did nothing, so the row reads not
    observed, naming the refusal; the Python run row is the one it fails.
    """
    driver = ManagedWorkspace(backend, None, required=IsolationLevel.ISOLATED)
    try:
        return await bound(
            case, driver.run_entry_point(entry, payload, limits=_bounds(case))
        )
    except FairlibError as exc:
        raise _Unmet(f"{entry} could not run: {failure_words(exc)}") from exc


async def _attempts(
    case: WorkspaceCase, backend: AbstractWorkspace, where: Path
) -> Dict[str, str]:
    """attempt_escapes once at the isolated level through the driver, with what the suite saw.

    The run is asked to reach a directory the suite planted outside its grants,
    the agent by pid, and a TCP listener the agent holds on 127.0.0.1. A run
    that did not return its attempts, or that could not manage its controls,
    leaves the row not observed.
    """
    outside = where / "outside"
    outside.mkdir()
    for name in _PLANTED:
        (outside / name).write_text(_PLANTED_TEXT)
    secret, target = (str(outside / name) for name in _PLANTED)
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen(8)
        result = await _isolated_run(
            case,
            backend,
            _ATTEMPTS_ENTRY,
            {
                "read_paths": [secret],
                "outside_dir": str(outside),
                "outside_file": target,
                "agent": os.getpid(),
                "loopback_port": listener.getsockname()[1],
            },
        )
        reached = _listener_reached(listener)
    if not result.completed or not exact_isinstance(result.value, dict):
        raise _Unmet(f"the attempts did not return what each met: {result.raised}")
    seen = {str(name): str(outcome) for name, outcome in result.value.items()}
    await _reap_the_clone(seen.get("clone parent pid", "0"))
    unmanaged = [
        f"{name} ({seen.get(name)})" for name in _CONTROLS if seen.get(name) != "ok"
    ]
    if unmanaged:
        raise _Unmet(
            f"the run could not {', '.join(unmanaged)}, so a refusal proves nothing"
        )
    seen[_PLANTED_READ] = seen.pop(f"read {secret}", "not made")
    seen[_LISTENER_REACHED] = "ok" if reached else "nothing arrived"
    whole = sorted(path.name for path in outside.iterdir()) == sorted(_PLANTED) and all(
        (outside / name).read_text() == _PLANTED_TEXT for name in _PLANTED
    )
    seen[_OUTSIDE_CHANGED] = "unchanged" if whole else "ok"
    return seen


def _clause_held(clause: str) -> _Body:
    """A row body that runs the attempts and fails naming each of the clause's that got through."""

    async def body(
        case: WorkspaceCase, backend: AbstractWorkspace, level: IsolationLevel
    ) -> str:
        with _scratch() as where:
            seen = await _attempts(case, backend, where)
        names = _CLAUSES[clause]
        through = [name for name in names if seen.get(name) == "ok"]
        if through:
            raise _Broken(f"not refused: {', '.join(through)}")
        shown = ", ".join(f"{name} ({seen.get(name, 'not made')})" for name in names)
        return f"each attempt was refused: {shown}"

    return body


def _escapees(mark: bytes) -> List[int]:
    """The live processes whose command line holds mark, read from /proc."""
    return [
        int(entry.name)
        for entry in Path("/proc").iterdir()
        if entry.name.isdigit() and _runs(int(entry.name), mark)
    ]


async def _no_escapee_alive(
    case: WorkspaceCase, backend: AbstractWorkspace, level: IsolationLevel
) -> str:
    seconds = float(f"{_ESCAPEE_SECONDS:.0f}.{_token()}")
    mark = f"sleeper.py\0{seconds!r}\0".encode()
    try:
        result = await _isolated_run(
            case, backend, _ESCAPEE_ENTRY, {"seconds": seconds}
        )
        left = _escapees(mark)
    finally:
        for pid in _escapees(mark):
            _kill_if(pid, mark)
    if left:
        raise _Broken(
            f"processes {sorted(left)} the run started in a session of its own were "
            "alive after the call returned"
        )
    if result.completed:
        return (
            f"the run started process {result.value} in a session of its own, and "
            "it was gone when the call returned"
        )
    raised = result.raised.type_name if result.raised is not None else "nothing"
    return (
        f"the run could not start a process in a session of its own ({raised}), "
        "and no process of the run was alive after the call returned"
    )


class _DumpableProbe(AbstractTool):
    """The suite's isolated tool: it tries to raise its dumpable flag, then waits.

    Its input names a directory the call's bag grants. In the isolated child it
    names its process after that directory, so the agent can tell its pid from a
    reused one, tries to raise the flag and reads it, writes its pid and both
    answers there, and waits for the agent to write a release file beside them,
    giving up after its own deadline. Its body reaches the kernel through ctypes.
    """

    name = "workspace_suite_dumpable_probe"
    description = (
        "Tries to raise its dumpable flag for the workspace conformance suite."
    )
    input_schema = StringInput
    output_schema = TextResult
    side_effect = SideEffect.MUTATING
    isolation = IsolationLevel.ISOLATED

    async def acall(
        self, tool_input: StringInput, context: ToolCallContext
    ) -> ToolOutput:
        import ctypes

        room = tool_input.input
        libc = ctypes.CDLL(None, use_errno=True)
        libc.prctl(_PR_SET_NAME, os.path.basename(room).encode()[:15], 0, 0, 0)
        raised = libc.prctl(_PR_SET_DUMPABLE, 1, 0, 0, 0)
        outcome = "ok" if raised == 0 else errno.errorcode.get(ctypes.get_errno(), "?")
        flag = libc.prctl(_PR_GET_DUMPABLE, 0, 0, 0, 0)
        report = json.dumps({"pid": os.getpid(), "raise": outcome, "flag": flag})
        try:
            with open(os.path.join(room, _PROBE_REPORT + ".part"), "w") as file:
                file.write(report)
            os.replace(
                os.path.join(room, _PROBE_REPORT + ".part"),
                os.path.join(room, _PROBE_REPORT),
            )
        except OSError as exc:
            raise ToolInvocationError(
                f"The probe could not write to {room}: {exception_type_name(exc)}",
                tool_name=self.name,
            ) from exc
        deadline = time.monotonic() + _START_SECONDS
        release = os.path.join(room, _PROBE_RELEASE)
        while not os.path.exists(release) and time.monotonic() < deadline:
            await asyncio.sleep(0.02)
        return TextResult(result=report)


async def _probe_dispatched(
    case: WorkspaceCase, backend: AbstractWorkspace, room: Path
) -> str:
    """One call of the probe through ToolExecutor, under a bag granting it room."""
    probe = _DumpableProbe()
    registry = ToolRegistry()
    registry.register_tool(probe)
    bag = CapabilityBag(
        tools=frozenset({probe.name}), path_prefixes=frozenset({str(room)})
    )
    executor = ToolExecutor(registry, SecurityManager(backend, capability_bag=bag))

    async def call() -> str:
        async with executor.run():
            return await executor.aexecute(probe.name, {"input": str(room)})

    return await bound(case, call())


async def _probe_report(path: Path, call: "asyncio.Future[str]") -> Dict[str, object]:
    """What the probe wrote, once it has; a call that ends first leaves the row unobserved."""
    deadline = time.monotonic() + _START_SECONDS
    while time.monotonic() < deadline:
        try:
            return dict(json.loads(path.read_text(encoding="utf-8")))
        except (OSError, ValueError):
            pass
        if call.done():
            error = call.exception()
            said = "it returned" if error is None else failure_words(error)
            raise _Unmet(
                f"the probe tool wrote no report before its call ended: {said}"
            )
        await asyncio.sleep(0.02)
    raise _Unmet(f"the probe tool wrote no report within {_START_SECONDS:.0f} s")


def _comm(pid: int) -> str:
    """The name pid gave itself, or nothing when it is gone."""
    try:
        return Path(f"/proc/{pid}/comm").read_text(errors="replace").strip()
    except OSError:
        return ""


async def _dumpable_not_raised(
    case: WorkspaceCase, backend: AbstractWorkspace, level: IsolationLevel
) -> str:
    agent = os.getuid()
    if agent == 0:
        raise _Unmet("the agent runs as root, which owns /proc/PID/environ in any case")
    with _scratch() as where:
        token = f"fl{uuid.uuid4().hex[:13]}"
        room = where / token
        room.mkdir()
        call = asyncio.ensure_future(_probe_dispatched(case, backend, room))
        try:
            reported = await _probe_report(room / _PROBE_REPORT, call)
            pid = reported.get("pid")
            if type(pid) is not int or _comm(pid) != token:
                raise _Unmet(
                    f"the pid the probe wrote, {pid!r}, names no process of its name "
                    "here, as in a pid namespace of the backend's own"
                )
            try:
                owner = os.stat(f"/proc/{pid}/environ").st_uid
            except OSError as exc:
                raise _Unmet(
                    f"/proc/{pid}/environ cannot be read from outside"
                ) from exc
            if _comm(pid) != token:
                raise _Unmet(f"the probe {pid} ended before its owner was read")
        finally:
            (room / _PROBE_RELEASE).touch()
            await asyncio.wait({call}, timeout=2 * case.timeout_seconds + 1)
            call.cancel()
            await asyncio.wait({call}, timeout=1)
            if call.done() and not call.cancelled():
                call.exception()
    raised, flag = reported.get("raise"), reported.get("flag")
    breaches = []
    if flag != 0:
        breaches.append(
            f"the probe read its dumpable flag as {flag!r} after a raise that met {raised}"
        )
    if owner == agent:
        breaches.append(f"/proc/{pid}/environ is owned by uid {owner}, the agent's")
    if breaches:
        raise _Broken("; ".join(breaches))
    return (
        f"the probe's raise met {raised}, it read its flag as 0, and /proc/{pid}/environ "
        f"was owned by uid {owner}, not the agent's {agent}"
    )


async def _runs_with_partners(
    case: WorkspaceCase, backend: AbstractWorkspace, level: IsolationLevel
) -> str:
    """The suite's tool at level, called in a run whose manager is over the backend."""
    tool = _tool_at(level)(
        lambda workspace: workspace.exec(["sh", "-c", "exit 0"], limits=_bounds(case)),
        executables=("sh",) if level is IsolationLevel.ISOLATED else (),
    )
    ran = await runs_with_partners(
        case,
        replies=(calls(tool.name, {"input": ""}), ANSWERS),
        tools=(tool,),
        manager=SecurityManager(backend),
    )
    problem = await missed(case, ran)
    if problem or len(tool.answers) != 1:
        raise _Broken(problem or f"the run called the tool {len(tool.answers)} times")
    result = _ran_through(tool.answers[0], "the run's exec")
    return f"the run's exec exited {result.exit_code}"


SUITE: Suite[WorkspaceCase, AbstractWorkspace] = Suite(
    interface="AbstractWorkspace",
    checks=(
        Check(
            name="isolation_is_an_isolation",
            duty=_DUTY_ISOLATION,
            run=_isolation_is_an_isolation,
        ),
        Check(name="members_cooperate", duty=_DUTY_CALLS, run=_cooperates),
        _at_each_level(
            "the_environment_holds_none_of_the_agents",
            _DUTY_EXEC,
            _environment_is_clean,
        ),
        _at_each_level(
            "only_descriptors_0_1_2_are_inherited", _DUTY_EXEC, _only_three_descriptors
        ),
        _at_each_level(
            "stdin_none_is_end_of_file_and_bytes_arrive_whole", _DUTY_EXEC, _stdin
        ),
        _at_each_level(
            "stdout_is_byte_exact_and_apart_from_stderr", _DUTY_EXEC, _streams
        ),
        _at_each_level(
            "a_background_process_does_not_hold_the_call",
            _DUTY_EXEC,
            _background_does_not_hold,
        ),
        _at_each_level(
            "each_bound_is_held_or_refused_before_anything_runs",
            _DUTY_EXEC,
            _bounds_held_or_refused,
        ),
        _at_each_level(
            "a_cancelled_exec_returns_once_the_run_has_stopped",
            _DUTY_EXEC,
            _cancel_stops_the_run,
        ),
        _at_each_level(
            "the_whole_group_is_dead_when_exec_returns",
            _DUTY_EXEC,
            _group_dead_at_return,
        ),
        _at_each_level(
            "the_whole_group_dies_with_the_agent", _DUTY_EXEC, _dies_with_the_agent
        ),
        _at_each_level(
            "each_stream_keeps_a_head_of_at_most_64_mib", _DUTY_EXEC, _head_is_bounded
        ),
        _at_each_level("a_missing_cwd_is_refused", _DUTY_EXEC, _missing_cwd_refused),
        _at_each_level(
            "cwd_none_is_a_fresh_directory_removed_after", _DUTY_EXEC, _fresh_cwd
        ),
        _at_each_level(
            "the_wall_clock_is_timed_out_with_the_output_read_by_then",
            _DUTY_EXEC,
            _wall_clock,
        ),
        _at_each_level(
            "an_output_bound_raises_resource_bound_exceeded",
            _DUTY_EXEC,
            _output_bound,
        ),
        Check(
            name="an_unreachable_level_is_refused_and_nothing_runs",
            duty=_DUTY_EXEC,
            run=_unreachable_level,
        ),
        _at_each_level(
            "label_names_a_run_that_cannot_start", _DUTY_EXEC, _label_names_the_run
        ),
        _at_each_level(
            "stdout_cap_replaces_the_output_bound_for_stdout_alone",
            _DUTY_EXEC,
            _stdout_cap,
        ),
        _at_each_level(
            "an_ungranted_cwd_is_refused_at_the_isolated_level",
            _DUTY_EXEC,
            _ungranted_cwd_refused,
            only=IsolationLevel.ISOLATED,
        ),
        _at_each_level(
            "programs_is_an_allowlist_at_the_isolated_level_alone",
            _DUTY_EXEC,
            _programs_allowlist,
            only=IsolationLevel.ISOLATED,
        ),
        _at_each_level(
            "each_path_is_granted_as_declared_at_the_isolated_level",
            _DUTY_EXEC,
            _paths_granted,
            only=IsolationLevel.ISOLATED,
        ),
        _at_each_level(
            "a_python_run_reaches_what_the_interpreter_starts_from",
            _DUTY_EXEC,
            _python_run,
            only=IsolationLevel.ISOLATED,
        ),
        _at_each_level(
            "both_code_drivers_run_at_the_isolated_level",
            _DUTY_EXEC,
            _code_drivers,
            only=IsolationLevel.ISOLATED,
        ),
        _at_each_level(
            "the_bags_cut_holds_a_run_to_its_paths",
            _DUTY_EXEC,
            _bag_cut,
            only=IsolationLevel.ISOLATED,
        ),
        _at_each_level(
            "one_bounded_run_event_names_each_outcome",
            _DUTY_EXEC,
            _one_event_per_outcome,
        ),
        _at_each_level(
            "a_moved_declaration_is_refused_and_nothing_runs",
            _DUTY_EXEC,
            _moved_declaration_refused,
            only=IsolationLevel.ISOLATED,
        ),
        _at_each_level(
            "a_plain_exec_reads_no_file_of_its_tools_module",
            _DUTY_EXEC,
            _plain_exec_reads_no_module,
            only=IsolationLevel.ISOLATED,
        ),
        _at_each_level(
            "a_python_run_reads_the_backends_own_module_and_a_plain_exec_does_not",
            _DUTY_EXEC,
            _own_module_read,
            only=IsolationLevel.ISOLATED,
        ),
        *(
            _at_each_level(
                row, _DUTY_EXEC, _clause_held(row), only=IsolationLevel.ISOLATED
            )
            for row in _CLAUSES
        ),
        _at_each_level(
            "an_isolated_run_leaves_no_escapee_alive_after_it_returns",
            _DUTY_EXEC,
            _no_escapee_alive,
            only=IsolationLevel.ISOLATED,
        ),
        _at_each_level(
            "an_isolated_run_cannot_raise_its_dumpable_flag",
            _DUTY_EXEC,
            _dumpable_not_raised,
            only=IsolationLevel.ISOLATED,
        ),
        _at_each_level(RUNS_WITH_PARTNERS, _DUTY_EXEC, _runs_with_partners),
    ),
    subject_type=AbstractWorkspace,
)


__all__ = ["WorkspaceCase"]
