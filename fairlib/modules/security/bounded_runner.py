# <NOT_REVIEWED>
# fairlib/modules/security/bounded_runner.py
"""The parent side of a command's bounded run: start the child, hold it to its bounds, end its group.

BoundedRunner starts the bounded child as a script under an isolated
interpreter, in a session of its own, with a scratch environment, a private
work directory and no descriptor of the parent's but its pipes. The script
is the launcher, which reads one request and becomes the command the request
names. The parent serves the pipes from a single loop until the child's leader
process exits, a bound trips, the caller cancels, or the leader is found
stopped. A stopped leader cannot end itself, so a stop is a failed child
whatever sent it: a process of the child's own group can send one at every
isolation level. However the run ends, the child's whole process group is
killed before anything else happens and the call returns once it is dead, so
nothing the command started outlives the call while it stays in the group.

At the bounded level this gives a resource bound and nothing more. The child
runs as the same user: it can read that user's files, open sockets and
signal other processes, and a process that leaves the process group, with
setpgid or setsid, survives the kill. The number of processes the child
creates is bounded only by the task bound: without it, a child that forks in
a loop fills the process table until the wall clock ends it. A child notices
its parent's death through a watcher process in its group, which a command
can kill; the wall-clock timer is displaced by a command that resets the
real-time interval timer itself. Disk is bounded only per file, by the file
size bound when one is set: a write past it kills the leader, but a child that
writes many files uses the cap once per file, so the removal of the work
directory after the kill takes as long as the tree the child left takes to
remove. It is for fairlib's own compute, never for code a model wrote.

The isolated level adds kernel confinement where the confinement probe
verifies the host (Linux x86_64, Landlock ABI 4 or later, the seccomp
filter mode). The child then reads only the interpreter, its libraries,
the fairlib code packages (never fairlib/config) and the code of the
modules the confinement names, and writes only its work directory; it cannot
open a socket, leave its process group or signal a process outside it, and
anything it starts inherits all of that. For a named module the parent
resolves what the child may read: a plain top-level module is one file
and its directory's names; a module inside a package is that package's
directory, with each enclosing package's __init__ file and names. The
confinement's paths are the real paths its caller walked, each a rule, and a
path a link has been put on since is the child's no-follow open's to refuse.
The child may execute the host programs the confinement names: the parent
resolves each on a fixed search path, refuses one the child could not be
granted or could not start and one under a path the run may write, grants the
directory of a system loader the interpreter's own libraries do not hold, and
sets the child's PATH to where they were found, in the order of the search.
A child that cannot confine itself refuses the run before the command starts,
and that refusal is a SandboxUnavailableError, never a run at a weaker level.
Only a step of the confinement itself says so: a bound the child could not
apply is a failed child, and running out of memory under a memory bound, at
any step, is the memory bound.

The child's home, temporary and plot-cache directories are one subdirectory
of its work directory, removed with it.

The task bound. A run whose bounds set max_tasks starts its child through
systemd-run as a transient scope of the user's service manager, whose
TasksMax holds every process and thread of the child's tree, whatever
session or group it moves to; with a wall clock set, the scope's
RuntimeMaxSec is the wall clock plus the kill grace, a backstop behind the
parent's own deadline that also ends a tree whose watcher was killed,
and its TimeoutStopSec is the kill grace. systemd-run is looked up in
/usr/bin and /bin, never on this process's PATH, and started by its
resolved path, with the runtime directory that reaches the user's bus added
to that one spawn's environment; the child drops it. The scope needs a user
systemd session with the pids controller delegated to it; without one a run
with a task bound is refused before any process starts, never run without
it. The child reads the task limit of its cgroup back into its handshake,
and a handshake that does not state one within the bound is refused.

Trust. The handshake frame is written by the launcher before the command
starts, so the isolation level a result reports is taken from it. Both output
streams are the command's, read under byte budgets.

Nothing POSIX-only is touched at import, so this module imports on any
platform; a platform that cannot enforce a bound is refused when a run is
asked for.
"""

import importlib
import importlib.util
import os
import selectors
import shlex
import shutil
import signal
import stat
import subprocess
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from enum import Enum
from typing import (
    Callable,
    Mapping,
    NamedTuple,
    NoReturn,
    Optional,
    Sequence,
    Union,
    cast,
)

from fairlib.core import sandbox_worker as protocol
from fairlib.core.bounded_io import (
    OutputPump,
    ReplyPump,
    ReplyReader,
    RequestPump,
)
from fairlib.core.errors import (
    ConfigurationError,
    FairlibError,
    ResourceBoundExceededError,
    SandboxUnavailableError,
    SandboxWorkerError,
)
from fairlib.core.limits import (
    bounded,
    exception_text,
    exception_type_name,
    limit,
    limit_float,
    type_name,
)
from fairlib.core.log import get_logger
from fairlib.core.sandbox import (
    Bound,
    ComputeBounds,
    ExecConfinement,
    ExecResult,
    IsolationLevel,
    is_plain_name,
    isolation_satisfies,
)
from fairlib.core.security_context import current_isolation
from fairlib.core.stream_run import exit_text, origin_rules
from fairlib.core.tool_declarations import program_names_refusal
from fairlib.modules.security import confinement

__all__ = ["VERIFIED_PLATFORMS", "BoundedRunner"]

logger = get_logger(__name__)

# The one process-wide pool that runs bounded children off the event loop.
# Managers are created freely, one per worker dispatch, so a pool per
# manager would multiply threads; and bounded calls never share asyncio's
# default to_thread executor, so they cannot starve its other users.
_POOL: Optional[ThreadPoolExecutor] = None
_POOL_THREADS: Optional[int] = None
_POOL_LOCK = threading.Lock()
_POOL_THREAD_PREFIX = "fairlib-bounded"


def bounded_pool() -> ThreadPoolExecutor:
    """The process-wide pool, created on first use; its size follows asyncio's default rule.

    Private to the security modules, and in no public list.
    """
    global _POOL
    with _POOL_LOCK:
        if _POOL is None:
            if _POOL_THREADS is None:
                cpus = os.cpu_count()
                threads = min(32, (1 if cpus is None else cpus) + 4)
            else:
                threads = _POOL_THREADS
            _POOL = ThreadPoolExecutor(
                max_workers=threads, thread_name_prefix=_POOL_THREAD_PREFIX
            )
        return _POOL


VERIFIED_PLATFORMS: tuple[str, ...] = ("linux",)
"""Prefixes of sys.platform on which a bounded run has been verified.

Support is decided by this list as well as by a probe for the calls the
runner needs. The probe alone would let a platform run that merely has the
calls, without anyone having seen the bounds hold there; a platform joins
this list when the bounded-run tests have passed on it."""

_REQUIRED_OS_NAMES: tuple[str, ...] = (
    "killpg",
    "waitid",
    "P_PID",
    "WEXITED",
    "WSTOPPED",
    "WNOWAIT",
    "WNOHANG",
    "CLD_STOPPED",
)

_POLL_SECONDS = 0.05
"""How often the loop looks at what no descriptor announces: a cancel
request, a leader that was stopped, and the leader's exit where the
platform has no process descriptor. Short enough to be prompt, long enough
to cost nothing."""

_REAP_SECONDS = 30.0
"""How long the killed group is waited for, its leader first. A killed process
exits soon unless the kernel holds it in an uninterruptible wait; the call
then fails typed instead of hanging with it."""

_GROUP_FIRST_PAUSE_SECONDS = 0.0002
"""The first pause while a killed group empties; each next one is twice as long,
up to _POLL_SECONDS. SIGKILL only marks a process, which is alive until the
kernel has run it and unmapped its memory, and no call waits for a group."""

_GROUP_LOOK_AFTER_PAUSE_SECONDS = 0.003
"""The pause from which the process table is read as well. The kernel lists a dead
process in its group until its reaper takes it, which an init is quick to do;
one that reaps no orphan would otherwise hold the call to the whole bound."""

_STDERR_EXCERPT_CHARS = 400
"""Characters of the child's standard error quoted in an error about a
child that died without a result: its last lines say why."""

_LOG_TEXT_CHARS = 200
"""Characters of caller-supplied text one audit log line carries."""

_NO_BOUNDED_CHILD = (
    "This platform cannot run a bounded child: it is not one a bounded run has "
    "been verified on, or it lacks the resource module or the process-group calls "
    "a bound is enforced with."
)
"""Why no level is reachable on a platform that cannot hold a bound."""

_WORK_DIR_PREFIX = "fairlib-bounded-"

_SCRATCH_VARIABLES: tuple[str, ...] = ("HOME", "TMPDIR", "MPLCONFIGDIR")
"""The child's whole environment at the bounded level: each names the
scratch subdirectory of the work directory."""

_SCRATCH_DIRECTORY = ".cache"
"""The subdirectory of the work directory that home, temporary files and
library caches go to, so the command finds its working directory as it left it."""

_INTERPRETER_SCRIPTS = ".bin"
"""The subdirectory of the work directory holding the scripts that start the
running interpreter under each declared interpreter name the interpreter's
own directory does not hold as that interpreter; the child's PATH lists it
first."""

_SCRIPT_MODE = 0o755

_OWNER_ONLY = 0o700

_TASK_LAUNCHER = "systemd-run"
"""The program that starts a child with a task bound inside a transient scope."""

_LAUNCHER_DIRECTORIES: tuple[str, ...] = ("/usr/bin", "/bin")
"""Where the launcher is looked up. It runs before any confinement, so the
path is fixed, never the agent's PATH."""

_RUNTIME_VARIABLE = "XDG_RUNTIME_DIR"
"""The variable that names the directory holding the user's bus socket."""

_BUS_SOCKET = "bus"

_UNIFIED_HIERARCHY = "/sys/fs/cgroup"
_UNIFIED_CONTROLLERS = "cgroup.controllers"
_PIDS_CONTROLLER = "pids"

_MICROSECONDS = 1_000_000

_LAUNCHER_EXIT_FAILURE = 1
"""The status systemd-run exits with when it could not start the scope. The
worker's own exits are 64 and above, so a scoped run that exits 1 before its
handshake never came from the worker's code."""

_SHORTEST_STOP_MICROSECONDS = 1000
"""The scope's stop timeout when the kill grace is 0. A timeout of 0 would
mean no timeout at all to systemd, so the strictest grace is one
millisecond there."""

_STDOUT = "stdout"
_STDERR = "stderr"

_LOADER_CACHE = "/etc/ld.so.cache"
"""What the system's loader reads to find a library, which a Python run's
extension modules need; a host with no such file gets no rule for it."""

_COMMAND_HEAD_BYTES = 64 << 20
"""The most of one output stream a run with no output bound keeps in
this process: what follows is read and dropped, and truncated says so. A run
that fills both streams holds at worst twice this, and the room a buffer keeps
to grow, an eighth of it, until its result is dropped."""


@dataclass(frozen=True)
class _Command:
    """What a run starts."""

    argv: tuple[str, ...]
    cwd: Optional[str]
    stdin: Optional[bytes]
    stdout_cap: Optional[int]


class _Stop(Enum):
    """Why the parent stopped a run before the leader exited on its own."""

    WALL = "wall"
    OUTPUT = "output"
    CANCEL = "cancel"
    REPLY = "reply"
    STOPPED = "stopped"


@dataclass(frozen=True)
class _TaskScope:
    """How a child with a task bound is started: the launcher and the user's runtime directory."""

    launcher: str
    runtime_dir: str

    def command(
        self, bounds: ComputeBounds, grace_seconds: float, child: list[str]
    ) -> list[str]:
        """The command that starts child inside a scope holding bounds' task bound."""
        command = [
            self.launcher,
            "--user",
            "--scope",
            "--collect",
            "--quiet",
            "-p",
            f"TasksMax={bounds.max_tasks}",
        ]
        if bounds.wall_seconds != 0:
            runtime = round((bounds.wall_seconds + grace_seconds) * _MICROSECONDS)
            stop = max(
                round(grace_seconds * _MICROSECONDS), _SHORTEST_STOP_MICROSECONDS
            )
            command += [
                "-p",
                f"RuntimeMaxSec={runtime}us",
                "-p",
                f"TimeoutStopSec={stop}us",
            ]
        return command + ["--"] + child


_DIRECTORY_FLAGS = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC


def _entries(dir_fd: int) -> list[tuple[str, bool]]:
    """The names in the open directory dir_fd, each with whether it is a directory.

    A symbolic link is never a directory here, so nothing is followed.
    """
    with os.scandir(dir_fd) as listing:
        return [(entry.name, entry.is_dir(follow_symlinks=False)) for entry in listing]


def _make_owners(parent_fd: int, name: str) -> None:
    """Give the owner every right on the directory name under parent_fd.

    Nothing is changed when the name is not a real directory or the owner
    already holds every right. The change never follows a symbolic link
    where the C library can refuse to; where the no-follow form raises (it
    does on glibc before 2.32, and on later ones without /proc or for a
    symbolic link) the name is changed as it stands, having just been seen
    as a real directory in a tree whose writers are all dead.
    """
    status = os.stat(name, dir_fd=parent_fd, follow_symlinks=False)
    if not stat.S_ISDIR(status.st_mode):
        return
    if stat.S_IMODE(status.st_mode) & _OWNER_ONLY == _OWNER_ONLY:
        return
    try:
        os.chmod(name, _OWNER_ONLY, dir_fd=parent_fd, follow_symlinks=False)
    except (NotImplementedError, ValueError):
        os.chmod(name, _OWNER_ONLY, dir_fd=parent_fd)


def _open_directory(parent_fd: int, name: str) -> int:
    """Make the directory name under parent_fd the owner's to empty, then open it."""
    _make_owners(parent_fd, name)
    return os.open(name, _DIRECTORY_FLAGS, dir_fd=parent_fd)


def _hoist(from_fd: int, name: str, top_fd: int, serial: int) -> int:
    """Move the directory name from from_fd to the top directory under a fresh name.

    Returns the next serial to try. A name the top directory already holds
    is skipped, never replaced.
    """
    while True:
        target = f".fairlib-remove-{serial}"
        serial += 1
        try:
            os.stat(target, dir_fd=top_fd, follow_symlinks=False)
            continue
        except FileNotFoundError:
            pass
        os.rename(name, target, src_dir_fd=from_fd, dst_dir_fd=top_fd)
        return serial


def _remove_tree(path: str) -> None:
    """Remove the directory tree at path, however deep, however its modes are set.

    The tree is taken apart by descriptor, never by joined path, so no path
    grows past PATH_MAX, and without recursion: each directory directly
    under the top has its files unlinked and its own directories moved up
    into the top, and is then removed, until the top is empty. At most
    four descriptors are open at a time, a listing's own copy included.
    Every directory is made the owner's before it is opened, and a
    symbolic link is unlinked, never followed. Raises OSError when
    something cannot be removed.
    """
    parent, top_name = os.path.split(os.path.abspath(path))
    parent_fd = os.open(parent, os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC)
    try:
        top_fd = _open_directory(parent_fd, top_name)
        try:
            serial = 0
            while True:
                entries = _entries(top_fd)
                if not entries:
                    break
                for name, is_directory in entries:
                    if not is_directory:
                        os.unlink(name, dir_fd=top_fd)
                        continue
                    inner_fd = _open_directory(top_fd, name)
                    try:
                        for inner, inner_is_directory in _entries(inner_fd):
                            if inner_is_directory:
                                _make_owners(inner_fd, inner)
                                serial = _hoist(inner_fd, inner, top_fd, serial)
                            else:
                                os.unlink(inner, dir_fd=inner_fd)
                    finally:
                        os.close(inner_fd)
                    os.rmdir(name, dir_fd=top_fd)
        finally:
            os.close(top_fd)
        os.rmdir(top_name, dir_fd=parent_fd)
    finally:
        os.close(parent_fd)


def _task_launcher() -> Optional[str]:
    """The launcher's resolved file on the fixed launcher path; None when it is not there."""
    found = shutil.which(_TASK_LAUNCHER, path=os.pathsep.join(_LAUNCHER_DIRECTORIES))
    return None if found is None else os.path.realpath(found)


def _task_scope() -> "Union[_TaskScope, str]":
    """How this host starts a task scope, or why it cannot.

    It needs systemd-run in /usr/bin or /bin, never looked up on this
    process's PATH, the user's bus socket in the runtime directory, the
    cgroup v2 hierarchy, and the pids controller delegated to the user's
    service manager. Nothing is started to find out: only the environment
    and those files are read.
    """
    if not sys.platform.startswith("linux"):
        return "a task scope is a feature of systemd on Linux"
    launcher = _task_launcher()
    if launcher is None:
        return f"{_TASK_LAUNCHER} is not in {os.pathsep.join(_LAUNCHER_DIRECTORIES)}"
    runtime_dir = os.environ.get(_RUNTIME_VARIABLE, "")
    if not os.path.isabs(runtime_dir):
        return (
            f"{_RUNTIME_VARIABLE} does not name an absolute directory, so the "
            "user's service manager cannot be reached"
        )
    bus = os.path.join(runtime_dir, _BUS_SOCKET)
    try:
        is_socket = stat.S_ISSOCK(os.stat(bus).st_mode)
    except OSError:
        is_socket = False
    if not is_socket:
        return f"there is no user bus socket at {bus}"
    if not os.path.isfile(os.path.join(_UNIFIED_HIERARCHY, _UNIFIED_CONTROLLERS)):
        return f"the cgroup v2 hierarchy is not mounted at {_UNIFIED_HIERARCHY}"
    uid = os.getuid()
    manager = os.path.join(
        _UNIFIED_HIERARCHY,
        "user.slice",
        f"user-{uid}.slice",
        f"user@{uid}.service",
        _UNIFIED_CONTROLLERS,
    )
    try:
        with open(manager, encoding="ascii") as handle:
            controllers = handle.read(4096).split()
    except (OSError, UnicodeDecodeError):
        controllers = []
    if _PIDS_CONTROLLER not in controllers:
        return (
            f"the {_PIDS_CONTROLLER} controller is not delegated to the user's "
            "service manager"
        )
    return _TaskScope(launcher, runtime_dir)


def _platform_supports_bounds() -> bool:
    """Whether this platform is verified and has every call the runner needs."""
    if not sys.platform.startswith(VERIFIED_PLATFORMS):
        return False
    try:
        importlib.import_module("resource")
    except ImportError:
        return False
    if not all(hasattr(os, name) for name in _REQUIRED_OS_NAMES):
        return False
    return hasattr(signal, "SIGKILL") and hasattr(signal, "SIGTERM")


_NO_ORIGINS: Mapping[str, tuple[str, ...]] = {
    name: () for name in protocol.ORIGIN_FIELDS
}

_NO_GRANTS: Mapping[str, tuple[str, ...]] = {name: () for name in protocol.GRANT_FIELDS}


def _reached_origins(
    origins: Mapping[str, Sequence[str]], subject: str
) -> dict[str, tuple[str, ...]]:
    """origins with each path replaced by the path its walk reached, the path a rule opens."""
    reached: dict[str, tuple[str, ...]] = {}
    for kind, paths in origins.items():
        ends: list[str] = []
        for path in paths:
            walk = protocol.link_walk(path, ())
            if walk.reached is None:
                raise ConfigurationError(
                    f"The module path {path} of {subject} cannot be checked: "
                    f"{walk.reason}."
                )
            ends.append(walk.reached)
        reached[kind] = tuple(ends)
    return reached


def _rules_of(
    read: Sequence[str], write: Sequence[str], subject: str
) -> dict[str, tuple[str, ...]]:
    """Read and write rules on existing paths, a directory or a file rule by what each is now."""
    rules: dict[str, list[str]] = {name: [] for name in protocol.GRANT_FIELDS}
    for paths, dirs, files in (
        (read, protocol.FIELD_READ_DIRS, protocol.FIELD_READ_FILES),
        (write, protocol.FIELD_WRITE_DIRS, protocol.FIELD_WRITE_FILES),
    ):
        for path in paths:
            if not os.path.exists(path):
                raise ConfigurationError(
                    f"{subject} declares the path grant {path}, which does not "
                    "exist; at the "
                    f"{IsolationLevel.ISOLATED.value} level each granted path is a "
                    f"kernel rule in the child of {subject}, and a rule needs an "
                    "existing path. Create it, or remove the grant."
                )
            rules[dirs if os.path.isdir(path) else files].append(path)
    return {name: tuple(paths) for name, paths in rules.items()}


_SEARCH_DIRECTORIES: tuple[str, ...] = ("/usr/local/bin", "/usr/bin", "/bin")
"""Where a declared program's name is looked up, after the interpreter's own
directory. The path is fixed, never the agent's PATH, so what a name grants
does not depend on how the agent was started."""

_INTERPRETER_NAMES = frozenset({"python3", "python"})
"""Names that start the running interpreter, as it was started. Each runs
from the interpreter's own directory when that directory's entry of the
name is the running interpreter, and otherwise through a script of the
run's own; neither is looked up on the search path."""

_SCRIPT_SHELL = "sh"
"""The program that runs the scripts behind the interpreter names; an
interpreter name that needs a script resolves and grants it too."""

_NOEXEC_MOUNT = getattr(os, "ST_NOEXEC", 0)
"""The statvfs flag of a mount that executes nothing, where a script behind
an interpreter name could not run."""

_PATH_VARIABLE = "PATH"

_SCRIPT_MAGIC = b"#!"
_HEAD_BYTES = 256
"""The bytes of a program's head its format is read from; the kernel reads a
script's interpreter line from no more than this."""


@dataclass(frozen=True)
class _Dependency:
    """A path a child's start or a declared program's lookup reads.

    label names it in a refusal; a tree counts everything beneath it too.
    """

    label: str
    path: str
    tree: bool = False


@dataclass(frozen=True)
class _Programs:
    """The declared programs of one dispatch, resolved.

    files are the resolved program files, each granted read and execute;
    library_dirs are the directories of their loaders that the interpreter's
    own library directories do not hold, each granted read and execute
    beneath; search_path lists the directories the declared names were
    found in, in search order, and is the child's PATH when files is not
    empty. script_names are the declared interpreter names whose entry in
    the interpreter's directory is not the running interpreter, each
    started through a script run by script_shell, the resolved sh; the
    others run from that directory. dependencies are the paths the
    programs' lookups read, which no write grant of the dispatch may hold.
    """

    files: tuple[str, ...]
    search_path: str
    library_dirs: tuple[str, ...] = ()
    script_names: tuple[str, ...] = ()
    script_shell: str = ""
    dependencies: tuple[_Dependency, ...] = ()


def _interpreter_directory() -> Optional[str]:
    """The directory of the running interpreter as started, unresolved; None if unknown."""
    directory = os.path.dirname(sys.executable or "")
    return directory if os.path.isabs(directory) else None


def _search_path() -> tuple[str, ...]:
    """The fixed search path: the interpreter's directory, then the system ones."""
    first = _interpreter_directory()
    return _SEARCH_DIRECTORIES if first is None else (first, *_SEARCH_DIRECTORIES)


def _find_program(name: str) -> Optional[str]:
    """Where name is found on the fixed search path, unresolved; None when nowhere.

    The first entry of that name wins, whatever it is. The child's PATH
    lists the directories in the same order, so its own lookup reaches the
    same entry first; the checks after it decide whether it may be granted.
    An interpreter name is found wherever the running interpreter is known.
    """
    if name in _INTERPRETER_NAMES:
        return sys.executable or None
    for directory in _search_path():
        candidate = os.path.join(directory, name)
        if os.path.lexists(candidate):
            return candidate
    return None


def missing_executables(names: Sequence[str]) -> tuple[str, ...]:
    """The program names that are not on this host's fixed search path at all."""
    return tuple(
        name for name in names if is_plain_name(name) and _find_program(name) is None
    )


def _read_head(path: str) -> bytes:
    with open(path, "rb") as handle:
        return handle.read(_HEAD_BYTES)


def _script_interpreter(head: bytes) -> str:
    """The first interpreter a script's first line names; empty when it names none."""
    line = head[len(_SCRIPT_MAGIC) :].split(b"\n", 1)[0]
    words = line.replace(b"\t", b" ").split()
    return words[0].decode("utf-8", "replace") if words else ""


def _within_any(path: str, roots: Sequence[str]) -> Optional[str]:
    """The first of roots that path is, or lies beneath; None for none."""
    for root in roots:
        if path == root or path.startswith(root.rstrip("/") + "/"):
            return root
    return None


@dataclass(frozen=True)
class _ProgramFormat:
    """What one read of a program's head found.

    unreadable is why the file could not be read, empty when it was read.
    A script has interpreter, the first word of its first line. An ELF
    program has headers_read, whether its program headers could be read,
    and loader, the loader they name, None for a static program. Anything
    else is neither.
    """

    unreadable: str = ""
    script: bool = False
    interpreter: str = ""
    elf: bool = False
    headers_read: bool = False
    loader: Optional[str] = None


def _program_format(real: str) -> _ProgramFormat:
    """Read the head of the program at real once and classify it."""
    try:
        head = _read_head(real)
    except OSError as exc:
        return _ProgramFormat(unreadable=os.strerror(exc.errno or 0))
    if head.startswith(_SCRIPT_MAGIC):
        return _ProgramFormat(script=True, interpreter=_script_interpreter(head))
    if not head.startswith(confinement.ELF_MAGIC):
        return _ProgramFormat()
    readable, loader = confinement.read_loader(real)
    return _ProgramFormat(elf=True, headers_read=readable, loader=loader)


def _format_refusal(
    real: str,
    form: _ProgramFormat,
    granted: frozenset[str],
    subject: str,
) -> Optional[str]:
    """Why the program at real, read as form, cannot run in the child with what it is granted.

    An ELF program's loader is not judged here; _library_dirs_for grants
    its directory or refuses it.
    """
    if form.unreadable:
        return f"its file {real} could not be read: {form.unreadable}"
    if form.script:
        interpreter = form.interpreter
        if not os.path.isabs(interpreter):
            return (
                "it is a script whose first line names no absolute interpreter "
                f"({interpreter!r})"
            )
        if os.path.realpath(interpreter) not in granted:
            return (
                f"it is a script run by {interpreter}, which {subject} does not "
                "declare; declare that program as well"
            )
        return None
    if not form.elf:
        return (
            f"{real} is neither an ELF program nor a script that names its interpreter"
        )
    if not form.headers_read:
        return f"the program headers of {real} could not be read"
    return None


def _written_grant(
    entry: str, reached: bool, write_grants: Sequence[str]
) -> Optional[str]:
    """The write grant under which a call could change entry; None for none.

    A write grant lets a call create, remove or rename anything beneath it,
    so an entry beneath one can be replaced. The path a lookup reaches is
    read for its content, so it may not be a write grant either; a granted
    directory's own entry on the way to something else is out of the
    call's reach. write_grants are resolved paths.
    """
    for grant in write_grants:
        if entry.startswith(grant.rstrip("/") + "/") or (reached and entry == grant):
            return grant
    return None


def _dependency_refusal(
    dependencies: Sequence[_Dependency], write_grants: Sequence[str]
) -> Optional[str]:
    """Why a dispatch that may write write_grants could change a dependency; None if none.

    No entry a dependency's lookup reads may lie under a write grant, nor
    the path it reaches be one; a tree must hold no write grant either.
    write_grants are the paths the parent's walks of them reached,
    compared as given and never resolved again.
    """
    grants = list(write_grants)
    for dependency in dependencies:
        walked = protocol.lookup_entries(dependency.path)
        if isinstance(walked, str):
            return f"{dependency.label} {dependency.path} cannot be checked: {walked}"
        entries, reached, _ = walked
        for entry in entries:
            grant = _written_grant(entry, entry == reached, grants)
            if grant is None:
                continue
            where = "is" if entry == grant else "lies under"
            if entry == dependency.path:
                return f"{dependency.label} {entry} {where} the write grant {grant}"
            return (
                f"{dependency.label} {dependency.path} is reached through {entry}, "
                f"which {where} the write grant {grant}"
            )
        if dependency.tree:
            held = next((g for g in grants if _within_any(g, [reached])), None)
            if held is not None:
                return f"{dependency.label} {reached} holds the write grant {held}"
    return None


_SANDBOX_LAUNCHER_FILE = "sandbox_launcher.py"
"""The script beside this module that a child starts on, by path: importing it
here would load a second copy of the worker into the agent's process."""


def _startup_dependencies(
    worker_path: str, layout: confinement.InterpreterLayout
) -> list[_Dependency]:
    """The paths every isolated child reads as it starts, before it confines itself.

    The interpreter as it is started, the environment file it looks for
    beside that path and one directory up and the home that file names, the
    script it starts, the worker and the confinement module the sandbox
    launcher loads, each where its module really sits, the interpreter's library
    directories as it reports them and, as trees, their real paths (whose
    .pth files run at the start) and fairlib's package. Each link at the
    top of a library directory is a tree of its own, looked up as the
    import does: a .pth file, sitecustomize or a package linked in from
    elsewhere runs as the child starts, so neither its lookup nor what it
    reaches may lie under a write grant. The rest of the import path is
    not among them: that is the caller's to keep apart.
    """
    found: list[_Dependency] = []
    executable = sys.executable or ""
    if os.path.isabs(executable):
        directory = os.path.dirname(executable)
        configs = [
            os.path.join(directory, confinement._VENV_CONFIG),
            os.path.join(os.path.dirname(directory), confinement._VENV_CONFIG),
        ]
        found.append(_Dependency("the interpreter", executable))
        found += [
            _Dependency("the interpreter's environment file", config)
            for config in configs
        ]
        found += [
            _Dependency("the home the interpreter's environment file names", home)
            for config in configs
            for home in _environment_homes(config)
        ]
    found += [
        _Dependency("the sandbox launcher", worker_path),
        _Dependency("the worker", os.path.realpath(protocol.__file__)),
        _Dependency("the confinement module", os.path.realpath(confinement.__file__)),
    ]
    roots = confinement.library_roots(layout, refuse=protocol.rule_refusal)
    found += [
        _Dependency("the interpreter's library directory", root, tree=True)
        for root in roots
    ]
    found += [
        _Dependency("the link in the interpreter's library directory", link, tree=True)
        for root in roots
        for link in _top_level_links(root)
    ]
    found.append(
        _Dependency("the fairlib package", confinement.FAIRLIB_ROOT, tree=True)
    )
    found += [
        _Dependency("the interpreter's library directory", path)
        for path in confinement.library_paths(layout, refuse=protocol.rule_refusal)
    ]
    return found


def _top_level_links(directory: str) -> list[str]:
    """The entries at the top of directory that are links, read without following one.

    A directory that cannot be listed has none to name: its own tree
    dependency still stands, and a child cannot import from it either.
    """
    try:
        with os.scandir(directory) as entries:
            return sorted(entry.path for entry in entries if entry.is_symlink())
    except OSError:
        return []


# The most an environment file is read for its home, far above any real one.
_ENVIRONMENT_FILE_BYTES = 1 << 16


def _environment_homes(config: str) -> list[str]:
    """The absolute home values the environment file at config names; none when it is absent.

    The interpreter finds its standard library through that home before
    any fairlib code runs, so a link on the way to it is a dependency.
    Each line is read as the interpreter reads it: a key, an equals sign
    and a value, the key compared without case. Only a regular file is
    read, so nothing planted at that path can hold the parent.
    """
    try:
        fd = os.open(config, os.O_RDONLY | os.O_NONBLOCK | os.O_CLOEXEC)
    except OSError:
        return []
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            return []
        text = os.read(fd, _ENVIRONMENT_FILE_BYTES).decode("utf-8", "replace")
    except OSError:
        return []
    finally:
        os.close(fd)
    homes: list[str] = []
    for line in text.splitlines():
        key, equals, value = line.partition("=")
        home = value.strip()
        if equals and key.strip().lower() == "home" and os.path.isabs(home):
            homes.append(home)
    return homes


def _refuse_over_wide_grants(
    subject: str, grants: Mapping[str, tuple[str, ...]]
) -> None:
    """Refuse a granted path the child's rules never grant, before any child starts.

    Each path rule is held to the check the child's rule build applies: the
    filesystem root, the interpreter's prefix, the fairlib package and its
    configuration are never granted, read or write.
    """
    base_prefix = os.path.realpath(confinement.InterpreterLayout.current().base_prefix)
    kinds = (
        (protocol.FIELD_READ_DIRS, True, False),
        (protocol.FIELD_READ_FILES, False, False),
        (protocol.FIELD_WRITE_DIRS, True, True),
        (protocol.FIELD_WRITE_FILES, False, True),
    )
    for field, directory, writes in kinds:
        for path in grants.get(field, ()):
            refusal = protocol.rule_refusal(
                path,
                directory=directory,
                writes=writes,
                base_prefix=base_prefix,
                package=confinement.FAIRLIB_ROOT,
            )
            if refusal is not None:
                raise ConfigurationError(
                    f"{subject} declares the path grant {path}, which an isolated "
                    f"child is never granted: {refusal} Grant a narrower path."
                )


def _temp_directory_refusal(
    subject: str, write_grants: Sequence[str]
) -> Optional[ConfigurationError]:
    """The refusal of a dispatch that may write the temp directory work directories are made in."""
    temp = tempfile.gettempdir()
    reason = _dependency_refusal(
        (_Dependency("the temp directory", temp),), write_grants
    )
    if reason is None:
        return None
    return ConfigurationError(
        f"{subject} may write the temp directory {os.path.realpath(temp)} its "
        f"isolated child's work directory is made in: {reason}. A call could "
        "rename a later child's work directory or put a link in its place. "
        "Grant a directory inside it, not the temp directory itself or one "
        "that holds it."
    )


def _write_refusal(subject: str, reason: str) -> ConfigurationError:
    """The refusal of a dispatch that may write what a child starts from or runs."""
    return ConfigurationError(
        f"{subject} may write what an isolated child starts from or runs: "
        f"{reason}, a path this dispatch may write. A call could plant or "
        "replace it there, and a later child would start or run what it "
        "planted. Grant a scratch copy that holds none of it."
    )


def _interpreter_script(shell: str, executable: str) -> str:
    """The script an interpreter name runs: executable as started, with every argument."""
    return f'#!{shell}\nexec {shlex.quote(executable)} "$@"\n'


def _checked_program(
    name: str, where: str, layout: confinement.InterpreterLayout, subject: str
) -> str:
    """The file where resolves to, refused unless it may be granted as a program."""
    real = os.path.realpath(where)
    refusal = protocol.rule_refusal(
        real,
        directory=False,
        writes=False,
        base_prefix=os.path.realpath(layout.base_prefix),
        package=confinement.FAIRLIB_ROOT,
    )
    if refusal is not None:
        raise ConfigurationError(
            f"{subject} declares the program {name!r}, found at {where}: {refusal}"
        )
    try:
        mode = os.stat(real).st_mode
    except OSError as exc:
        raise ConfigurationError(
            f"{subject} declares the program {name!r}, found at {where}, which "
            f"could not be read: {os.strerror(exc.errno or 0)}."
        ) from exc
    if not stat.S_ISREG(mode):
        raise ConfigurationError(
            f"{subject} declares the program {name!r}, found at {where}, which is "
            "not a regular file."
        )
    if not mode & (stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH):
        raise ConfigurationError(
            f"{subject} declares the program {name!r}, found at {where}, which "
            "has no execute bit."
        )
    return real


def resolve_executables(carried: object, subject: str) -> _Programs:
    """Resolve the host programs a tool declares into file rules and the child's PATH.

    Each name is looked up on the fixed search path, never the agent's
    PATH. The file it resolves to must lie outside every tree never
    granted, be a regular file with an execute bit, and be a program the
    child can start with what it holds: a script's first interpreter is the
    interpreter or a declared program, and an ELF program's loader lies
    under the library directories every isolated child reads, or in a
    system library directory, whose directory is then granted as well; a
    static program needs neither. python3 and python are never looked up:
    each starts the running interpreter as it was started, from the
    interpreter's own directory when that directory's entry of the name
    resolves to the running interpreter, and otherwise through a script in
    the child's work directory run by sh, which is then resolved and
    granted with it; an interpreter that does not know its absolute path
    refuses them. Anything refused refuses the whole dispatch, naming the
    program, before any child starts. The search path lists each directory
    a declared name was found in, in the order of the search. The result's
    dependencies are every path the programs' lookups read, which the
    runner refuses a dispatch's write grants to hold.

    Raises:
        ConfigurationError: carried is not a list of program names, or a
            name does not resolve to a program the child may be granted.
    """
    refusal = program_names_refusal(carried, (list,))
    if refusal is not None:
        raise ConfigurationError(f"The executables of {subject} {refusal}")
    # The refusal above holds carried to a plain list of plain str.
    names = cast("list[str]", carried)
    layout = confinement.InterpreterLayout.current()
    search = _search_path()
    interpreter_names = tuple(
        dict.fromkeys(name for name in names if name in _INTERPRETER_NAMES)
    )
    named: list[str] = [name for name in names if name not in _INTERPRETER_NAMES]
    interpreter = os.path.realpath(sys.executable) if sys.executable else ""
    direct, script_names, dependencies = _interpreter_entries(
        interpreter_names, interpreter, layout, subject
    )
    found = _named_programs(named, script_names, search, layout, subject)
    library_dirs, program_dependencies = _program_rules(
        found, interpreter, layout, subject
    )
    dependencies += program_dependencies
    script_shell = ""
    if script_names:
        script_shell = next(p.real for p in found if p.name == _SCRIPT_SHELL)
        if any(character.isspace() for character in script_shell):
            raise ConfigurationError(
                f"{subject} declares the program {script_names[0]!r}, which "
                f"the child starts through a script run by {script_shell}, a path "
                "a script's first line cannot name: it holds a space."
            )
    order = {directory: index for index, directory in enumerate(search)}
    located = [p.where for p in found if p.declared] + direct
    directories: list[str] = []
    for where in sorted(
        located, key=lambda path: order.get(os.path.dirname(path), len(order))
    ):
        directory = os.path.dirname(where)
        if directory not in directories:
            directories.append(directory)
    files = {p.real for p in found}
    if interpreter_names:
        files.add(interpreter)
    return _Programs(
        files=tuple(sorted(files)),
        search_path=os.pathsep.join(directories),
        library_dirs=tuple(library_dirs),
        script_names=tuple(script_names),
        script_shell=script_shell,
        dependencies=tuple(dependencies),
    )


class _Found(NamedTuple):
    """A program name looked up on the search path.

    where is the entry found, real the file it resolves to, and declared
    whether the tool declared the name or the run needs it for its scripts.
    """

    name: str
    where: str
    real: str
    declared: bool


def _interpreter_entries(
    names: Sequence[str],
    interpreter: str,
    layout: confinement.InterpreterLayout,
    subject: str,
) -> tuple[list[str], list[str], list[_Dependency]]:
    """How each declared interpreter name starts the running interpreter.

    Returns the entries of the interpreter's directory that run it
    directly, the names that need a script, and the paths their lookups
    read. interpreter is the running interpreter's real path.
    """
    direct: list[str] = []
    script_names: list[str] = []
    dependencies: list[_Dependency] = []
    if not names:
        return direct, script_names, dependencies
    started = sys.executable or ""
    if not os.path.isabs(started):
        raise ConfigurationError(
            f"{subject} declares the program {names[0]!r}, which "
            "starts the running interpreter, and this interpreter does not "
            f"know its own absolute path ({started!r}). Start the agent with "
            "an interpreter named by an absolute path, or remove "
            f"{names[0]!r} from executables."
        )
    _checked_program(names[0], started, layout, subject)
    for name in names:
        entry = os.path.join(os.path.dirname(started), name)
        if os.path.lexists(entry) and os.path.realpath(entry) == interpreter:
            direct.append(entry)
            dependencies.append(_Dependency(f"the program {name!r}", entry))
        else:
            script_names.append(name)
            dependencies.append(_Dependency(f"the program {name!r}", started))
    return direct, script_names, dependencies


def _named_programs(
    named: Sequence[str],
    script_names: Sequence[str],
    search: Sequence[str],
    layout: confinement.InterpreterLayout,
    subject: str,
) -> list[_Found]:
    """Look up each declared program, and sh when a name needs a script, on the search path."""
    lookups = [(name, True) for name in named]
    if script_names and _SCRIPT_SHELL not in named:
        lookups.append((_SCRIPT_SHELL, False))
    found: list[_Found] = []
    for name, declared in lookups:
        where = _find_program(name)
        if where is None:
            if declared:
                raise ConfigurationError(
                    f"{subject} declares the program {name!r}, which is not in "
                    f"{os.pathsep.join(search)}. Install it, or remove it from "
                    "executables."
                )
            raise ConfigurationError(
                f"{subject} declares the program {script_names[0]!r}, which "
                f"the child starts through a script run by {name}, and {name} is "
                f"not in {os.pathsep.join(search)}. Install it, or remove "
                f"{script_names[0]!r} from executables."
            )
        real = _checked_program(name, where, layout, subject)
        found.append(_Found(name, where, real, declared))
    return found


def _program_rules(
    found: Sequence[_Found],
    interpreter: str,
    layout: confinement.InterpreterLayout,
    subject: str,
) -> tuple[list[str], list[_Dependency]]:
    """The loader directories the found programs need granted, and the paths they read.

    Each program is read once, and that read both judges whether the
    child can start it and names the loader directory it is granted.
    """
    granted = frozenset({interpreter, *(p.real for p in found)} - {""})
    roots = confinement.library_roots(layout, refuse=protocol.rule_refusal)
    library_dirs: list[str] = []
    dependencies: list[_Dependency] = []
    for name, where, real, _ in found:
        form = _program_format(real)
        refusal = _format_refusal(real, form, granted, subject)
        if refusal is None:
            added = _library_dirs_for(form, roots, layout)
            if isinstance(added, str):
                refusal = added
            else:
                library_dirs += [d for d in added if d not in library_dirs]
                dependencies += [
                    _Dependency(
                        f"the loader directory of the program {name!r}", d, True
                    )
                    for d in added
                ]
        if refusal is not None:
            raise ConfigurationError(
                f"{subject} declares the program {name!r}, found at {where}, which "
                f"it cannot run: {refusal}."
            )
        dependencies.append(_Dependency(f"the program {name!r}", where))
        if form.script:
            dependencies.append(
                _Dependency(
                    f"the interpreter of the program {name!r}", form.interpreter
                )
            )
    return library_dirs, dependencies


def _library_dirs_for(
    form: _ProgramFormat,
    roots: Sequence[str],
    layout: confinement.InterpreterLayout,
) -> Union[tuple[str, ...], str]:
    """The loader directories a program read as form needs granted, or why it cannot run."""
    if form.loader is None:
        return ()
    return confinement.loader_directories(
        form.loader, layout, roots, refuse=protocol.rule_refusal
    )


@dataclass(frozen=True)
class _Knobs:
    """The settings one run reads, taken once when the run starts."""

    grace_seconds: float
    reply_bytes: int
    text_chars: int

    @classmethod
    def read(cls) -> "_Knobs":
        """Read limits.compute, and the cap on failure text the observation group holds.

        limits.observation.max_result_chars caps a tool's failure text, and
        a raised message or a status text from the child is exactly that
        once it reaches a tool boundary, so the same knob bounds it here.
        """
        return cls(
            grace_seconds=limit_float("limits", "compute", "kill_grace_seconds"),
            reply_bytes=limit("limits", "compute", "reply_bytes"),
            text_chars=limit("limits", "observation", "max_result_chars"),
        )


def _has_another_task(pid: str) -> bool:
    """Whether a process /proc calls a zombie still runs: its main thread alone has exited."""
    try:
        return len(os.listdir(f"/proc/{pid}/task")) > 1
    except OSError:
        return False


def _has_a_live_member(group: int) -> bool:
    """Whether a process of group is alive, read from /proc; a dead one its reaper holds is not.

    The state /proc gives is the main thread's, so a zombie with another task is alive.
    With no /proc to read the answer is yes, so the kernel's list of the group decides.
    """
    wanted = str(group).encode("ascii")
    try:
        names = os.listdir("/proc")
    except OSError:
        return True
    for name in names:
        if name.isdigit():
            try:
                with open(f"/proc/{name}/stat", "rb") as file:
                    fields = file.read().rpartition(b")")[2].split()
            except OSError:
                continue
            if fields[2:3] == [wanted] and fields[0] != b"X":
                if fields[0] != b"Z" or _has_another_task(name):
                    return True
    return False


class _Run:
    """One bounded run, from the attest pipe to the removed work directory.

    execute starts the child and serves its pipes; end kills the group and
    releases everything and is safe to call whatever execute did; outcome
    turns what was observed into the result or the typed error.
    """

    def __init__(
        self,
        worker_path: str,
        subject: str,
        bounds: ComputeBounds,
        required: IsolationLevel,
        origins: Mapping[str, tuple[str, ...]],
        grants: Mapping[str, tuple[str, ...]],
        available: frozenset[IsolationLevel],
        knobs: _Knobs,
        cancel: threading.Event,
        scope: Optional[_TaskScope],
        programs: Optional[_Programs],
        command: _Command,
    ) -> None:
        self._command = command
        self._stdin_read = -1
        self._stdin_write = -1
        self._stdin_pump: Optional[RequestPump] = None
        self._worker_path = worker_path
        self._scope = scope
        self._programs = programs
        self._subject = subject
        self._bounds = bounds
        self._required = required
        self._origins = origins
        self._grants = grants
        self._available = available
        self._knobs = knobs
        self._cancel = cancel
        self._attest_read = -1
        self._attest_write = -1
        self._work_dir: Optional[str] = None
        self._proc: Optional[subprocess.Popen[bytes]] = None
        self._selector: Optional[selectors.BaseSelector] = None
        self._process_fd = -1
        self._watched: set[int] = set()
        self._request: Optional[RequestPump] = None
        self._request_fd = -1
        self._outputs: dict[int, OutputPump] = {}
        self._reply: Optional[ReplyPump] = None
        self._spawned_at = 0.0
        self._ended_at: Optional[float] = None
        self._stop: Optional[_Stop] = None
        self._exited = False
        self._status_lost = False
        self._exit_status: Optional[int] = None
        self._problems: list[str] = []

    # Starting the child

    def execute(self) -> None:
        """Start the child and serve it until its leader exits or the run is stopped."""
        self._open_attest_pipe()
        self._make_work_dir()
        frame = self._request_frame()
        self._spawn()
        self._watch(frame)
        self._serve(self._deadline(), watching=True)
        polite = self._stop in (_Stop.WALL, _Stop.OUTPUT, _Stop.CANCEL)
        if polite and not self._exited and self._knobs.grace_seconds > 0:
            self._signal_group(signal.SIGTERM)
            self._serve(time.monotonic() + self._knobs.grace_seconds, watching=False)

    def _deadline(self) -> Optional[float]:
        """When the parent stops the run for its wall clock; None without one."""
        if self._bounds.wall_seconds == 0:
            return None
        return self._spawned_at + self._bounds.wall_seconds

    def _open_attest_pipe(self) -> None:
        try:
            self._attest_read, self._attest_write = os.pipe()
            os.set_blocking(self._attest_read, False)
            if self._command.stdin is not None:
                self._stdin_read, self._stdin_write = os.pipe()
                os.set_blocking(self._stdin_write, False)
        except OSError as exc:
            raise self._os_failure("The attest pipe could not be made", exc) from exc

    def _request_frame(self) -> bytes:
        """Encode the launcher's request, or refuse one it could not take."""
        work_dir = self._work_dir
        if work_dir is None:
            raise SandboxWorkerError(
                "The bounded child has no work directory.",
                kind=SandboxWorkerError.Kind.INTERNAL,
            )
        frame = protocol.encode_frame(
            protocol.build_launcher_request(
                protocol.RunTerms(
                    cpu_seconds=self._bounds.cpu_seconds,
                    memory_bytes=self._bounds.memory_bytes,
                    wall_seconds=self._bounds.wall_seconds,
                    file_bytes=self._bounds.file_bytes,
                    max_tasks=self._bounds.max_tasks,
                    kill_grace_seconds=self._knobs.grace_seconds,
                    int_max_str_digits=sys.get_int_max_str_digits(),
                    text_chars=self._knobs.text_chars,
                    required=self._required.value,
                ),
                command=self._command_field(work_dir),
            )
        )
        if frame is None or len(frame) - protocol.PREFIX_DIGITS > (
            protocol.MAX_REQUEST_BYTES
        ):
            raise SandboxWorkerError(
                f"The command of {self._subject} does not fit the "
                f"{protocol.MAX_REQUEST_BYTES} bytes the bounded child reads.",
                kind=SandboxWorkerError.Kind.REQUEST,
            )
        return frame

    def _command_field(self, work_dir: str) -> dict[str, object]:
        """The request's command field: what the launcher runs and confines itself to."""
        return {
            protocol.FIELD_ARGV: list(self._command.argv),
            protocol.FIELD_CWD: self._command.cwd or work_dir,
            protocol.FIELD_STDIN_FD: None if self._stdin_read < 0 else self._stdin_read,
            protocol.FIELD_ATTEST_FD: self._attest_write,
            protocol.FIELD_WORK_DIR: work_dir,
            protocol.FIELD_ORIGINS: {k: list(v) for k, v in self._origins.items()},
            protocol.FIELD_GRANTS: {k: list(v) for k, v in self._grants.items()},
        }

    def _make_work_dir(self) -> None:
        """Make the work directory, named by its real path.

        The request names that path and the child refuses to confine itself
        unless it runs in the object there. No write grant of an isolated
        run holds the temp directory it is made in, so no call of one can
        rename it or put a link in its place.
        """
        try:
            self._work_dir = os.path.realpath(tempfile.mkdtemp(prefix=_WORK_DIR_PREFIX))
        except OSError as exc:
            raise self._os_failure("The work directory could not be made", exc) from exc
        try:
            os.mkdir(os.path.join(self._work_dir, _SCRATCH_DIRECTORY), _OWNER_ONLY)
        except OSError as exc:
            raise self._os_failure(
                "The scratch directory could not be made", exc
            ) from exc
        programs = self._programs
        if programs is not None and programs.script_names:
            self._write_interpreter_scripts(self._work_dir, programs)

    def _write_interpreter_scripts(self, work_dir: str, programs: _Programs) -> None:
        """Write the script each interpreter name that needs one starts the interpreter through.

        The directory is new with the work directory, and each file is
        created, never opened where something already is. A directory on a
        mount that executes nothing is refused before the child starts: no
        script there could run.
        """
        directory = os.path.join(work_dir, _INTERPRETER_SCRIPTS)
        text = os.fsencode(_interpreter_script(programs.script_shell, sys.executable))
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW
        try:
            os.mkdir(directory, _OWNER_ONLY)
            mount = os.statvfs(directory)
        except OSError as exc:
            raise self._os_failure(
                "The interpreter scripts could not be written", exc
            ) from exc
        if mount.f_flag & _NOEXEC_MOUNT:
            names = ", ".join(repr(name) for name in programs.script_names)
            raise ConfigurationError(
                f"{self._subject} declares {names}, which its isolated child "
                "starts through a script in its work directory, and "
                f"{os.path.dirname(work_dir)} is on a mount that executes "
                "nothing (noexec), so no script there can run. Point TMPDIR at "
                f"a directory on a mount that allows execution, or remove {names} "
                "from executables."
            )
        try:
            for name in programs.script_names:
                fd = os.open(os.path.join(directory, name), flags, _SCRIPT_MODE)
                with os.fdopen(fd, "wb") as handle:
                    os.fchmod(handle.fileno(), _SCRIPT_MODE)
                    handle.write(text)
        except OSError as exc:
            raise self._os_failure(
                "The interpreter scripts could not be written", exc
            ) from exc

    def _spawn(self) -> None:
        """Start the child in its own session with nothing of the parent's but its pipes."""
        executable = sys.executable
        if executable is None or executable == "":
            raise SandboxWorkerError(
                "This interpreter does not know its own executable, so the "
                "bounded child cannot be started.",
                kind=SandboxWorkerError.Kind.START,
            )
        work_dir = self._work_dir
        if work_dir is None:
            raise SandboxWorkerError(
                "The bounded child has no work directory.",
                kind=SandboxWorkerError.Kind.INTERNAL,
            )
        command = [executable, "-I", self._worker_path]
        if self._scope is not None:
            command = self._scope.command(
                self._bounds, self._knobs.grace_seconds, command
            )
        self._spawned_at = time.monotonic()
        try:
            self._proc = subprocess.Popen(
                command,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                pass_fds=(
                    (self._attest_write,)
                    if self._stdin_read < 0
                    else (self._attest_write, self._stdin_read)
                ),
                close_fds=True,
                start_new_session=True,
                cwd=work_dir,
                env=self._environment(work_dir),
            )
        except (OSError, subprocess.SubprocessError) as exc:
            raise self._os_failure(
                "The bounded child could not be started", exc
            ) from exc
        finally:
            self._close(self._attest_write)
            self._close(self._stdin_read)
            self._attest_write = self._stdin_read = -1

    def _environment(self, work_dir: str) -> dict[str, str]:
        scratch = os.path.join(work_dir, _SCRATCH_DIRECTORY)
        environment = {name: scratch for name in _SCRATCH_VARIABLES}
        if self._scope is not None:
            environment[_RUNTIME_VARIABLE] = self._scope.runtime_dir
        programs = self._programs
        if programs is not None and programs.files:
            directories = [programs.search_path] if programs.search_path else []
            if programs.script_names:
                directories.insert(0, os.path.join(work_dir, _INTERPRETER_SCRIPTS))
            environment[_PATH_VARIABLE] = os.pathsep.join(directories)
        elif self._required is IsolationLevel.BOUNDED:
            # Nothing confines the lookup at this level, and it reads the path
            # the isolated level resolves on, never the agent's.
            environment[_PATH_VARIABLE] = os.pathsep.join(_search_path())
        return environment

    def _watch(self, frame: bytes) -> None:
        """Make every pipe non-blocking and register it with one selector."""
        proc = self._proc
        if proc is None or proc.stdin is None or proc.stdout is None:
            raise SandboxWorkerError(
                "The bounded child was started without its pipes.",
                kind=SandboxWorkerError.Kind.INTERNAL,
            )
        if proc.stderr is None:
            raise SandboxWorkerError(
                "The bounded child was started without its pipes.",
                kind=SandboxWorkerError.Kind.INTERNAL,
            )
        try:
            self._request_fd = proc.stdin.fileno()
            streams = ((proc.stdout.fileno(), _STDOUT), (proc.stderr.fileno(), _STDERR))
            for fd in (self._request_fd, streams[0][0], streams[1][0]):
                os.set_blocking(fd, False)
            selector = selectors.DefaultSelector()
            self._selector = selector
            self._request = RequestPump(self._request_fd, frame)
            self._reply = ReplyPump(self._attest_read, self._knobs.reply_bytes)
            selector.register(self._request_fd, selectors.EVENT_WRITE)
            selector.register(self._attest_read, selectors.EVENT_READ)
            self._watched = {self._request_fd, self._attest_read}
            for fd, name in streams:
                self._outputs[fd] = self._output_pump(fd, name)
                selector.register(fd, selectors.EVENT_READ)
                self._watched.add(fd)
            self._watch_stdin(selector)
            self._watch_process(selector, proc.pid)
        except (OSError, ValueError, KeyError) as exc:
            raise self._os_failure(
                "The bounded child's pipes could not be watched", exc
            ) from exc

    def _output_pump(self, fd: int, name: str) -> OutputPump:
        """The pump of one output stream, which keeps a bounded head."""
        cap = self._bounds.output_bytes
        if name == _STDOUT and self._command.stdout_cap is not None:
            cap = self._command.stdout_cap
        return OutputPump(fd, name, cap, head=_COMMAND_HEAD_BYTES)

    def _watch_stdin(self, selector: selectors.BaseSelector) -> None:
        """Pump the command's standard input, closing the pipe when all is written."""
        if self._stdin_write < 0:
            return
        self._stdin_pump = RequestPump(self._stdin_write, self._command.stdin or b"")
        if self._stdin_pump.done:
            self._close(self._stdin_write)
            self._stdin_write = -1
            return
        selector.register(self._stdin_write, selectors.EVENT_WRITE)
        self._watched.add(self._stdin_write)

    def _watch_process(self, selector: selectors.BaseSelector, pid: int) -> None:
        """Register a process descriptor, which turns readable when the leader exits.

        Without one the loop finds the exit by polling, a slice later.
        """
        if not hasattr(os, "pidfd_open"):
            return
        try:
            self._process_fd = os.pidfd_open(pid)
        except OSError:
            self._process_fd = -1
            return
        selector.register(self._process_fd, selectors.EVENT_READ)
        self._watched.add(self._process_fd)

    # Serving the pipes

    def _serve(self, until: Optional[float], watching: bool) -> None:
        """Pump the pipes until the leader exits or the until deadline arrives.

        While watching, a tripped budget, a refused reply, a cancel and the
        deadline itself each stop the run and are recorded as the reason.
        The grace wait runs with watching off: it still pumps, so a child
        that flushes on SIGTERM is not held by a full pipe.
        """
        while not self._leader_exited():
            if self._leader_stopped():
                if self._stop is None:
                    self._stop = _Stop.STOPPED
                return
            if watching and self._stop is not None:
                return
            now = time.monotonic()
            if until is not None and now >= until:
                if watching:
                    self._stop = _Stop.WALL
                return
            if watching and self._cancel is not None and self._cancel.is_set():
                self._stop = _Stop.CANCEL
                return
            self._pump_ready(self._wait_seconds(until, now))

    def _wait_seconds(self, until: Optional[float], now: float) -> float:
        """How long one select waits: never past a poll slice, so a stop is seen."""
        wait = _POLL_SECONDS if until is None else max(0.0, until - now)
        return min(wait, _POLL_SECONDS)

    def _pump_ready(self, wait: Optional[float]) -> None:
        selector = self._selector
        if selector is None:
            return
        for key, _ in selector.select(wait):
            fd = key.fd
            if fd == self._stdin_write and self._stdin_pump is not None:
                self._stdin_pump.pump()
                if self._stdin_pump.done:
                    self._unwatch(fd)
                    self._close(fd)
                    self._stdin_write = -1
            elif fd == self._request_fd and self._request is not None:
                self._request.pump()
                if self._request.done:
                    self._unwatch(fd)
            elif fd in self._outputs:
                pump = self._outputs[fd]
                pump.pump()
                if pump.over_budget and self._stop is None:
                    self._stop = _Stop.OUTPUT
                if pump.finished:
                    self._unwatch(fd)
            elif fd == self._attest_read and self._reply is not None:
                self._reply.pump()
                if self._reply.problem is not None and self._stop is None:
                    self._stop = _Stop.REPLY
                if self._reply.finished:
                    self._unwatch(fd)
            elif fd == self._process_fd:
                # The loop's next turn confirms the exit. Should it not, the
                # descriptor stays readable, so it is dropped and the exit
                # is polled for instead of spinning on it.
                self._unwatch(fd)

    def _unwatch(self, fd: int) -> None:
        if self._selector is not None and fd in self._watched:
            self._watched.discard(fd)
            self._selector.unregister(fd)

    def _leader_stopped(self) -> bool:
        """Whether the leader is stopped now, found without consuming the report.

        The leader is the process this one started: a task scope's launcher
        replaces itself with the child, so it is the child either way. A
        leader stopped and continued between two looks is not found, and
        needs not be: it runs again.
        """
        if self._exited or self._proc is None:
            return False
        try:
            seen = os.waitid(
                os.P_PID, self._proc.pid, os.WSTOPPED | os.WNOWAIT | os.WNOHANG
            )
        except ChildProcessError:
            return False
        return seen is not None and seen.si_code == os.CLD_STOPPED

    def _leader_exited(self) -> bool:
        """Whether the leader has exited, found without reaping it.

        The exited leader stays a zombie until the group has been killed,
        which keeps its process id, and so its group's id, from being
        given to another process in between.
        """
        if self._exited or self._proc is None:
            return True
        try:
            running = (
                os.waitid(
                    os.P_PID, self._proc.pid, os.WEXITED | os.WNOWAIT | os.WNOHANG
                )
                is None
            )
        except ChildProcessError:
            self._status_lost = True
            running = False
        if running:
            return False
        self._exited = True
        self._ended_at = time.monotonic()
        return True

    # Ending the run

    def end(self) -> None:
        """Kill the group, take what is left in the pipes, release everything.

        Runs on every path and raises no Exception: what goes wrong here is
        kept for outcome, so it never replaces the error, or the interrupt,
        that is already on its way out.
        """
        if self._proc is not None:
            self._signal_group(signal.SIGKILL)
            self._drain()
        self._close_descriptors()
        if self._proc is not None:
            deadline = time.monotonic() + _REAP_SECONDS
            self._reap(self._proc)
            self._await_the_group(self._proc.pid, deadline)
        if self._ended_at is None:
            self._ended_at = time.monotonic()
        self._remove_work_dir()
        if self._problems:
            # outcome raises these only when nothing ranks above them, and an
            # interrupt never reaches outcome, so they are always logged.
            logger.warning(
                "Bounded run of %s did not end cleanly: %s",
                self._subject,
                bounded("; ".join(self._problems), _LOG_TEXT_CHARS * 2),
            )

    def _signal_group(self, number: int) -> None:
        """Signal the child's whole group; a group that is gone is not an error."""
        if self._proc is None:
            return
        try:
            os.killpg(self._proc.pid, number)
        except (ProcessLookupError, PermissionError):
            pass
        except OSError as exc:
            self._problems.append(
                f"its process group could not be signalled "
                f"({exception_type_name(exc)}: {exception_text(exc)})"
            )

    def _drain(self) -> None:
        try:
            for pump in self._outputs.values():
                pump.drain()
            if self._reply is not None:
                self._reply.drain()
                self._reply.finish()
        except SandboxWorkerError as exc:
            self._problems.append(exception_text(exc))

    def _close_descriptors(self) -> None:
        if self._selector is not None:
            try:
                self._selector.close()
            except OSError:
                pass
        for fd in (
            self._process_fd,
            self._attest_read,
            self._attest_write,
            self._stdin_read,
            self._stdin_write,
        ):
            self._close(fd)
        self._process_fd = self._attest_read = self._attest_write = -1
        self._stdin_read = self._stdin_write = -1
        if self._proc is not None:
            for stream in (self._proc.stdin, self._proc.stdout, self._proc.stderr):
                if stream is not None:
                    try:
                        stream.close()
                    except OSError:
                        pass

    @staticmethod
    def _close(fd: int) -> None:
        if fd >= 0:
            try:
                os.close(fd)
            except OSError:
                pass

    def _reap(self, proc: "subprocess.Popen[bytes]") -> None:
        try:
            status = proc.wait(timeout=_REAP_SECONDS)
        except subprocess.TimeoutExpired:
            self._problems.append(
                f"its killed leader could not be reaped within {_REAP_SECONDS} seconds"
            )
            self._status_lost = True
            return
        except OSError as exc:
            self._problems.append(
                f"its leader could not be reaped "
                f"({exception_type_name(exc)}: {exception_text(exc)})"
            )
            self._status_lost = True
            return
        if not self._status_lost:
            self._exit_status = status

    def _await_the_group(self, group: int, deadline: float) -> None:
        """Return once nothing of the killed group is alive, or keep why it is not so."""
        pause = _GROUP_FIRST_PAUSE_SECONDS
        while True:
            try:
                os.killpg(group, 0)
            except ProcessLookupError:
                return
            except PermissionError:
                if _has_a_live_member(group):
                    self._problems.append(
                        "a process of its group runs as another user, so the kill "
                        "did not reach it"
                    )
                return
            except OSError as exc:
                self._problems.append(
                    f"its process group could not be looked at "
                    f"({exception_type_name(exc)}: {exception_text(exc)})"
                )
                return
            out_of_time = time.monotonic() >= deadline
            looks = out_of_time or pause >= _GROUP_LOOK_AFTER_PAUSE_SECONDS
            if looks and not _has_a_live_member(group):
                return
            if out_of_time:
                self._problems.append(
                    f"a process of its group was still alive {_REAP_SECONDS} seconds "
                    "after the kill"
                )
                return
            time.sleep(pause)
            pause = min(pause * 2, _POLL_SECONDS)

    def _remove_work_dir(self) -> None:
        """Remove the work directory, including a tree the child made unreadable."""
        work_dir = self._work_dir
        if work_dir is None:
            return
        self._work_dir = None
        try:
            _remove_tree(work_dir)
        except Exception as exc:
            self._problems.append(
                f"its work directory could not be removed "
                f"({exception_type_name(exc)}: {exception_text(exc)})"
            )

    # Saying what happened

    def outcome(self) -> ExecResult:
        """Return what the command produced, or raise the typed error it amounts to.

        The wall clock is the timed_out field with the output read by then, and
        it holds the level required when it ended the run before the handshake,
        since nothing had started. The output bound raises, and so does whatever
        kept the command from running or the parent from believing the run. The
        exit status is the program's own, the CPU and file bounds' signals
        included, and it is reported as a field.
        """
        proc, reply = self._proc, self._reply
        if proc is None or reply is None:
            raise SandboxWorkerError(
                "The bounded child was never started.",
                kind=SandboxWorkerError.Kind.INTERNAL,
            )
        status = self._exit_status
        if self._stop == _Stop.OUTPUT or (
            self._stop is None and any(p.over_budget for p in self._outputs.values())
        ):
            raise self._tripped(Bound.OUTPUT, self._output_cap_tripped(), "bytes")
        if self._stop == _Stop.CANCEL:
            raise SandboxWorkerError(
                f"The bounded run of {self._subject} was cancelled and its "
                "process group was killed.",
                kind=SandboxWorkerError.Kind.CANCELLED,
            )
        if self._stop == _Stop.STOPPED:
            raise SandboxWorkerError(
                f"The command of {self._subject} was stopped by a signal, so it "
                "could not end on its own; its process group was killed.",
                kind=SandboxWorkerError.Kind.DIED,
            )
        if reply.problem is not None:
            raise SandboxWorkerError(
                f"The bounded child's reply to {self._subject} was refused: "
                f"{reply.problem}. Its process group was killed.",
                kind=SandboxWorkerError.Kind.BAD_REPLY,
            )
        timed_out = (
            self._stop == _Stop.WALL
            or self._backstop_ended_it(status)
            or self._scope_ended_it(status)
        )
        if self._status_lost and not timed_out and not self._problems:
            self._problems.append(
                "another part of this process reaped it first, so its exit "
                "status is unknown (a host that ignores SIGCHLD does this)"
            )
        if self._problems:
            raise SandboxWorkerError(
                f"The bounded run of {self._subject} could not be verified: "
                + "; ".join(self._problems)
                + ".",
                kind=SandboxWorkerError.Kind.INTERNAL,
            )
        return self._command_result(self._attested_level(reply, timed_out), timed_out)

    def _output_cap_tripped(self) -> int:
        """The cap a command's output tripped: standard output's own, when it has one."""
        command = self._command
        if command is not None and command.stdout_cap is not None:
            for pump in self._outputs.values():
                if pump.name == _STDOUT and pump.over_budget:
                    return command.stdout_cap
        return self._bounds.output_bytes

    def _attested_level(self, reply: ReplyPump, timed_out: bool) -> IsolationLevel:
        """The level the handshake attests, once the frames say the command ran.

        A second frame means the command never ran, and a lone frame other
        than the handshake that the child stopped before it.
        """
        frames = reply.frames
        if not frames:
            if timed_out:
                return self._required
            launcher = self._launcher_failure(self._exit_status)
            if launcher is not None:
                raise launcher
            raise self._died(f"{exit_text(self._exit_status)} and wrote no reply")
        proc = self._proc
        reader = ReplyReader(
            self._subject,
            self._bounds,
            self._required,
            self._knobs.text_chars,
            -1 if proc is None else proc.pid,
        )
        if frames[0].get(protocol.FIELD_FRAME) != protocol.FRAME_HANDSHAKE:
            self._refuse_a_lone_frame(reader, frames[0])
        level = reader.handshake(frames[0])
        if len(frames) > 1:
            raise reader.failure(reader.status(frames[1]), frames[1])
        return level

    def _command_result(self, level: IsolationLevel, timed_out: bool) -> ExecResult:
        pumps = {pump.name: pump for pump in self._outputs.values()}
        ended = self._spawned_at if self._ended_at is None else self._ended_at
        return ExecResult(
            exit_code=None if timed_out else self._exit_status,
            stdout=pumps[_STDOUT].data(),
            stderr=pumps[_STDERR].data(),
            timed_out=timed_out,
            level=level,
            truncated=frozenset(p.name for p in pumps.values() if p.cut),
            duration_seconds=max(0.0, ended - self._spawned_at),
        )

    def _backstop_ended_it(self, status: Optional[int]) -> bool:
        """Whether the child's own wall-clock timer ended the leader.

        The timer is armed at the wall clock plus the grace and ends the
        leader with SIGALRM. A leader that dies of SIGALRM before its wall
        clock has passed raised the signal itself, and that is a failed
        child, never the wall bound.
        """
        if status != -signal.SIGALRM:
            return False
        wall = self._bounds.wall_seconds
        if wall == 0:
            return False
        ended = self._spawned_at if self._ended_at is None else self._ended_at
        return ended - self._spawned_at >= wall

    def _scope_ended_it(self, status: Optional[int]) -> bool:
        """Whether the task scope's runtime limit ended the leader.

        The scope stops a run whose wall clock has passed with SIGTERM, and
        with SIGKILL after the grace; the parent's own deadline normally
        comes first. A leader that dies of either before its wall clock
        has passed was not stopped by the scope.
        """
        if self._scope is None or self._stop is not None:
            return False
        wall = self._bounds.wall_seconds
        if wall == 0 or status not in (-signal.SIGTERM, -signal.SIGKILL):
            return False
        ended = self._spawned_at if self._ended_at is None else self._ended_at
        return ended - self._spawned_at >= wall

    def _tripped(
        self, bound: Bound, value: float, unit: str
    ) -> ResourceBoundExceededError:
        return self._bound_error(
            f"The bounded run of {self._subject} reached its {bound.value} "
            f"bound of {value} {unit}; its process group was killed.",
            bound,
            value,
        )

    def _bound_error(
        self, message: str, bound: Bound, value: float
    ) -> ResourceBoundExceededError:
        """A bound error carrying what the child wrote before the bound, bounded."""
        texts = {pump.name: pump.text() for pump in self._outputs.values()}
        return ResourceBoundExceededError(
            message,
            bound=bound,
            limit=value,
            stdout=texts.get(_STDOUT),
            stderr=texts.get(_STDERR),
            output_bytes=self._bounds.output_bytes,
        )

    def _with_partial_output(self, error: FairlibError) -> FairlibError:
        """The child's reported failure, a bound error given the partial output."""
        if type(error) is not ResourceBoundExceededError:
            return error
        return self._bound_error(str(error), error.bound, error.limit)

    def _refuse_a_lone_frame(
        self, reader: ReplyReader, frame: Mapping[str, object]
    ) -> NoReturn:
        """Raise what one frame with no handshake before it comes to.

        Two failures before the handshake are the host's answer, a refusal
        rather than a failed child, since only the child's own code had run:
        seal_failed at any level, written when the child could not mark its
        descriptors close-on-exec, which leaves no level available; and
        isolation_failed from a run that required the isolated level, written
        when a step of the confinement did not take. Every other status is a
        failed child, or the memory bound.
        """
        verdict = reader.status(frame)
        if verdict in (protocol.STATUS_OK, protocol.STATUS_RAISED):
            raise self._died("its result came with no handshake before it")
        if verdict == protocol.STATUS_SEAL_FAILED:
            raise reader.seal_refusal(frame)
        if (
            verdict == protocol.STATUS_ISOLATION_FAILED
            and self._required is IsolationLevel.ISOLATED
        ):
            # Only the child's own code has run: the isolated level is not
            # reachable here, whatever the probe said, which is a refusal
            # and not a failed child.
            raise reader.confinement_refusal(
                frame, self._available - {IsolationLevel.ISOLATED}
            )
        raise self._with_partial_output(reader.failure(verdict, frame))

    def _launcher_failure(
        self, status: Optional[int]
    ) -> Optional[SandboxUnavailableError]:
        """The refusal for a task scope that did not start; None for anything else.

        systemd-run replaces itself with the child once the scope exists, and
        the worker's own exits are 64 and above, so a scoped run that exits
        with the launcher's failure status and wrote no frame never reached a
        controlled child result: the launcher could not start the scope (the
        user's service manager went away after the probe) or the interpreter
        died before its handshake. Either way the task bound is not reached
        here, the same refusal the probe gives. The standard error is quoted
        whole up to the excerpt bound, its tail kept, so a launcher's line and
        an interpreter's traceback both stay readable.
        """
        if self._scope is None or status != _LAUNCHER_EXIT_FAILURE:
            return None
        pump = next(
            (item for item in self._outputs.values() if item.name == _STDERR), None
        )
        text = pump.text().strip() if pump is not None else ""
        quoted = text[-_STDERR_EXCERPT_CHARS:]
        return SandboxUnavailableError(
            f"The bounded run of {self._subject} has a task bound of "
            f"{self._bounds.max_tasks} (max_tasks, limits.compute.max_tasks), and "
            f"the scoped run exited {_LAUNCHER_EXIT_FAILURE} before its handshake: "
            f"{_TASK_LAUNCHER} could not start its scope, or the interpreter died "
            f"before it started. Its standard error ends: {quoted!r}. The run is "
            "refused rather than run without the bound.",
            required=self._required,
            available=frozenset(),
        )

    def _died(self, how: str) -> SandboxWorkerError:
        excerpt = ""
        for pump in self._outputs.values():
            if pump.name == _STDERR and pump.kept_bytes > 0:
                tail = pump.text()[-_STDERR_EXCERPT_CHARS:]
                excerpt = f" Its standard error ends: {tail!r}"
        return SandboxWorkerError(
            f"The bounded child running {self._subject} failed: {how}.{excerpt}",
            kind=SandboxWorkerError.Kind.DIED,
        )

    def _os_failure(self, what: str, exc: BaseException) -> SandboxWorkerError:
        return SandboxWorkerError(
            f"{what} for the bounded run of {self._subject}: "
            f"{exception_type_name(exc)}: {exception_text(exc)}",
            kind=SandboxWorkerError.Kind.START,
        )


def _refuse_a_nested_run(label: str, required: IsolationLevel) -> None:
    """Refuse a bounded run requested inside a bounded child.

    The running code is inside a bounded child when current_isolation() is
    not None; a child there would be a child of the child, outside the
    bounds and the events of the run that holds it.
    """
    level = current_isolation()
    if level is None:
        return
    raise SandboxUnavailableError(
        f"The bounded run of {bounded(label, _LOG_TEXT_CHARS)} was requested inside a "
        f"bounded child (confined at the {level.value} level), and a bounded child "
        "does not start another.",
        required=required,
        available=(),
    )


def _checked_command(
    argv: Sequence[str],
    cwd: Optional[str],
    stdin: Optional[bytes],
    confinement: ExecConfinement,
    label: str,
) -> _Command:
    """The command a run starts, or the refusal of arguments it could not start with."""
    if type(argv) not in (list, tuple) or not argv:
        raise ConfigurationError(
            f"The command of {label} must be a list of text that is not empty, not "
            f"a {type_name(argv)}."
        )
    if any(type(item) is not str or "\0" in item for item in argv) or not argv[0]:
        raise ConfigurationError(
            f"The command of {label} must hold text with no NUL byte, and a program "
            "name first."
        )
    if stdin is not None and type(stdin) is not bytes:
        raise ConfigurationError(
            f"The stdin of {label} must be bytes or None, not a {type_name(stdin)}."
        )
    if type(confinement) is not ExecConfinement:
        raise ConfigurationError(
            f"The confinement of {label} must be an ExecConfinement, not a "
            f"{type_name(confinement)}."
        )
    return _Command(
        tuple(argv), _real_directory(cwd, label), stdin, confinement.stdout_cap
    )


def _real_directory(cwd: Optional[str], label: str) -> Optional[str]:
    """The real path of a command's working directory; None for the work directory."""
    if cwd is None:
        return None
    if type(cwd) is not str or "\0" in cwd or not os.path.isabs(cwd):
        raise ConfigurationError(
            f"The working directory of {label} must be an absolute path holding no "
            f"NUL byte, not {bounded(repr(cwd), _LOG_TEXT_CHARS)}."
        )
    real = os.path.realpath(cwd)
    if not os.path.isdir(real):
        raise ConfigurationError(
            f"The working directory {cwd} of {label} is not a directory."
        )
    return real


class BoundedRunner:
    """Runs a command in a bounded child process and waits for it.

    This is the synchronous core LocalWorkspace is built on. One runner serves
    any number of runs, from any number of threads at once: a run keeps all of
    its state to itself.

    Args:
        worker_path: The script the child starts on. None means the sandbox
            launcher fairlib ships; anything else is for tests that need a
            child that misbehaves.
        isolation_probe: What this host offers the isolated level, asked
            once per runner, the first time the levels are needed. None
            means the confinement module's probe of this kernel; anything
            else is for tests that need a host other than the one they run
            on.
    """

    def __init__(
        self,
        worker_path: Optional[str] = None,
        *,
        isolation_probe: Optional[Callable[[], confinement.ConfinementSupport]] = None,
    ) -> None:
        if worker_path is not None and type(worker_path) is not str:
            raise ConfigurationError(
                f"worker_path must be a str or None, not a {type_name(worker_path)}."
            )
        if isolation_probe is not None and not callable(isolation_probe):
            raise ConfigurationError(
                "isolation_probe must be a callable or None, not a "
                f"{type_name(isolation_probe)}."
            )
        chosen = (
            os.path.join(os.path.dirname(__file__), _SANDBOX_LAUNCHER_FILE)
            if worker_path is None
            else worker_path
        )
        self._worker_path = os.path.abspath(chosen)
        self._isolation_probe = (
            confinement.probe_support if isolation_probe is None else isolation_probe
        )
        self._isolation_support: Optional[confinement.ConfinementSupport] = None
        self._probe_lock = threading.Lock()

    def available_levels(self) -> frozenset[IsolationLevel]:
        """The isolation levels a run can reach on this platform; empty for none."""
        if not _platform_supports_bounds():
            return frozenset()
        if self._support().verified:
            return frozenset({IsolationLevel.BOUNDED, IsolationLevel.ISOLATED})
        return frozenset({IsolationLevel.BOUNDED})

    def unavailable_reason(self) -> str:
        """Why a level is missing on this platform; empty when none is, or none is known."""
        if not _platform_supports_bounds():
            return _NO_BOUNDED_CHILD
        return self._support().reason

    def _support(self) -> confinement.ConfinementSupport:
        """The probe's answer for this runner, asked on first use and kept."""
        with self._probe_lock:
            if self._isolation_support is None:
                answer = self._isolation_probe()
                if type(answer) is not confinement.ConfinementSupport:
                    raise ConfigurationError(
                        "An isolation probe must answer a ConfinementSupport, "
                        f"not a {type_name(answer)}."
                    )
                self._isolation_support = answer
            return self._isolation_support

    def run_command(
        self,
        argv: Sequence[str],
        *,
        bounds: ComputeBounds,
        cwd: Optional[str],
        stdin: Optional[bytes],
        required: IsolationLevel,
        confinement: ExecConfinement,
        cancel: threading.Event,
        label: str,
    ) -> ExecResult:
        """Run a command in a bounded child that confines itself and becomes it.

        The call blocks until the command's leader has exited or the run was
        stopped, and the whole process group is dead. Nothing of fairlib
        is imported in the child unless the command does so itself. Below the
        isolated level the confinement makes no rule. A bound the host cannot hold
        and a level it cannot reach are refused.

        Args:
            argv: The command, its first item a bare program name or a path.
            bounds: The effective bounds, already clamped to the settings.
            cwd: The directory it runs in, or None for the work directory.
            stdin: What it reads on standard input; None is an immediate end of file.
            required: The isolation level the caller needs.
            confinement: What it may reach at the isolated level.
            cancel: Set it to stop the run: the group is killed and the call raises.
            label: The name of the run in every text it produces.

        Raises:
            SandboxUnavailableError: The run is requested inside a bounded child,
                or a level or a task bound is not reachable here. Nothing runs.
            ConfigurationError: An argument is not of its type, cwd is not a
                directory or, at the isolated level, is not granted, or the
                confinement's paths or programs are refused.
            ResourceBoundExceededError: The output bound stopped the run.
            SandboxWorkerError: A cancel, a command that could not start, or a
                child that died or broke the protocol.
        """
        if type(label) is not str or not label:
            raise ConfigurationError(
                f"label must be text that is not empty, not a {type_name(label)}."
            )
        # First, before any platform or level check: a bounded child does not
        # start another, so the refusal reads the same on every host.
        _refuse_a_nested_run(label, required)
        self._require(required)
        command = _checked_command(argv, cwd, stdin, confinement, label)
        if type(bounds) is not ComputeBounds:
            raise ConfigurationError(
                f"bounds must be a ComputeBounds, not a {type_name(bounds)}."
            )
        scope = self._scope_for(label, bounds, required)
        if cancel.is_set():
            raise SandboxWorkerError(
                f"The bounded run of {bounded(label, _LOG_TEXT_CHARS)} was cancelled "
                "before it started; no process was started.",
                kind=SandboxWorkerError.Kind.CANCELLED,
            )
        origins = _NO_ORIGINS
        grants = _NO_GRANTS
        programs: Optional[_Programs] = None
        if required is IsolationLevel.ISOLATED:
            origins, grants, programs = self._command_rules(label, confinement, scope)
            if command.cwd is not None and (
                _within_any(
                    command.cwd,
                    (
                        *grants[protocol.FIELD_READ_DIRS],
                        *grants[protocol.FIELD_WRITE_DIRS],
                    ),
                )
                is None
            ):
                raise ConfigurationError(
                    f"The working directory {command.cwd} of {label} is not granted "
                    "by its confinement, so a child at the isolated level cannot run "
                    "there."
                )
        if not os.path.isfile(self._worker_path):
            raise SandboxWorkerError(
                f"The bounded child's script is not a file: {self._worker_path}",
                kind=SandboxWorkerError.Kind.INTERNAL,
            )
        run = _Run(
            self._worker_path,
            label,
            bounds,
            required,
            origins,
            grants,
            self.available_levels(),
            _Knobs.read(),
            cancel,
            scope,
            programs,
            command,
        )
        try:
            run.execute()
        finally:
            run.end()
        return run.outcome()

    def _command_rules(
        self, subject: str, value: ExecConfinement, scope: Optional[_TaskScope]
    ) -> tuple[
        Mapping[str, tuple[str, ...]],
        Mapping[str, tuple[str, ...]],
        Optional[_Programs],
    ]:
        """The origin rules, path grants and resolved programs of an isolated command.

        The paths are the real paths the confinement's caller walked and are sent as
        they came, so a link put on one since is the child's no-follow open's to refuse.
        A named module crosses by name and is resolved here, each path taken from its
        walk, the one the child's rule opens. The refusals are raised before any process
        starts: a declared program that does not resolve, a grant an isolated child is
        never given, a write grant over what a child starts from or a declared program's
        lookup reads, and a write grant over the temp directory. Two pre-spawn refusals
        are raised elsewhere: a work directory on a noexec mount, as _Run makes it, and
        a worker script that is not a file, in run_command.
        """
        declared = _rules_of(value.paths.read, value.paths.write, subject)
        programs = (
            resolve_executables(list(value.programs), subject)
            if value.programs
            else None
        )
        grants: Mapping[str, tuple[str, ...]] = declared
        if programs is not None and programs.files:
            grants = {
                **grants,
                protocol.FIELD_READ_DIRS: (
                    *grants[protocol.FIELD_READ_DIRS],
                    *programs.library_dirs,
                ),
                protocol.FIELD_READ_FILES: (
                    *grants[protocol.FIELD_READ_FILES],
                    *programs.files,
                ),
            }
        # The never-granted refusal comes before the write checks below: a
        # path both refuse (the base prefix, the fairlib configuration) is
        # refused by it on every host.
        _refuse_over_wide_grants(subject, declared)
        write_grants = (
            *grants[protocol.FIELD_WRITE_DIRS],
            *grants[protocol.FIELD_WRITE_FILES],
        )
        if write_grants:
            reason = _dependency_refusal(
                (
                    *_startup_dependencies(
                        self._worker_path, confinement.InterpreterLayout.current()
                    ),
                    *(
                        (_Dependency("the task scope launcher", scope.launcher),)
                        if scope is not None
                        else ()
                    ),
                    *(programs.dependencies if programs is not None else ()),
                ),
                write_grants,
            )
            if reason is not None:
                raise _write_refusal(subject, reason)
            refusal = _temp_directory_refusal(subject, write_grants)
            if refusal is not None:
                raise refusal
        origins = _reached_origins(origin_rules(value.code_modules, subject), subject)
        if value.code_modules and os.path.isfile(_LOADER_CACHE):
            origins[protocol.FIELD_READ_FILES] += (_LOADER_CACHE,)
        return origins, grants, programs

    @staticmethod
    def _scope_for(
        label: str,
        bounds: ComputeBounds,
        required: IsolationLevel,
    ) -> Optional[_TaskScope]:
        """The task scope a run with a task bound starts in; refused when there is none."""
        if bounds.max_tasks == 0:
            return None
        found = _task_scope()
        if isinstance(found, str):
            subject = bounded(label, _LOG_TEXT_CHARS)
            raise SandboxUnavailableError(
                f"The bounded run of {subject} has a task bound of "
                f"{bounds.max_tasks} (max_tasks, limits.compute.max_tasks), which a "
                "user systemd scope enforces, and no scope can be started here: "
                f"{found}. No level reaches the bound on this host, so the run is "
                "refused rather than run without it.",
                required=required,
                available=frozenset(),
            )
        return found

    def _require(self, required: IsolationLevel) -> None:
        """Refuse a level this platform or this runner does not reach."""
        if type(required) is not IsolationLevel:
            raise ConfigurationError(
                f"required must be an IsolationLevel, not a {type_name(required)}."
            )
        available = self.available_levels()
        if any(isolation_satisfies(level, required) for level in available):
            return
        if not available:
            raise SandboxUnavailableError(
                _NO_BOUNDED_CHILD,
                required=required,
                available=available,
            )
        why = self.unavailable_reason()
        raise SandboxUnavailableError(
            f"A bounded child here reaches {IsolationLevel.BOUNDED.value} and not "
            f"{required.value}: {why}",
            required=required,
            available=available,
        )
