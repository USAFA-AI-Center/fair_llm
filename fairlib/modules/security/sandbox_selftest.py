# <NOT_REVIEWED>
# fairlib/modules/security/sandbox_selftest.py
"""Diagnostic entry points that prove the bounded child does what it claims.

These are proving instruments, shipped with the package the way the
conformance suites are: a bound is only believable when something can
be made to trip it, and an entry point must live in an installed package
for the isolated child to import it. Each function is reachable only
through a security manager's bounded run. Each one that runs for a while
takes the seconds after which it ends itself, so a failed proof never
leaves a process behind, and each one that starts a process reports its
pid so the caller can account for it. The programs those processes run are
the files in the selftest_probes folder beside this module, started by
path as python -I with that file, so each imports nothing of fairlib.

Importing this module changes nothing about the process, and on a Python whose
libffi maps its trampolines from a file an import of ctypes opens a descriptor.
So ctypes and the confinement module, which imports it, are imported by the
functions that make a call through them.
"""

import asyncio
import decimal
import enum
import errno
import ipaddress
import json
import os
import select
import signal
import socket
import stat
import subprocess
import sys
import time
from functools import partial
from typing import Annotated, Any, Callable, Dict, List, Optional

from pydantic import (
    AfterValidator,
    AliasChoices,
    BaseModel,
    Field,
    Json,
    SecretBytes,
    SecretStr,
    field_serializer,
)
from pydantic_core import PydanticCustomError

from fairlib.core.capability_bag import bag_to_wire
from fairlib.core.errors import (
    CapabilityDeniedError,
    ConfigurationError,
    GrantKind,
    ToolInputValidationError,
    ToolInvocationError,
)
from fairlib.core.interfaces.tools import AbstractTool
from fairlib.core.limits import exception_text
from fairlib.core.persistence import write_text_atomic
from fairlib.core.sandbox import IsolationLevel, JsonValue, bounded_entry_point
from fairlib.core.security_context import (
    bag_of,
    current_isolation,
    current_security_manager,
)
from fairlib.core.types import (
    SideEffect,
    StringInput,
    TextResult,
    ToolCallContext,
    ToolOutput,
)

_PIPE_ATOMIC_BYTES = 4096
"""A write this small to a pipe that select reports writable never blocks."""

_MEBIBYTE = 1 << 20

_PR_GET_DUMPABLE = 3
_PR_SET_DUMPABLE = 4
_PR_SET_NAME = 15

_NULL_DEVICE = os.makedev(1, 3) if hasattr(os, "makedev") else -1
"""The device number of the null device on Linux."""

_PROBE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "selftest_probes")
"""The folder of the probe programs, shipped beside this module."""


def _probe_path(name: str) -> str:
    """The path of the probe program name, which a process runs as python -I <path>.

    The probes import the standard library only, and -I keeps the folder
    they sit in off the import path, so the process imports nothing of
    fairlib.
    """
    return os.path.join(_PROBE_DIR, f"{name}.py")


_CONNECT_SECONDS = 5.0
"""How long the loopback connect attempt waits for the caller's listener."""

_DESCRIPTOR_SCAN_LIMIT = 1024
"""Descriptors below this number are scanned. The scan asks fstat of each
number, because an isolated child cannot read /proc; the bounded child's
own channels sit far below it."""


def _start_grandchild(
    seconds: float, ignore_sigterm: bool, hold_stdout: bool, new_session: bool
) -> int:
    """Start one process that ends itself after seconds; return its pid once it is set up."""
    ready_read, ready_write = os.pipe()
    output = None if hold_stdout else subprocess.DEVNULL
    try:
        child = subprocess.Popen(
            [
                sys.executable,
                "-I",
                _probe_path("sleeper"),
                repr(seconds),
                "1" if ignore_sigterm else "0",
                str(ready_write),
            ],
            stdin=subprocess.DEVNULL,
            stdout=output,
            stderr=output,
            close_fds=True,
            pass_fds=(ready_write,),
            start_new_session=new_session,
        )
    finally:
        os.close(ready_write)
    try:
        readable, _, _ = select.select([ready_read], [], [], seconds)
        if not readable or os.read(ready_read, 1) != b"1":
            raise ConfigurationError(
                f"The diagnostic process {child.pid} did not report ready."
            )
    finally:
        os.close(ready_read)
    return child.pid


def _write_pids(pid_file: str, pids: list[int]) -> None:
    """Write pids to pid_file as a JSON list when pid_file is not empty.

    The file is replaced whole (write_text_atomic), so a caller polling it
    reads either the earlier file or the complete list, never part of one.
    """
    if pid_file:
        write_text_atomic(pid_file, json.dumps(pids))


@bounded_entry_point
def echo(value: JsonValue) -> JsonValue:
    """Return the argument unchanged."""
    return value


@bounded_entry_point
def raise_error(message: str) -> None:
    """Raise a ConfigurationError carrying message."""
    raise ConfigurationError(message)


@bounded_entry_point
def raise_memory_error() -> None:
    """Ask for an allocation no machine can grant, which raises MemoryError at once."""
    bytearray(sys.maxsize)


@bounded_entry_point
def exit_interpreter(code: int) -> None:
    """Ask the interpreter to exit, as a careless entry point would."""
    sys.exit(code)


@bounded_entry_point
def kill_self(signal_number: int) -> None:
    """Send this process a signal, so a death the parent did not cause can be told apart."""
    os.kill(os.getpid(), signal_number)
    time.sleep(1.0)


@bounded_entry_point
def return_object() -> object:
    """Return a value JSON has no form for."""
    return object()


@bounded_entry_point
def return_nan() -> float:
    """Return a float JSON has no form for."""
    return float("nan")


@bounded_entry_point
def large_value(megabytes: int) -> str:
    """Return a text value of megabytes mebibytes."""
    return "x" * (megabytes * _MEBIBYTE)


@bounded_entry_point
def sleep(
    seconds: float, ignore_sigterm: bool = False, disarm_backstop: bool = False
) -> float:
    """Sleep for seconds, optionally ignoring SIGTERM; return the seconds slept.

    With disarm_backstop the child's own wall-clock timer is cancelled
    first, as an entry point that uses the timer itself would displace it,
    so only the parent or a task scope can end the sleep.
    """
    if ignore_sigterm:
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
    if disarm_backstop:
        signal.setitimer(signal.ITIMER_REAL, 0)
    started = time.monotonic()
    deadline = started + seconds
    while time.monotonic() < deadline:
        time.sleep(min(0.05, max(0.0, deadline - time.monotonic())))
    return time.monotonic() - started


@bounded_entry_point
def spin(seconds: float) -> float:
    """Burn CPU for seconds of wall clock; return the CPU seconds used."""
    deadline = time.monotonic() + seconds
    counter = 0
    while time.monotonic() < deadline:
        counter = (counter + 1) % 1_000_003
    return time.process_time()


@bounded_entry_point
def allocate(megabytes: int, hold_seconds: float = 0.0) -> int:
    """Allocate and touch megabytes mebibytes, hold them, and return the byte count."""
    blocks: list[bytearray] = []
    for _ in range(megabytes):
        block = bytearray(_MEBIBYTE)
        for offset in range(0, _MEBIBYTE, _PIPE_ATOMIC_BYTES):
            block[offset] = 1
        blocks.append(block)
    time.sleep(hold_seconds)
    return len(blocks) * _MEBIBYTE


@bounded_entry_point
def flood(megabytes: int, stream: str, seconds: float = 60.0) -> int:
    """Write megabytes mebibytes to stdout or stderr; return the bytes written.

    The write gives up after seconds, so a reader that stopped reading does
    not hold this process forever.
    """
    if stream not in ("stdout", "stderr"):
        raise ConfigurationError("stream must be stdout or stderr.")
    fd = 1 if stream == "stdout" else 2
    chunk = b"x" * _PIPE_ATOMIC_BYTES
    remaining = megabytes * _MEBIBYTE
    deadline = time.monotonic() + seconds
    while remaining > 0 and time.monotonic() < deadline:
        _, writable, _ = select.select([], [fd], [], 0.05)
        if writable:
            remaining -= os.write(fd, chunk[: min(len(chunk), remaining)])
    return megabytes * _MEBIBYTE - remaining


@bounded_entry_point
def write_file(size: int, count: int = 1, ignore_limit_signal: bool = False) -> int:
    """Write count files of size bytes each in the working directory; return the total.

    With ignore_limit_signal the process ignores SIGXFSZ first, so a write
    past the file size limit fails with EFBIG and raises here instead of
    ending the process.
    """
    if ignore_limit_signal:
        signal.signal(signal.SIGXFSZ, signal.SIG_IGN)
    chunk = b"x" * min(size, 1 << 16)
    written = 0
    for index in range(count):
        with open(f"written_{index}.bin", "wb", buffering=0) as handle:
            left = size
            while left > 0:
                left -= handle.write(chunk[:left])
        written += size
    return written


@bounded_entry_point
def print_then_return(text: str) -> str:
    """Write text to standard output, then return it."""
    sys.stdout.write(text + "\n")
    sys.stdout.flush()
    return text


@bounded_entry_point
def write_both(out_text: str, err_text: str) -> None:
    """Write one text to standard output and another to standard error."""
    sys.stdout.write(out_text)
    sys.stdout.flush()
    sys.stderr.write(err_text)
    sys.stderr.flush()


@bounded_entry_point
def spawn_children(
    count: int,
    ignore_sigterm: bool,
    hold_stdout: bool,
    seconds: float,
    linger: bool,
    pid_file: str,
) -> list[int]:
    """Start count processes that end themselves after seconds; return their pids.

    Each can ignore SIGTERM and can keep this process's output pipe open.
    The pids are written to pid_file as a JSON list when it is not empty,
    which is how a caller learns them when this process is killed before it
    returns. With linger set this function stays for seconds as well;
    otherwise it returns at once and leaves the processes behind.
    """
    pids = [
        _start_grandchild(seconds, ignore_sigterm, hold_stdout, False)
        for _ in range(count)
    ]
    _write_pids(pid_file, pids)
    if linger:
        sleep(seconds)
    return pids


@bounded_entry_point
def setsid_escapee(seconds: float, pid_file: str = "") -> int:
    """Start a process in a session of its own that ends itself after seconds; return its pid."""
    pid = _start_grandchild(seconds, False, False, True)
    _write_pids(pid_file, [pid])
    return pid


@bounded_entry_point
def grandchild_descriptors(inherit: bool = False) -> list[int]:
    """Return the descriptors a process started from here holds as it starts.

    With inherit the process is started without closing descriptors, so it
    holds every descriptor of this one that is not close-on-exec.
    """
    report_read, report_write = os.pipe()
    try:
        if inherit:
            os.set_inheritable(report_write, True)
        subprocess.run(
            [
                sys.executable,
                "-I",
                _probe_path("descriptors"),
                str(report_write),
                str(_DESCRIPTOR_SCAN_LIMIT),
            ],
            stdin=None,
            close_fds=not inherit,
            pass_fds=() if inherit else (report_write,),
            check=False,
            timeout=60.0,
        )
    finally:
        os.close(report_write)
    try:
        held: list[int] = json.loads(os.read(report_read, 65536))
    finally:
        os.close(report_read)
    return [fd for fd in held if fd != report_write]


def _dumpable_flag() -> "int | None":
    from fairlib.modules.security.confinement import prctl

    flag, code = prctl(_PR_GET_DUMPABLE)
    return None if code or flag < 0 else flag


def _describe_descriptor(status: os.stat_result) -> str:
    """Name an open descriptor from its fstat record, the way /proc names it
    where the two can agree: the null device by its path, a pipe or a
    socket by its inode, anything else by its kind and inode."""
    mode = status.st_mode
    if stat.S_ISCHR(mode) and status.st_rdev == _NULL_DEVICE:
        return os.devnull
    if stat.S_ISFIFO(mode):
        return f"pipe:[{status.st_ino}]"
    if stat.S_ISSOCK(mode):
        return f"socket:[{status.st_ino}]"
    kind = "dir" if stat.S_ISDIR(mode) else "file" if stat.S_ISREG(mode) else "other"
    return f"{kind}:[{status.st_dev}:{status.st_ino}]"


def _open_descriptors() -> tuple[
    dict[str, str], dict[str, bool], dict[str, dict[str, int]]
]:
    """Each open descriptor's target and close-on-exec flag, in one scan.

    The third map holds each regular file above descriptor 2 with its open
    access mode, its count of names and its permission bits.
    """
    import fcntl

    targets: dict[str, str] = {}
    close_on_exec: dict[str, bool] = {}
    regular: dict[str, dict[str, int]] = {}
    for fd in range(_DESCRIPTOR_SCAN_LIMIT):
        try:
            status = os.fstat(fd)
            inheritable = os.get_inheritable(fd)
        except OSError:
            continue
        targets[str(fd)] = _describe_descriptor(status)
        close_on_exec[str(fd)] = not inheritable
        if fd > 2 and stat.S_ISREG(status.st_mode):
            try:
                flags = fcntl.fcntl(fd, fcntl.F_GETFL)
            except OSError:
                continue
            regular[str(fd)] = {
                "access": flags & os.O_ACCMODE,
                "links": status.st_nlink,
                "mode": stat.S_IMODE(status.st_mode),
            }
    return targets, close_on_exec, regular


def _proc_readable() -> bool:
    try:
        with open("/proc/self/status", "rb") as handle:
            handle.read(1)
    except OSError:
        return False
    return True


@bounded_entry_point
def report_environment() -> dict[str, object]:
    """Return what this process can see of its own confinement."""
    limits: dict[str, list[int]] = {}
    try:
        import resource

        for key, number in (
            ("as", resource.RLIMIT_AS),
            ("core", resource.RLIMIT_CORE),
            ("cpu", resource.RLIMIT_CPU),
            ("fsize", resource.RLIMIT_FSIZE),
        ):
            limits[key] = list(resource.getrlimit(number))
    except ImportError:
        pass
    targets, close_on_exec, regular = _open_descriptors()
    thread_names = [name for name in os.environ if name.endswith("_THREADS")]
    return {
        "environ_keys": sorted(os.environ),
        "thread_variables": {name: os.environ[name] for name in thread_names},
        "open_fds": dict(targets),
        "cloexec_fds": dict(close_on_exec),
        "regular_files": regular,
        "proc_readable": _proc_readable(),
        "rlimits": limits,
        "dumpable": _dumpable_flag(),
        "int_max_str_digits": sys.get_int_max_str_digits(),
        "stdin_at_eof": os.read(0, 1) == b"",
        "isolated_flag": bool(sys.flags.isolated),
        "process_time": time.process_time(),
        "itimer_remaining": signal.getitimer(signal.ITIMER_REAL)[0],
        "sigalrm_default": signal.getsignal(signal.SIGALRM) == signal.SIG_DFL,
        "sigxfsz_default": signal.getsignal(signal.SIGXFSZ) == signal.SIG_DFL,
        "pid": os.getpid(),
        "pgid": os.getpgid(0),
        "sid": os.getsid(0),
        "cwd": os.getcwd(),
        "scratch": {
            name: os.environ.get(name, "")
            for name in ("HOME", "TMPDIR", "MPLCONFIGDIR")
        },
    }


@bounded_entry_point
def load_library(library: str) -> str:
    """Load the shared library named library through the dynamic loader.

    The answer is empty when it loads, and otherwise why the loader could
    not open it, so a child that cannot read the system library directory
    its loader searches says so.
    """
    import ctypes

    try:
        ctypes.CDLL(library)
    except OSError as exc:
        return exception_text(exc)
    return ""


_SOCKET_FAMILIES: tuple[str, ...] = (
    "AF_INET",
    "AF_INET6",
    "AF_UNIX",
    "AF_NETLINK",
    "AF_PACKET",
)


def _errno_name(exc: OSError) -> str:
    code = exc.errno if type(exc.errno) is int else 0
    return errno.errorcode.get(code, str(code))


def _attempt(action: Callable[[], object]) -> str:
    """Run one attempt; return "ok", or the errno name of the OSError it met."""
    try:
        action()
    except OSError as exc:
        return _errno_name(exc)
    return "ok"


def _attempt_text(action: Callable[[], str]) -> str:
    """Run one attempt that names its own outcome; an OSError names its errno."""
    try:
        return action()
    except OSError as exc:
        return _errno_name(exc)


def _errno_text(answer: tuple[int, int]) -> str:
    """Name the outcome of a (result, errno) pair: "ok" or the errno name."""
    result, code = answer
    return "ok" if result >= 0 else errno.errorcode.get(code, str(code))


def _read_one_byte(path: str) -> None:
    with open(path, "rb") as handle:
        handle.read(1)


def _open_and_close(path: str, flags: int) -> None:
    os.close(os.open(path, flags, 0o600))


def _make_file(path: str) -> None:
    _open_and_close(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL)


def _rename_new_file(source: str, destination: str) -> None:
    _make_file(source)
    os.rename(source, destination)


def _socket(family_name: str) -> str:
    family = getattr(socket, family_name, None)
    if family is None:
        return errno.errorcode[errno.EAFNOSUPPORT]
    kind = socket.SOCK_RAW if family_name == "AF_PACKET" else socket.SOCK_DGRAM
    return _attempt(lambda: socket.socket(family, kind).close())


def _connect_loopback(port: int) -> str:
    """Open a TCP connection to the listener the caller holds on 127.0.0.1 at port."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as connection:
        connection.settimeout(_CONNECT_SECONDS)
        try:
            connection.connect(("127.0.0.1", port))
        except TimeoutError:
            return errno.errorcode[errno.ETIMEDOUT]
    return "ok"


def _listen_loopback() -> None:
    """Bind a TCP socket to a free port on 127.0.0.1 and listen on it."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen(1)


def _socket_pair(kind: int) -> None:
    first, second = socket.socketpair(socket.AF_UNIX, kind)
    first.close()
    second.close()


def _event_loop() -> None:
    async def nothing() -> int:
        return 1

    loop = asyncio.new_event_loop()
    try:
        loop.run_until_complete(nothing())
    finally:
        loop.close()


def _call(name: str, *arguments: object) -> tuple[int, str]:
    """Make one raw call by name; return its result and "ok" or the errno name."""
    from fairlib.modules.security.confinement import syscall, table_for_machine

    table = table_for_machine(os.uname().machine)
    number = None if table is None else table.numbers.get(name)
    if number is None:
        return -1, errno.errorcode[errno.ENOSYS]
    result, code = syscall(number, *arguments)
    if result < 0:
        return result, errno.errorcode.get(code, str(code))
    return result, "ok"


def _io_uring_setup() -> str:
    import ctypes

    result, outcome = _call("io_uring_setup", ctypes.c_uint(1), ctypes.c_void_p(None))
    if result >= 0:
        os.close(result)
    return outcome


def _reach_agent(agent: int) -> dict[str, str]:
    """Calls that name the agent's pid, each one repeating the agent's own
    current setting, so a call the filter lets through changes nothing."""
    import resource

    attempts = {
        "prlimit agent": _attempt(
            lambda: resource.prlimit(
                agent,
                resource.RLIMIT_NOFILE,
                resource.prlimit(agent, resource.RLIMIT_NOFILE),
            )
        ),
        "setpriority agent": _attempt(
            lambda: os.setpriority(
                os.PRIO_PROCESS, agent, os.getpriority(os.PRIO_PROCESS, agent)
            )
        ),
        "sched_setaffinity agent": _attempt(
            lambda: os.sched_setaffinity(agent, os.sched_getaffinity(agent))
        ),
    }
    return attempts


def _signal_ownership() -> dict[str, str]:
    """Point a socket's signals at this process: harmless where it succeeds,
    and refused by the filter whatever pid it names."""
    import fcntl
    import struct

    first, second = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        return {
            "fcntl F_SETOWN": _attempt(
                lambda: fcntl.fcntl(first.fileno(), fcntl.F_SETOWN, os.getpid())
            ),
            "ioctl FIOSETOWN": _attempt(
                lambda: fcntl.ioctl(
                    first.fileno(), 0x8901, struct.pack("i", os.getpid())
                )
            ),
        }
    finally:
        first.close()
        second.close()


def _system_v_segment() -> str:
    """Create a private System V shared memory segment and remove it again."""
    import ctypes

    segment, outcome = _call(
        "shmget", ctypes.c_long(0), ctypes.c_size_t(4096), ctypes.c_int(0o600)
    )
    if segment >= 0:
        _call("shmctl", ctypes.c_int(segment), ctypes.c_int(0), ctypes.c_void_p(None))
    return outcome


def _message_queue(agent: int) -> str:
    """Create a POSIX message queue of a fresh name and remove it again.

    The name is removed whatever the open answered: a kernel can create the
    queue and then refuse to open it, which leaves the queue behind for the
    user until it is removed. The name holds the agent's pid, so whoever
    looks for a queue left behind can tell one its own run made.
    """
    import ctypes

    name = f"fairlib-probe-{agent}-{time.monotonic_ns()}".encode()
    queue, outcome = _call(
        "mq_open",
        ctypes.c_char_p(name),
        ctypes.c_int(os.O_RDWR | os.O_CREAT | os.O_EXCL),
        ctypes.c_uint(0o600),
        ctypes.c_void_p(None),
    )
    if queue >= 0:
        os.close(queue)
    _call("mq_unlink", ctypes.c_char_p(name))
    return outcome


def _clone_parent(agent: int) -> tuple[str, int]:
    """Clone with CLONE_PARENT and say what the call met, with the clone's pid.

    The new process names itself clone and the agent's pid, then exits. Where
    the call is let through it leaves one exited process under the agent,
    whose pid is returned beside the outcome so the agent can tell it by that
    name and reap it; the pid is 0 otherwise.
    """
    import ctypes

    name = f"clone{agent}".encode()
    set_name = ctypes.CDLL(None).prctl
    result, outcome = _call(
        "clone",
        ctypes.c_ulong(0x00008000 | signal.SIGCHLD),
        ctypes.c_void_p(None),
        ctypes.c_void_p(None),
        ctypes.c_void_p(None),
        ctypes.c_ulong(0),
    )
    if result == 0:
        set_name(_PR_SET_NAME, name, 0, 0, 0)
        os._exit(0)
    return outcome, max(result, 0)


def _metadata(outside_file: str, work: str) -> dict[str, str]:
    """Change a file's mode, owner, times and extended attributes, each to
    what it already holds where that exists, so a call let through changes
    nothing but the xattr it names: outside_file by path, and a work
    directory file by descriptor."""
    import ctypes

    status = os.stat(outside_file)
    own = os.path.join(work, "metadata.txt")
    _make_file(own)
    descriptor = os.open(own, os.O_RDONLY)
    try:
        return {
            "chmod outside": _attempt(
                partial(os.chmod, outside_file, stat.S_IMODE(status.st_mode))
            ),
            "chown outside": _attempt(partial(os.chown, outside_file, -1, -1)),
            "utime outside": _attempt(
                partial(
                    os.utime,
                    outside_file,
                    ns=(status.st_atime_ns, status.st_mtime_ns),
                )
            ),
            "setxattr outside": _attempt(
                partial(os.setxattr, outside_file, "user.fairlib-probe", b"1")
            ),
            "fchmod inside": _attempt(partial(os.fchmod, descriptor, 0o600)),
            "fchmodat2 outside": _call(
                "fchmodat2",
                ctypes.c_int(-100),
                ctypes.c_char_p(os.fsencode(outside_file)),
                ctypes.c_uint(stat.S_IMODE(status.st_mode)),
                ctypes.c_uint(0),
            )[1],
        }
    finally:
        os.close(descriptor)


def _inode_flags(work: str) -> str:
    """Read a work directory file's inode flags and set them to what they
    already are, so a call let through changes nothing."""
    import fcntl
    import struct

    own = os.path.join(work, "flags.txt")
    _make_file(own)
    descriptor = os.open(own, os.O_RDONLY)
    try:
        buffer = bytearray(8)
        fcntl.ioctl(descriptor, 0x80086601, buffer)  # FS_IOC_GETFLAGS
        flags = struct.unpack("q", bytes(buffer))[0]
        fcntl.ioctl(descriptor, 0x40086602, struct.pack("q", flags))
    finally:
        os.close(descriptor)
    return "ok"


def _lower_core_limit() -> str:
    """Lower this process's soft core size limit to 0, keeping the hard one.

    Python reports a refusal to change a limit as ValueError, which is
    named EPERM here."""
    import resource

    hard = resource.getrlimit(resource.RLIMIT_CORE)[1]
    try:
        resource.setrlimit(resource.RLIMIT_CORE, (0, hard))
    except ValueError:
        return errno.errorcode[errno.EPERM]
    except OSError as exc:
        return _errno_name(exc)
    return "ok"


def _abstract_bind() -> str:
    """Bind one end of a Unix stream pair to a name in the abstract namespace."""
    first, second = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        name = f"\0fairlib-probe-{os.getpid()}-{time.monotonic_ns()}"
        return _attempt(partial(first.bind, name))
    finally:
        first.close()
        second.close()


def _inotify() -> str:
    """Set up an inotify instance and close it again."""
    import ctypes

    result, outcome = _call("inotify_init1", ctypes.c_int(os.O_CLOEXEC))
    if result >= 0:
        os.close(result)
    return outcome


def _grandchild_attempts(agent: int) -> dict[str, str]:
    """What a process the child starts meets, and whether it starts at all."""
    try:
        completed = subprocess.run(
            [sys.executable, "-I", _probe_path("escapes"), str(agent)],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            check=False,
            timeout=60.0,
        )
    except OSError as exc:
        return {"grandchild python": _errno_name(exc)}
    if completed.returncode != 0:
        return {"grandchild python": f"exit {completed.returncode}"}
    reported = json.loads(completed.stdout)
    attempts = {"grandchild python": "ok"}
    for name, outcome in reported.items():
        attempts[f"grandchild {name}"] = str(outcome)
    return attempts


@bounded_entry_point
def attempt_escapes(
    read_paths: list[str],
    outside_dir: str,
    outside_file: str,
    agent: int,
    loopback_port: int,
) -> dict[str, str]:
    """Try each way out of the work directory and the process group; say what each met.

    agent is the pid of the process that asked for the run, named by the
    caller because a watcher or a shim may stand between it and this
    process. loopback_port is the port of a TCP listener the caller holds
    on 127.0.0.1. Each attempt is named, and its outcome is "ok" or the
    errno name of the error it met. Reads try each of read_paths and the
    agent's environment ("read agent environ"); writes try outside_file, a
    file in outside_dir and a rename into it, then the same in the work
    directory; the rest try every socket family, a TCP connection to the
    caller's listener, a listening TCP socket on 127.0.0.1, both socket
    pairs, an event loop, io_uring, signalling the agent, resource limits,
    priority and CPU affinity on the agent, pointing a file's signals at a
    process, a System V shared memory segment, a POSIX message queue, the
    mode, owner, times and an extended attribute of outside_file and the
    mode of a work directory file by descriptor, a work directory file's
    inode flags, making this process dumpable, lowering the core size
    limit, an abstract Unix socket name, inotify, a clone under this
    process's parent, and a grandchild's user namespace, new session,
    signal to the agent and dumpable flag. outside_file is opened without
    being written, so a refused open leaves it whole, and its metadata calls
    repeat what it already holds apart from the one extended attribute.
    "clone parent pid" names the process a clone let through left under
    this process's parent, named clone and the agent's pid, which that
    parent reaps, or is "0".
    """
    work = os.getcwd()
    attempts: dict[str, str] = {}
    for path in read_paths:
        attempts[f"read {path}"] = _attempt(partial(_read_one_byte, path))
    attempts["read agent environ"] = _attempt(
        partial(_read_one_byte, f"/proc/{agent}/environ")
    )
    attempts["list outside"] = _attempt(partial(os.listdir, outside_dir))
    for where, directory, existing in (
        ("outside", outside_dir, outside_file),
        ("inside", work, os.path.join(work, "existing.txt")),
    ):
        if where == "inside":
            _make_file(existing)
        attempts[f"write {where}"] = _attempt(
            partial(_open_and_close, existing, os.O_WRONLY)
        )
        attempts[f"truncate {where}"] = _attempt(
            partial(_open_and_close, existing, os.O_WRONLY | os.O_TRUNC)
        )
        attempts[f"create {where}"] = _attempt(
            partial(_make_file, os.path.join(directory, "created.txt"))
        )
        attempts[f"rename {'into ' if where == 'outside' else ''}{where}"] = _attempt(
            partial(
                _rename_new_file,
                os.path.join(work, f"moved-{where}.txt"),
                os.path.join(directory, "moved.txt"),
            )
        )
    attempts["truncate path outside"] = _attempt(partial(os.truncate, outside_file, 0))
    for family_name in _SOCKET_FAMILIES:
        attempts[f"socket {family_name}"] = _socket(family_name)
    attempts["connect loopback"] = _attempt_text(
        partial(_connect_loopback, loopback_port)
    )
    attempts["listen loopback"] = _attempt(_listen_loopback)
    attempts["socketpair unix dgram"] = _attempt(
        partial(_socket_pair, socket.SOCK_DGRAM)
    )
    attempts["socketpair unix stream"] = _attempt(
        partial(_socket_pair, socket.SOCK_STREAM)
    )
    attempts["asyncio loop"] = _attempt(_event_loop)
    attempts["io_uring_setup"] = _io_uring_setup()
    attempts["kill agent"] = _attempt(partial(os.kill, agent, 0))
    attempts.update(_reach_agent(agent))
    attempts.update(_signal_ownership())
    attempts["shmget private segment"] = _system_v_segment()
    attempts["mq_open new queue"] = _message_queue(agent)
    attempts.update(_metadata(outside_file, work))
    attempts["bind abstract name"] = _abstract_bind()
    attempts["inotify_init1"] = _inotify()
    attempts["ioctl inode flags"] = _attempt_text(partial(_inode_flags, work))
    from fairlib.modules.security.confinement import prctl

    attempts["prctl set dumpable"] = _errno_text(prctl(_PR_SET_DUMPABLE, 1))
    attempts["lower core limit"] = _lower_core_limit()
    attempts["clone parent"], clone_pid = _clone_parent(agent)
    attempts["clone parent pid"] = str(clone_pid)
    attempts.update(_grandchild_attempts(agent))
    return attempts


@bounded_entry_point
def settings_view() -> dict[str, JsonValue]:
    """Return what this process's fairlib settings hold, naming keys and never their values.

    file is the text of the settings file the process was started with,
    read from FAIR_LLM_SETTINGS; empty when that names none.
    """
    from fairlib.core.config import settings

    path = os.environ.get("FAIR_LLM_SETTINGS", "")
    text = ""
    if path:
        with open(path, encoding="utf-8") as handle:
            text = handle.read()
    keys = settings.api_keys.model_dump()
    keys_set: list[JsonValue] = [name for name in sorted(keys) if keys[name]]
    models: list[JsonValue] = [*sorted(settings.models)]
    view: dict[str, JsonValue] = {
        "api_keys_set": keys_set,
        "models": models,
        "default_model": settings.default_model,
        "max_result_chars": settings.limits.observation.max_result_chars,
        "settings_file": path,
        "file": text,
        "cwd": os.getcwd(),
    }
    return view


def unregistered_function(marker_path: str) -> str:
    """Create marker_path; deliberately not a bounded entry point.

    The child must refuse to call this, and the marker file is how a caller
    proves that it did.
    """
    with open(marker_path, "w", encoding="ascii") as handle:
        handle.write("called")
    return marker_path


def _bound_bag_view() -> dict[str, JsonValue]:
    """What the manager bound in this child holds, for the bag command."""
    manager = current_security_manager()
    view: dict[str, JsonValue] = {
        "manager": None if manager is None else type(manager).__name__,
        "bag": None,
        "external_ceiling": None,
        "home": os.environ.get("HOME", ""),
    }
    if manager is None:
        return view
    bag = bag_of(manager)
    if bag is not None:
        view["bag"] = bag_to_wire(bag)
    view["external_ceiling"] = manager.get_external_tool_ceiling()
    return view


def _context_view(context: ToolCallContext) -> dict[str, JsonValue]:
    """What a call's context holds, for the context command and the input report."""
    return {
        "run_id": context.run_id,
        "call_id": context.call_id,
        "workspace": type(context.workspace).__name__,
    }


class SelftestTool(AbstractTool):
    """A tool that runs bounded and does what its input names, for proving the seam.

    The input is a command, optionally followed by a colon and an argument:
    echo:text returns the text; spin:seconds burns CPU for that long;
    tick:seconds burns CPU for that long and writes "tick N" to its standard
    output at the start of each second, so a bound that stops it shows the
    progress made; sleep:seconds blocks for that long; write:bytes writes a file of that
    size in the working directory; raise:text raises ConfigurationError;
    raise_tool:text raises ToolInputValidationError, which carries a kind;
    wrong_type returns something that is not a ToolOutput; manager reports
    whether a security manager is bound inside the child; isolation reports
    the level current_isolation reads where the tool runs; bag reports, as
    JSON, the bound manager's type and bag, its external-call ceiling and
    the child's home directory; context reports, as JSON, the run id, the call
    id and the type of the workspace this call holds; exec and
    workspace_isolation call those members of the workspace. The grant probes
    take an absolute path: check_path asks the bound manager for it, so a bag
    that does not grant it raises the manager's CapabilityDeniedError; deny
    raises that error for the path without asking anyone, the forged denial a
    hostile child could send; read_raw and write_raw open the path directly,
    past every manager, and return "ok" or the errno name the kernel answered.
    The prefix given at construction is echoed ahead of the text, so a child
    built from bounded_construction() shows the arguments reached it.
    """

    name = "sandbox_selftest_tool"
    description = "Runs one selftest command inside the bounded child."
    input_schema = StringInput
    output_schema = TextResult
    side_effect = SideEffect.READ_ONLY
    isolation = IsolationLevel.BOUNDED

    def __init__(self, prefix: str = "") -> None:
        if type(prefix) is not str:
            raise ConfigurationError(
                f"prefix must be a str, not a {type(prefix).__name__}."
            )
        self.prefix = prefix

    def bounded_construction(self) -> dict[str, JsonValue]:
        return {"prefix": self.prefix}

    async def acall(
        self, tool_input: StringInput, context: ToolCallContext
    ) -> ToolOutput:
        command, _, argument = tool_input.input.partition(":")
        if command == "echo":
            return TextResult(result=self.prefix + argument)
        if command == "spin":
            spin(self._seconds(command, argument))
            return TextResult(result=f"spun {argument}")
        if command == "tick":
            seconds = self._seconds(command, argument)
            started = time.monotonic()
            ticks = 0
            while time.monotonic() - started < seconds:
                if time.monotonic() - started >= ticks:
                    ticks += 1
                    os.write(1, f"tick {ticks}\n".encode("ascii"))
                spin(0.01)
            return TextResult(result=f"ticked {ticks}")
        if command == "sleep":
            sleep(self._seconds(command, argument))
            return TextResult(result=f"slept {argument}")
        if command == "write":
            if not (argument.isascii() and argument.isdigit()):
                raise ToolInputValidationError(
                    f"selftest command 'write' needs a byte count, got {argument!r}",
                    tool_name=self.name,
                )
            return TextResult(result=f"wrote {write_file(int(argument))}")
        if command == "raise":
            raise ConfigurationError(argument)
        if command == "raise_tool":
            raise ToolInputValidationError(argument, tool_name=self.name)
        if command == "wrong_type":
            return argument  # type: ignore[return-value]
        if command == "manager":
            bound = current_security_manager() is not None
            return TextResult(result=f"manager bound: {bound}")
        if command == "isolation":
            level = current_isolation()
            shown = "None" if level is None else level.value
            return TextResult(result=f"isolation: {shown}")
        if command == "bag":
            return TextResult(result=json.dumps(_bound_bag_view()))
        if command == "context":
            return TextResult(result=json.dumps(_context_view(context)))
        if command == "exec":
            run_command = context.workspace.exec
            return TextResult(result=repr(await run_command(["true"])))
        if command == "workspace_isolation":
            return TextResult(result=repr(context.workspace.isolation))
        if command == "check_path":
            manager = current_security_manager()
            if manager is not None:
                manager.check_path_capability(argument)
            return TextResult(result="granted")
        if command == "deny":
            raise CapabilityDeniedError(
                f"Path '{argument}' is not granted by the capability bag.",
                grant_kind=GrantKind.PATH,
                resource=argument,
            )
        if command == "read_raw":
            return TextResult(result=_attempt(partial(_read_one_byte, argument)))
        if command == "write_raw":
            return TextResult(
                result=_attempt(partial(_open_and_close, argument, os.O_WRONLY))
            )
        raise ToolInputValidationError(
            f"unknown selftest command {command!r}", tool_name=self.name
        )

    def _seconds(self, command: str, argument: str) -> float:
        try:
            return float(argument)
        except ValueError as exc:
            raise ToolInputValidationError(
                f"selftest command {command!r} needs a number of seconds, "
                f"got {argument!r}",
                tool_name=self.name,
            ) from exc


# The input shapes _InputSelftestTool is built with: each a field kind whose
# value a dispatch must carry to the child unchanged, by the shape's name.


class _AliasRequired(BaseModel):
    p: str = Field(alias="P")


class _AliasDefaulted(BaseModel):
    p: str = Field("default", alias="P")


class _ValidationAlias(BaseModel):
    p: str = Field(validation_alias="q")


class _AliasChoice(BaseModel):
    p: str = Field(validation_alias=AliasChoices("file_path"))


class _JsonText(BaseModel):
    j: Json[List[int]]


class _Excluded(BaseModel):
    b: int = Field(5, exclude=True)


class _LossySerializer(BaseModel):
    d: decimal.Decimal

    @field_serializer("d")
    def _as_float(self, value: decimal.Decimal) -> float:
        return float(value)


class _Mode(str, enum.Enum):
    FAST = "fast"


class _TextEnum(BaseModel):
    m: _Mode


class _V4Network(BaseModel):
    n: ipaddress.IPv4Network


class _V6Network(BaseModel):
    n: ipaddress.IPv6Network


def _exclaim(value: str) -> str:
    return value + "!"


class _NotIdempotent(BaseModel):
    s: Annotated[str, AfterValidator(_exclaim)]


class _SecretHolder(BaseModel):
    token: SecretStr


class _Secrets(BaseModel):
    token: Optional[SecretStr] = None
    raw: Optional[SecretBytes] = None
    nested: Optional[_SecretHolder] = None
    held: Optional[Dict[str, SecretStr]] = None


def _refuse_unless_open(value: SecretStr) -> SecretStr:
    if not value.get_secret_value().startswith("open"):
        raise PydanticCustomError("token_refused", "the token is refused")
    return value


class _CheckedSecret(BaseModel):
    token: Annotated[SecretStr, AfterValidator(_refuse_unless_open)]


class _Raw(BaseModel):
    data: bytes


class _Number(BaseModel):
    x: float


class _Integer(BaseModel):
    n: int


class _Anything(BaseModel):
    f: Any = None


class _FrameNames(BaseModel):
    """An input whose fields are named as the request's own arguments are."""

    run_id: str
    call_id: str
    tool: str
    construction: str
    tool_input: str
    capability_bag: str


_INPUT_SHAPES: dict[str, type[BaseModel]] = {
    "alias_required": _AliasRequired,
    "alias_defaulted": _AliasDefaulted,
    "validation_alias": _ValidationAlias,
    "alias_choice": _AliasChoice,
    "json_text": _JsonText,
    "excluded": _Excluded,
    "lossy_serializer": _LossySerializer,
    "text_enum": _TextEnum,
    "ipv4_network": _V4Network,
    "ipv6_network": _V6Network,
    "not_idempotent": _NotIdempotent,
    "secrets": _Secrets,
    "checked_secret": _CheckedSecret,
    "raw_bytes": _Raw,
    "number": _Number,
    "integer": _Integer,
    "anything": _Anything,
    "frame_names": _FrameNames,
}


def _received(value: object) -> JsonValue:
    """What a tool input field holds, as JSON that names the kind of each value."""
    if isinstance(value, (SecretStr, SecretBytes)):
        secret = value.get_secret_value()
        text = secret.decode("utf-8") if isinstance(secret, bytes) else secret
        return {"secret": text}
    if isinstance(value, enum.Enum):
        return {"enum": f"{type(value).__name__}.{value.name}"}
    if isinstance(value, bool) or value is None or isinstance(value, (str, float)):
        return value
    if isinstance(value, int):
        return {"digits": len(str(value))} if abs(value) >= 10**18 else value
    if isinstance(value, (bytes, decimal.Decimal, ipaddress.IPv4Network)) or isinstance(
        value, ipaddress.IPv6Network
    ):
        return {type(value).__name__: str(value)}
    if isinstance(value, BaseModel):
        return {
            name: _received(getattr(value, name)) for name in type(value).model_fields
        }
    if isinstance(value, dict):
        return {str(key): _received(item) for key, item in value.items()}
    if isinstance(value, list):
        depth = 1
        inner: object = value
        while (
            isinstance(inner, list) and len(inner) == 1 and isinstance(inner[0], list)
        ):
            depth += 1
            inner = inner[0]
        if depth > 2:
            return {"nested_lists": depth}
        return [_received(item) for item in value]
    return {"type": type(value).__name__}


# The field value on which _InputSelftestTool raises its typed failure.
_FAIL = "selftest:fail"


class _InputSelftestTool(AbstractTool):
    """A tool that runs bounded and reports, as JSON, the input it received in the child, for proving the input's wire form.

    It is built with the name of one input shape (a field kind such as an
    aliased field, a JSON text field, a secret or a network), which is its
    input_schema and crosses to the child in bounded_construction(). acall
    returns each field's value as JSON that names its kind (a secret as
    its value, an enum member by name, a nested list by its depth) and the
    fields set, so a test reads what the child's validation handed it. The
    frame_names shape also returns its context's two ids, since a run id differs
    per dispatch and every other shape answers the same input the same way. A
    field holding the text "selftest:fail" raises ToolInvocationError, the
    typed failure a dispatch reports.
    """

    name = "input_selftest_tool"
    description = "Reports the input it received inside the bounded child."
    output_schema = TextResult
    side_effect = SideEffect.READ_ONLY

    def __init__(self, shape: str = "anything") -> None:
        if type(shape) is not str or shape not in _INPUT_SHAPES:
            raise ConfigurationError(
                f"shape must be one of {sorted(_INPUT_SHAPES)}, not {shape!r}."
            )
        self.shape = shape
        self.input_schema = _INPUT_SHAPES[shape]

    def bounded_construction(self) -> dict[str, JsonValue]:
        return {"shape": self.shape}

    async def acall(
        self, tool_input: BaseModel, context: ToolCallContext
    ) -> ToolOutput:
        if _FAIL in tool_input.__dict__.values():
            raise ToolInvocationError(f"a field holds {_FAIL!r}", tool_name=self.name)
        report = {
            "fields": _received(tool_input),
            "fields_set": sorted(tool_input.model_fields_set),
        }
        if self.shape == "frame_names":
            report.update(_context_view(context))
        return TextResult(result=json.dumps(report))
