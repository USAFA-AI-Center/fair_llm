"""Diagnostic entry points that prove the bounded child does what it claims.

These are proving instruments, shipped with the package the way the chaos
and conformance suites are: a bound is only believable when something can
be made to trip it, and an entry point must live in an installed package
for the isolated child to import it. Each function is reachable only
through a security manager's bounded run. Each one that runs for a while
takes the seconds after which it ends itself, so a failed proof never
leaves a process behind, and each one that starts a process reports its
pid so the caller can account for it.
"""

import json
import os
import select
import signal
import stat
import subprocess
import sys
import time

from fairlib.core.errors import ConfigurationError, ToolInputValidationError
from fairlib.core.interfaces.tools import (
    AbstractTool,
    SideEffect,
    StringInput,
    TextResult,
    ToolOutput,
)
from fairlib.core.sandbox import IsolationLevel, JsonValue, bounded_entry_point
from fairlib.core.security_context import current_security_manager

_PIPE_ATOMIC_BYTES = 4096
"""A write this small to a pipe that select reports writable never blocks."""

_MEBIBYTE = 1 << 20

_PR_GET_DUMPABLE = 3

_NULL_DEVICE = os.makedev(1, 3) if hasattr(os, "makedev") else -1
"""The device number of the null device on Linux."""

_GRANDCHILD_SOURCE = """
import os, signal, sys, time
seconds, ignore_sigterm, ready_fd = float(sys.argv[1]), sys.argv[2] == "1", int(sys.argv[3])
if ignore_sigterm:
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
os.write(ready_fd, b"1")
os.close(ready_fd)
deadline = time.monotonic() + seconds
while time.monotonic() < deadline:
    time.sleep(min(0.05, max(0.0, deadline - time.monotonic())))
"""

_DESCRIPTOR_SCAN_LIMIT = 1024
"""Descriptors below this number are scanned. The scan asks fstat of each
number, because an isolated child cannot read /proc; the bounded child's
own channels sit far below it."""

_DESCRIPTOR_SOURCE = """
import json, os, sys
held = []
for fd in range(int(sys.argv[2])):
    try:
        os.fstat(fd)
    except OSError:
        continue
    held.append(fd)
os.write(int(sys.argv[1]), json.dumps(held).encode("ascii"))
"""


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
                "-c",
                _GRANDCHILD_SOURCE,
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
    if pid_file:
        with open(pid_file, "w", encoding="ascii") as handle:
            json.dump(pids, handle)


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
def nested_value(depth: int) -> JsonValue:
    """Return lists nested depth deep."""
    value: JsonValue = []
    for _ in range(depth):
        value = [value]
    return value


@bounded_entry_point
def sleep(seconds: float, ignore_sigterm: bool = False) -> float:
    """Sleep for seconds, optionally ignoring SIGTERM; return the seconds slept."""
    if ignore_sigterm:
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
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
def grandchild_descriptors() -> list[int]:
    """Return the descriptors a process started from here holds as it starts."""
    report_read, report_write = os.pipe()
    try:
        subprocess.run(
            [
                sys.executable,
                "-I",
                "-c",
                _DESCRIPTOR_SOURCE,
                str(report_write),
                str(_DESCRIPTOR_SCAN_LIMIT),
            ],
            stdin=None,
            close_fds=True,
            pass_fds=(report_write,),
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
    if not sys.platform.startswith("linux"):
        return None
    try:
        import ctypes

        flag = ctypes.CDLL(None, use_errno=True).prctl(_PR_GET_DUMPABLE, 0, 0, 0, 0)
    except (ImportError, OSError, AttributeError):
        return None
    return flag if type(flag) is int else None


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


def _open_descriptors() -> tuple[dict[str, str], dict[str, bool]]:
    targets: dict[str, str] = {}
    close_on_exec: dict[str, bool] = {}
    for fd in range(_DESCRIPTOR_SCAN_LIMIT):
        try:
            status = os.fstat(fd)
            inheritable = os.get_inheritable(fd)
        except OSError:
            continue
        targets[str(fd)] = _describe_descriptor(status)
        close_on_exec[str(fd)] = not inheritable
    return targets, close_on_exec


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
        ):
            limits[key] = list(resource.getrlimit(number))
    except ImportError:
        pass
    targets, close_on_exec = _open_descriptors()
    thread_names = [name for name in os.environ if name.endswith("_THREADS")]
    return {
        "environ_keys": sorted(os.environ),
        "thread_variables": {name: os.environ[name] for name in thread_names},
        "open_fds": dict(targets),
        "cloexec_fds": dict(close_on_exec),
        "proc_readable": _proc_readable(),
        "rlimits": limits,
        "dumpable": _dumpable_flag(),
        "int_max_str_digits": sys.get_int_max_str_digits(),
        "stdin_at_eof": os.read(0, 1) == b"",
        "isolated_flag": bool(sys.flags.isolated),
        "process_time": time.process_time(),
        "itimer_remaining": signal.getitimer(signal.ITIMER_REAL)[0],
        "sigalrm_default": signal.getsignal(signal.SIGALRM) == signal.SIG_DFL,
        "pid": os.getpid(),
        "pgid": os.getpgid(0),
        "sid": os.getsid(0),
        "cwd": os.getcwd(),
    }


def unregistered_function(marker_path: str) -> str:
    """Create marker_path; deliberately not a bounded entry point.

    The child must refuse to call this, and the marker file is how a caller
    proves that it did.
    """
    with open(marker_path, "w", encoding="ascii") as handle:
        handle.write("called")
    return marker_path


class SelftestTool(AbstractTool):
    """A tool that runs bounded and does what its input names, for proving the seam.

    The input is a command, optionally followed by a colon and an argument:
    echo:text returns the text; spin:seconds burns CPU for that long;
    sleep:seconds blocks for that long; raise:text raises ConfigurationError;
    raise_tool:text raises ToolInputValidationError, which carries a kind;
    wrong_type returns something that is not a ToolOutput; manager reports
    whether a security manager is bound inside the child. The prefix given
    at construction is echoed ahead of the text, so a child built from
    bounded_construction() shows the arguments reached it.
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

    async def acall(self, tool_input: StringInput) -> ToolOutput:
        command, _, argument = tool_input.input.partition(":")
        if command == "echo":
            return TextResult(result=self.prefix + argument)
        if command == "spin":
            spin(self._seconds(command, argument))
            return TextResult(result=f"spun {argument}")
        if command == "sleep":
            sleep(self._seconds(command, argument))
            return TextResult(result=f"slept {argument}")
        if command == "raise":
            raise ConfigurationError(argument)
        if command == "raise_tool":
            raise ToolInputValidationError(argument, tool_name=self.name)
        if command == "wrong_type":
            return argument  # type: ignore[return-value]
        if command == "manager":
            bound = current_security_manager() is not None
            return TextResult(result=f"manager bound: {bound}")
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
