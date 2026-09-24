"""The parent side of a bounded run: start the child, hold it to its bounds, end its group.

BoundedRunner starts the bounded child as a script under an isolated
interpreter, in a session of its own, with a scratch environment, a private
work directory and no descriptor of the parent's but its four pipes. It
sends one request, then serves the pipes from a single loop until the
child's leader process exits, a bound trips, or the caller cancels. However
the run ends, the child's whole process group is killed before anything
else happens, so nothing the entry point started outlives the call while it
stays in the group.

What this gives is a resource bound and nothing more. The child runs as the
same user: it can read that user's files, open sockets and signal other
processes, and a process that leaves the process group, with setpgid or
setsid, survives the kill. The number of processes the child creates is
not bounded: a child that forks in a loop fills the process table until
the wall clock ends it. A child notices its parent's death through a
watchdog thread, so an entry point inside one long C call outlives the
parent until that call returns unless a wall clock ends it first, and the
processes it started outlive it as long; the child's own wall-clock timer
is displaced by an entry point that uses SIGALRM or the real-time interval
timer itself, and an entry point can disable the watchdog or the timer,
because it shares the process. Disk is not bounded, so the removal of the
work directory after the kill takes as long as the tree the child left
takes to remove. It is for fairlib's own compute, never for code a model
wrote.

Trust. The handshake frame is written by the child's own code before any
code of the entry point's module runs, so the isolation level a result
reports is taken from it. Everything after it is untrusted: the result
frame and both output streams are read under byte budgets, and a result
frame is believed only from a run the parent did not stop.

Nothing POSIX-only is touched at import, so this module imports on any
platform; a platform that cannot enforce a bound is refused when a run is
asked for.
"""

import importlib
import importlib.util
import os
import selectors
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from dataclasses import dataclass
from enum import Enum
from typing import Callable, Mapping, Optional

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
    BoundedResult,
    ComputeBounds,
    IsolationLevel,
    JsonValue,
    RaisedInChild,
    isolation_satisfies,
    names_missing_module,
)
from fairlib.modules.security import confinement
from fairlib.modules.security import sandbox_worker as protocol
from fairlib.modules.security.bounded_io import (
    OutputPump,
    ReplyPump,
    ReplyReader,
    RequestPump,
)

__all__ = ["VERIFIED_PLATFORMS", "BoundedRunner"]

logger = get_logger(__name__)

VERIFIED_PLATFORMS: tuple[str, ...] = ("linux",)
"""Prefixes of sys.platform on which a bounded run has been verified.

Support is decided by this list as well as by a probe for the calls the
runner needs. The probe alone would let a platform run that merely has the
calls, without anyone having seen the bounds hold there; a platform joins
this list when the bounded-run tests have passed on it."""

_ISOLATED_OFFERED = False
"""Whether a host the probe verifies is offered the isolated level. While
False, the probe's answer only names why the isolated level is refused."""

_REQUIRED_OS_NAMES: tuple[str, ...] = (
    "killpg",
    "waitid",
    "P_PID",
    "WEXITED",
    "WNOWAIT",
    "WNOHANG",
)

_POLL_SECONDS = 0.05
"""How often the loop looks at what no descriptor announces: a cancel
request, and the leader's exit where the platform has no process
descriptor. Short enough to be prompt, long enough to cost nothing."""

_REAP_SECONDS = 30.0
"""How long the killed leader is waited for. A killed process exits at once
unless the kernel holds it in an uninterruptible wait; the call then fails
typed instead of hanging with it."""

_STDERR_EXCERPT_CHARS = 400
"""Characters of the child's standard error quoted in an error about a
child that died without a result: its last lines say why."""

_LOG_TEXT_CHARS = 200
"""Characters of caller-supplied text one audit log line carries."""

_WORK_DIR_PREFIX = "fairlib-bounded-"

_SCRATCH_VARIABLES: tuple[str, ...] = ("HOME", "TMPDIR", "MPLCONFIGDIR")
"""The child's whole environment: each names the work directory."""

_OWNER_ONLY = 0o700

_MAIN_MODULE = "__main__"

_STDOUT = "stdout"
_STDERR = "stderr"


class _Stop(Enum):
    """Why the parent stopped a run before the leader exited on its own."""

    WALL = "wall"
    OUTPUT = "output"
    CANCEL = "cancel"
    REPLY = "reply"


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


def _signal_name(number: int) -> str:
    try:
        return signal.Signals(number).name
    except ValueError:
        return "an unnamed signal"


def _exit_text(status: Optional[int]) -> str:
    """How the leader ended, in words."""
    if status is None:
        return "its exit status is unknown"
    if status < 0:
        return f"it was killed by signal {-status} ({_signal_name(-status)})"
    return f"it exited with code {status}"


def _resolve_origins(entry_point: object) -> tuple[str, ...]:
    """Refuse an entry point no child could run; return where its module lives.

    The paths are the module's file and, for a package, its search
    locations. Looking a dotted name up imports its parent packages in this
    process, which is acceptable only because an entry point is a constant
    its caller wrote, never text from a model or a tool input.
    """
    if (
        type(entry_point) is not str
        or protocol.ENTRY_POINT_PATTERN.fullmatch(entry_point) is None
    ):
        raise SandboxWorkerError(
            "A bounded entry point must be of the form package.module:function; "
            f"got {bounded(repr(entry_point), _LOG_TEXT_CHARS)}."
        )
    module = entry_point.partition(":")[0]
    if module == _MAIN_MODULE or module.startswith(_MAIN_MODULE + "."):
        raise SandboxWorkerError(
            f"{entry_point} names the {_MAIN_MODULE} module, which the bounded "
            "child cannot import. Move the function into an installed package."
        )
    try:
        spec = importlib.util.find_spec(module)
    except Exception as exc:  # the parent packages' imports are the caller's code
        if not names_missing_module(exc, module):
            raise SandboxWorkerError(
                f"The module of {entry_point} could not be looked up: "
                f"{exception_type_name(exc)}: {exception_text(exc)}"
            ) from exc
        spec = None
    if spec is None:
        raise SandboxWorkerError(
            f"The module of {entry_point} cannot be found. A bounded entry "
            "point must live in an installed package."
        )
    origins: list[str] = []
    if spec.has_location and type(spec.origin) is str:
        origins.append(spec.origin)
    if spec.submodule_search_locations is not None:
        origins.extend(
            path for path in spec.submodule_search_locations if type(path) is str
        )
    return tuple(origins)


@dataclass(frozen=True)
class _Knobs:
    """The settings one run reads, taken once when the run starts."""

    grace_seconds: float
    reply_bytes: int
    request_bytes: int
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
            request_bytes=limit("limits", "compute", "request_bytes"),
            text_chars=limit("limits", "observation", "max_result_chars"),
        )


def _subject_of(entry_point: str, label: Optional[str]) -> str:
    """What a run is called in its texts: the dispatching tool, else the entry point."""
    return f"tool {label!r}" if label is not None else entry_point


@dataclass
class _Audit:
    """What one audit log line says about a run."""

    outcome: str = "interrupted"
    pid: Optional[int] = None
    stdout_bytes: int = 0
    stderr_bytes: int = 0


class _Run:
    """One bounded run, from the result pipe to the removed work directory.

    execute starts the child and serves its pipes; end kills the group and
    releases everything and is safe to call whatever execute did; outcome
    turns what was observed into the result or the typed error.
    """

    def __init__(
        self,
        worker_path: str,
        entry_point: str,
        arguments: Mapping[str, JsonValue],
        bounds: ComputeBounds,
        required: IsolationLevel,
        origins: tuple[str, ...],
        knobs: _Knobs,
        cancel: Optional[threading.Event],
        audit: _Audit,
        label: Optional[str] = None,
    ) -> None:
        self._worker_path = worker_path
        self._entry_point = entry_point
        self._subject = _subject_of(entry_point, label)
        self._arguments = arguments
        self._bounds = bounds
        self._required = required
        self._origins = origins
        self._knobs = knobs
        self._cancel = cancel
        self._audit = audit
        self._result_read = -1
        self._result_write = -1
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
        self._open_result_pipe()
        frame = self._request_frame()
        self._make_work_dir()
        self._spawn()
        self._watch(frame)
        deadline: Optional[float] = None
        if self._bounds.wall_seconds != 0:
            deadline = self._spawned_at + self._bounds.wall_seconds
        self._serve(deadline, watching=True)
        polite = self._stop in (_Stop.WALL, _Stop.OUTPUT, _Stop.CANCEL)
        if polite and not self._exited and self._knobs.grace_seconds > 0:
            self._signal_group(signal.SIGTERM)
            self._serve(time.monotonic() + self._knobs.grace_seconds, watching=False)

    def _open_result_pipe(self) -> None:
        try:
            self._result_read, self._result_write = os.pipe()
            os.set_blocking(self._result_read, False)
        except OSError as exc:
            raise self._os_failure("The result pipe could not be made", exc) from exc

    def _request_frame(self) -> bytes:
        """Encode the request, or refuse one the child could not take."""
        if any(type(name) is not str for name in self._arguments):
            raise SandboxWorkerError(
                f"The arguments of {self._subject} are not plain JSON data: "
                "an argument name is not text."
            )
        frame = protocol.encode_frame(
            protocol.build_request(
                entry_point=self._entry_point,
                arguments=self._arguments,
                cpu_seconds=self._bounds.cpu_seconds,
                memory_bytes=self._bounds.memory_bytes,
                wall_seconds=self._bounds.wall_seconds,
                output_bytes=self._bounds.output_bytes,
                kill_grace_seconds=self._knobs.grace_seconds,
                int_max_str_digits=sys.get_int_max_str_digits(),
                text_chars=self._knobs.text_chars,
                origin_paths=self._origins,
                required=self._required.value,
                result_fd=self._result_write,
            )
        )
        if frame is None:
            raise SandboxWorkerError(
                f"The arguments of {self._subject} are not plain JSON data "
                "that fits one request."
            )
        cap = self._knobs.request_bytes
        if cap != 0 and len(frame) > cap:
            raise SandboxWorkerError(
                f"The request for {self._subject} is {len(frame)} bytes, over "
                f"the cap of {cap} (limits.compute.request_bytes)."
            )
        longest = protocol.MAX_REQUEST_BYTES
        if len(frame) - protocol.PREFIX_DIGITS > longest:
            raise SandboxWorkerError(
                f"The request for {self._subject} is longer than the "
                f"{longest} bytes the bounded child reads."
            )
        return frame

    def _make_work_dir(self) -> None:
        try:
            self._work_dir = tempfile.mkdtemp(prefix=_WORK_DIR_PREFIX)
        except OSError as exc:
            raise self._os_failure("The work directory could not be made", exc) from exc

    def _spawn(self) -> None:
        """Start the child in its own session with nothing of the parent's but its pipes."""
        executable = sys.executable
        if executable is None or executable == "":
            raise SandboxWorkerError(
                "This interpreter does not know its own executable, so the "
                "bounded child cannot be started."
            )
        work_dir = self._work_dir
        if work_dir is None:
            raise SandboxWorkerError("The bounded child has no work directory.")
        self._spawned_at = time.monotonic()
        try:
            self._proc = subprocess.Popen(
                [executable, "-I", self._worker_path],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                pass_fds=(self._result_write,),
                close_fds=True,
                start_new_session=True,
                cwd=work_dir,
                env={name: work_dir for name in _SCRATCH_VARIABLES},
            )
        except (OSError, subprocess.SubprocessError) as exc:
            raise self._os_failure(
                "The bounded child could not be started", exc
            ) from exc
        finally:
            self._close(self._result_write)
            self._result_write = -1
        self._audit.pid = self._proc.pid

    def _watch(self, frame: bytes) -> None:
        """Make every pipe non-blocking and register it with one selector."""
        proc = self._proc
        if proc is None or proc.stdin is None or proc.stdout is None:
            raise SandboxWorkerError("The bounded child was started without its pipes.")
        if proc.stderr is None:
            raise SandboxWorkerError("The bounded child was started without its pipes.")
        cap = self._bounds.output_bytes
        try:
            self._request_fd = proc.stdin.fileno()
            streams = ((proc.stdout.fileno(), _STDOUT), (proc.stderr.fileno(), _STDERR))
            for fd in (self._request_fd, streams[0][0], streams[1][0]):
                os.set_blocking(fd, False)
            selector = selectors.DefaultSelector()
            self._selector = selector
            self._request = RequestPump(self._request_fd, frame)
            self._reply = ReplyPump(self._result_read, self._knobs.reply_bytes)
            selector.register(self._request_fd, selectors.EVENT_WRITE)
            selector.register(self._result_read, selectors.EVENT_READ)
            self._watched = {self._request_fd, self._result_read}
            for fd, name in streams:
                self._outputs[fd] = OutputPump(fd, name, cap)
                selector.register(fd, selectors.EVENT_READ)
                self._watched.add(fd)
            self._watch_process(selector, proc.pid)
        except (OSError, ValueError, KeyError) as exc:
            raise self._os_failure(
                "The bounded child's pipes could not be watched", exc
            ) from exc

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

    def _wait_seconds(self, until: Optional[float], now: float) -> Optional[float]:
        wait = None if until is None else max(0.0, until - now)
        if self._cancel is not None or self._process_fd not in self._watched:
            wait = _POLL_SECONDS if wait is None else min(wait, _POLL_SECONDS)
        return wait

    def _pump_ready(self, wait: Optional[float]) -> None:
        selector = self._selector
        if selector is None:
            return
        for key, _ in selector.select(wait):
            fd = key.fd
            if fd == self._request_fd and self._request is not None:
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
            elif fd == self._result_read and self._reply is not None:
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
            self._reap(self._proc)
        if self._ended_at is None:
            self._ended_at = time.monotonic()
        self._remove_work_dir()
        for pump in self._outputs.values():
            if pump.name == _STDOUT:
                self._audit.stdout_bytes = pump.kept_bytes
            else:
                self._audit.stderr_bytes = pump.kept_bytes
        if self._problems:
            # outcome raises these only when nothing ranks above them, and an
            # interrupt never reaches outcome, so they are always logged.
            logger.warning(
                "Bounded run of %s did not end cleanly: %s",
                self._entry_point,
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
        for fd in (self._process_fd, self._result_read, self._result_write):
            self._close(fd)
        self._process_fd = self._result_read = self._result_write = -1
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

    def _remove_work_dir(self) -> None:
        """Remove the work directory, including a tree the child made unreadable."""
        work_dir = self._work_dir
        if work_dir is None:
            return
        self._work_dir = None
        try:
            os.chmod(work_dir, _OWNER_ONLY)
            for root, names, _ in os.walk(work_dir):
                for name in names:
                    path = os.path.join(root, name)
                    if not os.path.islink(path):
                        os.chmod(path, _OWNER_ONLY)
            shutil.rmtree(work_dir)
        except OSError as exc:
            self._problems.append(
                f"its work directory could not be removed "
                f"({exception_type_name(exc)}: {exception_text(exc)})"
            )

    # Saying what happened

    def outcome(self) -> BoundedResult:
        """Return the result, or raise the typed error the run amounts to.

        What the parent itself saw comes first, then how the leader died,
        then what the child said: a result frame is believed only from a
        run the parent did not stop.
        """
        bounds = self._bounds
        status = self._exit_status
        if self._stop == _Stop.WALL or (
            bounds.wall_seconds != 0 and status == -signal.SIGALRM
        ):
            raise self._tripped(Bound.WALL, bounds.wall_seconds, "seconds")
        if self._stop == _Stop.OUTPUT or (
            self._stop is None and any(p.over_budget for p in self._outputs.values())
        ):
            raise self._tripped(Bound.OUTPUT, bounds.output_bytes, "bytes")
        if bounds.cpu_seconds != 0 and status == -signal.SIGXCPU:
            raise self._tripped(Bound.CPU, bounds.cpu_seconds, "seconds")
        if self._stop == _Stop.CANCEL:
            raise SandboxWorkerError(
                f"The bounded run of {self._subject} was cancelled and its "
                "process group was killed."
            )
        problem = None if self._reply is None else self._reply.problem
        if self._stop == _Stop.REPLY and problem is not None:
            raise SandboxWorkerError(
                f"The bounded child's reply to {self._subject} was refused: "
                f"{problem}. Its process group was killed."
            )
        if self._status_lost and not self._problems:
            self._problems.append(
                "another part of this process reaped it first, so its exit "
                "status is unknown (a host that ignores SIGCHLD does this)"
            )
        if self._problems:
            raise SandboxWorkerError(
                f"The bounded run of {self._subject} could not be verified: "
                + "; ".join(self._problems)
                + "."
            )
        return self._judge(problem)

    def _tripped(
        self, bound: Bound, value: float, unit: str
    ) -> ResourceBoundExceededError:
        return ResourceBoundExceededError(
            f"The bounded run of {self._subject} reached its {bound.value} "
            f"bound of {value} {unit}; its process group was killed.",
            bound=bound,
            limit=value,
        )

    def _judge(self, problem: Optional[str]) -> BoundedResult:
        """Read the frames of a run the parent did not stop."""
        proc, reply = self._proc, self._reply
        if proc is None or reply is None:
            raise SandboxWorkerError("The bounded child was never started.")
        status = self._exit_status
        if status is not None and status < 0:
            raise self._died(f"{_exit_text(status)} and gave no usable result")
        reader = ReplyReader(
            self._subject,
            self._bounds,
            self._required,
            self._knobs.text_chars,
            proc.pid,
        )
        if problem is not None:
            raise self._died(f"{problem}; {_exit_text(status)}")
        frames = reply.frames
        if not frames:
            raise self._died(f"{_exit_text(status)} and wrote no reply")
        if len(frames) == 1:
            return self._judge_lone(reader, frames[0])
        level = reader.handshake(frames[0])
        verdict = reader.status(frames[1])
        if verdict not in (protocol.STATUS_OK, protocol.STATUS_RAISED):
            raise reader.failure(verdict, frames[1])
        if status != protocol.EXIT_CODES[verdict]:
            raise self._died(
                f"its result says {verdict} but {_exit_text(status)}, so the "
                "result is not believed"
            )
        raised = None
        value: JsonValue = None
        if verdict == protocol.STATUS_RAISED:
            raised = reader.raised(frames[1])
        else:
            value = reader.value(frames[1])
        return self._result(level, value, raised)

    def _judge_lone(
        self, reader: ReplyReader, frame: Mapping[str, object]
    ) -> BoundedResult:
        """One frame alone is a failure before the handshake, or a death after it."""
        if frame.get(protocol.FIELD_FRAME) == protocol.FRAME_HANDSHAKE:
            reader.handshake(frame)
            raise self._died(f"{_exit_text(self._exit_status)} and wrote no result")
        verdict = reader.status(frame)
        if verdict in (protocol.STATUS_OK, protocol.STATUS_RAISED):
            raise self._died("its result came with no handshake before it")
        raise reader.failure(verdict, frame)

    def _died(self, how: str) -> SandboxWorkerError:
        excerpt = ""
        for pump in self._outputs.values():
            if pump.name == _STDERR and pump.kept_bytes > 0:
                tail = pump.text()[-_STDERR_EXCERPT_CHARS:]
                excerpt = f" Its standard error ends: {tail!r}"
        return SandboxWorkerError(
            f"The bounded child running {self._subject} failed: {how}.{excerpt}"
        )

    def _result(
        self, level: IsolationLevel, value: JsonValue, raised: Optional[RaisedInChild]
    ) -> BoundedResult:
        texts = {pump.name: pump.text() for pump in self._outputs.values()}
        ended = self._spawned_at if self._ended_at is None else self._ended_at
        return BoundedResult(
            value=value,
            raised=raised,
            stdout=texts.get(_STDOUT, ""),
            stderr=texts.get(_STDERR, ""),
            truncated=frozenset(p.name for p in self._outputs.values() if p.cut),
            isolation=level,
            exit_status=self._exit_status,
            duration_seconds=max(0.0, ended - self._spawned_at),
        )

    def _os_failure(self, what: str, exc: BaseException) -> SandboxWorkerError:
        return SandboxWorkerError(
            f"{what} for the bounded run of {self._subject}: "
            f"{exception_type_name(exc)}: {exception_text(exc)}"
        )


class BoundedRunner:
    """Runs a registered entry point in a bounded child process and waits for it.

    This is the synchronous core a security manager's bounded run is built
    on. One runner serves any number of runs, from any number of threads at
    once: a run keeps all of its state to itself.

    Args:
        worker_path: The script the child runs. None means the worker
            fairlib ships; anything else is for tests that need a child
            that misbehaves.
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
        chosen = protocol.__file__ if worker_path is None else worker_path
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
        if self._support().verified and _ISOLATED_OFFERED:
            return frozenset({IsolationLevel.BOUNDED, IsolationLevel.ISOLATED})
        return frozenset({IsolationLevel.BOUNDED})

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

    def run(
        self,
        entry_point: str,
        arguments: Mapping[str, JsonValue],
        bounds: ComputeBounds,
        *,
        required: IsolationLevel = IsolationLevel.BOUNDED,
        cancel: Optional[threading.Event] = None,
        label: Optional[str] = None,
    ) -> BoundedResult:
        """Run entry_point with arguments in a bounded child; return what it produced.

        The call blocks until the child's leader process has exited and its
        whole process group has been killed. The wall clock starts when the
        child is spawned. A call that completes never waits the kill grace;
        a stopped one waits it only while the leader is still running.

        Args:
            entry_point: A package.module:function constant naming a
                function registered with bounded_entry_point in an installed
                package. It is never derived from a model's or a tool's
                input: looking it up imports its parent packages here.
            arguments: The keyword arguments, as plain JSON data.
            bounds: The effective bounds, already clamped to the settings.
                The kill grace, the reply cap and the request cap are read
                from limits.compute when the call starts.
            label: The name of the tool this run is a dispatch of, when the
                executor runs a tool bounded; it names the run in every
                text the run produces in place of the entry point, which is
                then fairlib's own. None names the run by its entry point.
            required: The isolation level the caller needs.
            cancel: Set it to stop the run: the group is killed and the call
                raises. Set before the call, nothing is started.

        Raises:
            SandboxUnavailableError: This platform cannot enforce a bound,
                or required is a level this runner does not reach.
            ResourceBoundExceededError: A bound stopped the run; bound says
                which.
            SandboxWorkerError: Anything else: a refusal before the spawn,
                an operating-system failure, a cancel, an entry point the
                child could not import or does not know, a reply that is
                missing, malformed or over its cap, or a child that died.
        """
        audit = _Audit()
        started = time.monotonic()
        try:
            result = self._run(
                entry_point, arguments, bounds, required, cancel, audit, label
            )
            audit.outcome = "completed" if result.completed else "raised"
            return result
        except ResourceBoundExceededError as exc:
            audit.outcome = f"bound_tripped:{exc.bound.value}"
            raise
        except FairlibError as exc:
            audit.outcome = exception_type_name(exc)
            raise
        finally:
            logger.info(
                "Bounded run: entry_point=%s label=%s bounds=(%s) pid=%s outcome=%s "
                "stdout_bytes=%d stderr_bytes=%d seconds=%.3f",
                bounded(repr(entry_point), _LOG_TEXT_CHARS),
                bounded(repr(label), _LOG_TEXT_CHARS),
                self._describe(bounds),
                audit.pid,
                audit.outcome,
                audit.stdout_bytes,
                audit.stderr_bytes,
                time.monotonic() - started,
            )

    @staticmethod
    def _describe(bounds: object) -> str:
        if type(bounds) is not ComputeBounds:
            return type_name(bounds)
        return (
            f"cpu={bounds.cpu_seconds} memory={bounds.memory_bytes} "
            f"wall={bounds.wall_seconds} output={bounds.output_bytes}"
        )

    def _run(
        self,
        entry_point: str,
        arguments: Mapping[str, JsonValue],
        bounds: ComputeBounds,
        required: IsolationLevel,
        cancel: Optional[threading.Event],
        audit: _Audit,
        label: Optional[str] = None,
    ) -> BoundedResult:
        self._require(required)
        if label is not None and type(label) is not str:
            raise ConfigurationError(
                f"label must be a str or None, not a {type_name(label)}."
            )
        if type(bounds) is not ComputeBounds:
            raise ConfigurationError(
                f"bounds must be a ComputeBounds, not a {type_name(bounds)}."
            )
        if cancel is not None and cancel.is_set():
            raise SandboxWorkerError(
                f"The bounded run of {bounded(_subject_of(entry_point, label), _LOG_TEXT_CHARS)} "
                "was cancelled before it started; no process was started."
            )
        origins = _resolve_origins(entry_point)
        if not os.path.isfile(self._worker_path):
            raise SandboxWorkerError(
                f"The bounded child's script is not a file: {self._worker_path}"
            )
        run = _Run(
            self._worker_path,
            entry_point,
            arguments,
            bounds,
            required,
            origins,
            _Knobs.read(),
            cancel,
            audit,
            label,
        )
        try:
            run.execute()
        finally:
            run.end()
        return run.outcome()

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
                "This platform cannot run a bounded child: it is not one a "
                "bounded run has been verified on, or it lacks the resource "
                "module or the process-group calls a bound is enforced with.",
                required=required,
                available=available,
            )
        support = self._support()
        why = (
            support.reason
            if not support.verified
            else "it bounds resources and isolates nothing."
        )
        raise SandboxUnavailableError(
            f"A bounded child here reaches {IsolationLevel.BOUNDED.value} and not "
            f"{required.value}: {why}",
            required=required,
            available=available,
        )
