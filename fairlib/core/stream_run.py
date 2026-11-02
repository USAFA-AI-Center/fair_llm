# <NOT_REVIEWED>
"""A named Python run carried by nothing but a command's streams.

Any backend can run one, since all it does is exec fairlib's worker with a frame on
standard input and hand back standard output. So the frame, the bounds it holds, the
rules a reply meets and what the frames come to are written here once, and no backend
writes them again. ManagedWorkspace.run_entry_point is the one caller.

Everything the worker wrote is untrusted. Its frames are never output: they stay out of
every partial output and every text here. What the entry point printed lands on the
worker's standard error, so a run has one merged output stream. Bytes on the stream that
the worker did not write are refused once the run has ended.

The CPU, memory and file bounds cross in the frame alone. The worker sets them once it
has started, so its own startup is not charged to them and a bound smaller than an
interpreter's startup comes back as that bound rather than as a dead interpreter. The
wall clock and the output bound are both the backend's and the frame's, the task bound
the backend's alone, whose word stands for it and for the group a run leads.
"""

from __future__ import annotations

import importlib.util
import json
import os
import signal
import sys
from dataclasses import replace
from importlib.machinery import ModuleSpec
from typing import Mapping, NoReturn, Optional, Sequence

from fairlib.core import config
from fairlib.core import sandbox_worker as protocol
from fairlib.core.bounded_io import (
    MAX_REPLY_BYTES,
    MAX_REPLY_FRAMES,
    ReplyPump,
    ReplyReader,
)
from fairlib.core.errors import (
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
    optional_int,
)
from fairlib.core.sandbox import (
    BOUNDED_TOOL_ENTRY_POINT,
    Bound,
    BoundedResult,
    ComputeBounds,
    ExecResult,
    IsolationLevel,
    JsonValue,
    names_missing_module,
)

__all__ = [
    "StreamRun",
    "child_settings_text",
    "exit_text",
    "module_of",
    "module_spec",
    "origin_rules",
    "subject_of",
    "worker_command",
]

_ENTRY_TEXT_CHARS = 200
"""Characters of an entry point quoted in its refusal; the caller wrote it, maybe badly."""

_STDERR_EXCERPT_CHARS = 400
"""Characters of standard error a failure quotes, its tail kept."""

_MAIN_MODULE = "__main__"

_STDOUT = "stdout"
_STDERR = "stderr"

_NO_ORIGINS: Mapping[str, tuple[str, ...]] = {
    name: () for name in protocol.ORIGIN_FIELDS
}
_NO_GRANTS: Mapping[str, tuple[str, ...]] = {name: () for name in protocol.GRANT_FIELDS}

_STREAM_WORK_DIR = "/"
"""A stream worker runs where its command started and reads no work directory, though a
request must name one."""


def worker_command() -> list[str]:
    """The command that starts fairlib's worker with its reply on its standard output.

    The worker is a file of the standard library alone, started under an isolated
    interpreter.

    Raises:
        SandboxWorkerError: This interpreter does not know its own executable.
    """
    executable = sys.executable
    if not executable:
        raise SandboxWorkerError(
            "This interpreter does not know its own executable, so the bounded child "
            "cannot be started.",
            kind=SandboxWorkerError.Kind.START,
        )
    return [executable, *protocol.STREAM_WORKER_ARGUMENTS]


def child_settings_text() -> str:
    """The settings file an isolated child reads, as text, holding no key.

    The limits section is this process's own, so the child enforces what the agent
    enforces. The model and key sections are empty: settings need them present, and
    the child never calls a model.
    """
    document = {
        "api_keys": {},
        "models": {},
        "default_model": "",
        "limits": config.settings.limits.model_dump(mode="json"),
    }
    return json.dumps(document, allow_nan=False, sort_keys=True)


def subject_of(entry_point: str, label: Optional[str]) -> str:
    """What a run is called in its texts: the dispatching tool, else the entry point."""
    return f"tool {label!r}" if label is not None else entry_point


def _signal_name(number: int) -> str:
    try:
        return signal.Signals(number).name
    except ValueError:
        return "an unnamed signal"


def exit_text(status: Optional[int]) -> str:
    """How a run's leader ended, in words."""
    if status is None:
        return "its exit status is unknown"
    if status < 0:
        return f"it was killed by signal {-status} ({_signal_name(-status)})"
    return f"it exited with code {status}"


def module_of(entry_point: object) -> str:
    """Refuse an entry point no child could run; return its module's name.

    Looking a dotted name up imports its parent packages in this process, which is
    acceptable only because an entry point is a constant its caller wrote, never text
    from a model or a tool input.

    Raises:
        SandboxWorkerError: The entry point is malformed, names the main module, or
            names a module that cannot be found.
    """
    if (
        type(entry_point) is not str
        or protocol.ENTRY_POINT_PATTERN.fullmatch(entry_point) is None
    ):
        raise SandboxWorkerError(
            "A bounded entry point must be of the form package.module:function; "
            f"got {bounded(repr(entry_point), _ENTRY_TEXT_CHARS)}.",
            kind=SandboxWorkerError.Kind.ENTRY_POINT,
        )
    module = entry_point.partition(":")[0]
    if module == _MAIN_MODULE or module.startswith(_MAIN_MODULE + "."):
        raise SandboxWorkerError(
            f"{entry_point} names the {_MAIN_MODULE} module, which the bounded "
            "child cannot import. Move the function into an installed package.",
            kind=SandboxWorkerError.Kind.ENTRY_POINT,
        )
    module_spec(module, entry_point)
    return module


def module_spec(module: str, subject: str) -> ModuleSpec:
    """The import spec of module, which subject needs; refused when there is none."""
    try:
        spec = importlib.util.find_spec(module)
    except Exception as exc:  # the parent packages' imports are the caller's code
        if not names_missing_module(exc, module):
            raise SandboxWorkerError(
                f"The module of {subject} could not be looked up: "
                f"{exception_type_name(exc)}: {exception_text(exc)}",
                kind=SandboxWorkerError.Kind.ENTRY_POINT,
            ) from exc
        spec = None
    if spec is None:
        raise SandboxWorkerError(
            f"The module of {subject} cannot be found. A bounded entry "
            "point must live in an installed package.",
            kind=SandboxWorkerError.Kind.ENTRY_POINT,
        )
    return spec


def _locations(spec: ModuleSpec) -> list[str]:
    found = spec.submodule_search_locations
    return [] if found is None else [path for path in found if type(path) is str]


def _file_of(spec: ModuleSpec, subject: str) -> str:
    if not spec.has_location or type(spec.origin) is not str:
        raise SandboxWorkerError(
            f"The module {spec.name} of {subject} has no file an isolated child "
            "could be granted.",
            kind=SandboxWorkerError.Kind.ENTRY_POINT,
        )
    return os.path.abspath(spec.origin)


def origin_rules(modules: Sequence[str], subject: str) -> dict[str, tuple[str, ...]]:
    """What an isolated child may read of the modules it runs, by rule kind, as named.

    A plain top-level module is its own file, and its directory's names so the import
    can find it; a file beside it stays closed. A package, or a module inside one, is
    the package's directories, read whole. Each package that encloses it contributes
    its __init__ file and its directories' names, and the directory holding the
    top-level package contributes its names, so the import resolves every level without
    granting any other file on the way.
    """
    read_dirs: list[str] = []
    read_files: list[str] = []
    list_dirs: list[str] = []
    for module in modules:
        spec = module_spec(module, subject)
        parts = module.split(".")
        if spec.submodule_search_locations is not None:
            holder = len(parts)
            read_dirs += _locations(spec)
        elif len(parts) == 1:
            origin = _file_of(spec, subject)
            read_files.append(origin)
            list_dirs.append(os.path.dirname(origin))
            continue
        else:
            holder = len(parts) - 1
            read_dirs += _locations(module_spec(".".join(parts[:holder]), subject))
        for depth in range(1, holder):
            enclosing = module_spec(".".join(parts[:depth]), subject)
            if enclosing.has_location and type(enclosing.origin) is str:
                read_files.append(os.path.abspath(enclosing.origin))
            list_dirs += _locations(enclosing)
        top = module_spec(parts[0], subject)
        list_dirs += [os.path.dirname(path) for path in _locations(top)]
    return {
        protocol.FIELD_READ_DIRS: tuple(os.path.abspath(p) for p in read_dirs),
        protocol.FIELD_READ_FILES: tuple(read_files),
        protocol.FIELD_LIST_DIRS: tuple(os.path.abspath(p) for p in list_dirs),
    }


class StreamRun:
    """One named run's frame, and the verdict on what came back for it.

    The settings it reads are taken once, when it is built: kill_grace_seconds and
    max_result_chars go in the frame, reply_bytes is the stdout cap and the cap the
    frames are read under, and request_bytes holds the frame.

    Args:
        entry_point: The package.module:function to run, already checked by module_of.
        arguments: Its keyword arguments, as plain JSON data.
        bounds: The effective bounds, clamped once by the caller.
        required: The level the run needs.
        subject: What the run is called in its texts.
    """

    def __init__(
        self,
        entry_point: str,
        arguments: Mapping[str, JsonValue],
        bounds: ComputeBounds,
        required: IsolationLevel,
        subject: str,
    ) -> None:
        self._entry_point = entry_point
        self._arguments = arguments
        self._bounds = bounds
        self._required = required
        self._subject = subject
        self._grace_seconds = limit_float("limits", "compute", "kill_grace_seconds")
        self._reply_bytes = limit("limits", "compute", "reply_bytes")
        self._request_bytes = limit("limits", "compute", "request_bytes")
        self._text_chars = limit("limits", "observation", "max_result_chars")

    @property
    def stdout_cap(self) -> int:
        """The cap on the stream that holds the frames: the most a reply may hold.

        It is one past the reply's own cap when the output bound is that same number,
        so a tripped cap always says which stream tripped it. The reply is still read
        under its own cap, so that extra byte is refused there.
        """
        cap = self._reply_bytes
        ceiling = MAX_REPLY_BYTES if cap == 0 or cap > MAX_REPLY_BYTES else cap
        return ceiling + 1 if self._bounds.output_bytes == ceiling else ceiling

    def limits(self) -> ComputeBounds:
        """The bounds the backend holds; the frame holds the CPU, memory and file bounds."""
        return replace(self._bounds, cpu_seconds=0, memory_bytes=0, file_bytes=0)

    def frame(self) -> bytes:
        """Encode the request, or refuse one the worker could not take.

        Raises:
            SandboxWorkerError: The arguments are not plain JSON data, or the frame is
                over limits.compute.request_bytes or what the worker reads, or the
                settings cannot be written as JSON.
        """
        arguments = self._arguments
        if not isinstance(arguments, Mapping) or any(
            type(name) is not str for name in arguments
        ):
            raise SandboxWorkerError(
                f"The arguments of {self._subject} are not plain JSON data: "
                "they are not a mapping with text names.",
                kind=SandboxWorkerError.Kind.REQUEST,
            )
        frame = protocol.encode_frame(
            protocol.build_request(
                entry_point=self._entry_point,
                arguments=arguments,
                cpu_seconds=self._bounds.cpu_seconds,
                memory_bytes=self._bounds.memory_bytes,
                wall_seconds=self._bounds.wall_seconds,
                output_bytes=self._bounds.output_bytes,
                file_bytes=self._bounds.file_bytes,
                max_tasks=0,
                kill_grace_seconds=self._grace_seconds,
                int_max_str_digits=sys.get_int_max_str_digits(),
                text_chars=self._text_chars,
                origins=_NO_ORIGINS,
                grants=_NO_GRANTS,
                required=self._required.value,
                collect_artifacts=self._entry_point != BOUNDED_TOOL_ENTRY_POINT,
                result_fd=None,
                work_dir=_STREAM_WORK_DIR,
                settings_text=self._settings_text(),
            )
        )
        if frame is None:
            raise SandboxWorkerError(
                f"The arguments of {self._subject} are not plain JSON data "
                "that fits one request.",
                kind=SandboxWorkerError.Kind.REQUEST,
            )
        cap = self._request_bytes
        if cap != 0 and len(frame) > cap:
            raise SandboxWorkerError(
                f"The request for {self._subject} is {len(frame)} bytes, over "
                f"the cap of {cap} (limits.compute.request_bytes).",
                kind=SandboxWorkerError.Kind.REQUEST,
            )
        longest = protocol.MAX_REQUEST_BYTES
        if len(frame) - protocol.PREFIX_DIGITS > longest:
            raise SandboxWorkerError(
                f"The request for {self._subject} is longer than the "
                f"{longest} bytes the bounded child reads.",
                kind=SandboxWorkerError.Kind.REQUEST,
            )
        return frame

    def _settings_text(self) -> Optional[str]:
        if self._required is not IsolationLevel.ISOLATED:
            return None
        try:
            return child_settings_text()
        except ValueError as exc:
            raise SandboxWorkerError(
                f"The settings of {self._subject}'s isolated child could not be "
                f"written as JSON: {exception_text(exc)}",
                kind=SandboxWorkerError.Kind.INTERNAL,
            ) from exc

    def tripped(self, error: ResourceBoundExceededError) -> FairlibError:
        """What an output bound the backend raised comes to: never the frames it kept."""
        if error.bound is Bound.OUTPUT and error.limit == self.stdout_cap:
            over = ReplyPump(-1, self._reply_bytes).over_cap()
            return self._refused(f"{over}. Its process group was killed")
        return self._clean(error, error.stderr)

    def result(self, answer: ExecResult) -> BoundedResult:
        """Return what the frames come to, or raise the typed error they amount to.

        What the backend saw comes first, then how the leader died, then what the
        worker said, as a result frame is believed only from a run nothing stopped.

        Raises:
            ResourceBoundExceededError: A bound stopped the run; its partial output
                holds what the run printed and no frame.
            SandboxUnavailableError: The worker could not seal its descriptors, or an
                isolated run does not attest a cleared dumpable flag.
            SandboxWorkerError: The reply broke the protocol, the child died, or it
                reported a failure status.
        """
        status = answer.exit_code
        bound = self._bound_that_ended(answer)
        if bound is not None:
            raise bound
        if _STDOUT in answer.truncated:
            raise self._refused(
                f"the backend kept only {len(answer.stdout)} bytes of it, so it was cut"
            )
        if status is not None and status < 0:
            raise self._died(answer, f"{exit_text(status)} and gave no usable result")
        pump = ReplyPump(-1, self._reply_bytes)
        pump.absorb(answer.stdout)
        if pump.problem is not None:
            raise self._refused(pump.problem)
        pump.finish()
        frames = pump.frames
        if pump.problem is not None:
            # Past a whole reply the cut frame is bytes the worker did not write.
            if len(frames) >= MAX_REPLY_FRAMES:
                raise self._refused(pump.problem)
            raise self._died(answer, f"{pump.problem}; {exit_text(status)}")
        if not frames:
            raise self._died(answer, f"{exit_text(status)} and wrote no reply")
        reader = ReplyReader(
            self._subject,
            replace(self._bounds, max_tasks=0),
            self._required,
            self._text_chars,
            None,
        )
        if len(frames) == 1:
            self._judge_lone(reader, frames[0], answer)
        return self._judge_whole(reader, frames, answer)

    def _judge_whole(
        self,
        reader: ReplyReader,
        frames: Sequence[Mapping[str, object]],
        answer: ExecResult,
    ) -> BoundedResult:
        """Read the two frames of a run that reached its entry point's import."""
        status = answer.exit_code
        self._read_handshake(reader, frames[0])
        verdict = reader.status(frames[1])
        if verdict not in (protocol.STATUS_OK, protocol.STATUS_RAISED):
            raise self._with_partial_output(reader.failure(verdict, frames[1]), answer)
        if status != protocol.EXIT_CODES[verdict]:
            raise self._died(
                answer,
                f"its result says {verdict} but {exit_text(status)}, so the result "
                "is not believed",
            )
        raised = None
        value: JsonValue = None
        if verdict == protocol.STATUS_RAISED:
            raised = reader.raised(frames[1])
        else:
            value = reader.value(frames[1])
        return BoundedResult(
            value=value,
            raised=raised,
            stdout="",
            stderr=_text(answer.stderr),
            truncated=answer.truncated & {_STDERR},
            isolation=answer.level,
            exit_status=status,
            duration_seconds=answer.duration_seconds,
            artifacts=reader.artifacts(frames[1]),
        )

    def _judge_lone(
        self, reader: ReplyReader, frame: Mapping[str, object], answer: ExecResult
    ) -> NoReturn:
        """One frame alone is a failure before the handshake, or a death after it."""
        if frame.get(protocol.FIELD_FRAME) == protocol.FRAME_HANDSHAKE:
            self._read_handshake(reader, frame)
            raise self._died(
                answer, f"{exit_text(answer.exit_code)} and wrote no result"
            )
        verdict = reader.status(frame)
        if verdict in (protocol.STATUS_OK, protocol.STATUS_RAISED):
            raise self._died(answer, "its result came with no handshake before it")
        if verdict == protocol.STATUS_SEAL_FAILED:
            raise reader.seal_refusal(frame)
        raise self._with_partial_output(reader.failure(verdict, frame), answer)

    def _read_handshake(self, reader: ReplyReader, frame: Mapping[str, object]) -> None:
        """Check the handshake, and at the isolated level the dumpable flag it attests."""
        reader.handshake(frame)
        if self._required is not IsolationLevel.ISOLATED:
            return
        flag = optional_int(frame.get(protocol.FIELD_DUMPABLE))
        if flag != 0:
            shown = "no flag" if flag is None else f"a flag of {flag}"
            raise SandboxUnavailableError(
                f"The bounded child running {self._subject} attests {shown} for its "
                f"dumpable state at the {self._required.value} level, where only a "
                "cleared one runs a Python tool, so its result is refused.",
                required=self._required,
                available=frozenset(),
            )

    def _bound_that_ended(
        self, answer: ExecResult
    ) -> Optional[ResourceBoundExceededError]:
        """The bound the answer shows ended the run; None when none did."""
        bounds = self._bounds
        status = answer.exit_code
        if answer.timed_out or self._backstop_ended_it(answer):
            return self._tripped(answer, Bound.WALL, bounds.wall_seconds, "seconds")
        if bounds.cpu_seconds != 0 and status == -signal.SIGXCPU:
            return self._tripped(answer, Bound.CPU, bounds.cpu_seconds, "seconds")
        if bounds.file_bytes != 0 and status == -signal.SIGXFSZ:
            return self._tripped(answer, Bound.FILE_SIZE, bounds.file_bytes, "bytes")
        return None

    def _backstop_ended_it(self, answer: ExecResult) -> bool:
        """Whether the worker's own wall-clock timer ended the leader.

        The timer is armed at the wall clock plus the grace and ends the leader with
        SIGALRM. A leader that dies of SIGALRM before its wall clock has passed raised
        the signal itself, and that is a failed child, never the wall bound.
        """
        wall = self._bounds.wall_seconds
        return (
            wall != 0
            and answer.exit_code == -signal.SIGALRM
            and answer.duration_seconds >= wall
        )

    def _tripped(
        self, answer: ExecResult, bound: Bound, value: float, unit: str
    ) -> ResourceBoundExceededError:
        reached = (
            f"reached its {bound.value} bound of {value} {unit}"
            if value != 0
            else f"ran out its backend's own clock, with no {bound.value} bound set"
        )
        return ResourceBoundExceededError(
            f"The bounded run of {self._subject} {reached}; its process group was "
            "killed.",
            bound=bound,
            limit=value,
            stdout="",
            stderr=_text(answer.stderr),
            output_bytes=self._bounds.output_bytes,
        )

    def _clean(
        self, error: ResourceBoundExceededError, stderr: Optional[str]
    ) -> ResourceBoundExceededError:
        """The same bound error with the partial output a named run may show."""
        return ResourceBoundExceededError(
            str(error),
            bound=error.bound,
            limit=error.limit,
            stdout="",
            stderr=stderr,
            output_bytes=self._bounds.output_bytes,
        )

    def _with_partial_output(
        self, error: FairlibError, answer: ExecResult
    ) -> FairlibError:
        """The worker's reported failure, a bound error given what the run printed."""
        if type(error) is not ResourceBoundExceededError:
            return error
        return self._clean(error, _text(answer.stderr))

    def _refused(self, reason: str) -> SandboxWorkerError:
        return SandboxWorkerError(
            f"The bounded child's reply to {self._subject} was refused: {reason}.",
            kind=SandboxWorkerError.Kind.BAD_REPLY,
        )

    def _died(self, answer: ExecResult, how: str) -> SandboxWorkerError:
        excerpt = ""
        if answer.stderr:
            tail = _text(answer.stderr)[-_STDERR_EXCERPT_CHARS:]
            excerpt = f" Its standard error ends: {tail!r}"
        return SandboxWorkerError(
            f"The bounded child running {self._subject} failed: {how}.{excerpt}",
            kind=SandboxWorkerError.Kind.DIED,
        )


def _text(data: bytes) -> str:
    return data.decode("utf-8", errors="replace")
