# <NOT_REVIEWED>
"""Reading and writing the pipes between a bounded child and its parent.

The parent of a bounded run holds four pipes to the child: the request
pipe it writes, the child's two output streams, and the reply pipe. Each
pump here moves bytes through one of them without ever blocking, so one
loop can serve all four, and each reading pump stops at a byte budget, so
nothing the child writes can grow the parent's memory past what was
configured. The descriptors a pump is given are already non-blocking; the
pumps never open or close one.

Whatever the child writes is untrusted. The pumps only count and keep
bytes, and the reply's frames are decoded by the protocol's own decoder,
which never raises. ReplyReader then judges the decoded frames: every
field is checked for its exact type, child-supplied text is rendered as
plain bounded text, and every error is built here, never taken from the
child.
"""

import io
import os
from typing import Mapping, Optional

from fairlib.core import sandbox_worker as protocol
from fairlib.core.errors import (
    FairlibError,
    GrantKind,
    ResourceBoundExceededError,
    SandboxUnavailableError,
    SandboxWorkerError,
    ToolInvocationError,
)
from fairlib.core.limits import (
    bounded,
    exact_str,
    exception_text,
    exception_type_name,
    optional_int,
    optional_str,
)
from fairlib.core.sandbox import (
    Bound,
    ComputeBounds,
    DeniedGrant,
    IsolationLevel,
    JsonValue,
    RaisedInChild,
    is_json_value,
    is_plain_name,
    isolation_satisfies,
)
from fairlib.core.sandbox_worker import (
    FRAME_ERROR_TOO_LARGE,
    READ_CHUNK_BYTES,
    FrameDecoder,
    decode_artifact,
)

__all__ = [
    "DRAIN_BYTES",
    "MAX_REPLY_BYTES",
    "MAX_REPLY_FRAMES",
    "MAX_REPLY_NODES",
    "OutputPump",
    "ReplyPump",
    "ReplyReader",
    "RequestPump",
]

DRAIN_BYTES = 1 << 20
"""The most a drain takes from one pipe after the child's group was killed.

A drain collects what a finished child left in a pipe. This is the largest
buffer an unprivileged process can give a pipe under the kernel's default
ceiling, so a drain of this size takes everything that can be waiting, and
a writer that left the group and outlived the kill cannot keep the drain
reading for as long as it cares to write."""

MAX_REPLY_FRAMES = 2
"""A reply is a handshake frame and a result frame, and nothing after them."""

MAX_REPLY_BYTES = 64 << 20
"""The most any reply may hold, whatever limits.compute.reply_bytes says.

A protocol ceiling, not a policy: the reply is read into the parent's
memory, so without one a child could grow the parent without limit while
reply_bytes is 0. It sits well above the largest reply a run is expected
to write, a rendered image with its framing included, so a reply over it
is a child that misbehaved and is refused as a failed run, never as a
tripped bound. A reply_bytes setting of 0, or one above this ceiling, is
held to it."""

MAX_REPLY_NODES = 1 << 20
"""The most lists, objects and members one reply frame may hold.

A protocol ceiling beside MAX_REPLY_BYTES: a frame of empty lists expands
in the parent's memory to many times its bytes, so a frame over this count
is refused before it is parsed, as a failed run. The files a result
carries travel as base64 text and do not count against it; a result value
of more than about a million items does, and is refused."""


def _read_available(fd: int, want: int, channel: str) -> Optional[bytes]:
    """Read up to want bytes without blocking.

    Returns None when nothing is waiting, and empty bytes at the end of the
    stream.
    """
    try:
        return os.read(fd, want)
    except BlockingIOError:
        return None
    except OSError as exc:
        raise SandboxWorkerError(
            f"Reading the bounded child's {channel} failed: "
            f"{exception_type_name(exc)}: {exception_text(exc)}",
            kind=SandboxWorkerError.Kind.START,
        ) from exc


class RequestPump:
    """Writes the request frame to the child a piece at a time, never blocking.

    A child that stopped reading, or never started, leaves the pump
    unfinished and the parent free to reach its deadline. A child that
    closed its end, or died, ends the pump without an error: what that
    means is for the child's exit to say.
    """

    def __init__(self, fd: int, frame: bytes) -> None:
        self._fd = fd
        self._unsent = memoryview(frame)

    @property
    def done(self) -> bool:
        """True when nothing is left to write."""
        return len(self._unsent) == 0

    def pump(self) -> None:
        """Write as much of the frame as the pipe takes now."""
        if self.done:
            return
        try:
            sent = os.write(self._fd, self._unsent)
        except BlockingIOError:
            return
        except BrokenPipeError:
            self._unsent = self._unsent[len(self._unsent) :]
            return
        except OSError as exc:
            raise SandboxWorkerError(
                "Writing the request to the bounded child failed: "
                f"{exception_type_name(exc)}: {exception_text(exc)}",
                kind=SandboxWorkerError.Kind.START,
            ) from exc
        self._unsent = self._unsent[sent:]


class OutputPump:
    """Keeps one output stream of the child, up to a byte cap.

    A cap of 0 means unlimited. Each read asks for no more than one byte
    past the cap; that byte is how a stream over its budget is told from
    one that ended exactly at it, and it is dropped, so the bytes kept are
    never more than the cap. head, when not 0, is the most a stream with no
    cap keeps: what follows is read and dropped, and cut says so.
    """

    def __init__(self, fd: int, name: str, cap: int, head: int = 0) -> None:
        self.fd = fd
        self.name = name
        self._cap = cap
        self._head = head
        self._kept = io.BytesIO()
        self._ended = False
        self._over_budget = False
        self._drain_cut = False

    @property
    def over_budget(self) -> bool:
        """True when the stream held more than its cap."""
        return self._over_budget

    @property
    def cut(self) -> bool:
        """True when the bytes kept are not the whole stream."""
        return self._over_budget or self._drain_cut

    @property
    def finished(self) -> bool:
        """True when the stream ended or went over its budget."""
        return self._ended or self._over_budget

    @property
    def kept_bytes(self) -> int:
        """The number of bytes kept."""
        return self._kept.tell()

    def data(self) -> bytes:
        """The bytes kept, shared with the buffer rather than copied from it.

        Call it once the stream is finished, since a write after it copies the
        whole buffer.
        """
        return self._kept.getvalue()

    def text(self) -> str:
        """The bytes kept, as text; a byte that is not UTF-8 is replaced.

        Call it once the stream is finished, since a write after it copies the
        whole buffer.
        """
        return self._kept.getvalue().decode("utf-8", errors="replace")

    def pump(self) -> int:
        """Read once; return the number of bytes that arrived."""
        return self._take(READ_CHUNK_BYTES)

    def drain(self) -> None:
        """Take what is waiting in the pipe now, up to DRAIN_BYTES, without blocking."""
        allowance = DRAIN_BYTES
        while allowance > 0 and not self.finished:
            arrived = self._take(min(READ_CHUNK_BYTES, allowance))
            if arrived == 0:
                return
            allowance -= arrived
        if not self.finished and _read_available(self.fd, 1, self.name):
            self._drain_cut = True

    def _take(self, most: int) -> int:
        if self.finished:
            return 0
        want = most
        if self._cap != 0:
            want = min(most, self._cap + 1 - self.kept_bytes)
        chunk = _read_available(self.fd, want, self.name)
        if chunk is None:
            return 0
        if not chunk:
            self._ended = True
            return 0
        self._kept.write(chunk)
        if self._cap != 0 and self.kept_bytes > self._cap:
            self._keep_only(self._cap)
            self._over_budget = True
        elif self._cap == 0 and self._head != 0 and self.kept_bytes > self._head:
            self._keep_only(self._head)
            self._drain_cut = True
        return len(chunk)

    def _keep_only(self, size: int) -> None:
        self._kept.seek(size)
        self._kept.truncate()


class ReplyPump:
    """Reads the child's reply frames under the reply cap.

    The cap counts every byte of the reply, both frames and their length
    prefixes. The configured cap is limits.compute.reply_bytes, and the
    protocol's MAX_REPLY_BYTES holds it: a cap of 0, or one above that
    ceiling, is the ceiling. A frame whose stated length is over the cap
    is refused when its prefix arrives, before any of it is buffered, and a
    frame that holds more than MAX_REPLY_NODES values before it is parsed. The
    first thing wrong with the stream is kept as problem and is final:
    nothing is read afterwards. A reply that arrived some other way, on a
    command's standard output, is given to absorb, and fd is then never read.
    """

    def __init__(self, fd: int, cap: int) -> None:
        self.fd = fd
        ceiling = MAX_REPLY_BYTES
        self._at_ceiling = cap == 0 or cap > ceiling
        self._cap = ceiling if self._at_ceiling else cap
        self._decoder = FrameDecoder(self._cap, max_nodes=MAX_REPLY_NODES)
        self._frames: list[dict[str, object]] = []
        self._received = 0
        self._ended = False
        self._problem: Optional[str] = None

    @property
    def frames(self) -> list[dict[str, object]]:
        """The frames decoded so far, in order."""
        return list(self._frames)

    @property
    def problem(self) -> Optional[str]:
        """Why the reply stream is refused; None while it is well formed."""
        return self._problem

    @property
    def finished(self) -> bool:
        """True when the stream ended or was refused."""
        return self._ended or self._problem is not None

    def pump(self) -> int:
        """Read once; return the number of bytes that arrived."""
        return self._take(READ_CHUNK_BYTES)

    def drain(self) -> None:
        """Take what is waiting in the pipe now, up to DRAIN_BYTES, without blocking."""
        allowance = DRAIN_BYTES
        while allowance > 0 and not self.finished:
            arrived = self._take(min(READ_CHUNK_BYTES, allowance))
            if arrived == 0:
                return
            allowance -= arrived

    def finish(self) -> None:
        """Judge the stream as ended: a frame cut short is a problem."""
        if self._problem is None:
            error = self._decoder.finish()
            if error is not None:
                self._problem = f"the reply is malformed ({error})"

    def _take(self, most: int) -> int:
        if self.finished:
            return 0
        want = min(most, self._cap + 1 - self._received)
        chunk = _read_available(self.fd, want, "reply")
        if chunk is None:
            return 0
        if not chunk:
            self._ended = True
            return 0
        return self.absorb(chunk)

    def absorb(self, chunk: bytes) -> int:
        """Judge bytes of the reply that already arrived; return how many they are."""
        if self.finished:
            return 0
        self._received += len(chunk)
        if self._received > self._cap:
            self._problem = self.over_cap()
            return len(chunk)
        self._frames.extend(self._decoder.feed(chunk))
        error = self._decoder.error
        if error == FRAME_ERROR_TOO_LARGE:
            self._problem = self.over_cap()
        elif error == protocol.FRAME_ERROR_TOO_COMPLEX:
            self._problem = (
                f"the reply is {error}: a frame holds more than {MAX_REPLY_NODES} "
                "lists, objects and members, the protocol's ceiling"
            )
        elif error is not None:
            self._problem = f"the reply is malformed ({error})"
        elif len(self._frames) > MAX_REPLY_FRAMES:
            self._problem = f"the reply holds more than {MAX_REPLY_FRAMES} frames"
        return len(chunk)

    def over_cap(self) -> str:
        """The words for a reply over this pump's cap."""
        if self._at_ceiling:
            return (
                f"the reply is over the protocol's ceiling of {self._cap} bytes, "
                "which holds whatever limits.compute.reply_bytes says"
            )
        return (
            f"the reply is over the cap of {self._cap} bytes "
            "(limits.compute.reply_bytes)"
        )


_LOAD_FAILURE_TYPE_NAMES: frozenset[str] = frozenset(
    {"ImportError", "ModuleNotFoundError", "OSError"}
)
"""What an extension module's import and a library's load raise by name."""

_LOAD_FAILURE_STATUSES: frozenset[str] = frozenset(
    {protocol.STATUS_NOT_IMPORTABLE, protocol.STATUS_INTERNAL}
)
"""The statuses that carry the library note: not_importable, the entry
point's module did not import, and internal, any failure of the child
itself, fairlib's own import among them."""


_KIND_OF_STATUS: Mapping[str, SandboxWorkerError.Kind] = {
    protocol.STATUS_BAD_REQUEST: SandboxWorkerError.Kind.REQUEST,
    protocol.STATUS_NOT_IMPORTABLE: SandboxWorkerError.Kind.ENTRY_POINT,
    protocol.STATUS_NOT_REGISTERED: SandboxWorkerError.Kind.ENTRY_POINT,
    protocol.STATUS_INTERNAL: SandboxWorkerError.Kind.INTERNAL,
    protocol.STATUS_NOT_RUNNABLE: SandboxWorkerError.Kind.START,
}
"""The kind of a failure status the child reported, where a kind names it;
every other failure status is CHILD_STATUS."""


class ReplyReader:
    """Reads the child's frames as untrusted data and says what they amount to.

    A handshake that attests a library_refusal, why the isolated child was
    granted no directory for its interpreter's loader, has the reason named
    on a raised ImportError, ModuleNotFoundError or OSError and on the
    not_importable and internal statuses, whatever the internal failure.
    No other raise, status or completed run carries it. The note is bounded
    on its own and lies outside text_chars, which bounds the child's text.
    pid is the process the parent started, and None when a backend started it:
    which process that is, and the group it leads, are then the backend's word.
    """

    def __init__(
        self,
        entry_point: str,
        bounds: ComputeBounds,
        required: IsolationLevel,
        text_chars: int,
        pid: Optional[int],
    ) -> None:
        self._entry_point = entry_point
        self._bounds = bounds
        self._required = required
        self._text_chars = text_chars
        self._pid = pid
        self._library_note = ""

    def _refuse(self, reason: str) -> SandboxWorkerError:
        return SandboxWorkerError(
            f"The bounded child's reply to {self._entry_point} was refused: {reason}.",
            kind=SandboxWorkerError.Kind.BAD_REPLY,
        )

    def handshake(self, frame: Mapping[str, object]) -> IsolationLevel:
        """Check the handshake and return the isolation level it attests."""
        if frame.get(protocol.FIELD_FRAME) != protocol.FRAME_HANDSHAKE:
            raise self._refuse("its first frame is not the handshake")
        version = optional_int(frame.get(protocol.FIELD_PROTOCOL))
        if version != protocol.PROTOCOL_VERSION:
            raise self._refuse(
                f"the handshake is not protocol version {protocol.PROTOCOL_VERSION}"
            )
        if self._pid is not None:
            if frame.get(protocol.FIELD_GROUP_LEADER) is not True:
                raise self._refuse(
                    "the child does not lead its process group, so the group "
                    "cannot be killed as one"
                )
            if optional_int(frame.get(protocol.FIELD_PID)) != self._pid:
                raise self._refuse("the handshake names another process")
        self._check_memory(frame)
        self._check_file_size(frame)
        self._check_tasks(frame)
        level = self._level(frame.get(protocol.FIELD_ISOLATION))
        self._library_note = self._note_of(frame.get(protocol.FIELD_LIBRARY_REFUSAL))
        return level

    def _note_of(self, reason: object) -> str:
        """The note a load failure carries for a handshake's library_refusal."""
        if reason is None:
            return ""
        text = optional_str(reason)
        if text is None:
            raise self._refuse("the handshake's library_refusal is not text")
        return (
            " The isolated child was not granted its interpreter's loader "
            "directory, so a library an extension module loads may not have "
            "been readable: "
            f"{bounded(exact_str(text), protocol.LIBRARY_REFUSAL_CHARS)}"
        )

    def _check_memory(self, frame: Mapping[str, object]) -> None:
        wanted = self._bounds.memory_bytes
        if wanted == 0:
            return
        applied = optional_int(frame.get(protocol.FIELD_ADDRESS_SPACE_BYTES))
        if applied is None or not 0 <= applied <= wanted:
            raise self._refuse(
                f"a memory bound of {wanted} bytes was asked for and the "
                "handshake does not attest an address-space limit within it"
            )

    def _check_file_size(self, frame: Mapping[str, object]) -> None:
        wanted = self._bounds.file_bytes
        if wanted == 0:
            return
        applied = optional_int(frame.get(protocol.FIELD_FILE_SIZE_BYTES))
        if applied is None or not 0 <= applied <= wanted:
            raise self._refuse(
                f"a file size bound of {wanted} bytes was asked for and the "
                "handshake does not attest a file-size limit within it"
            )

    def _check_tasks(self, frame: Mapping[str, object]) -> None:
        wanted = self._bounds.max_tasks
        if wanted == 0:
            return
        applied = optional_int(frame.get(protocol.FIELD_TASKS_MAX))
        if applied is None or not 0 < applied <= wanted:
            raise self._refuse(
                f"a bound of {wanted} tasks was asked for and the handshake "
                "does not attest a task limit within it"
            )

    def _level(self, claimed: object) -> IsolationLevel:
        name = optional_str(claimed)
        for level in IsolationLevel:
            if level.value == name and isolation_satisfies(level, self._required):
                return level
        raise self._refuse(
            "the handshake attests no isolation level that satisfies "
            f"{self._required.value}"
        )

    def status(self, frame: Mapping[str, object]) -> str:
        """Check that a frame is a result frame and return its status."""
        if frame.get(protocol.FIELD_FRAME) != protocol.FRAME_RESULT:
            raise self._refuse("a frame that should be the result is not one")
        status = optional_str(frame.get(protocol.FIELD_STATUS))
        if status is None or status not in protocol.STATUSES:
            raise self._refuse("the result frame carries no known status")
        return status

    def failure(self, status: str, frame: Mapping[str, object]) -> FairlibError:
        """The error a status other than ok or raised amounts to."""
        if status == protocol.STATUS_MEMORY and self._bounds.memory_bytes != 0:
            return ResourceBoundExceededError(
                f"The bounded run of {self._entry_point} reached its memory "
                f"bound of {self._bounds.memory_bytes} bytes.",
                bound=Bound.MEMORY,
                limit=self._bounds.memory_bytes,
            )
        text = self._text(frame.get(protocol.FIELD_TEXT))
        if status in _LOAD_FAILURE_STATUSES:
            text += self._library_note
        return SandboxWorkerError(
            f"The bounded child did not complete {self._entry_point}: {status}: {text}",
            kind=_KIND_OF_STATUS.get(status, SandboxWorkerError.Kind.CHILD_STATUS),
        )

    def confinement_refusal(
        self, frame: Mapping[str, object], available: frozenset[IsolationLevel]
    ) -> SandboxUnavailableError:
        """The refusal an isolated run's isolation_failed result amounts to.

        Called for a result written before the handshake, when only the
        child's own code has run, so the reason it gives is the host's: the
        isolated level cannot be reached here, and the run is refused as one
        the host cannot give rather than failed.
        """
        text = self._text(frame.get(protocol.FIELD_TEXT))
        return SandboxUnavailableError(
            f"The bounded child running {self._entry_point} could not reach the "
            f"{self._required.value} level and refused the run before its entry "
            f"point was imported: {text}",
            required=self._required,
            available=available,
        )

    def seal_refusal(self, frame: Mapping[str, object]) -> SandboxUnavailableError:
        """The refusal a seal_failed result amounts to, at whatever level the run required.

        Called for a result written before the handshake: the child could
        not mark its descriptors close-on-exec, neither by close_range nor by
        walking /proc/self/fd, so no level is reachable on this host and the
        set of available levels is empty.
        """
        text = self._text(frame.get(protocol.FIELD_TEXT))
        return SandboxUnavailableError(
            f"The bounded child running {self._entry_point} could not mark its "
            "descriptors close-on-exec, which every level needs, and refused the "
            f"run before its entry point was imported: {text}",
            required=self._required,
            available=frozenset(),
        )

    def value(self, frame: Mapping[str, object]) -> JsonValue:
        """The value of an ok result."""
        if protocol.FIELD_VALUE not in frame:
            raise self._refuse("an ok result carries no value")
        value = frame[protocol.FIELD_VALUE]
        if not is_json_value(value):
            raise self._refuse("an ok result's value is not plain JSON data")
        return value

    def artifacts(self, frame: Mapping[str, object]) -> dict[str, bytes]:
        """The files an ok or raised result carries, by plain file name.

        Absent means none. Each name must be a plain file name and each
        content base64 text; anything else refuses the reply, since the
        worker never writes it.
        """
        if protocol.FIELD_ARTIFACTS not in frame:
            return {}
        carried = frame[protocol.FIELD_ARTIFACTS]
        if type(carried) is not dict:
            raise self._refuse("a result's artifacts are not an object")
        artifacts: dict[str, bytes] = {}
        for name, text in carried.items():
            if not is_plain_name(name):
                raise self._refuse(
                    "a result names an artifact that is not a plain file name"
                )
            content = decode_artifact(text)
            if content is None:
                raise self._refuse(
                    "a result carries an artifact that is not base64 text"
                )
            artifacts[name] = content
        return artifacts

    def raised(self, frame: Mapping[str, object]) -> RaisedInChild:
        """What a raised result says the entry point raised."""
        raised = frame.get(protocol.FIELD_RAISED)
        if type(raised) is not dict:
            raise self._refuse("a raised result does not say what was raised")
        name = optional_str(raised.get(protocol.FIELD_TYPE_NAME))
        text = optional_str(raised.get(protocol.FIELD_TEXT))
        if name is None or text is None:
            raise self._refuse("a raised result's type name or text is not text")
        kind: Optional[str] = None
        if protocol.FIELD_KIND in raised:
            kind = optional_str(raised.get(protocol.FIELD_KIND))
            if kind is None:
                raise self._refuse("a raised result's kind is not text")
            kind = self._text(kind)
        denied: Optional[DeniedGrant] = None
        if protocol.FIELD_DENIED in raised:
            denied = self._denied(raised.get(protocol.FIELD_DENIED), kind)
        text = self._text(text)
        if exact_str(name) in _LOAD_FAILURE_TYPE_NAMES:
            text += self._library_note
        return RaisedInChild(
            type_name=self._text(name), text=text, kind=kind, denied=denied
        )

    def _denied(self, value: object, kind: Optional[str]) -> DeniedGrant:
        """The grant a raised result says was denied, held to the capability_denied kind."""
        if kind != ToolInvocationError.Kind.CAPABILITY_DENIED.value:
            raise self._refuse("a raised result carries a denial without its kind")
        if type(value) is not dict:
            raise self._refuse("a raised result's denial is not an object")
        axis = optional_str(value.get(protocol.FIELD_GRANT_KIND))
        resource = optional_str(value.get(protocol.FIELD_RESOURCE))
        grant_kind = next(
            (member for member in GrantKind if member.value == axis), None
        )
        if grant_kind is None or resource is None:
            raise self._refuse(
                "a raised result's denial names no grant kind or no resource"
            )
        return DeniedGrant(grant_kind=grant_kind, resource=self._text(resource))

    def _text(self, value: object) -> str:
        text = optional_str(value)
        return bounded(exact_str("" if text is None else text), self._text_chars)
