# <NOT_REVIEWED>
# fairlib/core/sandbox_worker.py
"""The bounded child process, and the wire protocol it shares with its parent.

A backend starts this file as a script under an isolated interpreter, or
starts a launcher of its own that loads it. The child reads one request,
confines itself, says what it applied, and only then imports and calls the
entry point the request names.

The reply travels on the child's own standard output, since a backend can carry
nothing but a command's streams. The child takes standard output for itself before
it reads anything and points descriptor 1 at descriptor 2, so what the entry point,
its libraries and its children write lands on standard error and only the frames
reach the stream. Its parent closes standard input after the request, and the backend
that started it owns its group. Bytes on the stream that it did not write, from a
library at interpreter start or from an entry point that found the descriptor, are
refused by the reader when the run ends.

The level. This file confines nothing. A worker started with
BACKEND_HOLDS_LEVEL_ARGUMENT, as worker_command in core/stream_run.py starts it, was
started by a backend that reached the required level first, so the level it states is
the backend's word. A worker started without that argument has no such word to state,
so a request that requires the isolated level is refused with the isolation_failed
status. A launcher a backend owns subclasses Worker to run a command in the entry
point's place: it reads a request of its own shape, confines itself, attests on a pipe
of its own, and becomes the command. A request that names a command is refused here,
since a command's standard output is its own.

Order. The child clears its dumpable flag, pins numeric libraries to one
thread, writes the settings file a request carries, stops writing bytecode
files when the request bounds file size (a write past that limit is cut short
with no error, and a short bytecode file breaks every later import of its
module), sets its resource limits, reads back the task limit of its cgroup
when the request bounds tasks, points descriptor 0 at the null device, and
drops the variables in DROPPED_VARIABLES. It then marks every descriptor above 2 close-on-exec,
closing none: one close_range call, or, when that call cannot be made, a
walk of /proc/self/fd. A library may hold a descriptor it opened without
close-on-exec (libffi before 3.5.2, which Python 3.14 initializes when
ctypes is imported, keeps the interpreter file open), and no program the
entry point starts inherits it. A child that can mark them neither way
refuses the run with the seal_failed status. A run that requires the isolated
level is then refused, unless a backend holds that level or a launcher's isolate
reaches it here. Only then does the wall-clock backstop arm, so its timer is set
inside the confinement. Any step of the isolated level that does not take refuses
the run with the isolation_failed status. The reason of either refusal is written to
the result frame and to descriptor 2; both statuses are the host's answer, so the
reader reports seal_failed as a host that can reach no level and isolation_failed as
a host that cannot reach the isolated one. A bound the child owns that cannot be
applied is the confinement_failed status, a failed child, and a MemoryError under a
memory bound at any step is the memory status. So is a SystemError at any step once
the address space reached the bound: Python 3.11 raises one in place of a MemoryError
when it cannot map a new frame. A bounded child under a memory bound holds its own
/proc/self/status open, close-on-exec, from before the handshake to read that peak;
an isolated child reads no /proc, so there a SystemError is reported as raised. An
ImportError in the dynamic loader's words for a mapping it could not make is the
memory status too, at either level, under a memory bound only. After
the handshake the child imports the entry point, and only then sets its CPU
limit and gives SIGXFSZ its default action, so the import is not charged
to the entry point and a bytecode file the import could not write past the
file size limit does not end the run.

The protocol lives in this file because the child must be one file that
imports the standard library only: an isolated interpreter does not put the
script's directory on its path, so a sibling module is reachable only
through the fairlib package, and importing that package loads configuration
before the child has confined itself. The -I flag the runner passes, not
anything in this file, is what keeps this directory's modules, types and
trace among them, from shadowing the standard library's.
The parent imports the constants and the pure helpers from here, the walk of
a path among them, which a launcher hands to its own rule build. Importing
this module does nothing; every action sits under the main guard.

Channels. Descriptor 0 carries the request, and its end means the parent has nothing
more to say. Once the request is read the child points descriptor 0 at the null device,
so the entry point and its children read an empty standard input. Descriptor 1 is the
stream, moved to a private close-on-exec descriptor, so no process the entry point
starts holds it, and descriptor 2 is where everything else lands. Nothing watches the
parent from here: the wall clock, when one is set, is a backstop that needs no
cooperation from the interpreter, and an entry point that arms SIGALRM or the
real-time interval timer for its own use displaces it. The backend owns the group and
ends it when the parent is gone.

Frames. Every message in either direction is one frame: eight lowercase
hexadecimal digits giving the byte length of the payload, then the payload,
a JSON object encoded as ASCII. A fixed text prefix lets a reader refuse
stray bytes at once whatever byte cap it runs under. NaN and the infinities
are refused in both directions.

Requests, one frame, every field required and no other field accepted (both
ends ship in one package, so an unknown field is a defect, not a newer
peer). Both shapes hold protocol, bounds (an object of cpu_seconds, memory_bytes,
wall_seconds, file_bytes, max_tasks, 0 meaning unlimited), kill_grace_seconds,
int_max_str_digits, text_chars (the cap on a status text and on a raised message, 0
meaning unlimited) and required (the isolation level the run requires, by its public
name: bounded or isolated). No output bound crosses: the parent reads the streams and
holds it. A worker's request adds entry_point (package.module:function), arguments
(an object), collect_artifacts (true when the reply carries the files the entry point
left, false for a tool dispatch) and settings_text (null, or the text the child writes
as its settings file before any limit and points fairlib's configuration at). A
launcher's request adds command, an object of what it runs and what it confines itself
to. A request is parsed under the interpreter's default integer digit limit, so a
longer integer travels as a string. The parent enforces its configured request cap;
the child refuses only a length above MAX_REQUEST_BYTES.

A command is private to the launcher that runs it, whose parent writes it: argv, a
list of text; cwd, an absolute path; stdin_fd, a descriptor number of 3 or more to
read standard input from, or null for an immediate end of file; attest_fd, the
descriptor number of the pipe the launcher attests on, 3 or more; work_dir, the real
path of the directory the child runs in, where an isolated child confines itself only
when the object there is its working directory; origins, an object of three lists of
absolute paths the parent resolved from the modules a run imports: read_dirs,
directories an isolated child may read beneath; read_files, single files it may read;
list_dirs, directories whose names it may list and whose files it may not read; and
grants, an object of four lists of absolute paths the parent was granted: read_dirs,
read_files, write_dirs and write_files. Both are empty below the isolated level.

Reply. A run that reaches the entry point's import writes exactly two
frames. The first is the handshake, written by this file alone before any
code of the entry point's module runs: frame, protocol, isolation (the
level applied, which is the level the request requires), pid, group_leader,
address_space_bytes, file_size_bytes and core_bytes (the limits read back
from the kernel, null meaning none), tasks_max (the task limit of the
cgroup the child runs in, read back from the cgroup v2 files when the
request bounds tasks, null when it does not or when that cgroup has none),
dumpable (the flag read back, null when it could not be cleared),
threads_pinned, wall_backstop_seconds, int_max_str_digits and
library_refusal (why an isolated child was granted no directory for its
interpreter's loader, at most LIBRARY_REFUSAL_CHARS characters, null when
the grant took or the run is not isolated; the parent names it on a failure
to import or load). The second is the result: frame, status, and value when
the status is ok, raised (type_name and text, with kind when the entry
point raised a tool failure that has one, and denied, an object of
grant_kind and resource, when that failure is a capability denial) when it
it is raised, or text for every other status. Under ok and raised it also
carries artifacts when the request asks for them and the entry point left
any: an object mapping the name of each regular file at the top level of
the working directory to its bytes in base64, read after the entry point
ended, never through a symbolic link, and no more than
ARTIFACT_BYTES_CEILING bytes in all. A file that could not be read is left
out and named, with the reason, on descriptor 2. Files over the ceiling
refuse an ok result with the not_serializable status, and leave a raised
result as it is, without files and with a note in its text. It is written
after the entry point's code ran and deserves no trust. A failure before
the handshake writes the result frame alone. The statuses are a closed set, and
EXIT_CODES gives the exit code that goes with each.
"""

import base64
import binascii
import contextvars
import errno
import importlib
import json
import math
import os
import re
import signal
import stat
import sys
import threading
import time
from dataclasses import dataclass, replace
from types import MappingProxyType
from typing import Callable, Mapping, Optional, Sequence, Union

__all__ = [
    "ARTIFACT_BYTES_CEILING",
    "BACKEND_HOLDS_LEVEL_ARGUMENT",
    "ENTRY_POINT_PATTERN",
    "EXIT_CODES",
    "FRAME_ERROR_TOO_LARGE",
    "FRAME_HANDSHAKE",
    "FRAME_RESULT",
    "GRANT_FIELDS",
    "ISOLATION_BOUNDED",
    "ISOLATION_ISOLATED",
    "ISOLATION_LEVELS",
    "LIBRARY_REFUSAL_VARIABLE",
    "MAX_FRAME_BYTES",
    "MAX_REQUEST_BYTES",
    "ORIGIN_FIELDS",
    "PINNED_THREAD_VARIABLES",
    "PROTOCOL_VERSION",
    "READ_CHUNK_BYTES",
    "SETTINGS_DIRECTORY",
    "SETTINGS_FILE",
    "SETTINGS_VARIABLE",
    "STATUSES",
    "STREAM_WORKER_ARGUMENTS",
    "CollectedArtifacts",
    "FrameDecoder",
    "LauncherRequest",
    "LinkWalk",
    "Reply",
    "RunTerms",
    "Worker",
    "WorkerCommand",
    "WorkerRequest",
    "attest_fd_of",
    "bounded_text",
    "build_launcher_request",
    "build_request",
    "collect_artifacts",
    "cpu_limit",
    "decode_artifact",
    "describe_denial",
    "describe_exception",
    "encode_frame",
    "link_beneath",
    "link_walk",
    "lookup_entries",
    "parse_launcher_request",
    "parse_request",
    "resolve_entry_point",
    "rule_refusal",
]

PROTOCOL_VERSION = 12

BACKEND_HOLDS_LEVEL_ARGUMENT = "--backend-holds-level"
"""The argument that says the backend starting this worker reached the required level."""

SETTINGS_VARIABLE = "FAIR_LLM_SETTINGS"
"""The variable fairlib's configuration reads its settings file from."""

STREAM_WORKER_ARGUMENTS = (
    "-I",
    "-B",
    os.path.realpath(__file__),
    BACKEND_HOLDS_LEVEL_ARGUMENT,
)
"""What follows the interpreter on the command line of a stream worker in this file.

-I isolates the interpreter. -B is there because -I ignores the variable that would say
the same, and a file bound can cut short a bytecode file of the worker's own imports.
"""

LIBRARY_REFUSAL_VARIABLE = "FAIR_LLM_LIBRARY_REFUSAL"
"""The variable a launcher that confined a stream worker hands its library_refusal in."""

SETTINGS_DIRECTORY = ".fairlib"
SETTINGS_FILE = "settings.yml"
"""Where under its working directory a child's key-free settings file lies."""

PREFIX_DIGITS = 8
"""Hexadecimal digits in a frame's length prefix."""

MAX_FRAME_BYTES = 16**PREFIX_DIGITS - 1
"""The longest payload a prefix can state."""

MAX_REQUEST_BYTES = 1 << 28
"""The longest request the child reads. The parent's configured request cap
is the policy; this is only the point past which a length cannot be a
real request, and it keeps a corrupt prefix from making the child buffer
gigabytes before any limit is in place."""

READ_CHUNK_BYTES = 1 << 16
"""Bytes asked of the kernel per read; the size of a pipe's buffer."""

ARTIFACT_BYTES_CEILING = 32 << 20
"""The most the files an entry point leaves may hold in all before base64.

Encoded, they stay below the parent's reply ceiling with room for the rest
of the reply; a run that returned and leaves more is refused with the
not_serializable status rather than have its files cut, and a run that
raised keeps its raise and returns no files."""

FRAME_HANDSHAKE = "handshake"
FRAME_RESULT = "result"

ISOLATION_BOUNDED = "bounded"
"""The level of resource bounds and nothing more."""

ISOLATION_ISOLATED = "isolated"
"""The level that adds kernel confinement: a Landlock ruleset over the
filesystem and TCP, and a seccomp filter over sockets, namespaces, tracing
and signals. The child applies it itself, in a launcher its backend owns, and
refuses the run when any step does not take."""

ISOLATION_LEVELS: frozenset[str] = frozenset({ISOLATION_BOUNDED, ISOLATION_ISOLATED})
"""Every level a request may require, by the public enum value."""

STATUS_OK = "ok"
STATUS_RAISED = "raised"
STATUS_MEMORY = "memory"
STATUS_NOT_REGISTERED = "not_registered"
STATUS_NOT_IMPORTABLE = "not_importable"
STATUS_BAD_REQUEST = "bad_request"
STATUS_NOT_SERIALIZABLE = "not_serializable"
STATUS_CONFINEMENT_FAILED = "confinement_failed"
STATUS_ISOLATION_FAILED = "isolation_failed"
STATUS_SEAL_FAILED = "seal_failed"
STATUS_INTERNAL = "internal"
STATUS_NOT_RUNNABLE = "not_runnable"

EXIT_CODES: Mapping[str, int] = MappingProxyType(
    {
        STATUS_OK: 0,
        STATUS_RAISED: 0,
        STATUS_BAD_REQUEST: 64,
        STATUS_NOT_IMPORTABLE: 65,
        STATUS_NOT_REGISTERED: 66,
        STATUS_NOT_SERIALIZABLE: 67,
        STATUS_MEMORY: 68,
        STATUS_CONFINEMENT_FAILED: 69,
        STATUS_INTERNAL: 70,
        STATUS_ISOLATION_FAILED: 71,
        STATUS_SEAL_FAILED: 72,
        STATUS_NOT_RUNNABLE: 73,
    }
)
"""The exit code that accompanies each status. The entry point ran to its
end under ok and raised, so both exit 0. The failure codes stay clear of 1
and 2, which the interpreter uses itself, and of the shell's and the signal
range from 126 up."""

STATUSES: frozenset[str] = frozenset(EXIT_CODES)

FIELD_FRAME = "frame"
FIELD_PROTOCOL = "protocol"
FIELD_ENTRY_POINT = "entry_point"
FIELD_ARGUMENTS = "arguments"
FIELD_BOUNDS = "bounds"
FIELD_CPU_SECONDS = "cpu_seconds"
FIELD_MEMORY_BYTES = "memory_bytes"
FIELD_WALL_SECONDS = "wall_seconds"
FIELD_FILE_BYTES = "file_bytes"
FIELD_MAX_TASKS = "max_tasks"
FIELD_KILL_GRACE_SECONDS = "kill_grace_seconds"
FIELD_INT_MAX_STR_DIGITS = "int_max_str_digits"
FIELD_TEXT_CHARS = "text_chars"
FIELD_ORIGINS = "origins"
FIELD_READ_DIRS = "read_dirs"
FIELD_READ_FILES = "read_files"
FIELD_LIST_DIRS = "list_dirs"
FIELD_GRANTS = "grants"
FIELD_WRITE_DIRS = "write_dirs"
FIELD_WRITE_FILES = "write_files"
FIELD_REQUIRED = "required"
FIELD_COLLECT_ARTIFACTS = "collect_artifacts"
FIELD_WORK_DIR = "work_dir"
FIELD_ISOLATION = "isolation"
FIELD_PID = "pid"
FIELD_GROUP_LEADER = "group_leader"
FIELD_ADDRESS_SPACE_BYTES = "address_space_bytes"
FIELD_FILE_SIZE_BYTES = "file_size_bytes"
FIELD_TASKS_MAX = "tasks_max"
FIELD_CORE_BYTES = "core_bytes"
FIELD_DUMPABLE = "dumpable"
FIELD_THREADS_PINNED = "threads_pinned"
FIELD_WALL_BACKSTOP_SECONDS = "wall_backstop_seconds"
FIELD_LIBRARY_REFUSAL = "library_refusal"
FIELD_STATUS = "status"
FIELD_VALUE = "value"
FIELD_RAISED = "raised"
FIELD_TYPE_NAME = "type_name"
FIELD_TEXT = "text"
FIELD_KIND = "kind"
FIELD_DENIED = "denied"
FIELD_GRANT_KIND = "grant_kind"
FIELD_RESOURCE = "resource"
FIELD_ARTIFACTS = "artifacts"
FIELD_COMMAND = "command"
FIELD_ARGV = "argv"
FIELD_CWD = "cwd"
FIELD_STDIN_FD = "stdin_fd"
FIELD_ATTEST_FD = "attest_fd"
FIELD_SETTINGS_TEXT = "settings_text"

_SHARED_FIELDS: frozenset[str] = frozenset(
    {
        FIELD_PROTOCOL,
        FIELD_BOUNDS,
        FIELD_KILL_GRACE_SECONDS,
        FIELD_INT_MAX_STR_DIGITS,
        FIELD_TEXT_CHARS,
        FIELD_REQUIRED,
    }
)

_REQUEST_FIELDS: frozenset[str] = _SHARED_FIELDS | {
    FIELD_ENTRY_POINT,
    FIELD_ARGUMENTS,
    FIELD_COLLECT_ARTIFACTS,
    FIELD_SETTINGS_TEXT,
}

_LAUNCHER_REQUEST_FIELDS: frozenset[str] = _SHARED_FIELDS | {FIELD_COMMAND}

_COMMAND_FIELDS: frozenset[str] = frozenset(
    {
        FIELD_ARGV,
        FIELD_CWD,
        FIELD_STDIN_FD,
        FIELD_ATTEST_FD,
        FIELD_WORK_DIR,
        FIELD_ORIGINS,
        FIELD_GRANTS,
    }
)

ORIGIN_FIELDS: tuple[str, ...] = (FIELD_READ_DIRS, FIELD_READ_FILES, FIELD_LIST_DIRS)
"""The lists an origins object holds, every one required."""

GRANT_FIELDS: tuple[str, ...] = (
    FIELD_READ_DIRS,
    FIELD_READ_FILES,
    FIELD_WRITE_DIRS,
    FIELD_WRITE_FILES,
)
"""The lists a grants object holds, every one required."""

_BOUND_FIELDS: frozenset[str] = frozenset(
    {
        FIELD_CPU_SECONDS,
        FIELD_MEMORY_BYTES,
        FIELD_WALL_SECONDS,
        FIELD_FILE_BYTES,
        FIELD_MAX_TASKS,
    }
)

FRAME_ERROR_BAD_PREFIX = "bad_prefix"
FRAME_ERROR_TOO_LARGE = "too_large"
FRAME_ERROR_TRUNCATED = "truncated"
FRAME_ERROR_NOT_UTF8 = "not_utf8"
FRAME_ERROR_NOT_JSON = "not_json"
FRAME_ERROR_NON_FINITE = "non_finite"
FRAME_ERROR_NOT_OBJECT = "not_object"
FRAME_ERROR_TOO_DEEP = "too_deep"
FRAME_ERROR_TOO_COMPLEX = "too_complex"

_JSON_STRING = re.compile(rb'"[^"\\]*(?:\\.[^"\\]*)*(?:"|\\?\Z)', re.DOTALL)
"""A JSON string, escapes included, as it stands in an encoded payload. A
string left open runs to the end of the payload, so every match start
succeeds and the scan stays linear in the payload's length."""


def json_node_count(payload: bytes) -> int:
    """How many containers and members payload holds, counted outside its strings.

    Every list and object opens with a bracket and every member after the
    first follows a comma, so the count of those three bytes outside the
    strings bounds the objects a parse of payload makes, before any of
    them is made.
    """
    bare = _JSON_STRING.sub(b"", payload)
    return bare.count(b",") + bare.count(b"[") + bare.count(b"{")


ENTRY_POINT_PATTERN = re.compile(
    r"[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)*:[A-Za-z_][A-Za-z0-9_]*",
    re.ASCII,
)
"""The shape of an entry point: a dotted module path, a colon, one function
name. Match it with fullmatch."""

PINNED_THREAD_VARIABLES: tuple[str, ...] = (
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "BLIS_NUM_THREADS",
)
"""Environment variables the child sets to 1 before anything numeric is
imported. A numeric library maps memory per thread, so one thread is what
makes an address-space bound usable."""

_HEX_DIGITS = frozenset(b"0123456789abcdef")
_CUT_MARKER = "..."
_MACHINE_WORD = 1 << 63
_FIRST_FREE_FD = 3
_MAX_FD = (1 << 31) - 1
_OWNER_ONLY = 0o700
_OWNER_READ_WRITE = 0o600

_PR_GET_DUMPABLE = 3
_PR_SET_DUMPABLE = 4

_NO_CORE = 1
"""The core size limit the child and everything it starts hold, soft and hard,
where the host's hard limit allows it. The kernel writes no core file below
a page, and it refuses to hand a dump to a core_pattern pipe helper at
exactly 1, which it reads as no dump at all; a pipe helper ignores a limit
of 0. A program the child executes starts dumpable again, so this limit,
which exec keeps and which the isolated child's filter lets no process
change, is what keeps a crash from reaching the host's crash handler; a
bounded child has no filter, so there the limit holds only until the code it
runs changes it. A host whose hard limit is 0 keeps 0: the child cannot
raise a hard limit, and that host's own core policy then governs its crash
handling."""

DROPPED_VARIABLES: tuple[str, ...] = ("XDG_RUNTIME_DIR",)
"""Environment variables the child removes before anything else runs. The
runtime directory reaches the user's service manager, which a parent may
need to start the child and the child never does."""

_SELF_CGROUP = "/proc/self/cgroup"
_CGROUP_HIERARCHY = "/sys/fs/cgroup"
_UNIFIED_PREFIX = "0::"
_PIDS_MAX = "pids.max"
_READ_LIMIT_BYTES = 4096

_TASK_DIRECTORY = "/proc/self/task"
_FAILURE_LINE_CHARS = 400

_CLOSE_RANGE_CLOEXEC = 4
"""The close_range flag that marks the range close-on-exec instead of closing it."""

_CLOSE_RANGE_SYSCALLS: Mapping[str, int] = MappingProxyType(
    {"x86_64": 436, "aarch64": 436}
)
"""The close_range number of each machine the isolated level has a syscall table for."""

_LAST_DESCRIPTOR = 0xFFFFFFFF
"""The highest descriptor number close_range takes: an unsigned int's largest."""

_PROC_FDS = "/proc/self/fd"
"""The listing of this process's open descriptors, walked when close_range cannot be made."""

LIBRARY_REFUSAL_CHARS = 1000
"""The longest library_refusal a handshake states, and the parent reads."""


def _tasks_limit(
    self_cgroup: str = _SELF_CGROUP, hierarchy: str = _CGROUP_HIERARCHY
) -> Optional[int]:
    """The task limit of the cgroup v2 group this process runs in; None for none.

    The group is the unified line of self_cgroup, and its limit is the
    pids.max file of that group beneath hierarchy. Anything else - no
    unified line, a path that climbs out of the hierarchy, an unreadable
    file, max, or text that is not a positive count - is no limit.
    """
    try:
        with open(self_cgroup, "rb") as handle:
            lines = handle.read(_READ_LIMIT_BYTES).decode("ascii").splitlines()
        group = next(
            (
                line[len(_UNIFIED_PREFIX) :]
                for line in lines
                if line.startswith(_UNIFIED_PREFIX)
            ),
            None,
        )
        if group is None or not group.startswith("/") or ".." in group.split("/"):
            return None
        with open(
            os.path.join(hierarchy, group.lstrip("/"), _PIDS_MAX), "rb"
        ) as handle:
            text = handle.read(_READ_LIMIT_BYTES).decode("ascii").strip()
        limit = int(text) if text.isdigit() else 0
    except (OSError, ValueError):
        return None
    return limit if limit > 0 else None


def _libc_call(name: str, *arguments: int) -> tuple[int, int]:
    """Make one C library call; return its result and the errno it left, 0 on success.

    Each argument travels as an unsigned long, which both machines in
    _CLOSE_RANGE_SYSCALLS read as the int or the unsigned int a call declares.
    The answer is -1 with ENOSYS off Linux or when ctypes or the C library
    cannot be reached, so a caller never sees a raise. prctl and close_range
    are the only calls this file makes: it runs at every level, with no
    confinement module to lean on.
    """
    if not sys.platform.startswith("linux"):
        return -1, errno.ENOSYS
    try:
        import ctypes

        call = getattr(ctypes.CDLL(None, use_errno=True), name)
        ctypes.set_errno(0)
        result = int(call(*(ctypes.c_ulong(value) for value in arguments)))
        code = ctypes.get_errno()
    except (ImportError, OSError, AttributeError):
        return -1, errno.ENOSYS
    return result, code if result < 0 else 0


def _close_range_from_three() -> Optional[str]:
    """Mark descriptors 3 and up close-on-exec in one close_range call; return why not.

    A machine with no number here makes no call, since the number may mean
    another call there; that, and a kernel or C library that refuses the
    call, are each a reason, never a raise.
    """
    machine = os.uname().machine
    number = _CLOSE_RANGE_SYSCALLS.get(machine)
    if number is None:
        return f"The {machine} architecture has no syscall table."
    result, code = _libc_call(
        "syscall", number, 3, _LAST_DESCRIPTOR, _CLOSE_RANGE_CLOEXEC
    )
    if result == 0:
        return None
    return f"close_range failed: {_errno_text(code)}."


def _mark_listed_descriptors() -> Optional[str]:
    """Mark each descriptor above 2 that /proc/self/fd lists close-on-exec; return why not.

    The listing's own descriptor is closed by the time it is marked, so a
    descriptor that is gone is skipped.
    """
    try:
        names = os.listdir(_PROC_FDS)
    except OSError as exc:
        return f"{_PROC_FDS} could not be listed: {_errno_text(exc.errno)}."
    for name in names:
        number = int(name) if name.isdigit() else -1
        if number <= 2:
            continue
        try:
            os.set_inheritable(number, False)
        except OSError as exc:
            if exc.errno != errno.EBADF:
                reason = _errno_text(exc.errno)
                return f"Descriptor {number} could not be marked: {reason}."
    return None


def _errno_text(code: Optional[int]) -> str:
    """The system's message for an error number, or a note that there is none."""
    return os.strerror(code) if code else "no error number"


# The most links one lookup follows, as the kernel's own lookup allows.
_MAX_LINKS = 40


def lookup_entries(
    path: str,
) -> Union[tuple[tuple[str, ...], str, tuple[str, ...]], str]:
    """Every entry the kernel looks up resolving path, the path it reaches and the links; or why not.

    Each entry is named as its real directory joined with its name, which
    is where a call would have to write to replace it. A link's target,
    absolute or relative, is walked in its place, a link on the way to a
    directory is an entry like any other, and .. leaves the real directory
    reached so far, never the link. An entry that does not exist is looked
    up all the same, so a path a call could create is named too. The links
    are the entries this walk followed as links, in order, as they were
    when it read them. More than 40 links, as the kernel refuses them, and
    a link that cannot be read are reasons.
    """
    if not os.path.isabs(path):
        return f"{path} is not an absolute path"
    pending = [part for part in path.split("/") if part]
    current = "/"
    entries: list[str] = []
    links: list[str] = []
    while pending:
        name = pending.pop(0)
        if name == ".":
            continue
        if name == "..":
            current = os.path.dirname(current)
            continue
        entry = os.path.join(current, name)
        entries.append(entry)
        if not os.path.islink(entry):
            current = entry
            continue
        if len(links) == _MAX_LINKS:
            return f"{path} passes through more than {_MAX_LINKS} links"
        try:
            target = os.readlink(entry)
        except OSError as exc:
            return f"the link {entry} could not be read: {os.strerror(exc.errno or 0)}"
        links.append(entry)
        if os.path.isabs(target):
            current = "/"
        pending[:0] = [part for part in target.split("/") if part]
    return tuple(entries), current, tuple(links)


def link_beneath(
    links: Sequence[str], roots: Sequence[str]
) -> Optional[tuple[str, str]]:
    """The first of links that lies strictly beneath one of roots, and that root; None for none.

    links are the links one walk followed, roots are real paths. A link
    beneath a root can be replaced by whoever may write that root, so what
    the walk reached through it may be elsewhere by the time it is used. A
    link that is a root itself is not beneath it. This is the one test of
    a written link, for the parent's checks and the child's alike.
    """
    for link in links:
        for root in roots:
            if link.startswith(root.rstrip("/") + "/"):
                return link, root
    return None


@dataclass(frozen=True)
class LinkWalk:
    """One walk of a path: where it led, a written link on the way, or why it stopped.

    reached is the real path the walk arrived at, None when it could not
    finish; links are the links it followed, in order; link and root name
    the first of them strictly beneath one of the roots it was checked
    against; unfinished says why the walk stopped (more than 40 links, a
    link that could not be read, a relative path).
    """

    path: str
    reached: Optional[str] = None
    link: Optional[str] = None
    root: Optional[str] = None
    unfinished: Optional[str] = None
    links: tuple[str, ...] = ()

    def against(self, write_roots: Sequence[str]) -> "LinkWalk":
        """This walk with the links it followed checked against write_roots.

        Nothing is looked up again: the test reads the links this walk
        recorded, so a caller that learns its roots from other walks checks
        each walk once they are known.
        """
        if self.unfinished is not None:
            return self
        written = link_beneath(self.links, write_roots)
        if written is None:
            return replace(self, link=None, root=None)
        return replace(self, link=written[0], root=written[1])

    @property
    def rule_path(self) -> Optional[str]:
        """The path a rule may be taken from: what the walk reached, when nothing on it is written."""
        if self.link is not None or self.unfinished is not None:
            return None
        return self.reached

    @property
    def reason(self) -> str:
        """Why no rule may be taken from this walk; empty when one may."""
        if self.unfinished is not None:
            return f"it cannot be checked: {self.unfinished}"
        if self.link is not None:
            return (
                f"it is reached through the link {self.link}, which lies under "
                f"the write root {self.root}"
            )
        return ""


def link_walk(path: str, write_roots: Sequence[str]) -> LinkWalk:
    """Walk path once, as lookup_entries does, and check the links it followed.

    A caller that turns the path into a rule takes the rule path from the
    walk's rule_path, never from a second resolution of path: a second
    lookup could follow a link put there after this one was checked. A walk
    that could not finish reaches no path to check, so it gives no rule
    path either; its failure is never read as a clean walk. What happens
    to the reached path after the walk is for whoever opens it to refuse,
    as a launcher's no-follow open does.
    """
    walked = lookup_entries(path)
    if isinstance(walked, str):
        return LinkWalk(path, unfinished=walked)
    _, reached, links = walked
    return LinkWalk(path, reached, links=links).against(write_roots)


_WHOLE_SYSTEM_ROOTS = ("/", "/usr")
_NEVER_GRANTED_TREES = ("/proc", "/dev/shm")
_FAIRLIB_CONFIG = "config"


def _within(path: str, root: str) -> bool:
    return path == root or path.startswith(root.rstrip("/") + "/")


def rule_refusal(
    path: str,
    *,
    directory: bool,
    writes: bool,
    base_prefix: str,
    package: str,
    listed: bool = False,
) -> Optional[str]:
    """Why no rule may be on path, or None when one may.

    Every answer comes from the arguments and nothing is looked up: path is
    the real path a walk reached, base_prefix the interpreter's and package
    fairlib's, each resolved by the caller. The filesystem root, /usr and the
    interpreter's prefix are never granted, nor is anything inside /proc,
    /dev/shm or fairlib's configuration. A directory is a write root when a
    child writes it. It is otherwise a read root, or a list root when listed
    says so or when it holds the package without being it, as the rule build
    lists such a directory and grants what lies beside the package. A list root
    and a file may hold what is never granted, since neither grants what lies
    beneath it; every other rule may not.
    """
    exact = (*_WHOLE_SYSTEM_ROOTS, base_prefix)
    if not directory:
        kind = "written file" if writes else "file"
    elif writes:
        kind = "write root"
    elif listed or (path not in exact and path != package and _within(package, path)):
        kind = "list root"
    else:
        kind = "read root"
    if path in exact:
        return f"The {kind} {path} would grant the whole of it."
    for tree in (*_NEVER_GRANTED_TREES, os.path.join(package, _FAIRLIB_CONFIG)):
        if _within(path, tree):
            return f"The {kind} {path} lies inside {tree}, which is never granted."
        if kind not in ("list root", "file") and _within(tree, path):
            return f"The {kind} {path} holds {tree}, which is never granted."
    return None


def single_threaded() -> Optional[str]:
    """Return why this process is not one thread, or None when it is.

    Landlock restricts only the thread that asks and the threads it starts
    afterwards, so a thread already running would stay unconfined. The
    interpreter's own count sees Python threads; the kernel's task list
    sees a thread a C extension started as well, and is read while /proc
    is still reachable.
    """
    count = threading.active_count()
    if count != 1:
        return f"The child runs {count} Python threads; confinement needs one."
    try:
        tasks = len(os.listdir(_TASK_DIRECTORY))
    except OSError as exc:
        return (
            f"The child could not count its threads in {_TASK_DIRECTORY}: "
            f"{os.strerror(exc.errno or 0)}."
        )
    if tasks != 1:
        return f"The child runs {tasks} threads; confinement needs one."
    return None


def encode_frame(message: Mapping[str, object]) -> Optional[bytes]:
    """Return message as one frame, or None when it cannot be one.

    A message cannot be a frame when it holds anything but plain JSON data
    (NaN and the infinities included), when it nests too deeply to encode,
    or when its payload is longer than a prefix can state.
    """
    try:
        payload = json.dumps(dict(message), allow_nan=False).encode("ascii")
    except (TypeError, ValueError, RecursionError):
        return None
    if len(payload) > MAX_FRAME_BYTES:
        return None
    return b"%0*x" % (PREFIX_DIGITS, len(payload)) + payload


class FrameDecoder:
    """Turns a byte stream into frames, a chunk at a time, without raising.

    Feed it whatever bytes arrived; it returns the frames they completed. A
    malformed stream sets error to one of the FRAME_ERROR names and is
    final: nothing fed afterwards is decoded. A length above max_frame_bytes
    (0 means unlimited) is refused as soon as its prefix is read, before any
    of its payload is buffered. A payload that holds more than max_nodes
    containers and members (0 means unlimited) is refused before it is
    parsed, so a small payload cannot make a parse that grows far past it.
    """

    def __init__(self, max_frame_bytes: int = 0, max_nodes: int = 0) -> None:
        self._max_frame_bytes = max_frame_bytes
        self._max_nodes = max_nodes
        self._buffer = bytearray()
        self._length: Optional[int] = None
        self._error: Optional[str] = None

    @property
    def error(self) -> Optional[str]:
        """Why the stream was refused; None while it is well formed."""
        return self._error

    def wanted(self) -> int:
        """Bytes the prefix or payload in progress still needs; 0 after an error."""
        if self._error is not None:
            return 0
        size = PREFIX_DIGITS if self._length is None else self._length
        return size - len(self._buffer)

    def finish(self) -> Optional[str]:
        """The stream's error once it has ended: a frame cut short is one."""
        if self._error is None and (self._length is not None or self._buffer):
            self._error = FRAME_ERROR_TRUNCATED
        return self._error

    def feed(self, data: bytes) -> list[dict[str, object]]:
        """Take more bytes of the stream; return the frames they completed."""
        frames: list[dict[str, object]] = []
        if self._error is not None:
            return frames
        self._buffer.extend(data)
        while self._error is None:
            if self._length is None:
                if len(self._buffer) < PREFIX_DIGITS:
                    break
                self._take_prefix()
                continue
            if len(self._buffer) < self._length:
                break
            payload = bytes(self._buffer[: self._length])
            del self._buffer[: self._length]
            self._length = None
            frame = self._decode(payload)
            if frame is not None:
                frames.append(frame)
        if self._error is not None:
            self._buffer.clear()
        return frames

    def _take_prefix(self) -> None:
        prefix = bytes(self._buffer[:PREFIX_DIGITS])
        del self._buffer[:PREFIX_DIGITS]
        if not _HEX_DIGITS.issuperset(prefix):
            self._error = FRAME_ERROR_BAD_PREFIX
            return
        length = int(prefix, 16)
        if self._max_frame_bytes != 0 and length > self._max_frame_bytes:
            self._error = FRAME_ERROR_TOO_LARGE
            return
        self._length = length

    def _decode(self, payload: bytes) -> Optional[dict[str, object]]:
        if self._max_nodes != 0 and json_node_count(payload) > self._max_nodes:
            self._error = FRAME_ERROR_TOO_COMPLEX
            return None
        try:
            text = payload.decode("utf-8")
        except UnicodeDecodeError:
            self._error = FRAME_ERROR_NOT_UTF8
            return None
        non_finite: list[str] = []
        try:
            parsed = json.loads(text, parse_constant=non_finite.append)
        except RecursionError:
            self._error = FRAME_ERROR_TOO_DEEP
            return None
        except ValueError:
            self._error = FRAME_ERROR_NOT_JSON
            return None
        if non_finite:
            self._error = FRAME_ERROR_NON_FINITE
            return None
        if type(parsed) is not dict:
            self._error = FRAME_ERROR_NOT_OBJECT
            return None
        return parsed


@dataclass(frozen=True)
class WorkerCommand:
    """The command a launcher's request names."""

    argv: tuple[str, ...]
    cwd: str
    stdin_fd: Optional[int]
    attest_fd: int
    work_dir: str
    origin_read_dirs: tuple[str, ...]
    origin_read_files: tuple[str, ...]
    origin_list_dirs: tuple[str, ...]
    grant_read_dirs: tuple[str, ...]
    grant_read_files: tuple[str, ...]
    grant_write_dirs: tuple[str, ...]
    grant_write_files: tuple[str, ...]


@dataclass(frozen=True)
class RunTerms:
    """What either request holds a child to.

    Building one judges nothing: the child judges the values that reach it, by
    parse_request or parse_launcher_request, so what it holds comes through in range.
    """

    cpu_seconds: float
    memory_bytes: int
    wall_seconds: float
    file_bytes: int
    max_tasks: int
    kill_grace_seconds: float
    int_max_str_digits: int
    text_chars: int
    required: str


@dataclass(frozen=True)
class WorkerRequest:
    """A request a worker accepted: the entry point it runs, on its terms."""

    terms: RunTerms
    entry_point: str
    module: str
    function: str
    arguments: dict[str, object]
    collect_artifacts: bool
    settings_text: Optional[str] = None


@dataclass(frozen=True)
class LauncherRequest:
    """A request a launcher accepted: the command it becomes, on its terms."""

    terms: RunTerms
    command: WorkerCommand


def _terms_fields(terms: RunTerms) -> dict[str, object]:
    """The fields of a request message that both shapes hold."""
    return {
        FIELD_PROTOCOL: PROTOCOL_VERSION,
        FIELD_BOUNDS: {
            FIELD_CPU_SECONDS: terms.cpu_seconds,
            FIELD_MEMORY_BYTES: terms.memory_bytes,
            FIELD_WALL_SECONDS: terms.wall_seconds,
            FIELD_FILE_BYTES: terms.file_bytes,
            FIELD_MAX_TASKS: terms.max_tasks,
        },
        FIELD_KILL_GRACE_SECONDS: terms.kill_grace_seconds,
        FIELD_INT_MAX_STR_DIGITS: terms.int_max_str_digits,
        FIELD_TEXT_CHARS: terms.text_chars,
        FIELD_REQUIRED: terms.required,
    }


def build_request(
    terms: RunTerms,
    *,
    entry_point: str,
    arguments: Mapping[str, object],
    collect_artifacts: bool,
    settings_text: Optional[str] = None,
) -> dict[str, object]:
    """Return a worker's request message for one run, ready for encode_frame.

    Nothing is checked here: parse_request is the one place a request is
    judged, and the child applies it to whatever arrives.
    """
    return {
        **_terms_fields(terms),
        FIELD_ENTRY_POINT: entry_point,
        FIELD_ARGUMENTS: dict(arguments),
        FIELD_COLLECT_ARTIFACTS: collect_artifacts,
        FIELD_SETTINGS_TEXT: settings_text,
    }


def build_launcher_request(
    terms: RunTerms, *, command: Mapping[str, object]
) -> dict[str, object]:
    """Return a launcher's request message for one run, ready for encode_frame.

    Nothing is checked here: parse_launcher_request judges it in the child.
    """
    return {**_terms_fields(terms), FIELD_COMMAND: dict(command)}


def _seconds(value: object) -> Optional[float]:
    """A finite number of seconds that is 0 or more, as a float; else None."""
    if type(value) is int:
        if not 0 <= value < _MACHINE_WORD:
            return None
        return float(value)
    if type(value) is float and math.isfinite(value) and value >= 0:
        return value
    return None


def _count(value: object) -> Optional[int]:
    """A whole number that is 0 or more and fits a machine word; else None."""
    if type(value) is int and 0 <= value < _MACHINE_WORD:
        return value
    return None


def _digit_limit(value: object) -> Optional[int]:
    """A value the interpreter accepts as its integer digit limit; else None."""
    digits = _count(value)
    if digits is None:
        return None
    if digits != 0 and digits < sys.int_info.str_digits_check_threshold:
        return None
    return digits


def _descriptor(value: object) -> Optional[int]:
    """A number a descriptor handed over can have, from 3 up and fitting a C int; else None."""
    if type(value) is int and _FIRST_FREE_FD <= value <= _MAX_FD:
        return value
    return None


def attest_fd_of(frame: Mapping[str, object]) -> Optional[int]:
    """Return the attest pipe's descriptor a launcher's request frame names, or None.

    A launcher asks this of a request it refuses as well, because a refusal still
    needs somewhere to be written.
    """
    command = frame.get(FIELD_COMMAND)
    return _descriptor(command.get(FIELD_ATTEST_FD)) if type(command) is dict else None


def _path_lists(
    value: object, field: str, names: tuple[str, ...]
) -> "Union[tuple[tuple[str, ...], ...], str]":
    """The path lists of one request object, in the order of names, or why not.

    Each list holds absolute paths only: the child resolves nothing against
    its own working directory.
    """
    if type(value) is not dict or set(value) != set(names):
        return f"The request's {field} field is not an object of exactly " + (
            ", ".join(names) + "."
        )
    lists: list[tuple[str, ...]] = []
    for name in names:
        paths = value[name]
        if type(paths) is not list or any(
            type(path) is not str or not os.path.isabs(path) for path in paths
        ):
            return f"The request's {field} {name} is not a list of absolute paths."
        lists.append(tuple(paths))
    return tuple(lists)


def _parsed_command(value: object) -> Union[WorkerCommand, str]:
    """The command a request's command object names, or why it is refused."""
    if type(value) is not dict or set(value) != _COMMAND_FIELDS:
        return (
            "The request's command field is not an object of exactly "
            f"{', '.join(sorted(_COMMAND_FIELDS))}."
        )
    argv = value[FIELD_ARGV]
    if (
        type(argv) is not list
        or not argv
        or any(type(word) is not str or "\0" in word for word in argv)
    ):
        return "The request's command argv is not a list of text with no NUL byte."
    cwd = value[FIELD_CWD]
    if type(cwd) is not str or "\0" in cwd or not os.path.isabs(cwd):
        return "The request's command cwd is not an absolute path."
    stdin_fd = value[FIELD_STDIN_FD]
    if stdin_fd is not None and _descriptor(stdin_fd) is None:
        return "The request's command stdin_fd is not a descriptor number of 3 or more."
    attest_fd = _descriptor(value[FIELD_ATTEST_FD])
    if attest_fd is None:
        return "The request's attest_fd is not a descriptor number of 3 or more."
    work_dir = value[FIELD_WORK_DIR]
    if type(work_dir) is not str or not os.path.isabs(work_dir):
        return "The request's work_dir is not an absolute path."
    origins = _path_lists(value[FIELD_ORIGINS], FIELD_ORIGINS, ORIGIN_FIELDS)
    if isinstance(origins, str):
        return origins
    grants = _path_lists(value[FIELD_GRANTS], FIELD_GRANTS, GRANT_FIELDS)
    if isinstance(grants, str):
        return grants
    return WorkerCommand(
        argv=tuple(argv),
        cwd=cwd,
        stdin_fd=stdin_fd,
        attest_fd=attest_fd,
        work_dir=work_dir,
        origin_read_dirs=origins[0],
        origin_read_files=origins[1],
        origin_list_dirs=origins[2],
        grant_read_dirs=grants[0],
        grant_read_files=grants[1],
        grant_write_dirs=grants[2],
        grant_write_files=grants[3],
    )


def _parsed_terms(
    frame: Mapping[str, object], names: frozenset[str]
) -> Union[RunTerms, str]:
    """The terms a frame carries, or the reason it is refused.

    Every field in names is required and no other field is accepted. A bool is
    not a number here, a count is an int and never a float, and a number of
    seconds is finite.
    """
    missing = sorted(names.difference(frame))
    if missing:
        return f"The request has no {missing[0]} field."
    unknown = sorted(str(name) for name in set(frame).difference(names))
    if unknown:
        return f"The request has an unknown field: {bounded_text(unknown[0], 80)}."
    version = frame[FIELD_PROTOCOL]
    if type(version) is not int or version != PROTOCOL_VERSION:
        return f"The request's protocol is not version {PROTOCOL_VERSION}."
    bounds = frame[FIELD_BOUNDS]
    if type(bounds) is not dict:
        return "The request's bounds field is not an object."
    seconds: dict[str, float] = {}
    counts: dict[str, int] = {}
    stray = sorted(str(name) for name in set(bounds).difference(_BOUND_FIELDS))
    if stray:
        return (
            f"The request's bounds have an unknown field: {bounded_text(stray[0], 80)}."
        )
    for name in (FIELD_CPU_SECONDS, FIELD_WALL_SECONDS):
        value = _seconds(bounds.get(name))
        if value is None:
            return (
                f"The request's {name} bound is not a finite number that is 0 or more."
            )
        seconds[name] = value
    for name in (FIELD_MEMORY_BYTES, FIELD_FILE_BYTES, FIELD_MAX_TASKS):
        count = _count(bounds.get(name))
        if count is None:
            return (
                f"The request's {name} bound is not a whole number that is 0 or more."
            )
        counts[name] = count
    grace = _seconds(frame[FIELD_KILL_GRACE_SECONDS])
    if grace is None:
        return (
            "The request's kill_grace_seconds is not a finite number that is 0 or more."
        )
    digits = _digit_limit(frame[FIELD_INT_MAX_STR_DIGITS])
    if digits is None:
        return "The request's int_max_str_digits is not a digit limit this interpreter accepts."
    text_chars = _count(frame[FIELD_TEXT_CHARS])
    if text_chars is None:
        return "The request's text_chars is not a whole number that is 0 or more."
    required = frame[FIELD_REQUIRED]
    if type(required) is not str or required not in ISOLATION_LEVELS:
        return "The request's required field names no isolation level."
    return RunTerms(
        cpu_seconds=seconds[FIELD_CPU_SECONDS],
        memory_bytes=counts[FIELD_MEMORY_BYTES],
        wall_seconds=seconds[FIELD_WALL_SECONDS],
        file_bytes=counts[FIELD_FILE_BYTES],
        max_tasks=counts[FIELD_MAX_TASKS],
        kill_grace_seconds=grace,
        int_max_str_digits=digits,
        text_chars=text_chars,
        required=required,
    )


def parse_request(frame: Mapping[str, object]) -> Union[WorkerRequest, str]:
    """Return the request a worker's frame carries, or the reason it is refused.

    A worker runs the entry point a request names and no command, whose standard
    output would be its own, so a command field is an unknown field here.
    """
    terms = _parsed_terms(frame, _REQUEST_FIELDS)
    if isinstance(terms, str):
        return terms
    entry_point = frame[FIELD_ENTRY_POINT]
    if type(entry_point) is not str or (
        ENTRY_POINT_PATTERN.fullmatch(entry_point) is None
    ):
        return "The request's entry_point is not of the form package.module:function."
    arguments = frame[FIELD_ARGUMENTS]
    if type(arguments) is not dict or any(type(key) is not str for key in arguments):
        return "The request's arguments field is not an object with text keys."
    collect = frame[FIELD_COLLECT_ARTIFACTS]
    if type(collect) is not bool:
        return "The request's collect_artifacts is not true or false."
    settings_text = frame[FIELD_SETTINGS_TEXT]
    if settings_text is not None and type(settings_text) is not str:
        return "The request's settings_text is not text."
    module, _, function = entry_point.partition(":")
    return WorkerRequest(
        terms=terms,
        entry_point=entry_point,
        module=module,
        function=function,
        arguments=arguments,
        collect_artifacts=collect,
        settings_text=settings_text,
    )


def parse_launcher_request(frame: Mapping[str, object]) -> Union[LauncherRequest, str]:
    """Return the request a launcher's frame carries, or the reason it is refused.

    A launcher runs the command a request names and no entry point, so an entry
    point's fields are unknown fields here.
    """
    terms = _parsed_terms(frame, _LAUNCHER_REQUEST_FIELDS)
    if isinstance(terms, str):
        return terms
    command = _parsed_command(frame[FIELD_COMMAND])
    if isinstance(command, str):
        return command
    return LauncherRequest(terms=terms, command=command)


def bounded_text(text: str, cap: int) -> str:
    """Return text cut to cap characters, the cut marked; 0 means no cap.

    The cut looks like the one fairlib's own text bounding makes, so a
    reader of the parent's result cannot tell which side made it.
    """
    if cap == 0 or len(text) <= cap:
        return text
    if cap > len(_CUT_MARKER):
        return text[: cap - len(_CUT_MARKER)] + _CUT_MARKER
    return text[:cap]


def attested_library_refusal(reason: Optional[str]) -> Optional[str]:
    """The handshake's library_refusal for reason: bounded text, or None."""
    if reason is None:
        return None
    return bounded_text(reason, LIBRARY_REFUSAL_CHARS)


def describe_exception(exc: BaseException, cap: int) -> tuple[str, str]:
    """Return an exception's type name and message as plain bounded text.

    The exception belongs to the entry point, so neither its type's name nor
    its message is trusted to render: one that raises reads as a fixed
    word, and a str subclass is flattened to a plain str.
    """
    try:
        name = str.__str__(str(type(exc).__name__))
    except Exception:  # a hostile metaclass must not break the reply
        name = "exception"
    try:
        text = str.__str__(str(exc))
    except Exception:  # a hostile message must not break the reply
        text = f"<unrenderable {name}>"
    return bounded_text(name, cap), bounded_text(text, cap)


def cpu_limit(
    used_seconds: float, cpu_seconds: float, hard_ceiling: Optional[int]
) -> tuple[int, int]:
    """Return the soft and hard CPU limits that grant cpu_seconds from now.

    The kernel counts a process's CPU time from its start and in whole
    seconds, so the grant is added to the time already used, both rounded
    up. The hard limit sits one second above the soft one, which keeps the
    soft limit's signal distinguishable from a kill. A hard limit already
    in force (None means there is none) is never raised.
    """
    soft = math.ceil(used_seconds) + math.ceil(cpu_seconds)
    hard = soft + 1
    if hard_ceiling is not None:
        soft = min(soft, hard_ceiling)
        hard = min(hard, hard_ceiling)
    return soft, hard


def _too_large(field: str, value: "int | float") -> "Reply":
    """The confinement_failed reply for a bound the kernel call cannot hold.

    A value past what the call converts to a C integer raises OverflowError
    there; the reply names the bound and its value rather than reporting
    the conversion as an internal failure.
    """
    return Reply(
        STATUS_CONFINEMENT_FAILED,
        f"The {field} bound {value!r} is larger than this platform can apply.",
    )


_THREAD_START_FAILURE = "can't start new thread"


def is_thread_start_failure(exc: BaseException) -> bool:
    """True for the RuntimeError the interpreter raises when a thread cannot start.

    Under an address-space bound a new thread's stack is the allocation
    that fails, and the interpreter reports that as a RuntimeError with
    this one message rather than as a MemoryError. The real type and the
    base str are read, so a subclass cannot pose as it.
    """
    if type(exc) is not RuntimeError:
        return False
    try:
        return str.__str__(str(exc)) == _THREAD_START_FAILURE
    except Exception:  # a hostile message is not this one
        return False


def describe_tool_failure(exc: BaseException) -> str:
    """Return the tool failure kind exc carries, or an empty string.

    A ToolInvocationError raised by a tool running in this child carries a
    kind the parent's dispatch boundary needs (an input-validation failure
    stays one), a CapabilityDeniedError raised as it is carries the
    capability_denied kind the executor gives it in-process, and every
    other exception carries none. The check reads the
    exception's real type through fairlib's own helper, imported here
    because this module is run as a script and imports fairlib only when
    it must.
    """
    try:
        from fairlib.core.errors import CapabilityDeniedError, ToolInvocationError
        from fairlib.core.limits import exact_isinstance
    except Exception:  # a broken install has no kinds to report
        return ""
    if exact_isinstance(exc, CapabilityDeniedError):
        return str.__str__(str(ToolInvocationError.Kind.CAPABILITY_DENIED.value))
    if not exact_isinstance(exc, ToolInvocationError):
        return ""
    kind = getattr(exc, "kind", None)
    if not exact_isinstance(kind, ToolInvocationError.Kind):
        return ""
    return str.__str__(str(kind.value))


def describe_denial(exc: BaseException, cap: int) -> Optional[tuple[str, str]]:
    """Return the grant kind and resource of a capability denial exc carries, or None.

    The denial is exc itself when it is a CapabilityDeniedError, or the
    cause of a ToolInvocationError of the capability_denied kind, which is
    how a rooted file tool reports one. Real types are read, and the
    resource is flattened to plain bounded text. The parent believes the
    report only when its own bag denies the same resource.
    """
    try:
        from fairlib.core.errors import CapabilityDeniedError, ToolInvocationError
        from fairlib.core.limits import exact_isinstance
    except Exception:  # a broken install has no denials to report
        return None
    denial: object = exc
    if exact_isinstance(exc, ToolInvocationError):
        if getattr(exc, "kind", None) is not ToolInvocationError.Kind.CAPABILITY_DENIED:
            return None
        denial = exc.__cause__
    if not exact_isinstance(denial, CapabilityDeniedError):
        return None
    try:
        grant_kind = str.__str__(str(getattr(denial, "grant_kind", "")))
        resource = str.__str__(str(getattr(denial, "resource", "")))
    except Exception:  # a hostile attribute is no denial
        return None
    return bounded_text(grant_kind, cap), bounded_text(resource, cap)


@dataclass(frozen=True)
class CollectedArtifacts:
    """What collect_artifacts found: exactly one outcome of three, read by name.

    The worker protocol's own result, not a fairlib adopter surface. It
    holds one outcome, so no collection carries files beside a refusal or
    beside running out of memory: found(files) holds the files by name in
    base64, refused(reason) says why the files were refused, and
    ran_out_of_memory() says a memory-bounded collection ran out of memory.
    files (empty unless found), refusal (None unless refused) and
    out_of_memory read it.
    """

    outcome: Union[Mapping[str, str], str, None]

    @classmethod
    def found(cls, files: Mapping[str, str]) -> "CollectedArtifacts":
        """The files collected, by name, in base64."""
        return cls(MappingProxyType(dict(files)))

    @classmethod
    def refused(cls, reason: str) -> "CollectedArtifacts":
        """The files were refused, and why."""
        return cls(reason)

    @classmethod
    def ran_out_of_memory(cls) -> "CollectedArtifacts":
        """A memory-bounded collection ran out of memory."""
        return cls(None)

    @property
    def files(self) -> dict[str, str]:
        """The files found, by name in base64; empty for the other outcomes."""
        outcome = self.outcome
        return dict(outcome) if isinstance(outcome, Mapping) else {}

    @property
    def refusal(self) -> Optional[str]:
        """Why the files were refused, else None."""
        return self.outcome if isinstance(self.outcome, str) else None

    @property
    def out_of_memory(self) -> bool:
        """True when a memory-bounded collection ran out of memory."""
        return self.outcome is None


def collect_artifacts(
    directory: str,
    ceiling: int = ARTIFACT_BYTES_CEILING,
    skipped: Optional[list[str]] = None,
    *,
    memory_bound: bool = False,
) -> CollectedArtifacts:
    """Read the regular files at the top level of directory; return them, or why not.

    The files map each file's name to its bytes in base64. Every name is
    opened beneath directory without following a link and without waiting
    on a pipe, and kept only when the open descriptor is a regular file.
    A directory is passed over; every other name that is not kept - a
    symbolic link, a device, a pipe, a file that cannot be opened or read,
    a name that is not text - is appended to skipped as the name and the
    reason. Files that hold more than ceiling bytes in all are refused with
    the reason rather than cut. Under a memory bound, running out of memory
    (ENOMEM) at the directory or at any file ends the collection as out of
    memory, after the file's name and reason are appended to skipped: the
    bound was reached, which is not a file to leave out.
    """
    notes: list[str] = [] if skipped is None else skipped
    found: dict[str, str] = {}
    total = 0
    try:
        directory_fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC)
    except OSError as exc:
        if _out_of_memory(exc, memory_bound):
            return CollectedArtifacts.ran_out_of_memory()
        return CollectedArtifacts.refused(
            f"The working directory could not be opened: {os.strerror(exc.errno or 0)}."
        )
    try:
        names = sorted(os.listdir(directory_fd))
        for name in names:
            try:
                name.encode("utf-8")
            except UnicodeEncodeError:
                notes.append(f"{ascii(name)}: the name is not text")
                continue
            try:
                fd = os.open(
                    name,
                    os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC,
                    dir_fd=directory_fd,
                )
            except IsADirectoryError:
                continue
            except OSError as exc:
                notes.append(f"{name}: {_errno_name(exc)}")
                if _out_of_memory(exc, memory_bound):
                    return CollectedArtifacts.ran_out_of_memory()
                continue
            try:
                mode = os.fstat(fd).st_mode
                if stat.S_ISDIR(mode):
                    continue
                if not stat.S_ISREG(mode):
                    notes.append(f"{name}: not a regular file")
                    continue
                chunks: list[bytes] = []
                while True:
                    chunk = os.read(fd, READ_CHUNK_BYTES)
                    if not chunk:
                        break
                    total += len(chunk)
                    if total > ceiling:
                        return CollectedArtifacts.refused(
                            "The files the entry point left in its working "
                            f"directory hold more than {ceiling} bytes."
                        )
                    chunks.append(chunk)
            except OSError as exc:
                notes.append(f"{name}: {_errno_name(exc)}")
                if _out_of_memory(exc, memory_bound):
                    return CollectedArtifacts.ran_out_of_memory()
                continue
            finally:
                os.close(fd)
            found[name] = base64.b64encode(b"".join(chunks)).decode("ascii")
    except OSError as exc:
        if _out_of_memory(exc, memory_bound):
            return CollectedArtifacts.ran_out_of_memory()
        return CollectedArtifacts.refused(
            f"The working directory could not be read: {os.strerror(exc.errno or 0)}."
        )
    finally:
        os.close(directory_fd)
    return CollectedArtifacts.found(found)


def _out_of_memory(exc: OSError, memory_bound: bool) -> bool:
    """Whether a failed call of a memory-bounded collection ran out of memory."""
    return memory_bound and exc.errno == errno.ENOMEM


def _errno_name(exc: OSError) -> str:
    """The symbolic name of the error an operating-system call met."""
    number = exc.errno or 0
    return errno.errorcode.get(number, f"errno {number}")


def decode_artifact(text: object) -> Optional[bytes]:
    """The bytes an artifact's base64 text stands for, or None when it is not base64."""
    if type(text) is not str:
        return None
    try:
        return base64.b64decode(text.encode("ascii"), validate=True)
    except (UnicodeEncodeError, binascii.Error, ValueError):
        return None


@dataclass(frozen=True)
class Reply:
    """What the result frame says: a status and the one payload that goes with it."""

    status: str
    text: str = ""
    value: object = None
    type_name: str = ""
    kind: str = ""
    denied: Optional[tuple[str, str]] = None
    artifacts: Optional[Mapping[str, str]] = None

    def message(self) -> dict[str, object]:
        """Return the result frame's message."""
        message: dict[str, object] = {
            FIELD_FRAME: FRAME_RESULT,
            FIELD_STATUS: self.status,
        }
        if self.status == STATUS_OK:
            message[FIELD_VALUE] = self.value
        elif self.status == STATUS_RAISED:
            raised: dict[str, object] = {
                FIELD_TYPE_NAME: self.type_name,
                FIELD_TEXT: self.text,
            }
            if self.kind:
                raised[FIELD_KIND] = self.kind
            if self.denied is not None:
                raised[FIELD_DENIED] = {
                    FIELD_GRANT_KIND: self.denied[0],
                    FIELD_RESOURCE: self.denied[1],
                }
            message[FIELD_RAISED] = raised
        else:
            message[FIELD_TEXT] = self.text
            return message
        if self.artifacts:
            message[FIELD_ARTIFACTS] = dict(self.artifacts)
        return message


_MEMORY_TEXT = "The child ran out of memory under its memory bound."


_PROC_SELF_STATUS = "/proc/self/status"

_STATUS_READ_BYTES = 8192
"""Enough of the status file to reach its VmPeak line."""

_PEAK_SLACK_BYTES = 1 << 20
"""How far below the bound a peak address space may stay and still have reached it.

The kernel refuses a mapping that would carry the address space past the
bound, so a process whose request was refused peaked within that request
of the bound. The memory Python maps for a new frame, sixteen kilobytes
doubled only for a frame larger than that, falls well within it.
"""


class _AddressSpaceRecord:
    """The kernel's record of the most address space this process has held.

    A bounded child under a memory bound holds its own status file open
    from before the handshake, and reads its VmPeak line, the peak the
    kernel keeps through every unmapping, only when it must tell whether a
    failure was the bound. An isolated child reads no /proc, so it holds
    none, and asks the allocator for the slack instead. That answer is the
    room the child has now, not its peak: a child that ran out and unwound
    has room again and reads as not having reached the bound, so a silent
    failure reads as the bound only while the child still has no room left.
    A record that is not held and does not ask, or that cannot be read or
    parsed, has not reached the bound; one that runs out of memory while it
    is read has.
    """

    def __init__(self) -> None:
        self._fd = -1
        self._bound_bytes = 0
        self._asks_for_room = False

    def hold(self, bound_bytes: int, path: str = _PROC_SELF_STATUS) -> None:
        """Open the status file at path and remember the bound it is read against."""
        try:
            self._fd = os.open(path, os.O_RDONLY | os.O_CLOEXEC)
        except OSError:
            self._fd = -1
            return
        self._bound_bytes = bound_bytes

    def ask_for_room(self) -> None:
        """Read the bound as the room left now, in a process that reads no /proc."""
        self._asks_for_room = True

    def reached(self) -> bool:
        """True when the peak came within the slack of the bound, or no room is left."""
        if self._asks_for_room:
            try:
                bytearray(_PEAK_SLACK_BYTES)
            except MemoryError:
                return True
            return False
        if self._fd < 0:
            return False
        try:
            status = os.pread(self._fd, _STATUS_READ_BYTES, 0)
            for line in status.split(b"\n"):
                if line.startswith(b"VmPeak:"):
                    fields = line.split()
                    if len(fields) != 3 or fields[2] != b"kB":
                        return False
                    if not fields[1].isdigit():
                        return False
                    peak = int(fields[1]) * 1024
                    return peak + _PEAK_SLACK_BYTES >= self._bound_bytes
        except MemoryError:
            return True
        except OSError:
            return False
        return False


_ADDRESS_SPACE = _AddressSpaceRecord()
"""This process's record; the child serves one request, so it holds at most one."""

_MAPPING_REFUSED = ": failed to map segment"
"""What the dynamic loader says after the shared object it could not map."""


def _exhausted_without_saying_so(exc: BaseException, memory_bound: bool) -> bool:
    """True for a failure that is the memory bound though it does not say so.

    Python cannot always say it ran out of memory: a frame it cannot map
    under the address-space bound leaves no exception, and the
    interpreter raises SystemError in its place. A SystemError says only
    that some call failed silently, which a C extension's defect does as
    well, so it is the bound only when this process's record shows the
    address space reached it, as _AddressSpaceRecord reads it.

    A shared library the bound would not let map is an ImportError from the
    loader: its path names the extension being loaded, and its words name the
    shared object refused, that extension or a library it links. A refused
    library can peak well below the bound and leave room behind it, so these
    are what is read. They carry no errno, and a library on
    a noexec mount reads the same, so under a memory bound that install reads
    as the bound too. An ImportError with no path, or naming no shared object,
    is what the code that raised it says it is. In both forms the real type is
    read and a subclass never counts.
    """
    if not memory_bound:
        return False
    if type(exc) is SystemError:
        return _ADDRESS_SPACE.reached()
    if type(exc) is ImportError:
        words = exc.msg
        if type(words) is not str or type(exc.path) is not str:
            return False
        refused, found, _ = words.partition(_MAPPING_REFUSED)
        return bool(found) and ".so" in refused
    return False


def resolve_entry_point(
    module: str, function: str, entry_point: str, memory_bound: bool, text_chars: int
) -> "Union[Callable[..., object], Reply]":
    """Import the module and return the registered function, or the refusal.

    The function is returned only when it is the very object the registry
    of bounded entry points holds; nothing else is ever called. The check
    runs after the import, so it does not cover what the module does while
    it is imported. A MemoryError under a memory bound is the memory status,
    whichever import it came from, and so is any failure that is the bound
    without saying so, as _exhausted_without_saying_so reads it.

    The registry is imported first and on its own: a fairlib that does not
    import in the child is a failure of the install, reported as the
    internal status, and never as a failure of the entry point's module.
    """
    try:
        from fairlib.core.sandbox import is_bounded_entry_point
    except MemoryError:
        if memory_bound:
            return Reply(STATUS_MEMORY, _MEMORY_TEXT)
        return Reply(
            STATUS_INTERNAL,
            "fairlib itself did not import in the isolated child: it ran out of "
            "memory.",
        )
    except BaseException as exc:  # a broken install still owes the parent a status
        if _exhausted_without_saying_so(exc, memory_bound):
            return Reply(STATUS_MEMORY, _MEMORY_TEXT)
        name, text = describe_exception(exc, text_chars)
        return Reply(
            STATUS_INTERNAL,
            bounded_text(
                "fairlib itself did not import in the isolated child, so no "
                f"entry point could be checked against its registry: {name}: {text}",
                text_chars,
            ),
        )
    try:
        loaded = importlib.import_module(module)
    except MemoryError:
        if memory_bound:
            return Reply(STATUS_MEMORY, _MEMORY_TEXT)
        return Reply(
            STATUS_NOT_IMPORTABLE,
            f"Importing the module of {entry_point} ran out of memory.",
        )
    except BaseException as exc:  # the module's import is the caller's code
        if _exhausted_without_saying_so(exc, memory_bound):
            return Reply(STATUS_MEMORY, _MEMORY_TEXT)
        name, text = describe_exception(exc, text_chars)
        return Reply(
            STATUS_NOT_IMPORTABLE,
            bounded_text(
                f"The module of {entry_point} did not import in the isolated "
                f"child: {name}: {text}",
                text_chars,
            ),
        )
    found = vars(loaded).get(function)
    if found is None or not is_bounded_entry_point(found):
        return Reply(
            STATUS_NOT_REGISTERED,
            bounded_text(
                f"{entry_point} is not a function registered with "
                "bounded_entry_point, so it was not called.",
                text_chars,
            ),
        )
    return found


def _write_all(fd: int, data: bytes) -> bool:
    """Write every byte to fd; False when the descriptor stopped taking them."""
    view = memoryview(data)
    try:
        while view:
            view = view[os.write(fd, view) :]
    except OSError:
        return False
    return True


def _limit_value(value: int, infinity: int) -> Optional[int]:
    """A kernel limit as the handshake states it: None for no limit."""
    return None if value == infinity else value


def _refusal(status: str, reason: str, text_chars: int) -> Reply:
    """A refusal before the handshake, its reason also written to descriptor 2."""
    line = bounded_text(reason, _FAILURE_LINE_CHARS).encode("ascii", "replace")
    _write_all(2, line + b"\n")
    return Reply(status, bounded_text(reason, text_chars))


class Worker:
    """One run of the child, from the first descriptor move to the exit code.

    Taking the stream is a step a launcher does not take, so a launcher overrides
    take_stream with an empty body.

    Args:
        backend_holds_level: The backend that started this worker reached the required
            level, so a request requiring the isolated level runs on its word. Without
            it isolate decides, and here that refuses.
    """

    def __init__(self, backend_holds_level: bool = False) -> None:
        self._backend_holds_level = backend_holds_level
        self.reply_fd = -1
        self.owns_group = False
        self.library_refusal: Optional[str] = None
        self._memory_frame: Optional[bytes] = None
        self._attested: dict[str, object] = {}
        self._work_dir = ""

    def run(self) -> int:
        """Serve one request and return the exit code."""
        try:
            self.take_stream()
            self._work_dir = os.getcwd()
            request = self._read_request()
            if isinstance(request, Reply):
                return self.send(request)
            refusal = self.confine(request)
            if refusal is not None:
                return self.send(refusal)
            if not self._write(self._attested):
                return EXIT_CODES[STATUS_INTERNAL]
            return self.send(self.serve(request))
        except MemoryError:
            return self._send_out_of_memory()
        except Exception as exc:  # a defect of this file still owes the parent a status
            if _exhausted_without_saying_so(exc, self._memory_frame is not None):
                return self._send_out_of_memory()
            name, _ = describe_exception(exc, 80)
            return self.send(Reply(STATUS_INTERNAL, f"The child failed: {name}."))

    def take_stream(self) -> None:
        """Make standard output the reply's alone, before anything is read.

        From here on only this worker holds the stream, and what is written to
        descriptor 1 lands on 2.
        """
        self.reply_fd = os.dup(1)
        os.dup2(2, 1)
        self.library_refusal = os.environ.pop(LIBRARY_REFUSAL_VARIABLE, None)

    def accept(self, frame: Mapping[str, object]) -> Union[WorkerRequest, str]:
        """The request one frame carries, or the reason it is refused."""
        return parse_request(frame)

    def _read_request(self) -> Union[WorkerRequest, Reply]:
        decoder = FrameDecoder(MAX_REQUEST_BYTES)
        frames: list[dict[str, object]] = []
        while not frames and decoder.error is None:
            try:
                chunk = os.read(0, READ_CHUNK_BYTES)
            except OSError:
                chunk = b""
            if not chunk:
                decoder.finish()
                break
            frames = decoder.feed(chunk)
        if decoder.error is not None:
            return Reply(
                STATUS_BAD_REQUEST, f"The request frame is malformed: {decoder.error}."
            )
        if not frames:
            return Reply(STATUS_BAD_REQUEST, "The request pipe closed with no request.")
        parsed = self.accept(frames[0])
        if len(frames) > 1 or decoder.wanted() != PREFIX_DIGITS:
            return Reply(STATUS_BAD_REQUEST, "Bytes follow the one request frame.")
        if isinstance(parsed, str):
            return Reply(STATUS_BAD_REQUEST, parsed)
        return parsed

    def confine(self, request: WorkerRequest) -> Optional[Reply]:
        """Apply the request's terms, with the settings file it carries."""
        return self.apply_terms(request, request.settings_text)

    def apply_terms(
        self,
        request: Union[WorkerRequest, LauncherRequest],
        settings_text: Optional[str] = None,
    ) -> Optional[Reply]:
        """Apply every bound the child owns and record what took effect.

        The order is fixed. The steps that need a readable /proc or an open
        path come first; the kernel confinement of an isolated run comes
        next, while this is the only thread; the wall-clock backstop is armed
        after it.
        """
        terms = request.terms
        if terms.memory_bytes != 0:
            # Encoded while memory is still free, so exhaustion at any later
            # step, the confinement's included, is reported as the bound.
            self._memory_frame = encode_frame(
                Reply(STATUS_MEMORY, _MEMORY_TEXT).message()
            )
        dumpable = self._clear_dumpable()
        for name in PINNED_THREAD_VARIABLES:
            os.environ[name] = "1"
        if settings_text is not None:
            unwritten = self._write_settings(settings_text)
            if unwritten is not None:
                return unwritten
        if terms.file_bytes != 0:
            # A write past a file size limit is cut short with no error, and a
            # short bytecode file breaks every later import of its module.
            sys.dont_write_bytecode = True
        limits = self._apply_limits(terms.memory_bytes, terms.file_bytes)
        if isinstance(limits, Reply):
            return limits
        if terms.memory_bytes != 0 and limits[0] is not None:
            # Set here, before the entry point can touch its paths, so a silent
            # failure later can be checked against the bound.
            if terms.required == ISOLATION_ISOLATED:
                _ADDRESS_SPACE.ask_for_room()
            else:
                _ADDRESS_SPACE.hold(limits[0])
        sys.set_int_max_str_digits(terms.int_max_str_digits)
        self.owns_group = os.getpgid(0) == os.getpid()
        tasks = _tasks_limit() if terms.max_tasks != 0 else None
        unhidden = self.hide_request_pipe()
        if unhidden is not None:
            return unhidden
        for name in DROPPED_VARIABLES:
            os.environ.pop(name, None)
        unsealed = self._seal_descriptors()
        if unsealed is not None:
            return _refusal(STATUS_SEAL_FAILED, unsealed, terms.text_chars)
        if terms.required == ISOLATION_ISOLATED and not self._backend_holds_level:
            failure = self.isolate(request)
            if failure is not None:
                return _refusal(STATUS_ISOLATION_FAILED, failure, terms.text_chars)
        backstop = self._arm_backstop(terms)
        if isinstance(backstop, Reply):
            return backstop
        self._attested = {
            FIELD_FRAME: FRAME_HANDSHAKE,
            FIELD_PROTOCOL: PROTOCOL_VERSION,
            FIELD_ISOLATION: terms.required,
            FIELD_PID: os.getpid(),
            FIELD_GROUP_LEADER: self.owns_group,
            FIELD_ADDRESS_SPACE_BYTES: limits[0],
            FIELD_FILE_SIZE_BYTES: limits[2],
            FIELD_TASKS_MAX: tasks,
            FIELD_CORE_BYTES: limits[1],
            FIELD_DUMPABLE: dumpable,
            FIELD_THREADS_PINNED: list(PINNED_THREAD_VARIABLES),
            FIELD_WALL_BACKSTOP_SECONDS: backstop,
            FIELD_INT_MAX_STR_DIGITS: sys.get_int_max_str_digits(),
            FIELD_LIBRARY_REFUSAL: attested_library_refusal(self.library_refusal),
        }
        return None

    def _seal_descriptors(self) -> Optional[str]:
        """Mark every descriptor above 2 close-on-exec; return why it could not be.

        A library the child loaded may hold a descriptor it opened without
        close-on-exec - libffi before 3.5.2, which Python 3.14 initializes
        when ctypes is imported, keeps the interpreter file open - and a
        program the entry point starts would inherit it. No descriptor is
        closed, since its owner may still need it. close_range marks them all
        in one call; when it cannot be made, the walk of /proc/self/fd marks
        each one. It runs after the steps that open the child's own
        descriptors and before the kernel confinement, while /proc is still
        readable.
        """
        closed = _close_range_from_three()
        if closed is None:
            return None
        walked = _mark_listed_descriptors()
        if walked is None:
            return None
        return (
            "The descriptors above 2 could not be marked close-on-exec, so a "
            f"program the entry point starts could inherit them: {closed} {walked}"
        )

    def _write_settings(self, text: str) -> Optional[Reply]:
        """Write the settings a request carries where fairlib's import reads them.

        It runs before any limit, so a file size bound cuts nothing of it.
        """
        directory = os.path.join(self._work_dir, SETTINGS_DIRECTORY)
        path = os.path.join(directory, SETTINGS_FILE)
        try:
            os.mkdir(directory, _OWNER_ONLY)
            fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, _OWNER_READ_WRITE)
            with os.fdopen(fd, "w", encoding="utf-8") as out:
                out.write(text)
        except OSError as exc:
            name, reason = describe_exception(exc, 200)
            return Reply(
                STATUS_INTERNAL,
                f"The settings file could not be written: {name}: {reason}",
            )
        os.environ[SETTINGS_VARIABLE] = path
        return None

    def isolate(self, request: Union[WorkerRequest, LauncherRequest]) -> Optional[str]:
        """This worker confines nothing itself; a launcher a backend owns overrides this."""
        return (
            "This worker confines nothing itself: the isolated level is the "
            "backend's to reach, through a launcher of its own."
        )

    def _clear_dumpable(self) -> Optional[int]:
        """Clear the dumpable flag on Linux; return the flag read back, or None.

        A process that is not dumpable feeds no core-dump helper when a
        limit kills it and cannot be attached to by another process of the
        same user. Failing to clear it is reported, not fatal.
        """
        if not sys.platform.startswith("linux"):
            return None
        _libc_call("prctl", _PR_SET_DUMPABLE, 0, 0, 0, 0)
        flag, code = _libc_call("prctl", _PR_GET_DUMPABLE, 0, 0, 0, 0)
        return flag if not code and flag >= 0 else None

    def _apply_limits(
        self, memory_bytes: int, file_bytes: int
    ) -> "Union[tuple[Optional[int], Optional[int], Optional[int]], Reply]":
        """Set the core, address-space and file-size limits; return them as read back.

        The three values are the address-space, core and file-size limits,
        in that order.
        """
        try:
            import resource
        except ImportError:
            for bound, value in (("memory", memory_bytes), ("file size", file_bytes)):
                if value != 0:
                    return Reply(
                        STATUS_CONFINEMENT_FAILED,
                        f"This platform has no resource module, so the {bound} "
                        "bound cannot be applied.",
                    )
            return None, None, None
        infinity = resource.RLIM_INFINITY
        try:
            core_limits = resource.getrlimit(resource.RLIMIT_CORE)
            no_core = 0 if core_limits[1] == 0 else _NO_CORE
            if core_limits != (no_core, no_core):
                # A child started under an isolated child's filter inherits
                # the limit and may not set it again, even to the same value.
                resource.setrlimit(resource.RLIMIT_CORE, (no_core, no_core))
            for field, number, wanted in (
                (FIELD_MEMORY_BYTES, resource.RLIMIT_AS, memory_bytes),
                (FIELD_FILE_BYTES, resource.RLIMIT_FSIZE, file_bytes),
            ):
                if wanted != 0:
                    hard = resource.getrlimit(number)[1]
                    granted = wanted if hard == infinity else min(wanted, hard)
                    try:
                        resource.setrlimit(number, (granted, granted))
                    except OverflowError:
                        return _too_large(field, wanted)
            address_space = resource.getrlimit(resource.RLIMIT_AS)[0]
            core = resource.getrlimit(resource.RLIMIT_CORE)[0]
            file_size = resource.getrlimit(resource.RLIMIT_FSIZE)[0]
        except (OSError, ValueError) as exc:
            name, text = describe_exception(exc, 200)
            return Reply(
                STATUS_CONFINEMENT_FAILED,
                f"A resource limit could not be set: {name}: {text}",
            )
        return (
            _limit_value(address_space, infinity),
            _limit_value(core, infinity),
            _limit_value(file_size, infinity),
        )

    def hide_request_pipe(self) -> Optional[Reply]:
        """Point descriptor 0 at the null device; return the failure if it could not be.

        The entry point and its children then read an empty standard input. The
        null device is opened here, before any confinement could deny the path.
        """
        try:
            null_fd = os.open(os.devnull, os.O_RDONLY)
            os.dup2(null_fd, 0)
            os.close(null_fd)
        except OSError as exc:
            name, text = describe_exception(exc, 200)
            return Reply(
                STATUS_CONFINEMENT_FAILED,
                f"Standard input could not be pointed at the null device: {name}: {text}",
            )
        return None

    def _arm_backstop(self, terms: RunTerms) -> Union[float, Reply]:
        """Arm the wall-clock backstop; return the seconds its timer holds, 0 for none.

        The timer's signal keeps its default action, so the kernel ends this
        process whatever the interpreter is doing at the time.
        """
        if terms.wall_seconds == 0:
            return 0.0
        backstop = terms.wall_seconds + terms.kill_grace_seconds
        try:
            signal.signal(signal.SIGALRM, signal.SIG_DFL)
            signal.pthread_sigmask(signal.SIG_UNBLOCK, {signal.SIGALRM})
            try:
                signal.setitimer(signal.ITIMER_REAL, backstop)
            except OverflowError:
                return _too_large(FIELD_WALL_SECONDS, terms.wall_seconds)
        except (OSError, ValueError, AttributeError) as exc:
            name, text = describe_exception(exc, 200)
            return Reply(
                STATUS_CONFINEMENT_FAILED,
                f"The wall-clock backstop could not be armed: {name}: {text}",
            )
        return backstop

    def limit_cpu(self, cpu_seconds: float) -> Optional[Reply]:
        """Grant cpu_seconds from now, 0 for no limit; return the refusal if it cannot be."""
        if cpu_seconds == 0:
            return None
        try:
            import resource

            hard = resource.getrlimit(resource.RLIMIT_CPU)[1]
            ceiling = None if hard == resource.RLIM_INFINITY else hard
            signal.signal(signal.SIGXCPU, signal.SIG_DFL)
            signal.pthread_sigmask(signal.SIG_UNBLOCK, {signal.SIGXCPU})
            try:
                resource.setrlimit(
                    resource.RLIMIT_CPU,
                    cpu_limit(time.process_time(), cpu_seconds, ceiling),
                )
            except OverflowError:
                return _too_large(FIELD_CPU_SECONDS, cpu_seconds)
        except (ImportError, OSError, ValueError, AttributeError) as exc:
            name, text = describe_exception(exc, 200)
            return Reply(
                STATUS_CONFINEMENT_FAILED,
                f"The CPU bound could not be applied: {name}: {text}",
            )
        return None

    def arm_file_size_signal(self, file_bytes: int) -> Optional[Reply]:
        """Give SIGXFSZ its default action, so a write past the file size kills.

        The interpreter ignores the signal from its start, and a write past
        the limit would then only fail inside the entry point, where a
        caught error could hide the bound. With the default action the
        kernel ends this process and the parent attributes the file size
        bound from the signal. It is armed after the entry point is
        imported, so a cached bytecode file the import could not write
        never ends the run.
        """
        if file_bytes == 0:
            return None
        try:
            signal.signal(signal.SIGXFSZ, signal.SIG_DFL)
            signal.pthread_sigmask(signal.SIG_UNBLOCK, {signal.SIGXFSZ})
        except (OSError, ValueError, AttributeError) as exc:
            name, text = describe_exception(exc, 200)
            return Reply(
                STATUS_CONFINEMENT_FAILED,
                f"The file size bound could not be applied: {name}: {text}",
            )
        return None

    def _bind_isolation(self, required: str, memory_bound: bool) -> Optional[Reply]:
        """Bind the level this child runs under, so current_isolation reads it.

        It is reached only after the confinement took, so the level the
        request required is the level achieved. It is bound in this process
        alone, never in the parent, and for every entry point, code runs
        included. A fairlib that cannot bind it is a failure of the install,
        reported as the internal status; a MemoryError under a memory bound
        is the memory status.
        """
        try:
            from fairlib.core.sandbox import IsolationLevel
            from fairlib.core.security_context import _bind_isolation

            _bind_isolation(IsolationLevel(required))
        except MemoryError:
            if memory_bound:
                return Reply(STATUS_MEMORY, _MEMORY_TEXT)
            return Reply(
                STATUS_INTERNAL,
                "The isolation level could not be bound in the child: it ran out "
                "of memory.",
            )
        except Exception as exc:  # a broken install still owes the parent a status
            if _exhausted_without_saying_so(exc, memory_bound):
                return Reply(STATUS_MEMORY, _MEMORY_TEXT)
            name, _ = describe_exception(exc, 80)
            return Reply(
                STATUS_INTERNAL,
                f"The isolation level could not be bound in the child: {name}.",
            )
        return None

    def serve(self, request: WorkerRequest) -> Reply:
        """Import the entry point, bound it, bind its level, call it, describe the outcome.

        The level current_isolation reads is bound after every bound took,
        in a copy of this process's context that the entry point is then
        called in, so the binding reaches the entry point and nothing else.
        """
        terms = request.terms
        memory_bound = terms.memory_bytes != 0
        target = resolve_entry_point(
            request.module,
            request.function,
            request.entry_point,
            memory_bound,
            terms.text_chars,
        )
        if isinstance(target, Reply):
            return target
        refusal = self.limit_cpu(terms.cpu_seconds)
        if refusal is None:
            refusal = self.arm_file_size_signal(terms.file_bytes)
        context = contextvars.copy_context()
        if refusal is None:
            refusal = context.run(self._bind_isolation, terms.required, memory_bound)
        if refusal is not None:
            return refusal
        collect = request.collect_artifacts
        try:
            value = context.run(target, **request.arguments)
        except BaseException as exc:  # whatever the entry point raised is the outcome
            if memory_bound and type(exc) is MemoryError:
                return Reply(STATUS_MEMORY, _MEMORY_TEXT)
            if memory_bound and is_thread_start_failure(exc):
                # A thread the entry point needed could not get its stack
                # under the address-space bound: exhaustion, reported as
                # the bound rather than as the RuntimeError it surfaces as.
                return Reply(STATUS_MEMORY, _MEMORY_TEXT)
            if _exhausted_without_saying_so(exc, memory_bound):
                return Reply(STATUS_MEMORY, _MEMORY_TEXT)
            name, text = describe_exception(exc, terms.text_chars)
            kind = describe_tool_failure(exc)
            denied = describe_denial(exc, terms.text_chars)
            raised = Reply(
                STATUS_RAISED, text, type_name=name, kind=kind, denied=denied
            )
            return self._with_artifacts(raised, memory_bound) if collect else raised
        returned = Reply(STATUS_OK, value=value)
        return self._with_artifacts(returned, memory_bound) if collect else returned

    def _with_artifacts(self, reply: Reply, memory_bound: bool = False) -> Reply:
        """The reply with the files the entry point left, or without them and why.

        The working directory is the one the child started in; a worker that
        never started a run has none, and its reply carries no files. Files
        over the ceiling refuse a value with the not_serializable status; a
        raise keeps its type, text, kind and denial, carries no files, and
        says in its text that they were not returned. A file left out is
        named on descriptor 2, the entry point's standard error. Under a
        memory bound, a collection that ran out of memory is the memory
        status, whatever the entry point returned or raised.
        """
        if not self._work_dir:
            return reply
        skipped: list[str] = []
        try:
            found = collect_artifacts(
                self._work_dir,
                ARTIFACT_BYTES_CEILING,
                skipped,
                memory_bound=memory_bound,
            )
        except MemoryError:
            if not memory_bound:
                raise
            found = CollectedArtifacts.ran_out_of_memory()
        for note in skipped:
            line = f"fairlib: file not returned: {note}"
            _write_all(2, bounded_text(line, 400).encode("ascii", "replace") + b"\n")
        if found.out_of_memory:
            return Reply(STATUS_MEMORY, _MEMORY_TEXT)
        if found.refusal is not None:
            if reply.status != STATUS_RAISED:
                return Reply(STATUS_NOT_SERIALIZABLE, found.refusal)
            return Reply(
                reply.status,
                f"{reply.text} (Its files were not returned: {found.refusal})",
                type_name=reply.type_name,
                kind=reply.kind,
                denied=reply.denied,
            )
        if not found.files:
            return reply
        return Reply(
            reply.status,
            reply.text,
            value=reply.value,
            type_name=reply.type_name,
            kind=reply.kind,
            denied=reply.denied,
            artifacts=found.files,
        )

    def _write(self, message: Mapping[str, object]) -> bool:
        frame = encode_frame(message)
        return frame is not None and _write_all(self.reply_fd, frame)

    def send(self, reply: Reply) -> int:
        """Write the result frame and return the exit code that goes with it."""
        for stream in (sys.stdout, sys.stderr):
            try:
                stream.flush()
            except Exception:  # the entry point may have closed or replaced it
                pass
        frame = encode_frame(reply.message())
        if frame is None:
            reply = Reply(
                STATUS_NOT_SERIALIZABLE,
                "The entry point's return value is not plain JSON data that "
                "fits one frame.",
            )
            frame = encode_frame(reply.message())
        if frame is None or not _write_all(self.reply_fd, frame):
            return EXIT_CODES[STATUS_INTERNAL]
        return EXIT_CODES[reply.status]

    def _send_out_of_memory(self) -> int:
        """Report memory exhaustion with the frame encoded while memory was free."""
        if self._memory_frame is None:
            return self.send(Reply(STATUS_INTERNAL, "The child ran out of memory."))
        if not _write_all(self.reply_fd, self._memory_frame):
            return EXIT_CODES[STATUS_INTERNAL]
        return EXIT_CODES[STATUS_MEMORY]


def main() -> int:
    """Serve one request on the process's own descriptors; return the exit code."""
    return Worker(BACKEND_HOLDS_LEVEL_ARGUMENT in sys.argv[1:]).run()


if __name__ == "__main__":
    # The reply is written and the output streams are flushed by now. Leaving
    # through the interpreter's shutdown would wait for any thread the entry
    # point left running and run its exit handlers, holding a finished run
    # open until a bound ends it.
    os._exit(main())
