# <NOT_REVIEWED>
# action/tools/_rooted.py

"""
Shared foundation for the tools confined to one root directory.

Every rooted tool, the standard file tools, the code-running tools and the
grading tools alike, is confined to a single root directory granted at
construction; there is no default root. The helpers here resolve a
caller-supplied path against that root and reject any path that escapes it,
including by way of a symlink. The code-running and grading tools read the
files a call needs from the root in the agent's process and send their
contents on: the code-running tools to an isolated child, which is never
granted the root, and the grading tools to their model.
"""

import asyncio
import base64
import os
from pathlib import Path
from typing import TYPE_CHECKING, Dict, List, Mapping, Tuple

from pydantic_core import PydanticCustomError

from fairlib.core.errors import (
    CapabilityDeniedError,
    ConfigurationError,
    ResourceBoundExceededError,
    SandboxUnavailableError,
    ToolInvocationError,
)
from fairlib.core.interfaces.tools import AbstractTool, SideEffect
from fairlib.core.limits import (
    exact_int,
    exact_isinstance,
    exception_text,
    limit,
    type_name,
)
from fairlib.core.sandbox import ComputeBounds, IsolationLevel, JsonValue, PathGrants
from fairlib.core.security_context import current_security_manager

if TYPE_CHECKING:
    from fairlib.core.interfaces.security import AbstractSecurityManager

# Bytes sampled from the head of a file to decide whether it is binary. A NUL in
# the sample is the conventional binary signal; a binary file is refused rather
# than decoded into garbage that pollutes the observation.
_BINARY_SNIFF_BYTES = 8192

# The largest errno os.strerror is asked to name; an OSError can carry any
# int, and one past a C int makes os.strerror raise.
_MAX_ERRNO = 2**31 - 1


def _checked_path(value: str, *, pattern: bool) -> str:
    """Refuse a path or glob no rooted tool can use, before any filesystem read.

    A NUL byte names no file. A glob is also refused when it is absolute or
    holds a '..' component, since pathlib would walk outside the root to
    match it.
    """
    if "\0" in value:
        raise PydanticCustomError(
            "path_holds_nul",
            "A path cannot hold a NUL byte; write the path without it.",
        )
    if pattern:
        text = value.strip()
        if text.startswith(("/", "~")) or ".." in text.split("/"):
            raise PydanticCustomError(
                "glob_not_relative",
                "A glob is relative to the tool's root: it cannot start with "
                "'/' or '~' or hold a '..' component.",
            )
    return value


# The validators of the rooted tools' input fields, a path and a glob matched
# under the root. Each tool writes its field as
# Annotated[str, AfterValidator(checked_relative_path)] in its own module, so
# the field's type is complete where the input model is declared; the refusal
# reaches the model as a ToolInputValidationError carrying the schema hint.
def checked_relative_path(value: str) -> str:
    """A rooted tool's path field, checked to hold no NUL byte.

    It is not checked to be relative or free of '..' here: the tool
    resolves it with resolve_within_root, which confines the resolved path
    to the root (an absolute path inside the root is accepted).
    """
    return _checked_path(value, pattern=False)


def checked_relative_pattern(value: str) -> str:
    """A rooted tool's glob field, checked to hold no NUL byte, be relative and hold no '..'."""
    return _checked_path(value, pattern=True)


def os_failure_text(exc: BaseException) -> str:
    """The text a file tool reports for a failed read or write.

    For an OSError carrying an errno it is the system's message for that
    number, so the host path the exception may also hold never reaches the
    model; otherwise it is exception_text, bounded.
    """
    if exact_isinstance(exc, OSError):
        number = exc.errno
        if exact_isinstance(number, int) and 0 < number <= _MAX_ERRNO:
            return os.strerror(number)
    return exception_text(exc)


def normalize_root(root: "str | Path | None", owner: str) -> Path:
    """Resolve and validate the confinement root of the tool named owner.

    A missing or non-directory root, a root holding a NUL byte, or a ~name
    whose home directory cannot be determined, is a setup error, so it
    raises ConfigurationError here rather than failing on the first
    dispatch.
    """
    if root is None:
        raise ConfigurationError(
            f"{owner} requires an explicit root directory; none was given."
        )
    if "\0" in str(root):
        # No filesystem path holds a NUL byte; resolving one raises a raw
        # ValueError.
        raise ConfigurationError(
            f"{owner} root {str(root)!r} holds a NUL byte, which no path can contain."
        )
    try:
        expanded = Path(root).expanduser()
    except RuntimeError as exc:
        # A leading ~name whose user has no home directory.
        raise ConfigurationError(
            f"{owner} root '{root}' names a home directory that cannot be determined."
        ) from exc
    resolved = expanded.resolve()
    if not resolved.is_dir():
        raise ConfigurationError(
            f"{owner} root '{resolved}' is not an existing directory."
        )
    return resolved


def resolve_within_root(root: Path, candidate: str, tool_name: str) -> Path:
    """Resolve a caller path against the root and confirm it stays inside it.

    The candidate is joined to the root, so an absolute candidate stands for
    itself and is accepted only when it lies inside the root. A parent
    traversal above the root and a symlink pointing outside it are each
    rejected as a ToolInvocationError. The returned path is the absolute,
    symlink-resolved location. When a capability bag is active on the
    dispatching security manager, the resolved path must also be granted;
    a refused read of that bag raises its ConfigurationError unchanged, a
    security refusal that ends the agent run rather than an observation.
    """
    target = (root / (candidate or "")).resolve()
    if target != root and not target.is_relative_to(root):
        raise ToolInvocationError(
            f"Path '{candidate}' resolves outside the tool's permitted root.",
            tool_name=tool_name,
        )
    security = current_security_manager()
    if security is not None:
        try:
            security.check_path_capability(str(target))
        except CapabilityDeniedError as exc:
            raise ToolInvocationError(
                str(exc),
                tool_name=tool_name,
                kind=ToolInvocationError.Kind.CAPABILITY_DENIED,
                retryable=False,
            ) from exc
    return target


def looks_binary(sample: bytes) -> bool:
    """Return whether a head sample of file bytes indicates a binary file."""
    return b"\x00" in sample


def is_binary_file(path: Path) -> bool:
    """Sniff the head of a file to decide whether it is binary."""
    with path.open("rb") as handle:
        return looks_binary(handle.read(_BINARY_SNIFF_BYTES))


class _RootedTool(AbstractTool):
    """Confinement base for a tool granted a single root directory.

    Holds the per-instance root and the resolve and relativize helpers. It
    declares no side effect or capability; the read-only and mutating bases
    below name those.
    """

    def __init__(self, root: "str | Path | None") -> None:
        """Confine the tool to root, an existing directory the caller grants.

        Raises:
            ConfigurationError: if root is missing, is not a directory, or
                names a home directory that cannot be determined.
        """
        self._root = normalize_root(root, type_name(self))
        # The root is the tool's path grant: read for a read-only tool and
        # written by a mutating one. An isolated child reaches it through
        # this declaration, with no capability bag the root itself and under
        # a bag the part of it the bag's path prefixes grant.
        granted = (str(self._root),)
        self.path_grants = (
            PathGrants(write=granted)
            if self.side_effect is SideEffect.MUTATING
            else PathGrants(read=granted)
        )

    @property
    def root(self) -> Path:
        """The absolute directory this tool is confined to."""
        return self._root

    def bounded_construction(self) -> Mapping[str, JsonValue]:
        """Return the root that rebuilds this tool in a bounded child.

        A subclass with further constructor parameters adds them, resolved
        here in the parent, so the child never reads them again from its
        own settings. The root is a construction argument; what an isolated
        child may reach of it is path_grants.
        """
        return {"root": str(self._root)}

    def _resolve(self, candidate: str) -> Path:
        """Resolve a caller path within the root, or raise ToolInvocationError."""
        return resolve_within_root(self._root, candidate, self.name)

    def _missing(self, what: str, candidate: str) -> ToolInvocationError:
        """The error for a path that does not exist under the root.

        It names the root by its directory name only, never its host path,
        and states the rule a model most often slips on: a path is relative
        to the root, so it does not start with the root's own name.
        """
        name = self._root.name
        return ToolInvocationError(
            f"{what} '{candidate}' does not exist. Paths are relative to the "
            f"tool's root directory '{name}': a file directly inside it is "
            f"'notes.txt', not '{name}/notes.txt'.",
            tool_name=self.name,
        )

    def _glob(self, base: Path, pattern: str, *, recursive: bool) -> List[Path]:
        """The paths under base matching pattern, or a ToolInvocationError.

        recursive matches at any depth below base (Path.rglob); otherwise
        the pattern is matched relative to base (Path.glob). A pattern in
        which '**' is part of a path component, or one pathlib refuses, is a
        typed error that says what a valid glob is. The '**' rule is checked
        here rather than left to pathlib, which accepts such a pattern on
        Python 3.13 and later.
        """
        if any("**" in part and part != "**" for part in Path(pattern).parts):
            raise self._invalid_glob(
                pattern, "'**' can only be an entire path component"
            )
        try:
            return list(base.rglob(pattern) if recursive else base.glob(pattern))
        except (ValueError, NotImplementedError) as exc:
            raise self._invalid_glob(pattern, exception_text(exc)) from exc

    def _invalid_glob(self, pattern: str, reason: str) -> ToolInvocationError:
        """The error for a glob no rooted tool can match, naming a valid one."""
        return ToolInvocationError(
            f"Invalid glob '{pattern}': {reason}. A glob is "
            "one relative pattern such as '*.py' or 'src/**/*.md', in "
            "which '**' stands alone as a whole path component; a "
            "comma-separated list is not a glob, so search one pattern "
            "per call.",
            tool_name=self.name,
            raw_output=reason,
        )

    def _relative(self, path: Path) -> str:
        """Render an absolute resolved path back as a root-relative string."""
        rel = path.relative_to(self._root).as_posix()
        return rel if rel != "." else ""


class RootedFileTool(_RootedTool):
    """Base for the read-only standard file tools.

    Declares a read-only side effect and the filesystem.read capability.
    """

    side_effect = SideEffect.READ_ONLY
    required_capability = "filesystem.read"


class RootedWriteTool(_RootedTool):
    """Base for the mutating standard file tools (write, edit).

    Declares a mutating side effect and the filesystem.write capability, and
    carries the per-instance byte cap that bounds a single write or edit.
    A write still cannot land outside the granted root.
    """

    side_effect = SideEffect.MUTATING
    required_capability = "filesystem.write"

    def __init__(
        self, root: "str | Path | None", max_bytes: "int | None" = None
    ) -> None:
        """Confine the tool to root and cap how many bytes a write may commit.

        max_bytes defaults to limits.files.max_write_bytes; 0 means unlimited.
        """
        from fairlib.core.config import resolve_setting

        super().__init__(root)
        cap = resolve_setting(max_bytes, "limits", "files", "max_write_bytes")
        self._max_bytes = exact_int(
            0 if cap is None else cap, f"{type_name(self)} max_bytes"
        )

    def bounded_construction(self) -> Mapping[str, JsonValue]:
        """Return the root and the byte cap this tool resolved at construction."""
        return {**super().bounded_construction(), "max_bytes": self._max_bytes}

    def _check_size(self, data: bytes, path: str) -> None:
        """Refuse a write whose byte length exceeds the per-instance cap."""
        if self._max_bytes and len(data) > self._max_bytes:
            raise ToolInvocationError(
                f"Refusing to write '{path}': {len(data)} bytes exceeds the "
                f"{self._max_bytes}-byte limit for this tool.",
                tool_name=self.name,
            )


# The most bytes of file content a rooted tool sends on in one call when
# limits.compute.request_bytes is 0: the longest request an isolated child
# reads. Files past it could never reach the child, so they are refused
# before more of them is read into memory.
SEND_CEILING_BYTES = 1 << 28

REPORT_CAP_CHARS = 64 * 1024
"""The most characters of each captured stream a code tool's report keeps,
its driver's cap and its own alike: the tail is kept, where a run's summary
and its traceback are."""

TRUNCATED = "[... earlier output truncated ...]\n"

TAIL_SOURCE = f"""
def _fairlib_tail(text, cap={REPORT_CAP_CHARS}):
    if len(text) <= cap:
        return text
    return {TRUNCATED!r} + text[-cap:]
"""
"""The tail helper of the code tools' drivers, fairlib's own source text."""


def tail(text: str) -> str:
    """text with only its last REPORT_CAP_CHARS characters, marked when cut."""
    if len(text) <= REPORT_CAP_CHARS:
        return text
    return TRUNCATED + text[-REPORT_CAP_CHARS:]


def wall_stop_text(exc: ResourceBoundExceededError) -> str:
    """The note a code tool's report carries for a run the wall bound ended.

    It follows the error output the run wrote before the bound, which the
    error carries already bounded.
    """
    partial = exc.stderr or ""
    return (partial + "\n" if partial else "") + (
        f"The run was stopped at the wall-clock bound of {exc.limit} seconds; "
        "the code may contain an infinite loop."
    )


COPY_SOURCE = """
def _fairlib_copy(files, directory):
    for name, data in files.items():
        path = os.path.join(directory, *name.split("/"))
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as handle:
            handle.write(base64.b64decode(data))
"""
"""The copy step of the code tools' drivers, fairlib's own source text.

It writes each file of a files mapping (a root-relative path to the file's
bytes as base64 text) under directory, keeping the relative paths. The
driver imports base64 and os before it."""


def send_budget() -> int:
    """The bytes of file content one call of a rooted tool may send on.

    limits.compute.request_bytes when it is set, never more than
    SEND_CEILING_BYTES; that ceiling when it is 0.
    """
    cap = limit("limits", "compute", "request_bytes")
    return min(cap, SEND_CEILING_BYTES) if cap else SEND_CEILING_BYTES


def _encoded_bytes(size: int) -> int:
    """The length of size bytes written as base64 text."""
    return 4 * ((size + 2) // 3)


class RootedContentTool(_RootedTool):
    """Base for a tool that reads files of its root and sends their content on.

    The tool runs in the agent's process and reads the files a call names
    there, under the containment rules of every rooted tool. The files one
    call sends may hold at most limits.compute.request_bytes together, or
    SEND_CEILING_BYTES when that is 0; past it the call is refused, typed
    and naming the file, before more is read. It declares no side effect or
    capability; its subclasses name those.
    """

    def _too_large(self, candidate: str) -> ToolInvocationError:
        """The refusal of a file that does not fit what one call may send."""
        return ToolInvocationError(
            f"'{candidate}' does not fit in one call: the files one call sends "
            f"may hold at most {send_budget()} bytes together "
            "(limits.compute.request_bytes).",
            tool_name=self.name,
            retryable=False,
        )

    def _regular_file(self, candidate: str) -> Path:
        """Resolve a caller path to a regular file under the root, or refuse it.

        The path follows the rooted tools' rules: it resolves within the
        root, links included, and the bound manager's capability bag grants
        it. A missing path and one that is not a regular file are refused,
        typed and naming it.
        """
        target = self._resolve(candidate)
        if not target.exists():
            raise self._missing("File", candidate)
        if not target.is_file():
            raise ToolInvocationError(
                f"Path '{candidate}' is not a file.", tool_name=self.name
            )
        return target

    def _read_bytes(self, candidate: str, allowance: int) -> bytes:
        """Read one regular file under the root, refusing it past allowance bytes.

        The path is checked as _regular_file checks it; a file the system
        cannot read is refused, typed and naming it.
        """
        target = self._regular_file(candidate)
        try:
            with target.open("rb") as handle:
                data = handle.read(max(allowance, 0) + 1)
        except OSError as exc:
            reason = os_failure_text(exc)
            raise ToolInvocationError(
                f"Could not read '{candidate}': {reason}",
                tool_name=self.name,
                raw_output=reason,
            ) from exc
        if len(data) > allowance:
            raise self._too_large(candidate)
        return data

    def _read_texts(self, *candidates: str) -> List[str]:
        """The UTF-8 text of each file, together within the send budget.

        A binary file is refused as the read tool refuses one, and a file
        that is not UTF-8 text is refused rather than decoded into
        replacement characters, so nothing mangled is sent on.
        """
        left = send_budget()
        texts: List[str] = []
        for candidate in candidates:
            data = self._read_bytes(candidate, left)
            left -= len(data)
            if looks_binary(data):
                raise ToolInvocationError(
                    f"File '{candidate}' appears to be binary; refusing to read.",
                    tool_name=self.name,
                )
            try:
                texts.append(data.decode("utf-8"))
            except UnicodeDecodeError as exc:
                raise ToolInvocationError(
                    f"File '{candidate}' is not UTF-8 text; save it as UTF-8.",
                    tool_name=self.name,
                ) from exc
        return texts


class RootedCodeTool(RootedContentTool):
    """Base for a tool that runs Python files of its root in an isolated child.

    The tool runs in the agent's process. It reads every file of its root
    there (see _read_tree) and sends their contents to a fixed driver of
    fairlib's own through the bound security manager's
    asandbox_code_execution, as bindings, never spliced into the driver's
    source; the driver writes them as copies in a run directory of the
    child's own (COPY_SOURCE). The child is never granted the root:
    path_grants is empty, and nothing the code does changes the files of
    the root.

    wall_seconds is required and greater than 0. Every other limit in
    fairlib is off by default, but a code-running tool always has a wall
    bound, since a run with none never returns from code that loops
    forever and the agent waiting on it hangs.
    """

    side_effect = SideEffect.MUTATING
    required_capability = "code_execution"

    def __init__(self, root: "str | Path | None", wall_seconds: float) -> None:
        """Confine the tool to root and bound each run by wall_seconds.

        Args:
            root: The existing directory whose files the tool runs.
            wall_seconds: The wall-clock seconds each run may take, the
                child's start-up included; greater than 0. It is clamped
                to limits.compute, never widened past it.

        Raises:
            ConfigurationError: root is missing or not a directory, or
                wall_seconds is not a number greater than 0 and finite.
        """
        super().__init__(root)
        # The root is read here, in the parent; the child that runs the code
        # is granted none of it.
        self.path_grants = PathGrants()
        # ComputeBounds refuses a bool, a negative value, NaN and an
        # infinity, typed; 0 is refused here.
        bounds = ComputeBounds(wall_seconds=wall_seconds)
        if bounds.wall_seconds <= 0:
            raise ConfigurationError(
                f"{type_name(self)} needs wall_seconds greater than 0, not "
                f"{bounds.wall_seconds}: a run with no wall-clock bound never "
                "returns from code that loops forever."
            )
        self._bounds = bounds

    @property
    def wall_seconds(self) -> float:
        """The wall-clock seconds each run may take."""
        return self._bounds.wall_seconds

    def bounded_construction(self) -> Mapping[str, JsonValue]:
        """Return the root and the wall bound that rebuild this tool."""
        return {**super().bounded_construction(), "wall_seconds": self.wall_seconds}

    def _bound_manager(self) -> "AbstractSecurityManager":
        """The security manager bound for this dispatch, or SandboxUnavailableError."""
        manager = current_security_manager()
        if manager is None:
            raise SandboxUnavailableError(
                f"{self.name} runs the code in an isolated child through the "
                "security manager the executor binds, and none is bound. Build "
                "the agent's executor with one: ToolExecutor(registry, "
                "BasicSecurityManager.from_settings(settings)).",
                required=IsolationLevel.ISOLATED,
                available=(),
            )
        return manager

    async def _case_files(self, candidate: str) -> Tuple[str, Dict[str, JsonValue]]:
        """The root-relative path of the file to run and every file of the root.

        The file to run is checked as _regular_file checks it; the files
        are read as _read_tree reads them, off the event loop, and returned
        as base64 text by their root-relative paths, the files binding of a
        driver's COPY_SOURCE. A file to run inside a __pycache__ directory
        is refused, typed and naming it, since a run does not copy those.
        """
        entry = self._relative(self._regular_file(candidate))
        # A root can hold many files; they are read off the event loop.
        files = await asyncio.to_thread(self._read_tree)
        if entry not in files:
            raise ToolInvocationError(
                f"'{candidate}' is in a __pycache__ directory, which a run does "
                "not copy.",
                tool_name=self.name,
            )
        return entry, {
            name: base64.b64encode(data).decode("ascii") for name, data in files.items()
        }

    def _read_tree(self) -> Dict[str, bytes]:
        """Every regular file under the root, by its root-relative path, as bytes.

        Directories named __pycache__ are not read: they hold the
        interpreter's bytecode cache, which a run rebuilds. Everything else
        is read whole, binary files included, or the call is refused, typed
        and naming the path: a link that leads out of the root or to a
        directory, a broken link, a special file such as a pipe, a name
        that is not UTF-8, a directory or file the system cannot read, and
        a file that would take the files past the send budget, counted as
        the base64 text and the names the run sends.
        """
        left = send_budget()
        files: Dict[str, bytes] = {}

        def unlisted(exc: OSError) -> None:
            where = self._relative(Path(exc.filename or self._root)) or "."
            reason = os_failure_text(exc)
            raise ToolInvocationError(
                f"Could not list '{where}': {reason}",
                tool_name=self.name,
                raw_output=reason,
            ) from exc

        for current, dirnames, filenames in os.walk(self._root, onerror=unlisted):
            here = Path(current)
            dirnames[:] = sorted(name for name in dirnames if name != "__pycache__")
            for name in dirnames:
                if (here / name).is_symlink():
                    raise ToolInvocationError(
                        f"'{self._name_of(here / name)}' is a link to a "
                        "directory, which a run does not copy; replace it with "
                        "the directory itself.",
                        tool_name=self.name,
                    )
            for name in sorted(filenames):
                relative = self._name_of(here / name)
                cost = len(relative.encode("utf-8"))
                if cost > left:
                    raise self._too_large(relative)
                data = self._read_bytes(relative, (left - cost) * 3 // 4)
                left -= cost + _encoded_bytes(len(data))
                files[relative] = data
        return files

    def _name_of(self, path: Path) -> str:
        """The root-relative name of a path under the root; refused when not UTF-8."""
        relative = path.relative_to(self._root).as_posix()
        try:
            relative.encode("utf-8")
        except UnicodeEncodeError as exc:
            raise ToolInvocationError(
                f"The name {relative!r} is not UTF-8 text, so a run cannot "
                "send it; rename it.",
                tool_name=self.name,
            ) from exc
        return relative
