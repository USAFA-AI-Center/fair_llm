# <NOT_REVIEWED>
# action/tools/builtin_tools/_rooted_file_tool.py

"""
Shared foundation for the standard file tools.

Every standard file tool is confined to a single root directory granted at
construction; there is no default root. The helpers here resolve a
caller-supplied path against that root and reject any path that escapes it,
including by way of a symlink.
"""

import os
from pathlib import Path
from typing import List, Mapping

from pydantic_core import PydanticCustomError

from fairlib.core.errors import (
    CapabilityDeniedError,
    ConfigurationError,
    ToolInvocationError,
)
from fairlib.core.interfaces.tools import AbstractTool, SideEffect
from fairlib.core.limits import exact_int, exact_isinstance, exception_text, type_name
from fairlib.core.sandbox import JsonValue, PathGrants
from fairlib.core.security_context import current_security_manager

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


def normalize_root(root: "str | Path | None") -> Path:
    """Resolve and validate the confinement root at construction time.

    A missing or non-directory root, a root holding a NUL byte, or a ~name
    whose home directory cannot be determined, is a setup error, so it
    raises ConfigurationError here rather than failing on the first
    dispatch.
    """
    if root is None:
        raise ConfigurationError(
            "A standard file tool requires an explicit root directory; none was given."
        )
    if "\0" in str(root):
        # No filesystem path holds a NUL byte; resolving one raises a raw
        # ValueError.
        raise ConfigurationError(
            f"Standard file tool root {str(root)!r} holds a NUL byte, which no "
            "path can contain."
        )
    try:
        expanded = Path(root).expanduser()
    except RuntimeError as exc:
        # A leading ~name whose user has no home directory.
        raise ConfigurationError(
            f"Standard file tool root '{root}' names a home directory that "
            "cannot be determined."
        ) from exc
    resolved = expanded.resolve()
    if not resolved.is_dir():
        raise ConfigurationError(
            f"Standard file tool root '{resolved}' is not an existing directory."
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
        self._root = normalize_root(root)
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
