# action/tools/builtin_tools/_rooted_file_tool.py

"""
Shared foundation for the standard file tools.

Every standard file tool is confined to a single root directory granted at
construction; there is no default root. The helpers here resolve a
caller-supplied path against that root and reject any path that escapes it,
including by way of a symlink.
"""

from pathlib import Path
from typing import List, Mapping

from fairlib.core.errors import (
    CapabilityDeniedError,
    ConfigurationError,
    ToolInvocationError,
)
from fairlib.core.interfaces.tools import AbstractTool, SideEffect
from fairlib.core.limits import exception_text
from fairlib.core.sandbox import JsonValue
from fairlib.core.security_context import current_security_manager

# Bytes sampled from the head of a file to decide whether it is binary. A NUL in
# the sample is the conventional binary signal; a binary file is refused rather
# than decoded into garbage that pollutes the observation.
_BINARY_SNIFF_BYTES = 8192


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

    An absolute candidate, a parent traversal above the root, and a symlink
    pointing outside the root are each rejected as a ToolInvocationError. The
    returned path is the absolute, symlink-resolved location. When a capability
    bag is active on the dispatching security manager, the resolved path must
    also be granted.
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

    @property
    def root(self) -> Path:
        """The absolute directory this tool is confined to."""
        return self._root

    def bounded_construction(self) -> Mapping[str, JsonValue]:
        """Return the root that rebuilds this tool in a bounded child.

        A subclass with further constructor parameters adds them, resolved
        here in the parent, so the child never reads them again from its
        own settings. The root is a construction argument, not a grant: an
        isolated child reaches the root only when the manager's capability
        bag grants it, and with no bag it reaches nothing under the root.
        """
        return {"root": str(self._root)}

    def _resolve(self, candidate: str) -> Path:
        """Resolve a caller path within the root, or raise ToolInvocationError."""
        return resolve_within_root(self._root, candidate, self.name)

    def _glob(self, base: Path, pattern: str, *, recursive: bool) -> List[Path]:
        """The paths under base matching pattern, or a ToolInvocationError.

        recursive matches at any depth below base (Path.rglob); otherwise
        the pattern is matched relative to base (Path.glob). A pattern
        pathlib refuses is a typed error that says what a valid glob is.
        """
        try:
            return list(base.rglob(pattern) if recursive else base.glob(pattern))
        except (ValueError, NotImplementedError) as exc:
            raise ToolInvocationError(
                f"Invalid glob '{pattern}': {exception_text(exc)}. A glob is "
                "one relative pattern such as '*.py' or 'src/**/*.md', in "
                "which '**' stands alone as a whole path component; a "
                "comma-separated list is not a glob, so search one pattern "
                "per call.",
                tool_name=self.name,
                raw_output=exception_text(exc),
            ) from exc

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
        self._max_bytes = int(
            resolve_setting(max_bytes, "limits", "files", "max_write_bytes") or 0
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
