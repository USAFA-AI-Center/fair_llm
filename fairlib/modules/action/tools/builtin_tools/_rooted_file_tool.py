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

from fairlib.core.errors import (
    CapabilityDeniedError,
    ConfigurationError,
    ToolInvocationError,
)
from fairlib.core.interfaces.tools import AbstractTool, SideEffect
from fairlib.core.security_context import current_security_manager

# Bytes sampled from the head of a file to decide whether it is binary. A NUL in
# the sample is the conventional binary signal; a binary file is refused rather
# than decoded into garbage that pollutes the observation.
_BINARY_SNIFF_BYTES = 8192


def normalize_root(root: "str | Path | None") -> Path:
    """Resolve and validate the confinement root at construction time.

    A missing or non-directory root is a setup error, so it raises
    ConfigurationError here rather than failing on the first dispatch.
    """
    if root is None:
        raise ConfigurationError(
            "A standard file tool requires an explicit root directory; none was given."
        )
    resolved = Path(root).expanduser().resolve()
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


def _recheck_opened_fd(root: Path, fd: int, tool_name: str, candidate: str) -> None:
    """Confirm an opened fd still resolves under root (post-resolve TOCTOU)."""
    try:
        opened = Path(f"/proc/self/fd/{fd}").resolve()
    except OSError:
        # Non-Linux: O_NOFOLLOW already refused a final-component symlink.
        return
    if opened != root and not opened.is_relative_to(root):
        raise ToolInvocationError(
            f"Path '{candidate}' resolves outside the tool's permitted root.",
            tool_name=tool_name,
        )


def open_nofollow_under_root(
    root: Path,
    target: Path,
    tool_name: str,
    *,
    candidate: str,
    flags: int,
    mode: int = 0o666,
) -> int:
    """Open ``target`` without following a final-component symlink, then recheck.

    Raises ToolInvocationError when the open fails or the opened inode escapes
    the granted root (symlink swap after resolve_within_root).
    """
    nofollow = getattr(os, "O_NOFOLLOW", 0)
    open_flags = int(flags) | nofollow | getattr(os, "O_BINARY", 0)
    try:
        fd = os.open(str(target), open_flags, mode)
    except OSError as exc:
        raise ToolInvocationError(
            f"Could not open '{candidate}' without following a symlink: {exc}",
            tool_name=tool_name,
            raw_output=str(exc),
        ) from exc
    try:
        _recheck_opened_fd(root, fd, tool_name, candidate)
    except Exception:
        os.close(fd)
        raise
    return fd


def read_bytes_nofollow(
    root: Path, target: Path, tool_name: str, *, candidate: str, max_bytes: int = 0
) -> tuple[bytes, int]:
    """Read file bytes via O_NOFOLLOW open+recheck; return (data, size_bytes)."""
    fd = open_nofollow_under_root(
        root, target, tool_name, candidate=candidate, flags=os.O_RDONLY
    )
    try:
        size_bytes = os.fstat(fd).st_size
        if max_bytes and max_bytes > 0:
            data = os.read(fd, max_bytes)
        else:
            chunks: list[bytes] = []
            while True:
                chunk = os.read(fd, 1024 * 1024)
                if not chunk:
                    break
                chunks.append(chunk)
            data = b"".join(chunks)
        return data, size_bytes
    finally:
        os.close(fd)


def write_bytes_nofollow(
    root: Path, target: Path, tool_name: str, *, candidate: str, data: bytes
) -> None:
    """Replace file contents via O_NOFOLLOW open+recheck (edit path)."""
    fd = open_nofollow_under_root(
        root,
        target,
        tool_name,
        candidate=candidate,
        flags=os.O_WRONLY | os.O_TRUNC,
    )
    try:
        view = memoryview(data)
        while view:
            written = os.write(fd, view)
            view = view[written:]
    finally:
        os.close(fd)


def create_bytes_nofollow(
    root: Path, target: Path, tool_name: str, *, candidate: str, data: bytes
) -> None:
    """Exclusive-create via O_NOFOLLOW open+recheck (write_file path).

    On recheck failure after create, unlink the opened inode so a parent
    symlink race cannot leave a file outside the granted root. FileExistsError
    propagates so callers can map it to a typed tool error.
    """
    nofollow = getattr(os, "O_NOFOLLOW", 0)
    open_flags = (
        os.O_WRONLY
        | os.O_CREAT
        | os.O_EXCL
        | nofollow
        | getattr(os, "O_BINARY", 0)
    )
    try:
        fd = os.open(str(target), open_flags, 0o666)
    except FileExistsError:
        raise
    except OSError as exc:
        if getattr(exc, "errno", None) == getattr(os, "EEXIST", 17):
            raise FileExistsError(str(exc)) from exc
        raise ToolInvocationError(
            f"Could not open '{candidate}' without following a symlink: {exc}",
            tool_name=tool_name,
            raw_output=str(exc),
        ) from exc
    try:
        _recheck_opened_fd(root, fd, tool_name, candidate)
    except Exception:
        try:
            os.unlink(f"/proc/self/fd/{fd}")
        except OSError:
            pass
        os.close(fd)
        raise
    try:
        view = memoryview(data)
        while view:
            written = os.write(fd, view)
            view = view[written:]
    except Exception:
        try:
            os.unlink(f"/proc/self/fd/{fd}")
        except OSError:
            pass
        raise
    finally:
        os.close(fd)


def iter_text_lines_nofollow(
    root: Path, target: Path, tool_name: str, *, candidate: str
):
    """Yield one-based (line_number, line) via O_NOFOLLOW open+recheck."""
    fd = open_nofollow_under_root(
        root, target, tool_name, candidate=candidate, flags=os.O_RDONLY
    )
    try:
        with os.fdopen(fd, "r", encoding="utf-8", errors="replace", closefd=True) as handle:
            fd = -1  # ownership transferred to handle
            for number, line in enumerate(handle, start=1):
                yield number, line.rstrip("\n")
    finally:
        if fd >= 0:
            os.close(fd)


def looks_binary(sample: bytes) -> bool:
    """Return whether a head sample of file bytes indicates a binary file."""
    return b"\x00" in sample


def is_binary_file(
    path: Path, *, root: "Path | None" = None, tool_name: str = ""
) -> bool:
    """Sniff the head of a file to decide whether it is binary.

    When ``root`` is supplied, open with O_NOFOLLOW and recheck under root.
    """
    if root is None:
        with path.open("rb") as handle:
            return looks_binary(handle.read(_BINARY_SNIFF_BYTES))
    data, _ = read_bytes_nofollow(
        root,
        path,
        tool_name or "file",
        candidate=str(path),
        max_bytes=_BINARY_SNIFF_BYTES,
    )
    return looks_binary(data)


class _RootedTool(AbstractTool):
    """Confinement base for a tool granted a single root directory.

    Holds the per-instance root and the resolve and relativize helpers. It
    declares no side effect or capability; the read-only and mutating bases
    below name those.
    """

    def __init__(self, root: "str | Path | None") -> None:
        """Confine the tool to root, an existing directory the caller grants.

        Raises:
            ConfigurationError: if root is missing or is not a directory.
        """
        self._root = normalize_root(root)

    @property
    def root(self) -> Path:
        """The absolute directory this tool is confined to."""
        return self._root

    def _resolve(self, candidate: str) -> Path:
        """Resolve a caller path within the root, or raise ToolInvocationError."""
        return resolve_within_root(self._root, candidate, self.name)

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

    def _check_size(self, data: bytes, path: str) -> None:
        """Refuse a write whose byte length exceeds the per-instance cap."""
        if self._max_bytes and len(data) > self._max_bytes:
            raise ToolInvocationError(
                f"Refusing to write '{path}': {len(data)} bytes exceeds the "
                f"{self._max_bytes}-byte limit for this tool.",
                tool_name=self.name,
            )
