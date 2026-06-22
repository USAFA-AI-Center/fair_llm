# action/tools/builtin_tools/_rooted_file_tool.py

"""
Shared foundation for the read-only standard file tools.

Every standard file tool is confined to a single root directory granted at
construction. The composition root passes an explicit root; there is no
default, so a tool can never reach a path the caller did not intend. The
helpers here resolve a caller-supplied path against that root and reject any
path that escapes it, including by way of a symlink. A tool that touches the
filesystem is a potential attack surface, so confinement lives on the tool
itself rather than being assumed of the environment.
"""

from pathlib import Path

from fairlib.core.errors import ConfigurationError, ToolInvocationError
from fairlib.core.interfaces.tools import AbstractTool, SideEffect

# Read cap for a single file. A file larger than this is read up to the cap and
# reported as truncated, so a navigation tool never pulls an unbounded blob into
# the agent's context. Progressive disclosure: the agent opens a window, sees
# the true byte size, and asks for more if it needs it.
DEFAULT_MAX_BYTES = 1_000_000

# Write cap for a single file. A write or edit whose result exceeds this is
# refused rather than committed, so a tool cannot exhaust the disk under the
# granted root in a loop. Mirrors the read cap above; configurable per instance.
DEFAULT_MAX_WRITE_BYTES = 1_000_000

# Bytes sampled from the head of a file to decide whether it is binary. A NUL in
# the sample is the conventional binary signal; a binary file is refused rather
# than decoded into garbage that pollutes the observation.
_BINARY_SNIFF_BYTES = 8192


def normalize_root(root: "str | Path | None") -> Path:
    """Resolve and validate the confinement root at construction time.

    A standard file tool requires an explicit, existing directory as its root.
    A missing or non-directory root is a setup error the caller must fix before
    any call can succeed, so it raises ConfigurationError rather than failing
    later on the first dispatch.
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

    The candidate is interpreted relative to the root. An absolute candidate, a
    parent-traversal that climbs above the root, and a symlink that points
    outside the root all resolve to a path that is not under the root; each is
    rejected as a ToolInvocationError carrying the tool name. The returned path
    is the absolute, symlink-resolved location, which is what the tool reads.
    """
    target = (root / (candidate or "")).resolve()
    if target != root and not target.is_relative_to(root):
        raise ToolInvocationError(
            f"Path '{candidate}' resolves outside the tool's permitted root.",
            tool_name=tool_name,
        )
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
    declares no side effect or capability of its own: confinement is orthogonal
    to whether a tool reads or writes, so a concrete base above it (read-only or
    mutating) names those. Each concrete tool sets name, description, and the
    input and output schemas, and implements acall.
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

    Declares a read-only side effect (safe to run in parallel and to cache) and
    a filesystem.read capability hook. The capability value is real now; its
    enforcement is wired by a later task, so declaring it here gives that task a
    tool to gate.
    """

    side_effect = SideEffect.READ_ONLY
    required_capability = "filesystem.read"


class RootedWriteTool(_RootedTool):
    """Base for the mutating standard file tools (write, edit).

    Declares a mutating side effect (run sequentially, never cached) and a
    filesystem.write capability hook, the most-restrictive class for a tool that
    changes local files. Confinement is inherited unchanged: a write still
    cannot land outside the granted root. Carries the per-instance byte cap that
    bounds how much a single write or edit may commit. Enforcement of the
    capability arrives with a later task.
    """

    side_effect = SideEffect.MUTATING
    required_capability = "filesystem.write"

    def __init__(self, root: "str | Path | None", max_bytes: int = DEFAULT_MAX_WRITE_BYTES) -> None:
        """Confine the tool to root and cap how many bytes a write may commit."""
        super().__init__(root)
        self._max_bytes = max_bytes

    def _check_size(self, data: bytes, path: str) -> None:
        """Refuse a write whose byte length exceeds the per-instance cap."""
        if len(data) > self._max_bytes:
            raise ToolInvocationError(
                f"Refusing to write '{path}': {len(data)} bytes exceeds the "
                f"{self._max_bytes}-byte limit for this tool.",
                tool_name=self.name,
            )
