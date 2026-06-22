# action/tools/builtin_tools/glob_tool.py

"""
The glob tool: find files by name pattern, most-recently-modified first.

Matches are returned sorted by modification time, newest first, because in a
working tree recency is a strong relevance signal - the files an agent most
likely wants are the ones that changed last. Each match carries its size and
modification time so the agent can judge what to open without a second call.
"""

from typing import List

from pydantic import BaseModel, Field

from fairlib.core.errors import ToolInvocationError
from fairlib.core.interfaces.tools import ToolOutput
from fairlib.modules.action.tools.builtin_tools._rooted_file_tool import RootedFileTool


class GlobInput(BaseModel):
    """A glob pattern, matched against paths relative to the tool's root."""

    pattern: str = Field(
        description="Glob pattern relative to the root, e.g. '**/*.py' or 'src/*.md'.",
    )
    limit: int = Field(
        default=100,
        ge=1,
        le=1000,
        description="Maximum number of matches to return, most-recently-modified first.",
    )


class GlobMatch(BaseModel):
    """One matching path and its relevance signals.

    modified is the modification time as epoch seconds.
    """

    path: str
    is_dir: bool
    size_bytes: int
    modified: float


class GlobMatches(ToolOutput):
    """Paths matching a glob, newest first, with a truncated flag."""

    pattern: str
    matches: List[GlobMatch]
    truncated: bool

    def render(self) -> str:
        if not self.matches:
            return f"No matches for '{self.pattern}'."
        rows = [(m.path + "/" if m.is_dir else m.path) for m in self.matches]
        header = f"{len(self.matches)} match(es) for '{self.pattern}'"
        if self.truncated:
            header += " (truncated)"
        return header + ":\n" + "\n".join(rows)


class GlobTool(RootedFileTool):
    """Find files by glob pattern within the tool's root, newest first."""

    name = "glob"
    description = (
        "Find files and directories by glob pattern within the allowed "
        "directory. Provide 'pattern' relative to the root (use '**' to recurse, "
        "e.g. '**/*.py'). Returns matching paths sorted by modification time, "
        "newest first, each with its size and modification time."
    )
    input_schema = GlobInput
    output_schema = GlobMatches

    async def acall(self, tool_input: GlobInput) -> ToolOutput:
        pattern = tool_input.pattern.strip()
        if not pattern:
            raise ToolInvocationError(
                "Glob pattern must not be empty.", tool_name=self.name
            )
        if pattern.startswith("/") or pattern.startswith("~"):
            raise ToolInvocationError(
                "Glob pattern must be relative to the root, not absolute.",
                tool_name=self.name,
            )

        try:
            candidates = list(self._root.glob(pattern))
        except (ValueError, NotImplementedError) as exc:
            raise ToolInvocationError(
                f"Invalid glob pattern '{pattern}': {exc}",
                tool_name=self.name,
                raw_output=str(exc),
            ) from exc

        scored: List[tuple] = []
        for path in candidates:
            resolved = path.resolve()
            # A symlink in the tree could match yet point outside the root; drop
            # anything that does not stay confined.
            if resolved != self._root and not resolved.is_relative_to(self._root):
                continue
            try:
                stat = path.stat()
            except OSError:
                continue
            scored.append((stat.st_mtime, path, stat))

        scored.sort(key=lambda item: item[0], reverse=True)
        truncated = len(scored) > tool_input.limit
        scored = scored[: tool_input.limit]

        matches = [
            GlobMatch(
                path=self._relative(path),
                is_dir=path.is_dir(),
                size_bytes=stat.st_size,
                modified=mtime,
            )
            for mtime, path, stat in scored
        ]
        return GlobMatches(pattern=pattern, matches=matches, truncated=truncated)
