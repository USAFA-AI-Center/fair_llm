# <REVIEWED_APPROVED>
# fairlib/modules/action/tools/builtin_tools/glob_tool.py

"""
The glob tool: find files by name pattern, most-recently-modified first.

Matches are sorted newest first because recency is a strong relevance signal
in a working tree. Each match carries its size and modification time so the
agent can judge what to open without a second call.
"""

from typing import Annotated, List

from pydantic import AfterValidator, BaseModel, Field

from fairlib.core.errors import ToolInvocationError
from fairlib.core.types import ToolCallContext, ToolOutput
from fairlib.modules.action.tools._rooted import (
    RootedFileTool,
    checked_relative_pattern,
)


class GlobInput(BaseModel):
    """A glob pattern, matched against paths relative to the tool's root."""

    pattern: Annotated[str, AfterValidator(checked_relative_pattern)] = Field(
        description="Glob pattern relative to the root, e.g. '**/*.py' or 'src/*.md'.",
    )
    limit: int = Field(
        default=100,
        ge=1,
        le=1000,
        description="Maximum number of matches to return, most-recently-modified first.",
    )


class GlobMatch(BaseModel):
    """One matching path. modified is the modification time as epoch seconds."""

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
        "directory. Returns matching paths sorted by modification time, newest "
        "first, each with its size and modification time."
    )
    input_schema = GlobInput
    output_schema = GlobMatches

    async def acall(
        self, tool_input: GlobInput, context: ToolCallContext
    ) -> ToolOutput:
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

        candidates = self._glob(self._root, pattern, recursive=False)

        scored: List[tuple] = []
        for path in candidates:
            resolved = path.resolve()
            # A symlink in the tree could match yet point outside the root; drop
            # anything that does not stay confined.
            if resolved != self._root and not resolved.is_relative_to(self._root):
                continue
            # Capability path grants apply to every match, same as list/read.
            try:
                self._resolve(self._relative(resolved))
            except ToolInvocationError:
                continue
            try:
                stat = path.stat()
            except OSError:
                continue
            scored.append((stat.st_mtime, path, stat))

        # Newest first; equal times in path order, so a coarse clock gives
        # the same order on every run.
        scored.sort(key=lambda item: (-item[0], str(item[1])))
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
