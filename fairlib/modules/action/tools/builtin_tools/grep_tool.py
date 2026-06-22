# action/tools/builtin_tools/grep_tool.py

"""
The grep tool: search file contents by regular expression.

The search is pure Python over the file tree - it never shells out, so there is
no command-injection surface and the result is deterministic and cross
platform. The output leads with a per-file match-count summary before the
matching lines themselves, so an agent reads the shape of the result (which
files, how many hits) before the bodies, and can narrow with the path or glob
filter on a follow-up call. Binary files are skipped.
"""

import re
from pathlib import Path
from typing import List, Optional

from pydantic import BaseModel, Field

from fairlib.core.errors import ToolInvocationError
from fairlib.core.interfaces.tools import ToolOutput
from fairlib.modules.action.tools.builtin_tools._rooted_file_tool import RootedFileTool, is_binary_file


class GrepInput(BaseModel):
    """A regex, an optional scope within the root, and an optional file filter."""

    pattern: str = Field(description="Regular expression to search for in file contents.")
    path: str = Field(
        default="",
        description="File or directory within the root to search; empty searches the whole root.",
    )
    glob: Optional[str] = Field(
        default=None,
        description="Optional glob to restrict which files are searched, e.g. '*.py'.",
    )
    ignore_case: bool = Field(
        default=False, description="Match case-insensitively when true."
    )
    max_matches: int = Field(
        default=200,
        ge=1,
        le=5000,
        description="Maximum number of matching lines to return.",
    )


class GrepFileSummary(BaseModel):
    """How many lines matched in one file."""

    path: str
    match_count: int


class GrepMatch(BaseModel):
    """One matching line: its file, one-based line number, and the line text."""

    path: str
    line_number: int
    line: str


class GrepResult(ToolOutput):
    """Per-file match counts followed by the matching lines."""

    pattern: str
    file_summaries: List[GrepFileSummary]
    matches: List[GrepMatch]
    truncated: bool

    def render(self) -> str:
        if not self.matches:
            return f"No matches for /{self.pattern}/."
        summary = "\n".join(
            f"  {s.path}: {s.match_count}" for s in self.file_summaries
        )
        bodies = "\n".join(
            f"{m.path}:{m.line_number}: {m.line}" for m in self.matches
        )
        header = f"Matches for /{self.pattern}/ across {len(self.file_summaries)} file(s)"
        if self.truncated:
            header += " (truncated)"
        return f"{header}:\n{summary}\n\n{bodies}"


class GrepTool(RootedFileTool):
    """Search file contents by regex within the tool's root, pure Python."""

    name = "grep"
    description = (
        "Search file contents by regular expression within the allowed "
        "directory. Provide 'pattern' (a regex). Optionally scope with 'path' (a "
        "file or directory relative to the root) and 'glob' (a filter like "
        "'*.py'), and set 'ignore_case'. Returns per-file match counts followed "
        "by matching lines as 'path:line: text'. Binary files are skipped."
    )
    input_schema = GrepInput
    output_schema = GrepResult

    async def acall(self, tool_input: GrepInput) -> ToolOutput:
        flags = re.IGNORECASE if tool_input.ignore_case else 0
        try:
            regex = re.compile(tool_input.pattern, flags)
        except re.error as exc:
            raise ToolInvocationError(
                f"Invalid regular expression '{tool_input.pattern}': {exc}",
                tool_name=self.name,
                raw_output=str(exc),
            ) from exc

        scope = self._resolve(tool_input.path)
        if not scope.exists():
            raise ToolInvocationError(
                f"Search path '{tool_input.path}' does not exist.", tool_name=self.name
            )

        files = self._candidate_files(scope, tool_input.glob)

        matches: List[GrepMatch] = []
        counts: dict = {}
        truncated = False
        for file_path in files:
            if len(matches) >= tool_input.max_matches:
                truncated = True
                break
            rel = self._relative(file_path)
            for number, line in self._search_file(file_path, regex):
                if len(matches) >= tool_input.max_matches:
                    truncated = True
                    break
                matches.append(GrepMatch(path=rel, line_number=number, line=line))
                counts[rel] = counts.get(rel, 0) + 1

        summaries = [
            GrepFileSummary(path=path, match_count=count)
            for path, count in sorted(counts.items())
        ]
        return GrepResult(
            pattern=tool_input.pattern,
            file_summaries=summaries,
            matches=matches,
            truncated=truncated,
        )

    def _candidate_files(self, scope: Path, glob: Optional[str]) -> List[Path]:
        """The confined, glob-filtered set of files to search, in sorted order."""
        if scope.is_file():
            found = [scope]
        else:
            found = [p for p in scope.rglob(glob or "*") if p.is_file()]
        confined = []
        for path in found:
            resolved = path.resolve()
            if resolved == self._root or resolved.is_relative_to(self._root):
                confined.append(path)
        confined.sort()
        return confined

    def _search_file(self, path: Path, regex: "re.Pattern"):
        """Yield one-based line numbers and stripped text for matching lines.

        A file that cannot be read or that sniffs as binary yields nothing
        rather than failing the whole search.
        """
        try:
            if is_binary_file(path):
                return
            with path.open("r", encoding="utf-8", errors="replace") as handle:
                for number, line in enumerate(handle, start=1):
                    if regex.search(line):
                        yield number, line.rstrip("\n")
        except OSError:
            return
