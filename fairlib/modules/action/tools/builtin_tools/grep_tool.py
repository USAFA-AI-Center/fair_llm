# <REVIEWED_APPROVED>
# fairlib/modules/action/tools/builtin_tools/grep_tool.py

"""
The grep tool: search file contents by regular expression.

The search is pure Python over the file tree and never shells out, so there is
no command-injection surface. The output leads with a per-file match-count
summary before the matching lines, so an agent can narrow with the path or
glob filter on a follow-up call. Binary files are skipped.
"""

import re
from pathlib import Path
from typing import Annotated, List, Optional

from pydantic import AfterValidator, BaseModel, Field

from fairlib.core.errors import ToolInvocationError
from fairlib.core.limits import exception_text
from fairlib.core.types import ToolCallContext, ToolOutput
from fairlib.modules.action.tools._rooted import (
    RootedFileTool,
    checked_relative_path,
    checked_relative_pattern,
    is_binary_file,
)


class GrepInput(BaseModel):
    """A regex, an optional scope within the root, and an optional file filter."""

    pattern: str = Field(
        description="Regular expression to search for in file contents."
    )
    path: Annotated[str, AfterValidator(checked_relative_path)] = Field(
        default="",
        description="File or directory within the root to search; empty searches the whole root.",
    )
    glob: Optional[Annotated[str, AfterValidator(checked_relative_pattern)]] = Field(
        default=None,
        description=(
            "Optional glob to restrict which files are searched, matched at any "
            "depth below path, so '*.py' chooses every .py file, those directly "
            "in path included. One pattern per call; leave it out to search "
            "every file."
        ),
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


# How many of the files it searched a GrepResult names.
_NAMED_FILES = 20


class GrepResult(ToolOutput):
    """Per-file match counts followed by the matching lines.

    files_searched names the first 20 of the files it searched, relative to
    the root and in search order, searched_count counts them all, and glob is
    the filter the call gave, so a search with no match can say what it
    searched.
    """

    pattern: str
    glob: Optional[str] = None
    files_searched: List[str]
    searched_count: int
    file_summaries: List[GrepFileSummary]
    matches: List[GrepMatch]
    truncated: bool

    def render(self) -> str:
        if not self.matches:
            count = self.searched_count
            if not count and self.glob is not None:
                return (
                    f"No file matched the glob '{self.glob}', "
                    f"so no file was searched for /{self.pattern}/."
                )
            if not count:
                return f"No file was searched for /{self.pattern}/."
            names = ", ".join(self.files_searched)
            if count > len(self.files_searched):
                names += f", and {count - len(self.files_searched)} more"
            return (
                f"No matches for /{self.pattern}/ in the {count} "
                f"file(s) searched: {names}."
            )
        summary = "\n".join(f"  {s.path}: {s.match_count}" for s in self.file_summaries)
        bodies = "\n".join(f"{m.path}:{m.line_number}: {m.line}" for m in self.matches)
        header = (
            f"Matches for /{self.pattern}/ across {len(self.file_summaries)} file(s)"
        )
        if self.truncated:
            header += " (truncated)"
        return f"{header}:\n{summary}\n\n{bodies}"


class GrepTool(RootedFileTool):
    """Search file contents by regex within the tool's root, pure Python."""

    name = "grep"
    description = (
        "Search file contents by regular expression within the allowed "
        "directory. Returns per-file match counts followed by matching lines as "
        "'path:line: text'. Binary files are skipped."
    )
    input_schema = GrepInput
    output_schema = GrepResult

    async def acall(
        self, tool_input: GrepInput, context: ToolCallContext
    ) -> ToolOutput:
        flags = re.IGNORECASE if tool_input.ignore_case else 0
        try:
            regex = re.compile(tool_input.pattern, flags)
        except re.error as exc:
            reason = exception_text(exc)
            raise ToolInvocationError(
                f"Invalid regular expression '{tool_input.pattern}': {reason}",
                tool_name=self.name,
                raw_output=reason,
            ) from exc

        scope = self._resolve(tool_input.path)
        if not scope.exists():
            raise self._missing("Search path", tool_input.path)

        files = self._candidate_files(scope, tool_input.glob)

        matches: List[GrepMatch] = []
        counts: dict = {}
        searched: List[str] = []
        truncated = False
        for file_path in files:
            if len(matches) >= tool_input.max_matches:
                truncated = True
                break
            rel = self._relative(file_path)
            searched.append(rel)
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
            glob=tool_input.glob,
            files_searched=searched[:_NAMED_FILES],
            searched_count=len(searched),
            file_summaries=summaries,
            matches=matches,
            truncated=truncated,
        )

    def _candidate_files(self, scope: Path, glob: Optional[str]) -> List[Path]:
        """The confined, glob-filtered set of files to search, in sorted order.

        Each file is checked where it resolves to, as read_file checks it: a
        symlink inside the root or a granted prefix that points outside it is
        left out, so its target is never read.
        """
        if scope.is_file():
            found = [scope]
        else:
            found = [
                p for p in self._glob(scope, glob or "*", recursive=True) if p.is_file()
            ]
        confined = []
        for path in found:
            resolved = path.resolve()
            if resolved != self._root and not resolved.is_relative_to(self._root):
                continue
            try:
                self._resolve(self._relative(resolved))
            except ToolInvocationError:
                continue
            confined.append(path)
        confined.sort()
        return confined

    def _search_file(self, path: Path, regex: "re.Pattern"):
        """Yield one-based line numbers and the text without its line end for matching lines.

        Lines end where str.splitlines ends one, the rule read_file numbers
        lines by, so a match's number is the start_line that reads it. A
        file that cannot be read or that sniffs as binary yields nothing
        rather than failing the whole search.
        """
        try:
            if is_binary_file(path):
                return
            number = 0
            with path.open(
                "r", encoding="utf-8", errors="replace", newline=""
            ) as handle:
                for chunk in handle:
                    for line in chunk.splitlines():
                        number += 1
                        if regex.search(line):
                            yield number, line
        except OSError:
            return
