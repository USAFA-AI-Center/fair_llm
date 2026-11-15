# <REVIEWED_APPROVED>
# fairlib/modules/action/tools/builtin_tools/read_file.py

"""
The read tool: return a window of a text file's contents.

A start line, numbered from 1 as the output's header numbers lines, and a
limit select a window, and a byte cap bounds how much is ever pulled into
context. The output carries the true byte size and a truncated flag, so the
agent knows whether there is more to fetch. A start line past the end is
refused with the file's line count, and a binary file is refused.
"""

from typing import Annotated, Mapping, Optional

from pydantic import AfterValidator, BaseModel, Field

from fairlib.core.errors import ToolInvocationError
from fairlib.core.limits import exact_int
from fairlib.core.sandbox import JsonValue
from fairlib.core.types import ToolCallContext, ToolOutput
from fairlib.modules.action.tools._rooted import (
    RootedFileTool,
    checked_relative_path,
    looks_binary,
    os_failure_text,
)


class ReadFileInput(BaseModel):
    """A path within the tool's root and an optional line window."""

    path: Annotated[str, AfterValidator(checked_relative_path)] = Field(
        description="File path relative to the tool's root directory."
    )
    start_line: int = Field(
        default=1,
        ge=1,
        description="Number of the first line to read; the file's first line is 1.",
    )
    limit: Optional[int] = Field(
        default=None,
        ge=1,
        description="Maximum number of lines to return; omit to read to the byte cap.",
    )


class FileContent(ToolOutput):
    """A window of a file's text plus the signals an agent needs to read on.

    start_line is the number of the first line returned, counting the file's
    first line as 1. total_lines counts the lines actually read, which
    equals the file's line count unless the byte cap truncated the read.
    size_bytes is the file's true size on disk regardless of the cap, so a
    truncated read still advertises how much remains.
    """

    path: str
    content: str
    start_line: int
    returned_lines: int
    total_lines: int
    size_bytes: int
    truncated: bool

    def render(self) -> str:
        last = self.start_line + self.returned_lines - 1
        span = (
            f"lines {self.start_line}-{last} of {self.total_lines}"
            if self.returned_lines
            else "no lines"
        )
        header = f"{self.path} ({span}, {self.size_bytes} bytes"
        if self.truncated:
            header += ", truncated"
        header += ")"
        return f"{header}\n{self.content}"


def _past_the_end(
    tool_input: ReadFileInput, total_lines: int, capped: bool, read_bytes: int
) -> str:
    """The refusal of a start_line past the last line read, stating the line count."""
    count = f"{total_lines} line" + ("" if total_lines == 1 else "s")
    if capped:
        return (
            f"start_line {tool_input.start_line} is past the {count} of "
            f"'{tool_input.path}' that its first {read_bytes} bytes hold, all "
            "that this tool reads."
        )
    return (
        f"start_line {tool_input.start_line} is past the end of "
        f"'{tool_input.path}', which has {count}."
    )


class ReadFileTool(RootedFileTool):
    """Read a text file confined to the tool's root, windowed by line."""

    name = "read_file"
    description = (
        "Read the contents of a text file within the allowed directory, "
        "optionally a line window of a large file. Returns the text with the "
        "file's size and whether the read was truncated. Binary files are not read."
    )
    input_schema = ReadFileInput
    output_schema = FileContent

    def __init__(self, root, max_bytes: "int | None" = None):
        """max_bytes defaults to limits.files.max_read_bytes; 0 reads whole files."""
        from fairlib.core.config import resolve_setting

        super().__init__(root)
        cap = resolve_setting(max_bytes, "limits", "files", "max_read_bytes")
        self._max_bytes = exact_int(0 if cap is None else cap, "ReadFileTool max_bytes")

    def bounded_construction(self) -> Mapping[str, JsonValue]:
        """Return the root and the byte cap this tool resolved at construction."""
        return {**super().bounded_construction(), "max_bytes": self._max_bytes}

    async def acall(
        self, tool_input: ReadFileInput, context: ToolCallContext
    ) -> ToolOutput:
        target = self._resolve(tool_input.path)
        if not target.exists():
            raise self._missing("File", tool_input.path)
        if not target.is_file():
            raise ToolInvocationError(
                f"Path '{tool_input.path}' is not a file.", tool_name=self.name
            )

        size_bytes = target.stat().st_size
        try:
            with target.open("rb") as handle:
                raw = handle.read(self._max_bytes or -1)
        except OSError as exc:
            reason = os_failure_text(exc)
            raise ToolInvocationError(
                f"Could not read '{tool_input.path}': {reason}",
                tool_name=self.name,
                raw_output=reason,
            ) from exc

        if looks_binary(raw):
            raise ToolInvocationError(
                f"File '{tool_input.path}' appears to be binary; refusing to read.",
                tool_name=self.name,
            )

        size_truncated = size_bytes > len(raw)
        text = raw.decode("utf-8", errors="replace")
        lines = text.splitlines()
        total_lines = len(lines)

        if tool_input.start_line > max(total_lines, 1):
            raise ToolInvocationError(
                _past_the_end(tool_input, total_lines, size_truncated, len(raw)),
                tool_name=self.name,
            )
        start = tool_input.start_line - 1
        end = total_lines if tool_input.limit is None else start + tool_input.limit
        window = lines[start:end]
        window_truncated = end < total_lines

        return FileContent(
            path=self._relative(target),
            content="\n".join(window),
            start_line=tool_input.start_line,
            returned_lines=len(window),
            total_lines=total_lines,
            size_bytes=size_bytes,
            truncated=size_truncated or window_truncated,
        )
