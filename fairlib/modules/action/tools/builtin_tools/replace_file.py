# <NOT_REVIEWED>
# action/tools/builtin_tools/replace_file.py

"""
The replace tool: give an existing text file a whole new text.

The file must already exist under the root, and it is written in place, the
same file opened and truncated, so its identity and permissions stay. A
directory, a binary file, content over the byte cap and content equal to the
file's current text are refused, and the file is then unchanged. The result
shows the file as it now reads: whole when it has 100 lines or fewer,
otherwise its first 100 lines, fewer when those are too long to show, with
the lines not shown named and how to read them.
"""

import asyncio
from pathlib import Path
from typing import Annotated, Optional

from pydantic import AfterValidator, BaseModel, Field

from fairlib.core.errors import ToolInvocationError
from fairlib.core.interfaces.tools import ToolOutput
from fairlib.modules.action.tools._rooted import (
    RootedWriteTool,
    checked_relative_path,
    is_binary_file,
    os_failure_text,
)
from fairlib.modules.action.tools.builtin_tools._file_view import (
    reading,
    shown_file,
    window,
)


class ReplaceFileInput(BaseModel):
    """A path within the root and the file's whole new text."""

    path: Annotated[str, AfterValidator(checked_relative_path)] = Field(
        description="File path relative to the tool's root directory."
    )
    content: str = Field(description="The file's whole new text.")


class ReplaceResult(ToolOutput):
    """A replaced file: its new byte size and the file as it now reads.

    total_lines is the file's line count. excerpt holds lines shown_first to
    shown_last as they now read, without line numbers: the whole file when
    it has 100 lines or fewer, otherwise its first 100 lines, fewer when
    those are too long to show. It is None when the first line alone is too
    long to show.
    """

    path: str
    bytes_written: int
    total_lines: int
    shown_first: int
    shown_last: int
    excerpt: Optional[str]

    def render(self) -> str:
        head = f"Replaced {self.path} ({self.bytes_written} bytes)."
        if not self.total_lines:
            return f"{head} The file is now empty."
        if self.excerpt is None:
            where = reading(self.shown_first, self.shown_last)
            return f"{head} The file's text is too long to show here: read {where}."
        return shown_file(
            head, self.total_lines, self.shown_first, self.shown_last, self.excerpt
        )


class ReplaceFileTool(RootedWriteTool):
    """Replace the whole text of an existing text file within the root."""

    name = "replace_file"
    description = (
        "Replace the whole text of an existing text file within the allowed "
        "directory. Fails if the file does not exist. Binary files are not replaced."
    )
    input_schema = ReplaceFileInput
    output_schema = ReplaceResult

    async def acall(self, tool_input: ReplaceFileInput) -> ToolOutput:
        target = self._resolve(tool_input.path)
        if target.is_dir():
            raise self._refused(f"Path '{tool_input.path}' is a directory, not a file.")
        if not target.exists():
            raise self._missing("File", tool_input.path)
        if not target.is_file():
            raise self._refused(f"Path '{tool_input.path}' is not a file.")
        # Read and write block; a thread keeps the event loop free meanwhile.
        return await asyncio.to_thread(self._replace_file, target, tool_input)

    def _replace_file(
        self, target: Path, tool_input: ReplaceFileInput
    ) -> ReplaceResult:
        if is_binary_file(target):
            raise self._refused(
                f"File '{tool_input.path}' appears to be binary; refusing to replace."
            )
        data = tool_input.content.encode("utf-8")
        try:
            current = target.read_bytes()
        except OSError as exc:
            reason = os_failure_text(exc)
            raise ToolInvocationError(
                f"Could not read '{tool_input.path}': {reason}",
                tool_name=self.name,
                raw_output=reason,
            ) from exc
        if current == data:
            raise self._refused(
                "content is the same as the file's current text, so this would "
                "change nothing."
            )
        self._check_size(data, tool_input.path)
        try:
            # Opening for writing truncates the same file: no temporary file
            # and rename, which an isolated child could not finish.
            target.write_bytes(data)
        except OSError as exc:
            reason = os_failure_text(exc)
            raise ToolInvocationError(
                f"Could not write '{tool_input.path}': {reason}",
                tool_name=self.name,
                raw_output=reason,
            ) from exc
        content = tool_input.content
        total, shown_first, shown_last, excerpt = window(
            content, 1, len(content.splitlines())
        )
        return ReplaceResult(
            path=self._relative(target),
            bytes_written=len(data),
            total_lines=total,
            shown_first=shown_first,
            shown_last=shown_last,
            excerpt=excerpt,
        )

    def _refused(self, message: str) -> ToolInvocationError:
        """A refusal of this replacement carrying message; the file is unchanged."""
        return ToolInvocationError(message, tool_name=self.name)
