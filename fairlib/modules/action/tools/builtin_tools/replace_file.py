# <NOT_REVIEWED>
# fairlib/modules/action/tools/builtin_tools/replace_file.py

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
from typing import Annotated

from pydantic import AfterValidator, BaseModel, Field

from fairlib.core.errors import ToolInvocationError
from fairlib.core.types import Taint, ToolCallContext, ToolOutput
from fairlib.modules.action.tools._rooted import (
    RootedWriteTool,
    checked_relative_path,
    is_binary_file,
    os_failure_text,
)
from fairlib.modules.action.tools.builtin_tools._file_view import (
    WrittenFile,
    written,
)


class ReplaceFileInput(BaseModel):
    """A path within the root and the file's whole new text."""

    path: Annotated[str, AfterValidator(checked_relative_path)] = Field(
        description="File path relative to the tool's root directory."
    )
    content: str = Field(description="The file's whole new text.")


class ReplaceResult(WrittenFile):
    """A replaced file: its new byte size and the file as it now reads.

    The fields and the rendering are WrittenFile's: the whole file when it
    has 100 lines or fewer, otherwise its first 100 lines, fewer when those
    are too long to show.
    """

    verb = "Replaced"


class ReplaceFileTool(RootedWriteTool):
    """Replace the whole text of an existing text file within the root."""

    name = "replace_file"
    description = (
        "Replace the whole text of an existing text file within the allowed "
        "directory. Fails if the file does not exist. Binary files are not replaced."
    )
    input_schema = ReplaceFileInput
    output_schema = ReplaceResult
    # Its results show only the model's path and the text the model wrote.
    output_taint = Taint.CLEAN

    async def acall(
        self, tool_input: ReplaceFileInput, context: ToolCallContext
    ) -> ToolOutput:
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
        return written(
            ReplaceResult, self._relative(target), len(data), tool_input.content
        )

    def _refused(self, message: str) -> ToolInvocationError:
        """A refusal of this replacement carrying message; the file is unchanged."""
        return ToolInvocationError(message, tool_name=self.name)
