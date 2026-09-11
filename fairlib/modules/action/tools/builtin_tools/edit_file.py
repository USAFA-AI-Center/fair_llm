# action/tools/builtin_tools/edit_file.py

"""
The edit tool: replace one exact substring in an existing text file.

old_string must occur exactly once; zero or several matches are refused, so
an edit either lands on the intended spot or does not happen. A binary file
is refused.
"""

import asyncio
from pathlib import Path

from pydantic import BaseModel, Field

from fairlib.core.errors import ToolInvocationError
from fairlib.core.interfaces.tools import ToolOutput
from fairlib.modules.action.tools.builtin_tools._rooted_file_tool import (
    RootedWriteTool,
    is_binary_file,
    read_bytes_nofollow,
    write_bytes_nofollow,
)


class EditFileInput(BaseModel):
    """A path within the root and the exact substring swap to apply."""

    path: str = Field(description="File path relative to the tool's root directory.")
    old_string: str = Field(
        description="The exact text to replace; must occur exactly once."
    )
    new_string: str = Field(description="The text to put in its place.")


class EditResult(ToolOutput):
    """Confirmation of an applied edit and the file's new byte size."""

    path: str
    bytes_written: int

    def render(self) -> str:
        return f"Edited {self.path} ({self.bytes_written} bytes)."


class EditFileTool(RootedWriteTool):
    """Replace one unique substring in an existing text file within the root."""

    name = "edit_file"
    description = (
        "Edit an existing text file within the allowed directory by replacing an "
        "exact substring. Fails if the target text is missing from the file or "
        "appears more than once. Binary files are not edited."
    )
    input_schema = EditFileInput
    output_schema = EditResult

    async def acall(self, tool_input: EditFileInput) -> ToolOutput:
        target = self._resolve(tool_input.path)
        if not target.exists() or not target.is_file():
            raise ToolInvocationError(
                f"File '{tool_input.path}' does not exist.", tool_name=self.name
            )
        if not tool_input.old_string:
            raise ToolInvocationError(
                "old_string must not be empty.", tool_name=self.name
            )
        # Read and write block; a thread keeps the event loop free meanwhile.
        return await asyncio.to_thread(self._edit_file, target, tool_input)

    def _edit_file(self, target: Path, tool_input: EditFileInput) -> EditResult:
        if is_binary_file(target, root=self._root, tool_name=self.name):
            raise ToolInvocationError(
                f"File '{tool_input.path}' appears to be binary; refusing to edit.",
                tool_name=self.name,
            )
        try:
            raw, _ = read_bytes_nofollow(
                self._root,
                target,
                self.name,
                candidate=tool_input.path,
            )
            text = raw.decode("utf-8")
        except ToolInvocationError:
            raise
        except (OSError, UnicodeDecodeError) as exc:
            raise ToolInvocationError(
                f"Could not read '{tool_input.path}': {exc}",
                tool_name=self.name,
                raw_output=str(exc),
            ) from exc

        occurrences = text.count(tool_input.old_string)
        if occurrences == 0:
            raise ToolInvocationError(
                f"old_string was not found in '{tool_input.path}'.", tool_name=self.name
            )
        if occurrences > 1:
            raise ToolInvocationError(
                f"old_string appears {occurrences} times in '{tool_input.path}'; it "
                "must be unique. Add surrounding context to disambiguate.",
                tool_name=self.name,
            )

        updated = text.replace(tool_input.old_string, tool_input.new_string)
        data = updated.encode("utf-8")
        self._check_size(data, tool_input.path)
        try:
            write_bytes_nofollow(
                self._root,
                target,
                self.name,
                candidate=tool_input.path,
                data=data,
            )
        except ToolInvocationError:
            raise
        except OSError as exc:
            raise ToolInvocationError(
                f"Could not write '{tool_input.path}': {exc}",
                tool_name=self.name,
                raw_output=str(exc),
            ) from exc
        return EditResult(path=self._relative(target), bytes_written=len(data))
