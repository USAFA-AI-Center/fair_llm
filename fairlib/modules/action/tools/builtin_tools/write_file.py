# <NOT_REVIEWED>
# action/tools/builtin_tools/write_file.py

"""
The write tool: create a new text file, confined to the root.

Write is create-only, so an agent cannot clobber a file it has not read;
changing an existing file is the edit tool's job. Missing parent directories
within the root are created.
"""

from typing import Annotated

from pydantic import AfterValidator, BaseModel, Field

from fairlib.core.errors import ToolInvocationError
from fairlib.core.interfaces.tools import ToolOutput
from fairlib.modules.action.tools.builtin_tools._rooted_file_tool import (
    RootedWriteTool,
    checked_relative_path,
    os_failure_text,
)


class WriteFileInput(BaseModel):
    """A path within the tool's root and the text to write there."""

    path: Annotated[str, AfterValidator(checked_relative_path)] = Field(
        description="File path relative to the tool's root directory."
    )
    content: str = Field(description="The full text content to write to the new file.")


class WriteResult(ToolOutput):
    """Confirmation of a created file and how many bytes it holds."""

    path: str
    bytes_written: int

    def render(self) -> str:
        return f"Wrote {self.bytes_written} bytes to {self.path}."


class WriteFileTool(RootedWriteTool):
    """Create a new text file within the tool's root; never overwrites."""

    name = "write_file"
    description = (
        "Create a new text file within the allowed directory. Fails if the file "
        "already exists - use edit_file to change an existing file. Missing parent "
        "directories within the root are created."
    )
    input_schema = WriteFileInput
    output_schema = WriteResult

    async def acall(self, tool_input: WriteFileInput) -> ToolOutput:
        target = self._resolve(tool_input.path)
        if target.is_dir():
            raise ToolInvocationError(
                f"Path '{tool_input.path}' is a directory, not a file.",
                tool_name=self.name,
            )
        data = tool_input.content.encode("utf-8")
        self._check_size(data, tool_input.path)
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            # Exclusive create: the OS refuses atomically if the path exists,
            # so create-only holds even against a racing writer.
            with target.open("xb") as handle:
                handle.write(data)
        except FileExistsError as exc:
            raise ToolInvocationError(
                f"File '{tool_input.path}' already exists; use edit_file to change it.",
                tool_name=self.name,
            ) from exc
        except OSError as exc:
            reason = os_failure_text(exc)
            raise ToolInvocationError(
                f"Could not write '{tool_input.path}': {reason}",
                tool_name=self.name,
                raw_output=reason,
            ) from exc
        return WriteResult(path=self._relative(target), bytes_written=len(data))
