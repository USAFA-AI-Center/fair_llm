# action/tools/builtin_tools/write_file.py

"""
The write tool: create a new text file, confined to the root.

Write is create-only: it refuses to overwrite an existing file, so an agent
cannot clobber a file it has not first read. Changing an existing file is the
edit tool's job. Missing parent directories within the root are created so the
agent can lay down a new path in one step.
"""

from pydantic import BaseModel, Field

from fairlib.core.errors import ToolInvocationError
from fairlib.core.interfaces.tools import ToolOutput
from fairlib.modules.action.tools.builtin_tools._rooted_file_tool import RootedWriteTool


class WriteFileInput(BaseModel):
    """A path within the tool's root and the text to write there."""

    path: str = Field(description="File path relative to the tool's root directory.")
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
        "Create a new text file within the allowed directory. Provide 'path' "
        "relative to the root and 'content'. Fails if the file already exists - "
        "use edit_file to change an existing file. Missing parent directories "
        "within the root are created."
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
            # Exclusive create: the OS refuses atomically if the path already
            # exists, so create-only holds even if another writer races us
            # between a check and the write.
            with target.open("xb") as handle:
                handle.write(data)
        except FileExistsError as exc:
            raise ToolInvocationError(
                f"File '{tool_input.path}' already exists; use edit_file to change it.",
                tool_name=self.name,
            ) from exc
        except OSError as exc:
            raise ToolInvocationError(
                f"Could not write '{tool_input.path}': {exc}",
                tool_name=self.name,
                raw_output=str(exc),
            ) from exc
        return WriteResult(path=self._relative(target), bytes_written=len(data))
