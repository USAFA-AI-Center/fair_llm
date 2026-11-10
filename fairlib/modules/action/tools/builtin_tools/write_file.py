# <NOT_REVIEWED>
# fairlib/modules/action/tools/builtin_tools/write_file.py

"""
The write tool: create a new text file, confined to the root.

Write is create-only, so an agent cannot clobber a file it has not read;
changing an existing file is the edit and replace tools' job. Missing parent
directories within the root are created. The result shows the file as
created: whole when it has 100 lines or fewer, otherwise its first 100 lines,
fewer when those are too long to show, with the lines not shown named and
how to read them.
"""

from typing import Annotated

from pydantic import AfterValidator, BaseModel, Field

from fairlib.core.errors import ToolInvocationError
from fairlib.core.types import Taint, ToolCallContext, ToolOutput
from fairlib.modules.action.tools._rooted import (
    RootedWriteTool,
    checked_relative_path,
    os_failure_text,
)
from fairlib.modules.action.tools.builtin_tools._file_view import (
    WrittenFile,
    written,
)


class WriteFileInput(BaseModel):
    """A path within the tool's root and the text to write there."""

    path: Annotated[str, AfterValidator(checked_relative_path)] = Field(
        description="File path relative to the tool's root directory."
    )
    content: str = Field(description="The full text content to write to the new file.")


class WriteResult(WrittenFile):
    """A created file: its byte size and the file as it now reads.

    The fields and the rendering are WrittenFile's: the whole file when it
    has 100 lines or fewer, otherwise its first 100 lines, fewer when those
    are too long to show.
    """

    verb = "Created"


class WriteFileTool(RootedWriteTool):
    """Create a new text file within the tool's root; never overwrites."""

    name = "write_file"
    description = (
        "Create a new text file within the allowed directory. Fails if the file "
        "already exists. Missing parent directories within the root are created."
    )
    input_schema = WriteFileInput
    output_schema = WriteResult
    # Its results show only the model's path and the text the model wrote.
    output_taint = Taint.CLEAN

    async def acall(
        self, tool_input: WriteFileInput, context: ToolCallContext
    ) -> ToolOutput:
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
                f"File '{tool_input.path}' already exists.",
                tool_name=self.name,
            ) from exc
        except OSError as exc:
            reason = os_failure_text(exc)
            raise ToolInvocationError(
                f"Could not write '{tool_input.path}': {reason}",
                tool_name=self.name,
                raw_output=reason,
            ) from exc
        return written(
            WriteResult, self._relative(target), len(data), tool_input.content
        )
