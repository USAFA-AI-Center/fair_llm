# <REVIEWED_APPROVED>
# fairlib/modules/action/tools/builtin_tools/list_dir.py

"""
The list-directory tool.

Each entry carries whether it is a directory, its size, and its modification
time, so an agent can decide what to open without a second call. Directories
sort first, then by name.
"""

import time
from typing import Annotated, List

from pydantic import AfterValidator, BaseModel, Field

from fairlib.core.errors import ToolInvocationError
from fairlib.core.types import ToolCallContext, ToolOutput
from fairlib.modules.action.tools._rooted import (
    RootedFileTool,
    checked_relative_path,
)


class ListDirInput(BaseModel):
    """A directory path within the tool's root, or empty for the root itself."""

    path: Annotated[str, AfterValidator(checked_relative_path)] = Field(
        default="",
        description="Directory path relative to the root; empty lists the root itself.",
    )


class DirEntry(BaseModel):
    """One directory entry. modified is the modification time as epoch seconds."""

    name: str
    is_dir: bool
    size_bytes: int
    modified: float


class DirListing(ToolOutput):
    """The entries of a directory, directories first then by name."""

    path: str
    entries: List[DirEntry]

    def render(self) -> str:
        label = self.path or "."
        if not self.entries:
            return f"{label} (empty)"
        rows = []
        for entry in self.entries:
            kind = "dir " if entry.is_dir else "file"
            when = time.strftime("%Y-%m-%d %H:%M", time.localtime(entry.modified))
            name = entry.name + "/" if entry.is_dir else entry.name
            rows.append(f"{kind}  {entry.size_bytes:>10}  {when}  {name}")
        return f"{label} ({len(self.entries)} entries)\n" + "\n".join(rows)


class ListDirTool(RootedFileTool):
    """List a directory within the tool's root with size and timestamp signals."""

    name = "list_dir"
    description = (
        "List the contents of a directory within the allowed directory. Returns "
        "each entry with its type, size in bytes, and modification time, so you "
        "can decide which files are worth opening."
    )
    input_schema = ListDirInput
    output_schema = DirListing

    async def acall(
        self, tool_input: ListDirInput, context: ToolCallContext
    ) -> ToolOutput:
        target = self._resolve(tool_input.path)
        if not target.exists():
            raise self._missing("Directory", tool_input.path)
        if not target.is_dir():
            raise ToolInvocationError(
                f"Path '{tool_input.path}' is not a directory.", tool_name=self.name
            )

        entries: List[DirEntry] = []
        for child in target.iterdir():
            try:
                stat = child.stat()
            except OSError:
                # An entry that cannot be stat'd (a broken symlink, a race with
                # deletion) is skipped rather than failing the whole listing.
                continue
            entries.append(
                DirEntry(
                    name=child.name,
                    is_dir=child.is_dir(),
                    size_bytes=stat.st_size,
                    modified=stat.st_mtime,
                )
            )
        entries.sort(key=lambda e: (not e.is_dir, e.name))

        return DirListing(path=self._relative(target), entries=entries)
