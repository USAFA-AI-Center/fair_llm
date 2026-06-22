# action/tools/builtin_tools/list_dir.py

"""
The file-navigation tool: list a directory with relevance signals.

A directory listing surfaces the environmental signals that let an agent
assemble understanding layer by layer rather than reading blind: each entry
carries whether it is a directory, its size, and its modification time. The
agent scans the listing, then opens the few entries that matter. Directories
sort first, then by name, so a listing reads predictably.
"""

import time
from typing import List

from pydantic import BaseModel, Field

from fairlib.core.errors import ToolInvocationError
from fairlib.core.interfaces.tools import ToolOutput
from fairlib.modules.action.tools.builtin_tools._rooted_file_tool import RootedFileTool


class ListDirInput(BaseModel):
    """A directory path within the tool's root, or empty for the root itself."""

    path: str = Field(
        default="",
        description="Directory path relative to the root; empty lists the root itself.",
    )


class DirEntry(BaseModel):
    """One directory entry and its navigation signals.

    modified is the modification time as epoch seconds, the raw recency signal;
    render formats it for reading.
    """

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
        "List the contents of a directory within the allowed directory. Provide "
        "'path' relative to the root, or leave it empty to list the root. Returns "
        "each entry with its type, size in bytes, and modification time, so you "
        "can decide which files are worth opening."
    )
    input_schema = ListDirInput
    output_schema = DirListing

    async def acall(self, tool_input: ListDirInput) -> ToolOutput:
        target = self._resolve(tool_input.path)
        if not target.exists():
            raise ToolInvocationError(
                f"Directory '{tool_input.path}' does not exist.", tool_name=self.name
            )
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
