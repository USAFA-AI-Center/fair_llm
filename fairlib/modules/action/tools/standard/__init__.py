# action/tools/standard/__init__.py

"""
The standard library of read-only file tools.

A small set of agentic-search tools built on the typed effector contract:
read_file, list_dir, glob, and grep. Each is confined to a root directory the
caller grants at construction and declares the read-only side effect and the
filesystem.read capability. Together they let an agent navigate a file tree -
scan a directory, find files by name or content, open the few that matter -
without each consumer rebuilding the basics.
"""

from fairlib.modules.action.tools.standard.glob_tool import GlobTool
from fairlib.modules.action.tools.standard.grep_tool import GrepTool
from fairlib.modules.action.tools.standard.list_dir import ListDirTool
from fairlib.modules.action.tools.standard.read_file import ReadFileTool

__all__ = [
    "ReadFileTool",
    "ListDirTool",
    "GlobTool",
    "GrepTool",
]
