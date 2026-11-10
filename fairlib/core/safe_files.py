# <NOT_REVIEWED>
# fairlib/core/safe_files.py
"""Open a file under a root without following any link on the way to it.

A checker reads a workspace an agent wrote, through CheckContext.read_text, and
the report reads an evidence directory anyone could have changed; both open a
file through open_under, which never follows a link and never leaves the root.
"""

from __future__ import annotations

import errno
import os
import stat
from pathlib import Path
from typing import Optional

_OPEN_TAKES_DIR_FD = os.open in os.supports_dir_fd
"""Whether this platform opens a path relative to a directory descriptor."""

_MAX_CHECKED_FILE_BYTES = 1 << 20


def resolved_unless_looped(path: Path) -> Optional[Path]:
    """path with its links resolved, or None when it leads into a link loop.

    Path.resolve answers a link loop by Python version: below 3.13 it raises
    RuntimeError, and from 3.13 it returns a path with no word said. With a
    '..' past the loop it returns, on every version, a path holding no trace
    of the loop. So the path as given is looked at first, without opening it,
    and a loop formed after that look is None as well. A path that is only
    missing resolves as Path.resolve resolves it.
    """
    try:
        os.stat(path)
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            return None
    try:
        return path.resolve()
    except RuntimeError:
        return None


def open_under(root: Path, relative: str) -> Optional[int]:
    """A descriptor on root/relative, opened without following any link, or None.

    relative must be a relative path of plain components (no empty, "." or
    ".." part), and one the platform can name. Where the platform supports
    it, the path is walked from a descriptor on the root one component at a
    time, each directory opened with O_NOFOLLOW and O_DIRECTORY relative to
    the one before and the last component with O_NOFOLLOW and O_NONBLOCK: no
    link anywhere on the path is followed and nothing can be swapped between
    a check and the open, because there is no separate check. Elsewhere
    (Windows) the path is accepted only when it resolves, every component
    existing, to itself under the resolved root, and is then opened by name.
    The caller checks what the descriptor is and closes it.
    """
    parts = relative.split("/")
    if (
        Path(relative).is_absolute()
        or "\\" in relative
        or any(part in ("", ".", "..") for part in parts)
    ):
        return None
    nofollow = getattr(os, "O_NOFOLLOW", None)
    directory = getattr(os, "O_DIRECTORY", None)
    nonblock = getattr(os, "O_NONBLOCK", 0)
    if _OPEN_TAKES_DIR_FD and nofollow is not None and directory is not None:
        try:
            fd = os.open(root, os.O_RDONLY | directory)
        except OSError:
            return None
        try:
            for name in parts[:-1]:
                inner = os.open(name, os.O_RDONLY | directory | nofollow, dir_fd=fd)
                os.close(fd)
                fd = inner
            return os.open(parts[-1], os.O_RDONLY | nofollow | nonblock, dir_fd=fd)
        except (OSError, ValueError):
            return None
        finally:
            os.close(fd)
    try:
        base = root.resolve(strict=True)
        resolved = (root / relative).resolve(strict=True)
    except (OSError, RuntimeError, ValueError):
        return None
    if resolved != base.joinpath(*parts):
        return None
    try:
        return os.open(
            resolved,
            os.O_RDONLY | (nofollow or 0) | nonblock | getattr(os, "O_BINARY", 0),
        )
    except OSError:
        return None


def read_regular(root: Path, relative: str) -> Optional[str]:
    """The text of root/relative when it is a regular file of at most 1 MiB, else None.

    The agent ran with write and shell tools in the workspace, so a
    checked path, or any directory on the way to it, may have become a
    link, a directory or a pipe. The file is opened through open_under,
    which never follows a link and never leaves the root, and the opened
    descriptor, not the path, must be a regular file; anything else, a file
    too large, or text that is not UTF-8 reads as a miss.
    """
    fd = open_under(root, relative)
    if fd is None:
        return None
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_size > _MAX_CHECKED_FILE_BYTES:
            return None
        data = os.read(fd, _MAX_CHECKED_FILE_BYTES + 1)
    except OSError:
        return None
    finally:
        os.close(fd)
    if len(data) > _MAX_CHECKED_FILE_BYTES:
        return None
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError:
        return None
