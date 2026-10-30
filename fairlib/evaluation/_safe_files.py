# <NOT_REVIEWED>
"""Open a file under a root without following any link on the way to it.

The task checkers read a workspace an agent wrote, and the report reads an
evidence directory anyone could have changed; both open a file through
_open_under, which never follows a link and never leaves the root.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

_OPEN_TAKES_DIR_FD = os.open in os.supports_dir_fd
"""Whether this platform opens a path relative to a directory descriptor."""


def _open_under(root: Path, relative: str) -> Optional[int]:
    """A descriptor on root/relative, opened without following any link, or None.

    relative must be a relative path of plain components (no empty, "." or
    ".." part). Where the platform supports it, the path is walked from a
    descriptor on the root one component at a time, each directory opened
    with O_NOFOLLOW and O_DIRECTORY relative to the one before and the last
    component with O_NOFOLLOW and O_NONBLOCK: no link anywhere on the path is
    followed and nothing can be swapped between a check and the open,
    because there is no separate check. Elsewhere (Windows) the path is
    accepted only when it resolves, every component existing, to itself
    under the resolved root, and is then opened by name. The caller checks
    what the descriptor is and closes it.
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
        except OSError:
            return None
        finally:
            os.close(fd)
    try:
        base = root.resolve(strict=True)
        resolved = (root / relative).resolve(strict=True)
    except (OSError, RuntimeError):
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
