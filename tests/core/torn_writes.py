# <NOT_REVIEWED>
# tests/core/torn_writes.py
"""A crash in the middle of a file write, for the persistence tests.

Inside torn_writes(), every file opened for writing writes the first half of
what it is given and then fails with ENOSPC, the way a full disk or a killed
process leaves a file. Path.write_text and os.fdopen both open through
io.open, so the patch reaches either kind of writer.
"""

from __future__ import annotations

import errno
import io
from contextlib import contextmanager
from typing import Any, Generator
from unittest import mock

_REAL_OPEN = io.open


class _TornHandle:
    def __init__(self, handle: Any) -> None:
        self._handle = handle

    def write(self, data: Any) -> int:
        self._handle.write(data[: max(1, len(data) // 2)])
        self._handle.flush()
        raise OSError(errno.ENOSPC, "No space left on device")

    def __getattr__(self, name: str) -> Any:
        return getattr(self._handle, name)

    def __enter__(self) -> "_TornHandle":
        return self

    def __exit__(self, *exc_info: object) -> bool:
        self._handle.close()
        return False


def _torn_open(file: Any, mode: str = "r", *args: Any, **kwargs: Any) -> Any:
    handle = _REAL_OPEN(file, mode, *args, **kwargs)
    if any(flag in mode for flag in "wax+"):
        return _TornHandle(handle)
    return handle


@contextmanager
def torn_writes() -> Generator[None, None, None]:
    """Make every write inside the block stop halfway with an OSError."""
    with mock.patch.object(io, "open", _torn_open):
        yield
