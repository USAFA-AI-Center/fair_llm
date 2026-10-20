# <NOT_REVIEWED>
"""POSIX flock helper shared by CostBudget day ledger and FileWorkQueue."""

from __future__ import annotations

import errno
import os
import time
from pathlib import Path
from typing import Optional, Type

from fairlib.core.errors import ConfigurationError
from fairlib.core.limits import exception_text

try:
    import fcntl
except ImportError:  # pragma: no cover - non-POSIX
    fcntl = None  # type: ignore[assignment]

__all__ = ["PosixFileLock"]

_OPEN_FLAGS = (
    os.O_RDWR | os.O_CREAT | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_CLOEXEC", 0)
)


class PosixFileLock:
    """Exclusive flock on a lock file; fail closed when fcntl is unavailable.

    Uses LOCK_NB with a bounded retry so a stuck peer cannot freeze the caller
    for an unbounded wait. timeout_s and retry_s are constructor knobs; the
    day ledger and the work queue each size the wait for a stuck peer. After
    each failed try the wait asks _stop_waiting whether to give up early;
    it never does here, and a subclass whose caller can be cancelled says so.
    The lock file is opened without following a symbolic link and created
    with mode 0600, so a link planted at its path never makes the lock open
    or create the file it names.
    """

    def __init__(
        self,
        lock_path: Path | str,
        *,
        timeout_s: float = 0.5,
        retry_s: float = 0.02,
        busy_error: Optional[Type[BaseException]] = None,
        busy_message: Optional[str] = None,
    ) -> None:
        self._lock_path = Path(lock_path)
        self._timeout_s = float(timeout_s)
        self._retry_s = float(retry_s)
        self._busy_error = busy_error or ConfigurationError
        self._busy_message = busy_message
        self._handle: Optional[int] = None

    def __enter__(self) -> "PosixFileLock":
        if fcntl is None:
            raise ConfigurationError("cross-process locking requires fcntl (POSIX).")
        self._lock_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            handle = os.open(self._lock_path, _OPEN_FLAGS, 0o600)
        except OSError as exc:
            if exc.errno == errno.ELOOP:
                raise ConfigurationError(
                    f"could not lock {self._lock_path}: the lock file is a "
                    "symbolic link, which is never followed"
                ) from exc
            raise
        self._handle = handle
        deadline = time.monotonic() + self._timeout_s
        try:
            while True:
                try:
                    fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    return self
                except BlockingIOError:
                    if time.monotonic() >= deadline or self._stop_waiting():
                        message = self._busy_message or (
                            f"could not lock {self._lock_path} "
                            f"within {self._timeout_s:.2f}s"
                        )
                        raise self._busy_error(message)
                    time.sleep(self._retry_s)
                except OSError as exc:
                    raise ConfigurationError(
                        f"could not lock {self._lock_path}: {exception_text(exc)}"
                    ) from exc
        except BaseException:
            # Nothing is held yet: the descriptor closes whatever ended the
            # wait, an interrupt or a subclass's _stop_waiting included.
            self._close()
            raise

    def _close(self) -> None:
        handle, self._handle = self._handle, None
        if handle is not None:
            os.close(handle)

    def _stop_waiting(self) -> bool:
        """Whether the wait gives up before its timeout; False unless a subclass decides."""
        return False

    def __exit__(self, *args: object) -> None:
        if self._handle is not None:
            try:
                if fcntl is not None:
                    fcntl.flock(self._handle, fcntl.LOCK_UN)
            finally:
                self._close()
