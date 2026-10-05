"""POSIX flock helper shared by CostBudget day ledger and FileWorkQueue."""

from __future__ import annotations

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


class PosixFileLock:
    """Exclusive flock on a lock file; fail closed when fcntl is unavailable.

    Uses LOCK_NB with a bounded retry so a stuck peer cannot freeze the caller
    for an unbounded wait. timeout_s and retry_s are constructor knobs; the
    day ledger and the work queue each size the wait for a stuck peer. After
    each failed try the wait asks _stop_waiting whether to give up early;
    it never does here, and a subclass whose caller can be cancelled says so.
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
        self._handle = None

    def __enter__(self) -> "PosixFileLock":
        if fcntl is None:
            raise ConfigurationError("cross-process locking requires fcntl (POSIX).")
        self._lock_path.parent.mkdir(parents=True, exist_ok=True)
        self._handle = open(self._lock_path, "a+", encoding="utf-8")
        deadline = time.monotonic() + self._timeout_s
        while True:
            try:
                fcntl.flock(self._handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                return self
            except BlockingIOError:
                if time.monotonic() >= deadline or self._stop_waiting():
                    self._handle.close()
                    self._handle = None
                    message = self._busy_message or (
                        f"could not lock {self._lock_path} "
                        f"within {self._timeout_s:.2f}s"
                    )
                    raise self._busy_error(message)
                time.sleep(self._retry_s)
            except OSError as exc:
                self._handle.close()
                self._handle = None
                raise ConfigurationError(
                    f"could not lock {self._lock_path}: {exception_text(exc)}"
                ) from exc

    def _stop_waiting(self) -> bool:
        """Whether the wait gives up before its timeout; False unless a subclass decides."""
        return False

    def __exit__(self, *args: object) -> None:
        if self._handle is not None:
            try:
                if fcntl is not None:
                    fcntl.flock(self._handle.fileno(), fcntl.LOCK_UN)
            finally:
                self._handle.close()
                self._handle = None
