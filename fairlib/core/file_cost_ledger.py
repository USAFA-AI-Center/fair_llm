# <NOT_REVIEWED>
"""A cost ledger kept in one JSON file on a POSIX filesystem, shared across processes."""

from __future__ import annotations

import asyncio
import errno
import json
import logging
import math
import os
import re
import threading
import uuid
import weakref
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from typing import (
    Callable,
    Dict,
    Iterator,
    List,
    Mapping,
    NamedTuple,
    Optional,
    Sequence,
    Set,
    TypeVar,
)

from fairlib.core.errors import ConfigurationError, DayLedgerBusyError
from fairlib.core.interfaces.cost_ledger import AbstractCostLedger
from fairlib.core.limits import (
    exact_isinstance,
    exception_text,
    exception_type_name,
    optional_float,
    type_name,
)
from fairlib.core.log import get_logger
from fairlib.core.persistence import (
    _fsync_directory_confirmed,
    _read_json_document_no_follow,
    write_text_atomic,
)
from fairlib.core.posix_file_lock import PosixFileLock
from fairlib.core.text_hygiene import log_safe

logger = get_logger(__name__)

_T = TypeVar("_T")

__all__ = ["FileCostLedger"]

# The one shape of a day: the document's reserved keys can never match it.
_DAY = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}")


class FileCostLedger(AbstractCostLedger):
    """The USD spent per day, in one JSON file that processes on one host share.

    Durable: every write fsyncs the file, and the directory once the lock is
    released. Each reserve and apply is one read-modify-write under a
    cross-process flock that waits up to 30 s for another process. That wait is
    paid once per queue of calls waiting behind it: the calls queued on the path
    while a wait ran out, on any ledger of the path, try the lock once each. A
    call that arrives after the wait ran out waits in full again. A reserve the
    lock or the write refuses raises DayLedgerBusyError.

    An apply that a busy or failing write cannot land goes to a file of its own in
    <path>.deferred/, durable, and answers totals that include it; when that file
    cannot be written it raises DayLedgerBusyError. The next write of any process
    folds each such file into the ledger exactly once, on the day it was written
    for (see _fold_side_files). The ledger records the files it folded under the
    key "folded" until they are removed, and counts its writes under the key "seq".

    Every write runs on the path's own thread, in order, and runs to its end once
    queued. A caller cancelled while its call waits for the flock is released at
    the next retry: a reserve raises CancelledError with nothing written, and an
    apply goes to a side file and answers. A call cancelled once its write has run
    answers. spent takes no lock and does not wait for a write: every write is an
    atomic rename, so a read sees a whole file, and a read crossed by a write is
    read again (see _read_day_spent_unlocked).

    The ledger, its side files and its lock file are opened without following a
    symbolic link: a path that is a link is refused, and so is a ledger holding a
    negative day value. Durable writes make one ledger a serial resource of
    roughly one write per two fsyncs. A platform without flock refuses every write
    with ConfigurationError. The constructor touches no file.
    """

    def __init__(self, path: str | Path) -> None:
        if not exact_isinstance(path, (str, Path)):
            raise ConfigurationError(
                f"FileCostLedger path must be a str or a Path; got {type_name(path)}"
            )
        self._path = Path(path)
        if not self._path.name or "\0" in str(self._path):
            raise ConfigurationError(
                "FileCostLedger path must name a file, without a NUL byte."
            )
        # The lane this ledger shares with every ledger on its path.
        self._lane: Optional[_LedgerLane] = None

    async def spent(self, day: str) -> float:
        """The day's total, the side files not yet folded included, without a lock."""
        checked = _require_day(day)
        return await asyncio.to_thread(self._read_total, checked)

    async def reserve(self, day: str, usd: float, ceiling: float) -> Optional[float]:
        """Add usd to the day and return the new total, or None over the ceiling."""
        checked = _require_day(day)
        amount = _require_amount(usd, "usd")
        limit = _require_amount(ceiling, "ceiling")
        return await self._on_lane(lambda: self._reserve_step(checked, amount, limit))

    async def apply(self, deltas: Mapping[str, float]) -> Mapping[str, float]:
        """Add each day's delta, never below 0, and return the touched days' totals."""
        checked = _require_deltas(deltas)
        if not checked:
            return {}
        return await self._on_lane(lambda: self._apply_step(checked))

    def _ledger_lane(self) -> "_LedgerLane":
        """This ledger's lane, kept alive for as long as the ledger is."""
        lane = _ledger_lane(self._path)
        self._lane = lane
        return lane

    async def _on_lane(self, step: Callable[[], _T]) -> _T:
        """Run one step on the path's own thread, after the steps queued there.

        The step runs to its end once queued. A cancellation that arrives
        meanwhile waits for it: a step that has an answer took effect and gives
        that answer, and one that raised took no effect, so its error is logged
        and becomes the cause of the CancelledError. A step waiting for the flock
        stops waiting at the next retry once its caller is cancelled. A step not
        yet started still waits for the step ahead of it, at most one lock wait.
        """
        lane = self._ledger_lane()
        queued = _LedgerStep(threading.Event(), lane.timeouts)

        def on_ledger_thread() -> _T:
            lane.step = queued
            return step()

        future = asyncio.get_running_loop().run_in_executor(
            lane.executor, on_ledger_thread
        )
        cancelled = False
        while not future.done():
            try:
                await asyncio.wait({future})
            except asyncio.CancelledError:
                cancelled = True
                queued.cancel.set()
        if not cancelled:
            return future.result()
        failure = future.exception()
        if failure is None:
            return future.result()
        logger.warning(
            "A FileCostLedger step raised while its caller was being cancelled: %s: %s",
            exception_type_name(failure),
            exception_text(failure),
        )
        raise asyncio.CancelledError from failure

    def _read_total(self, day: str) -> float:
        """One day's total read without a lock; a failed read is ConfigurationError."""
        try:
            return _read_day_spent_unlocked(self._path, day)
        except OSError as exc:
            raise ConfigurationError(
                f"day ledger at {self._path} is unreadable: {exception_text(exc)}"
            ) from exc

    def _reserve_step(self, day: str, usd: float, ceiling: float) -> Optional[float]:
        path = self._path

        def reserve_on(data: dict) -> Optional[float]:
            total = _require_day_usd(data, day, path) + usd
            if ceiling > 0.0 and total > ceiling:
                return None
            data[day] = _require_finite_total(total, path)
            return total

        try:
            return self._transaction(reserve_on)
        except OSError as exc:
            raise DayLedgerBusyError(
                f"could not write the day ledger at {path}: {exception_text(exc)}"
            ) from exc

    def _apply_step(self, deltas: Dict[str, float]) -> Dict[str, float]:
        path = self._path

        def apply_on(data: dict) -> Dict[str, float]:
            return {
                day: _add_to_day(data, day, delta, path)
                for day, delta in deltas.items()
            }

        try:
            return self._transaction(apply_on)
        except (DayLedgerBusyError, OSError) as exc:
            logger.warning(
                "FileCostLedger write deferred to a side file for %s: %s: %s",
                path,
                exception_type_name(exc),
                exception_text(exc),
            )
        return self._defer(deltas)

    def _defer(self, deltas: Dict[str, float]) -> Dict[str, float]:
        """Write the deltas to a side file of their own and answer with the totals.

        The totals are read first, so a ledger that cannot be trusted refuses
        before anything takes effect. Once the file is written the call has taken
        effect, so it answers: from a read that includes the file, or, when that
        read fails, from the first read and the deltas, logged.

        Raises:
            ConfigurationError: When a read refuses, or the side directory is a
                symbolic link.
            DayLedgerBusyError: When the side file cannot be written.
        """
        path = self._path
        before = {day: self._read_total(day) for day in deltas}
        try:
            _write_side_file(path, deltas)
        except OSError as exc:
            raise DayLedgerBusyError(
                f"could not write a side file for the day ledger at {path}: "
                f"{exception_text(exc)}"
            ) from exc
        try:
            return {day: self._read_total(day) for day in deltas}
        except ConfigurationError as exc:
            logger.warning(
                "FileCostLedger could not read %s back after a side file: %s",
                path,
                exception_text(exc),
            )
        return {day: max(0.0, before[day] + delta) for day, delta in deltas.items()}

    def _transaction(self, change: Callable[[dict], _T]) -> _T:
        """Run one read-modify-write of the ledger; return what change returns.

        The caller is on the path's own thread. It takes the cross-process flock
        (see _ledger_flock for how a wait that runs out or is abandoned ends). The
        side files of every deferral (_fold_side_files) are folded into the
        document before change sees it. The document is written once, when it
        changed, with its write count "seq" one higher. After the flock is
        released the ledger's directory is fsynced, and only when that sync is
        confirmed are the folded side files removed, then their directory fsynced.
        Nothing is written when change raises.
        """
        path = self._path
        written = False
        with _ledger_flock(self._ledger_lane(), path):
            data = _read_ledger_object_unlocked(path)
            before = dict(data)
            folded_files = _fold_side_files(data, path)
            result = change(data)
            if data != before:
                data[_SEQ_KEY] = _ledger_seq(before, path) + 1
                write_text_atomic(
                    path, json.dumps(data, sort_keys=True), sync_directory=False
                )
                written = True
        if written or folded_files:
            _remove_folded_side_files(path, folded_files)
        return result


def _require_day(day: object) -> str:
    """The day as an exact date string; anything else is ConfigurationError."""
    if type(day) is not str or _DAY.fullmatch(day) is None:
        raise ConfigurationError(
            "a cost ledger day must be a UTC date string such as 2026-11-01."
        )
    return day


def _require_amount(value: object, what: str) -> float:
    """A finite amount of 0 or more as a float; anything else is ConfigurationError."""
    amount = optional_float(value)
    if amount is None or amount < 0.0:
        raise ConfigurationError(
            f"a cost ledger {what} must be a finite number of 0 or more."
        )
    return amount


def _require_deltas(deltas: object) -> Dict[str, float]:
    """A copy of a mapping of day to finite delta; anything else is ConfigurationError."""
    if not exact_isinstance(deltas, Mapping):
        raise ConfigurationError(
            f"cost ledger deltas must be a mapping; got {type_name(deltas)}"
        )
    checked: Dict[str, float] = {}
    for day, value in deltas.items():
        delta = optional_float(value)
        if delta is None:
            raise ConfigurationError("a cost ledger delta must be a finite number.")
        checked[_require_day(day)] = delta
    return checked


def _require_finite_total(total: float, path: Path) -> float:
    """A total a JSON document can hold and read back; a larger one is refused."""
    if not math.isfinite(total):
        raise ConfigurationError(f"a day total at {path} would be too large to store.")
    return total


def _require_day_usd(data: dict, day_key: str, path: Path) -> float:
    if day_key not in data:
        return 0.0
    parsed = optional_float(data.get(day_key))
    if parsed is None:
        raise ConfigurationError(
            f"day ledger at {path} has a non-numeric USD value for {day_key}."
        )
    if parsed < 0.0:
        raise ConfigurationError(
            f"day ledger at {path} is corrupt: a negative USD value for {day_key}."
        )
    return float(parsed)


def _add_to_day(data: dict, day_key: str, delta: float, path: Path) -> float:
    """Add delta to a day of the document, never below 0; return the new total."""
    total = _require_finite_total(
        max(0.0, _require_day_usd(data, day_key, path) + delta), path
    )
    data[day_key] = total
    return total


def _read_ledger_object_unlocked(path: Path) -> dict:
    """Read the day ledger with the strict persisted-file reader.

    A missing ledger is an empty day. One that is a symbolic link (the open
    does not follow it), is not valid UTF-8 or one JSON value, repeats a day,
    holds a number too long to read, nests too deep, cannot be read or is not
    an object is a ConfigurationError, so a caller fails closed on it.
    """
    try:
        data = _read_json_document_no_follow(path, what="Day ledger")
    except FileNotFoundError:
        return {}
    except ConfigurationError as exc:
        raise ConfigurationError(
            f"day ledger at {path} is corrupt: {exception_text(exc)}"
        ) from exc
    except OSError as exc:
        raise ConfigurationError(
            f"day ledger at {path} is unreadable: {exception_text(exc)}"
        ) from exc
    if not exact_isinstance(data, dict):
        raise ConfigurationError(
            f"day ledger at {path} must be a JSON object of day to USD."
        )
    return data


class _DayLedgerFileLock(PosixFileLock):
    """The cross-process day-ledger flock.

    Calls in one process take turns on the path's own thread, so only other
    processes contend here, each holding the lock for one write. The wait is
    sized for a stuck peer, as the work queue's lock is, so running out of it
    means another process held the lock that long. With wait False it makes
    one try, for a step that was queued while a wait on its ledger ran out. A
    step whose caller is cancelled stops waiting at the next retry and raises
    DayLedgerBusyError saying so. The class attributes are what tests patch.
    """

    _LOCK_TIMEOUT_S = 30.0
    _LOCK_RETRY_S = 0.02

    def __init__(
        self,
        ledger_path: Path,
        *,
        wait: bool,
        cancel: threading.Event,
    ) -> None:
        lock_path = _ledger_lock_path(ledger_path)
        if wait:
            message = (
                f"could not lock day ledger at {lock_path} "
                f"within {self._LOCK_TIMEOUT_S:.2f}s: another process held it"
            )
        else:
            message = (
                f"could not lock day ledger at {lock_path}: a wait on this "
                "ledger ran out while this call was queued, and the lock was "
                "busy on its one try"
            )
        super().__init__(
            lock_path,
            timeout_s=self._LOCK_TIMEOUT_S if wait else 0.0,
            retry_s=self._LOCK_RETRY_S,
            busy_error=DayLedgerBusyError,
            busy_message=message,
        )
        self._cancel = cancel
        self.abandoned = False

    def _stop_waiting(self) -> bool:
        if self._cancel.is_set():
            self.abandoned = True
        return self.abandoned

    def __enter__(self) -> "_DayLedgerFileLock":
        try:
            super().__enter__()
        except DayLedgerBusyError:
            if self.abandoned:
                raise DayLedgerBusyError(
                    f"stopped waiting for the day ledger lock at {self._lock_path}: "
                    "the caller was cancelled"
                ) from None
            raise
        return self


def _ledger_lock_path(ledger_path: Path) -> Path:
    return ledger_path.with_suffix(ledger_path.suffix + ".lock")


# The reserved keys of the ledger document: the ids of the side files folded
# and not yet known to be removed, and the count of writes made by this code.
_FOLDED_KEY = "folded"
_SEQ_KEY = "seq"
_RESERVED_KEYS = frozenset({_FOLDED_KEY, _SEQ_KEY})
_SIDE_FILE_NAME = re.compile(r"[0-9a-f]{32}\.json")
_SIDE_ID = re.compile(r"[0-9a-f]{32}")
# The record is pruned of removed files once it holds more ids than this.
_FOLDED_PRUNE_ABOVE = 64
# Reads of the ledger an unlocked read of the day's spend makes before it
# settles for its fail-closed bound.
_UNLOCKED_READ_ATTEMPTS = 3
# The ledger paths whose unlocked read has settled for that bound since its
# last exact read in this process: the fallback warns once per run of
# fallbacks on a path, and logs at debug for the rest of that run.
_UPPER_BOUND_WARNED: Set[str] = set()
_UPPER_BOUND_WARNED_LOCK = threading.Lock()
_O_DIRECTORY = getattr(os, "O_DIRECTORY", 0)
_O_NOFOLLOW = getattr(os, "O_NOFOLLOW", 0)
_O_CLOEXEC = getattr(os, "O_CLOEXEC", 0)


def _side_directory(ledger_path: Path) -> Path:
    """The directory of the ledger's deferred side files, <ledger>.deferred."""
    return ledger_path.with_name(ledger_path.name + ".deferred")


def _open_side_directory(directory: Path, *, create: bool) -> Optional[int]:
    """Open the side-file directory without following a link; None when it is absent.

    With create, a missing directory is made with mode 0700 first.

    Raises:
        ConfigurationError: When the path is a symbolic link or not a
            directory.
        OSError: When the directory cannot be made or opened otherwise.
    """
    if create:
        try:
            os.mkdir(directory, 0o700)
        except FileExistsError:
            pass
    try:
        return os.open(directory, os.O_RDONLY | _O_DIRECTORY | _O_NOFOLLOW | _O_CLOEXEC)
    except FileNotFoundError:
        if create:
            raise
        return None
    except OSError as exc:
        if exc.errno in (errno.ELOOP, errno.ENOTDIR):
            raise ConfigurationError(
                f"day ledger side-file directory {directory} is a symbolic link "
                "or not a directory; it is never followed."
            ) from exc
        raise


def _write_side_file(ledger_path: Path, deltas: Dict[str, float]) -> None:
    """Write one deferral's deltas, day key to USD, to a new side file.

    The file is named by a fresh uuid4 and written whole (write_text_atomic);
    its writer never rewrites or removes it, and takes no ledger lock.
    """
    directory = _side_directory(ledger_path)
    fd = _open_side_directory(directory, create=True)
    if fd is not None:
        os.close(fd)
    write_text_atomic(
        directory / f"{uuid.uuid4().hex}.json", json.dumps(deltas, sort_keys=True)
    )


def _ledger_seq(data: dict, path: Path) -> int:
    """The ledger's write count; 0 when a writer that keeps none wrote it."""
    seq = data.get(_SEQ_KEY, 0)
    if type(seq) is not int or seq < 0:
        raise ConfigurationError(
            f"day ledger at {path} is corrupt: its {_SEQ_KEY} is not a whole "
            "number 0 or more."
        )
    return seq


def _folded_ids(data: dict, path: Path) -> List[str]:
    """The ids the ledger records as folded and not yet known to be removed."""
    folded = data.get(_FOLDED_KEY, [])
    if type(folded) is not list or not all(
        type(item) is str and _SIDE_ID.fullmatch(item) for item in folded
    ):
        raise ConfigurationError(
            f"day ledger at {path} is corrupt: its {_FOLDED_KEY} is not a list "
            "of side-file ids."
        )
    return list(folded)


def _side_file_deltas(data: object, where: str) -> Dict[str, float]:
    """A side file's deltas, day key to USD; anything else is ConfigurationError."""
    if not exact_isinstance(data, dict):
        raise ConfigurationError(f"{where} is corrupt: not a JSON object.")
    deltas: Dict[str, float] = {}
    for day_key, value in data.items():
        delta = optional_float(value)
        if type(day_key) is not str or day_key in _RESERVED_KEYS or delta is None:
            raise ConfigurationError(
                f"{where} is corrupt: it holds something other than day keys and "
                "finite USD values."
            )
        deltas[day_key] = delta
    return deltas


def _read_side_file(name: str, directory: Path, dir_fd: int) -> Dict[str, float]:
    where = f"day ledger side file {directory / name}"
    data = _read_json_document_no_follow(
        name, what="Day ledger side file", dir_fd=dir_fd
    )
    return _side_file_deltas(data, where)


def _fold_side_files(data: dict, path: Path) -> List[str]:
    """Fold every deferred side file into the ledger document; return the names to remove.

    Runs inside every ledger transaction, under the ledger's locks, before
    the transaction's change sees data. A listed file whose id the record
    holds was folded by an earlier transaction and is only removed, never
    folded again; every other file is read (a corrupt one is
    ConfigurationError, so the transaction fails closed) and each of its
    deltas is added to its own day key, never below 0, and its id joins the
    record. When the record holds more than 64 ids, the side directory is
    fsynced and, only when that sync is confirmed, the ids whose files are
    no longer listed leave it.

    Invariant: every delta written to a side file is applied to the ledger
    exactly once, on the day key it was deferred for, once any ledger
    transaction runs after the file's rename. A folded file is removed only
    after the ledger directory's fsync is confirmed (_remove_folded_side_files),
    and an id leaves the record only after a confirmed side-directory fsync
    shows its file absent; ids are never reused, so a removed id never comes
    back as a file to fold.
    """
    directory = _side_directory(path)
    folded = _folded_ids(data, path)
    fd = _open_side_directory(directory, create=False)
    if fd is None:
        return []
    try:
        names = sorted(
            name for name in os.listdir(fd) if _SIDE_FILE_NAME.fullmatch(name)
        )
        recorded = set(folded)
        remove = [name for name in names if name[:-5] in recorded]
        for name in names:
            side_id = name[:-5]
            if side_id in recorded:
                continue
            for day_key, delta in _read_side_file(name, directory, fd).items():
                _add_to_day(data, day_key, delta, path)
            folded.append(side_id)
            remove.append(name)
    finally:
        os.close(fd)
    if len(folded) > _FOLDED_PRUNE_ABOVE and _fsync_directory_confirmed(directory):
        listed = {name[:-5] for name in names}
        folded = [side_id for side_id in folded if side_id in listed]
    if folded:
        data[_FOLDED_KEY] = folded
    else:
        data.pop(_FOLDED_KEY, None)
    return remove


def _remove_folded_side_files(path: Path, names: Sequence[str]) -> None:
    """After a transaction released its locks: make its ledger write durable, then remove.

    The ledger's directory is fsynced first; only when that sync is
    confirmed are the folded side files removed (a file another
    transaction already removed is skipped), then their directory is
    fsynced. Unconfirmed, nothing is removed: the files stay, their ids stay
    recorded, and a later transaction removes them without folding them
    again.
    """
    if not _fsync_directory_confirmed(path.parent) or not names:
        return
    directory = _side_directory(path)
    try:
        fd = _open_side_directory(directory, create=False)
    except (OSError, ConfigurationError) as exc:
        logger.warning(
            "Could not open the day ledger side-file directory %s to remove "
            "folded files; a later transaction removes them: %s: %s",
            log_safe(str(directory)),
            exception_type_name(exc),
            exception_text(exc),
        )
        return
    if fd is None:
        return
    try:
        for name in names:
            try:
                os.unlink(name, dir_fd=fd)
            except FileNotFoundError:
                continue
            except OSError as exc:
                logger.warning(
                    "Could not remove the folded day ledger side file %s; a later "
                    "transaction removes it: %s",
                    log_safe(str(directory / name)),
                    exception_text(exc),
                )
    finally:
        os.close(fd)
    _fsync_directory_confirmed(directory)


def _read_side_files(path: Path) -> Dict[str, Dict[str, float]]:
    """Every listed side file's deltas by id, read without a lock.

    A listed file that is gone by the time it is opened was removed by a
    transaction after it folded the file, so it is skipped; a corrupt one is
    ConfigurationError.
    """
    directory = _side_directory(path)
    fd = _open_side_directory(directory, create=False)
    if fd is None:
        return {}
    try:
        deferred: Dict[str, Dict[str, float]] = {}
        for name in sorted(os.listdir(fd)):
            if not _SIDE_FILE_NAME.fullmatch(name):
                continue
            try:
                deferred[name[:-5]] = _read_side_file(name, directory, fd)
            except FileNotFoundError:
                continue
        return deferred
    finally:
        os.close(fd)


def _read_day_spent_unlocked(path: Path, day_key: str) -> float:
    """One day's spend from the ledger and its unfolded side files, without a lock.

    The ledger is read, then the side files, then the ledger again. When the
    two ledger reads carry the same write count no transaction committed in
    between, so the first read's day value plus the deltas of the files its
    record does not hold is exact. Otherwise the read is made again, at most
    three times in all; when every attempt was crossed by a transaction, the
    result is the last ledger read's day value plus only the positive deltas
    of the files its record does not hold, a bound never below the spend of
    the deferrals the read saw, so a gate deciding on it refuses early
    rather than late; that fallback is logged as a warning the first time
    it happens for a ledger path in the process, and at debug after that
    until a read of that path is exact again, so a writer storm that keeps
    crossing the reads warns once, and a later storm warns again.
    """
    last: dict = {}
    deferred: Dict[str, Dict[str, float]] = {}
    for _ in range(_UNLOCKED_READ_ATTEMPTS):
        first = _read_ledger_object_unlocked(path)
        deferred = _read_side_files(path)
        last = _read_ledger_object_unlocked(path)
        if _ledger_seq(first, path) == _ledger_seq(last, path):
            if str(path) in _UPPER_BOUND_WARNED:
                with _UPPER_BOUND_WARNED_LOCK:
                    _UPPER_BOUND_WARNED.discard(str(path))
            recorded = set(_folded_ids(first, path))
            spent = _require_day_usd(first, day_key, path) + sum(
                deltas.get(day_key, 0.0)
                for side_id, deltas in deferred.items()
                if side_id not in recorded
            )
            return max(0.0, spent)
    recorded = set(_folded_ids(last, path))
    with _UPPER_BOUND_WARNED_LOCK:
        first_warning = str(path) not in _UPPER_BOUND_WARNED
        _UPPER_BOUND_WARNED.add(str(path))
    logger.log(
        logging.WARNING if first_warning else logging.DEBUG,
        "FileCostLedger day ledger %s changed during each of %d reads; the day's "
        "spend is read as an upper bound (positive deferred deltas only).",
        path,
        _UNLOCKED_READ_ATTEMPTS,
    )
    return _require_day_usd(last, day_key, path) + sum(
        max(0.0, deltas.get(day_key, 0.0))
        for side_id, deltas in deferred.items()
        if side_id not in recorded
    )


class _LedgerStep(NamedTuple):
    """One step as the path's thread runs it.

    cancel is set once the step's caller is cancelled, and timeouts_when_queued
    is the path's timeouts count when the step was queued.
    """

    cancel: threading.Event
    timeouts_when_queued: int


class _LedgerLane:
    """The one thread every write of a ledger path runs on, in order.

    Every FileCostLedger on the path holds the same lane, so the lane, and its
    thread, live until the last of them is collected. Only that thread writes
    step, the step it is running, and timeouts, the count of flock waits on
    the path that ran out; a step reads timeouts once when it is queued.
    """

    def __init__(self) -> None:
        self.executor = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="fairlib-day-ledger"
        )
        self.timeouts = 0
        self.step = _LedgerStep(threading.Event(), 0)


@contextmanager
def _ledger_flock(lane: _LedgerLane, path: Path) -> Iterator[None]:
    """Hold the ledger's flock for the step the lane is running.

    A step waits the whole flock wait unless a wait on the path ran out
    while it was queued: then it tries the lock once, so the steps queued
    behind a stuck peer, on any ledger of the path, fail together with the
    wait that ran out, and a step queued after it waits in full. Only a
    whole wait that runs out counts. A step whose caller is cancelled stops
    waiting at the next retry, with DayLedgerBusyError and before any write;
    that counts as nothing.
    """
    step = lane.step
    wait = lane.timeouts == step.timeouts_when_queued
    file_lock = _DayLedgerFileLock(path, wait=wait, cancel=step.cancel)
    try:
        file_lock.__enter__()
    except DayLedgerBusyError:
        if wait and not file_lock.abandoned:
            lane.timeouts += 1
        raise
    try:
        yield
    finally:
        file_lock.__exit__(None, None, None)


class _LedgerRegistry:
    """The lanes of this process, keyed by the resolved path of the lock file."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.lanes: "weakref.WeakValueDictionary[str, _LedgerLane]" = (
            weakref.WeakValueDictionary()
        )


_LEDGER_REGISTRY = _LedgerRegistry()


def _ledger_lane(ledger_path: Path) -> _LedgerLane:
    """The lane every ledger on ledger_path in this process shares."""
    key = os.path.realpath(_ledger_lock_path(ledger_path))
    registry = _LEDGER_REGISTRY
    with registry.lock:
        lane = registry.lanes.get(key)
        if lane is None:
            lane = _LedgerLane()
            registry.lanes[key] = lane
        return lane


def _reset_ledger_registry() -> None:
    """Give a forked child lanes of its own; the parent's threads are not its."""
    global _LEDGER_REGISTRY
    _LEDGER_REGISTRY = _LedgerRegistry()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_reset_ledger_registry)
