# <NOT_REVIEWED>
"""A job store keeping each job record as one JSON file in a directory."""

from __future__ import annotations

import asyncio
import os
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    Iterator,
    List,
    Mapping,
    Optional,
    Sequence,
    TypeVar,
)

from fairlib.core.errors import (
    ConfigurationError,
    DuplicateJobError,
    JobConflict,
    WorkQueueBusyError,
)
from fairlib.core.events import JobQuarantinedEvent
from fairlib.core.interfaces.orchestration import AbstractJobStore
from fairlib.core.limits import (
    exact_isinstance,
    exact_str,
    exception_text,
    optional_float,
    type_name,
)
from fairlib.core.log import get_logger
from fairlib.core.persistence import (
    checked_storage_id,
    fsync_directory,
    is_storage_id,
    json_document_text,
    read_json_document,
    shown_file_names,
    strict_json_data,
    write_text_atomic,
)
from fairlib.core.posix_file_lock import PosixFileLock
from fairlib.core.session_records import InputRequest, InputResponse
from fairlib.core.types import JobRecord, JobStatus

if TYPE_CHECKING:
    from fairlib.core.event_bus import AgentEventBus

__all__ = ["FileJobStore"]

logger = get_logger(__name__)

_LOCK_TIMEOUT_S = 30.0
_LOCK_RETRY_S = 0.02
# How many unmovable job files one store names in a warning; a store call
# counts the ones past that in one warning.
_UNMOVABLE_WARNED_MAX = 1024
_FILE_MODE = 0o600
_DIR_MODE = 0o700

_OUTSIDE_ALPHABET = "job id outside the id alphabet"

_Item = TypeVar("_Item", InputRequest, InputResponse)
_Result = TypeVar("_Result")

# The quarantine events one store call makes, emitted on the loop once it ends.
_Quarantined = List[JobQuarantinedEvent]


def _read_items(
    data: Mapping[str, Any], key: str, kind: type[_Item], path: Path
) -> tuple[_Item, ...]:
    """Read a job file's list of requests or responses; anything else is corrupt."""
    raw = data.get(key)
    if raw is None:
        return ()
    if not exact_isinstance(raw, list):
        raise ConfigurationError(f"corrupt job file {path}: {key} is not a list")
    return tuple(kind.from_dict(item) for item in raw)


def _optional_text(data: Mapping[str, Any], key: str) -> Optional[str]:
    value = data.get(key)
    return None if value is None else exact_str(value)


def _finite(data: Mapping[str, Any], key: str, path: Path) -> Optional[float]:
    """Read an optional number field; one that is not a finite number is corrupt."""
    raw = data.get(key)
    if raw is None:
        return None
    # optional_float converts without raising: an int too large for a float,
    # NaN, an infinity and a bool are all None.
    value = optional_float(raw)
    if value is None:
        raise ConfigurationError(
            f"corrupt job file {path}: {key} is not a finite number"
        )
    return value


def _count(data: Mapping[str, Any], key: str, path: Path) -> int:
    """Read an int field of at least 0, 0 when absent; anything else is corrupt."""
    value = data.get(key)
    if value is None:
        return 0
    if type(value) is not int or value < 0:
        raise ConfigurationError(
            f"corrupt job file {path}: {key} is not an int of at least 0"
        )
    return value


def _mkdir_private(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)
    os.chmod(path, _DIR_MODE)


class FileJobStore(AbstractJobStore):
    """Each job record as one JSON file, <root>/jobs/<job id>.json.

    Every call holds a flock at <root>/.jobs.lock across its read, compare and
    write, so add and swap are atomic across every process sharing the
    directory; a wait of 30 s for another process is refused with
    WorkQueueBusyError, nothing written. A write goes to a temporary file in
    jobs/, is fsynced and renamed or linked into place, so a crash leaves the
    previous record whole. A job id is 1 to 128 characters of A-Z, a-z, 0-9,
    underscore, dot and hyphen, not starting with a dot, so it names a file;
    any other id is refused with ConfigurationError. Files and folders are
    made private to the owner (0o600 and 0o700) under any umask.

    A job file the store cannot hold under its name (one outside the id
    alphabet, one that does not read as a record, or one whose job_id is not
    its name) is moved into corrupt/ beside a reason note, and
    JobQuarantinedEvent goes to events, on the event loop, once the call
    that met the file ends. A file whose move fails stays where it is, with
    one warning per file per store, and is met again by the next call.

    The store reads only jobs/, so the folders of an older queue layout
    under the same root are never read.
    """

    def __init__(
        self,
        root: Path | str,
        *,
        events: Optional["AgentEventBus"] = None,
    ) -> None:
        from fairlib.core.event_bus import AgentEventBus

        if not exact_isinstance(root, (str, Path)):
            raise ConfigurationError(
                f"FileJobStore root must be a str or a Path; got {type_name(root)}."
            )
        if events is not None and not exact_isinstance(events, AgentEventBus):
            raise ConfigurationError(
                f"FileJobStore events must be an AgentEventBus or None; got "
                f"{type_name(events)}."
            )
        self._root = Path(root)
        self._jobs = self._root / "jobs"
        self._corrupt = self._root / "corrupt"
        for path in (self._root, self._jobs, self._corrupt):
            _mkdir_private(path)
        self._events = events
        self._lock_path = self._root / ".jobs.lock"
        # Job files whose move into corrupt/ failed and that a warning named,
        # at most _UNMOVABLE_WARNED_MAX of them; a scan forgets the ones it
        # no longer lists.
        self._unmovable_warned: set[str] = set()
        # Unmovable files the current call met past that bound, and the last
        # such count a warning reported.
        self._unmovable_unnamed = 0
        self._unmovable_unnamed_reported = 0

    async def add(self, record: JobRecord) -> None:
        await self._call(self._add_now, record)

    async def get(self, job_id: str) -> Optional[JobRecord]:
        return await self._call(self._get_now, job_id)

    async def list_jobs(
        self, *, status: Optional[JobStatus] = None
    ) -> Sequence[JobRecord]:
        return await self._call(self._list_now, status)

    async def swap(self, record: JobRecord, *, revision: int) -> None:
        await self._call(self._swap_now, record, revision)

    async def _call(self, work: Callable[..., _Result], *args: Any) -> _Result:
        """Run work on a worker thread; emit its quarantine events on the loop once it ends.

        The work runs to its end even when the caller is cancelled while it
        runs, so no record is left half written, and the events it made are
        emitted then, in the order it made them.
        """
        quarantined: _Quarantined = []

        def finished(task: "asyncio.Future[_Result]") -> None:
            if not task.cancelled():
                # Marks a raise as seen when the caller stopped waiting.
                task.exception()
            for event in quarantined:
                self._emit(event)

        running = asyncio.ensure_future(asyncio.to_thread(work, quarantined, *args))
        running.add_done_callback(finished)
        return await asyncio.shield(running)

    def _emit(self, event: JobQuarantinedEvent) -> None:
        if self._events is not None:
            self._events.emit(event)

    # Each member's work, on a worker thread, under the flock.

    def _file(self, job_id: object) -> Path:
        return self._jobs / f"{checked_storage_id(job_id, what='job_id')}.json"

    def _document(self, record: JobRecord) -> bytes:
        """The record as the JSON text its file holds; a record that is not JSON data is refused."""
        if not exact_isinstance(record, JobRecord):
            raise ConfigurationError(
                f"a job store holds JobRecord values; got {type_name(record)}."
            )
        document = strict_json_data(
            {
                "job_id": record.job_id,
                "payload": dict(record.payload),
                "status": record.status.value,
                "attempt": record.attempt,
                "worker_id": record.worker_id,
                "last_error": record.last_error,
                "lineage": list(record.lineage),
                "lease_token": record.lease_token,
                "restart_reason": record.restart_reason,
                "restart_backoff_seconds": record.restart_backoff_seconds,
                "result": record.result,
                "requests": [request.to_dict() for request in record.requests],
                "responses": [response.to_dict() for response in record.responses],
                "resumed": record.resumed,
                "revision": record.revision,
                "lease_expires_at": record.lease_expires_at,
            },
            what="Job record",
        )
        return json_document_text(document).encode("utf-8")

    def _add_now(self, quarantined: _Quarantined, record: JobRecord) -> None:
        data = self._document(record)
        path = self._file(record.job_id)
        with self._lock():
            if path.exists() and self._held(path, quarantined) is not None:
                raise self._duplicate(record.job_id)
            self._write_exclusive(path, data, record.job_id)

    def _get_now(self, quarantined: _Quarantined, job_id: str) -> Optional[JobRecord]:
        path = self._file(job_id)
        with self._lock():
            if not path.exists():
                return None
            return self._held(path, quarantined)

    def _list_now(
        self, quarantined: _Quarantined, status: Optional[JobStatus]
    ) -> Sequence[JobRecord]:
        with self._lock():
            listed = sorted(self._jobs.glob("*.json"))
            self._forget_unlisted_unmovable(listed)
            records: list[JobRecord] = []
            for path in listed:
                if not is_storage_id(path.stem):
                    self._quarantine(path, _OUTSIDE_ALPHABET, quarantined)
                    continue
                record = self._held(path, quarantined)
                if record is not None and (status is None or record.status is status):
                    records.append(record)
            return records

    def _swap_now(
        self, quarantined: _Quarantined, record: JobRecord, revision: int
    ) -> None:
        data = self._document(record)
        path = self._file(record.job_id)
        with self._lock():
            held = self._held(path, quarantined) if path.exists() else None
            if held is None or held.revision != revision:
                raise JobConflict(record.job_id, revision)
            write_text_atomic(path, data.decode("utf-8"), mode=_FILE_MODE)

    @contextmanager
    def _lock(self) -> Iterator[None]:
        """Hold the store's flock for one call.

        The unmovable job files the call met but did not name, past
        _UNMOVABLE_WARNED_MAX, are counted in one warning once the lock is
        released, when that count differs from the last one a warning
        reported, so a flood that stays the same is reported once.
        """
        unnamed = 0
        named = 0
        try:
            with PosixFileLock(
                self._lock_path,
                timeout_s=_LOCK_TIMEOUT_S,
                retry_s=_LOCK_RETRY_S,
                busy_error=WorkQueueBusyError,
                busy_message=(
                    f"could not lock the job store at {self._lock_path} "
                    f"within {_LOCK_TIMEOUT_S:.2f}s"
                ),
            ):
                self._unmovable_unnamed = 0
                try:
                    yield
                finally:
                    unnamed, self._unmovable_unnamed = self._unmovable_unnamed, 0
                    if unnamed == self._unmovable_unnamed_reported:
                        unnamed = 0
                    elif unnamed:
                        self._unmovable_unnamed_reported = unnamed
                        named = len(self._unmovable_warned)
        finally:
            if unnamed:
                logger.warning(
                    "Job store %s left %d more job file(s) in place that could "
                    "not be moved into %s; %d such files are named already, the "
                    "most one store names.",
                    self._root,
                    unnamed,
                    self._corrupt,
                    named,
                )

    @staticmethod
    def _duplicate(job_id: str) -> DuplicateJobError:
        return DuplicateJobError(
            f"job_id '{job_id}' is held by the job store already.", job_id=job_id
        )

    def _write_exclusive(self, path: Path, data: bytes, job_id: str) -> None:
        """Publish a new file via temp, fsync and link, so no reader sees part of it."""
        tmp = path.with_name(f"{path.name}.{uuid.uuid4().hex}.tmp")
        flags = os.O_CREAT | os.O_EXCL | os.O_WRONLY | getattr(os, "O_NOFOLLOW", 0)
        fd = os.open(tmp, flags, _FILE_MODE)
        try:
            with os.fdopen(fd, "wb") as handle:
                handle.write(data)
                handle.flush()
                os.fsync(handle.fileno())
            try:
                os.link(tmp, path)
            except FileExistsError as exc:
                raise self._duplicate(job_id) from exc
            fsync_directory(path.parent)
        finally:
            tmp.unlink(missing_ok=True)

    def _held(self, path: Path, quarantined: _Quarantined) -> Optional[JobRecord]:
        """The record path holds, or None once a corrupt file is set aside."""
        try:
            return self._read(path)
        except ConfigurationError as exc:
            self._quarantine(path, exception_text(exc), quarantined)
            return None

    def _forget_unlisted_unmovable(self, listed: Sequence[Path]) -> None:
        """Forget the named unmovable files that a scan of jobs/ no longer lists."""
        if self._unmovable_warned:
            names = {str(path) for path in listed}
            self._unmovable_warned &= names

    def _quarantine(self, path: Path, reason: str, quarantined: _Quarantined) -> None:
        """Move a job file the store cannot hold into corrupt/ with a reason note.

        A move that fails leaves the file where it is and makes no event: the
        next call meets it again. The first failure for a file warns, naming
        it, once per store, and a scan that no longer lists the file forgets
        it. A store names at most _UNMOVABLE_WARNED_MAX such files at a time;
        the call counts the ones past that in one warning. The file name is
        shown on one visible line in the note, the warning and the event.
        """
        # The target is named by a uuid alone, so a long stem never makes the
        # rename fail; the reason note names the original file.
        target = self._corrupt / f"{uuid.uuid4().hex}.json"
        try:
            path.replace(target)
        except OSError as exc:
            key = str(path)
            if key in self._unmovable_warned:
                return
            if len(self._unmovable_warned) >= _UNMOVABLE_WARNED_MAX:
                self._unmovable_unnamed += 1
                return
            self._unmovable_warned.add(key)
            logger.warning(
                "Job file %s/%s is left in place: it could not be moved into "
                "%s (%s): %s",
                path.parent.name,
                shown_file_names([path.name]),
                self._corrupt,
                reason,
                exception_text(exc),
            )
            return
        self._unmovable_warned.discard(str(path))
        note = target.with_suffix(target.suffix + ".reason")
        try:
            note.write_text(
                f"{shown_file_names([path.name])}: {reason}", encoding="utf-8"
            )
        except OSError:
            pass
        quarantined.append(
            JobQuarantinedEvent(
                job_id=shown_file_names([path.stem]),
                path=str(target),
                reason=reason,
            )
        )

    def _read(self, path: Path) -> JobRecord:
        try:
            data = read_json_document(path, what="Job file")
        except OSError as exc:
            raise ConfigurationError(
                f"corrupt job file {path}: {exception_text(exc)}"
            ) from exc
        if not exact_isinstance(data, dict):
            raise ConfigurationError(f"corrupt job file {path}: not a mapping")
        job_id = exact_str(data.get("job_id") or path.stem)
        if job_id != path.stem:
            raise ConfigurationError(
                f"corrupt job file {path}: its job_id is not its file name"
            )
        status_raw = exact_str(data.get("status") or JobStatus.PENDING.value)
        try:
            status = JobStatus(status_raw)
        except ValueError as exc:
            raise ConfigurationError(
                f"corrupt job file {path}: unknown status {status_raw!r}"
            ) from exc
        lineage = data.get("lineage")
        if lineage is None:
            lineage = []
        if not exact_isinstance(lineage, list) or not all(
            type(item) is str for item in lineage
        ):
            raise ConfigurationError(
                f"corrupt job file {path}: lineage is not a list of str"
            )
        payload = data.get("payload") or {}
        if not exact_isinstance(payload, dict):
            raise ConfigurationError(f"corrupt job file {path}: payload not a mapping")
        resumed = data.get("resumed")
        if resumed is None:
            resumed = False
        if type(resumed) is not bool:
            raise ConfigurationError(f"corrupt job file {path}: resumed is not a bool")
        return JobRecord(
            job_id=job_id,
            payload=payload,
            status=status,
            attempt=_count(data, "attempt", path),
            worker_id=_optional_text(data, "worker_id"),
            last_error=_optional_text(data, "last_error"),
            lineage=tuple(lineage),
            lease_token=_optional_text(data, "lease_token"),
            restart_reason=_optional_text(data, "restart_reason"),
            restart_backoff_seconds=_finite(data, "restart_backoff_seconds", path),
            result=_optional_text(data, "result"),
            requests=_read_items(data, "requests", InputRequest, path),
            responses=_read_items(data, "responses", InputResponse, path),
            resumed=resumed,
            revision=_count(data, "revision", path),
            lease_expires_at=_finite(data, "lease_expires_at", path),
        )
