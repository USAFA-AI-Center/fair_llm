# <NOT_REVIEWED>
"""Filesystem-backed work queue with cross-process leased claims.

Workers claim under a shared fcntl lock on root/.queue.lock (the same POSIX
flock helper CostBudget uses for its day ledger). Writes go to a temp file,
fsync, then os.link/rename into place so a crash never leaves an empty
pending JSON that poisons claim(). Corrupt files are moved to corrupt/ and
skipped. Not a networked store: replace this backend for distributed use.
"""

from __future__ import annotations

import json
import os
import time
import uuid
from collections.abc import Mapping
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Any, Iterator, Optional, Sequence

from fairlib.core.errors import (
    ConfigurationError,
    DuplicateJobError,
    LeaseLostError,
    WorkQueueBusyError,
)
from fairlib.core.events import (
    JobClaimedEvent,
    JobCompletedEvent,
    JobDeadLetterEvent,
    JobQuarantinedEvent,
    JobReclaimedEvent,
    JobReleasedEvent,
    JobRestartEvent,
)
from fairlib.core.interfaces.orchestration import AbstractWorkQueue
from fairlib.core.json_utils import plain_data
from fairlib.core.limits import (
    exact_isinstance,
    exact_str,
    exception_text,
    optional_float,
    type_name,
)
from fairlib.core.log import get_logger
from fairlib.core.persistence import (
    _read_json_document_no_follow,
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
from fairlib.core.types import JobRecord, JobStatus
from fairlib.modules.orchestration.limits import (
    backoff_for_attempt,
    orchestration_limits,
)

if TYPE_CHECKING:
    from fairlib.core.interfaces.event_bus import AbstractEventBus

__all__ = ["FileWorkQueue"]

logger = get_logger(__name__)

_QUEUE_LOCK_TIMEOUT_S = 30.0
_QUEUE_LOCK_RETRY_S = 0.02
# How many unmovable job files one queue names in a warning; a queue
# operation counts the ones past that in one warning.
_UNMOVABLE_WARNED_MAX = 1024
_FILE_MODE = 0o600
_DIR_MODE = 0o700


_OUTSIDE_ALPHABET = "job id outside the id alphabet"


def _safe_job_id(job_id: str) -> str:
    """Return job_id when it is inside the id alphabet a session id uses."""
    return checked_storage_id(job_id, what="job_id")


def _normalize_payload(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Return the payload as strict JSON data; anything else is refused naming its key path."""
    if not exact_isinstance(payload, Mapping):
        raise ConfigurationError("enqueue payload must be a mapping.")
    for key in payload:
        if not exact_isinstance(key, str):
            raise ConfigurationError(
                f"enqueue payload keys must be strings (got {type(key).__name__})."
            )
    return strict_json_data(
        plain_data(dict(payload), expand_dataclasses=False), what="Enqueue payload"
    )


def _mkdir_private(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)
    os.chmod(path, _DIR_MODE)


class FileWorkQueue(AbstractWorkQueue):
    """JSON files under root/{pending,claimed,done,corrupt}/ with leased claims."""

    def __init__(
        self,
        root: Path | str,
        *,
        events: Optional["AbstractEventBus"] = None,
    ) -> None:
        # The caps come from settings.limits.orchestration, read once here.
        resolved = orchestration_limits()
        self._root = Path(root)
        self._pending = self._root / "pending"
        self._claimed = self._root / "claimed"
        self._done = self._root / "done"
        self._corrupt = self._root / "corrupt"
        _mkdir_private(self._root)
        for path in (self._pending, self._claimed, self._done, self._corrupt):
            _mkdir_private(path)
        self._claim_lease_seconds = float(resolved.claim_lease_seconds)
        self._max_attempts = int(resolved.max_attempts)
        self._limits = resolved
        self._events = events
        self._lock_path = self._root / ".queue.lock"
        # Job files whose move into corrupt/ failed and that a warning named,
        # at most _UNMOVABLE_WARNED_MAX of them; a scan of their folder
        # forgets the ones it no longer lists.
        self._unmovable_warned: set[str] = set()
        # Unmovable files the current queue operation met past that bound,
        # and the last such count a warning reported.
        self._unmovable_unnamed = 0
        self._unmovable_unnamed_reported = 0

    @contextmanager
    def _queue_lock(self) -> Iterator[None]:
        """Hold the queue's flock for one operation.

        The unmovable job files the operation met but did not name, past
        _UNMOVABLE_WARNED_MAX, are counted in one warning once the lock is
        released, when that count differs from the last one a warning
        reported, so a flood that stays the same is reported once.
        """
        unnamed = 0
        named = 0
        try:
            with PosixFileLock(
                self._lock_path,
                timeout_s=_QUEUE_LOCK_TIMEOUT_S,
                retry_s=_QUEUE_LOCK_RETRY_S,
                busy_error=WorkQueueBusyError,
                busy_message=(
                    f"could not lock work queue at {self._lock_path} "
                    f"within {_QUEUE_LOCK_TIMEOUT_S:.2f}s"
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
                    "Work queue %s left %d more job file(s) in place that could "
                    "not be moved into %s; %d such files are named already, the "
                    "most one queue names.",
                    self._root,
                    unnamed,
                    self._corrupt,
                    named,
                )

    def _emit(self, event: Any) -> None:
        if self._events is not None:
            self._events.emit(event)

    def enqueue(
        self, payload: Mapping[str, Any], *, job_id: Optional[str] = None
    ) -> JobRecord:
        body = _normalize_payload(payload)
        jid = _safe_job_id(job_id) if job_id else uuid.uuid4().hex
        record = JobRecord(
            job_id=jid,
            payload=body,
            status=JobStatus.PENDING,
            attempt=0,
            lineage=(),
        )
        path = self._pending / f"{jid}.json"
        with self._queue_lock():
            if self._job_exists_unlocked(jid):
                raise DuplicateJobError(
                    f"job_id '{jid}' already exists in the queue.", job_id=jid
                )
            self._write_exclusive(path, record)
        return record

    def _job_exists_unlocked(self, job_id: str) -> bool:
        for folder in (self._pending, self._claimed, self._done):
            if (folder / f"{job_id}.json").is_file():
                return True
            if folder is self._claimed and (folder / f"{job_id}.claim").is_file():
                return True
        return False

    def claim(self, *, worker_id: str) -> Optional[JobRecord]:
        worker = exact_str(worker_id)
        if not worker:
            raise ConfigurationError("worker_id must be a non-empty string.")
        with self._queue_lock():
            self._reclaim_expired_claims()
            pending = sorted(self._pending.glob("*.json"))
            self._forget_unlisted_unmovable(self._pending, pending)
            for path in pending:
                if not is_storage_id(path.stem):
                    self._quarantine(path, _OUTSIDE_ALPHABET)
                    continue
                record = self._read_or_quarantine(path)
                if record is None:
                    continue
                if record.job_id != path.stem:
                    self._quarantine(path, "stem/job_id mismatch")
                    continue
                done_path = self._done / f"{record.job_id}.json"
                if done_path.is_file():
                    path.unlink(missing_ok=True)
                    continue
                claim_marker = self._claimed / f"{record.job_id}.claim"
                if claim_marker.exists():
                    continue
                lease_token = uuid.uuid4().hex
                try:
                    self._write_claim_marker(
                        claim_marker, worker=worker, token=lease_token
                    )
                    claimed = JobRecord(
                        job_id=record.job_id,
                        payload=dict(record.payload),
                        status=JobStatus.CLAIMED,
                        attempt=record.attempt + 1,
                        worker_id=worker,
                        last_error=record.last_error,
                        lineage=record.lineage + (worker,),
                        lease_token=lease_token,
                        restart_reason=record.restart_reason,
                        restart_backoff_seconds=record.restart_backoff_seconds,
                    )
                    claimed_path = self._claimed / f"{record.job_id}.json"
                    self._write(claimed_path, claimed)
                    path.unlink(missing_ok=True)
                    self._emit(
                        JobClaimedEvent(
                            job_id=claimed.job_id,
                            worker_id=worker,
                            attempt=claimed.attempt,
                        )
                    )
                    return claimed
                except Exception:
                    claim_marker.unlink(missing_ok=True)
                    (self._claimed / f"{record.job_id}.json").unlink(missing_ok=True)
                    raise
            return None

    def confirm_claim(self, job_id: str, *, worker_id: str, lease_token: str) -> None:
        """Raise LeaseLostError when this worker no longer holds the live claim."""
        jid = _safe_job_id(job_id)
        worker = exact_str(worker_id)
        token = exact_str(lease_token)
        if not worker:
            raise ConfigurationError("worker_id must be a non-empty string.")
        if not token:
            raise ConfigurationError("lease_token must be a non-empty string.")
        with self._queue_lock():
            self._require_live_claim_unlocked(jid, worker=worker, token=token)

    def renew(self, job_id: str, *, worker_id: str, lease_token: str) -> None:
        """Refresh the claim lease so a live worker is not reclaimed mid-work."""
        jid = _safe_job_id(job_id)
        worker = exact_str(worker_id)
        token = exact_str(lease_token)
        if not worker:
            raise ConfigurationError("worker_id must be a non-empty string.")
        if not token:
            raise ConfigurationError("lease_token must be a non-empty string.")
        with self._queue_lock():
            claim_marker = self._require_live_claim_unlocked(
                jid, worker=worker, token=token
            )
            self._write_claim_marker(claim_marker, worker=worker, token=token)

    def release(
        self,
        job_id: str,
        *,
        worker_id: str,
        lease_token: str,
        error: Optional[str] = None,
    ) -> JobRecord:
        """Return a live claim to pending, or dead-letter when max_attempts is spent."""
        jid = _safe_job_id(job_id)
        worker = exact_str(worker_id)
        token = exact_str(lease_token)
        if not worker:
            raise ConfigurationError("worker_id must be a non-empty string.")
        if not token:
            raise ConfigurationError("lease_token must be a non-empty string.")
        with self._queue_lock():
            claim_marker = self._require_live_claim_unlocked(
                jid, worker=worker, token=token
            )
            claimed_path = self._claimed / f"{jid}.json"
            record = self._read(claimed_path)
            reason = error or record.last_error or "released"
            self._emit(
                JobReleasedEvent(
                    job_id=record.job_id,
                    worker_id=worker,
                    attempt=record.attempt,
                    error=error,
                )
            )
            if self._max_attempts > 0 and record.attempt >= self._max_attempts:
                return self._dead_letter_unlocked(
                    record,
                    claim_marker=claim_marker,
                    claimed_path=claimed_path,
                    reason=reason,
                )
            backoff = backoff_for_attempt(self._limits, record.attempt)
            pending = JobRecord(
                job_id=record.job_id,
                payload=dict(record.payload),
                status=JobStatus.PENDING,
                attempt=record.attempt,
                worker_id=None,
                last_error=error or record.last_error,
                lineage=record.lineage,
                lease_token=None,
                restart_reason=reason,
                restart_backoff_seconds=backoff,
            )
            self._write(self._pending / f"{jid}.json", pending)
            claimed_path.unlink(missing_ok=True)
            claim_marker.unlink(missing_ok=True)
            self._emit(
                JobRestartEvent(
                    job_id=pending.job_id,
                    attempt=pending.attempt,
                    reason=reason,
                    backoff_seconds=backoff,
                )
            )
            return pending

    def _require_live_claim_unlocked(
        self, jid: str, *, worker: str, token: str
    ) -> Path:
        claim_marker = self._claimed / f"{jid}.claim"
        claimed_path = self._claimed / f"{jid}.json"
        if not claim_marker.is_file() or not claimed_path.is_file():
            raise LeaseLostError(
                f"job_id '{jid}' is not claimed; an active claim is required.",
                job_id=jid,
            )
        owner = self._claim_worker_id(claim_marker)
        marker_token = self._claim_lease_token(claim_marker)
        record = self._read(claimed_path)
        if (owner or record.worker_id) != worker:
            raise LeaseLostError(
                f"job_id '{jid}' is claimed by {owner or record.worker_id!r}; "
                f"this worker_id does not hold the lease.",
                job_id=jid,
            )
        live = marker_token or record.lease_token
        if live != token:
            raise LeaseLostError(
                f"job_id '{jid}' lease_token is stale; claim was reclaimed.",
                job_id=jid,
            )
        return claim_marker

    def _write_claim_marker(
        self, claim_marker: Path, *, worker: str, token: str
    ) -> None:
        payload = json.dumps(
            {
                "worker_id": worker,
                "claimed_at": time.time(),
                "lease_token": token,
            },
            sort_keys=True,
        )
        write_text_atomic(claim_marker, payload, mode=_FILE_MODE)

    def _reclaim_expired_claims(self) -> None:
        """Move stale claimed jobs back to pending (caller holds queue lock).

        An expired claim on a job whose id is outside the id alphabet is
        dropped and its claimed record quarantined (a twin already in done/
        stays there), so it never blocks a later claim; an unexpired one
        waits for its lease to run out.
        """
        for marker in list(self._claimed.glob("*.claim")):
            if not self._lease_expired(marker):
                continue
            if is_storage_id(marker.stem):
                self._reclaim_stale(marker.stem)
                continue
            claimed_path = self._claimed / f"{marker.stem}.json"
            if (self._done / f"{marker.stem}.json").is_file():
                claimed_path.unlink(missing_ok=True)
            elif claimed_path.is_file():
                self._quarantine(claimed_path, _OUTSIDE_ALPHABET)
            marker.unlink(missing_ok=True)

    def complete(
        self,
        job_id: str,
        *,
        succeeded: bool,
        error: Optional[str] = None,
        worker_id: str,
        lease_token: str,
        result: Optional[str] = None,
    ) -> JobRecord:
        """Mark a claimed job finished; only the live claim generation may complete.

        A succeeded completion stores result on the finished record and the
        JobCompletedEvent; a failed one refuses a result, and a result that
        is not text is refused rather than stored as its repr.
        """
        jid = _safe_job_id(job_id)
        worker = exact_str(worker_id)
        token = exact_str(lease_token)
        if not worker:
            raise ConfigurationError("worker_id must be a non-empty string.")
        if not token:
            raise ConfigurationError("lease_token must be a non-empty string.")
        if result is not None and not succeeded:
            raise ConfigurationError(
                "a failed completion has no result; pass result only with "
                "succeeded=True."
            )
        if result is not None and not exact_isinstance(result, str):
            raise ConfigurationError(
                f"result is a {type_name(result)}, not text; pass the answer "
                "text or None."
            )
        answer = exact_str(result) if result is not None else None
        with self._queue_lock():
            claim_marker = self._require_live_claim_unlocked(
                jid, worker=worker, token=token
            )
            claimed_path = self._claimed / f"{jid}.json"
            record = self._read(claimed_path)
            if record.job_id != jid:
                raise ConfigurationError(
                    f"corrupt claimed job {claimed_path}: job_id mismatch."
                )
            finished = JobRecord(
                job_id=record.job_id,
                payload=dict(record.payload),
                status=JobStatus.SUCCEEDED if succeeded else JobStatus.FAILED,
                attempt=record.attempt,
                worker_id=record.worker_id,
                last_error=error,
                lineage=record.lineage,
                lease_token=None,
                result=answer,
            )
            done_path = self._done / f"{jid}.json"
            self._write(done_path, finished)
            claimed_path.unlink(missing_ok=True)
            claim_marker.unlink(missing_ok=True)
            (self._pending / f"{jid}.json").unlink(missing_ok=True)
            self._emit(
                JobCompletedEvent(
                    job_id=finished.job_id,
                    worker_id=finished.worker_id,
                    attempt=finished.attempt,
                    succeeded=succeeded,
                    error=error,
                    result=answer,
                )
            )
            return finished

    def _claim_worker_id(self, claim_marker: Path) -> Optional[str]:
        data = self._claim_marker_data(claim_marker)
        return None if data is None else data.get("worker_id")

    def _claim_lease_token(self, claim_marker: Path) -> Optional[str]:
        data = self._claim_marker_data(claim_marker)
        return None if data is None else data.get("lease_token")

    def _claim_marker_data(self, claim_marker: Path) -> Optional[dict[str, Any]]:
        """Read a claim marker as the JSON object a claim wrote; None when it is gone.

        The marker is read with the strict persisted-file reader through a
        no-follow open. A missing marker is None (a reclaim raced the
        caller). Anything else that is not a JSON object whose worker_id and
        lease_token are text or absent refuses this job's call with
        ConfigurationError; every other job is unaffected, and once the
        lease runs out the job is reclaimed and its marker rewritten.
        """
        try:
            data = _read_json_document_no_follow(claim_marker, what="Claim marker")
        except FileNotFoundError:
            return None
        except ConfigurationError as exc:
            raise ConfigurationError(
                f"corrupt claim marker {claim_marker}: {exception_text(exc)}"
            ) from exc
        except OSError as exc:
            raise ConfigurationError(
                f"corrupt claim marker {claim_marker}: it cannot be read: "
                f"{exception_text(exc)}"
            ) from exc
        if not exact_isinstance(data, dict):
            raise ConfigurationError(
                f"corrupt claim marker {claim_marker}: not a JSON object"
            )
        for key in ("worker_id", "lease_token"):
            value = data.get(key)
            if value is not None and type(value) is not str:
                raise ConfigurationError(
                    f"corrupt claim marker {claim_marker}: {key} is not text"
                )
        return data

    def get(self, job_id: str) -> Optional[JobRecord]:
        jid = _safe_job_id(job_id)
        with self._queue_lock():
            for folder in (self._done, self._claimed, self._pending):
                path = folder / f"{jid}.json"
                if path.is_file():
                    return self._read_or_quarantine(path)
            return None

    def list_jobs(self, *, status: Optional[JobStatus] = None) -> Sequence[JobRecord]:
        """Return every job; a file whose id is outside the alphabet is skipped with a warning."""
        with self._queue_lock():
            by_id: dict[str, JobRecord] = {}
            skipped: list[str] = []
            for folder in (self._pending, self._claimed, self._done):
                listed = sorted(folder.glob("*.json"))
                self._forget_unlisted_unmovable(folder, listed)
                for path in listed:
                    if not is_storage_id(path.stem):
                        skipped.append(f"{folder.name}/{path.name}")
                        continue
                    record = self._read_or_quarantine(path)
                    if record is None:
                        continue
                    prior = by_id.get(record.job_id)
                    if prior is None or folder is self._claimed or folder is self._done:
                        by_id[record.job_id] = record
            if skipped:
                logger.warning(
                    "Work queue %s skips %d job file(s) whose id is outside the id "
                    "alphabet (rename each into A-Z a-z 0-9 _ . -, not starting "
                    "with a dot, at most 128 characters): %s",
                    self._root,
                    len(skipped),
                    shown_file_names(skipped),
                )
            records = list(by_id.values())
            if status is None:
                return records
            return [record for record in records if record.status is status]

    def _lease_expired(self, claim_marker: Path) -> bool:
        try:
            claimed_at = claim_marker.stat().st_mtime
        except OSError:
            return True
        return (time.time() - float(claimed_at)) > self._claim_lease_seconds

    def _dead_letter_unlocked(
        self,
        record: JobRecord,
        *,
        claim_marker: Path,
        claimed_path: Path,
        reason: str,
    ) -> JobRecord:
        dead = JobRecord(
            job_id=record.job_id,
            payload=dict(record.payload),
            status=JobStatus.FAILED,
            attempt=record.attempt,
            worker_id=record.worker_id,
            last_error=reason,
            lineage=record.lineage,
        )
        done_path = self._done / f"{record.job_id}.json"
        self._write(done_path, dead)
        claimed_path.unlink(missing_ok=True)
        claim_marker.unlink(missing_ok=True)
        (self._pending / f"{record.job_id}.json").unlink(missing_ok=True)
        self._emit(
            JobDeadLetterEvent(
                job_id=dead.job_id,
                attempt=dead.attempt,
                reason=reason,
            )
        )
        return dead

    def _reclaim_stale(self, job_id: str) -> None:
        """Drop a stale claim so the pending job can be taken again."""
        jid = _safe_job_id(job_id)
        claimed_path = self._claimed / f"{jid}.json"
        claim_marker = self._claimed / f"{jid}.claim"
        done_path = self._done / f"{jid}.json"
        if done_path.is_file():
            claimed_path.unlink(missing_ok=True)
            claim_marker.unlink(missing_ok=True)
            return
        if claimed_path.is_file():
            record = self._read_or_quarantine(claimed_path)
            if record is None:
                claim_marker.unlink(missing_ok=True)
                return
            previous_worker = record.worker_id
            reason = record.last_error or "lease expired"
            if self._max_attempts > 0 and record.attempt >= self._max_attempts:
                self._dead_letter_unlocked(
                    record,
                    claim_marker=claim_marker,
                    claimed_path=claimed_path,
                    reason=reason
                    if record.last_error
                    else f"max_attempts ({self._max_attempts}) exceeded",
                )
                return
            backoff = backoff_for_attempt(self._limits, record.attempt)
            pending_path = self._pending / f"{jid}.json"
            pending = JobRecord(
                job_id=record.job_id,
                payload=dict(record.payload),
                status=JobStatus.PENDING,
                attempt=record.attempt,
                worker_id=None,
                last_error=record.last_error,
                lineage=record.lineage,
                restart_reason=reason,
                restart_backoff_seconds=backoff,
            )
            self._write(pending_path, pending)
            claimed_path.unlink(missing_ok=True)
            claim_marker.unlink(missing_ok=True)
            self._emit(
                JobReclaimedEvent(
                    job_id=pending.job_id,
                    previous_worker_id=previous_worker,
                    attempt=pending.attempt,
                )
            )
            self._emit(
                JobRestartEvent(
                    job_id=pending.job_id,
                    attempt=pending.attempt,
                    reason=reason,
                    backoff_seconds=backoff,
                )
            )
            return
        claim_marker.unlink(missing_ok=True)

    def _write_exclusive(self, path: Path, record: JobRecord) -> None:
        """Publish via temp + fsync + link so readers never see a partial file."""
        document = strict_json_data(self._to_dict(record), what="Job record")
        data = json_document_text(document).encode("utf-8")
        tmp = path.with_suffix(path.suffix + f".{uuid.uuid4().hex}.tmp")
        flags = os.O_CREAT | os.O_EXCL | os.O_WRONLY
        nofollow = getattr(os, "O_NOFOLLOW", 0)
        try:
            fd = os.open(tmp, flags | nofollow, _FILE_MODE)
        except FileExistsError as exc:
            raise DuplicateJobError(
                f"job_id '{record.job_id}' already exists in the queue.",
                job_id=record.job_id,
            ) from exc
        try:
            with os.fdopen(fd, "wb") as handle:
                handle.write(data)
                handle.flush()
                os.fsync(handle.fileno())
            try:
                os.link(tmp, path)
            except FileExistsError as exc:
                raise DuplicateJobError(
                    f"job_id '{record.job_id}' already exists in the queue.",
                    job_id=record.job_id,
                ) from exc
            fsync_directory(path.parent)
        finally:
            tmp.unlink(missing_ok=True)

    def _write(self, path: Path, record: JobRecord) -> None:
        document = strict_json_data(self._to_dict(record), what="Job record")
        write_text_atomic(path, json_document_text(document), mode=_FILE_MODE)

    @staticmethod
    def _to_dict(record: JobRecord) -> dict:
        return {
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
        }

    def _read_or_quarantine(self, path: Path) -> Optional[JobRecord]:
        try:
            return self._read(path)
        except ConfigurationError as exc:
            self._quarantine(path, exception_text(exc))
            return None

    def _forget_unlisted_unmovable(self, folder: Path, listed: Sequence[Path]) -> None:
        """Forget the named unmovable files of folder that its scan no longer lists."""
        if not self._unmovable_warned:
            return
        prefix = str(folder)
        names = {str(path) for path in listed}
        self._unmovable_warned = {
            key
            for key in self._unmovable_warned
            if key in names or os.path.dirname(key) != prefix
        }

    def _quarantine(self, path: Path, reason: str) -> None:
        """Move a job file the queue cannot use into corrupt/ with a reason note.

        A move that fails leaves the file where it is and emits no event: the
        next scan sees it again. The first failure for a file warns, naming
        it, once per queue instance, so a poll that keeps meeting the file
        does not repeat the warning; a scan that no longer lists the file
        forgets it. A queue names at most _UNMOVABLE_WARNED_MAX such files at
        a time; the queue operation counts the ones past that in one
        warning, given when the count differs from the last one reported.
        The file name is shown on one visible line in the note,
        the warning and the event.
        """
        # The target is named by a uuid alone, so a long stem never makes the
        # rename fail; the reason file names the original file.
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
        self._emit(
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
        status_raw = exact_str(data.get("status") or JobStatus.PENDING.value)
        try:
            status = JobStatus(status_raw)
        except ValueError as exc:
            raise ConfigurationError(
                f"corrupt job file {path}: unknown status {status_raw!r}"
            ) from exc
        lineage_raw = data.get("lineage")
        if lineage_raw is None:
            lineage_raw = []
        if not exact_isinstance(lineage_raw, list) or not all(
            type(item) is str for item in lineage_raw
        ):
            raise ConfigurationError(
                f"corrupt job file {path}: lineage is not a list of str"
            )
        lineage = tuple(lineage_raw)
        payload = data.get("payload") or {}
        if not exact_isinstance(payload, dict):
            raise ConfigurationError(f"corrupt job file {path}: payload not a mapping")
        token_raw = data.get("lease_token")
        lease_token = exact_str(token_raw) if token_raw is not None else None
        attempt = data.get("attempt")
        if attempt is None:
            attempt = 0
        if type(attempt) is not int or attempt < 0:
            raise ConfigurationError(
                f"corrupt job file {path}: attempt is not an int of at least 0"
            )
        backoff_raw = data.get("restart_backoff_seconds")
        restart_backoff: Optional[float] = None
        if backoff_raw is not None:
            # optional_float converts without raising: an int too large for a
            # float, NaN, an infinity and a bool are all None.
            restart_backoff = optional_float(backoff_raw)
            if restart_backoff is None:
                raise ConfigurationError(
                    f"corrupt job file {path}: restart_backoff_seconds is not a "
                    "finite number"
                )
        return JobRecord(
            job_id=exact_str(data.get("job_id") or path.stem),
            payload=payload,
            status=status,
            attempt=attempt,
            worker_id=(
                exact_str(data.get("worker_id"))
                if data.get("worker_id") is not None
                else None
            ),
            last_error=(
                exact_str(data.get("last_error"))
                if data.get("last_error") is not None
                else None
            ),
            lineage=lineage,
            lease_token=lease_token,
            restart_reason=(
                exact_str(data.get("restart_reason"))
                if data.get("restart_reason") is not None
                else None
            ),
            restart_backoff_seconds=restart_backoff,
            result=(
                exact_str(data.get("result"))
                if data.get("result") is not None
                else None
            ),
        )
