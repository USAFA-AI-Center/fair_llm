"""Filesystem-backed durable work queue with atomic claim (single-node).

Workers claim by creating an exclusive marker under claimed/; the loser of
the race leaves the job for another worker. Stale claim markers older than
claim_lease_seconds are reclaimed unless renew() refreshed the lease.
complete() requires the claiming worker_id (fencing). get/list prefer
done/claimed over orphan pending. Not a networked store: replace this
backend for distributed deployments.
"""

from __future__ import annotations

import json
import os
import re
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

from fairlib.core.errors import ConfigurationError
from fairlib.core.interfaces.orchestration import (
    AbstractWorkQueue,
    JobRecord,
    JobStatus,
)
from fairlib.core.limits import exact_isinstance, exact_str

__all__ = ["FileWorkQueue"]

_JOB_ID_RE = re.compile(r"^[A-Za-z0-9_-]+$")
_DEFAULT_CLAIM_LEASE_SECONDS = 300.0
# Finite default so crashed workers cannot reclaim forever.
_DEFAULT_MAX_ATTEMPTS = 3


def _safe_job_id(job_id: str) -> str:
    jid = exact_str(job_id)
    if not jid or not _JOB_ID_RE.fullmatch(jid):
        raise ConfigurationError(
            "job_id must be a non-empty string of letters, digits, "
            "underscore, or hyphen."
        )
    return jid


class FileWorkQueue(AbstractWorkQueue):
    """JSON files under root/{pending,claimed,done}/ with O_EXCL claim + lease."""

    def __init__(
        self,
        root: Path | str,
        *,
        claim_lease_seconds: float = _DEFAULT_CLAIM_LEASE_SECONDS,
        max_attempts: int = _DEFAULT_MAX_ATTEMPTS,
    ) -> None:
        self._root = Path(root)
        self._pending = self._root / "pending"
        self._claimed = self._root / "claimed"
        self._done = self._root / "done"
        for path in (self._pending, self._claimed, self._done):
            path.mkdir(parents=True, exist_ok=True)
        if claim_lease_seconds <= 0:
            raise ConfigurationError("claim_lease_seconds must be > 0.")
        if max_attempts < 1:
            raise ConfigurationError(
                "max_attempts must be >= 1 (unbounded reclaim is not allowed)."
            )
        self._claim_lease_seconds = float(claim_lease_seconds)
        self._max_attempts = int(max_attempts)
        self._lock = threading.Lock()

    def enqueue(
        self, payload: Mapping[str, Any], *, job_id: Optional[str] = None
    ) -> JobRecord:
        if not exact_isinstance(payload, dict) and not hasattr(payload, "items"):
            raise ConfigurationError("enqueue payload must be a mapping.")
        jid = _safe_job_id(job_id) if job_id else uuid.uuid4().hex
        # Fail closed before writing when payload is not JSON-serializable.
        try:
            json.dumps(dict(payload), sort_keys=True)
        except TypeError as exc:
            raise ConfigurationError(
                f"enqueue payload for job_id '{jid}' is not JSON-serializable: {exc}"
            ) from exc
        record = JobRecord(
            job_id=jid,
            payload=dict(payload),
            status=JobStatus.PENDING,
            attempt=0,
            lineage=(),
        )
        path = self._pending / f"{jid}.json"
        self._write_exclusive(path, record)
        return record

    def claim(self, *, worker_id: str) -> Optional[JobRecord]:
        worker = exact_str(worker_id)
        if not worker:
            raise ConfigurationError("worker_id must be a non-empty string.")
        with self._lock:
            self._reclaim_expired_claims()
            pending = sorted(self._pending.glob("*.json"))
            for path in pending:
                record = self._read(path)
                if record.job_id != path.stem:
                    raise ConfigurationError(
                        f"corrupt job file {path}: stem {path.stem!r} does not "
                        f"match job_id {record.job_id!r}."
                    )
                done_path = self._done / f"{record.job_id}.json"
                if done_path.is_file():
                    # Orphan pending left after a successful complete: drop it.
                    path.unlink(missing_ok=True)
                    continue
                claim_marker = self._claimed / f"{record.job_id}.claim"
                if claim_marker.exists():
                    continue
                try:
                    fd = os.open(
                        claim_marker, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644
                    )
                except FileExistsError:
                    continue
                try:
                    try:
                        lease_token = uuid.uuid4().hex
                        payload = json.dumps(
                            {
                                "worker_id": worker,
                                "claimed_at": time.time(),
                                "lease_token": lease_token,
                            },
                            sort_keys=True,
                        )
                        os.write(fd, payload.encode("utf-8"))
                    finally:
                        os.close(fd)
                    claimed = JobRecord(
                        job_id=record.job_id,
                        payload=dict(record.payload),
                        status=JobStatus.CLAIMED,
                        attempt=record.attempt + 1,
                        worker_id=worker,
                        last_error=record.last_error,
                        lineage=record.lineage + (worker,),
                        lease_token=lease_token,
                    )
                    claimed_path = self._claimed / f"{record.job_id}.json"
                    self._write(claimed_path, claimed)
                    path.unlink(missing_ok=True)
                    return claimed
                except Exception:
                    claim_marker.unlink(missing_ok=True)
                    (self._claimed / f"{record.job_id}.json").unlink(missing_ok=True)
                    raise
            return None

    def confirm_claim(self, job_id: str, *, worker_id: str, lease_token: str) -> None:
        """Raise when this worker no longer holds the live claim generation.

        Call before side effects so a reclaimed prior generation cannot keep
        running authorized work after a second worker claims the job.
        """
        jid = _safe_job_id(job_id)
        worker = exact_str(worker_id)
        token = exact_str(lease_token)
        if not worker:
            raise ConfigurationError("worker_id must be a non-empty string.")
        if not token:
            raise ConfigurationError("lease_token must be a non-empty string.")
        with self._lock:
            claim_marker = self._claimed / f"{jid}.claim"
            claimed_path = self._claimed / f"{jid}.json"
            if not claim_marker.is_file() or not claimed_path.is_file():
                raise ConfigurationError(
                    f"job_id '{jid}' is not claimed; confirm_claim requires an "
                    "active claim generation."
                )
            owner = self._claim_worker_id(claim_marker)
            marker_token = self._claim_lease_token(claim_marker)
            record = self._read(claimed_path)
            if (owner or record.worker_id) != worker:
                raise ConfigurationError(
                    f"job_id '{jid}' is claimed by {owner or record.worker_id!r}; "
                    f"confirm_claim requires the claiming worker_id."
                )
            live = marker_token or record.lease_token
            if live != token:
                raise ConfigurationError(
                    f"job_id '{jid}' lease_token is stale; claim was reclaimed."
                )

    def renew(
        self, job_id: str, *, worker_id: str, lease_token: Optional[str] = None
    ) -> None:
        """Refresh the claim lease so a live worker is not reclaimed mid-work."""
        jid = _safe_job_id(job_id)
        worker = exact_str(worker_id)
        if not worker:
            raise ConfigurationError("worker_id must be a non-empty string.")
        with self._lock:
            claim_marker = self._claimed / f"{jid}.claim"
            claimed_path = self._claimed / f"{jid}.json"
            if not claim_marker.is_file() or not claimed_path.is_file():
                raise ConfigurationError(
                    f"job_id '{jid}' is not claimed; renew() requires an active claim."
                )
            owner = self._claim_worker_id(claim_marker)
            record = self._read(claimed_path)
            if (owner or record.worker_id) != worker:
                raise ConfigurationError(
                    f"job_id '{jid}' is claimed by {owner or record.worker_id!r}; "
                    f"renew() requires the claiming worker_id."
                )
            marker_token = self._claim_lease_token(claim_marker)
            live = marker_token or record.lease_token
            if (
                lease_token is not None
                and live is not None
                and exact_str(lease_token) != live
            ):
                raise ConfigurationError(
                    f"job_id '{jid}' lease_token is stale; renew() refused."
                )
            token = live or (
                exact_str(lease_token) if lease_token else uuid.uuid4().hex
            )
            claim_marker.write_text(
                json.dumps(
                    {
                        "worker_id": worker,
                        "claimed_at": time.time(),
                        "lease_token": token,
                    },
                    sort_keys=True,
                ),
                encoding="utf-8",
            )
            os.utime(claim_marker, None)

    def _reclaim_expired_claims(self) -> None:
        """Move stale claimed jobs back to pending (caller holds self._lock)."""
        for marker in list(self._claimed.glob("*.claim")):
            if self._lease_expired(marker):
                self._reclaim_stale(marker.stem)

    def complete(
        self,
        job_id: str,
        *,
        succeeded: bool,
        error: Optional[str] = None,
        worker_id: str,
        lease_token: Optional[str] = None,
    ) -> JobRecord:
        """Mark a claimed job finished; only the claiming worker may complete."""
        jid = _safe_job_id(job_id)
        worker = exact_str(worker_id)
        if not worker:
            raise ConfigurationError("worker_id must be a non-empty string.")
        with self._lock:
            claimed_path = self._claimed / f"{jid}.json"
            claim_marker = self._claimed / f"{jid}.claim"
            if not claimed_path.is_file() or not claim_marker.is_file():
                raise ConfigurationError(
                    f"job_id '{jid}' is not claimed; complete() requires an active claim."
                )
            claim_owner = self._claim_worker_id(claim_marker)
            marker_token = self._claim_lease_token(claim_marker)
            record = self._read(claimed_path)
            owner = claim_owner or record.worker_id
            if owner != worker:
                raise ConfigurationError(
                    f"job_id '{jid}' is claimed by {owner!r}; "
                    f"complete() requires the claiming worker_id."
                )
            live = marker_token or record.lease_token
            if (
                lease_token is not None
                and live is not None
                and exact_str(lease_token) != live
            ):
                raise ConfigurationError(
                    f"job_id '{jid}' lease_token is stale; complete() refused."
                )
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
            )
            done_path = self._done / f"{jid}.json"
            self._write(done_path, finished)
            claimed_path.unlink(missing_ok=True)
            claim_marker.unlink(missing_ok=True)
            # Drop any orphan pending left from a crash window.
            (self._pending / f"{jid}.json").unlink(missing_ok=True)
            return finished

    def _claim_worker_id(self, claim_marker: Path) -> Optional[str]:
        """Read the claiming worker_id from a claim marker, if present."""
        data = self._claim_marker_data(claim_marker)
        if data is None:
            return None
        if exact_isinstance(data, dict):
            owner = data.get("worker_id")
            if owner is not None:
                return exact_str(owner)
            return None
        text = exact_str(data).strip()
        return text or None

    def _claim_lease_token(self, claim_marker: Path) -> Optional[str]:
        """Read the lease_token from a claim marker, if present."""
        data = self._claim_marker_data(claim_marker)
        if not exact_isinstance(data, dict):
            return None
        token = data.get("lease_token")
        if token is None:
            return None
        return exact_str(token)

    def _claim_marker_data(self, claim_marker: Path) -> Any:
        try:
            raw = claim_marker.read_text(encoding="utf-8")
        except OSError:
            return None
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            # Legacy plain-text worker_id markers.
            return raw.strip()

    def get(self, job_id: str) -> Optional[JobRecord]:
        jid = _safe_job_id(job_id)
        # Precedence: terminal/claimed state wins over an orphan pending copy.
        for folder in (self._done, self._claimed, self._pending):
            path = folder / f"{jid}.json"
            if path.is_file():
                return self._read(path)
        return None

    def list_jobs(self, *, status: Optional[JobStatus] = None) -> Sequence[JobRecord]:
        # Deduplicate by job_id with the same precedence as get().
        by_id: dict[str, JobRecord] = {}
        for folder in (self._pending, self._claimed, self._done):
            for path in sorted(folder.glob("*.json")):
                record = self._read(path)
                prior = by_id.get(record.job_id)
                if prior is None:
                    by_id[record.job_id] = record
                    continue
                # Later folders in (pending, claimed, done) win.
                if folder is self._claimed or folder is self._done:
                    by_id[record.job_id] = record
        records = list(by_id.values())
        if status is None:
            return records
        return [record for record in records if record.status is status]

    def _lease_expired(self, claim_marker: Path) -> bool:
        # Prefer mtime (updated when the marker is written/renewed) so a slow
        # write cannot stamp claimed_at in the past relative to lease length.
        try:
            claimed_at = claim_marker.stat().st_mtime
        except OSError:
            return True
        return (time.time() - float(claimed_at)) > self._claim_lease_seconds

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
            record = self._read(claimed_path)
            if self._max_attempts > 0 and record.attempt >= self._max_attempts:
                dead = JobRecord(
                    job_id=record.job_id,
                    payload=dict(record.payload),
                    status=JobStatus.FAILED,
                    attempt=record.attempt,
                    worker_id=record.worker_id,
                    last_error=(
                        record.last_error
                        or f"max_attempts ({self._max_attempts}) exceeded"
                    ),
                    lineage=record.lineage,
                )
                self._write(done_path, dead)
                claimed_path.unlink(missing_ok=True)
                claim_marker.unlink(missing_ok=True)
                (self._pending / f"{jid}.json").unlink(missing_ok=True)
                return
            pending_path = self._pending / f"{jid}.json"
            pending = JobRecord(
                job_id=record.job_id,
                payload=dict(record.payload),
                status=JobStatus.PENDING,
                attempt=record.attempt,
                worker_id=None,
                last_error=record.last_error,
                lineage=record.lineage,
            )
            # Always prefer claimed attempt/lineage over an orphan pending
            # left from a crash window (otherwise max_attempts never trips).
            self._write(pending_path, pending)
            claimed_path.unlink(missing_ok=True)
        claim_marker.unlink(missing_ok=True)

    def _write_exclusive(self, path: Path, record: JobRecord) -> None:
        data = self._to_dict(record)
        flags = os.O_CREAT | os.O_EXCL | os.O_WRONLY
        try:
            fd = os.open(path, flags, 0o644)
        except FileExistsError as exc:
            raise ConfigurationError(
                f"job_id '{record.job_id}' already exists in the queue."
            ) from exc
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(json.dumps(data, sort_keys=True))
        except Exception:
            path.unlink(missing_ok=True)
            raise

    def _write(self, path: Path, record: JobRecord) -> None:
        data = self._to_dict(record)
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(json.dumps(data, sort_keys=True), encoding="utf-8")
        tmp.replace(path)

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
        }

    def _read(self, path: Path) -> JobRecord:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ConfigurationError(f"corrupt job file {path}: {exc}") from exc
        if not exact_isinstance(data, dict):
            raise ConfigurationError(f"corrupt job file {path}: not a mapping")
        status_raw = exact_str(data.get("status") or JobStatus.PENDING.value)
        try:
            status = JobStatus(status_raw)
        except ValueError as exc:
            raise ConfigurationError(
                f"corrupt job file {path}: unknown status {status_raw!r}"
            ) from exc
        lineage_raw = data.get("lineage") or []
        lineage = tuple(exact_str(item) for item in lineage_raw)
        payload = data.get("payload") or {}
        if not exact_isinstance(payload, dict):
            raise ConfigurationError(f"corrupt job file {path}: payload not a mapping")
        token_raw = data.get("lease_token")
        lease_token = exact_str(token_raw) if token_raw is not None else None
        return JobRecord(
            job_id=exact_str(data.get("job_id") or path.stem),
            payload=payload,
            status=status,
            attempt=int(data.get("attempt") or 0),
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
        )
