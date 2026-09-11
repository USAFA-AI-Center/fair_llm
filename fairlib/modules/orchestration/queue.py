"""Filesystem-backed durable work queue with atomic claim (single-node).

Workers claim by creating an exclusive marker under claimed/; the loser of
the race leaves the job for another worker. Stale claim markers older than
claim_lease_seconds are reclaimed. Not a networked store: replace this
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
from fairlib.core.limits import exact_isinstance, exact_str, optional_float

__all__ = ["FileWorkQueue"]

_JOB_ID_RE = re.compile(r"^[A-Za-z0-9_-]+$")
_DEFAULT_CLAIM_LEASE_SECONDS = 300.0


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
    ) -> None:
        self._root = Path(root)
        self._pending = self._root / "pending"
        self._claimed = self._root / "claimed"
        self._done = self._root / "done"
        for path in (self._pending, self._claimed, self._done):
            path.mkdir(parents=True, exist_ok=True)
        if claim_lease_seconds <= 0:
            raise ConfigurationError("claim_lease_seconds must be > 0.")
        self._claim_lease_seconds = float(claim_lease_seconds)
        self._lock = threading.Lock()

    def enqueue(
        self, payload: Mapping[str, Any], *, job_id: Optional[str] = None
    ) -> JobRecord:
        if not exact_isinstance(payload, dict) and not hasattr(payload, "items"):
            raise ConfigurationError("enqueue payload must be a mapping.")
        jid = _safe_job_id(job_id) if job_id else uuid.uuid4().hex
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
                        payload = json.dumps(
                            {"worker_id": worker, "claimed_at": time.time()},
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
            record = self._read(claimed_path)
            owner = claim_owner or record.worker_id
            if owner != worker:
                raise ConfigurationError(
                    f"job_id '{jid}' is claimed by {owner!r}; "
                    f"complete() requires the claiming worker_id."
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
            )
            done_path = self._done / f"{jid}.json"
            self._write(done_path, finished)
            claimed_path.unlink(missing_ok=True)
            claim_marker.unlink(missing_ok=True)
            return finished

    def _claim_worker_id(self, claim_marker: Path) -> Optional[str]:
        """Read the claiming worker_id from a claim marker, if present."""
        try:
            raw = claim_marker.read_text(encoding="utf-8")
        except OSError:
            return None
        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            # Legacy plain-text worker_id markers.
            text = raw.strip()
            return text or None
        if exact_isinstance(data, dict):
            owner = data.get("worker_id")
            if owner is not None:
                return exact_str(owner)
        return None

    def get(self, job_id: str) -> Optional[JobRecord]:
        jid = _safe_job_id(job_id)
        for folder in (self._pending, self._claimed, self._done):
            path = folder / f"{jid}.json"
            if path.is_file():
                return self._read(path)
        return None

    def list_jobs(self, *, status: Optional[JobStatus] = None) -> Sequence[JobRecord]:
        records = []
        for folder in (self._pending, self._claimed, self._done):
            for path in sorted(folder.glob("*.json")):
                record = self._read(path)
                if status is None or record.status is status:
                    records.append(record)
        return records

    def _lease_expired(self, claim_marker: Path) -> bool:
        try:
            raw = claim_marker.read_text(encoding="utf-8")
        except OSError:
            return True
        claimed_at: Optional[float] = None
        try:
            data = json.loads(raw)
            if exact_isinstance(data, dict):
                claimed_at = optional_float(data.get("claimed_at"))
        except json.JSONDecodeError:
            # Legacy plain-text worker_id markers: use mtime as claim time.
            try:
                claimed_at = claim_marker.stat().st_mtime
            except OSError:
                return True
        if claimed_at is None:
            try:
                claimed_at = claim_marker.stat().st_mtime
            except OSError:
                return True
        return (time.time() - float(claimed_at)) >= self._claim_lease_seconds

    def _reclaim_stale(self, job_id: str) -> None:
        """Drop a stale claim so the pending job can be taken again."""
        jid = _safe_job_id(job_id)
        claimed_path = self._claimed / f"{jid}.json"
        claim_marker = self._claimed / f"{jid}.claim"
        if claimed_path.is_file():
            record = self._read(claimed_path)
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
            if not pending_path.is_file():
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
        )
