# <REVIEWED_APPROVED>
# fairlib/core/interfaces/orchestration.py
"""The contract of the durable storage a work queue keeps its job records in."""

from __future__ import annotations

import abc
from typing import Optional, Sequence

from fairlib.core.types import JobRecord, JobStatus


class AbstractJobStore(abc.ABC):
    """Durable storage of job records, shared by every worker of one queue.

    An implementer holds each JobRecord under its job_id exactly as given,
    every field reading back equal, and judges nothing: it never reads a
    record's status, attempt, lease or the time, and never changes a field.
    WorkQueue drives a store and owns the queue's lifecycle, its attempt
    ceiling, its backoff and its events. The one hard duty is swap: it is
    atomic across every process that shares the store, so of any number of
    swaps naming one job at one revision exactly one writes. A read sees the
    last write. Every member is a coroutine; a call that blocks runs its work
    off the loop. A refusal is a FairlibError.
    """

    @abc.abstractmethod
    async def add(self, record: JobRecord) -> None:
        """Hold record under its job_id.

        When a record is held under that job_id already, in any status, raise
        DuplicateJobError and write nothing.
        """

    @abc.abstractmethod
    async def get(self, job_id: str) -> Optional[JobRecord]:
        """Return the record held under job_id as last written, or None when none is."""

    @abc.abstractmethod
    async def list_jobs(
        self, *, status: Optional[JobStatus] = None
    ) -> Sequence[JobRecord]:
        """Return the held records, only those whose status is status when it is given."""

    @abc.abstractmethod
    async def swap(self, record: JobRecord, *, revision: int) -> None:
        """Write record in place of the one held under record.job_id at revision.

        When the held record's revision is not revision, or no record is held
        under that job_id, raise JobConflict(record.job_id, revision) and
        write nothing.
        """
