# <NOT_REVIEWED>
# tests/conformance/test_job_store_conformance.py
"""The job store suite: the minimal partner passes every row, and a planted breach fails its own."""

from __future__ import annotations

import asyncio
import json
import time
from dataclasses import replace
from typing import Any, Dict, FrozenSet, List, Optional, Sequence, Tuple

import pytest

import fairlib
import fairlib.conformance
from fairlib.conformance import (
    CheckStatus,
    ConformanceReport,
    JobStoreCase,
    check_conformance,
)
from fairlib.conformance.job_stores import SUITE
from fairlib.conformance.partners import MinimalJobStore
from fairlib.core.errors import ConfigurationError, DuplicateJobError, JobConflict
from fairlib.core.interfaces.orchestration import AbstractJobStore
from fairlib.core.types import JobRecord, JobStatus

_ROWS = (
    "gives_awaitables",
    "members_cooperate",
    "add_then_get_round_trips",
    "payload_round_trips",
    "add_refuses_a_held_id",
    "get_unknown_is_none",
    "list_by_status",
    "swap_writes_at_the_named_revision",
    "swap_at_a_stale_revision_refused",
    "swap_of_an_unknown_job_refused",
    "swap_is_atomic",
    "add_is_atomic",
    "readers_see_the_last_write",
    "store_judges_nothing",
    "runs_with_partners",
)


def _check(make: Any, **kwargs: Any) -> ConformanceReport:
    return asyncio.run(
        check_conformance(JobStoreCase(make=make, timeout_seconds=5, **kwargs))
    )


def _failed(report: ConformanceReport) -> FrozenSet[str]:
    return frozenset(item.check for item in report.failures)


def _not_passed(report: ConformanceReport) -> List[Tuple[str, str, str]]:
    return [
        (item.check, item.status.value, item.detail)
        for item in report.findings
        if item.status is not CheckStatus.PASSED
    ]


def _detail(report: ConformanceReport, row: str) -> str:
    return next(item.detail for item in report.findings if item.check == row)


# One breach of each row's duty, each a store that is right everywhere else.


class _SyncGet(MinimalJobStore):
    def get(self, job_id: str) -> Optional[JobRecord]:  # type: ignore[override]
        return self._jobs.get(job_id)


class _SyncListOfAll(MinimalJobStore):
    """Lists every job without an await; a list by status, which a queue reads, is async."""

    def list_jobs(  # type: ignore[override]
        self, *, status: Optional[JobStatus] = None
    ) -> Any:
        if status is None:
            return list(self._jobs.values())
        return super().list_jobs(status=status)


class _LosesAWorkersResult(MinimalJobStore):
    """Drops the result of a job a worker settles, so only a run sees it lost."""

    async def swap(self, record: JobRecord, *, revision: int) -> None:
        if record.worker_id is not None and record.status is JobStatus.SUCCEEDED:
            record = replace(record, result=None)
        await super().swap(record, revision=revision)


class _HoldsTheLoop(MinimalJobStore):
    async def list_jobs(
        self, *, status: Optional[JobStatus] = None
    ) -> Sequence[JobRecord]:
        if status is JobStatus.PENDING:
            time.sleep(0.3)
        return await super().list_jobs(status=status)


class _AddDropsTheAnswers(MinimalJobStore):
    async def add(self, record: JobRecord) -> None:
        await super().add(replace(record, requests=(), responses=()))


def _as_text(payload: Any) -> Dict[str, Any]:
    return {
        key: value if isinstance(value, str) else json.dumps(value)
        for key, value in payload.items()
    }


class _PayloadAsText(MinimalJobStore):
    async def add(self, record: JobRecord) -> None:
        await super().add(replace(record, payload=_as_text(record.payload)))

    async def swap(self, record: JobRecord, *, revision: int) -> None:
        await super().swap(
            replace(record, payload=_as_text(record.payload)), revision=revision
        )


class _AddReplacesAFinishedJob(MinimalJobStore):
    async def add(self, record: JobRecord) -> None:
        held = self._jobs.get(record.job_id)
        if held is not None and held.status is JobStatus.FAILED:
            self._jobs[record.job_id] = record
            return
        await super().add(record)


class _UnknownGetRaises(MinimalJobStore):
    async def get(self, job_id: str) -> Optional[JobRecord]:
        return self._jobs[job_id]


class _ListNeverShowsWaiting(MinimalJobStore):
    async def list_jobs(
        self, *, status: Optional[JobStatus] = None
    ) -> Sequence[JobRecord]:
        listed = await super().list_jobs(status=status)
        return [job for job in listed if job.status is not JobStatus.WAITING]


class _CountsItsOwnWrites(MinimalJobStore):
    """Fences on how often it wrote a job, not on the revision the record carries."""

    def __init__(self) -> None:
        super().__init__()
        self._writes: Dict[str, int] = {}

    async def add(self, record: JobRecord) -> None:
        await super().add(record)
        self._writes[record.job_id] = 0

    async def swap(self, record: JobRecord, *, revision: int) -> None:
        if self._writes.get(record.job_id) != revision:
            raise JobConflict(record.job_id, revision)
        self._jobs[record.job_id] = record
        self._writes[record.job_id] = revision + 1


class _ConflictNamesTheHeldRevision(MinimalJobStore):
    async def swap(self, record: JobRecord, *, revision: int) -> None:
        held = self._jobs.get(record.job_id)
        if held is not None and held.revision != revision:
            raise JobConflict(record.job_id, held.revision)
        await super().swap(record, revision=revision)


class _SwapAddsAnUnknownJob(MinimalJobStore):
    async def swap(self, record: JobRecord, *, revision: int) -> None:
        if record.job_id not in self._jobs:
            self._jobs[record.job_id] = record
            return
        await super().swap(record, revision=revision)


class _SwapReadsThenYields(MinimalJobStore):
    async def swap(self, record: JobRecord, *, revision: int) -> None:
        held = self._jobs.get(record.job_id)
        if held is None or held.revision != revision:
            raise JobConflict(record.job_id, revision)
        await asyncio.sleep(0)
        self._jobs[record.job_id] = record


class _AddReadsThenYields(MinimalJobStore):
    async def add(self, record: JobRecord) -> None:
        if record.job_id in self._jobs:
            raise DuplicateJobError("held", job_id=record.job_id)
        await asyncio.sleep(0)
        self._jobs[record.job_id] = record


class _StatusIndexMissesSwaps(MinimalJobStore):
    """Lists by status from an index written at add and never moved by a swap."""

    def __init__(self) -> None:
        super().__init__()
        self._by_status: Dict[JobStatus, List[str]] = {}

    async def add(self, record: JobRecord) -> None:
        await super().add(record)
        self._by_status.setdefault(record.status, []).append(record.job_id)

    async def list_jobs(
        self, *, status: Optional[JobStatus] = None
    ) -> Sequence[JobRecord]:
        if status is None:
            return await super().list_jobs()
        return [self._jobs[job_id] for job_id in self._by_status.get(status, [])]


class _ExpiresAStaleClaim(MinimalJobStore):
    """Writes a claim whose lease ran out as pending, judging the lease itself."""

    async def swap(self, record: JobRecord, *, revision: int) -> None:
        expires = record.lease_expires_at
        if record.status is JobStatus.CLAIMED and expires is not None:
            if expires < time.time():
                record = replace(
                    record,
                    status=JobStatus.PENDING,
                    worker_id=None,
                    lease_token=None,
                    lease_expires_at=None,
                )
        await super().swap(record, revision=revision)


class _RefusesToMoveAFinishedJob(MinimalJobStore):
    async def swap(self, record: JobRecord, *, revision: int) -> None:
        held = self._jobs.get(record.job_id)
        if held is not None and held.status in (JobStatus.SUCCEEDED, JobStatus.FAILED):
            raise ConfigurationError(f"job {record.job_id!r} is finished")
        await super().swap(record, revision=revision)


class _DuplicateAsKeyError(MinimalJobStore):
    async def add(self, record: JobRecord) -> None:
        if record.job_id in self._jobs:
            raise KeyError(record.job_id)
        await super().add(record)


_ONE_PER_ROW = [
    (_SyncListOfAll, {"gives_awaitables"}),
    (_HoldsTheLoop, {"members_cooperate"}),
    (_AddDropsTheAnswers, {"add_then_get_round_trips"}),
    (_PayloadAsText, {"payload_round_trips"}),
    (_AddReplacesAFinishedJob, {"add_refuses_a_held_id"}),
    (_UnknownGetRaises, {"get_unknown_is_none"}),
    (_ListNeverShowsWaiting, {"list_by_status"}),
    (_CountsItsOwnWrites, {"swap_writes_at_the_named_revision"}),
    (_ConflictNamesTheHeldRevision, {"swap_at_a_stale_revision_refused"}),
    (_SwapAddsAnUnknownJob, {"swap_of_an_unknown_job_refused"}),
    (_SwapReadsThenYields, {"swap_is_atomic"}),
    (_AddReadsThenYields, {"add_is_atomic"}),
    (_StatusIndexMissesSwaps, {"readers_see_the_last_write"}),
    (_ExpiresAStaleClaim, {"store_judges_nothing"}),
    (_LosesAWorkersResult, {"runs_with_partners"}),
]

# More breaches, each of a row that states several duties or of a member a run
# also calls, and the rows each fails.
_MORE = [
    (_RefusesToMoveAFinishedJob, {"store_judges_nothing"}),
    (_SyncGet, {"gives_awaitables", "runs_with_partners"}),
    (_DuplicateAsKeyError, {"add_refuses_a_held_id", "add_is_atomic"}),
]
_BREACHES = _ONE_PER_ROW + _MORE


@pytest.mark.parametrize(
    ("planted", "rows"),
    _BREACHES,
    ids=[planted.__name__ for planted, _ in _BREACHES],
)
def test_a_planted_breach_fails_its_rows_and_no_other(planted, rows) -> None:
    report = _check(planted)
    assert _failed(report) == rows, report.render()
    assert not report.not_observed, report.render()


def test_every_row_has_a_breach_that_fails_it_alone() -> None:
    rows = [next(iter(rows)) for _, rows in _ONE_PER_ROW]
    assert all(len(rows) == 1 for _, rows in _ONE_PER_ROW)
    assert tuple(rows) == tuple(check.name for check in SUITE.checks)


def test_the_suite_has_its_rows_in_order() -> None:
    report = _check(MinimalJobStore)
    assert tuple(item.check for item in report.findings) == _ROWS
    assert report.interface == "AbstractJobStore"
    assert report.subject == "MinimalJobStore"


def test_the_minimal_store_passes_every_row() -> None:
    report = _check(MinimalJobStore)
    assert _not_passed(report) == [], report.render()
    assert report.ok


def test_the_entry_names_the_case_and_the_package_exports_it() -> None:
    assert "JobStoreCase" in fairlib.conformance.__all__
    assert "JobStoreCase" in fairlib.__all__
    assert fairlib.JobStoreCase is JobStoreCase
    assert fairlib.AbstractJobStore is AbstractJobStore


def test_the_cooperate_row_names_the_gap_and_the_member() -> None:
    detail = _detail(_check(MinimalJobStore), "members_cooperate")
    assert detail.startswith("the loop's largest gap was ")
    assert " ms, during " in detail


def test_make_must_return_a_job_store() -> None:
    report = _check(lambda: object())
    assert all(item.status is CheckStatus.FAILED for item in report.findings)
    assert "an instance of object, not of AbstractJobStore" in (
        report.findings[0].detail
    )


def test_a_stale_swap_refused_naming_the_held_revision_says_what_it_named() -> None:
    detail = _detail(
        _check(_ConflictNamesTheHeldRevision), "swap_at_a_stale_revision_refused"
    )
    assert "JobConflict('suite-stale', 1)" in detail
    assert "not JobConflict('suite-stale', 0)" in detail


def test_a_race_that_writes_twice_says_how_often_it_wrote() -> None:
    detail = _detail(_check(_SwapReadsThenYields), "swap_is_atomic")
    assert "wrote 8 times" in detail


def test_a_refusal_that_is_not_typed_is_named() -> None:
    detail = _detail(_check(_DuplicateAsKeyError), "add_refuses_a_held_id")
    assert "KeyError" in detail
    assert "not a FairlibError" in detail


class _RefusesEveryAdd(MinimalJobStore):
    async def add(self, record: JobRecord) -> None:
        raise ConfigurationError("The suite's store refuses every add.")


def test_a_row_whose_step_fails_reads_not_observed_naming_the_step() -> None:
    report = _check(_RefusesEveryAdd)
    (finding,) = [f for f in report.findings if f.check == "add_then_get_round_trips"]
    assert finding.status is CheckStatus.NOT_OBSERVED
    assert finding.detail.startswith(
        "a step the row stands on failed: add of suite-full raised ConfigurationError"
    )


def test_the_case_takes_make_alone() -> None:
    with pytest.raises(TypeError):
        JobStoreCase(make=MinimalJobStore, max_attempts=3)  # type: ignore[call-arg]
