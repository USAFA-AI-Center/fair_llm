# <NOT_REVIEWED>
"""The work queue suite, its minimal partner, the shipped file queue, and what makes each row fail."""

from __future__ import annotations

import asyncio
import itertools
import os
import time
import uuid
from dataclasses import replace
from pathlib import Path
from typing import Any, Optional

import pytest

import fairlib
import fairlib.conformance.work_queues as work_queue_suite
from fairlib import WorkQueueCase, check_conformance
from fairlib.conformance import CheckStatus, ConformanceReport
from fairlib.conformance.partners import MinimalWorkQueue, minimal_lease_expiry
from fairlib.conformance.work_queues import SUITE
from fairlib.core.config import settings_overlay
from fairlib.core.errors import ConfigurationError
from fairlib.core.events import JobDeadLetterEvent, JobReclaimedEvent
from fairlib.core.persistence import strict_json_data
from fairlib.core.session_records import InputRequest
from fairlib.core.types import JobRecord, JobStatus
from fairlib.modules.orchestration import FileWorkQueue
from fairlib.modules.orchestration.limits import (
    backoff_for_attempt,
    orchestration_limits,
)

# The longest a whole suite run may take; a call under test has its own bound.
_RUN_BOUND_S = 120.0
# The bound a planted queue runs under, so one that hangs costs little.
_CALL_BOUND_S = 5.0
_ATTEMPTS = 3


def _check(case: Any) -> ConformanceReport:
    async def bounded() -> ConformanceReport:
        return await asyncio.wait_for(check_conformance(case), _RUN_BOUND_S)

    return asyncio.run(bounded())


def _case(make: Any, max_attempts: int = _ATTEMPTS) -> WorkQueueCase:
    return WorkQueueCase(
        make=lambda: make(max_attempts),
        expire=minimal_lease_expiry,
        max_attempts=max_attempts,
        timeout_seconds=_CALL_BOUND_S,
    )


def _failed_rows(report: ConformanceReport) -> set:
    return {finding.check for finding in report.failures}


def _finding(report: ConformanceReport, row: str) -> Any:
    return next(f for f in report.findings if f.check == row)


def _proved(report: ConformanceReport) -> None:
    assert report.ok, report.render()
    assert not report.not_observed, report.render()


def _caps(**values: float):
    return settings_overlay(
        {f"limits.orchestration.{name}": value for name, value in values.items()}
    )


def _file_case(root: Path, max_attempts: int) -> WorkQueueCase:
    """FileWorkQueue as an adopter checks it: a fresh folder per queue."""
    names = itertools.count()

    def make() -> FileWorkQueue:
        with _caps(max_attempts=max_attempts):
            return FileWorkQueue(root / f"queue-{next(names)}")

    def expire(queue: FileWorkQueue, job_id: str) -> None:
        # The lease starts at the claim marker's mtime, so an old mtime ends it.
        os.utime(queue._claimed / f"{job_id}.claim", (0, 0))

    return WorkQueueCase(make=make, expire=expire, max_attempts=max_attempts)


# Planted breaches, one per row.


class _SyncGet(MinimalWorkQueue):
    """get is a plain function, so a caller has nothing to await."""

    def get(self, job_id):  # type: ignore[override]
        return self._jobs.get(job_id)


class _HoldsTheLoop(MinimalWorkQueue):
    """Holds the loop once, past the budget the suite allows."""

    blocked = False

    async def list_jobs(self, *, status=None):
        if not self.blocked:
            self.blocked = True
            time.sleep(0.25)
        return await super().list_jobs(status=status)


class _NewJobAtAttemptOne(MinimalWorkQueue):
    async def enqueue(self, payload, *, job_id=None):
        return replace(await super().enqueue(payload, job_id=job_id), attempt=1)


class _EmptyQueueRaises(MinimalWorkQueue):
    async def claim(self, *, worker_id):
        if not self._jobs:
            raise ConfigurationError("nothing is queued")
        return await super().claim(worker_id=worker_id)


class _ClaimReadsThenYields(MinimalWorkQueue):
    """Reads the first pending job, yields, then claims it whatever happened meanwhile."""

    async def claim(self, *, worker_id):
        seen = [job for job in self._jobs.values() if job.status is JobStatus.PENDING]
        await asyncio.sleep(0)
        if seen:
            self._jobs[seen[0].job_id] = seen[0]
        return await super().claim(worker_id=worker_id)


class _OneTokenPerJob(MinimalWorkQueue):
    """Every claim of a job carries the same token, so a reclaimed claim is not fenced."""

    async def claim(self, *, worker_id):
        record = await super().claim(worker_id=worker_id)
        if record is None:
            return None
        record = replace(record, lease_token=record.job_id)
        self._jobs[record.job_id] = record
        return record


class _RenewTakesAnyToken(MinimalWorkQueue):
    async def renew(self, job_id, *, worker_id, lease_token):
        job = self._jobs.get(job_id)
        if job is not None and job.status is JobStatus.CLAIMED:
            return
        await super().renew(job_id, worker_id=worker_id, lease_token=lease_token)


class _ReclaimKeepsTheOldWorker(MinimalWorkQueue):
    """The claim that takes back an expired job answers the worker that lost it."""

    async def claim(self, *, worker_id):
        lost = {
            job.job_id: job.worker_id
            for job in self._jobs.values()
            if job.status is JobStatus.CLAIMED and job.lease_token in self._expired
        }
        record = await super().claim(worker_id=worker_id)
        if record is not None and record.job_id in lost:
            return replace(record, worker_id=lost[record.job_id])
        return record


class _ReleaseGivesNoReason(MinimalWorkQueue):
    async def release(self, job_id, *, worker_id, lease_token, error=None):
        record = await super().release(
            job_id, worker_id=worker_id, lease_token=lease_token, error=error
        )
        return replace(record, restart_reason=None)


class _DeadLetterAnswersPending(MinimalWorkQueue):
    """A release on the last attempt dead-letters the job but answers it pending."""

    async def release(self, job_id, *, worker_id, lease_token, error=None):
        record = await super().release(
            job_id, worker_id=worker_id, lease_token=lease_token, error=error
        )
        if record.status is JobStatus.FAILED:
            return replace(record, status=JobStatus.PENDING)
        return record


class _ForgetsTheResult(MinimalWorkQueue):
    async def complete(self, job_id, **kwargs):
        record = await super().complete(job_id, **kwargs)
        self._jobs[job_id] = replace(record, result=None)
        return record


class _FailedDropsTheResult(MinimalWorkQueue):
    async def complete(self, job_id, *, succeeded, result=None, **kwargs):
        if not succeeded:
            result = None
        return await super().complete(
            job_id, succeeded=succeeded, result=result, **kwargs
        )


class _ResultAsText(MinimalWorkQueue):
    async def complete(self, job_id, *, succeeded, result=None, **kwargs):
        if result is not None and type(result) is not str:
            result = repr(result)
        return await super().complete(
            job_id, succeeded=succeeded, result=result, **kwargs
        )


class _UnknownGetRaises(MinimalWorkQueue):
    async def get(self, job_id):
        if job_id not in self._jobs:
            raise ConfigurationError(f"no job {job_id}")
        return await super().get(job_id)


class _ListIgnoresStatus(MinimalWorkQueue):
    async def list_jobs(self, *, status=None):
        return await super().list_jobs()


class _PayloadAsText(MinimalWorkQueue):
    async def enqueue(self, payload, *, job_id=None):
        strict_json_data(dict(payload), what="payload")
        flat = {
            key: value if type(value) is str else repr(value)
            for key, value in payload.items()
        }
        return await super().enqueue(flat, job_id=job_id)


class _IgnoresTheJobId(MinimalWorkQueue):
    async def enqueue(self, payload, *, job_id=None):
        return await super().enqueue(payload)


class _TakesAnyPayload(MinimalWorkQueue):
    """Stores a payload JSON does not have as it was given."""

    async def enqueue(self, payload, *, job_id=None):
        try:
            return await super().enqueue(payload, job_id=job_id)
        except ConfigurationError:
            record = JobRecord(job_id=job_id or uuid.uuid4().hex, payload=payload)
            self._jobs[record.job_id] = record
            return record


class _ParkKeepsTheToken(MinimalWorkQueue):
    async def park(self, job_id, *, worker_id, lease_token, requests):
        record = await super().park(
            job_id, worker_id=worker_id, lease_token=lease_token, requests=requests
        )
        return replace(record, lease_token=lease_token)


class _ParkTakesAnyToken(MinimalWorkQueue):
    async def park(self, job_id, *, worker_id, lease_token, requests):
        job = self._jobs.get(job_id)
        if job is not None and job.status is JobStatus.CLAIMED:
            lease_token = job.lease_token or ""
        return await super().park(
            job_id, worker_id=worker_id, lease_token=lease_token, requests=requests
        )


class _ParkTakesNoRequests(MinimalWorkQueue):
    async def park(self, job_id, *, worker_id, lease_token, requests):
        if not requests:
            requests = [InputRequest(prompt="Anything?")]
        requests = [r for r in requests if type(r) is InputRequest]
        return await super().park(
            job_id, worker_id=worker_id, lease_token=lease_token, requests=requests
        )


class _ParkMergesTwins(MinimalWorkQueue):
    async def park(self, job_id, *, worker_id, lease_token, requests):
        if all(type(request) is InputRequest for request in requests):
            requests = list({r.request_id: r for r in requests}.values())
        return await super().park(
            job_id, worker_id=worker_id, lease_token=lease_token, requests=requests
        )


class _WaitingIsClaimable(MinimalWorkQueue):
    """With nothing pending, a claim takes a waiting job."""

    async def claim(self, *, worker_id):
        record = await super().claim(worker_id=worker_id)
        for job in list(self._jobs.values()):
            if record is None and job.status is JobStatus.WAITING:
                self._jobs[job.job_id] = replace(job, status=JobStatus.PENDING)
                record = await super().claim(worker_id=worker_id)
        return record


class _ResumeDropsTheAnswers(MinimalWorkQueue):
    """Holds the answers, but the record resume answers carries none."""

    async def resume(self, job_id, responses):
        return replace(await super().resume(job_id, responses), responses=())


class _ResumesAnyJob(MinimalWorkQueue):
    async def resume(self, job_id, responses):
        job = self._jobs.get(job_id)
        if job is not None and job.status is not JobStatus.WAITING:
            return job
        return await super().resume(job_id, responses)


class _ResumedClaimIsCharged(MinimalWorkQueue):
    async def claim(self, *, worker_id):
        record = await super().claim(worker_id=worker_id)
        if record is not None and record.resumed:
            record = replace(record, attempt=record.attempt + 1)
            self._jobs[record.job_id] = record
        return record


class _ResumedClaimAnswers(MinimalWorkQueue):
    """Changes what the first claim after a resume answers, as change says."""

    def change(self, record: JobRecord) -> JobRecord:
        return record

    async def claim(self, *, worker_id):
        record = await super().claim(worker_id=worker_id)
        if record is not None and record.resumed:
            return self.change(record)
        return record


class _FirstTryForgetsResumed(_ResumedClaimAnswers):
    """Charges nothing after a resume, but a first attempt's claim says resumed False."""

    def change(self, record: JobRecord) -> JobRecord:
        return replace(record, resumed=record.attempt > 1)


class _RetryForgetsResumed(_ResumedClaimAnswers):
    """Charges nothing after a resume, but a later attempt's claim says resumed False."""

    def change(self, record: JobRecord) -> JobRecord:
        return replace(record, resumed=record.attempt == 1)


class _ClaimDropsTheRequests(_ResumedClaimAnswers):
    def change(self, record: JobRecord) -> JobRecord:
        return replace(record, requests=())


class _ClaimDropsTheAnswers(_ResumedClaimAnswers):
    def change(self, record: JobRecord) -> JobRecord:
        return replace(record, responses=())


class _ReleaseAnswersResumed(MinimalWorkQueue):
    """Release of the claim after a resume answers resumed True."""

    async def release(self, job_id, *, worker_id, lease_token, error=None):
        was = self._jobs.get(job_id)
        record = await super().release(
            job_id, worker_id=worker_id, lease_token=lease_token, error=error
        )
        return replace(record, resumed=was is not None and was.resumed)


class _RetrySaysResumed(MinimalWorkQueue):
    """Charges a retry, but its claim says resumed True."""

    async def claim(self, *, worker_id):
        record = await super().claim(worker_id=worker_id)
        if record is not None and record.attempt > 1:
            return replace(record, resumed=True)
        return record


class _ResumedReleaseGoesFree(MinimalWorkQueue):
    """The claim after a resumed run is released charges nothing; no record says resumed."""

    def __init__(self, max_attempts: int = 0) -> None:
        super().__init__(max_attempts)
        self._free: set = set()

    async def release(self, job_id, *, worker_id, lease_token, error=None):
        was = self._jobs.get(job_id)
        record = await super().release(
            job_id, worker_id=worker_id, lease_token=lease_token, error=error
        )
        if was is not None and was.resumed and record.status is JobStatus.PENDING:
            self._free.add(job_id)
        return record

    async def claim(self, *, worker_id):
        record = await super().claim(worker_id=worker_id)
        if record is not None and record.job_id in self._free:
            self._free.discard(record.job_id)
            record = replace(record, attempt=record.attempt - 1)
            self._jobs[record.job_id] = record
        return record


class _Reclaiming(MinimalWorkQueue):
    """Changes the pending record a reclaim leaves, as change says."""

    reclaiming = False

    def change(self, was: JobRecord, record: JobRecord) -> JobRecord:
        return record

    async def claim(self, *, worker_id):
        self.reclaiming = True
        try:
            return await super().claim(worker_id=worker_id)
        finally:
            self.reclaiming = False

    def _back_to_pending(self, job: JobRecord, reason: str) -> JobRecord:
        record = super()._back_to_pending(job, reason)
        if self.reclaiming and record.status is JobStatus.PENDING:
            record = self.change(job, record)
            self._jobs[job.job_id] = record
        return record


class _ReclaimKeepsResumed(_Reclaiming):
    """A reclaim keeps resumed on the job, so the claim after it charges nothing."""

    def change(self, was: JobRecord, record: JobRecord) -> JobRecord:
        return replace(record, resumed=was.resumed)


class _ReclaimDropsTheAnswers(_Reclaiming):
    def change(self, was: JobRecord, record: JobRecord) -> JobRecord:
        return replace(record, requests=(), responses=())


class _ReleaseDropsTheAnswers(MinimalWorkQueue):
    async def release(self, job_id, *, worker_id, lease_token, error=None):
        record = await super().release(
            job_id, worker_id=worker_id, lease_token=lease_token, error=error
        )
        if record.status is JobStatus.PENDING:
            record = replace(record, requests=(), responses=())
            self._jobs[job_id] = record
        return record


class _Mutes(MinimalWorkQueue):
    """Emits nothing of kind while a claim runs."""

    kind: type = object
    claiming = False

    async def claim(self, *, worker_id):
        self.claiming = True
        try:
            return await super().claim(worker_id=worker_id)
        finally:
            self.claiming = False

    def _emit(self, event) -> None:
        if not (self.claiming and type(event) is self.kind):
            super()._emit(event)


class _ReclaimsSilently(_Mutes):
    kind = JobReclaimedEvent


class _DeadLettersAnExpiredJobSilently(_Mutes):
    kind = JobDeadLetterEvent


class _ParksSilently(MinimalWorkQueue):
    async def park(self, job_id, *, worker_id, lease_token, requests):
        events, self._events = self._events, None
        try:
            return await super().park(
                job_id, worker_id=worker_id, lease_token=lease_token, requests=requests
            )
        finally:
            self._events = events


_ONE_PER_ROW = [
    (_SyncGet, "gives_awaitables"),
    (_HoldsTheLoop, "members_cooperate"),
    (_NewJobAtAttemptOne, "enqueue_claim_complete"),
    (_EmptyQueueRaises, "empty_claim_is_none"),
    (_ClaimReadsThenYields, "claim_is_atomic"),
    (_OneTokenPerJob, "claim_has_a_lease_token"),
    (_RenewTakesAnyToken, "stale_token_refused"),
    (_ReclaimKeepsTheOldWorker, "expired_lease_is_reclaimed"),
    (_ReleaseGivesNoReason, "release_returns_to_pending"),
    (_DeadLetterAnswersPending, "attempts_dead_letter"),
    (_ForgetsTheResult, "result_stored"),
    (_FailedDropsTheResult, "failed_with_a_result_refused"),
    (_ResultAsText, "non_text_result_refused"),
    (_UnknownGetRaises, "get_unknown_is_none"),
    (_ListIgnoresStatus, "list_by_status"),
    (_PayloadAsText, "payload_round_trips"),
    (_IgnoresTheJobId, "supplied_job_id"),
    (_TakesAnyPayload, "enqueue_refuses_a_non_json_payload"),
    (_ParkKeepsTheToken, "park_takes_a_live_claim_to_waiting"),
    (_ParkTakesAnyToken, "park_stale_token_refused"),
    (_ParkTakesNoRequests, "park_refusals"),
    (_ParkMergesTwins, "park_refuses_a_repeated_request_id"),
    (_WaitingIsClaimable, "waiting_is_never_claimed_or_reclaimed"),
    (_ResumeDropsTheAnswers, "resume_returns_to_pending_with_the_answers"),
    (_ResumesAnyJob, "resume_refusals"),
    (_ResumedClaimIsCharged, "resumed_first_claim_charges_no_attempt"),
    (_RetryForgetsResumed, "resumed_claim_runs_without_backoff"),
    (_ResumedReleaseGoesFree, "a_crashed_resumed_job_is_charged"),
    (_ParksSilently, "job_events_reach_the_bus"),
]

# More breaches of a row that states several duties, one per duty.
_MORE_FOR_A_ROW = [
    (_FirstTryForgetsResumed, "resumed_first_claim_charges_no_attempt"),
    (_ClaimDropsTheRequests, "resumed_first_claim_charges_no_attempt"),
    (_ClaimDropsTheAnswers, "resumed_first_claim_charges_no_attempt"),
    (_ReleaseAnswersResumed, "resumed_first_claim_charges_no_attempt"),
    (_RetrySaysResumed, "resumed_first_claim_charges_no_attempt"),
    (_ReclaimKeepsResumed, "a_crashed_resumed_job_is_charged"),
    (_ReleaseDropsTheAnswers, "a_crashed_resumed_job_is_charged"),
    (_ReclaimDropsTheAnswers, "a_crashed_resumed_job_is_charged"),
    (_ReclaimsSilently, "job_events_reach_the_bus"),
    (_DeadLettersAnExpiredJobSilently, "job_events_reach_the_bus"),
]
_BREACHES = _ONE_PER_ROW + _MORE_FOR_A_ROW


@pytest.mark.parametrize(
    ("planted", "row"),
    _BREACHES,
    ids=[f"{planted.__name__}-{row}" for planted, row in _BREACHES],
)
def test_a_planted_breach_fails_exactly_its_row(planted, row) -> None:
    report = _check(_case(planted))
    assert _failed_rows(report) == {row}, report.render()
    assert not report.not_observed, report.render()


def test_every_row_has_a_breach_that_fails_it() -> None:
    assert [row for _, row in _ONE_PER_ROW] == [c.name for c in SUITE.checks]


# What a conforming queue reads.


def test_the_minimal_queue_conforms() -> None:
    report = _check(_case(MinimalWorkQueue))
    assert report.interface == "AbstractWorkQueue"
    assert report.subject == "MinimalWorkQueue"
    assert all(f.status is CheckStatus.PASSED for f in report.findings)
    _proved(report)


def test_a_queue_that_never_dead_letters_reads_that_row_not_applicable() -> None:
    report = _check(_case(MinimalWorkQueue, max_attempts=0))
    _proved(report)
    dead = _finding(report, "attempts_dead_letter")
    assert dead.status is CheckStatus.NOT_APPLICABLE
    assert "max_attempts 0" in dead.detail


@pytest.mark.parametrize("max_attempts", [0, _ATTEMPTS])
def test_the_file_work_queue_conforms(tmp_path: Path, max_attempts: int) -> None:
    report = _check(_file_case(tmp_path, max_attempts))
    assert report.subject == "FileWorkQueue"
    _proved(report)


def test_the_cooperate_row_names_the_gap_and_the_member() -> None:
    detail = _finding(_check(_case(MinimalWorkQueue)), "members_cooperate").detail
    assert detail.startswith("the loop's largest gap was ")
    assert " ms, during " in detail


def test_a_step_another_row_owns_reads_not_observed_naming_it() -> None:
    class _EnqueueRefuses(MinimalWorkQueue):
        async def enqueue(self, payload, *, job_id=None):
            raise ConfigurationError("this queue takes no jobs")

    report = _check(_case(_EnqueueRefuses))
    assert _failed_rows(report) == {
        "enqueue_claim_complete",
        "payload_round_trips",
        "supplied_job_id",
    }, report.render()
    blocked = _finding(report, "list_by_status")
    assert blocked.status is CheckStatus.NOT_OBSERVED
    assert "enqueue raised ConfigurationError" in blocked.detail


@pytest.mark.parametrize("base", [0.1, 0.375])
def test_the_backoff_row_is_not_observed_when_settings_leave_no_backoff(
    base: float,
) -> None:
    """Attempt 3 waits four times the base: 0.4 s and 1.5 s are both under 2 s."""
    with _caps(base_backoff_seconds=base):
        report = _check(_case(MinimalWorkQueue))
    finding = _finding(report, "resumed_claim_runs_without_backoff")
    assert finding.status is CheckStatus.NOT_OBSERVED
    assert "too short to tell" in finding.detail
    assert "needs 2 s or more" in finding.detail
    assert not report.failures, report.render()


def test_the_backoff_row_names_the_wait_it_saw() -> None:
    detail = _finding(
        _check(_case(_RetryForgetsResumed)), "resumed_claim_runs_without_backoff"
    ).detail
    assert "outside the queue's calls" in detail
    assert "half the 2 s backoff of attempt 3 or more" in detail
    assert "slept" not in detail
    assert detail.endswith("the claim after resume answered resumed False, not True")


class _SlowRunner(work_queue_suite.CheckpointWorkRunner):
    """A runner that spends its attempt-3 backoff on its own before each run."""

    async def run_one(self, *args: Any, **kwargs: Any) -> Any:
        limits = orchestration_limits()
        await asyncio.sleep(backoff_for_attempt(limits, _ATTEMPTS))
        return await super().run_one(*args, **kwargs)


class _ResumedClaimFindsNothing(MinimalWorkQueue):
    """The first claim after a resume answers no job."""

    async def claim(self, *, worker_id):
        record = await super().claim(worker_id=worker_id)
        if record is not None and record.resumed:
            return None
        return record


def test_a_slow_runner_over_a_resumed_claim_names_only_the_times(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(work_queue_suite, "CheckpointWorkRunner", _SlowRunner)
    finding = _finding(
        _check(_case(MinimalWorkQueue)), "resumed_claim_runs_without_backoff"
    )
    assert finding.status is CheckStatus.FAILED
    assert "outside the queue's calls" in finding.detail
    assert finding.detail.endswith("half the 2 s backoff of attempt 3 or more")


def test_a_slow_run_whose_claim_found_nothing_says_so(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(work_queue_suite, "CheckpointWorkRunner", _SlowRunner)
    detail = _finding(
        _check(_case(_ResumedClaimFindsNothing)), "resumed_claim_runs_without_backoff"
    ).detail
    assert detail.endswith(
        "half the 2 s backoff of attempt 3 or more; the claim after resume "
        "answered no job"
    )


class _SlowResumedClaim(MinimalWorkQueue):
    """Conforms, but its claim after a resume on a later attempt outlasts that attempt's backoff."""

    async def claim(self, *, worker_id):
        record = await super().claim(worker_id=worker_id)
        if record is not None and record.resumed and record.attempt > 1:
            limits = orchestration_limits()
            await asyncio.sleep(backoff_for_attempt(limits, record.attempt) + 0.5)
        return record


def test_a_slow_queue_does_not_read_as_a_backoff() -> None:
    _proved(_check(_case(_SlowResumedClaim)))


def test_a_case_whose_expire_raises_leaves_the_reclaim_rows_not_observed() -> None:
    def expire(queue: Any, job_id: str) -> None:
        raise ConfigurationError("no clock to move")

    report = _check(
        WorkQueueCase(
            make=MinimalWorkQueue, expire=expire, max_attempts=0, timeout_seconds=2.0
        )
    )
    assert not report.failures, report.render()
    assert {f.check for f in report.not_observed} == {
        "expired_lease_is_reclaimed",
        "waiting_is_never_claimed_or_reclaimed",
        "a_crashed_resumed_job_is_charged",
        "job_events_reach_the_bus",
    }


# The case.


@pytest.mark.parametrize("max_attempts", [1, 2, -1, True, 3.0, "3", None])
def test_a_max_attempts_the_suite_cannot_retry_under_is_refused(
    max_attempts: Optional[object],
) -> None:
    with pytest.raises(ConfigurationError, match="max_attempts.*third attempt"):
        WorkQueueCase(
            make=MinimalWorkQueue,
            expire=minimal_lease_expiry,
            max_attempts=max_attempts,  # type: ignore[arg-type]
        )


def test_an_expire_that_cannot_be_called_is_refused() -> None:
    with pytest.raises(ConfigurationError, match="expire"):
        WorkQueueCase(
            make=MinimalWorkQueue,
            expire="soon",  # type: ignore[arg-type]
            max_attempts=0,
        )


def test_the_root_exports_the_case_and_check_conformance_runs_it() -> None:
    assert fairlib.WorkQueueCase is WorkQueueCase
    assert fairlib.conformance.WorkQueueCase is WorkQueueCase
    assert "WorkQueueCase" in fairlib.__all__


def test_the_partner_expiry_ends_only_the_claim_it_names() -> None:
    async def scenario() -> list:
        queue = MinimalWorkQueue()
        first = await queue.enqueue({"n": 1})
        claimed = await queue.claim(worker_id="w")
        assert claimed is not None and claimed.job_id == first.job_id
        await minimal_lease_expiry(queue, first.job_id)
        await queue.enqueue({"n": 2}, job_id=uuid.uuid4().hex)
        again = await queue.claim(worker_id="v")
        then = await queue.claim(worker_id="u")
        return [again and again.job_id, then and then.job_id]

    taken = asyncio.run(scenario())
    assert len(set(taken)) == 2
