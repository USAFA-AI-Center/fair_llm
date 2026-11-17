# tests/modules/orchestration/test_queue_park_resume.py
"""Parking a claimed job to wait on a person's answers, and resuming it."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Optional

import pytest

import fairlib
from fairlib.conformance.partners import MinimalSessionStore
from fairlib.core.authorization import Ask
from fairlib.core.config import settings_overlay
from fairlib.core.errors import ConfigurationError, LeaseLostError, PauseRefused
from fairlib.core.event_bus import AgentEventBus
from fairlib.core.events import (
    JobClaimedEvent,
    JobDeadLetterEvent,
    JobParkedEvent,
    JobQuarantinedEvent,
    JobReclaimedEvent,
    JobResumedEvent,
    ToolCallPostEvent,
)
from fairlib.core.file_session_store import FileSessionStore
from fairlib.core.interfaces.agent import AbstractAgent
from fairlib.core.message import FinalAnswer, Message
from fairlib.core.security_manager import SecurityManager
from fairlib.core.session_log import SessionLog
from fairlib.core.session_records import (
    Answered,
    Commit,
    InputRequest,
    InputResponse,
    ResumeInput,
)
from fairlib.core.types import JobRecord, JobStatus
from fairlib.core.work_queue import WorkQueue
from fairlib.modules.agent.simple_agent import SimpleAgent
from fairlib.modules.orchestration import FileJobStore, JobRunner
from fairlib.modules.security.local_workspace import LocalWorkspace
from tests.conftest import CLOCK_START, Clock
from tests.core.recorded_run import _Policy, build
from tests.modules.agent.test_pause_proofs import _turn
from tests.modules.planning.scripted_model import reply_model

# A backoff no other sleep in a run uses, so a recorded sleep of this length
# is the runner's restart backoff and nothing else.
_BACKOFF = 47.0
_LEASE = 30.0

_ASK = InputRequest(
    prompt="Deploy the build to production?",
    tool_name="deploy",
    tool_input={"target": "prod"},
)
_ASK_TOO = InputRequest(prompt="Which region?", origin="authorizer")


def _caps(**values: float):
    """Set limits.orchestration fields for a block."""
    return settings_overlay(
        {f"limits.orchestration.{name}": value for name, value in values.items()}
    )


def _yes(request: InputRequest) -> InputResponse:
    return InputResponse(request.request_id, allowed=True)


class _Answers(AbstractAgent):
    """An agent with a log that answers at once, or raises the crash it is given.

    It writes through append, as a log the runner opens on a store is written,
    and reads the goal as a plain run does unless resume=True continues a
    last user turn with no final answer.
    """

    def __init__(self, *, crash: Optional[Exception] = None) -> None:
        self.session_log = SessionLog()
        self.crash = crash
        self.calls = 0

    async def arun(self, user_input: object, *, resume: bool = False) -> str:
        self.calls += 1
        goal = "Deploy the build" if isinstance(user_input, ResumeInput) else user_input
        if self.crash is not None:
            raise self.crash
        log = self.session_log
        assert log is not None
        if not (resume and log.last_request is not None and not log.turn.answered):
            assert isinstance(goal, str)
            await log.append([Commit("user", Message.user(goal))])
        await log.append([Commit("step", FinalAnswer("done"))])
        return "done"


def _file_queue(root: Path, events: Optional[AgentEventBus] = None) -> WorkQueue:
    """A WorkQueue over a FileJobStore at root, both reporting to events."""
    queue = WorkQueue(FileJobStore(root, events=events))
    queue.bind_event_bus(events)
    return queue


def _bus_with(*kinds) -> tuple[AgentEventBus, list]:
    bus = AgentEventBus()
    heard: list = []
    for kind in kinds:
        bus.subscribe(kind, heard.append)
    return bus, heard


async def _claimed(queue: WorkQueue, job_id: str, worker: str = "w1") -> JobRecord:
    await queue.enqueue({"goal": "Deploy the build"}, job_id=job_id)
    job = await queue.claim(worker_id=worker)
    assert job is not None and job.job_id == job_id
    return job


async def _parked(
    queue: WorkQueue, job_id: str, requests=(_ASK,), worker: str = "w1"
) -> JobRecord:
    job = await _claimed(queue, job_id, worker)
    return await queue.park(
        job_id, worker_id=worker, lease_token=job.lease_token or "", requests=requests
    )


# The contract and the values it names.


def test_a_job_waits_in_its_own_status():
    assert JobStatus("waiting") is JobStatus.WAITING


def test_a_new_record_holds_no_requests_no_responses_and_is_not_resumed():
    record = JobRecord(job_id="j", payload={})
    assert record.requests == ()
    assert record.responses == ()
    assert record.resumed is False


def test_the_park_and_resume_events_carry_counts_not_text():
    parked = JobParkedEvent(job_id="j", worker_id="w", attempt=1, request_count=2)
    resumed = JobResumedEvent(job_id="j", attempt=1, response_count=1)
    assert (parked.job_id, parked.worker_id, parked.attempt, parked.request_count) == (
        "j",
        "w",
        1,
        2,
    )
    assert (resumed.job_id, resumed.attempt, resumed.response_count) == ("j", 1, 1)
    assert fairlib.JobParkedEvent is JobParkedEvent
    assert fairlib.JobResumedEvent is JobResumedEvent


# Park.


@pytest.mark.asyncio
async def test_park_takes_the_live_claim_to_waiting_and_ends_its_lease(tmp_path: Path):
    bus, heard = _bus_with(JobParkedEvent)
    queue = _file_queue(tmp_path / "q", events=bus)
    job = await _claimed(queue, "deploy")
    waiting = await queue.park(
        "deploy",
        worker_id="w1",
        lease_token=job.lease_token or "",
        requests=[_ASK, _ASK_TOO],
    )
    assert waiting.status is JobStatus.WAITING
    assert waiting.requests == (_ASK, _ASK_TOO)
    assert waiting.responses == ()
    assert waiting.resumed is False
    assert waiting.lease_token is None
    assert waiting.attempt == job.attempt
    assert heard == [
        JobParkedEvent(job_id="deploy", worker_id="w1", attempt=1, request_count=2)
    ]
    assert await queue.get("deploy") == waiting
    assert await queue.list_jobs(status=JobStatus.WAITING) == [waiting]
    assert await queue.list_jobs(status=JobStatus.CLAIMED) == []


@pytest.mark.asyncio
async def test_a_waiting_job_is_never_claimed_nor_reclaimed(
    tmp_path: Path, clock: Clock
):
    bus, heard = _bus_with(JobReclaimedEvent, JobClaimedEvent)
    with _caps(claim_lease_seconds=_LEASE, max_attempts=1):
        queue = _file_queue(tmp_path / "q", events=bus)
    await _parked(queue, "deploy")
    heard.clear()
    clock.now = CLOCK_START + _LEASE + 1
    assert await queue.claim(worker_id="w2") is None
    got = await queue.get("deploy")
    assert got is not None and got.status is JobStatus.WAITING
    assert heard == []


@pytest.mark.asyncio
@pytest.mark.parametrize("member", ["renew", "complete", "release", "park"])
async def test_the_old_token_is_refused_after_a_park(tmp_path: Path, member: str):
    queue = _file_queue(tmp_path / "q")
    job = await _claimed(queue, "deploy")
    token = job.lease_token or ""
    waiting = await queue.park(
        "deploy", worker_id="w1", lease_token=token, requests=[_ASK]
    )
    extra: dict = {}
    if member == "complete":
        extra = {"succeeded": True}
    if member == "park":
        extra = {"requests": [_ASK]}
    with pytest.raises(LeaseLostError):
        await getattr(queue, member)(
            "deploy", worker_id="w1", lease_token=token, **extra
        )
    assert await queue.get("deploy") == waiting


@pytest.mark.asyncio
@pytest.mark.parametrize("worker, token", [("w1", "stale"), ("w2", None)])
async def test_park_refuses_a_claim_this_worker_does_not_hold(
    tmp_path: Path, worker: str, token: Optional[str]
):
    queue = _file_queue(tmp_path / "q")
    job = await _claimed(queue, "deploy")
    with pytest.raises(LeaseLostError):
        await queue.park(
            "deploy",
            worker_id=worker,
            lease_token=token or (job.lease_token or ""),
            requests=[_ASK],
        )
    assert await queue.get("deploy") == job
    await queue.renew("deploy", worker_id="w1", lease_token=job.lease_token or "")


@pytest.mark.asyncio
async def test_park_of_an_unknown_job_is_a_lost_lease(tmp_path: Path):
    queue = _file_queue(tmp_path / "q")
    with pytest.raises(LeaseLostError):
        await queue.park("nobody", worker_id="w1", lease_token="t", requests=[_ASK])


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "requests, error",
    [
        *(
            (bad, None)
            for bad in ([], (), [_ASK, "Deploy?"], [_yes(_ASK)], "Deploy?", None)
        ),
        ([_ASK], 5),
    ],
    ids=[
        "empty-list",
        "empty-tuple",
        "a-str-item",
        "a-response",
        "a-str",
        "none",
        "an-error-not-text",
    ],
)
async def test_park_refuses_requests_that_are_not_input_requests_or_error_text(
    tmp_path: Path, requests, error
):
    bus, heard = _bus_with(JobParkedEvent)
    queue = _file_queue(tmp_path / "q", events=bus)
    job = await _claimed(queue, "deploy")
    with pytest.raises(ConfigurationError):
        await queue.park(
            "deploy",
            worker_id="w1",
            lease_token=job.lease_token or "",
            requests=requests,
            error=error,
        )
    assert await queue.get("deploy") == job
    assert heard == []
    await queue.renew("deploy", worker_id="w1", lease_token=job.lease_token or "")


@pytest.mark.asyncio
async def test_park_refuses_two_requests_that_share_a_request_id(tmp_path: Path):
    """One answer would match both, so the claim stays live and nothing is parked."""
    bus, heard = _bus_with(JobParkedEvent)
    queue = _file_queue(tmp_path / "q", events=bus)
    job = await _claimed(queue, "deploy")
    twin = InputRequest(prompt="Deploy again?", request_id=_ASK.request_id)
    with pytest.raises(ConfigurationError, match="request_id"):
        await queue.park(
            "deploy",
            worker_id="w1",
            lease_token=job.lease_token or "",
            requests=[_ASK, _ASK_TOO, twin],
        )
    assert await queue.get("deploy") == job
    assert heard == []
    await queue.renew("deploy", worker_id="w1", lease_token=job.lease_token or "")


# Resume.


@pytest.mark.asyncio
async def test_resume_returns_the_job_to_pending_with_its_answers(tmp_path: Path):
    bus, heard = _bus_with(JobResumedEvent)
    queue = _file_queue(tmp_path / "q", events=bus)
    waiting = await _parked(queue, "deploy", requests=[_ASK, _ASK_TOO])
    answers = [InputResponse(_ASK.request_id, allowed=False), _yes(_ASK_TOO)]
    pending = await queue.resume("deploy", answers)
    assert pending.status is JobStatus.PENDING
    assert pending.responses == tuple(answers)
    assert pending.requests == waiting.requests
    assert pending.resumed is True
    assert pending.attempt == waiting.attempt
    assert pending.restart_reason is None
    assert pending.lease_token is None
    assert heard == [JobResumedEvent(job_id="deploy", attempt=1, response_count=2)]
    assert await queue.get("deploy") == pending


@pytest.mark.asyncio
async def test_resume_takes_a_partial_set_of_answers(tmp_path: Path):
    queue = _file_queue(tmp_path / "q")
    await _parked(queue, "deploy", requests=[_ASK, _ASK_TOO])
    pending = await queue.resume("deploy", (_yes(_ASK_TOO),))
    assert pending.responses == (_yes(_ASK_TOO),)


@pytest.mark.asyncio
async def test_the_first_claim_after_a_resume_charges_no_attempt_and_says_so(
    tmp_path: Path,
):
    bus, heard = _bus_with(JobClaimedEvent)
    queue = _file_queue(tmp_path / "q", events=bus)
    await _parked(queue, "deploy")
    await queue.resume("deploy", [_yes(_ASK)])
    heard.clear()
    claimed = await queue.claim(worker_id="w2")
    assert claimed is not None
    assert claimed.attempt == 1
    assert claimed.resumed is True
    assert claimed.responses == (_yes(_ASK),)
    assert claimed.requests == (_ASK,)
    assert claimed.lineage == ("w1", "w2")
    assert heard == [JobClaimedEvent(job_id="deploy", worker_id="w2", attempt=1)]


@pytest.mark.asyncio
async def test_a_claim_after_a_release_of_a_resumed_job_charges_and_keeps_the_answers(
    tmp_path: Path,
):
    queue = _file_queue(tmp_path / "q")
    await _parked(queue, "deploy")
    await queue.resume("deploy", [_yes(_ASK)])
    first = await queue.claim(worker_id="w2")
    assert first is not None and first.resumed is True
    pending = await queue.release(
        "deploy", worker_id="w2", lease_token=first.lease_token or "", error="crash"
    )
    assert pending.resumed is False
    assert pending.responses == (_yes(_ASK),)
    again = await queue.claim(worker_id="w3")
    assert again is not None
    assert again.attempt == 2
    assert again.resumed is False
    assert again.responses == (_yes(_ASK),)


@pytest.mark.asyncio
async def test_a_reclaim_of_a_resumed_job_charges_its_next_claim(
    tmp_path: Path, clock: Clock
):
    with _caps(claim_lease_seconds=_LEASE, max_attempts=0):
        queue = _file_queue(tmp_path / "q")
    await _parked(queue, "deploy")
    await queue.resume("deploy", [_yes(_ASK)])
    first = await queue.claim(worker_id="w2")
    assert first is not None and first.attempt == 1
    clock.now = CLOCK_START + _LEASE
    assert await queue.claim(worker_id="w3") is None
    clock.now = CLOCK_START + _LEASE + 1
    again = await queue.claim(worker_id="w3")
    assert again is not None
    assert again.attempt == 2
    assert again.resumed is False


@pytest.mark.asyncio
async def test_a_resumed_job_that_keeps_crashing_is_dead_lettered_at_max_attempts(
    tmp_path: Path,
):
    bus, dead = _bus_with(JobDeadLetterEvent)
    with _caps(max_attempts=2, base_backoff_seconds=0, max_backoff_seconds=0):
        queue = _file_queue(tmp_path / "q", events=bus)
    await _parked(queue, "deploy")
    await queue.resume("deploy", [_yes(_ASK)])
    attempts = []
    while True:
        job = await queue.claim(worker_id="w2")
        if job is None:
            break
        attempts.append(job.attempt)
        await queue.release(
            "deploy", worker_id="w2", lease_token=job.lease_token or "", error="crash"
        )
        assert len(attempts) < 5
    assert attempts == [1, 2]
    got = await queue.get("deploy")
    assert got is not None and got.status is JobStatus.FAILED
    assert got.requests == () and got.responses == ()
    assert [event.attempt for event in dead] == [2]


@pytest.mark.asyncio
async def test_parking_again_drops_the_old_answers_and_finishing_drops_both(
    tmp_path: Path,
):
    queue = _file_queue(tmp_path / "q")
    await _parked(queue, "deploy")
    await queue.resume("deploy", [_yes(_ASK)])
    job = await queue.claim(worker_id="w2")
    assert job is not None
    again = await queue.park(
        "deploy", worker_id="w2", lease_token=job.lease_token or "", requests=[_ASK_TOO]
    )
    assert again.requests == (_ASK_TOO,)
    assert again.responses == ()
    await queue.resume("deploy", [_yes(_ASK_TOO)])
    job = await queue.claim(worker_id="w3")
    assert job is not None
    finished = await queue.complete(
        "deploy",
        succeeded=True,
        worker_id="w3",
        lease_token=job.lease_token or "",
        result="deployed",
    )
    assert finished.requests == () and finished.responses == ()
    assert finished.resumed is False


@pytest.mark.asyncio
async def test_resume_refuses_an_unknown_job(tmp_path: Path):
    queue = _file_queue(tmp_path / "q")
    with pytest.raises(ConfigurationError):
        await queue.resume("nobody", [_yes(_ASK)])


@pytest.mark.asyncio
async def test_resume_refuses_a_job_that_is_not_waiting(tmp_path: Path):
    queue = _file_queue(tmp_path / "q")
    claimed = await _claimed(queue, "claimed")
    await _parked(queue, "resumed")
    resumed = await queue.resume("resumed", [_yes(_ASK)])
    await queue.enqueue({"goal": "a"}, job_id="pending")
    for job_id in ("pending", "claimed", "resumed"):
        with pytest.raises(ConfigurationError):
            await queue.resume(job_id, [_yes(_ASK)])
    assert await queue.get("claimed") == claimed
    assert await queue.get("resumed") == resumed


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "responses",
    [
        [],
        [_yes(_ASK), "yes"],
        [_ASK],
        [InputResponse("not-asked", allowed=True)],
        [_yes(_ASK), InputResponse("not-asked", allowed=True)],
        "yes",
        None,
    ],
    ids=[
        "empty",
        "a-str-item",
        "a-request",
        "an-unknown-request-id",
        "one-known-one-unknown",
        "a-str",
        "none",
    ],
)
async def test_resume_refuses_bad_answers_and_leaves_the_job_waiting(
    tmp_path: Path, responses
):
    bus, heard = _bus_with(JobResumedEvent)
    queue = _file_queue(tmp_path / "q", events=bus)
    waiting = await _parked(queue, "deploy")
    with pytest.raises(ConfigurationError):
        await queue.resume("deploy", responses)
    assert await queue.get("deploy") == waiting
    assert heard == []


# What FileJobStore keeps on disk.


@pytest.mark.asyncio
async def test_a_parked_and_a_resumed_record_survive_a_new_queue(tmp_path: Path):
    root = tmp_path / "q"
    queue = _file_queue(root)
    waiting = await _parked(queue, "parked", requests=[_ASK, _ASK_TOO])
    await _parked(queue, "resumed", requests=[_ASK])
    answer = InputResponse(
        _ASK.request_id, allowed=True, arguments={"target": "staging"}, answer="ok"
    )
    pending = await queue.resume("resumed", [answer])

    reopened = _file_queue(root)
    assert await reopened.get("parked") == waiting
    assert await reopened.get("resumed") == pending
    assert await reopened.list_jobs(status=JobStatus.WAITING) == [waiting]
    claimed = await reopened.claim(worker_id="w2")
    assert claimed is not None and claimed.job_id == "resumed"
    assert claimed.attempt == 1 and claimed.resumed is True
    assert claimed.responses == (answer,)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "text",
    [
        "not json",
        json.dumps(
            {
                "job_id": "bad",
                "payload": {},
                "status": "waiting",
                "requests": [{"prompt": 5}],
            }
        ),
        json.dumps(
            {"job_id": "bad", "payload": {}, "status": "waiting", "requests": "x"}
        ),
        json.dumps(
            {
                "job_id": "bad",
                "payload": {},
                "status": "waiting",
                "responses": [{"request_id": "r"}],
            }
        ),
        json.dumps(
            {"job_id": "bad", "payload": {}, "status": "waiting", "resumed": "yes"}
        ),
    ],
    ids=[
        "not-json",
        "bad-request",
        "requests-not-a-list",
        "bad-response",
        "resumed-not-a-bool",
    ],
)
async def test_a_corrupt_waiting_record_is_quarantined(tmp_path: Path, text: str):
    bus, heard = _bus_with(JobQuarantinedEvent)
    root = tmp_path / "q"
    queue = _file_queue(root, events=bus)
    waiting = await _parked(queue, "deploy")
    (root / "jobs" / "bad.json").write_text(text, encoding="utf-8")
    assert await queue.list_jobs() == [waiting]
    assert [event.job_id for event in heard] == ["bad"]
    assert not (root / "jobs" / "bad.json").exists()
    assert await queue.get("bad") is None


@pytest.mark.asyncio
async def test_a_job_id_parked_is_not_enqueued_again(tmp_path: Path):
    queue = _file_queue(tmp_path / "q")
    await _parked(queue, "deploy")
    with pytest.raises(fairlib.DuplicateJobError):
        await queue.enqueue({"goal": "again"}, job_id="deploy")


# The runner.


def _record_backoff_sleeps(monkeypatch: pytest.MonkeyPatch) -> list:
    """Record each sleep of the backoff's length and return from it at once."""
    slept: list = []
    real_sleep = asyncio.sleep

    async def sleep(delay, result=None):
        if delay == _BACKOFF:
            slept.append(delay)
            return result
        return await real_sleep(delay, result)

    monkeypatch.setattr(asyncio, "sleep", sleep)
    return slept


def _backoff_caps():
    return _caps(
        claim_lease_seconds=30,
        max_attempts=0,
        base_backoff_seconds=_BACKOFF,
        max_backoff_seconds=_BACKOFF,
    )


async def _resumed_on_a_later_attempt(queue: WorkQueue) -> None:
    """Leave a job resumed after it was parked on its second attempt."""
    first = await _claimed(queue, "deploy")
    await queue.release(
        "deploy", worker_id="w1", lease_token=first.lease_token or "", error="crash"
    )
    second = await queue.claim(worker_id="w1")
    assert second is not None and second.attempt == 2
    await queue.park(
        "deploy", worker_id="w1", lease_token=second.lease_token or "", requests=[_ASK]
    )
    await queue.resume("deploy", [_yes(_ASK)])


@pytest.mark.asyncio
async def test_the_runner_sleeps_no_backoff_before_a_resumed_job(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    with _backoff_caps():
        queue = _file_queue(tmp_path / "q")
        runner = JobRunner(
            queue, worker_id="w2", sessions=FileSessionStore(tmp_path / "sessions")
        )
    await _resumed_on_a_later_attempt(queue)
    slept = _record_backoff_sleeps(monkeypatch)
    finished = await asyncio.wait_for(runner.run_one(_Answers()), 10)
    assert finished is not None and finished.status is JobStatus.SUCCEEDED
    assert finished.attempt == 2
    assert slept == []


@pytest.mark.asyncio
async def test_the_runner_sleeps_the_backoff_again_once_a_resumed_job_crashed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    with _backoff_caps():
        queue = _file_queue(tmp_path / "q")
        runner = JobRunner(
            queue, worker_id="w2", sessions=FileSessionStore(tmp_path / "sessions")
        )
    await _resumed_on_a_later_attempt(queue)
    slept = _record_backoff_sleeps(monkeypatch)
    crashed = await asyncio.wait_for(
        runner.run_one(_Answers(crash=RuntimeError("worker crashed"))), 10
    )
    assert crashed is not None and crashed.status is JobStatus.PENDING
    assert slept == []
    finished = await asyncio.wait_for(runner.run_one(_Answers()), 10)
    assert finished is not None and finished.status is JobStatus.SUCCEEDED
    assert finished.attempt == 3
    assert slept == [_BACKOFF]


@pytest.mark.asyncio
async def test_a_plain_claim_refused_as_a_pause_fails_the_job(tmp_path: Path):
    queue = _file_queue(tmp_path)
    await queue.enqueue({"goal": "Deploy the build"}, job_id="deploy")
    runner = JobRunner(queue, worker_id="w1", sessions=MinimalSessionStore())
    failed = await asyncio.wait_for(
        runner.run_one(_Answers(crash=PauseRefused("nothing waits"))), 10
    )
    assert failed is not None and failed.status is JobStatus.FAILED


class _CrashesAfterAnswered(MinimalSessionStore):
    """A store whose next append after the one holding Answered raises, as a worker dying there."""

    armed = False

    async def append(self, session_id, records, *, expected_position):
        crash, self.armed = self.armed, any(type(r) is Answered for r in records)
        if crash:
            raise RuntimeError("the worker died")
        await super().append(session_id, records, expected_position=expected_position)


def _asking(*replies: str) -> tuple[SimpleAgent, list]:
    """A real agent asked about every call, with no channel, and its post events."""
    asks = _Policy("asks", [], lambda request: Ask("May echo run?"))
    agent = build(
        reply_model(*replies),
        security_manager=SecurityManager(LocalWorkspace(), authorizers=[asks]),
        max_actions_per_turn=2,
    )
    posts: list = []
    agent.events.subscribe(ToolCallPostEvent, posts.append)
    return agent, posts


async def _runs(
    queue: WorkQueue, sessions: MinimalSessionStore, *replies: str
) -> tuple:
    """Run one queued job; return an answering rerun, its posts and the record."""
    runner = JobRunner(queue, worker_id="w1", sessions=sessions)
    agent, posts = _asking(*replies)
    await queue.enqueue({"goal": "Echo one"}, job_id="echo")
    parked = await asyncio.wait_for(runner.run_one(agent), 10)

    async def again(*responses: InputResponse) -> JobRecord:
        if responses:
            await queue.resume("echo", responses)
        record = await asyncio.wait_for(runner.run_one(agent), 10)
        assert record is not None
        return record

    return again, posts, parked


# The planner reads two calls a turn, so every reply is a batch.
_DONE = _turn(("final_answer", {"text": "done"}))
_ONE = (_turn(("echo", {"input": "one"})), _DONE)


@pytest.mark.asyncio
@pytest.mark.parametrize("allowed, ran", [(True, 1), (False, 0)])
async def test_a_job_waiting_on_a_person_parks_and_its_resume_finishes_it(
    tmp_path: Path, allowed: bool, ran: int
):
    bus, heard = _bus_with(JobParkedEvent)
    sessions = MinimalSessionStore()
    again, posts, parked = await _runs(_file_queue(tmp_path, bus), sessions, *_ONE)
    assert parked.status is JobStatus.WAITING and parked.attempt == 1
    assert parked.requests == (await SessionLog.open(sessions, "echo")).pending
    assert [event.request_count for event in heard] == [1]
    (asked,) = parked.requests
    finished = await again(InputResponse(asked.request_id, allowed=allowed))
    assert (finished.status, finished.result, finished.attempt) == (
        JobStatus.SUCCEEDED,
        "done",
        1,
    )
    assert sum(post.succeeded for post in posts) == ran


@pytest.mark.asyncio
async def test_a_partial_answer_parks_the_job_again_on_what_remains(tmp_path: Path):
    both = _turn(("echo", {"input": "one"}), ("echo", {"input": "two"}))
    again, posts, parked = await _runs(
        _file_queue(tmp_path), MinimalSessionStore(), both, _DONE
    )
    first, second = parked.requests
    waiting = await again(_yes(first))
    assert (waiting.status, waiting.requests) == (JobStatus.WAITING, (second,))
    finished = await again(_yes(second))
    assert (finished.status, finished.attempt) == (JobStatus.SUCCEEDED, 1)
    assert sum(post.succeeded for post in posts) == 2


@pytest.mark.asyncio
async def test_a_refused_answer_parks_the_job_again_saying_why(tmp_path: Path):
    sessions = MinimalSessionStore()
    again, _, parked = await _runs(_file_queue(tmp_path), sessions, *_ONE)
    written = await sessions.read("echo")
    (asked,) = parked.requests
    waiting = await again(InputResponse(asked.request_id, True, {"input": 5}))
    assert (waiting.status, waiting.requests, waiting.responses, waiting.attempt) == (
        JobStatus.WAITING,
        parked.requests,
        (),
        1,
    )
    assert "PauseRefused" in (waiting.last_error or "")
    assert await sessions.read("echo") == written
    finished = await again(_yes(asked))
    assert finished.status is JobStatus.SUCCEEDED


@pytest.mark.asyncio
async def test_a_crash_after_the_answer_runs_the_call_again_under_its_id(
    tmp_path: Path,
):
    sessions = _CrashesAfterAnswered()
    with _caps(base_backoff_seconds=0):
        queue = _file_queue(tmp_path)
    again, posts, parked = await _runs(queue, sessions, *_ONE)
    crashed = await again(_yes(parked.requests[0]))
    assert crashed.status is JobStatus.PENDING
    finished = await again()
    assert (finished.status, finished.attempt) == (JobStatus.SUCCEEDED, 2)
    assert sum(post.succeeded for post in posts) == 2
    assert len({post.call_id for post in posts}) == 1
    records = await sessions.read("echo")
    assert sum(type(record) is Answered for record in records) == 1
