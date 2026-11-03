# <NOT_REVIEWED>
"""The work queue conformance suite.

Each check gets a fresh, empty queue and holds it to what AbstractWorkQueue
states. The case's expire stands in for time, so a lease runs out with no
wait. CheckpointWorkRunner is the concrete owner that drives a queue, so the
rows about what a run sees use it as the harness, with an agent and a session
store of the suite's own. A step a row stands on that is another row's duty,
such as the enqueue before a claim, reads not observed when it fails, naming
the step, so a broken member fails its own row alone.
"""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass
from typing import (
    Any,
    Awaitable,
    Callable,
    Dict,
    Iterable,
    List,
    Mapping,
    Optional,
    Sequence,
    Set,
    Tuple,
    TypeVar,
    cast,
)

from fairlib.conformance._report import (
    ConformanceFinding,
    failed,
    not_applicable,
    not_observed,
    passed,
)
from fairlib.conformance._runner import (
    Check,
    ConformanceCase,
    Members,
    Suite,
    answered,
    bound,
    failure_text,
    members_cooperate,
    members_give_awaitables,
    started_call,
    touch,
)
from fairlib.core.errors import (
    ConfigurationError,
    DuplicateJobError,
    FairlibError,
    LeaseLostError,
)
from fairlib.core.event_bus import AgentEventBus
from fairlib.core.events import (
    FairlibEvent,
    JobClaimedEvent,
    JobCompletedEvent,
    JobDeadLetterEvent,
    JobParkedEvent,
    JobReclaimedEvent,
    JobReleasedEvent,
    JobRestartEvent,
    JobResumedEvent,
)
from fairlib.core.interfaces.agent import AbstractAgent
from fairlib.core.interfaces.checkpoint import AbstractCheckpoint
from fairlib.core.interfaces.orchestration import AbstractWorkQueue
from fairlib.core.interfaces.session import (
    AbstractSessionRecord,
    AbstractSessionStore,
)
from fairlib.core.limits import exact_isinstance, type_name
from fairlib.core.message import Message
from fairlib.core.session import SessionRecord
from fairlib.core.session_log import SessionLog
from fairlib.core.session_records import InputRequest, InputResponse
from fairlib.core.types import JobRecord, JobStatus, SessionStatus
from fairlib.modules.orchestration.limits import (
    backoff_for_attempt,
    orchestration_limits,
)
from fairlib.modules.orchestration.runner import CheckpointWorkRunner

_T = TypeVar("_T")

_DUTY_ENQUEUE = "AbstractWorkQueue.enqueue"
_DUTY_CLAIM = "AbstractWorkQueue.claim"
_DUTY_FENCE = "AbstractWorkQueue.confirm_claim"
_DUTY_COMPLETE = "AbstractWorkQueue.complete"
_DUTY_RELEASE = "AbstractWorkQueue.release"
_DUTY_PARK = "AbstractWorkQueue.park"
_DUTY_RESUME = "AbstractWorkQueue.resume"
_DUTY_GET = "AbstractWorkQueue.get"
_DUTY_LIST = "AbstractWorkQueue.list_jobs"
_DUTY_BUS = "AbstractWorkQueue.bind_event_bus"
_DUTY_CALLS = "AbstractWorkQueue"

_WORKER = "suite-worker"
_OTHER = "suite-other-worker"
_RUNNER = "suite-runner"
_ANSWER = "The suite's answer."
_PAYLOAD: Dict[str, Any] = {"goal": "Answer the suite."}
_ROUND_TRIP: Dict[str, Any] = {
    "goal": "Carry this payload.",
    "count": 3,
    "ratio": 1.5,
    "flags": [True, False, None],
    "nested": {"list": ["a", 1], "empty": {}},
}
_SUPPLIED_ID = "suite-job-7"
_UNKNOWN_ID = "suite-no-such-job"
_STALE = "a-lease-token-the-queue-never-gave"

_ASK = InputRequest(prompt="May the suite go on?", request_id="suite-ask")
_ASK_TOO = InputRequest(
    prompt="Which way?", origin="authorizer", request_id="suite-ask-too"
)
_TWIN = InputRequest(prompt="May it go on again?", request_id="suite-ask")
_YES = InputResponse("suite-ask", allowed=True)
_NOT_ASKED = InputResponse("suite-never-asked", allowed=True)

_CLAIMERS = 8
_JOBS_RACED = 3
# The attempt the backoff row runs a resumed job on, and the shortest backoff
# of that attempt the row runs on; the default settings give that attempt 2 s.
_BACKOFF_ATTEMPT = 3
_LEAST_TELLING_BACKOFF = 2.0


class _Unmet(FairlibError):
    """A step a row stands on, the duty of another row, did not hold."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


class _NotARecord(FairlibError):
    """A member answered something other than the JobRecord the contract states."""


@dataclass(frozen=True, kw_only=True)
class WorkQueueCase(ConformanceCase[AbstractWorkQueue]):
    """A work queue to check.

    make takes no arguments and returns a fresh, empty queue. A suite cannot
    wait out a lease, so the case gives expire: called with a queue make
    returned and the id of a job that queue holds under a live claim, it ends
    that claim's lease as time would, so the queue's next claim takes the job
    back. It may be sync or async. max_attempts states the attempts after
    which that queue dead-letters a job, 0 when it never does; it is 0 or at
    least 3, since the resumed_claim_runs_without_backoff row runs a job on
    its third attempt.

    Raises:
        ConfigurationError: When expire is not callable, or max_attempts is
            not an int that is 0 or at least 3.
    """

    expire: Callable[[AbstractWorkQueue, str], object]
    max_attempts: int

    def __post_init__(self) -> None:
        super().__post_init__()
        if not callable(self.expire):
            raise ConfigurationError(
                f"WorkQueueCase.expire is a {type_name(self.expire)}; it is a "
                "callable that ends the lease of a live claim."
            )
        attempts = self.max_attempts
        if type(attempts) is not int or attempts < 0 or 0 < attempts < _BACKOFF_ATTEMPT:
            raise ConfigurationError(
                f"WorkQueueCase.max_attempts is {attempts!r}; it is an int that is "
                f"0, for a queue that never dead-letters, or at least "
                f"{_BACKOFF_ATTEMPT}, since the {_BACKOFF} row runs a job on its "
                "third attempt."
            )


class _Answers(AbstractAgent):
    """Answers every turn at once, and holds the session log the runner asks for."""

    def __init__(self) -> None:
        self.session_log = SessionLog()

    async def arun(self, user_input: Any, *, resume: bool = False) -> str:
        return _ANSWER


class _Sessions(AbstractSessionStore):
    """Session records in a dict; an agent's history is not kept."""

    def __init__(self) -> None:
        self._records: Dict[str, SessionRecord] = {}

    def save(
        self,
        session_id: str,
        messages: Iterable[Message],
        *,
        checkpoints: Iterable[AbstractCheckpoint] = (),
        metadata: Optional[Mapping[str, Any]] = None,
        status: Optional[SessionStatus] = None,
    ) -> AbstractSessionRecord:
        record = SessionRecord(
            session_id=session_id,
            messages=tuple(messages),
            metadata=dict(metadata or {}),
            status=status or SessionStatus.IDLE,
        )
        self._records[session_id] = record
        return record

    def load(self, session_id: str) -> AbstractSessionRecord:
        record = self._records.get(session_id)
        if record is None:
            raise ConfigurationError(f"no session {session_id!r} is stored.")
        return record

    def exists(self, session_id: str) -> bool:
        return session_id in self._records

    def delete(self, session_id: str) -> None:
        self._records.pop(session_id, None)

    def list_sessions(self) -> list[str]:
        return sorted(self._records)

    def save_agent(
        self,
        session_id: str,
        agent: AbstractAgent,
        *,
        metadata: Optional[Mapping[str, Any]] = None,
        status: Optional[SessionStatus] = None,
    ) -> AbstractSessionRecord:
        return self.save(session_id, (), metadata=metadata, status=status)

    def restore_agent(
        self, session_id: str, agent: AbstractAgent
    ) -> AbstractSessionRecord:
        return self.load(session_id)

    def search(
        self, query: str, *, limit: int | None = None
    ) -> list[AbstractSessionRecord]:
        return []

    def recover_interrupted_sessions(self) -> list[AbstractSessionRecord]:
        return []


def _named(value: object) -> str:
    return value.value if exact_isinstance(value, JobStatus) else type_name(value)


def _record(answer: object, member: str) -> JobRecord:
    if not exact_isinstance(answer, JobRecord):
        raise _NotARecord(f"{member} answered a {type_name(answer)}, not a JobRecord")
    return cast(JobRecord, answer)


def _token(job: JobRecord) -> str:
    return cast(str, job.lease_token)


async def _setup(case: WorkQueueCase, step: str, begin: Callable[[], object]) -> object:
    """A step the row stands on; when it raises, the row reads not observed."""
    try:
        return await answered(case, begin)
    except Exception as exc:
        raise _Unmet(f"{step} raised {await failure_text(case, exc)}") from None


async def _enqueued(
    case: WorkQueueCase, queue: AbstractWorkQueue, payload: Mapping[str, Any] = _PAYLOAD
) -> JobRecord:
    answer = await _setup(case, "enqueue", lambda: queue.enqueue(payload))
    if not exact_isinstance(answer, JobRecord):
        raise _Unmet(f"enqueue answered a {type_name(answer)}, not a JobRecord")
    return cast(JobRecord, answer)


async def _claimed(
    case: WorkQueueCase, queue: AbstractWorkQueue, job_id: str, worker: str = _WORKER
) -> JobRecord:
    answer = await _setup(case, "claim", lambda: queue.claim(worker_id=worker))
    if (
        not exact_isinstance(answer, JobRecord)
        or cast(JobRecord, answer).job_id != job_id
        or not exact_isinstance(cast(JobRecord, answer).lease_token, str)
        or not cast(JobRecord, answer).lease_token
    ):
        raise _Unmet(f"claim did not answer job {job_id} under a lease token")
    return cast(JobRecord, answer)


async def _job(case: WorkQueueCase, queue: AbstractWorkQueue) -> JobRecord:
    """A job enqueued and claimed by the suite's worker."""
    job = await _enqueued(case, queue)
    return await _claimed(case, queue, job.job_id)


async def _released(
    case: WorkQueueCase, queue: AbstractWorkQueue, job: JobRecord, worker: str = _WORKER
) -> None:
    await _setup(
        case,
        "release",
        lambda: queue.release(job.job_id, worker_id=worker, lease_token=_token(job)),
    )


async def _parked(
    case: WorkQueueCase,
    queue: AbstractWorkQueue,
    job: JobRecord,
    requests: Sequence[InputRequest] = (_ASK,),
) -> None:
    await _setup(
        case,
        "park",
        lambda: queue.park(
            job.job_id,
            worker_id=_WORKER,
            lease_token=_token(job),
            requests=list(requests),
        ),
    )


async def _resumed(case: WorkQueueCase, queue: AbstractWorkQueue, job_id: str) -> None:
    await _setup(case, "resume", lambda: queue.resume(job_id, [_YES]))


async def _expire(case: WorkQueueCase, queue: AbstractWorkQueue, job_id: str) -> None:
    await _setup(case, "expire, the case's hook,", lambda: case.expire(queue, job_id))


async def _got(
    case: WorkQueueCase, queue: AbstractWorkQueue, job_id: str
) -> Optional[JobRecord]:
    answer = await _setup(case, "get", lambda: queue.get(job_id))
    if answer is not None and not exact_isinstance(answer, JobRecord):
        raise _Unmet(f"get answered a {type_name(answer)}, not a JobRecord or None")
    return cast(Optional[JobRecord], answer)


async def _status_problem(
    case: WorkQueueCase,
    queue: AbstractWorkQueue,
    job_id: str,
    wanted: JobStatus,
    when: str,
) -> str:
    """What is wrong with the job's status as get reads it, or nothing."""
    record = await _got(case, queue, job_id)
    if record is None:
        return f"{when}, get answered None for job {job_id}"
    if record.status is not wanted:
        return f"{when}, the job is {_named(record.status)}, not {wanted.value}"
    return ""


async def _refusal(
    case: WorkQueueCase, what: str, begin: Callable[[], object], kind: type
) -> str:
    """What is wrong with how the call refused, or nothing when it raised kind."""
    try:
        await answered(case, begin)
    except Exception as exc:
        if exact_isinstance(exc, kind):
            return ""
        shown = await failure_text(case, exc)
        return f"{what} raised {shown}, not a {kind.__name__}"
    return f"{what} was accepted; it raises {kind.__name__}"


async def _still_live(
    case: WorkQueueCase, queue: AbstractWorkQueue, job: JobRecord, when: str
) -> str:
    """What is wrong when the job's claim is no longer live, or nothing."""
    try:
        await answered(
            case,
            lambda: queue.confirm_claim(
                job.job_id, worker_id=_WORKER, lease_token=_token(job)
            ),
        )
    except Exception as exc:
        return (
            f"{when}, confirm_claim of the live claim raised "
            f"{await failure_text(case, exc)}"
        )
    return await _status_problem(case, queue, job.job_id, JobStatus.CLAIMED, when)


def _fenced(
    queue: AbstractWorkQueue, job_id: str, token: str
) -> Sequence[Tuple[str, Callable[[], object]]]:
    """The four members a lease token fences, each called with token."""
    held: Dict[str, Any] = {"worker_id": _WORKER, "lease_token": token}
    return (
        ("confirm_claim", lambda: queue.confirm_claim(job_id, **held)),
        ("renew", lambda: queue.renew(job_id, **held)),
        ("complete", lambda: queue.complete(job_id, succeeded=True, **held)),
        ("release", lambda: queue.release(job_id, **held)),
    )


async def _all_refused(
    case: WorkQueueCase, queue: AbstractWorkQueue, job_id: str, token: str, whose: str
) -> str:
    for member, begin in _fenced(queue, job_id, token):
        problem = await _refusal(case, f"{member} with {whose}", begin, LeaseLostError)
        if problem:
            return problem
    return ""


class _TimedQueue(AbstractWorkQueue):
    """Passes every call to the queue under test and adds up the time inside them.

    Calls that overlap count once, so inside is the time some call of the
    queue was running, and claimed is the last job claim answered.
    """

    def __init__(self, queue: AbstractWorkQueue) -> None:
        self._queue = queue
        self._open = 0
        self._since = 0.0
        self.inside = 0.0
        self.claimed: Optional[JobRecord] = None

    async def _timed(self, call: Callable[[], Awaitable[_T]]) -> _T:
        if self._open == 0:
            self._since = time.perf_counter()
        self._open += 1
        try:
            return await call()
        finally:
            self._open -= 1
            if self._open == 0:
                self.inside += time.perf_counter() - self._since

    def bind_event_bus(self, events: Optional[AgentEventBus]) -> None:
        self._queue.bind_event_bus(events)

    async def enqueue(
        self, payload: Mapping[str, Any], *, job_id: Optional[str] = None
    ) -> JobRecord:
        return await self._timed(lambda: self._queue.enqueue(payload, job_id=job_id))

    async def claim(self, *, worker_id: str) -> Optional[JobRecord]:
        self.claimed = await self._timed(lambda: self._queue.claim(worker_id=worker_id))
        return self.claimed

    async def confirm_claim(
        self, job_id: str, *, worker_id: str, lease_token: str
    ) -> None:
        await self._timed(
            lambda: self._queue.confirm_claim(
                job_id, worker_id=worker_id, lease_token=lease_token
            )
        )

    async def renew(self, job_id: str, *, worker_id: str, lease_token: str) -> None:
        await self._timed(
            lambda: self._queue.renew(
                job_id, worker_id=worker_id, lease_token=lease_token
            )
        )

    async def complete(
        self,
        job_id: str,
        *,
        succeeded: bool,
        error: Optional[str] = None,
        worker_id: str,
        lease_token: str,
        result: Optional[str] = None,
    ) -> JobRecord:
        return await self._timed(
            lambda: self._queue.complete(
                job_id,
                succeeded=succeeded,
                error=error,
                worker_id=worker_id,
                lease_token=lease_token,
                result=result,
            )
        )

    async def release(
        self,
        job_id: str,
        *,
        worker_id: str,
        lease_token: str,
        error: Optional[str] = None,
    ) -> JobRecord:
        return await self._timed(
            lambda: self._queue.release(
                job_id, worker_id=worker_id, lease_token=lease_token, error=error
            )
        )

    async def park(
        self,
        job_id: str,
        *,
        worker_id: str,
        lease_token: str,
        requests: Sequence[InputRequest],
    ) -> JobRecord:
        return await self._timed(
            lambda: self._queue.park(
                job_id, worker_id=worker_id, lease_token=lease_token, requests=requests
            )
        )

    async def resume(
        self, job_id: str, responses: Sequence[InputResponse]
    ) -> JobRecord:
        return await self._timed(lambda: self._queue.resume(job_id, responses))

    async def get(self, job_id: str) -> Optional[JobRecord]:
        return await self._timed(lambda: self._queue.get(job_id))

    async def list_jobs(
        self, *, status: Optional[JobStatus] = None
    ) -> Sequence[JobRecord]:
        return await self._timed(lambda: self._queue.list_jobs(status=status))


async def _run_one(case: WorkQueueCase, queue: AbstractWorkQueue) -> object:
    """One run_one of the runner over the queue, with the suite's agent and sessions."""
    runner = CheckpointWorkRunner(queue, worker_id=_RUNNER, sessions=_Sessions())
    return await bound(case, runner.run_one(_Answers()))


def _ran_problem(answer: object) -> str:
    """What is wrong with the record run_one returned, or nothing."""
    if not exact_isinstance(answer, JobRecord):
        return f"run_one over the queue returned a {type_name(answer)}, not the job"
    record = cast(JobRecord, answer)
    if record.status is not JobStatus.SUCCEEDED or record.result != _ANSWER:
        return (
            f"run_one over the queue ended the job {_named(record.status)} with "
            f"{record.last_error!r}, not succeeded with the agent's answer"
        )
    return ""


def _listening() -> Tuple[AgentEventBus, List[FairlibEvent]]:
    bus = AgentEventBus()
    heard: List[FairlibEvent] = []
    bus.subscribe_all(heard.append)
    return bus, heard


def _heard_problem(
    heard: List[FairlibEvent], what: str, job_id: str, kinds: Sequence[type]
) -> str:
    """What is wrong with the events heard since the last call, or nothing; it clears them."""
    got = list(heard)
    heard.clear()
    names = [type(event).__name__ for event in got]
    wanted = [kind.__name__ for kind in kinds]
    if names != wanted:
        return f"{what} emitted {names or 'nothing'}; it emits {wanted}"
    for event in got:
        if cast(Any, event).job_id != job_id:
            return f"{what} emitted {type(event).__name__} naming another job"
    return ""


# The rows.


async def _members(case: WorkQueueCase, queue: AbstractWorkQueue) -> Members:
    """Every member, each called where it can succeed: three jobs are claimed first."""
    first, second, third = [await _job(case, queue) for _ in range(3)]

    def held(job: JobRecord) -> Dict[str, Any]:
        return {"worker_id": _WORKER, "lease_token": _token(job)}

    return (
        ("enqueue", lambda: queue.enqueue(_PAYLOAD)),
        ("claim", lambda: queue.claim(worker_id=_WORKER)),
        ("confirm_claim", lambda: queue.confirm_claim(first.job_id, **held(first))),
        ("renew", lambda: queue.renew(first.job_id, **held(first))),
        ("release", lambda: queue.release(first.job_id, **held(first))),
        (
            "park",
            lambda: queue.park(second.job_id, requests=[_ASK], **held(second)),
        ),
        ("resume", lambda: queue.resume(second.job_id, [_YES])),
        (
            "complete",
            lambda: queue.complete(third.job_id, succeeded=True, **held(third)),
        ),
        ("get", lambda: queue.get(first.job_id)),
        ("list_jobs", lambda: queue.list_jobs()),
    )


async def _gives_awaitables(case: WorkQueueCase, queue: AbstractWorkQueue) -> str:
    return await members_give_awaitables(case, await _members(case, queue))


async def _cooperates(
    case: WorkQueueCase, queue: AbstractWorkQueue
) -> ConformanceFinding:
    try:
        members = await _members(case, queue)
    except _Unmet as unmet:
        return not_observed("members_cooperate", unmet.reason)
    return await members_cooperate(case, "members_cooperate", members)


async def _enqueue_claim_complete(case: WorkQueueCase, queue: AbstractWorkQueue) -> str:
    queued = _record(await answered(case, lambda: queue.enqueue(_PAYLOAD)), "enqueue")
    if queued.status is not JobStatus.PENDING or queued.attempt != 0:
        return (
            f"enqueue answered a {_named(queued.status)} job at attempt "
            f"{queued.attempt}; a new job is pending at attempt 0"
        )
    if dict(queued.payload) != _PAYLOAD:
        return "enqueue answered a record without the payload it was given"
    claimed = _record(
        await answered(case, lambda: queue.claim(worker_id=_WORKER)), "claim"
    )
    if claimed.job_id != queued.job_id or claimed.status is not JobStatus.CLAIMED:
        return "claim did not answer the one pending job as claimed"
    if claimed.attempt != 1 or claimed.worker_id != _WORKER:
        return (
            f"a first claim answered attempt {claimed.attempt} by "
            f"{claimed.worker_id!r}; it is attempt 1 by the claiming worker"
        )
    done = _record(
        await answered(
            case,
            lambda: queue.complete(
                queued.job_id,
                succeeded=True,
                worker_id=_WORKER,
                lease_token=claimed.lease_token or "",
            ),
        ),
        "complete",
    )
    if done.status is not JobStatus.SUCCEEDED:
        return f"complete with succeeded=True answered a {_named(done.status)} job"
    return await _status_problem(
        case, queue, queued.job_id, JobStatus.SUCCEEDED, "after complete"
    )


async def _empty_claim_is_none(case: WorkQueueCase, queue: AbstractWorkQueue) -> str:
    answer = await answered(case, lambda: queue.claim(worker_id=_WORKER))
    if answer is not None:
        return f"claim on an empty queue answered a {type_name(answer)}, not None"
    await _job(case, queue)
    answer = await answered(case, lambda: queue.claim(worker_id=_OTHER))
    if answer is not None:
        return f"claim with every job claimed answered a {type_name(answer)}, not None"
    return ""


async def _claim_is_atomic(case: WorkQueueCase, queue: AbstractWorkQueue) -> str:
    """Every claim is begun before any is awaited, so a read and a write are torn apart."""
    queued = {(await _enqueued(case, queue)).job_id for _ in range(_JOBS_RACED)}
    calls: List[Awaitable[object]] = []
    for racer in range(_CLAIMERS):
        worker = f"suite-racer-{racer}"
        started = await started_call(case, lambda: queue.claim(worker_id=worker))
        if started is None:
            raise _Unmet("claim gave nothing to await")
        calls.append(bound(case, started))
    # Every call ends before the first failure is raised, so none outlives the row.
    answers = await asyncio.gather(*calls, return_exceptions=True)
    for answer in answers:
        if exact_isinstance(answer, BaseException):
            raise cast(BaseException, answer)
    won = [_record(answer, "claim") for answer in answers if answer is not None]
    taken = [record.job_id for record in won]
    if sorted(taken) != sorted(queued):
        return (
            f"{_CLAIMERS} claims at once over {_JOBS_RACED} pending jobs won "
            f"{len(taken)} claims of {len(set(taken))} jobs; each job is won once"
        )
    return ""


def _token_problem(answer: object, job_id: str, what: str) -> str:
    if not exact_isinstance(answer, JobRecord):
        return f"{what} answered a {type_name(answer)}, not the job"
    record = cast(JobRecord, answer)
    if record.job_id != job_id:
        return f"{what} answered another job"
    if not exact_isinstance(record.lease_token, str) or not record.lease_token:
        return f"{what} answered no lease_token; every claim carries one"
    return ""


async def _claim_has_a_lease_token(
    case: WorkQueueCase, queue: AbstractWorkQueue
) -> str:
    """Each claim carries a new token, and the runner, which reads it, runs the job."""
    job = await _enqueued(case, queue)
    first = await answered(case, lambda: queue.claim(worker_id=_WORKER))
    problem = _token_problem(first, job.job_id, "a first claim")
    if problem:
        return problem
    await _released(case, queue, cast(JobRecord, first))
    second = await answered(case, lambda: queue.claim(worker_id=_WORKER))
    problem = _token_problem(second, job.job_id, "a second claim")
    if problem:
        return problem
    old = _token(cast(JobRecord, first))
    if _token(cast(JobRecord, second)) == old:
        return "a second claim of one job carried the first claim's lease_token"
    problem = await _refusal(
        case,
        "confirm_claim with the first claim's token",
        lambda: queue.confirm_claim(job.job_id, worker_id=_WORKER, lease_token=old),
        LeaseLostError,
    )
    if problem:
        return problem
    await _enqueued(case, queue)
    return _ran_problem(await _run_one(case, queue))


async def _stale_token_refused(case: WorkQueueCase, queue: AbstractWorkQueue) -> str:
    job = await _job(case, queue)
    problem = await _all_refused(
        case, queue, job.job_id, _STALE, "a token the queue never gave"
    )
    if problem:
        return problem
    problem = await _still_live(case, queue, job, "after the stale calls")
    if problem:
        return problem
    await _released(case, queue, job)
    problem = await _all_refused(
        case, queue, job.job_id, _token(job), "a released claim's token"
    )
    if problem:
        return problem
    return await _status_problem(
        case, queue, job.job_id, JobStatus.PENDING, "after the stale calls"
    )


async def _expired_lease_is_reclaimed(
    case: WorkQueueCase, queue: AbstractWorkQueue
) -> str:
    job = await _job(case, queue)
    await _expire(case, queue, job.job_id)
    again = await answered(case, lambda: queue.claim(worker_id=_OTHER))
    if not exact_isinstance(again, JobRecord) or cast(JobRecord, again).job_id != (
        job.job_id
    ):
        return (
            f"after expire, claim answered {type_name(again)}, not the job taken back"
        )
    taken = cast(JobRecord, again)
    if taken.attempt != 2 or taken.worker_id != _OTHER:
        return (
            f"the claim that took the job back answered attempt {taken.attempt} "
            f"by {taken.worker_id!r}; it is attempt 2 by the claiming worker"
        )
    if case.max_attempts == 0:
        return ""
    for _ in range(case.max_attempts - 2):
        await _expire(case, queue, job.job_id)
        await _claimed(case, queue, job.job_id, _OTHER)
    await _expire(case, queue, job.job_id)
    await answered(case, lambda: queue.claim(worker_id=_OTHER))
    return await _status_problem(
        case, queue, job.job_id, JobStatus.FAILED, "after a reclaim on the last attempt"
    )


async def _release_returns_to_pending(
    case: WorkQueueCase, queue: AbstractWorkQueue
) -> str:
    job = await _job(case, queue)
    back = _record(
        await answered(
            case,
            lambda: queue.release(
                job.job_id,
                worker_id=_WORKER,
                lease_token=_token(job),
                error="the suite's worker crashed",
            ),
        ),
        "release",
    )
    if back.status is not JobStatus.PENDING or back.attempt != 1:
        return (
            f"release answered a {_named(back.status)} job at attempt {back.attempt}; "
            "it is pending, keeping its attempt"
        )
    if not exact_isinstance(back.restart_reason, str) or not back.restart_reason:
        return "release answered no restart_reason"
    backoff = back.restart_backoff_seconds
    if type(backoff) not in (int, float) or cast(float, backoff) < 0:
        return f"release answered restart_backoff_seconds {backoff!r}, not a number"
    problem = await _status_problem(
        case, queue, job.job_id, JobStatus.PENDING, "after release"
    )
    if problem:
        return problem
    again = await _claimed(case, queue, job.job_id, _OTHER)
    if again.attempt != 2:
        return f"the claim after release answered attempt {again.attempt}, not 2"
    return ""


async def _attempts_dead_letter_body(
    case: WorkQueueCase, queue: AbstractWorkQueue
) -> str:
    job = await _enqueued(case, queue)
    for attempt in range(1, case.max_attempts + 1):
        claimed = await _claimed(case, queue, job.job_id)
        back = _record(
            await answered(
                case,
                lambda: queue.release(
                    job.job_id, worker_id=_WORKER, lease_token=_token(claimed)
                ),
            ),
            "release",
        )
        wanted = JobStatus.FAILED if attempt == case.max_attempts else JobStatus.PENDING
        if back.status is not wanted:
            return (
                f"release on attempt {attempt} of {case.max_attempts} answered a "
                f"{_named(back.status)} job, not {wanted.value}"
            )
    return await _status_problem(
        case, queue, job.job_id, JobStatus.FAILED, "after the last attempt"
    )


async def _result_stored(case: WorkQueueCase, queue: AbstractWorkQueue) -> str:
    job = await _job(case, queue)
    done = _record(
        await answered(
            case,
            lambda: queue.complete(
                job.job_id,
                succeeded=True,
                worker_id=_WORKER,
                lease_token=_token(job),
                result=_ANSWER,
            ),
        ),
        "complete",
    )
    if done.result != _ANSWER:
        return f"complete answered result {done.result!r}, not the result it was given"
    stored = await _got(case, queue, job.job_id)
    if stored is None or stored.result != _ANSWER:
        return "get answered the finished job without its result"
    return ""


async def _failed_with_a_result_refused(
    case: WorkQueueCase, queue: AbstractWorkQueue
) -> str:
    job = await _job(case, queue)
    problem = await _refusal(
        case,
        "complete with succeeded=False and a result",
        lambda: queue.complete(
            job.job_id,
            succeeded=False,
            error="the suite's failure",
            worker_id=_WORKER,
            lease_token=_token(job),
            result=_ANSWER,
        ),
        ConfigurationError,
    )
    return problem or await _still_live(case, queue, job, "after the refusal")


async def _non_text_result_refused(
    case: WorkQueueCase, queue: AbstractWorkQueue
) -> str:
    job = await _job(case, queue)
    problem = await _refusal(
        case,
        "complete with a result that is not text",
        lambda: queue.complete(
            job.job_id,
            succeeded=True,
            worker_id=_WORKER,
            lease_token=_token(job),
            result=cast(Any, 42),
        ),
        ConfigurationError,
    )
    return problem or await _still_live(case, queue, job, "after the refusal")


async def _get_unknown_is_none(case: WorkQueueCase, queue: AbstractWorkQueue) -> str:
    answer = await answered(case, lambda: queue.get(_UNKNOWN_ID))
    if answer is not None:
        return f"get of an unknown job on an empty queue answered a {type_name(answer)}"
    await _enqueued(case, queue)
    answer = await answered(case, lambda: queue.get(_UNKNOWN_ID))
    if answer is not None:
        return f"get of an unknown job answered a {type_name(answer)}, not None"
    return ""


async def _listed(
    case: WorkQueueCase, queue: AbstractWorkQueue, status: Optional[JobStatus]
) -> Set[str]:
    if status is None:
        answer = await answered(case, lambda: queue.list_jobs())
    else:
        answer = await answered(case, lambda: queue.list_jobs(status=status))
    records = await touch(case, lambda: list(cast(Iterable[object], answer)))
    return {_record(record, "list_jobs").job_id for record in records}


async def _list_by_status(case: WorkQueueCase, queue: AbstractWorkQueue) -> str:
    """Four jobs, one in each status but FAILED, each listed under its own."""
    done = await _job(case, queue)
    await _setup(
        case,
        "complete",
        lambda: queue.complete(
            done.job_id, succeeded=True, worker_id=_WORKER, lease_token=_token(done)
        ),
    )
    waiting = await _job(case, queue)
    await _parked(case, queue, waiting)
    held = await _job(case, queue)
    pending = await _enqueued(case, queue)
    ids = [job.job_id for job in (done, waiting, held, pending)]
    wanted: Dict[Optional[JobStatus], Set[str]] = {
        None: set(ids),
        JobStatus.SUCCEEDED: {ids[0]},
        JobStatus.WAITING: {ids[1]},
        JobStatus.CLAIMED: {ids[2]},
        JobStatus.PENDING: {ids[3]},
        JobStatus.FAILED: set(),
    }
    for status, jobs in wanted.items():
        listed = await _listed(case, queue, status)
        if listed != jobs:
            shown = "no status" if status is None else f"status={status.value}"
            return (
                f"list_jobs with {shown} listed {len(listed)} jobs, "
                f"{len(listed & jobs)} of the {len(jobs)} it holds"
            )
    return ""


async def _payload_round_trips(case: WorkQueueCase, queue: AbstractWorkQueue) -> str:
    queued = _record(
        await answered(case, lambda: queue.enqueue(_ROUND_TRIP)), "enqueue"
    )
    read = {
        "enqueue": queued,
        "get": await _got(case, queue, queued.job_id),
        "claim": await _claimed(case, queue, queued.job_id),
    }
    for member, record in read.items():
        if record is None or dict(record.payload) != _ROUND_TRIP:
            return f"{member} answered a payload that is not the one enqueued"
    return ""


async def _supplied_job_id(case: WorkQueueCase, queue: AbstractWorkQueue) -> str:
    queued = _record(
        await answered(case, lambda: queue.enqueue(_PAYLOAD, job_id=_SUPPLIED_ID)),
        "enqueue",
    )
    if queued.job_id != _SUPPLIED_ID:
        return "enqueue with a job_id answered a record under another id"
    stored = await _got(case, queue, _SUPPLIED_ID)
    if stored is None or stored.job_id != _SUPPLIED_ID:
        return "get of the supplied job_id did not answer the job"
    problem = await _refusal(
        case,
        "enqueue of a job_id the queue holds",
        lambda: queue.enqueue(_PAYLOAD, job_id=_SUPPLIED_ID),
        DuplicateJobError,
    )
    if problem:
        return problem
    return await _status_problem(
        case, queue, _SUPPLIED_ID, JobStatus.PENDING, "after the duplicate"
    )


async def _enqueue_refuses_a_non_json_payload(
    case: WorkQueueCase, queue: AbstractWorkQueue
) -> str:
    return await _refusal(
        case,
        "enqueue of a payload holding a value JSON does not have",
        lambda: queue.enqueue({"goal": object()}),
        ConfigurationError,
    )


async def _park_takes_a_live_claim_to_waiting(
    case: WorkQueueCase, queue: AbstractWorkQueue
) -> str:
    job = await _job(case, queue)
    waiting = _record(
        await answered(
            case,
            lambda: queue.park(
                job.job_id,
                worker_id=_WORKER,
                lease_token=_token(job),
                requests=[_ASK, _ASK_TOO],
            ),
        ),
        "park",
    )
    if waiting.status is not JobStatus.WAITING or waiting.attempt != job.attempt:
        return (
            f"park answered a {_named(waiting.status)} job at attempt "
            f"{waiting.attempt}; it is waiting, keeping attempt {job.attempt}"
        )
    if tuple(waiting.requests) != (_ASK, _ASK_TOO) or tuple(waiting.responses):
        return "park answered a record without the requests in order, or with answers"
    if waiting.lease_token is not None:
        return "park answered a record that still holds a lease_token"
    stored = await _got(case, queue, job.job_id)
    if stored is None or tuple(stored.requests) != (_ASK, _ASK_TOO):
        return "get answered the parked job without its requests"
    problem = await _all_refused(
        case, queue, job.job_id, _token(job), "the token of the parked claim"
    )
    if problem:
        return problem
    return await _status_problem(
        case, queue, job.job_id, JobStatus.WAITING, "after the old token's calls"
    )


async def _park_stale_token_refused(
    case: WorkQueueCase, queue: AbstractWorkQueue
) -> str:
    job = await _job(case, queue)

    def park(token: str) -> Callable[[], object]:
        return lambda: queue.park(
            job.job_id, worker_id=_WORKER, lease_token=token, requests=[_ASK]
        )

    problem = await _refusal(
        case, "park with a token the queue never gave", park(_STALE), LeaseLostError
    )
    if problem:
        return problem
    problem = await _still_live(case, queue, job, "after the stale park")
    if problem:
        return problem
    await _released(case, queue, job)
    problem = await _refusal(
        case, "park with a released claim's token", park(_token(job)), LeaseLostError
    )
    if problem:
        return problem
    return await _status_problem(
        case, queue, job.job_id, JobStatus.PENDING, "after the stale park"
    )


async def _park_refusals(case: WorkQueueCase, queue: AbstractWorkQueue) -> str:
    job = await _job(case, queue)
    for given, what in (
        ([], "park with no requests"),
        ([_ASK, "May it go on?"], "park with an item that is not an InputRequest"),
    ):
        problem = await _refusal(
            case,
            what,
            lambda: queue.park(
                job.job_id,
                worker_id=_WORKER,
                lease_token=_token(job),
                requests=cast(Any, given),
            ),
            ConfigurationError,
        )
        if problem:
            return problem
    return await _still_live(case, queue, job, "after the refused parks")


async def _park_refuses_a_repeated_request_id(
    case: WorkQueueCase, queue: AbstractWorkQueue
) -> str:
    """One answer would match both requests, so the queue cannot tell them apart."""
    job = await _job(case, queue)
    problem = await _refusal(
        case,
        "park with two requests sharing a request_id",
        lambda: queue.park(
            job.job_id,
            worker_id=_WORKER,
            lease_token=_token(job),
            requests=[_ASK, _ASK_TOO, _TWIN],
        ),
        ConfigurationError,
    )
    return problem or await _still_live(case, queue, job, "after the refused park")


async def _waiting_is_never_claimed_or_reclaimed(
    case: WorkQueueCase, queue: AbstractWorkQueue
) -> str:
    job = await _job(case, queue)
    await _parked(case, queue, job)
    answer = await answered(case, lambda: queue.claim(worker_id=_OTHER))
    if answer is not None:
        return f"claim with only a waiting job answered a {type_name(answer)}, not None"
    other = await _job(case, queue)
    await _expire(case, queue, other.job_id)
    answer = await answered(case, lambda: queue.claim(worker_id=_OTHER))
    if exact_isinstance(answer, JobRecord) and (
        cast(JobRecord, answer).job_id == job.job_id
    ):
        return "a claim after a lease ran out answered the waiting job"
    return await _status_problem(
        case, queue, job.job_id, JobStatus.WAITING, "after a lease ran out"
    )


async def _resume_returns_to_pending_with_the_answers(
    case: WorkQueueCase, queue: AbstractWorkQueue
) -> str:
    job = await _job(case, queue)
    await _parked(case, queue, job, (_ASK, _ASK_TOO))
    back = _record(
        await answered(case, lambda: queue.resume(job.job_id, [_YES])), "resume"
    )
    if back.status is not JobStatus.PENDING or back.attempt != job.attempt:
        return (
            f"resume answered a {_named(back.status)} job at attempt {back.attempt}; "
            f"it is pending, keeping attempt {job.attempt}"
        )
    read = {"resume": back, "get": await _got(case, queue, job.job_id)}
    for member, record in read.items():
        if record is None or tuple(record.responses) != (_YES,):
            return f"{member} answered the resumed job without its answers"
        if tuple(record.requests) != (_ASK, _ASK_TOO):
            return f"{member} answered the resumed job without its requests"
    return ""


async def _resume_refusals(case: WorkQueueCase, queue: AbstractWorkQueue) -> str:
    """Each refusal is typed and leaves the job as it was."""
    problem = await _refusal(
        case,
        "resume of an unknown job",
        lambda: queue.resume(_UNKNOWN_ID, [_YES]),
        ConfigurationError,
    )
    if problem:
        return problem
    job = await _job(case, queue)
    problem = await _refusal(
        case,
        "resume of a claimed job",
        lambda: queue.resume(job.job_id, [_YES]),
        ConfigurationError,
    )
    if problem:
        return problem
    problem = await _still_live(case, queue, job, "after resume of a claimed job")
    if problem:
        return problem
    await _parked(case, queue, job)
    for given, what in (
        ([], "resume with no answers"),
        (["yes"], "resume with an item that is not an InputResponse"),
        ([_NOT_ASKED], "resume answering a request the job was not parked on"),
    ):
        problem = await _refusal(
            case,
            what,
            lambda: queue.resume(job.job_id, cast(Any, given)),
            ConfigurationError,
        )
        if problem:
            return problem
    stored = await _got(case, queue, job.job_id)
    if stored is None or stored.status is not JobStatus.WAITING or stored.responses:
        return "after the refused resumes, the job is not waiting with no answers"
    return ""


async def _resumed_first_claim_charges_no_attempt(
    case: WorkQueueCase, queue: AbstractWorkQueue
) -> str:
    """The first claim after resume charges nothing and carries the answers.

    A release of that claim ends resumed: its record and the next claim read
    resumed False.
    """
    job = await _job(case, queue)
    await _parked(case, queue, job, (_ASK, _ASK_TOO))
    await _resumed(case, queue, job.job_id)
    first = "the first claim after resume"
    again = _record(
        await answered(case, lambda: queue.claim(worker_id=_WORKER)), "claim"
    )
    if again.attempt != job.attempt:
        return (
            f"{first} answered attempt {again.attempt}; it charges none, keeping "
            f"attempt {job.attempt}"
        )
    if again.resumed is not True:
        return f"{first} answered resumed {again.resumed!r}; it answers True"
    if tuple(again.requests) != (_ASK, _ASK_TOO):
        return f"{first} answered the job without the requests it was parked on"
    if tuple(again.responses) != (_YES,):
        return f"{first} answered the job without the answers resume took"
    back = _record(
        await answered(
            case,
            lambda: queue.release(
                job.job_id, worker_id=_WORKER, lease_token=_token(again)
            ),
        ),
        "release",
    )
    if back.resumed is not False:
        return (
            f"release of that claim answered resumed {back.resumed!r}; only the "
            "first claim after resume answers True"
        )
    after = _record(
        await answered(case, lambda: queue.claim(worker_id=_WORKER)), "claim"
    )
    if after.resumed is not False:
        return f"the claim after that release answered resumed {after.resumed!r}"
    return ""


async def _resumed_run_body(case: WorkQueueCase, queue: AbstractWorkQueue) -> str:
    """A job on its third attempt is parked and resumed, then the runner runs it.

    The runner's own time is the run's time less the time inside the queue's
    calls, so a slow queue never reads as a backoff. A run that slept the
    backoff spends all of it outside the queue, and the row fails at half the
    backoff, 1 s or more. A run that did not sleep it spends only the runner's
    own steps there, measured at about a millisecond over MinimalWorkQueue and
    FileWorkQueue on a host also running the full test suite.
    """
    wait = backoff_for_attempt(orchestration_limits(), _BACKOFF_ATTEMPT)
    job = await _enqueued(case, queue)
    for _ in range(_BACKOFF_ATTEMPT - 1):
        await _released(case, queue, await _claimed(case, queue, job.job_id))
    await _parked(case, queue, await _claimed(case, queue, job.job_id))
    await _resumed(case, queue, job.job_id)
    timed = _TimedQueue(queue)
    started = time.perf_counter()
    ran = await _run_one(case, timed)
    outside = time.perf_counter() - started - timed.inside
    if outside < wait / 2:
        return _ran_problem(ran)
    spent = (
        f"run_one of the resumed job spent {outside:.2f} s outside the queue's "
        f"calls and {timed.inside:.2f} s inside them, half the {wait:g} s "
        f"backoff of attempt {_BACKOFF_ATTEMPT} or more"
    )
    if timed.claimed is None:
        return f"{spent}; the claim after resume answered no job"
    if timed.claimed.resumed is not True:
        return (
            f"{spent}; the claim after resume answered resumed "
            f"{timed.claimed.resumed!r}, not True"
        )
    return spent


async def _a_crashed_resumed_job_is_charged(
    case: WorkQueueCase, queue: AbstractWorkQueue
) -> str:
    """A resumed run that crashes is charged its next claim and keeps its answers.

    It runs twice, ended once by a release and once by its lease running out.
    """
    for end in ("release", "lease running out"):
        job = await _job(case, queue)
        await _parked(case, queue, job, (_ASK, _ASK_TOO))
        await _resumed(case, queue, job.job_id)
        again = await _claimed(case, queue, job.job_id)
        if end == "release":
            await _released(case, queue, again)
        else:
            await _expire(case, queue, job.job_id)
        after = _record(
            await answered(case, lambda: queue.claim(worker_id=_WORKER)), "claim"
        )
        what = f"the claim after the resumed run's {end}"
        if after.job_id != job.job_id or after.attempt != again.attempt + 1:
            return (
                f"{what} answered attempt {after.attempt} of job {after.job_id}; "
                f"it charges one, to {again.attempt + 1} of {job.job_id}"
            )
        if tuple(after.requests) != (_ASK, _ASK_TOO) or tuple(after.responses) != (
            _YES,
        ):
            return (
                f"{what} answered the job without its requests and answers; they "
                "stay until it is parked again or finishes"
            )
    return ""


async def _job_events_reach_the_bus(
    case: WorkQueueCase, queue: AbstractWorkQueue
) -> str:
    """Every member's events reach the bus bound last, and none reach one it replaced."""
    replaced, unheard = _listening()
    bus, heard = _listening()
    await touch(case, lambda: queue.bind_event_bus(replaced))
    await touch(case, lambda: queue.bind_event_bus(bus))
    job_id = (await _enqueued(case, queue)).job_id
    heard.clear()
    claimed = await _claimed(case, queue, job_id)
    problem = _heard_problem(heard, "claim", job_id, (JobClaimedEvent,))
    if problem:
        return problem
    await _released(case, queue, claimed)
    problem = _heard_problem(
        heard, "release", job_id, (JobReleasedEvent, JobRestartEvent)
    )
    if problem:
        return problem
    await _claimed(case, queue, job_id)
    await _expire(case, queue, job_id)
    heard.clear()
    claimed = await _claimed(case, queue, job_id)
    problem = _heard_problem(
        heard,
        "the claim after a lease ran out",
        job_id,
        (JobReclaimedEvent, JobRestartEvent, JobClaimedEvent),
    )
    if problem:
        return problem
    await _parked(case, queue, claimed)
    problem = _heard_problem(heard, "park", job_id, (JobParkedEvent,))
    if problem:
        return problem
    await _resumed(case, queue, job_id)
    problem = _heard_problem(heard, "resume", job_id, (JobResumedEvent,))
    if problem:
        return problem
    claimed = await _claimed(case, queue, job_id)
    heard.clear()
    await _setup(
        case,
        "complete",
        lambda: queue.complete(
            job_id, succeeded=True, worker_id=_WORKER, lease_token=_token(claimed)
        ),
    )
    problem = _heard_problem(heard, "complete", job_id, (JobCompletedEvent,))
    if problem:
        return problem
    if case.max_attempts > 0:
        dead_id = (await _enqueued(case, queue)).job_id
        for _ in range(case.max_attempts - 1):
            await _released(case, queue, await _claimed(case, queue, dead_id))
        claimed = await _claimed(case, queue, dead_id)
        heard.clear()
        await _released(case, queue, claimed)
        problem = _heard_problem(
            heard,
            "release on the last attempt",
            dead_id,
            (JobReleasedEvent, JobDeadLetterEvent),
        )
        if problem:
            return problem
        expired_id = (await _enqueued(case, queue)).job_id
        for _ in range(case.max_attempts):
            await _claimed(case, queue, expired_id)
            await _expire(case, queue, expired_id)
        heard.clear()
        await answered(case, lambda: queue.claim(worker_id=_WORKER))
        if not any(
            exact_isinstance(event, JobDeadLetterEvent)
            and cast(JobDeadLetterEvent, event).job_id == expired_id
            for event in heard
        ):
            return (
                "the claim after the last attempt's lease ran out emitted no "
                "JobDeadLetterEvent for the job"
            )
        heard.clear()
    await touch(case, lambda: queue.bind_event_bus(None))
    silent_id = (await _enqueued(case, queue)).job_id
    await _claimed(case, queue, silent_id)
    if heard:
        return f"after bind_event_bus(None) the queue still emitted {len(heard)} events"
    if unheard:
        return (
            f"the bus bind_event_bus replaced still heard {len(unheard)} events; "
            "only the bus bound last hears them"
        )
    return ""


def _row(
    name: str,
    duty: str,
    body: Callable[[WorkQueueCase, AbstractWorkQueue], Awaitable[str]],
) -> Check[WorkQueueCase, AbstractWorkQueue]:
    """A check whose body returns what is wrong, as body_check reads one.

    A step the body stands on that fails reads not observed instead, naming
    the step, since that step is another row's duty.
    """

    async def run(case: WorkQueueCase, queue: AbstractWorkQueue) -> ConformanceFinding:
        try:
            problem = await body(case, queue)
        except _Unmet as unmet:
            return not_observed(
                name, f"a step the row stands on failed: {unmet.reason}"
            )
        except Exception as exc:
            return failed(name, f"the call raised {await failure_text(case, exc)}")
        return failed(name, problem) if problem else passed(name)

    return Check(name=name, duty=duty, run=run)


_DEAD_LETTER = "attempts_dead_letter"
_DEAD_LETTER_ROW = _row(_DEAD_LETTER, _DUTY_RELEASE, _attempts_dead_letter_body)


async def _attempts_dead_letter(
    case: WorkQueueCase, queue: AbstractWorkQueue
) -> ConformanceFinding:
    if case.max_attempts == 0:
        return not_applicable(_DEAD_LETTER, "the case states max_attempts 0")
    return await _DEAD_LETTER_ROW.run(case, queue)


_BACKOFF = "resumed_claim_runs_without_backoff"
_BACKOFF_ROW = _row(_BACKOFF, _DUTY_CLAIM, _resumed_run_body)


async def _resumed_claim_runs_without_backoff(
    case: WorkQueueCase, queue: AbstractWorkQueue
) -> ConformanceFinding:
    wait = backoff_for_attempt(orchestration_limits(), _BACKOFF_ATTEMPT)
    if wait < _LEAST_TELLING_BACKOFF:
        return not_observed(
            _BACKOFF,
            f"the runner's backoff for attempt {_BACKOFF_ATTEMPT} is {wait:g} s in "
            f"settings, too short to tell from a slow run; the row needs "
            f"{_LEAST_TELLING_BACKOFF:g} s or more",
        )
    return await _BACKOFF_ROW.run(case, queue)


SUITE: Suite[WorkQueueCase, AbstractWorkQueue] = Suite(
    interface="AbstractWorkQueue",
    checks=(
        _row("gives_awaitables", _DUTY_CALLS, _gives_awaitables),
        Check(name="members_cooperate", duty=_DUTY_CALLS, run=_cooperates),
        _row("enqueue_claim_complete", _DUTY_CALLS, _enqueue_claim_complete),
        _row("empty_claim_is_none", _DUTY_CLAIM, _empty_claim_is_none),
        _row("claim_is_atomic", _DUTY_CLAIM, _claim_is_atomic),
        _row("claim_has_a_lease_token", _DUTY_CLAIM, _claim_has_a_lease_token),
        _row("stale_token_refused", _DUTY_FENCE, _stale_token_refused),
        _row("expired_lease_is_reclaimed", _DUTY_CLAIM, _expired_lease_is_reclaimed),
        _row("release_returns_to_pending", _DUTY_RELEASE, _release_returns_to_pending),
        Check(name=_DEAD_LETTER, duty=_DUTY_RELEASE, run=_attempts_dead_letter),
        _row("result_stored", _DUTY_COMPLETE, _result_stored),
        _row(
            "failed_with_a_result_refused",
            _DUTY_COMPLETE,
            _failed_with_a_result_refused,
        ),
        _row("non_text_result_refused", _DUTY_COMPLETE, _non_text_result_refused),
        _row("get_unknown_is_none", _DUTY_GET, _get_unknown_is_none),
        _row("list_by_status", _DUTY_LIST, _list_by_status),
        _row("payload_round_trips", _DUTY_ENQUEUE, _payload_round_trips),
        _row("supplied_job_id", _DUTY_ENQUEUE, _supplied_job_id),
        _row(
            "enqueue_refuses_a_non_json_payload",
            _DUTY_ENQUEUE,
            _enqueue_refuses_a_non_json_payload,
        ),
        _row(
            "park_takes_a_live_claim_to_waiting",
            _DUTY_PARK,
            _park_takes_a_live_claim_to_waiting,
        ),
        _row("park_stale_token_refused", _DUTY_PARK, _park_stale_token_refused),
        _row("park_refusals", _DUTY_PARK, _park_refusals),
        _row(
            "park_refuses_a_repeated_request_id",
            _DUTY_PARK,
            _park_refuses_a_repeated_request_id,
        ),
        _row(
            "waiting_is_never_claimed_or_reclaimed",
            _DUTY_CLAIM,
            _waiting_is_never_claimed_or_reclaimed,
        ),
        _row(
            "resume_returns_to_pending_with_the_answers",
            _DUTY_RESUME,
            _resume_returns_to_pending_with_the_answers,
        ),
        _row("resume_refusals", _DUTY_RESUME, _resume_refusals),
        _row(
            "resumed_first_claim_charges_no_attempt",
            _DUTY_CLAIM,
            _resumed_first_claim_charges_no_attempt,
        ),
        Check(name=_BACKOFF, duty=_DUTY_CLAIM, run=_resumed_claim_runs_without_backoff),
        _row(
            "a_crashed_resumed_job_is_charged",
            _DUTY_CLAIM,
            _a_crashed_resumed_job_is_charged,
        ),
        _row("job_events_reach_the_bus", _DUTY_BUS, _job_events_reach_the_bus),
    ),
    subject_type=AbstractWorkQueue,
)


__all__ = ["WorkQueueCase"]
