# <NOT_REVIEWED>
"""JobRunner: run one job a WorkQueue hands out, on the job's session log.

A runner claims a job, renews the lease while working, opens the job's
SessionLog over an AbstractSessionStore keyed by job_id as the agent's log, and
settles model spend through the agent's CostBudget. The answer a succeeded run
returns is completed onto the job, so the finished JobRecord and
JobCompletedEvent carry it. A run that returns NeedsInput parks the job on its
requests, and the claim after a resume gives the agent the answers.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Awaitable, Optional, Sequence, Union

from fairlib.core.config import settings
from fairlib.core.errors import (
    ConfigurationError,
    FairlibError,
    LeaseLostError,
    PauseRefused,
)
from fairlib.core.interfaces.agent import AbstractAgent
from fairlib.core.interfaces.session_store import AbstractSessionStore
from fairlib.core.limits import (
    exact_isinstance,
    exact_str,
    exception_text,
    exception_type_name,
    type_name,
)
from fairlib.core.session_log import SessionLog
from fairlib.core.session_records import InputRequest, NeedsInput, ResumeInput
from fairlib.core.types import JobRecord
from fairlib.core.work_queue import WorkQueue

__all__ = ["JobRunner"]

logger = logging.getLogger(__name__)


def _answer_text(value: object) -> Optional[str]:
    """The result a run's return value stands for: its text, or None for None.

    A value that is neither is refused rather than stored as its repr, so a
    dict or a number never reaches the record as if it were the answer.
    """
    if value is None:
        return None
    if exact_isinstance(value, str):
        return exact_str(value)
    raise ConfigurationError(
        f"arun returned a {type_name(value)}, not the answer text or None; "
        "the job has no result to record."
    )


class JobRunner:
    """Claim one job from a WorkQueue, run the agent on the job's session log, complete.

    sessions is the AbstractSessionStore every job's log is opened over,
    keyed by job_id. The runner saves nothing itself: a log opened on a store
    writes the store on every append, so a retried job opens the records its
    earlier attempt wrote. For a SimpleAgent, setting session_log makes the
    log its session and binds the agent's bus, so nothing more happens at
    run entry. The runner renews the lease at half of
    settings.limits.orchestration.claim_lease_seconds, read when it is built.

    Raises:
        ConfigurationError: When queue is not a WorkQueue, worker_id is not
            a non-empty str or sessions is not an AbstractSessionStore.
    """

    def __init__(
        self,
        queue: WorkQueue,
        *,
        worker_id: str,
        sessions: AbstractSessionStore,
    ) -> None:
        if not exact_isinstance(queue, WorkQueue):
            raise ConfigurationError(
                f"JobRunner takes queue as a WorkQueue; got {type_name(queue)}."
            )
        worker = exact_str(worker_id)
        if not worker:
            raise ConfigurationError("worker_id must be a non-empty string.")
        if not exact_isinstance(sessions, AbstractSessionStore):
            raise ConfigurationError(
                "JobRunner takes sessions as an AbstractSessionStore; "
                f"got {type_name(sessions)}."
            )
        self._queue = queue
        self._worker_id = worker
        self._sessions = sessions
        lease = float(settings.limits.orchestration.claim_lease_seconds)
        # Renew at half the lease so a slow turn cannot be reclaimed mid-work.
        self._renew_interval = max(0.05, lease / 2.0)

    async def run_one(
        self, agent: AbstractAgent, *, goal_key: str = "goal"
    ) -> Optional[JobRecord]:
        """Claim and run one job; return its record, or None when none was run.

        The agent runs on the job's log, opened over the store under job_id and
        set on agent.session_log, with resume=True: a crash retry continues
        the records the dead worker left while the log's last user turn has no
        final answer, appending no user turn; on a log whose last turn is
        answered, or with no user turn, the agent reads the goal as a plain
        arun does, so a retried job on a finished log plans again.

        The claim after WorkQueue.resume runs arun(ResumeInput(responses))
        with the record's answers in place of the goal. A run that returns
        NeedsInput parks the job on its requests. A PauseRefused from that
        claim parks it again on the requests it held, with the refusal as
        last_error, so the person answers again and the job does not fail.
        A crash after the answers were taken releases the job, and the next
        claim continues the log, running the answered calls again under
        their call ids. A crash between a resumed claim and the append of the
        answers drops them, so the next claim parks the job again and the
        person answers again.

        A succeeded run completes the job with the answer arun returned as
        the record's result; an arun that returns None completes it with no
        result, and one that returns anything other than text, None or
        NeedsInput completes it failed with a ConfigurationError naming the
        type. A typed FairlibError completes it failed, a
        PositionConflict from a log another writer overtook included; an
        unexpected exception releases the job for another attempt; and a
        lease lost while the agent ran, or stale when the job is completed,
        returns the record as the queue holds it. A cancel of run_one itself
        raises CancelledError, after a lease loss too. Before the agent runs, the
        runner waits the claimed record's restart_backoff_seconds, renewing
        the lease meanwhile; the queue writes 0.0 there after a resume.
        """
        job = await self._queue.claim(worker_id=self._worker_id)
        if job is None:
            return None
        token = exact_str(job.lease_token or "")
        if not token:
            raise ConfigurationError(
                f"claimed job '{job.job_id}' is missing a lease_token."
            )
        try:
            await self._queue.renew(
                job.job_id,
                worker_id=self._worker_id,
                lease_token=token,
            )
        except LeaseLostError:
            return None

        goal = job.payload.get(goal_key)
        if goal is None:
            finished = await self._queue.complete(
                job.job_id,
                succeeded=False,
                error=f"payload missing {goal_key!r}",
                worker_id=self._worker_id,
                lease_token=token,
            )
            return finished
        goal_text = exact_str(goal)

        lease_lost = asyncio.Event()
        work: Optional[asyncio.Task[Union[str, NeedsInput]]] = None
        renew_task: Optional[asyncio.Task[None]] = None
        answer: Optional[str] = None
        parked: Sequence[InputRequest] = ()
        refusal: Optional[str] = None
        settled_on_lease_loss = False
        try:
            work = asyncio.create_task(
                self._run_agent(job, goal_text, agent),
                name=f"arun-{job.job_id}",
            )
            renew_task = asyncio.create_task(
                self._renew_loop(job.job_id, token, work, lease_lost),
                name=f"renew-{job.job_id}",
            )
            outcome = await work
            if lease_lost.is_set():
                settled_on_lease_loss = True
                return await self._queue.get(job.job_id)
            if exact_isinstance(outcome, NeedsInput):
                parked = outcome.requests
            else:
                answer = _answer_text(outcome)
        except asyncio.CancelledError:
            # The renew loop cancels work on a lost lease: return the record,
            # do not complete. A cancel of this task itself, a shutdown or a
            # caller's timeout, propagates even after a lease loss.
            current = asyncio.current_task()
            if (
                lease_lost.is_set()
                and current is not None
                and current.cancelling() == 0
            ):
                settled_on_lease_loss = True
                return await self._queue.get(job.job_id)
            raise
        except LeaseLostError:
            raise
        except FairlibError as exc:
            error = f"{exception_type_name(exc)}: {exception_text(exc)}"
            if not (job.resumed and exact_isinstance(exc, PauseRefused)):
                # Typed failure is a result: complete failed, do not retry.
                return await self._held(
                    job.job_id,
                    self._queue.complete(
                        job.job_id,
                        succeeded=False,
                        error=error,
                        worker_id=self._worker_id,
                        lease_token=token,
                    ),
                )
            # A refused answer writes nothing, so the job waits on its requests.
            parked, refusal = job.requests, error
        except Exception as exc:
            # Unexpected crash: release back to pending for another attempt.
            return await self._held(
                job.job_id,
                self._queue.release(
                    job.job_id,
                    worker_id=self._worker_id,
                    lease_token=token,
                    error=exception_text(exc),
                ),
            )
        finally:
            if work is not None and not settled_on_lease_loss and not work.done():
                work.cancel()
            if renew_task is not None:
                renew_task.cancel()
                try:
                    await renew_task
                except asyncio.CancelledError:
                    pass
                except Exception as renew_exc:
                    logger.warning(
                        "renew task ended with error for job %s: %s",
                        job.job_id,
                        exception_text(renew_exc),
                    )

        if parked:
            return await self._held(
                job.job_id,
                self._queue.park(
                    job.job_id,
                    worker_id=self._worker_id,
                    lease_token=token,
                    requests=parked,
                    error=refusal,
                ),
            )
        return await self._held(
            job.job_id,
            self._queue.complete(
                job.job_id,
                succeeded=True,
                worker_id=self._worker_id,
                lease_token=token,
                result=answer,
            ),
        )

    async def _held(
        self, job_id: str, settle: Awaitable[JobRecord]
    ) -> Optional[JobRecord]:
        """The record settle returns, or the queue's record once the lease is lost."""
        try:
            return await settle
        except LeaseLostError:
            return await self._queue.get(job_id)

    async def _run_agent(
        self, job: JobRecord, goal_text: str, agent: AbstractAgent
    ) -> Union[str, NeedsInput]:
        # The queue decides the backoff and writes it on the record: a retry's
        # restart backoff, 0.0 on the claim that follows a resume.
        backoff = job.restart_backoff_seconds or 0.0
        if backoff > 0:
            await asyncio.sleep(backoff)

        # The job's session is its log over the store: a retried job opens
        # the records its earlier attempt wrote, and the agent continues a last
        # user turn with no final answer or plans the goal again, and the
        # claim after a resume continues the paused run with its answers.
        agent.session_log = await SessionLog.open(self._sessions, job.job_id)
        if job.resumed:
            return await agent.arun(ResumeInput(job.responses))
        return await agent.arun(goal_text, resume=True)

    async def _renew_loop(
        self,
        job_id: str,
        token: str,
        work: asyncio.Task,
        lease_lost: asyncio.Event,
    ) -> None:
        while True:
            await asyncio.sleep(self._renew_interval)
            try:
                await self._queue.renew(
                    job_id,
                    worker_id=self._worker_id,
                    lease_token=token,
                )
            except LeaseLostError:
                lease_lost.set()
                work.cancel()
                return
            except Exception as exc:
                lease_lost.set()
                logger.warning(
                    "renew failed for job %s; cancelling work: %s",
                    job_id,
                    exception_text(exc),
                )
                work.cancel()
                return
