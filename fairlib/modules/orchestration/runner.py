# <NOT_REVIEWED>
"""Orchestration runner: lease claim, session-store resume, CostBudget spend.

One runner claims a job, renews the lease while working, restores conversation
state from AbstractSessionRecordStore keyed by job_id, and settles model spend
through the agent's CostBudget. The answer a succeeded run returns is
completed onto the job, so the finished JobRecord and JobCompletedEvent carry
it.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Optional

from fairlib.core.errors import ConfigurationError, FairlibError, LeaseLostError
from fairlib.core.interfaces.agent import AbstractAgent
from fairlib.core.interfaces.orchestration import AbstractWorkQueue
from fairlib.core.limits import (
    exact_isinstance,
    exact_str,
    exception_text,
    exception_type_name,
    type_name,
)
from fairlib.core.session import AbstractSessionRecord, AbstractSessionRecordStore
from fairlib.core.session_records import NeedsInput
from fairlib.core.types import JobRecord, SessionStatus
from fairlib.modules.orchestration.limits import (
    backoff_for_attempt,
    orchestration_limits,
)

__all__ = ["CheckpointWorkRunner"]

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


class CheckpointWorkRunner:
    """Claim one leased job, resume session state, charge CostBudget, complete."""

    def __init__(
        self,
        queue: AbstractWorkQueue,
        *,
        worker_id: str,
        sessions: AbstractSessionRecordStore,
    ) -> None:
        worker = exact_str(worker_id)
        if not worker:
            raise ConfigurationError("worker_id must be a non-empty string.")
        self._queue = queue
        self._worker_id = worker
        self._sessions = sessions
        # The caps come from settings.limits.orchestration, read once here.
        self._limits = orchestration_limits()
        lease = float(self._limits.claim_lease_seconds)
        # Renew at half the lease so a slow turn cannot be reclaimed mid-work.
        self._renew_interval = max(0.05, lease / 2.0)

    async def run_one(
        self, agent: AbstractAgent, *, goal_key: str = "goal"
    ) -> Optional[JobRecord]:
        """Claim and run one job; return its record, or None when none was run.

        A succeeded run completes the job with the answer arun returned as
        the record's result; an arun that returns None completes it with no
        result, and one that returns anything other than text or None,
        NeedsInput included, completes it failed with a ConfigurationError
        naming the type. A typed FairlibError completes it failed, an
        unexpected exception releases it for another attempt, and a lost
        lease returns the record as the queue holds it.

        An agent whose session_log is None is refused with
        ConfigurationError before any job is claimed, since its run could
        not be saved and resumed. A retried job waits its restart backoff
        before the agent runs; a job claimed straight after resume does not.
        """
        if agent.session_log is None:
            raise ConfigurationError(
                f"{type_name(agent)}.session_log is None, so a job's run cannot "
                "be saved and resumed; give the agent a SessionLog before "
                "run_one claims a job for it."
            )
        job = await self._queue.claim(worker_id=self._worker_id)
        if job is None:
            return None
        token = exact_str(job.lease_token or "")
        if not token:
            raise ConfigurationError(
                f"claimed job '{job.job_id}' is missing a lease_token."
            )
        try:
            await self._queue.confirm_claim(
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
        work: Optional[asyncio.Task[str]] = None
        renew_task: Optional[asyncio.Task[None]] = None
        error: Optional[str] = None
        answer: Optional[str] = None
        succeeded = False
        settled_on_lease_loss = False
        try:
            work = asyncio.create_task(
                self._run_agent(job, goal_text, agent),
                name=f"arun-{job.job_id}",
            )
            renew_task = asyncio.create_task(
                self._renew_loop(
                    job.job_id, job.attempt, token, work, lease_lost, agent
                ),
                name=f"renew-{job.job_id}",
            )
            answer = _answer_text(await work)
            if lease_lost.is_set():
                settled_on_lease_loss = True
                return await self._queue.get(job.job_id)
            succeeded = True
        except asyncio.CancelledError:
            # Renew loop cancels work on LeaseLostError; do not complete.
            if lease_lost.is_set():
                settled_on_lease_loss = True
                return await self._queue.get(job.job_id)
            raise
        except LeaseLostError:
            raise
        except FairlibError as exc:
            # Typed failure is a result: complete failed, do not retry.
            error = f"{exception_type_name(exc)}: {exception_text(exc)}"
            await self._save_session_best_effort(
                job.job_id,
                agent,
                metadata={
                    "job_id": job.job_id,
                    "attempt": job.attempt,
                    "error": error,
                },
                status=SessionStatus.FAILED,
            )
            try:
                return await self._queue.complete(
                    job.job_id,
                    succeeded=False,
                    error=error,
                    worker_id=self._worker_id,
                    lease_token=token,
                )
            except LeaseLostError:
                return await self._queue.get(job.job_id)
        except Exception as exc:
            error = exception_text(exc)
            await self._save_session_best_effort(
                job.job_id,
                agent,
                metadata={
                    "job_id": job.job_id,
                    "attempt": job.attempt,
                    "error": error,
                },
                status=SessionStatus.INTERRUPTED,
            )
            # Unexpected crash: release back to pending for another attempt.
            try:
                return await self._queue.release(
                    job.job_id,
                    worker_id=self._worker_id,
                    lease_token=token,
                    error=error,
                )
            except LeaseLostError:
                return await self._queue.get(job.job_id)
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

        if succeeded:
            # The run's answer is the job's result. The final session save
            # is outside the work's try, so a save failure, typed or not,
            # never drops the answer or releases the job to run again: it is
            # logged and recorded on the finished job.
            error = await self._save_session_best_effort(
                job.job_id,
                agent,
                metadata={"job_id": job.job_id, "attempt": job.attempt},
                status=SessionStatus.COMPLETED,
            )
        try:
            return await self._queue.complete(
                job.job_id,
                succeeded=succeeded,
                error=error,
                worker_id=self._worker_id,
                lease_token=token,
                result=answer if succeeded else None,
            )
        except LeaseLostError:
            return await self._queue.get(job.job_id)

    async def _run_agent(
        self, job: JobRecord, goal_text: str, agent: AbstractAgent
    ) -> str:
        # A retried job waits out its restart backoff first; the claim that
        # follows a resume is no retry, so it runs at once.
        if job.attempt > 1 and not job.resumed:
            backoff = (
                float(job.restart_backoff_seconds)
                if job.restart_backoff_seconds is not None
                else backoff_for_attempt(self._limits, job.attempt)
            )
            if backoff > 0:
                await asyncio.sleep(backoff)

        resumed = False
        if await asyncio.to_thread(self._sessions.exists, job.job_id):
            record = await asyncio.to_thread(
                self._sessions.restore_agent, job.job_id, agent
            )
            resumed = bool(AbstractSessionRecord.checked_read_members(record).messages)

        await asyncio.to_thread(
            self._sessions.save_agent,
            job.job_id,
            agent,
            metadata={"job_id": job.job_id, "attempt": job.attempt},
            status=SessionStatus.RUNNING,
        )
        if resumed:
            outcome = await agent.arun(goal_text, resume=True)
        else:
            outcome = await agent.arun(goal_text)
        if isinstance(outcome, NeedsInput):
            raise ConfigurationError(
                f"{type_name(agent)}.arun returned NeedsInput for job "
                f"'{job.job_id}', and this runner holds no job waiting on input."
            )
        return outcome

    async def _save_session_best_effort(
        self,
        job_id: str,
        agent: AbstractAgent,
        *,
        metadata: dict,
        status: SessionStatus,
    ) -> Optional[str]:
        """Save the session; on failure log it and return its text, else None."""
        try:
            await asyncio.to_thread(
                self._sessions.save_agent,
                job_id,
                agent,
                metadata=metadata,
                status=status,
            )
        except Exception as save_exc:
            logger.exception(
                "session save failed for job %s: %s",
                job_id,
                exception_text(save_exc),
            )
            return (
                f"session save failed: {exception_type_name(save_exc)}: "
                f"{exception_text(save_exc)}"
            )
        return None

    async def _renew_loop(
        self,
        job_id: str,
        attempt: int,
        token: str,
        work: asyncio.Task,
        lease_lost: asyncio.Event,
        agent: AbstractAgent,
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
            try:
                await asyncio.to_thread(
                    self._sessions.save_agent,
                    job_id,
                    agent,
                    metadata={"job_id": job_id, "attempt": attempt},
                    status=SessionStatus.RUNNING,
                )
            except Exception as save_exc:
                logger.warning(
                    "periodic session save failed for job %s: %s",
                    job_id,
                    exception_text(save_exc),
                )
