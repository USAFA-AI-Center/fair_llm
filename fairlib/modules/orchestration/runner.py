"""Orchestration runner: lease claim, session-store resume, CostBudget spend.

One runner claims a job, renews the lease while working, restores conversation
state from AbstractSessionStore keyed by job_id, and settles model spend
through the agent's bound CostBudget.
"""

from __future__ import annotations

import asyncio
import logging
from typing import TYPE_CHECKING, Optional

from fairlib.core.base_agent import BaseAgent
from fairlib.core.errors import ConfigurationError, FairlibError, LeaseLostError
from fairlib.core.interfaces.orchestration import (
    AbstractWorkQueue,
    JobRecord,
    OrchestrationLimits,
)
from fairlib.core.interfaces.session import AbstractSessionStore
from fairlib.core.limits import exact_str, exception_text, exception_type_name
from fairlib.core.session import SessionStatus
from fairlib.modules.orchestration.limits import resolve_orchestration_limits

if TYPE_CHECKING:
    from fairlib.core.interfaces.event_bus import AbstractEventBus

__all__ = ["CheckpointWorkRunner"]

logger = logging.getLogger(__name__)


def _agent_history_len(agent: BaseAgent) -> int:
    memory = getattr(agent, "memory", None)
    history = getattr(memory, "history", None)
    if isinstance(history, list):
        return len(history)
    return 0


class CheckpointWorkRunner:
    """Claim one leased job, resume session state, charge CostBudget, complete."""

    def __init__(
        self,
        queue: AbstractWorkQueue,
        *,
        worker_id: str,
        sessions: AbstractSessionStore,
        limits: Optional[OrchestrationLimits] = None,
        events: Optional["AbstractEventBus"] = None,
    ) -> None:
        worker = exact_str(worker_id)
        if not worker:
            raise ConfigurationError("worker_id must be a non-empty string.")
        self._queue = queue
        self._worker_id = worker
        self._sessions = sessions
        self._limits = resolve_orchestration_limits(limits)
        self._events = events
        lease = float(self._limits.claim_lease_seconds)
        # Renew at half the lease so a slow turn cannot be reclaimed mid-work.
        self._renew_interval = max(0.05, lease / 2.0)

    async def run_one(
        self, agent: BaseAgent, *, goal_key: str = "goal"
    ) -> Optional[JobRecord]:
        job = await asyncio.to_thread(self._queue.claim, worker_id=self._worker_id)
        if job is None:
            return None
        token = exact_str(job.lease_token or "")
        if not token:
            raise ConfigurationError(
                f"claimed job '{job.job_id}' is missing a lease_token."
            )
        try:
            await asyncio.to_thread(
                self._queue.confirm_claim,
                job.job_id,
                worker_id=self._worker_id,
                lease_token=token,
            )
        except LeaseLostError:
            return None

        if job.attempt > 1:
            backoff = (
                float(job.restart_backoff_seconds)
                if job.restart_backoff_seconds is not None
                else self._limits.backoff_for_attempt(job.attempt)
            )
            if backoff > 0:
                await asyncio.sleep(backoff)

        resumed = False
        if await asyncio.to_thread(self._sessions.exists, job.job_id):
            await asyncio.to_thread(self._sessions.restore_agent, job.job_id, agent)
            resumed = _agent_history_len(agent) > 0

        goal = job.payload.get(goal_key)
        if goal is None:
            finished = await asyncio.to_thread(
                self._queue.complete,
                job.job_id,
                succeeded=False,
                error=f"payload missing {goal_key!r}",
                worker_id=self._worker_id,
                lease_token=token,
            )
            return finished
        goal_text = exact_str(goal)

        await asyncio.to_thread(
            self._sessions.save_agent,
            job.job_id,
            agent,
            metadata={"job_id": job.job_id, "attempt": job.attempt},
            status=SessionStatus.RUNNING,
        )

        if resumed:
            work = asyncio.create_task(
                agent.arun(goal_text, resume=True),  # type: ignore[call-arg]
                name=f"arun-{job.job_id}",
            )
        else:
            work = asyncio.create_task(agent.arun(goal_text), name=f"arun-{job.job_id}")
        lease_lost = asyncio.Event()
        renew_task = asyncio.create_task(
            self._renew_loop(job.job_id, token, work, lease_lost, agent),
            name=f"renew-{job.job_id}",
        )
        error: Optional[str] = None
        succeeded = False
        settled_on_lease_loss = False
        try:
            await work
            await asyncio.to_thread(
                self._sessions.save_agent,
                job.job_id,
                agent,
                metadata={"job_id": job.job_id, "attempt": job.attempt},
                status=SessionStatus.COMPLETED,
            )
            succeeded = True
        except asyncio.CancelledError:
            # Renew loop cancels work on LeaseLostError; do not complete.
            if lease_lost.is_set():
                settled_on_lease_loss = True
                return await asyncio.to_thread(self._queue.get, job.job_id)
            raise
        except LeaseLostError as exc:
            error = exception_text(exc)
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
                return await asyncio.to_thread(
                    self._queue.complete,
                    job.job_id,
                    succeeded=False,
                    error=error,
                    worker_id=self._worker_id,
                    lease_token=token,
                )
            except LeaseLostError:
                return await asyncio.to_thread(self._queue.get, job.job_id)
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
                return await asyncio.to_thread(
                    self._queue.release,
                    job.job_id,
                    worker_id=self._worker_id,
                    lease_token=token,
                    error=error,
                )
            except LeaseLostError:
                return await asyncio.to_thread(self._queue.get, job.job_id)
        finally:
            if not settled_on_lease_loss and not work.done():
                work.cancel()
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

        try:
            return await asyncio.to_thread(
                self._queue.complete,
                job.job_id,
                succeeded=succeeded,
                error=error,
                worker_id=self._worker_id,
                lease_token=token,
            )
        except LeaseLostError:
            return await asyncio.to_thread(self._queue.get, job.job_id)

    async def _save_session_best_effort(
        self,
        job_id: str,
        agent: BaseAgent,
        *,
        metadata: dict,
        status: SessionStatus,
    ) -> None:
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

    async def _renew_loop(
        self,
        job_id: str,
        token: str,
        work: asyncio.Task,
        lease_lost: asyncio.Event,
        agent: BaseAgent,
    ) -> None:
        while True:
            await asyncio.sleep(self._renew_interval)
            try:
                await asyncio.to_thread(
                    self._queue.renew,
                    job_id,
                    worker_id=self._worker_id,
                    lease_token=token,
                )
            except LeaseLostError:
                lease_lost.set()
                work.cancel()
                return
            except Exception as exc:
                # Do not cancel work or replace the run outcome; stop renewing
                # and let complete/release settle the claim.
                logger.warning(
                    "renew failed for job %s (continuing work): %s",
                    job_id,
                    exception_text(exc),
                )
                return
            try:
                await asyncio.to_thread(
                    self._sessions.save_agent,
                    job_id,
                    agent,
                    metadata={"job_id": job_id},
                    status=SessionStatus.RUNNING,
                )
            except Exception as save_exc:
                logger.warning(
                    "periodic session save failed for job %s: %s",
                    job_id,
                    exception_text(save_exc),
                )
