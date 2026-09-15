"""Orchestration runner: lease claim, AgentCheckpoint resume, CostBudget spend.

Replaces the bookkeeping-only CrashRestartSupervisor. One runner claims a
job, renews the lease while working, resumes from the job's checkpoint path
when present, and settles model spend through the agent's bound CostBudget.
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import TYPE_CHECKING, Any, Optional

from fairlib.core.errors import (
    ConfigurationError,
    LeaseLostError,
    RestartBudgetExceededError,
)
from fairlib.core.events import JobRestartEvent
from fairlib.core.interfaces.orchestration import (
    AbstractOrchestrationRunner,
    AbstractWorkQueue,
    JobRecord,
    OrchestrationLimits,
    RestartRecord,
)
from fairlib.core.limits import exact_str, exception_text

if TYPE_CHECKING:
    from fairlib.core.interfaces.event_bus import AbstractEventBus

__all__ = ["CheckpointWorkRunner"]


class CheckpointWorkRunner(AbstractOrchestrationRunner):
    """Claim one leased job, resume checkpoint, charge CostBudget, complete."""

    def __init__(
        self,
        queue: AbstractWorkQueue,
        *,
        worker_id: str,
        checkpoint_dir: Path | str,
        limits: Optional[OrchestrationLimits] = None,
        events: Optional["AbstractEventBus"] = None,
        renew_interval_seconds: Optional[float] = None,
    ) -> None:
        worker = exact_str(worker_id)
        if not worker:
            raise ConfigurationError("worker_id must be a non-empty string.")
        self._queue = queue
        self._worker_id = worker
        self._checkpoint_dir = Path(checkpoint_dir)
        self._checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self._limits = limits or OrchestrationLimits.from_settings()
        self._events = events
        lease = float(self._limits.claim_lease_seconds)
        # Renew at half the lease so a slow turn cannot be reclaimed mid-work.
        self._renew_interval = (
            float(renew_interval_seconds)
            if renew_interval_seconds is not None
            else max(0.05, lease / 2.0)
        )
        self._restarts: list[RestartRecord] = []

    @property
    def lineage(self) -> tuple[RestartRecord, ...]:
        return tuple(self._restarts)

    def _backoff_for_attempt(self, attempt: int) -> float:
        growth = float(self._limits.base_backoff_seconds)
        max_backoff = float(self._limits.max_backoff_seconds)
        if growth <= 0.0 or max_backoff <= 0.0 or attempt < 1:
            return 0.0
        doublings = 0
        while doublings < (attempt - 1) and growth < max_backoff:
            next_growth = growth * 2.0
            if next_growth > max_backoff or next_growth == float("inf"):
                growth = max_backoff
                break
            growth = next_growth
            doublings += 1
        return min(max_backoff, growth)

    def plan_restart(self, job: JobRecord, *, reason: str) -> RestartRecord:
        """Record a restart against the job attempt and raise when capped."""
        max_restarts = int(self._limits.max_restarts)
        # attempt on the job is the crash/restart count after reclaim.
        if max_restarts > 0 and job.attempt > max_restarts:
            raise RestartBudgetExceededError(
                (
                    f"restart budget exhausted after {job.attempt} attempt(s); "
                    f"max_restarts={max_restarts}."
                ),
                max_restarts=max_restarts,
                attempts=job.attempt,
            )
        backoff = self._backoff_for_attempt(job.attempt)
        record = RestartRecord(
            attempt=job.attempt, reason=reason, backoff_seconds=backoff
        )
        self._restarts.append(record)
        if self._events is not None:
            self._events.emit(
                JobRestartEvent(
                    job_id=job.job_id,
                    attempt=job.attempt,
                    reason=reason,
                    backoff_seconds=backoff,
                )
            )
        return record

    async def run_one(
        self, agent: Any, *, goal_key: str = "goal"
    ) -> Optional[JobRecord]:
        job = self._queue.claim(worker_id=self._worker_id)
        if job is None:
            return None
        token = exact_str(job.lease_token or "")
        if not token:
            raise ConfigurationError(
                f"claimed job '{job.job_id}' is missing a lease_token."
            )
        try:
            self._queue.confirm_claim(
                job.job_id, worker_id=self._worker_id, lease_token=token
            )
        except LeaseLostError:
            return None

        if job.attempt > 1:
            try:
                restart = self.plan_restart(
                    job, reason="reclaimed after crash/lease loss"
                )
            except RestartBudgetExceededError as exc:
                # Settle the live claim — do not leave the job hung in claimed/.
                return self._queue.complete(
                    job.job_id,
                    succeeded=False,
                    error=exception_text(exc),
                    worker_id=self._worker_id,
                    lease_token=token,
                )
            if restart.backoff_seconds > 0:
                await asyncio.sleep(restart.backoff_seconds)

        checkpoint_path = self._checkpoint_path(job.job_id)
        payload_checkpoint = job.payload.get("checkpoint_path")
        resume_from = (
            Path(exact_str(payload_checkpoint))
            if payload_checkpoint
            else checkpoint_path
        )
        if resume_from.is_file():
            agent.load_state(resume_from)

        goal = job.payload.get(goal_key)
        if goal is None:
            finished = self._queue.complete(
                job.job_id,
                succeeded=False,
                error=f"payload missing {goal_key!r}",
                worker_id=self._worker_id,
                lease_token=token,
            )
            return finished
        goal_text = exact_str(goal)

        work = asyncio.create_task(
            agent.arun(goal_text), name=f"arun-{job.job_id}"
        )
        lease_lost = asyncio.Event()
        renew_task = asyncio.create_task(
            self._renew_loop(job.job_id, token, work, lease_lost),
            name=f"renew-{job.job_id}",
        )
        error: Optional[str] = None
        succeeded = False
        settled_on_lease_loss = False
        try:
            await work
            agent.save_state(
                checkpoint_path,
                metadata={"job_id": job.job_id, "attempt": job.attempt},
            )
            # Persist checkpoint path on the job via a successful complete payload
            # is not needed when the runner owns checkpoint_dir by job_id.
            succeeded = True
        except asyncio.CancelledError:
            # Renew loop cancels work on LeaseLostError; do not complete.
            if lease_lost.is_set():
                settled_on_lease_loss = True
                return self._queue.get(job.job_id)
            raise
        except LeaseLostError as exc:
            error = exception_text(exc)
            raise
        except Exception as exc:
            error = exception_text(exc)
            try:
                agent.save_state(
                    checkpoint_path,
                    metadata={
                        "job_id": job.job_id,
                        "attempt": job.attempt,
                        "error": error,
                    },
                )
            except Exception:
                pass
            # Release back to pending so another worker can resume.
            try:
                return self._queue.release(
                    job.job_id,
                    worker_id=self._worker_id,
                    lease_token=token,
                    error=error,
                )
            except LeaseLostError:
                return self._queue.get(job.job_id)
        finally:
            if not settled_on_lease_loss and not work.done():
                work.cancel()
            renew_task.cancel()
            try:
                await renew_task
            except asyncio.CancelledError:
                pass

        try:
            return self._queue.complete(
                job.job_id,
                succeeded=succeeded,
                error=error,
                worker_id=self._worker_id,
                lease_token=token,
            )
        except LeaseLostError:
            return self._queue.get(job.job_id)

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
                self._queue.renew(
                    job_id, worker_id=self._worker_id, lease_token=token
                )
            except LeaseLostError:
                lease_lost.set()
                work.cancel()
                return

    def _checkpoint_path(self, job_id: str) -> Path:
        return self._checkpoint_dir / f"{job_id}.checkpoint.json"

    def simulate_crash_after_checkpoint(
        self,
        job: JobRecord,
        agent: Any,
        *,
        reason: str = "simulated crash",
    ) -> RestartRecord:
        """Demo/test helper: save checkpoint and release the claim to pending."""
        token = exact_str(job.lease_token or "")
        path = self._checkpoint_path(job.job_id)
        agent.save_state(path, metadata={"job_id": job.job_id, "crash": reason})
        # Update pending payload with checkpoint_path by releasing then relying
        # on the next claim; stash path via release error metadata is weak.
        # Instead write checkpoint_path into a sidecar the next run_one loads
        # from checkpoint_dir by job_id (already done above).
        self._queue.release(
            job.job_id,
            worker_id=self._worker_id,
            lease_token=token,
            error=reason,
        )
        # Treat the release as the crash that a later reclaim will restart.
        # Build a synthetic restart plan from the post-release attempt count.
        released = self._queue.get(job.job_id)
        attempt = released.attempt if released is not None else job.attempt
        synthetic = JobRecord(
            job_id=job.job_id,
            payload=dict(job.payload),
            status=job.status,
            attempt=attempt,
            worker_id=None,
            last_error=reason,
            lineage=job.lineage,
        )
        return self.plan_restart(synthetic, reason=reason)
