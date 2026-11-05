# <NOT_REVIEWED>
"""
Write your own work queue by implementing AbstractWorkQueue, prove it, then run a job from it with CheckpointWorkRunner.

Overview:
    The demo writes InMemoryWorkQueue: one dict of job records in this
    process, with the bus bound by bind_event_bus, and runs the conformance
    suite over it. Then a calculator job is queued, and worker-slow claims
    it by hand and stalls until its lease runs out. CheckpointWorkRunner,
    as worker-a, then makes one claim, which takes the job back from
    worker-slow under a fresh lease token, runs one agent on it and
    completes it with the answer. When worker-slow comes back and renews
    its old lease, the queue raises LeaseLostError, and worker-slow
    catches it and stops.

Teaches:
    - AbstractWorkQueue: enqueue, claim, confirm_claim, renew, complete,
        release, park, resume, get and list_jobs, the ten coroutines every
        queue implements, and bind_event_bus, which attaches the bus its
        job events go to; the runner awaits them on its event loop and
        renews the lease beside the agent's run. park and resume hold a job
        WAITING on a person's answers; this demo's job never waits
    - JobRecord and JobStatus: the record the queue keeps per job; claim
        gives it a fresh lease_token and adds one to its attempt, except
        that the first claim after a resume charges nothing
    - WorkQueueCase and check_conformance: make builds a fresh queue for
        each check, and expire ends a live claim's lease as time would
    - LeaseLostError: the queue raises it for a lease token that is no
        longer the live claim, and a worker catches it by type and stops
    - CheckpointWorkRunner.run_one(agent): claims one job, confirms the
        claim, runs the agent on the payload's goal while renewing the
        lease, and completes the job with the answer as its result
    - FileSessionStore: the session store the runner opens the job's
        SessionLog over, keyed by job_id, so the run's records outlive the
        worker
    - limits.orchestration.claim_lease_seconds and max_attempts: the
        queue reads them from settings when it is built; settings_overlay
        shortens the lease for this run
    - JobClaimedEvent, JobReclaimedEvent, JobRestartEvent and
        JobCompletedEvent: the queue emits them on the bus bound to it

You will see:
    The suite's report: every check passed but attempts_dead_letter, not
    applicable since the settings' max_attempts is 0. Then every queue
    event as it fires, worker-slow's claim and its expiry, worker-a's claim
    on attempt 2 and the job's result (50), the finished record with both
    workers in its lineage, worker-slow's LeaseLostError, and the queue
    listed at the end.

Prerequisites:
    - Packages: pip install "fair-llm[local]"
    - Hardware: a GPU with about 16 GB
    - Model: qwen25-7b; set FAIR_LLM_DEMO_MODEL to override

Run:
    python demos/persistence/demo_work_queue.py
"""

import asyncio
import os
import tempfile
import time
import uuid
from dataclasses import replace
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

from fairlib import (
    AbstractWorkQueue,
    AgentEventBus,
    ChatModel,
    CheckpointWorkRunner,
    ConfigurationError,
    DuplicateJobError,
    FairlibEvent,
    FileSessionStore,
    HuggingFaceAdapter,
    InputRequest,
    InputResponse,
    JobClaimedEvent,
    JobCompletedEvent,
    JobDeadLetterEvent,
    JobParkedEvent,
    JobReclaimedEvent,
    JobRecord,
    JobReleasedEvent,
    JobRestartEvent,
    JobResumedEvent,
    JobStatus,
    LeaseLostError,
    ReActPlanner,
    SafeCalculatorTool,
    SimpleAgent,
    ToolExecutor,
    ToolRegistry,
    WorkingMemory,
    WorkQueueCase,
    check_conformance,
    settings,
    settings_overlay,
    strict_json_data,
)

MODEL_NAME = os.getenv("FAIR_LLM_DEMO_MODEL", "qwen25-7b")

# A short lease, so worker-slow's claim runs out within the demo.
LEASE_SECONDS = 1.0

GOAL = "Calculate 6 * 7, then add 8 to the result."


class InMemoryWorkQueue(AbstractWorkQueue):
    """A work queue kept in this process: one dict of job records.

    Nothing outlives the process, so it suits a single process; a durable
    queue keeps the same records in storage. No method awaits anything, so
    on one event loop each call runs to its end before the next begins,
    and the dict needs no lock. An expired lease is taken back when the
    next claim looks for work.
    """

    def __init__(self) -> None:
        limits = settings.limits.orchestration
        self.lease_seconds = float(limits.claim_lease_seconds)
        self.max_attempts = int(limits.max_attempts)
        # This queue waits the base backoff before every retry.
        self.retry_backoff_seconds = float(limits.base_backoff_seconds)
        self.events: Optional[AgentEventBus] = None
        self.jobs: Dict[str, JobRecord] = {}
        # When each live claim's lease runs out, on the monotonic clock.
        self.lease_ends: Dict[str, float] = {}

    def bind_event_bus(self, events: Optional[AgentEventBus]) -> None:
        self.events = events

    def _emit(self, event: FairlibEvent) -> None:
        """Send a job event to the bound bus; with no bus bound, emit nothing."""
        if self.events is not None:
            self.events.emit(event)

    async def enqueue(
        self, payload: Mapping[str, Any], *, job_id: Optional[str] = None
    ) -> JobRecord:
        if job_id is None:
            job_id = uuid.uuid4().hex
        if job_id in self.jobs:
            raise DuplicateJobError(
                f"job_id '{job_id}' is already in the queue.", job_id=job_id
            )
        # A payload must be JSON data, as a durable queue stores it.
        data = strict_json_data(dict(payload), what="enqueue payload")
        record = JobRecord(job_id=job_id, payload=data)
        self.jobs[job_id] = record
        return record

    async def claim(self, *, worker_id: str) -> Optional[JobRecord]:
        self._reclaim_expired()
        for job in self.jobs.values():
            if job.status is not JobStatus.PENDING:
                continue
            # The first claim after a resume charges no attempt.
            claimed = replace(
                job,
                status=JobStatus.CLAIMED,
                attempt=job.attempt if job.resumed else job.attempt + 1,
                worker_id=worker_id,
                lineage=job.lineage + (worker_id,),
                lease_token=uuid.uuid4().hex,
            )
            self.jobs[job.job_id] = claimed
            self.lease_ends[job.job_id] = time.monotonic() + self.lease_seconds
            self._emit(
                JobClaimedEvent(
                    job_id=claimed.job_id,
                    worker_id=worker_id,
                    attempt=claimed.attempt,
                )
            )
            return claimed
        return None

    async def confirm_claim(
        self, job_id: str, *, worker_id: str, lease_token: str
    ) -> None:
        self._live_claim(job_id, worker_id, lease_token)

    async def renew(self, job_id: str, *, worker_id: str, lease_token: str) -> None:
        self._live_claim(job_id, worker_id, lease_token)
        self.lease_ends[job_id] = time.monotonic() + self.lease_seconds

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
        if result is not None and not succeeded:
            raise ConfigurationError("a failed completion has no result.")
        if result is not None and not isinstance(result, str):
            raise ConfigurationError("a job's result is text or None.")
        job = self._live_claim(job_id, worker_id, lease_token)
        if succeeded:
            status = JobStatus.SUCCEEDED
        else:
            status = JobStatus.FAILED
        # A finished job drops its lease, the restart note its last claim
        # carried, and any questions and answers.
        finished = replace(
            job,
            status=status,
            last_error=error,
            lease_token=None,
            restart_reason=None,
            restart_backoff_seconds=None,
            result=result,
            requests=(),
            responses=(),
            resumed=False,
        )
        self.jobs[job_id] = finished
        del self.lease_ends[job_id]
        self._emit(
            JobCompletedEvent(
                job_id=job_id,
                worker_id=worker_id,
                attempt=finished.attempt,
                succeeded=succeeded,
                error=error,
                result=result,
            )
        )
        return finished

    async def release(
        self,
        job_id: str,
        *,
        worker_id: str,
        lease_token: str,
        error: Optional[str] = None,
    ) -> JobRecord:
        job = self._live_claim(job_id, worker_id, lease_token)
        self._emit(
            JobReleasedEvent(
                job_id=job_id,
                worker_id=worker_id,
                attempt=job.attempt,
                error=error,
            )
        )
        return self._back_to_pending(job, reason=error or "released")

    async def park(
        self,
        job_id: str,
        *,
        worker_id: str,
        lease_token: str,
        requests: Sequence[InputRequest],
    ) -> JobRecord:
        if isinstance(requests, str) or not requests:
            raise ConfigurationError("park needs at least one InputRequest.")
        if not all(isinstance(request, InputRequest) for request in requests):
            raise ConfigurationError("park takes InputRequest items only.")
        # An answer names its request by id, so each request needs its own.
        if len({request.request_id for request in requests}) != len(requests):
            raise ConfigurationError("park requests share a request_id.")
        job = self._live_claim(job_id, worker_id, lease_token)
        # A waiting job holds no lease, so no claim takes it until resume.
        waiting = replace(
            job,
            status=JobStatus.WAITING,
            worker_id=None,
            lease_token=None,
            restart_reason=None,
            restart_backoff_seconds=None,
            requests=tuple(requests),
            responses=(),
            resumed=False,
        )
        self.jobs[job_id] = waiting
        del self.lease_ends[job_id]
        self._emit(
            JobParkedEvent(
                job_id=job_id,
                worker_id=worker_id,
                attempt=job.attempt,
                request_count=len(requests),
            )
        )
        return waiting

    async def resume(
        self, job_id: str, responses: Sequence[InputResponse]
    ) -> JobRecord:
        job = self.jobs.get(job_id)
        if job is None or job.status is not JobStatus.WAITING:
            raise ConfigurationError(f"job '{job_id}' is not waiting on answers.")
        if isinstance(responses, str) or not responses:
            raise ConfigurationError("resume needs at least one InputResponse.")
        asked = {request.request_id for request in job.requests}
        for response in responses:
            if not isinstance(response, InputResponse):
                raise ConfigurationError("resume takes InputResponse items only.")
            if response.request_id not in asked:
                raise ConfigurationError(
                    f"job '{job_id}' was not asked request {response.request_id}."
                )
        pending = replace(
            job, status=JobStatus.PENDING, responses=tuple(responses), resumed=True
        )
        self.jobs[job_id] = pending
        self._emit(
            JobResumedEvent(
                job_id=job_id, attempt=job.attempt, response_count=len(responses)
            )
        )
        return pending

    async def get(self, job_id: str) -> Optional[JobRecord]:
        return self.jobs.get(job_id)

    async def list_jobs(
        self, *, status: Optional[JobStatus] = None
    ) -> Sequence[JobRecord]:
        listed: List[JobRecord] = []
        for job in self.jobs.values():
            if status is None or job.status is status:
                listed.append(job)
        return listed

    def _live_claim(self, job_id: str, worker_id: str, lease_token: str) -> JobRecord:
        """Return the job when this lease token is its live claim; raise LeaseLostError if not."""
        job = self.jobs.get(job_id)
        if job is None:
            raise LeaseLostError(f"job '{job_id}' is not in the queue.", job_id=job_id)
        if (
            job.status is not JobStatus.CLAIMED
            or job.worker_id != worker_id
            or job.lease_token != lease_token
        ):
            raise LeaseLostError(
                f"{worker_id}'s lease on job '{job_id}' is stale: the job is "
                f"{job.status.value}, claimed last by {job.worker_id} on "
                f"attempt {job.attempt}.",
                job_id=job_id,
            )
        return job

    def _reclaim_expired(self) -> None:
        """Take back every claim whose lease has run out."""
        now = time.monotonic()
        for job_id, lease_end in list(self.lease_ends.items()):
            if lease_end > now:
                continue
            job = self.jobs[job_id]
            self._emit(
                JobReclaimedEvent(
                    job_id=job_id,
                    previous_worker_id=job.worker_id,
                    attempt=job.attempt,
                )
            )
            self._back_to_pending(job, reason="lease expired")

    def _back_to_pending(self, job: JobRecord, *, reason: str) -> JobRecord:
        """Return a claimed job to pending, or fail it once its attempts are spent."""
        del self.lease_ends[job.job_id]
        if self.max_attempts > 0 and job.attempt >= self.max_attempts:
            failed = replace(
                job,
                status=JobStatus.FAILED,
                last_error=reason,
                lease_token=None,
                requests=(),
                responses=(),
                resumed=False,
            )
            self.jobs[job.job_id] = failed
            self._emit(
                JobDeadLetterEvent(
                    job_id=job.job_id, attempt=job.attempt, reason=reason
                )
            )
            return failed
        pending = replace(
            job,
            status=JobStatus.PENDING,
            worker_id=None,
            lease_token=None,
            restart_reason=reason,
            restart_backoff_seconds=self.retry_backoff_seconds,
            resumed=False,
        )
        self.jobs[job.job_id] = pending
        self._emit(
            JobRestartEvent(
                job_id=job.job_id,
                attempt=job.attempt,
                reason=reason,
                backoff_seconds=self.retry_backoff_seconds,
            )
        )
        return pending


def end_lease(queue: InMemoryWorkQueue, job_id: str) -> None:
    """End the lease of the live claim on job_id now, as time would."""
    queue.lease_ends[job_id] = time.monotonic()


def show_queue_event(event: FairlibEvent) -> None:
    """Print a queue event with its fields."""
    print(f"  queue: {event}")


def build_agent() -> SimpleAgent:
    """Assemble a calculator agent."""
    llm = ChatModel(
        HuggingFaceAdapter(MODEL_NAME, do_sample=False), options={"max_tokens": 256}
    )
    registry = ToolRegistry()
    registry.register_tool(SafeCalculatorTool())
    return SimpleAgent(
        llm,
        ReActPlanner(llm, registry),
        WorkingMemory(),
        tool_executor=ToolExecutor(registry),
        max_steps=6,
    )


def show_record(record: JobRecord) -> None:
    """Print the fields of one job record."""
    print(f"  job_id={record.job_id} status={record.status.value}")
    print(f"  attempt={record.attempt} worker_id={record.worker_id}")
    print(f"  lineage={record.lineage} lease_token={record.lease_token}")
    print(f"  result={record.result}")


async def main() -> None:
    print("--- The conformance suite over InMemoryWorkQueue ---")
    report = await check_conformance(
        WorkQueueCase(
            make=InMemoryWorkQueue,
            expire=end_lease,
            max_attempts=settings.limits.orchestration.max_attempts,
        )
    )
    print(report.render())

    bus = AgentEventBus()
    for event_type in (
        JobClaimedEvent,
        JobReclaimedEvent,
        JobRestartEvent,
        JobReleasedEvent,
        JobDeadLetterEvent,
        JobCompletedEvent,
    ):
        bus.subscribe(event_type, show_queue_event)

    print(f"\nLoading {MODEL_NAME} via the HuggingFaceAdapter...")
    agent = build_agent()

    # The queue and the runner read limits.orchestration when they are
    # built; the overlay shortens the lease for this run.
    overlay = {"limits.orchestration.claim_lease_seconds": LEASE_SECONDS}
    with tempfile.TemporaryDirectory() as tmp, settings_overlay(overlay):
        queue = InMemoryWorkQueue()
        queue.bind_event_bus(bus)
        sessions = FileSessionStore(Path(tmp) / "sessions")
        await queue.enqueue({"goal": GOAL}, job_id="job-calc")
        print(f"\nQueued job-calc: {GOAL}")

        print("\nworker-slow claims the job by hand:")
        slow_claim = await queue.claim(worker_id="worker-slow")
        if slow_claim is None or slow_claim.lease_token is None:
            print("  nothing to claim")
            return
        slow_token = slow_claim.lease_token
        print(f"  worker-slow holds lease_token {slow_token}")
        print(f"worker-slow stalls for longer than the {LEASE_SECONDS}s lease.")
        await asyncio.sleep(LEASE_SECONDS + 0.5)

        held = await queue.get("job-calc")
        if held is not None:
            print("job-calc after its lease ran out; the next claim takes it back:")
            show_record(held)

        print("\nworker-a runs one job through CheckpointWorkRunner:")
        runner = CheckpointWorkRunner(queue, worker_id="worker-a", sessions=sessions)
        finished = await runner.run_one(agent)
        if finished is not None:
            print("The record run_one returned:")
            show_record(finished)

        print("\nworker-slow comes back and renews its old lease:")
        try:
            await queue.renew(
                "job-calc", worker_id="worker-slow", lease_token=slow_token
            )
            print("  the renew was accepted")
        except LeaseLostError as exc:
            print(f"  LeaseLostError for {exc.job_id}: {exc}")
            print("  worker-slow stops; the job is not its to finish.")

        print("\nThe queue, listed:")
        for job in await queue.list_jobs():
            show_record(job)


if __name__ == "__main__":
    asyncio.run(main())
