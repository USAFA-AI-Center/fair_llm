# <NOT_REVIEWED>
"""
Write your own job store by implementing AbstractJobStore, prove it, then run a job from it with JobRunner.

Overview:
    The demo writes InMemoryJobStore, one dict of job records standing in
    for a database table, and runs the job store conformance suite over it.
    Then WorkQueue drives it: a calculator job is queued, and worker-slow
    claims it by hand and stalls until its lease runs out. JobRunner, as
    worker-a, then makes one claim, which takes the job back from
    worker-slow under a fresh lease token, runs one agent on it and
    completes it with the answer. When worker-slow comes back and renews
    its old lease, the queue raises LeaseLostError, and worker-slow
    catches it and stops. Last, a second job runs on an agent whose
    authorizer asks a person before each tool call: with nobody there, the
    run pauses and the runner parks the job, the person's answer goes in
    through queue.resume, and the next claim carries the run on.

Teaches:
    - AbstractJobStore: add, get, list_jobs and swap, the four coroutines
        a job store implements. It holds each JobRecord as given and judges
        nothing; swap writes a record only at the revision named and
        refuses any other with JobConflict, the compare-and-set that lets
        many workers share one store
    - JobStoreCase and check_conformance: make builds a fresh store for
        each check, and the report says which duty a store breaks
    - WorkQueue(store): the queue fairlib drives over any job store. It
        owns the lease, the attempts, the restart backoff, the dead letter
        and every job event; bind_event_bus sends the events to a bus
    - JobRecord and JobStatus: the record kept per job; a claim gives it a
        fresh lease_token, adds one to its attempt and one to its revision
    - LeaseLostError: the queue raises it for a lease token that is no
        longer the live claim, and a worker catches it by type and stops
    - JobRunner.run_one(agent): claims one job, runs the agent on the
        payload's goal while renewing the lease, and completes the job with
        the answer as its result; a retried job first waits the restart
        backoff the queue wrote on its record
    - FileSessionStore: the session store the runner opens the job's
        SessionLog over, keyed by job_id, so the run's records outlive the
        worker
    - limits.orchestration.claim_lease_seconds: the queue and the runner
        read it from settings when they are built; settings_overlay
        shortens the lease for this run
    - JobClaimedEvent, JobReclaimedEvent, JobRestartEvent and
        JobCompletedEvent: the queue emits them on the bus bound to it
    - A job that waits for a person: when arun returns NeedsInput, run_one
        parks the job WAITING with the requests on its record;
        queue.resume(job_id, answers) puts it back in line, and the claim
        after it runs arun(ResumeInput(answers)), charging no attempt
    - JobParkedEvent and JobResumedEvent: the queue emits them on a park
        and a resume

You will see:
    The suite's report, every check passed. Then every queue event as it
    fires, worker-slow's claim and its expiry, worker-a's claim on attempt
    2 and the job's result (50), the finished record with both workers in
    its lineage, worker-slow's LeaseLostError, then job-ask waiting on each
    question the authorizer asked, finishing on attempt 1 once every answer
    is in, and the store listed at the end.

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
from pathlib import Path
from typing import Dict, Optional, Sequence

from fairlib import (
    AbstractJobStore,
    AgentEventBus,
    Ask,
    AuthorizationRequest,
    Authorizer,
    ChatModel,
    Decision,
    DuplicateJobError,
    FairlibEvent,
    FileSessionStore,
    HuggingFaceAdapter,
    InputResponse,
    JobClaimedEvent,
    JobCompletedEvent,
    JobConflict,
    JobDeadLetterEvent,
    JobParkedEvent,
    JobReclaimedEvent,
    JobRecord,
    JobRestartEvent,
    JobResumedEvent,
    JobRunner,
    JobStatus,
    JobStoreCase,
    LeaseLostError,
    LocalWorkspace,
    ReActPlanner,
    SafeCalculatorTool,
    SecurityManager,
    SimpleAgent,
    ToolExecutor,
    ToolRegistry,
    WorkQueue,
    check_conformance,
    settings_overlay,
)

MODEL_NAME = os.getenv("FAIR_LLM_DEMO_MODEL", "qwen25-7b")

# A short lease, so worker-slow's claim runs out within the demo.
LEASE_SECONDS = 1.0

GOAL = "Calculate 6 * 7, then add 8 to the result."


class InMemoryJobStore(AbstractJobStore):
    """Job records kept in this process: one dict, standing in for a table.

    Nothing outlives the process, so it suits a single process; a store
    shared by several hosts keeps the same records in a database. No method
    awaits anything, so on one event loop each call runs to its end before
    the next begins, and each swap is atomic.
    """

    def __init__(self) -> None:
        self.records: Dict[str, JobRecord] = {}

    async def add(self, record: JobRecord) -> None:
        # In a database: an INSERT the job_id's primary key refuses twice.
        if record.job_id in self.records:
            raise DuplicateJobError(
                f"job {record.job_id!r} is held already.", job_id=record.job_id
            )
        self.records[record.job_id] = record

    async def get(self, job_id: str) -> Optional[JobRecord]:
        return self.records.get(job_id)

    async def list_jobs(
        self, *, status: Optional[JobStatus] = None
    ) -> Sequence[JobRecord]:
        return [
            record
            for record in self.records.values()
            if status is None or record.status is status
        ]

    async def swap(self, record: JobRecord, *, revision: int) -> None:
        # In a database: UPDATE ... WHERE job_id = ? AND revision = ?, where
        # no row updated is the conflict.
        held = self.records.get(record.job_id)
        if held is None or held.revision != revision:
            raise JobConflict(record.job_id, revision)
        self.records[record.job_id] = record


class AskFirst(Authorizer):
    """Asks a person before every tool call."""

    name = "ask-first"

    async def authorize(self, request: AuthorizationRequest) -> Decision:
        return Ask(f"May {request.tool_name} run on {request.tool_input}?")


def show_queue_event(event: FairlibEvent) -> None:
    """Print a queue event with its fields."""
    print(f"  queue: {event}")


def build_agent(
    llm: ChatModel, security: Optional[SecurityManager] = None
) -> SimpleAgent:
    """Assemble a calculator agent, its tool calls checked by security."""
    registry = ToolRegistry()
    registry.register_tool(SafeCalculatorTool())
    return SimpleAgent(
        llm,
        ReActPlanner(llm, registry),
        tool_executor=ToolExecutor(registry, security),
        max_steps=6,
    )


def show_record(record: JobRecord) -> None:
    """Print the fields of one job record."""
    print(f"  job_id={record.job_id} status={record.status.value}")
    print(f"  attempt={record.attempt} worker_id={record.worker_id}")
    print(f"  lineage={record.lineage} lease_token={record.lease_token}")
    print(f"  revision={record.revision} result={record.result}")


async def main() -> None:
    print("--- The conformance suite over InMemoryJobStore ---")
    report = await check_conformance(JobStoreCase(make=InMemoryJobStore))
    print(report.render())

    bus = AgentEventBus()
    for event_type in (
        JobClaimedEvent,
        JobReclaimedEvent,
        JobRestartEvent,
        JobDeadLetterEvent,
        JobCompletedEvent,
        JobParkedEvent,
        JobResumedEvent,
    ):
        bus.subscribe(event_type, show_queue_event)

    print(f"\nLoading {MODEL_NAME} via the HuggingFaceAdapter...")
    llm = ChatModel(
        HuggingFaceAdapter(MODEL_NAME, do_sample=False), options={"max_tokens": 256}
    )
    agent = build_agent(llm)

    # The queue and the runner read limits.orchestration when they are
    # built; the overlay shortens the lease for this run.
    overlay = {"limits.orchestration.claim_lease_seconds": LEASE_SECONDS}
    with tempfile.TemporaryDirectory() as tmp, settings_overlay(overlay):
        store = InMemoryJobStore()
        queue = WorkQueue(store)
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

        print("\nworker-a runs one job through JobRunner:")
        runner = JobRunner(queue, worker_id="worker-a", sessions=sessions)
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

        print("\njob-ask runs on an agent that asks a person before each call:")
        # No input channel is set, so nobody answers at once and the run pauses.
        security = SecurityManager(LocalWorkspace(), authorizers=[AskFirst()])
        asking_agent = build_agent(llm, security)
        await queue.enqueue({"goal": GOAL}, job_id="job-ask")
        record = await runner.run_one(asking_agent)
        while record is not None and record.status is JobStatus.WAITING:
            for request in record.requests:
                print(f"  job-ask waits on: {request.prompt}")
            print("  The person says yes, and queue.resume puts the job back in line.")
            answers = [
                InputResponse(request.request_id, allowed=True)
                for request in record.requests
            ]
            await queue.resume("job-ask", answers)
            record = await runner.run_one(asking_agent)
        if record is not None:
            print("The record run_one returned:")
            show_record(record)

        print("\nThe store, listed:")
        for record in await store.list_jobs():
            show_record(record)


if __name__ == "__main__":
    asyncio.run(main())
