# <NOT_REVIEWED>
"""
Resume a crashed job from a work queue, with spend tracked by a cost budget.

Overview:
    A calculator job is queued. The first worker claims it, and the host
    running it dies mid-job once the session holds its first step. A dead
    worker releases nothing, so the job stays claimed until its lease runs
    out. The next claim reclaims it, the job store sets aside a corrupt job
    file it meets, and a second worker opens the log the dead worker left and
    finishes the job. A last job is claimed by workers that die before
    running it, until its attempts are spent and it is dead-lettered.

Teaches:
    - WorkQueue(FileJobStore(root)): the queue fairlib drives over a job
        store that keeps each job record as a file, so workers in any
        number of processes on this host share it; bind_event_bus sends
        the queue's job events to a bus
    - JobRunner.run_one(agent): claims a job, renews its lease while the
        agent works, and runs the agent on the job's SessionLog opened over
        the session store, so a job claimed again continues the records the
        dead worker left
    - The claim lease (limits.orchestration.claim_lease_seconds): a claim no
        worker renews expires, and the next claim reclaims the job
        (JobReclaimedEvent, then JobRestartEvent)
    - max_attempts (limits.orchestration.max_attempts): a job reclaimed after
        its last attempt is marked failed (JobDeadLetterEvent)
    - JobQuarantinedEvent: a job file the store cannot read is moved into
        corrupt/ and the queue goes on to the next job; FileJobStore sends
        it to the bus given as events=
    - FileSessionStore: holds each job's session log on disk, written on
        every append; a later worker opens the same log by the job id
    - agent.transcript.messages: the resumed agent's messages, the restored
        ones first
    - CostBudget: passed to each agent, it totals the session's spend
    - JobClaimedEvent and JobCompletedEvent: each claim, and the answer

You will see:
    Every queue event as it fires, the session the dead worker left on disk,
    the resumed run's answer (50), the resumed agent's messages with the
    restored step first, the dead-lettered job's record, and the spend.

Prerequisites:
    - Packages: pip install "fair-llm[local]"
    - Hardware: a GPU with about 32 GB (the model is loaded twice)
    - Model: qwen25-7b; set FAIR_LLM_DEMO_MODEL to override

Run:
    python demos/persistence/demo_orchestration_layer.py
"""

from __future__ import annotations

import asyncio
import os
import tempfile
from pathlib import Path

from fairlib import (
    AgentEventBus,
    ChatModel,
    Commit,
    CostBudget,
    CostRates,
    FairlibEvent,
    FileJobStore,
    FileSessionStore,
    HuggingFaceAdapter,
    JobClaimedEvent,
    JobCompletedEvent,
    JobDeadLetterEvent,
    JobQuarantinedEvent,
    JobReclaimedEvent,
    JobRestartEvent,
    JobRunner,
    ReActPlanner,
    RoleDefinition,
    SafeCalculatorTool,
    SessionLog,
    SimpleAgent,
    ToolCallPostEvent,
    ToolExecutor,
    ToolRegistry,
    TranscriptView,
    WorkingMemory,
    WorkQueue,
    settings_overlay,
)

MODEL_NAME = os.getenv("FAIR_LLM_DEMO_MODEL", "qwen25-7b")

# A short lease, so a dead worker's claim expires within the demo.
LEASE_SECONDS = 0.5


def show_tool_call(event: ToolCallPostEvent) -> None:
    """Print each calculator call, so the arithmetic behind an answer is visible."""
    status = "ok" if event.succeeded else "failed"
    print(f"  [{event.tool_name}] {event.tool_input} -> {status}: {event.observation}")


def show_queue_event(event: FairlibEvent) -> None:
    """Print a queue event with its fields."""
    print(f"  queue: {event}")


def build_agent(budget: CostBudget) -> SimpleAgent:
    """Assemble a calculator agent whose model spend is charged to budget."""
    llm = ChatModel(
        HuggingFaceAdapter(MODEL_NAME, do_sample=False), options={"max_tokens": 128}
    )
    registry = ToolRegistry()
    registry.register_tool(SafeCalculatorTool())
    executor = ToolExecutor(registry)
    planner = ReActPlanner(llm, registry)
    planner.prompt_builder.role_definition = RoleDefinition(
        "You are a concise calculator assistant. Prefer the calculator tool."
    )
    agent = SimpleAgent(
        llm=llm,
        planner=planner,
        tool_executor=executor,
        memory=WorkingMemory(),
        max_steps=6,
        budget=budget,
    )
    agent.events.subscribe(ToolCallPostEvent, show_tool_call)
    return agent


async def main() -> None:
    bus = AgentEventBus()
    for event_type in (
        JobClaimedEvent,
        JobReclaimedEvent,
        JobRestartEvent,
        JobQuarantinedEvent,
        JobDeadLetterEvent,
        JobCompletedEvent,
    ):
        bus.subscribe(event_type, show_queue_event)

    budget = CostBudget(
        session_usd_ceiling=1.0,
        pricing=CostRates(
            usd_per_prompt_token=0.000001, usd_per_completion_token=0.000002
        ),
        estimated_completion_tokens=64,
        events=bus,
    )

    # The queue and the runners read their caps from settings.limits.orchestration
    # when they are built; the overlay sets them for this run.
    orchestration = {
        "limits.orchestration.claim_lease_seconds": LEASE_SECONDS,
        "limits.orchestration.max_attempts": 2,
        "limits.orchestration.base_backoff_seconds": 0.1,
        "limits.orchestration.max_backoff_seconds": 1.0,
    }
    with tempfile.TemporaryDirectory() as tmp, settings_overlay(orchestration):
        root = Path(tmp)
        queue = WorkQueue(FileJobStore(root / "queue", events=bus))
        queue.bind_event_bus(bus)
        sessions = FileSessionStore(root / "sessions")
        await queue.enqueue(
            {"goal": "Calculate 6 * 7, then add 8 to the result."},
            job_id="job-calc",
        )
        await queue.enqueue({"goal": "Calculate 3 * 4."}, job_id="job-extra")

        # worker-a claims job-calc and dies mid-job.
        print(f"Loading {MODEL_NAME} for worker-a...")
        agent_a = build_agent(budget)
        runner_a = JobRunner(queue, worker_id="worker-a", sessions=sessions)
        worker_a = asyncio.create_task(runner_a.run_one(agent_a))

        # The job's log writes the store on every append. The request lands
        # first; stop worker-a once the store also holds its first step (the
        # model's turn), the way a host can die mid-job: a dead worker
        # releases nothing.
        while not worker_a.done():
            await asyncio.sleep(0.1)
            records = await sessions.read("job-calc")
            if any(isinstance(r, Commit) and r.kind == "step" for r in records):
                worker_a.cancel()
                break
        try:
            await worker_a
        except asyncio.CancelledError:
            print("worker-a died mid-job.")

        held = await queue.get("job-calc")
        if held is not None:
            print(
                f"job-calc in the queue: status={held.status.value} "
                f"worker={held.worker_id} attempt={held.attempt}"
            )
        print("The session worker-a left on disk:")
        left_behind = await SessionLog.open(sessions, "job-calc")
        for message in TranscriptView(left_behind).messages:
            print(f"  [{message.role}] {message.text}")

        # A job file that is not JSON lands among the store's job files.
        broken = root / "queue" / "jobs" / "job-broken.json"
        broken.write_text("{not json", encoding="utf-8")
        print(f"\nWrote a corrupt job file: {broken.name}")

        # worker-b claims once worker-a's lease runs out.
        print(f"\nLoading {MODEL_NAME} for worker-b...")
        agent_b = build_agent(budget)
        runner_b = JobRunner(queue, worker_id="worker-b", sessions=sessions)
        await asyncio.sleep(LEASE_SECONDS + 0.1)
        print("worker-a's lease has run out; worker-b claims:")
        finished = await runner_b.run_one(agent_b)
        if finished is not None:
            print(
                f"job-calc finished: status={finished.status.value} "
                f"attempt={finished.attempt} result={finished.result}"
            )
        print("worker-b's agent messages (restored, then resumed):")
        for message in agent_b.transcript.messages:
            print(f"  [{message.role}] {message.text}")

        # Every worker that claims job-extra dies before running it.
        print("\njob-extra: each worker claims it and dies before running it.")
        for worker_id in ("worker-c", "worker-d", "worker-e"):
            print(f"{worker_id} claims:")
            claimed = await queue.claim(worker_id=worker_id)
            if claimed is None:
                print("  nothing left to claim")
                break
            await asyncio.sleep(LEASE_SECONDS + 0.1)

        dead = await queue.get("job-extra")
        if dead is not None:
            print(
                f"job-extra in the queue: status={dead.status.value} "
                f"attempt={dead.attempt} last_error={dead.last_error}"
            )

        print(f"\nCostBudget session_spent_usd={budget.session_spent_usd:.6f}")


if __name__ == "__main__":
    asyncio.run(main())
