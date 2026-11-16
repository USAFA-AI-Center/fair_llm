# <REVIEWED_APPROVED>
# demos/persistence/demo_orchestration_layer.py
"""
Grade a batch of cadet answers in the background with a work queue.

Overview:
    An instructor queues five cadet answers to grade and moves on. Two
    workers take jobs from the queue and grade them side by side, each job
    on its own session. Each grade checks one answer with the calculator.
    When the queue is empty, the instructor reads every grade back from the
    queue, and one budget shows what the whole batch cost. A worker that
    dies loses nothing: its lease runs out and another worker takes the job
    back (demo_work_queue shows a lost lease).

Teaches:
    - WorkQueue(FileJobStore(root)): jobs kept as files, so any number of
        worker processes on this host can share them
    - queue.enqueue(payload, job_id=): queue a job and return at once
    - JobRunner(queue, worker_id=, sessions=).run(agent): claim jobs one
        after another, run the agent on each goal, and store each answer as
        its job's result; until_empty=True returns once none is left
    - FileSessionStore: each job's session on disk, under the job's id
    - queue.list_jobs(): every job's status and result, read after the
        workers stop
    - CostBudget: one budget shared by every agent totals the batch's spend
    - JobClaimedEvent and JobCompletedEvent: the queue's events, printed
        as they fire

You will see:
    The five jobs queued. Each claim, with the worker that took it. Each
    calculator call, with the worker that made it. Each completed job with
    its grade. A grade table read from the queue: each cadet's answer, the
    grade (CORRECT, or INCORRECT with the right value) and the worker that
    graded it. The batch's total spend.

Prerequisites:
    - Packages: pip install "fair-llm[local]"
    - Hardware: a GPU with about 16 GB
    - Model: qwen25-7b; set FAIR_LLM_DEMO_MODEL to override

Run:
    python demos/persistence/demo_orchestration_layer.py
"""

from __future__ import annotations

import asyncio
import os
import tempfile
from pathlib import Path
from typing import Dict

from fairlib import (
    AgentEventBus,
    ChatModel,
    CostBudget,
    CostRates,
    FairlibEvent,
    FileJobStore,
    FileSessionStore,
    HuggingFaceAdapter,
    JobClaimedEvent,
    JobCompletedEvent,
    JobRunner,
    ReActPlanner,
    RoleDefinition,
    SimpleAgent,
    SimpleCalculatorTool,
    ToolCallPostEvent,
    ToolExecutor,
    ToolRegistry,
    WorkQueue,
)

MODEL_NAME = os.getenv("FAIR_LLM_DEMO_MODEL", "qwen25-7b")

# Each cadet's answer. Two of them are wrong.
ANSWERS = {
    "cadet-1": "6 * 7 + 8 = 50",
    "cadet-2": "12 * 12 = 154",
    "cadet-3": "45 / 9 = 5",
    "cadet-4": "17 + 26 = 43",
    "cadet-5": "9 * 8 - 10 = 72",
}

GRADER_ROLE = (
    "You grade cadet arithmetic. Check the cadet's answer with the calculator. "
    "Reply CORRECT, or INCORRECT and the right value."
)


def grading_job(answer: str) -> Dict[str, str]:
    """The payload of one grading job; JobRunner reads its goal."""
    return {"goal": f"A cadet wrote: {answer}. Grade it.", "answer": answer}


def show_queue_event(event: FairlibEvent) -> None:
    """Print a queue event with its fields."""
    print(f"  queue: {event}")


def build_grader(llm: ChatModel, budget: CostBudget, worker_id: str) -> SimpleAgent:
    """A grading agent for one worker, its calculator calls printed under the worker's name."""
    registry = ToolRegistry()
    registry.register_tool(SimpleCalculatorTool())
    planner = ReActPlanner(llm, registry)
    planner.prompt_builder.role_definition = RoleDefinition(GRADER_ROLE)
    agent = SimpleAgent(
        llm=llm,
        planner=planner,
        tool_executor=ToolExecutor(registry),
        max_steps=4,
        budget=budget,
    )

    def show_tool_call(event: ToolCallPostEvent) -> None:
        print(
            f"  [{worker_id}] {event.tool_name} {event.tool_input}: {event.observation}"
        )

    agent.events.subscribe(ToolCallPostEvent, show_tool_call)
    return agent


async def main() -> None:
    bus = AgentEventBus()
    bus.subscribe(JobClaimedEvent, show_queue_event)
    bus.subscribe(JobCompletedEvent, show_queue_event)

    budget = CostBudget(
        session_usd_ceiling=1.0,
        pricing=CostRates(
            usd_per_prompt_token=0.000001, usd_per_completion_token=0.000002
        ),
        estimated_completion_tokens=64,
    )

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        queue = WorkQueue(FileJobStore(root / "queue"))
        queue.bind_event_bus(bus)
        sessions = FileSessionStore(root / "sessions")

        # The instructor queues the batch and moves on.
        for job_id, answer in ANSWERS.items():
            await queue.enqueue(grading_job(answer), job_id=job_id)
        print(f"The instructor queued {len(ANSWERS)} answers to grade.")

        print(f"\nLoading {MODEL_NAME}...")
        llm = ChatModel(
            HuggingFaceAdapter(MODEL_NAME, do_sample=False), options={"max_tokens": 128}
        )

        # Two workers grade side by side. Here they share one process and one
        # GPU; a deployment runs each worker in its own process, with
        # runner.run(agent) and no until_empty, so it waits for new jobs.
        runner_a = JobRunner(queue, worker_id="worker-a", sessions=sessions)
        runner_b = JobRunner(queue, worker_id="worker-b", sessions=sessions)
        print("\nworker-a and worker-b start grading:")
        await asyncio.gather(
            runner_a.run(build_grader(llm, budget, "worker-a"), until_empty=True),
            runner_b.run(build_grader(llm, budget, "worker-b"), until_empty=True),
        )

        # The instructor reads every grade from the queue.
        print("\nGrades, read from the queue:")
        for job in sorted(await queue.list_jobs(), key=lambda record: record.job_id):
            print(f"  {job.job_id}: {job.payload['answer']}")
            print(f"    {job.result}  (graded by {job.worker_id})")

        print(f"\nThe whole batch cost ${budget.session_spent_usd:.6f}.")


if __name__ == "__main__":
    asyncio.run(main())
