# <NOT_REVIEWED>
"""
Resume a crashed job from a work queue, with spend tracked by a cost budget.

Overview:
    A calculator job is queued. The first runner claims it and its agent
    crashes mid-run, so the job is released for a restart. A second runner
    claims it again, restores the saved conversation and finishes it.

Teaches:
    - FileWorkQueue and CheckpointWorkRunner: run_one claims a job, releases
        it when the agent crashes, and resumes it on the next claim
    - JsonSessionStore: holds the conversation the resumed run restores
    - CostBudget: bound to the model, it totals the session's spend
    - JobRestartEvent and JobCompletedEvent: the queue's record of the restart
        and of the answer

You will see:
    The released job and its restart event, the resumed run's calculator call,
    the answer from both the job record and JobCompletedEvent, and the spend.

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
from typing import Any, Optional, Union

from fairlib import (
    AgentEventBus,
    CheckpointWorkRunner,
    CostBudget,
    CostRates,
    FileWorkQueue,
    HuggingFaceAdapter,
    JobClaimedEvent,
    JobCompletedEvent,
    JobReleasedEvent,
    JobRestartEvent,
    JsonSessionStore,
    Message,
    ReActPlanner,
    RoleDefinition,
    SafeCalculatorTool,
    SimpleAgent,
    ToolCallPostEvent,
    ToolExecutor,
    ToolRegistry,
    WorkingMemory,
    settings_overlay,
)

MODEL_NAME = os.getenv("FAIR_LLM_DEMO_MODEL", "qwen25-7b")


class _SimulatedWorkerDeath(Exception):
    """Demo-only crash marker (not FairlibError, so the runner releases)."""


class _CrashOnceAgent(SimpleAgent):
    """First arun records a partial turn then raises; resume runs normally."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._crashed = False

    async def arun(
        self,
        user_input: Union[str, Message],
        *,
        resume: bool = False,
        **kwargs: Any,
    ) -> str:
        if resume or self._crashed:
            return await super().arun(user_input, resume=resume, **kwargs)
        text = (
            user_input.content if isinstance(user_input, Message) else str(user_input)
        )
        self.memory.add_message(Message(role="user", content=text))
        self.memory.add_message(
            Message(role="assistant", content="partial thought before crash")
        )
        self._crashed = True
        raise _SimulatedWorkerDeath("simulated worker death")


def _build_agent(budget: CostBudget, *, crash_once: bool = False) -> SimpleAgent:
    llm = HuggingFaceAdapter(
        MODEL_NAME, options={"max_tokens": 128, "do_sample": False}
    )
    llm.bind_cost_budget(budget)
    registry = ToolRegistry()
    registry.register_tool(SafeCalculatorTool())
    executor = ToolExecutor(registry)
    planner = ReActPlanner(llm, registry)
    planner.prompt_builder.role_definition = RoleDefinition(
        "You are a concise calculator assistant. Prefer the calculator tool."
    )
    cls = _CrashOnceAgent if crash_once else SimpleAgent
    return cls(
        llm=llm,
        planner=planner,
        tool_executor=executor,
        memory=WorkingMemory(),
        max_steps=6,
        budget=budget,
    )


def _on_tool_call(event: ToolCallPostEvent) -> None:
    status = "ok" if event.succeeded else "failed"
    print(
        f"  [{event.tool_name}] {event.tool_input!r} -> {status}: {event.observation}"
    )


async def main() -> None:
    print(f"Loading {MODEL_NAME} via HuggingFaceAdapter...")
    bus = AgentEventBus()
    claims: list[JobClaimedEvent] = []
    releases: list[JobReleasedEvent] = []
    restarts: list[JobRestartEvent] = []
    completions: list[JobCompletedEvent] = []
    bus.subscribe(JobClaimedEvent, claims.append)
    bus.subscribe(JobReleasedEvent, releases.append)
    bus.subscribe(JobRestartEvent, restarts.append)
    bus.subscribe(JobCompletedEvent, completions.append)

    budget = CostBudget(
        session_usd_ceiling=1.0,
        rates=CostRates(
            usd_per_prompt_token=0.000001, usd_per_completion_token=0.000002
        ),
        estimated_completion_tokens=64,
        events=bus,
    )

    # The queue and the runners read their caps from settings.limits.orchestration
    # when they are built; the overlay sets a short restart backoff for this run.
    orchestration = {
        "limits.orchestration.claim_lease_seconds": 30.0,
        "limits.orchestration.max_attempts": 0,
        "limits.orchestration.base_backoff_seconds": 0.1,
        "limits.orchestration.max_backoff_seconds": 1.0,
    }
    with tempfile.TemporaryDirectory() as tmp, settings_overlay(orchestration):
        root = Path(tmp)
        queue = FileWorkQueue(root / "queue", events=bus)
        sessions = JsonSessionStore(root / "sessions")
        queue.enqueue({"goal": "Calculate 10 + 5."}, job_id="job-calc")
        queue.enqueue({"goal": "Calculate 3 * 4."}, job_id="job-extra")

        agent = _build_agent(budget, crash_once=True)
        runner = CheckpointWorkRunner(
            queue,
            worker_id="demo-worker",
            sessions=sessions,
        )

        print("run_one #1 (expect crash inside runner)...")
        first = await runner.run_one(agent)
        print(
            f"after crash: job={first.job_id if first else None} "
            f"status={first.status.value if first else None} "
            f"attempt={first.attempt if first else None}"
        )
        print(
            f"JobReleasedEvent count={len(releases)} "
            f"JobRestartEvent count={len(restarts)}"
        )
        if restarts:
            r0 = restarts[0]
            print(
                f"restart: attempt={r0.attempt} backoff={r0.backoff_seconds}s "
                f"reason={r0.reason}"
            )

        agent2 = _build_agent(budget, crash_once=False)
        runner2 = CheckpointWorkRunner(
            queue,
            worker_id="demo-worker-2",
            sessions=sessions,
        )
        agent2.events.subscribe(ToolCallPostEvent, _on_tool_call)
        finished = await runner2.run_one(agent2)
        print(
            f"resumed job={finished.job_id if finished else None} "
            f"status={finished.status.value if finished else None} "
            f"attempt={finished.attempt if finished else None}"
        )
        if finished is not None:
            # The answer arun returned is on the finished record, and the
            # queue's completion event carries the same value.
            print(f"resumed job answer (job record): {finished.result}")
            completed_answer: Optional[str] = (
                completions[-1].result if completions else None
            )
            print(f"resumed job answer (JobCompletedEvent): {completed_answer}")
            print(
                f"history_len={len(agent2.memory.history)} (the restored "
                "partial turn plus the resumed run)"
            )

        print(
            f"CostBudget session_spent_usd={budget.session_spent_usd:.6f} "
            f"JobClaimedEvent count={len(claims)}"
        )
        print("demo_orchestration_layer: ok (crash/resume + CostBudget)")


if __name__ == "__main__":
    asyncio.run(main())
