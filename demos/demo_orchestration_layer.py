"""Demo: leased queue crash/resume with a real model and CostBudget.

Shows CheckpointWorkRunner claiming a job, saving an AgentCheckpoint,
simulating a crash (release to pending), reclaiming with backoff, resuming
from the checkpoint, and printing settled spend from the bound CostBudget.

Requires FAIR_LLM_DEMO_MODEL (default qwen25-7b) and
`pip install 'fair-llm[local]'` for HuggingFaceAdapter / torch.

Run: PYTHONPATH=. python demos/demo_orchestration_layer.py
"""

from __future__ import annotations

import asyncio
import os
import tempfile
from pathlib import Path

from fairlib import (
    CostBudget,
    CostRates,
    HuggingFaceAdapter,
    RoleDefinition,
    SafeCalculatorTool,
    SimpleAgent,
    SimpleReActPlanner,
    ToolExecutor,
    ToolRegistry,
    WorkingMemory,
)
from fairlib.core.event_bus import AgentEventBus
from fairlib.core.events import JobClaimedEvent, JobRestartEvent
from fairlib.core.interfaces.orchestration import OrchestrationLimits
from fairlib.modules.orchestration import CheckpointWorkRunner, FileWorkQueue

MODEL_NAME = os.getenv("FAIR_LLM_DEMO_MODEL", "qwen25-7b")


def _build_agent(budget: CostBudget) -> SimpleAgent:
    llm = HuggingFaceAdapter(MODEL_NAME, max_new_tokens=128)
    llm.bind_cost_budget(budget)
    registry = ToolRegistry()
    registry.register_tool(SafeCalculatorTool())
    executor = ToolExecutor(registry)
    planner = SimpleReActPlanner(llm, registry)
    planner.prompt_builder.role_definition = RoleDefinition(
        "You are a concise calculator assistant. Prefer the calculator tool."
    )
    return SimpleAgent(
        llm=llm,
        planner=planner,
        tool_executor=executor,
        memory=WorkingMemory(),
        max_steps=6,
        budget=budget,
    )


async def main() -> None:
    print(f"Loading {MODEL_NAME} via HuggingFaceAdapter...")
    bus = AgentEventBus()
    claims: list[JobClaimedEvent] = []
    restarts: list[JobRestartEvent] = []
    bus.subscribe(JobClaimedEvent, claims.append)
    bus.subscribe(JobRestartEvent, restarts.append)

    budget = CostBudget(
        session_usd_ceiling=1.0,
        rates=CostRates(
            usd_per_prompt_token=0.000001, usd_per_completion_token=0.000002
        ),
        estimated_completion_tokens=64,
        events=bus,
    )

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        limits = OrchestrationLimits(
            claim_lease_seconds=30.0,
            max_attempts=0,
            max_restarts=0,
            base_backoff_seconds=0.1,
            max_backoff_seconds=1.0,
        )
        queue = FileWorkQueue(
            root / "queue",
            claim_lease_seconds=limits.claim_lease_seconds,
            max_attempts=limits.max_attempts,
            events=bus,
            limits=limits,
        )
        queue.enqueue({"goal": "Calculate 10 + 5."}, job_id="job-calc")
        queue.enqueue({"goal": "Calculate 3 * 4."}, job_id="job-extra")

        agent = _build_agent(budget)
        runner = CheckpointWorkRunner(
            queue,
            worker_id="demo-worker",
            checkpoint_dir=root / "checkpoints",
            limits=limits,
            events=bus,
            renew_interval_seconds=5.0,
        )

        # Claim, establish history, checkpoint, then simulate a crash.
        first = queue.claim(worker_id="demo-worker")
        print(
            f"claimed job={first.job_id if first else None} "
            f"attempt={first.attempt if first else None} "
            f"lease={bool(first and first.lease_token)}"
        )
        if first is None:
            print("demo_orchestration_layer: no job to claim")
            return
        queue.confirm_claim(
            first.job_id,
            worker_id="demo-worker",
            lease_token=first.lease_token or "",
        )
        partial = await agent.arun("Calculate 10 + 5.")
        print(f"pre-crash answer: {partial}")
        restart = runner.simulate_crash_after_checkpoint(
            first, agent, reason="simulated worker death"
        )
        print(
            f"restart planned: attempt={restart.attempt} "
            f"backoff={restart.backoff_seconds}s reason={restart.reason}"
        )
        print(f"JobRestartEvent count={len(restarts)}")

        # Fresh agent + runner reclaim and resume from the checkpoint.
        agent2 = _build_agent(budget)
        runner2 = CheckpointWorkRunner(
            queue,
            worker_id="demo-worker-2",
            checkpoint_dir=root / "checkpoints",
            limits=limits,
            events=bus,
            renew_interval_seconds=5.0,
        )
        finished = await runner2.run_one(agent2)
        print(
            f"resumed job={finished.job_id if finished else None} "
            f"status={finished.status.value if finished else None} "
            f"attempt={finished.attempt if finished else None}"
        )
        if finished is not None and agent2.memory.history:
            last = agent2.memory.history[-1]
            preview = (last.content or "").replace("\n", " ")[:120]
            print(f"final memory turn: [{last.role}] {preview}")

        print(
            f"CostBudget session_spent_usd={budget.session_spent_usd:.6f} "
            f"JobClaimedEvent count={len(claims)}"
        )
        print("demo_orchestration_layer: ok (crash/resume + CostBudget)")


if __name__ == "__main__":
    asyncio.run(main())
