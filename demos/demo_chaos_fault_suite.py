"""Demo: deterministic chaos-fault suite (issue #71).

Runs seeded breaker-recovery and session-restore scenarios without GPU or
network access. Mirrors the acceptance demo for the chaos harness.

Run: PYTHONPATH=. python demos/demo_chaos_fault_suite.py
"""

import asyncio
import tempfile

from fairlib.core.base_agent import BaseAgent
from fairlib.core.message import Message
from fairlib.core.session import JsonSessionStore
from fairlib.modules.memory.base import WorkingMemory
from fairlib.testing.chaos import get_scenario


class _CheckpointAgent(BaseAgent):
    async def arun(self, user_input):
        return str(user_input)


async def _breaker_demo() -> None:
    scenario = get_scenario("breaker_storm")
    schedule = scenario.schedule()
    print(f"Scenario {scenario.name} seed={scenario.seed} schedule={schedule}")

    outcomes = await scenario.arun_breaker_storm(
        "demo-provider",
        failure_threshold=2,
        cooldown_seconds=0.2,
    )
    for step, (kind, outcome) in enumerate(zip(schedule, outcomes[:-2])):
        print(f"  step {step} ({kind.value}): {outcome}")
    print(f"  {outcomes[-2]}")
    print(f"  {outcomes[-1]}")


def _checkpoint_demo() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        store = JsonSessionStore(tmp)
        agent = _CheckpointAgent()
        agent.memory = WorkingMemory(max_size=10)
        agent.memory.add_message(Message(role="user", content="bookmark-here"))
        agent.save_state(metadata={"label": "mid-run"})
        store.save_agent("demo-session", agent, metadata={"demo": "chaos"})

        print(f"  history at kill point: {len(agent.memory.history)} messages")

        recovered = _CheckpointAgent()
        recovered.memory = WorkingMemory(max_size=10)
        record = store.restore_agent("demo-session", recovered)
        print(f"  restored history: {len(recovered.memory.history)} messages")
        print(f"  surviving content: {recovered.memory.history[0].content!r}")
        print(f"  session metadata: {record.metadata}")


async def main() -> None:
    print("=== Chaos fault suite demo ===")
    print("\n-- Breaker storm (schedule-driven) --")
    await _breaker_demo()
    print("\n-- Session kill / restore --")
    _checkpoint_demo()
    print("\nChaos fault suite demo complete.")


if __name__ == "__main__":
    asyncio.run(main())
