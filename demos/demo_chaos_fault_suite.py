"""Demo: deterministic chaos-fault suite (issue #71).

Runs seeded breaker-recovery and checkpoint-rewind scenarios without GPU or
network access. Mirrors the acceptance demo for the chaos harness.

Run: PYTHONPATH=. python demos/demo_chaos_fault_suite.py
"""

import asyncio
import tempfile
from pathlib import Path

from fairlib.core.checkpoint import AgentCheckpoint
from fairlib.core.errors import DegradedResponse
from fairlib.core.message import Message
from fairlib.modules.mal.circuit_breaker import CircuitBreakerRegistry
from fairlib.modules.memory.base import WorkingMemory
from fairlib.testing.chaos import ChaosSeed, FaultInjector, get_scenario


async def _breaker_demo() -> None:
    scenario = get_scenario("breaker_storm")
    print(f"Scenario {scenario.name} seed={scenario.seed} schedule={scenario.schedule()}")

    registry = CircuitBreakerRegistry(enabled=True, failure_threshold=2, cooldown_seconds=0.2)
    injector = FaultInjector(ChaosSeed(scenario.seed))
    provider = "demo-provider"

    async def fail(i: int) -> None:
        async def _inner() -> None:
            raise injector.provider_failure(provider, attempt=i)

        await registry.acall(provider, _inner)

    for attempt in range(1, 4):
        try:
            await fail(attempt)
        except DegradedResponse as exc:
            print(f"  attempt {attempt}: {exc.kind.value}")

    print("  waiting for cooldown...")
    await asyncio.sleep(0.25)

    async def ok() -> str:
        return "recovered"

    result = await registry.acall(provider, ok)
    print(f"  probe result={result!r}, state={registry.state_of(provider).value}")


def _checkpoint_demo() -> None:
    memory = WorkingMemory(max_size=10)
    memory.add_message(Message(role="user", content="bookmark-here"))
    checkpoint = AgentCheckpoint(history_length=len(memory.history), metadata={"label": "mid-run"})
    memory.add_message(Message(role="assistant", content="would-be-lost"))

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "checkpoint.json"
        checkpoint.save(path)
        print(f"Checkpoint saved at history_length={checkpoint.history_length}")

        memory.add_message(Message(role="user", content="after-crash"))
        print(f"  history before rewind: {len(memory.history)} messages")

        loaded = AgentCheckpoint.load(path)
        memory.history = memory.history[:loaded.history_length]
        print(f"  history after rewind: {len(memory.history)} messages")
        print(f"  surviving content: {memory.history[0].content!r}")


async def main() -> None:
    print("=== Chaos fault suite demo ===")
    print("\n-- Breaker storm (seeded) --")
    await _breaker_demo()
    print("\n-- Checkpoint kill / resume --")
    _checkpoint_demo()
    print("\nChaos fault suite demo complete.")


if __name__ == "__main__":
    asyncio.run(main())
