# demo_worker_fanout.py

"""
Parallel worker fan-out: a manager delegating to two workers in one turn.

The manager here is not a special orchestrator: it is a plain SimpleAgent
built by build_worker_manager, whose tools are worker agents wrapped in
WorkerAgentTool. When the manager's planner emits two independent
delegations in one turn, the turn is an ordinary ToolCallBatch, so the
side-effect-aware executor runs the two READ_ONLY worker delegations
concurrently, commits one observation per delegation in call order, and
emits the usual scheduling and per-call events.

What it shows:
  - WorkerAgentTool adapts any BaseAgent into a typed tool; each worker
    declares its own SideEffect (READ_ONLY here, so the fan-out overlaps;
    the conservative default is EXTERNAL, a sequential barrier).
  - build_worker_manager is pure wiring: MultiActionReActPlanner plus
    ToolExecutor over a registry of worker tools, one shared event bus.
  - The shared bus carries ToolBatchScheduledEvent and per-delegation
    ToolCallPostEvent, so the fan-out decision is observable.

The demo is deterministic and model-free: the manager's model is a scripted
adapter that emits a two-delegation turn and then a final answer, and the
workers are canned specialists that sleep briefly so the overlap is
measurable. This keeps the demo runnable anywhere while exercising the real
planner, executor, agent loop, and adapter code paths end to end.

Run:
    python demos/demo_worker_fanout.py
"""

import asyncio
import json
import time
from typing import Any, AsyncIterator, Dict, Iterator, List

from fairlib import (
    AgentEventBus,
    Message,
    WorkerAgentTool,
    build_worker_manager,
)
from fairlib.core.base_agent import BaseAgent
from fairlib.core.events import ToolBatchScheduledEvent, ToolCallPostEvent
from fairlib.core.interfaces.llm import AbstractChatModel
from fairlib.core.interfaces.tools import SideEffect

# Tiny canned knowledge bases so the demo is self-contained and deterministic.
_CAPITALS = {"france": "Paris", "japan": "Tokyo", "brazil": "Brasilia"}
_POPULATIONS = {"france": "68 million", "japan": "125 million", "brazil": "203 million"}

# A shared concurrency tracker so the overlap of the two delegations is provable.
_in_flight = {"now": 0, "max": 0}


class _ScriptedModel(AbstractChatModel):
    """A model whose successive completions are pre-written JSON turns.

    Stands in for the manager's LLM so the demo runs without weights or
    keys; everything downstream of the completion (planner parse, batch
    dispatch, events, memory) is the real framework code.
    """

    def __init__(self, turns: List[dict]):
        self._turns = [json.dumps(t) for t in turns]

    async def ainvoke(self, messages: List[Message], **kwargs: Any) -> Message:
        return Message(role="assistant", content=self._turns.pop(0))

    def invoke(self, messages: List[Message], **kwargs: Any) -> Message:
        return Message(role="assistant", content=self._turns.pop(0))

    def stream(self, messages: List[Message], **kwargs: Any) -> Iterator[Message]:
        yield self.invoke(messages)

    async def astream(self, messages: List[Message], **kwargs: Any) -> AsyncIterator[Message]:
        yield await self.ainvoke(messages)

    def get_model_capabilities(self) -> Dict[str, Any]:
        return {"scripted": True}


class _LookupWorker(BaseAgent):
    """A canned specialist that sleeps to simulate real work, so the
    concurrency of a fan-out turn is visible in wall-clock time."""

    def __init__(self, label: str, table: dict):
        self.label = label
        self.role_description = f"Looks up {label} facts."
        self._table = table

    async def arun(self, user_input) -> str:
        _in_flight["now"] += 1
        _in_flight["max"] = max(_in_flight["max"], _in_flight["now"])
        try:
            await asyncio.sleep(0.5)
            key = str(user_input).strip().lower()
            return self._table.get(key, "unknown")
        finally:
            _in_flight["now"] -= 1


def _on_schedule(event: ToolBatchScheduledEvent) -> None:
    print(f"\n[scheduler] {event.batch_size} delegations in one turn:")
    for i, group in enumerate(event.groups, start=1):
        how = "PARALLEL" if group.parallel else "sequential"
        print(f"  group {i}: {how:11} [{group.side_effect.value}] {', '.join(group.tool_names)}")


async def main() -> None:
    # The manager's scripted brain: one turn fanning out to both workers,
    # then a final answer synthesized from their observations.
    manager_model = _ScriptedModel(
        [
            {
                "thought": "The capital and the population are independent lookups; delegate both at once.",
                "actions": [
                    {"tool_name": "capital_worker", "tool_input": "France"},
                    {"tool_name": "population_worker", "tool_input": "France"},
                ],
            },
            {
                "thought": "Both workers reported back.",
                "actions": [
                    {
                        "tool_name": "final_answer",
                        "tool_input": "The capital of France is Paris and its population is 68 million.",
                    }
                ],
            },
        ]
    )

    bus = AgentEventBus()
    bus.subscribe(ToolBatchScheduledEvent, _on_schedule)
    bus.subscribe(
        ToolCallPostEvent,
        lambda e: print(f"  [done] {e.tool_name} -> {e.observation} (ok={e.succeeded})"),
    )

    # Each worker is an ordinary agent wrapped as a typed tool. READ_ONLY is
    # the author's assertion that the worker mutates nothing, which is what
    # allows the two delegations to overlap; the default is EXTERNAL.
    manager = build_worker_manager(
        manager_model,
        [
            WorkerAgentTool(
                _LookupWorker("capital", _CAPITALS),
                name="capital_worker",
                description="Return the capital city of a country.",
                side_effect=SideEffect.READ_ONLY,
            ),
            WorkerAgentTool(
                _LookupWorker("population", _POPULATIONS),
                name="population_worker",
                description="Return the population of a country.",
                side_effect=SideEffect.READ_ONLY,
            ),
        ],
        events=bus,
    )

    question = "What is the capital of France, and what is its population?"
    print(f"Question: {question}")

    started = time.perf_counter()
    answer = await manager.arun(question)
    elapsed = time.perf_counter() - started

    print(f"\nFinal answer: {answer}")
    print(f"Wall-clock: {elapsed:.2f}s. Peak concurrent delegations: {_in_flight['max']}.")

    assert _in_flight["max"] >= 2, "the two READ_ONLY delegations should have overlapped"
    assert elapsed < 1.0, "two overlapped 0.5s workers should beat 1.0s sequential"
    print(
        "\nBoth 0.5s workers ran in the same turn and overlapped (peak "
        "concurrency 2), so the fan-out turn cost about one worker's latency "
        "instead of two. The manager is a plain SimpleAgent - the batch loop "
        "did all the work."
    )

    # The manager's memory shows one observation per delegation, in call order.
    print("\nManager memory (observations):")
    for message in manager.memory.get_history():
        if message.content.startswith("Observation: "):
            print(f"  {message.content}")


if __name__ == "__main__":
    asyncio.run(main())
