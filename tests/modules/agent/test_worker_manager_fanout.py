# test_worker_manager_fanout.py
"""Integration tests for build_worker_manager - parallel worker fan-out
(task 9.8).

The manager built here is a plain SimpleAgent over worker tools, so these
tests exercise the composed system end to end with a scripted LLM: a turn
delegating to several workers dispatches as an ordinary ToolCallBatch,
read-only worker delegations overlap, an EXTERNAL delegation runs as a
sequential barrier, one observation per delegation commits in call order,
per-delegation tool events fire on the shared bus, a failing worker becomes
a failure observation without aborting siblings, and a manager wraps as a
worker of an outer manager (recursion by composition). Wiring validation
covers the empty roster and the shared executor/agent event bus.
"""

import asyncio
import json

import pytest
from unittest.mock import AsyncMock, MagicMock

from fairlib.core.errors import ConfigurationError
from fairlib.core.base_agent import BaseAgent
from fairlib.core.event_bus import AgentEventBus
from fairlib.core.events import (
    ToolBatchScheduledEvent,
    ToolCallPostEvent,
    ToolCallPreEvent,
)
from fairlib.core.interfaces.llm import AbstractChatModel
from fairlib.core.interfaces.tools import SideEffect
from fairlib.core.message import OBSERVATION_PREFIX, Message
from fairlib.modules.agent.worker_manager import build_worker_manager
from fairlib.modules.agent.worker_tool import WorkerAgentTool


def _scripted_llm(*json_payloads):
    """An LLM whose successive completions are the given JSON turn payloads."""
    llm = MagicMock(spec=AbstractChatModel)
    llm.ainvoke = AsyncMock(
        side_effect=[
            Message(role="assistant", content=json.dumps(payload))
            for payload in json_payloads
        ]
    )
    return llm


def _turn(thought, *actions):
    return {
        "thought": thought,
        "actions": [
            {"tool_name": name, "tool_input": task} for name, task in actions
        ],
    }


def _final(text):
    return _turn("done", ("final_answer", text))


class _TrackedWorker(BaseAgent):
    """A worker that records overlap through a shared in-flight counter."""

    def __init__(self, label, tracker, delay=0.02):
        self.label = label
        self.tracker = tracker
        self.delay = delay

    async def arun(self, user_input):
        self.tracker["now"] += 1
        self.tracker["max"] = max(self.tracker["max"], self.tracker["now"])
        try:
            await asyncio.sleep(self.delay)
            return f"{self.label}:{user_input}"
        finally:
            self.tracker["now"] -= 1


class _BarrierProbeWorker(BaseAgent):
    """A worker that records how many others were in flight when it started."""

    def __init__(self, tracker):
        self.tracker = tracker
        self.in_flight_at_start = None

    async def arun(self, user_input):
        self.in_flight_at_start = self.tracker["now"]
        return f"barrier:{user_input}"


class _FailingWorker(BaseAgent):
    async def arun(self, user_input):
        raise ConfigurationError("worker exploded")


def _observations(manager):
    return [
        m.content
        for m in manager.memory.get_history()
        if m.content.startswith(OBSERVATION_PREFIX)
    ]


def test_fanout_turn_runs_read_only_workers_concurrently():
    tracker = {"now": 0, "max": 0}
    llm = _scripted_llm(
        _turn("two independent lookups", ("alpha", "task a"), ("beta", "task b")),
        _final("combined"),
    )
    manager = build_worker_manager(
        llm,
        [
            WorkerAgentTool(
                _TrackedWorker("alpha", tracker),
                name="alpha",
                description="Worker alpha.",
                side_effect=SideEffect.READ_ONLY,
            ),
            WorkerAgentTool(
                _TrackedWorker("beta", tracker),
                name="beta",
                description="Worker beta.",
                side_effect=SideEffect.READ_ONLY,
            ),
        ],
    )

    answer = asyncio.run(manager.arun("do both"))

    assert answer == "combined"
    assert tracker["max"] >= 2, "read-only delegations must have overlapped"


def test_one_observation_per_delegation_in_call_order():
    tracker = {"now": 0, "max": 0}
    llm = _scripted_llm(
        _turn("fan out", ("alpha", "task a"), ("beta", "task b")),
        _final("combined"),
    )
    manager = build_worker_manager(
        llm,
        [
            WorkerAgentTool(
                _TrackedWorker("alpha", tracker, delay=0.05),
                name="alpha",
                description="Worker alpha.",
                side_effect=SideEffect.READ_ONLY,
            ),
            WorkerAgentTool(
                # The faster worker finishes first; commit order must still
                # be call order, not completion order.
                _TrackedWorker("beta", tracker, delay=0.0),
                name="beta",
                description="Worker beta.",
                side_effect=SideEffect.READ_ONLY,
            ),
        ],
    )

    asyncio.run(manager.arun("do both"))

    assert _observations(manager) == [
        f"{OBSERVATION_PREFIX}[alpha] alpha:task a",
        f"{OBSERVATION_PREFIX}[beta] beta:task b",
    ]


def test_per_delegation_events_fire_on_the_shared_bus():
    bus = AgentEventBus()
    pre, post, scheduled = [], [], []
    bus.subscribe(ToolCallPreEvent, pre.append)
    bus.subscribe(ToolCallPostEvent, post.append)
    bus.subscribe(ToolBatchScheduledEvent, scheduled.append)
    tracker = {"now": 0, "max": 0}
    llm = _scripted_llm(
        _turn("fan out", ("alpha", "task a"), ("beta", "task b")),
        _final("combined"),
    )
    manager = build_worker_manager(
        llm,
        [
            WorkerAgentTool(
                _TrackedWorker("alpha", tracker),
                name="alpha",
                description="Worker alpha.",
                side_effect=SideEffect.READ_ONLY,
            ),
            WorkerAgentTool(
                _TrackedWorker("beta", tracker),
                name="beta",
                description="Worker beta.",
                side_effect=SideEffect.READ_ONLY,
            ),
        ],
        events=bus,
    )
    # The composition helper must share one bus between the agent and its
    # executor so the executor owns per-call emission.
    assert manager.tool_executor.event_bus is manager.events is bus

    asyncio.run(manager.arun("do both"))

    assert [e.tool_name for e in pre] == ["alpha", "beta"]
    assert [e.tool_name for e in post] == ["alpha", "beta"]
    assert all(e.succeeded for e in post)
    assert len(scheduled) == 1 and scheduled[0].batch_size == 2


def test_external_default_delegation_runs_as_a_barrier():
    tracker = {"now": 0, "max": 0}
    barrier_worker = _BarrierProbeWorker(tracker)
    llm = _scripted_llm(
        _turn(
            "reads then a barrier",
            ("alpha", "task a"),
            ("beta", "task b"),
            ("gate", "task c"),
        ),
        _final("combined"),
    )
    manager = build_worker_manager(
        llm,
        [
            WorkerAgentTool(
                _TrackedWorker("alpha", tracker),
                name="alpha",
                description="Worker alpha.",
                side_effect=SideEffect.READ_ONLY,
            ),
            WorkerAgentTool(
                _TrackedWorker("beta", tracker),
                name="beta",
                description="Worker beta.",
                side_effect=SideEffect.READ_ONLY,
            ),
            # Default EXTERNAL: no side_effect argument on purpose.
            WorkerAgentTool(
                barrier_worker, name="gate", description="Barrier worker."
            ),
        ],
    )

    asyncio.run(manager.arun("go"))

    assert barrier_worker.in_flight_at_start == 0, (
        "the EXTERNAL delegation must not overlap the read-only group"
    )


def test_failing_worker_becomes_failure_observation_and_siblings_complete():
    tracker = {"now": 0, "max": 0}
    llm = _scripted_llm(
        _turn("fan out", ("fragile", "task a"), ("beta", "task b")),
        _final("partial"),
    )
    manager = build_worker_manager(
        llm,
        [
            WorkerAgentTool(
                _FailingWorker(),
                name="fragile",
                description="A worker that fails.",
                side_effect=SideEffect.READ_ONLY,
            ),
            WorkerAgentTool(
                _TrackedWorker("beta", tracker),
                name="beta",
                description="Worker beta.",
                side_effect=SideEffect.READ_ONLY,
            ),
        ],
    )

    answer = asyncio.run(manager.arun("go"))

    assert answer == "partial"
    observations = _observations(manager)
    assert len(observations) == 2
    assert observations[0].startswith(f"{OBSERVATION_PREFIX}[fragile]")
    assert "worker exploded" in observations[0]
    assert observations[1] == f"{OBSERVATION_PREFIX}[beta] beta:task b"


def test_manager_wraps_as_worker_of_an_outer_manager():
    tracker = {"now": 0, "max": 0}
    inner_llm = _scripted_llm(
        _turn("delegate down", ("leaf", "leaf task")),
        _final("inner-answer"),
    )
    inner_manager = build_worker_manager(
        inner_llm,
        [
            WorkerAgentTool(
                _TrackedWorker("leaf", tracker),
                name="leaf",
                description="Leaf worker.",
                side_effect=SideEffect.READ_ONLY,
            )
        ],
        stateless=True,
    )
    outer_llm = _scripted_llm(
        _turn("delegate to the inner manager", ("inner", "outer task")),
        _final("outer-answer"),
    )
    outer_manager = build_worker_manager(
        outer_llm,
        [
            WorkerAgentTool(
                inner_manager,
                name="inner",
                description="A manager acting as a worker.",
            )
        ],
    )

    answer = asyncio.run(outer_manager.arun("go"))

    assert answer == "outer-answer"
    assert _observations(outer_manager) == [
        f"{OBSERVATION_PREFIX}[inner] inner-answer"
    ]


def test_empty_worker_roster_rejected():
    llm = MagicMock(spec=AbstractChatModel)
    with pytest.raises(ConfigurationError):
        build_worker_manager(llm, [])


def test_duplicate_worker_names_rejected():
    llm = MagicMock(spec=AbstractChatModel)
    tracker = {"now": 0, "max": 0}
    tools = [
        WorkerAgentTool(
            _TrackedWorker("a", tracker), name="twin", description="First."
        ),
        WorkerAgentTool(
            _TrackedWorker("b", tracker), name="twin", description="Second."
        ),
    ]
    with pytest.raises(ConfigurationError):
        build_worker_manager(llm, tools)
