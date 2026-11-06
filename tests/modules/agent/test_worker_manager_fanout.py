# <NOT_REVIEWED>
# test_worker_manager_fanout.py
"""Integration tests for build_worker_manager - parallel worker fan-out
(task 9.8).

The manager built here is a plain SimpleAgent over worker tools, so these
tests exercise the composed system end to end with a scripted LLM: a turn
delegating to several workers dispatches as an ordinary ToolCallBatch,
read-only worker delegations overlap, two delegations to the SAME worker
serialize on the adapter lock, an EXTERNAL delegation runs as a sequential
barrier, one observation per delegation commits in call order,
per-delegation tool events fire on the shared bus, a failing worker
becomes a failure observation without aborting siblings, and a manager
wraps as a worker of an outer manager (recursion by composition). Wiring
validation covers the empty roster, duplicate names, the shared
executor/agent event bus, and the helper-owned kwargs guard.
"""

import asyncio
import json
from unittest.mock import MagicMock

import pytest

from fairlib.conformance.partners import ScriptedAdapter
from fairlib.core.chat_model import ChatModel
from fairlib.core.errors import ConfigurationError
from fairlib.core.event_bus import AgentEventBus
from fairlib.core.events import (
    ToolBatchScheduledEvent,
    ToolCallPostEvent,
    ToolCallPreEvent,
)
from fairlib.core.interfaces.agent import AbstractAgent
from fairlib.core.message import (
    Provenance,
    observation_text,
)
from fairlib.core.tool_executor import ToolExecutor
from fairlib.core.tool_registry import ToolRegistry
from fairlib.core.types import ModelNeeds, SideEffect
from fairlib.modules.agent.simple_agent import SimpleAgent
from fairlib.modules.agent.worker_manager import build_worker_manager
from fairlib.modules.agent.worker_tool import WorkerAgentTool
from fairlib.modules.memory.base import WorkingMemory
from tests.fake_adapter import fake_capabilities


def _scripted_llm(*json_payloads):
    """An LLM whose successive completions are the given JSON turn payloads."""
    return ChatModel(
        ScriptedAdapter(
            [json.dumps(payload) for payload in json_payloads],
            capabilities=fake_capabilities(streaming=False),
        )
    )


def _turn(thought, *actions):
    return {
        "thought": thought,
        "actions": [
            {
                "tool_name": name,
                "tool_input": {"text": task}
                if name == "final_answer"
                else {"subtask": task},
            }
            for name, task in actions
        ],
    }


def _final(text):
    return _turn("done", ("final_answer", text))


class _TrackedWorker(AbstractAgent):
    """A worker that records overlap through a shared in-flight counter.

    Also snapshots how many other delegations were in flight when it
    started, which is what the barrier test asserts on.
    """

    stateless = True

    def __init__(self, label, tracker=None, delay=0.02):
        self.label = label
        self.tracker = tracker if tracker is not None else {"now": 0, "max": 0}
        self.delay = delay
        self.in_flight_at_start = None

    async def arun(self, user_input):
        self.in_flight_at_start = self.tracker["now"]
        self.tracker["now"] += 1
        self.tracker["max"] = max(self.tracker["max"], self.tracker["now"])
        try:
            await asyncio.sleep(self.delay)
            return f"{self.label}:{user_input}"
        finally:
            self.tracker["now"] -= 1


class _FailingWorker(AbstractAgent):
    stateless = True

    async def arun(self, user_input):
        raise ConfigurationError("worker exploded")


def _ro_tool(name, tracker=None, delay=0.02, worker=None):
    """A READ_ONLY worker tool around a fresh tracked worker."""
    return WorkerAgentTool(
        worker if worker is not None else _TrackedWorker(name, tracker, delay),
        name=name,
        description=f"Worker {name}.",
        side_effect=SideEffect.READ_ONLY,
    )


def _observations(manager):
    return [
        m.text
        for m in manager.memory.get_history()
        if m.provenance is Provenance.OBSERVATION
    ]


def test_fanout_turn_runs_read_only_workers_concurrently():
    tracker = {"now": 0, "max": 0}
    llm = _scripted_llm(
        _turn("two independent lookups", ("alpha", "task a"), ("beta", "task b")),
        _final("combined"),
    )
    manager = build_worker_manager(
        llm, [_ro_tool("alpha", tracker), _ro_tool("beta", tracker)]
    )

    answer = asyncio.run(manager.arun("do both"))

    assert answer == "combined"
    assert tracker["max"] >= 2, "read-only delegations must have overlapped"


def test_same_worker_delegations_in_one_batch_serialize():
    # Distinct workers overlap; two delegations to the SAME worker tool
    # must serialize on the adapter's per-instance lock (one agent, one
    # memory), while still both completing with correct results.
    tracker = {"now": 0, "max": 0}
    llm = _scripted_llm(
        _turn("same worker twice", ("alpha", "task a"), ("alpha", "task b")),
        _final("combined"),
    )
    manager = build_worker_manager(llm, [_ro_tool("alpha", tracker)])

    answer = asyncio.run(manager.arun("go"))

    assert answer == "combined"
    assert tracker["max"] == 1, "same-worker delegations must serialize"
    assert _observations(manager) == [
        observation_text("alpha", "alpha:task a"),
        observation_text("alpha", "alpha:task b"),
    ]


def test_one_observation_per_delegation_in_call_order():
    # The faster worker finishes first; commit order must still be call
    # order, not completion order.
    llm = _scripted_llm(
        _turn("fan out", ("alpha", "task a"), ("beta", "task b")),
        _final("combined"),
    )
    manager = build_worker_manager(
        llm, [_ro_tool("alpha", delay=0.05), _ro_tool("beta", delay=0.0)]
    )

    asyncio.run(manager.arun("do both"))

    assert _observations(manager) == [
        observation_text("alpha", "alpha:task a"),
        observation_text("beta", "beta:task b"),
    ]


def test_per_delegation_events_fire_on_the_shared_bus():
    bus = AgentEventBus()
    pre, post, scheduled = [], [], []
    bus.subscribe(ToolCallPreEvent, pre.append)
    bus.subscribe(ToolCallPostEvent, post.append)
    bus.subscribe(ToolBatchScheduledEvent, scheduled.append)
    llm = _scripted_llm(
        _turn("fan out", ("alpha", "task a"), ("beta", "task b")),
        _final("combined"),
    )
    manager = build_worker_manager(
        llm, [_ro_tool("alpha"), _ro_tool("beta")], events=bus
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
    barrier_worker = _TrackedWorker("gate", tracker, delay=0.0)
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
            _ro_tool("alpha", tracker),
            _ro_tool("beta", tracker),
            # Default EXTERNAL: no side_effect argument on purpose.
            WorkerAgentTool(barrier_worker, name="gate", description="Barrier worker."),
        ],
    )

    asyncio.run(manager.arun("go"))

    assert barrier_worker.in_flight_at_start == 0, (
        "the EXTERNAL delegation must not overlap the read-only group"
    )


def test_failing_worker_becomes_failure_observation_and_siblings_complete():
    llm = _scripted_llm(
        _turn("fan out", ("fragile", "task a"), ("beta", "task b")),
        _final("partial"),
    )
    manager = build_worker_manager(
        llm,
        [
            _ro_tool("fragile", worker=_FailingWorker()),
            _ro_tool("beta"),
        ],
    )

    answer = asyncio.run(manager.arun("go"))

    assert answer == "partial"
    observations = _observations(manager)
    assert len(observations) == 2
    assert observations[0].startswith('<observation tool="fragile">\n')
    assert "worker exploded" in observations[0]
    assert observations[1] == observation_text("beta", "beta:task b")


def test_manager_wraps_as_worker_of_an_outer_manager():
    inner_llm = _scripted_llm(
        _turn("delegate down", ("leaf", "leaf task")),
        _final("inner-answer"),
    )
    inner_manager = build_worker_manager(inner_llm, [_ro_tool("leaf")], stateless=True)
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
    assert _observations(outer_manager) == [observation_text("inner", "inner-answer")]


def test_empty_worker_roster_rejected():
    llm = ChatModel(ScriptedAdapter([]))
    with pytest.raises(ConfigurationError):
        build_worker_manager(llm, [])


def test_duplicate_worker_names_rejected():
    llm = ChatModel(ScriptedAdapter([]))
    tools = [_ro_tool("twin"), _ro_tool("twin")]
    with pytest.raises(ConfigurationError):
        build_worker_manager(llm, tools)


def test_security_manager_forwarded_to_executor():
    from fairlib.core.security_manager import SecurityManager
    from fairlib.modules.security.local_workspace import LocalWorkspace

    llm = ChatModel(ScriptedAdapter([]))
    # A manager with no bag; a bagged one is refused without capability_bag=.
    security = SecurityManager(LocalWorkspace())
    manager = build_worker_manager(llm, [_ro_tool("alpha")], security_manager=security)
    assert manager.tool_executor.security_manager is security


def test_security_manager_forwarded_to_worker_executors():
    from fairlib.core.security_manager import SecurityManager
    from fairlib.modules.security.local_workspace import LocalWorkspace

    llm = ChatModel(ScriptedAdapter([]))
    security = SecurityManager(LocalWorkspace(), allowed_egress=[("mgr.local", 443)])
    planner = MagicMock(
        tool_registry=None,
        llm=None,
        max_actions_per_turn=None,
        model_needs=ModelNeeds(),
    )
    worker = SimpleAgent(
        llm=llm,
        planner=planner,
        tool_executor=ToolExecutor(ToolRegistry()),
        memory=WorkingMemory(),
        stateless=True,
    )
    worker_tool = WorkerAgentTool(
        worker,
        name="alpha",
        description="Worker alpha.",
        side_effect=SideEffect.READ_ONLY,
    )
    manager = build_worker_manager(llm, [worker_tool], security_manager=security)
    # Manager keeps the caller's manager; workers get a clone so bag
    # attenuation cannot mutate the parent mid fan-out.
    assert manager.tool_executor.security_manager is security
    worker_sm = worker.tool_executor.security_manager
    assert worker_sm is not security
    assert isinstance(worker_sm, SecurityManager)
    assert worker_sm._allowed_egress == security._allowed_egress


def test_helper_owned_kwargs_rejected_with_typed_error():
    # planner= and tool_executor= are constructed by the helper; forwarding
    # them must fail with the framework's typed error, not a raw TypeError
    # from an internal frame.
    llm = ChatModel(ScriptedAdapter([]))
    with pytest.raises(ConfigurationError, match="planner"):
        build_worker_manager(llm, [_ro_tool("alpha")], planner=object())
    with pytest.raises(ConfigurationError, match="tool_executor"):
        build_worker_manager(llm, [_ro_tool("alpha")], tool_executor=object())


def test_propagate_security_manager_skips_existing_manager() -> None:
    from fairlib.core.security_manager import SecurityManager
    from fairlib.modules.agent.worker_manager import _propagate_security_manager
    from fairlib.modules.security.local_workspace import LocalWorkspace

    restrictive = SecurityManager(LocalWorkspace(), allowed_egress=[("leaf.local", 80)])
    permissive = SecurityManager(LocalWorkspace(), allowed_egress=[("mgr.local", 80)])
    leaf_registry = ToolRegistry()
    leaf_executor = ToolExecutor(leaf_registry, security_manager=restrictive)
    leaf = SimpleAgent(
        llm=ChatModel(ScriptedAdapter([])),
        planner=MagicMock(
            tool_registry=None,
            llm=None,
            max_actions_per_turn=None,
            model_needs=ModelNeeds(),
        ),
        tool_executor=leaf_executor,
        memory=WorkingMemory(),
        stateless=True,
    )
    tool = WorkerAgentTool(leaf, name="leaf", description="leaf worker")
    _propagate_security_manager([tool], permissive)
    assert leaf_executor.security_manager is restrictive


def _leaf_tool_with_own_manager(parent_bag=None):
    from fairlib.core.security_manager import SecurityManager
    from fairlib.modules.security.local_workspace import LocalWorkspace

    own = SecurityManager(LocalWorkspace(), allowed_egress=[("leaf.local", 80)])
    leaf_executor = ToolExecutor(ToolRegistry(), security_manager=own)
    leaf = SimpleAgent(
        llm=ChatModel(ScriptedAdapter([])),
        planner=MagicMock(
            tool_registry=None,
            llm=None,
            max_actions_per_turn=None,
            model_needs=ModelNeeds(),
        ),
        tool_executor=leaf_executor,
        memory=WorkingMemory(),
        stateless=True,
    )
    tool = WorkerAgentTool(
        leaf, name="leaf", description="leaf worker", parent_bag=parent_bag
    )
    return tool, leaf_executor, own


def test_kept_worker_manager_under_a_bag_is_reported_as_attenuated(caplog) -> None:
    """A worker that keeps its own manager is not a warning: under a parent
    bag every delegation still runs under the attenuated child bag."""
    import logging

    from fairlib.core.capability_bag import CapabilityBag
    from fairlib.core.security_manager import SecurityManager
    from fairlib.modules.agent.worker_manager import _propagate_security_manager
    from fairlib.modules.security.local_workspace import LocalWorkspace

    tool, executor, own = _leaf_tool_with_own_manager(
        parent_bag=CapabilityBag.from_grants(tools=["leaf"])
    )
    with caplog.at_level(logging.DEBUG, logger="fairlib.modules.agent"):
        _propagate_security_manager([tool], SecurityManager(LocalWorkspace()))
    assert executor.security_manager is own
    records = [r for r in caplog.records if "'leaf'" in r.getMessage()]
    assert records
    assert all(r.levelno < logging.WARNING for r in records)
    text = " ".join(r.getMessage() for r in records)
    assert "Skipping" not in text
    assert "keeps" in text and "attenuated child bag" in text


def test_kept_worker_manager_without_a_bag_says_policy_is_not_forwarded(
    caplog,
) -> None:
    import logging

    from fairlib.core.security_manager import SecurityManager
    from fairlib.modules.agent.worker_manager import _propagate_security_manager
    from fairlib.modules.security.local_workspace import LocalWorkspace

    tool, executor, own = _leaf_tool_with_own_manager()
    with caplog.at_level(logging.DEBUG, logger="fairlib.modules.agent"):
        _propagate_security_manager([tool], SecurityManager(LocalWorkspace()))
    assert executor.security_manager is own
    records = [r for r in caplog.records if "'leaf'" in r.getMessage()]
    assert records
    assert all(r.levelno < logging.WARNING for r in records)
    text = " ".join(r.getMessage() for r in records)
    assert "keeps" in text and "not forwarded" in text
    assert "child bag" not in text


def test_propagate_security_manager_cycle_guard() -> None:
    from fairlib.core.security_manager import SecurityManager
    from fairlib.modules.agent.worker_manager import _propagate_security_manager
    from fairlib.modules.security.local_workspace import LocalWorkspace

    mgr = SecurityManager(LocalWorkspace(), allowed_egress=[("mgr.local", 80)])
    reg_a = ToolRegistry()
    reg_b = ToolRegistry()
    worker_a = SimpleAgent(
        llm=ChatModel(ScriptedAdapter([])),
        planner=MagicMock(
            tool_registry=reg_a,
            llm=None,
            max_actions_per_turn=None,
            model_needs=ModelNeeds(),
        ),
        tool_executor=ToolExecutor(reg_a),
        memory=WorkingMemory(),
        stateless=True,
    )
    worker_b = SimpleAgent(
        llm=ChatModel(ScriptedAdapter([])),
        planner=MagicMock(
            tool_registry=reg_b,
            llm=None,
            max_actions_per_turn=None,
            model_needs=ModelNeeds(),
        ),
        tool_executor=ToolExecutor(reg_b),
        memory=WorkingMemory(),
        stateless=True,
    )
    tool_a = WorkerAgentTool(worker_b, name="b", description="worker b")
    tool_b = WorkerAgentTool(worker_a, name="a", description="worker a")
    reg_a.register_tool(tool_a)
    reg_b.register_tool(tool_b)
    visited = set()
    _propagate_security_manager([tool_a], mgr, visited=visited)
    assert visited == {id(worker_a), id(worker_b)}
    assert worker_a.tool_executor.security_manager is not None
    assert worker_b.tool_executor.security_manager is not None
