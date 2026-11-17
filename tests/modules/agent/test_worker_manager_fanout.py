# tests/modules/agent/test_worker_manager_fanout.py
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

import pytest

from fairlib.conformance.partners import MinimalPlanner, ScriptedAdapter
from fairlib.core.chat_model import ChatModel
from fairlib.core.errors import ConfigurationError
from fairlib.core.event_bus import AgentEventBus
from fairlib.core.events import (
    ModelInvocationEvent,
    ModelRequestEvent,
    ToolBatchScheduledEvent,
    ToolCallPostEvent,
    ToolCallPreEvent,
)
from fairlib.core.interfaces.agent import AbstractAgent
from fairlib.core.message import (
    Message,
    Provenance,
    observation_text,
)
from fairlib.core.prompts import PromptBuilder
from fairlib.core.tool_executor import ToolExecutor
from fairlib.core.tool_registry import ToolRegistry
from fairlib.core.types import SideEffect
from fairlib.modules.agent.simple_agent import SimpleAgent
from fairlib.modules.agent.worker_manager import build_worker_manager
from fairlib.modules.agent.worker_tool import WorkerAgentTool
from fairlib.modules.planning.react_planner import ReActPlanner
from tests.core.settable_planner import SettablePlanner
from tests.fake_adapter import FakeAdapter, fake_capabilities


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

    def __init__(self, label, tracker=None, delay=0.02):
        self.label = label
        self.tracker = tracker if tracker is not None else {"now": 0, "max": 0}
        self.delay = delay
        self.in_flight_at_start = None

    async def arun(self, user_input, *, resume=False):
        self.in_flight_at_start = self.tracker["now"]
        self.tracker["now"] += 1
        self.tracker["max"] = max(self.tracker["max"], self.tracker["now"])
        try:
            await asyncio.sleep(self.delay)
            return f"{self.label}:{user_input}"
        finally:
            self.tracker["now"] -= 1


class _FailingWorker(AbstractAgent):
    async def arun(self, user_input, *, resume=False):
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
        for m in manager.transcript.messages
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
    inner_manager = build_worker_manager(inner_llm, [_ro_tool("leaf")])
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
    planner = SettablePlanner()
    worker = SimpleAgent(
        llm=llm,
        planner=planner,
        tool_executor=ToolExecutor(ToolRegistry()),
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


def test_a_planner_passed_brings_its_registry_and_the_workers_join_it():
    llm = ChatModel(ScriptedAdapter([]))
    planner = MinimalPlanner(llm, ToolRegistry())
    tool = _ro_tool("alpha")
    manager = build_worker_manager(llm, [tool], planner=planner)
    assert manager.planner is planner
    assert planner.tool_registry.get_all_tools() == {"alpha": tool}


@pytest.mark.parametrize(
    "keyword", [{"prompt_builder": PromptBuilder()}, {"max_actions_per_turn": 2}]
)
def test_with_a_planner_the_shipped_planners_keywords_are_refused(keyword):
    llm = ChatModel(ScriptedAdapter([]))
    planner = MinimalPlanner(llm, ToolRegistry())
    with pytest.raises(ConfigurationError, match="planner="):
        build_worker_manager(llm, [_ro_tool("alpha")], planner=planner, **keyword)
    assert planner.tool_registry.get_all_tools() == {}


def test_helper_owned_kwargs_rejected_with_typed_error():
    # tool_executor= is constructed by the helper and planner= must be a
    # planner; either must fail with the framework's typed error, not a raw
    # TypeError from an internal frame.
    llm = ChatModel(ScriptedAdapter([]))
    with pytest.raises(ConfigurationError, match="AbstractPlanner"):
        build_worker_manager(llm, [_ro_tool("alpha")], planner=object())  # pyright: ignore[reportArgumentType]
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
        planner=SettablePlanner(),
        tool_executor=leaf_executor,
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
        planner=SettablePlanner(),
        tool_executor=leaf_executor,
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
        planner=SettablePlanner(tool_registry=reg_a),
        tool_executor=ToolExecutor(reg_a),
    )
    worker_b = SimpleAgent(
        llm=ChatModel(ScriptedAdapter([])),
        planner=SettablePlanner(tool_registry=reg_b),
        tool_executor=ToolExecutor(reg_b),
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


class _CustomWorker(AbstractAgent):
    """A worker with a model and no executor, declaring the bus it is given."""

    def __init__(self, llm, events):
        self.llm, self.events = llm, events

    async def arun(self, user_input, *, resume=False):
        assert self.llm is not None
        return (
            await self.llm.ainvoke([Message.user(f"ROLE-custom {user_input}")])
        ).text


def _routed_model(made, delegates):
    """One model shared by every agent; made maps each call's digest to its agent.

    A call whose text holds ROLE-<name> is that worker's and answers at once;
    any other is the manager's, which delegates to every name in delegates and
    then answers.
    """

    async def reply(request):
        text = "\n".join(m.text for m in request.messages)
        who = next((n for n in ("alpha", "beta", "custom") if f"ROLE-{n}" in text), "")
        made[request.request_digest] = who or "manager"
        await asyncio.sleep(0.02)
        if who:
            final = {"tool_name": "final_answer", "tool_input": {"text": who}}
            return json.dumps({"thought": "done", "action": final})
        if "<observation" in text:
            return json.dumps(_final("all done"))
        return json.dumps(_turn("delegate", *((n, "part") for n in delegates)))

    return ChatModel(
        FakeAdapter(reply, capabilities=fake_capabilities(streaming=False))
    )


def _react_worker(llm, name):
    registry = ToolRegistry()
    return SimpleAgent(
        llm,
        ReActPlanner(llm, registry),
        tool_executor=ToolExecutor(registry),
        role_description=f"ROLE-{name}",
    )


def _manager_and_workers(llm):
    alpha, beta = _react_worker(llm, "alpha"), _react_worker(llm, "beta")
    tools = [_ro_tool("alpha", worker=alpha), _ro_tool("beta", worker=beta)]
    manager = build_worker_manager(llm, tools, max_actions_per_turn=2)
    buses = {"manager": manager.events, "alpha": alpha.events, "beta": beta.events}
    return buses, manager.arun("do both")


def _gathered_peers(llm):
    alpha, beta = _react_worker(llm, "alpha"), _react_worker(llm, "beta")
    return {"alpha": alpha.events, "beta": beta.events}, asyncio.gather(
        alpha.arun("go"), beta.arun("go")
    )


def _custom_worker(events):
    def build(llm):
        custom = _CustomWorker(llm, events)
        manager = build_worker_manager(llm, [_ro_tool("custom", worker=custom)])
        buses = {"manager": manager.events}
        if events is not None:
            buses["custom"] = events
        return buses, manager.arun("ask custom")

    return build


@pytest.mark.parametrize(
    "delegates, build",
    [
        (("alpha", "beta"), _manager_and_workers),
        ((), _gathered_peers),
        (("custom",), _custom_worker(None)),
        (("custom",), _custom_worker(AgentEventBus())),
    ],
    ids=["manager_and_workers", "gathered_peers", "custom_no_bus", "custom_bus"],
)
def test_each_agents_bus_hears_its_own_model_calls_on_a_shared_model(delegates, build):
    """Every agent on one model hears its own calls, and a worker with no bus none."""
    made = {}

    async def scenario():
        buses, run = build(_routed_model(made, delegates))
        heard = {name: [] for name in buses}
        for name, bus in buses.items():
            for kind in (ModelRequestEvent, ModelInvocationEvent):
                bus.subscribe(kind, lambda e, n=name: heard[n].append(e.request_digest))
        await asyncio.wait_for(run, 10)
        return heard

    heard = asyncio.run(scenario())
    calls = list(made.values())
    assert set(delegates) | set(heard) <= set(calls)
    whose = {name: sorted(made[d] for d in digests) for name, digests in heard.items()}
    assert whose == {name: [name] * 2 * calls.count(name) for name in heard}
