"""Security-manager propagation onto worker agents.

A team built with a security manager but no capability bag enforces no
grants, so every worker runs its own model and tools the way a standalone
agent under that manager does. A team with a bag keeps default deny: each
worker executor carries an empty bag until its delegation installs the
attenuated child bag, so a direct worker run outside a delegation is
refused and a delegated run sees exactly the attenuated grants.
"""

import asyncio
import json
from typing import AsyncGenerator, Generator, List, Optional

import pytest

from fairlib.core.budget import BudgetScope
from fairlib.core.capability_bag import CapabilityBag
from fairlib.core.errors import CapabilityDeniedError, ConfigurationError
from fairlib.core.events import BoundedRunEvent, BudgetExceededEvent
from fairlib.core.interfaces.llm import (
    GENERATION_OPTION_NAMES,
    AbstractChatModel,
    ModelCapabilities,
    ModelDescription,
)
from fairlib.core.interfaces.tools import (
    VERIFIED_NO_AGENT_SIDE_EGRESS,
    AbstractTool,
    SideEffect,
    StringInput,
    TextResult,
    ToolOutput,
)
from fairlib.core.message import Message
from fairlib.core.sandbox import CODE_RUN_ENTRY_POINT, IsolationLevel
from fairlib.core.security_context import current_security_manager
from fairlib.modules.action.executor import ToolExecutor
from fairlib.modules.action.tools.registry import ToolRegistry
from fairlib.modules.agent.factory import AgentFactory
from fairlib.modules.agent.simple_agent import SimpleAgent
from fairlib.modules.agent.worker_manager import build_worker_manager
from fairlib.modules.agent.worker_tool import WorkerAgentTool
from fairlib.modules.memory.base import WorkingMemory
from fairlib.modules.planning.react_planner import ReActPlanner
from fairlib.modules.security.basic_security_manager import BasicSecurityManager

MODEL_ID = "fake-team-model"


class _ScriptedModel(AbstractChatModel):
    """A chat model that enforces the bound bag and replays scripted turns.

    Each call records the capability bag bound at the time of the call, before
    the bag is enforced, so a test sees which grants every call ran under,
    a refused call included.
    """

    model_name = MODEL_ID

    def __init__(self, replies: List[str]) -> None:
        self._replies = list(replies)
        self.seen_bags: List[Optional[CapabilityBag]] = []

    def bind_event_bus(self, bus) -> None:
        pass

    def _next(self) -> Message:
        manager = current_security_manager()
        self.seen_bags.append(
            manager.get_capability_bag() if manager is not None else None
        )
        self._enforce_model_capability()
        return Message(role="assistant", content=self._replies.pop(0))

    def invoke(self, messages, **kwargs) -> Message:
        return self._next()

    async def ainvoke(self, messages, **kwargs) -> Message:
        return self._next()

    def stream(self, messages, **kwargs) -> Generator[Message, None, None]:
        yield self._next()

    async def astream(self, messages, **kwargs) -> AsyncGenerator[Message, None]:
        yield self._next()

    def get_model_capabilities(self) -> ModelCapabilities:
        return ModelCapabilities(
            streaming=False,
            tool_calling=False,
            vision=False,
            max_context_window=None,
            generation_options=frozenset(GENERATION_OPTION_NAMES),
            tool_results=False,
            max_stop_sequences=None,
        )

    def describe_config(self) -> ModelDescription:
        return ModelDescription(
            adapter="_ScriptedModel",
            model_name=MODEL_ID,
            provider="mal",
            adapter_kwargs={},
        )


def _manager_delegates(worker: str, subtask: str) -> str:
    return json.dumps(
        {
            "thought": "delegate",
            "actions": [{"tool_name": worker, "tool_input": {"subtask": subtask}}],
        }
    )


def _manager_final(text: str) -> str:
    return json.dumps(
        {
            "thought": "done",
            "actions": [{"tool_name": "final_answer", "tool_input": {"text": text}}],
        }
    )


def _worker_final(text: str) -> str:
    return json.dumps(
        {
            "thought": "done",
            "action": {"tool_name": "final_answer", "tool_input": {"text": text}},
        }
    )


def _team_document(tmp_path) -> str:
    config = tmp_path / "team.json"
    config.write_text(
        json.dumps(
            {
                "version": "1.0",
                "type": "multi_agent",
                "manager": {"prompts": {"role_definition": "Coordinates."}},
                "workers": {
                    "Calculator": {
                        "prompts": {"role_definition": "Does arithmetic."},
                        "agent": {"tools": ["SafeCalculatorTool"], "max_steps": 3},
                    }
                },
                "max_delegation_steps": 4,
            }
        )
    )
    return str(config)


def _delegation_observation(manager: SimpleAgent) -> str:
    history = manager.memory.get_history()
    return "\n".join(str(message.content) for message in history)


def test_load_multi_team_without_a_bag_runs_its_delegation(tmp_path) -> None:
    """A loaded team with no configured bag delegates and the worker answers."""
    llm = _ScriptedModel(
        [
            _manager_delegates("Calculator", "12 * 7"),
            _worker_final("84"),
            _manager_final("The answer is 84."),
        ]
    )
    manager = AgentFactory(llm).load_multi(_team_document(tmp_path))

    answer = asyncio.run(manager.arun("What is 12 * 7?"))

    assert answer == "The answer is 84."
    assert "84" in _delegation_observation(manager)
    assert "not granted" not in _delegation_observation(manager)
    # Every call, the worker's included, ran with no bag in force.
    assert llm.seen_bags == [None, None, None]


def test_unconfigured_team_worker_executor_carries_no_bag(tmp_path) -> None:
    """With no bag anywhere, the propagated worker manager enforces none."""
    llm = _ScriptedModel([])
    manager = AgentFactory(llm).load_multi(_team_document(tmp_path))
    tool = manager.planner.tool_registry.get_by_name("Calculator")
    worker_manager = tool.worker.tool_executor.security_manager

    assert worker_manager is not None
    assert worker_manager.get_capability_bag() is None


def _simple_worker(llm: AbstractChatModel) -> SimpleAgent:
    registry = ToolRegistry()
    return SimpleAgent(
        llm=llm,
        planner=ReActPlanner(llm, registry),
        tool_executor=ToolExecutor(registry),
        memory=WorkingMemory(),
        max_steps=3,
        stateless=True,
    )


def test_security_manager_without_bag_lets_worker_run() -> None:
    """build_worker_manager with a bag-less manager does not deny the worker."""
    llm = _ScriptedModel(
        [
            _manager_delegates("helper", "say hi"),
            _worker_final("hi"),
            _manager_final("hi"),
        ]
    )
    tool = WorkerAgentTool(
        _simple_worker(llm),
        name="helper",
        description="Says hi.",
        side_effect=SideEffect.READ_ONLY,
    )
    manager = build_worker_manager(llm, [tool], security_manager=BasicSecurityManager())

    assert asyncio.run(manager.arun("greet")) == "hi"
    assert "not granted" not in _delegation_observation(manager)
    assert llm.seen_bags == [None, None, None]


def test_parent_bag_worker_runs_only_under_the_attenuated_child_bag() -> None:
    """With a parent bag, the delegated worker sees the attenuated child."""
    llm = _ScriptedModel(
        [
            _manager_delegates("helper", "say hi"),
            _worker_final("hi"),
            _manager_final("hi"),
        ]
    )
    worker = _simple_worker(llm)
    tool = WorkerAgentTool(
        worker,
        name="helper",
        description="Says hi.",
        side_effect=SideEffect.READ_ONLY,
    )
    parent = CapabilityBag.from_grants(
        tools=["helper", "shell"], path_prefixes=["/tmp"], models=[MODEL_ID]
    )
    manager = build_worker_manager(llm, [tool], capability_bag=parent)

    # Between delegations the worker is fail-closed: an empty bag.
    idle = worker.tool_executor.security_manager.get_capability_bag()
    assert idle == CapabilityBag()

    assert asyncio.run(manager.arun("greet")) == "hi"
    assert "not granted" not in _delegation_observation(manager)
    manager_bag, worker_bag, final_bag = llm.seen_bags
    assert manager_bag == parent
    assert final_bag == parent
    # The worker's call ran under the child: its model only, no tools,
    # paths or hosts it did not request.
    assert worker_bag is not None
    assert worker_bag.models == frozenset({MODEL_ID})
    assert worker_bag.tools == frozenset()
    assert worker_bag.path_prefixes == frozenset()
    assert worker_bag.hosts == frozenset()
    # After the delegation the executor is back to the empty bag.
    assert worker.tool_executor.security_manager.get_capability_bag() == idle


def test_parent_bag_direct_worker_run_is_refused() -> None:
    """A worker of a bagged team run outside a delegation is denied."""
    llm = _ScriptedModel([_worker_final("hi")])
    worker = _simple_worker(llm)
    tool = WorkerAgentTool(worker, name="helper", description="Says hi.")
    parent = CapabilityBag.from_grants(tools=["helper"], models=[MODEL_ID])
    build_worker_manager(llm, [tool], capability_bag=parent)

    with pytest.raises(CapabilityDeniedError, match="not granted"):
        asyncio.run(worker.arun("hi"))


def test_tool_parent_bag_keeps_worker_fail_closed_without_manager_bag() -> None:
    """A tool that attenuates on its own parent bag stays fail-closed idle."""
    llm = _ScriptedModel([])
    worker = _simple_worker(llm)
    tool = WorkerAgentTool(
        worker,
        name="helper",
        description="Says hi.",
        parent_bag=CapabilityBag.from_grants(models=[MODEL_ID]),
    )
    build_worker_manager(llm, [tool], security_manager=BasicSecurityManager())

    assert worker.tool_executor.security_manager.get_capability_bag() == (
        CapabilityBag()
    )


def test_manager_bag_without_parent_bag_keeps_worker_fail_closed() -> None:
    """A manager that carries a bag never hands its worker an open manager."""
    llm = _ScriptedModel([])
    worker = _simple_worker(llm)
    tool = WorkerAgentTool(worker, name="helper", description="Says hi.")
    bagged = BasicSecurityManager(
        capability_bag=CapabilityBag.from_grants(tools=["helper"], models=[MODEL_ID])
    )
    build_worker_manager(llm, [tool], security_manager=bagged)

    assert worker.tool_executor.security_manager.get_capability_bag() == (
        CapabilityBag()
    )


class _BoundedProbeTool(AbstractTool):
    """Asks the bound manager for a run it refuses before any child starts."""

    name = "bounded_probe"
    description = "Asks the bound security manager for a bounded run."
    input_schema = StringInput
    output_schema = TextResult
    side_effect = SideEffect.READ_ONLY

    async def acall(self, tool_input: StringInput) -> ToolOutput:
        manager = current_security_manager()
        assert manager is not None
        try:
            manager.run_bounded(
                CODE_RUN_ENTRY_POINT,
                {"code": "pass"},
                required=IsolationLevel.BOUNDED,
                tool_name=self.name,
            )
        except ConfigurationError:
            return TextResult(result="refused")
        return TextResult(result="ran")


class _ExternalProbeTool(AbstractTool):
    """An EXTERNAL tool the manager's per-run ceiling meters."""

    name = "external_probe"
    description = "Reaches an external system."
    input_schema = StringInput
    output_schema = TextResult
    side_effect = SideEffect.EXTERNAL
    network_egress = VERIFIED_NO_AGENT_SIDE_EGRESS

    async def acall(self, tool_input: StringInput) -> ToolOutput:
        return TextResult(result="reached")


def _worker_calls(tool_name: str) -> str:
    return json.dumps(
        {
            "thought": "call",
            "action": {"tool_name": tool_name, "tool_input": {"input": "x"}},
        }
    )


def _worker_with(llm: AbstractChatModel, tool: AbstractTool) -> SimpleAgent:
    registry = ToolRegistry()
    registry.register_tool(tool)
    return SimpleAgent(
        llm=llm,
        planner=ReActPlanner(llm, registry),
        tool_executor=ToolExecutor(registry),
        memory=WorkingMemory(),
        max_steps=4,
        stateless=True,
    )


def test_a_worker_bounded_run_event_reaches_the_manager_bus() -> None:
    """A bounded run a worker's tool asks for is reported on the manager's bus."""
    llm = _ScriptedModel(
        [
            _manager_delegates("helper", "probe"),
            _worker_calls("bounded_probe"),
            _worker_final("probed"),
            _manager_final("done"),
        ]
    )
    worker = _worker_with(llm, _BoundedProbeTool())
    tool = WorkerAgentTool(worker, name="helper", description="Probes.")
    manager = build_worker_manager(llm, [tool], security_manager=BasicSecurityManager())
    seen: List[BoundedRunEvent] = []
    manager.events.subscribe(BoundedRunEvent, seen.append)

    assert asyncio.run(manager.arun("probe")) == "done"

    assert [event.outcome for event in seen] == [BoundedRunEvent.Outcome.REFUSED]
    assert seen[0].tool_name == "bounded_probe"


def test_a_worker_budget_exceeded_event_reaches_the_manager_bus() -> None:
    """A worker crossing the manager's EXTERNAL ceiling is reported on the manager's bus."""
    llm = _ScriptedModel(
        [
            _manager_delegates("helper", "reach twice"),
            _worker_calls("external_probe"),
            _worker_calls("external_probe"),
            _worker_final("reached"),
            _manager_final("done"),
        ]
    )
    worker = _worker_with(llm, _ExternalProbeTool())
    tool = WorkerAgentTool(worker, name="helper", description="Reaches out.")
    manager = build_worker_manager(
        llm, [tool], security_manager=BasicSecurityManager(external_call_ceiling=1)
    )
    seen: List[BudgetExceededEvent] = []
    manager.events.subscribe(BudgetExceededEvent, seen.append)

    assert asyncio.run(manager.arun("reach")) == "done"

    assert len(seen) == 1
    assert seen[0].scope is BudgetScope.EXTERNAL_TOOL
    assert seen[0].limit == 1.0
