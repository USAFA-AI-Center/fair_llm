# tests/modules/agent/test_worker_security_propagation.py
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
from typing import List, Optional

import pytest

from fairlib.conformance.partners import MinimalCommunicator
from fairlib.core.budget import BudgetScope
from fairlib.core.capability_bag import CapabilityBag
from fairlib.core.chat_model import ChatModel
from fairlib.core.errors import (
    CapabilityAttenuationError,
    CapabilityDeniedError,
    ConfigurationError,
    SandboxUnavailableError,
)
from fairlib.core.events import BoundedRunEvent, BudgetExceededEvent
from fairlib.core.interfaces.agent import AbstractAgent
from fairlib.core.interfaces.tools import AbstractTool
from fairlib.core.sandbox import IsolationLevel
from fairlib.core.security_context import current_security_manager
from fairlib.core.security_manager import SecurityManager
from fairlib.core.tool_declarations import VERIFIED_NO_AGENT_SIDE_EGRESS
from fairlib.core.tool_executor import ToolExecutor
from fairlib.core.tool_registry import ToolRegistry
from fairlib.core.types import (
    ModelDescription,
    SideEffect,
    StringInput,
    TextResult,
    ToolCallContext,
    ToolOutput,
)
from fairlib.modules.agent.factory import AgentFactory
from fairlib.modules.agent.simple_agent import SimpleAgent
from fairlib.modules.agent.worker_manager import build_worker_manager
from fairlib.modules.agent.worker_tool import WorkerAgentTool
from fairlib.modules.planning.react_planner import ReActPlanner
from fairlib.modules.security.local_workspace import LocalWorkspace
from tests.fake_adapter import FakeAdapter, fake_capabilities
from tests.tool_context import call_context

MODEL_ID = "fake-team-model"


class _ScriptedAdapter(FakeAdapter):
    """Replays scripted turns, recording the capability bag bound at each call.

    ChatModel's capability gate runs first, so a refused call reaches no adapter and
    records nothing.
    """

    def __init__(self, replies: List[str]) -> None:
        remaining = list(replies)
        self.seen_bags: List[Optional[CapabilityBag]] = []

        def answer(request) -> str:
            manager = current_security_manager()
            self.seen_bags.append(
                manager.get_capability_bag() if manager is not None else None
            )
            return remaining.pop(0)

        super().__init__(
            answer,
            capabilities=fake_capabilities(streaming=False),
            description=ModelDescription("_scripted_model", MODEL_ID, "mal", {}),
        )


def _scripted_model(replies: List[str]) -> ChatModel:
    return ChatModel(_ScriptedAdapter(replies))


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
                        "agent": {"tools": ["SimpleCalculatorTool"], "max_steps": 3},
                    }
                },
                "max_delegation_steps": 4,
            }
        )
    )
    return str(config)


def _delegation_observation(manager: SimpleAgent) -> str:
    history = list(manager.transcript.messages)
    return "\n".join(str(message.text) for message in history)


@pytest.mark.asyncio
async def test_load_multi_team_without_a_bag_runs_its_delegation(tmp_path) -> None:
    """A loaded team with no configured bag delegates and the worker answers."""
    adapter = _ScriptedAdapter(
        [
            _manager_delegates("Calculator", "12 * 7"),
            _worker_final("84"),
            _manager_final("The answer is 84."),
        ]
    )
    llm = ChatModel(adapter)
    manager = await AgentFactory(llm).load_multi(_team_document(tmp_path))

    answer = await manager.arun("What is 12 * 7?")

    assert answer == "The answer is 84."
    assert "84" in _delegation_observation(manager)
    assert "not granted" not in _delegation_observation(manager)
    # Every call, the worker's included, ran with no bag in force.
    assert adapter.seen_bags == [None, None, None]


@pytest.mark.asyncio
async def test_unconfigured_team_worker_executor_carries_no_bag(tmp_path) -> None:
    """With no bag anywhere, the propagated worker manager enforces none."""
    llm = _scripted_model([])
    manager = await AgentFactory(llm).load_multi(_team_document(tmp_path))
    registry = manager.planner.tool_registry
    assert registry is not None
    tool = registry.get_by_name("Calculator")
    assert isinstance(tool, WorkerAgentTool)
    assert tool.worker.tool_executor is not None
    worker_manager = tool.worker.tool_executor.security_manager

    assert worker_manager is not None
    assert worker_manager.get_capability_bag() is None


def _simple_worker(llm: ChatModel) -> SimpleAgent:
    registry = ToolRegistry()
    return SimpleAgent(
        llm=llm,
        planner=ReActPlanner(llm, registry),
        tool_executor=ToolExecutor(registry),
        max_steps=3,
    )


def test_security_manager_without_bag_lets_worker_run() -> None:
    """build_worker_manager with a bag-less manager does not deny the worker."""
    adapter = _ScriptedAdapter(
        [
            _manager_delegates("helper", "say hi"),
            _worker_final("hi"),
            _manager_final("hi"),
        ]
    )
    llm = ChatModel(adapter)
    tool = WorkerAgentTool(
        _simple_worker(llm),
        name="helper",
        description="Says hi.",
        side_effect=SideEffect.READ_ONLY,
    )
    manager = build_worker_manager(
        llm, [tool], security_manager=SecurityManager(LocalWorkspace())
    )

    assert asyncio.run(manager.arun("greet")) == "hi"
    assert "not granted" not in _delegation_observation(manager)
    assert adapter.seen_bags == [None, None, None]


def test_parent_bag_worker_runs_only_under_the_attenuated_child_bag() -> None:
    """With a parent bag, the delegated worker sees the attenuated child."""
    adapter = _ScriptedAdapter(
        [
            _manager_delegates("helper", "say hi"),
            _worker_final("hi"),
            _manager_final("hi"),
        ]
    )
    llm = ChatModel(adapter)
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
    worker_manager = worker.tool_executor.security_manager
    assert worker_manager is not None
    idle = worker_manager.get_capability_bag()
    assert idle == CapabilityBag()

    assert asyncio.run(manager.arun("greet")) == "hi"
    assert "not granted" not in _delegation_observation(manager)
    manager_bag, worker_bag, final_bag = adapter.seen_bags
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
    assert worker.tool_executor.security_manager is not None
    assert worker.tool_executor.security_manager.get_capability_bag() == idle


def test_parent_bag_direct_worker_run_is_refused() -> None:
    """A worker of a bagged team run outside a delegation is denied."""
    llm = _scripted_model([_worker_final("hi")])
    worker = _simple_worker(llm)
    tool = WorkerAgentTool(worker, name="helper", description="Says hi.")
    parent = CapabilityBag.from_grants(tools=["helper"], models=[MODEL_ID])
    build_worker_manager(llm, [tool], capability_bag=parent)

    with pytest.raises(CapabilityDeniedError, match="not granted"):
        asyncio.run(worker.arun("hi"))


def test_tool_parent_bag_keeps_worker_fail_closed_without_manager_bag() -> None:
    """A tool that attenuates on its own parent bag stays fail-closed idle."""
    llm = _scripted_model([])
    worker = _simple_worker(llm)
    tool = WorkerAgentTool(
        worker,
        name="helper",
        description="Says hi.",
        parent_bag=CapabilityBag.from_grants(models=[MODEL_ID]),
    )
    build_worker_manager(
        llm, [tool], security_manager=SecurityManager(LocalWorkspace())
    )

    worker_manager = worker.tool_executor.security_manager
    assert worker_manager is not None
    assert worker_manager.get_capability_bag() == CapabilityBag()


def test_a_bagged_manager_with_no_capability_bag_is_refused() -> None:
    """A manager that carries a bag must be told which bag the workers run under."""
    llm = _scripted_model([])
    worker = _simple_worker(llm)
    tool = WorkerAgentTool(worker, name="helper", description="Says hi.")
    bagged = SecurityManager(
        LocalWorkspace(),
        capability_bag=CapabilityBag.from_grants(tools=["helper"], models=[MODEL_ID]),
    )
    with pytest.raises(ConfigurationError, match="capability_bag="):
        build_worker_manager(llm, [tool], security_manager=bagged)

    assert worker.tool_executor.security_manager is None
    assert tool.parent_bag is None


class _BoundedProbeTool(AbstractTool):
    """Asks the bound manager for a run it refuses before any child starts."""

    name = "bounded_probe"
    description = "Asks the bound security manager for a bounded run."
    input_schema = StringInput
    output_schema = TextResult
    side_effect = SideEffect.READ_ONLY

    async def acall(
        self, tool_input: StringInput, context: ToolCallContext
    ) -> ToolOutput:
        manager = current_security_manager()
        assert manager is not None
        try:
            await manager.arun_bounded(
                "fairlib.modules.security.sandbox_selftest:echo",
                {"value": 1},
                required=IsolationLevel.ISOLATED,
                tool_name=self.name,
            )
        except SandboxUnavailableError:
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

    async def acall(
        self, tool_input: StringInput, context: ToolCallContext
    ) -> ToolOutput:
        return TextResult(result="reached")


def _worker_calls(tool_name: str) -> str:
    return json.dumps(
        {
            "thought": "call",
            "action": {"tool_name": tool_name, "tool_input": {"input": "x"}},
        }
    )


def _worker_with(llm: ChatModel, tool: AbstractTool) -> SimpleAgent:
    registry = ToolRegistry()
    registry.register_tool(tool)
    return SimpleAgent(
        llm=llm,
        planner=ReActPlanner(llm, registry),
        tool_executor=ToolExecutor(registry),
        max_steps=4,
    )


def test_a_worker_bounded_run_event_reaches_the_manager_bus(
    isolation_unsupported,
) -> None:
    """A bounded run a worker's tool asks for is reported on the manager's bus."""
    llm = _scripted_model(
        [
            _manager_delegates("helper", "probe"),
            _worker_calls("bounded_probe"),
            _worker_final("probed"),
            _manager_final("done"),
        ]
    )
    worker = _worker_with(llm, _BoundedProbeTool())
    tool = WorkerAgentTool(worker, name="helper", description="Probes.")
    manager = build_worker_manager(
        llm,
        [tool],
        security_manager=SecurityManager(isolation_unsupported.workspace()),
    )
    seen: List[BoundedRunEvent] = []
    manager.events.subscribe(BoundedRunEvent, seen.append)

    assert asyncio.run(manager.arun("probe")) == "done"

    assert [event.outcome for event in seen] == [BoundedRunEvent.Outcome.REFUSED]
    assert seen[0].tool_name == "bounded_probe"


def test_a_worker_budget_exceeded_event_reaches_the_manager_bus() -> None:
    """A worker crossing the manager's EXTERNAL ceiling is reported on the manager's bus."""
    llm = _scripted_model(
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
        llm,
        [tool],
        security_manager=SecurityManager(LocalWorkspace(), external_call_ceiling=1),
    )
    seen: List[BudgetExceededEvent] = []
    manager.events.subscribe(BudgetExceededEvent, seen.append)

    assert asyncio.run(manager.arun("reach")) == "done"

    assert len(seen) == 1
    assert seen[0].scope is BudgetScope.EXTERNAL_TOOL
    assert seen[0].limit == 1.0


def test_an_explicit_empty_bag_denies_every_worker() -> None:
    """capability_bag=CapabilityBag() grants a delegation nothing, not even its model.

    The worker's default request names its model, which the empty bag does
    not grant, so the delegation is refused as widening its parent and the
    run ends with that refusal, typed, before the worker reaches its model.
    """
    adapter = _ScriptedAdapter(
        [
            _manager_delegates("helper", "say hi"),
            _manager_final("no answer"),
        ]
    )
    llm = ChatModel(adapter)
    worker = _simple_worker(llm)
    tool = WorkerAgentTool(worker, name="helper", description="Says hi.")
    bagged = SecurityManager(
        LocalWorkspace(),
        capability_bag=CapabilityBag.from_grants(tools=["helper"], models=[MODEL_ID]),
    )
    manager = build_worker_manager(
        llm, [tool], security_manager=bagged, capability_bag=CapabilityBag()
    )

    with pytest.raises(CapabilityAttenuationError, match=MODEL_ID):
        asyncio.run(manager.arun("greet"))
    assert tool.parent_bag == CapabilityBag()
    # The worker never reached its model: only the manager's first call ran.
    assert len(adapter.seen_bags) == 1


def test_a_capability_bag_wider_than_the_managers_bag_is_refused() -> None:
    """The workers' bag lies inside the manager's own; the excess is named."""
    llm = _scripted_model([])
    tool = WorkerAgentTool(_simple_worker(llm), name="helper", description="Hi.")
    bagged = SecurityManager(
        LocalWorkspace(),
        capability_bag=CapabilityBag.from_grants(tools=["helper"], models=[MODEL_ID]),
    )
    wider = CapabilityBag.from_grants(tools=["helper", "shell"], models=[MODEL_ID])
    with pytest.raises(CapabilityAttenuationError, match="shell"):
        build_worker_manager(llm, [tool], security_manager=bagged, capability_bag=wider)
    assert tool.parent_bag is None


def test_a_capability_bag_inside_the_managers_bag_is_accepted() -> None:
    """A subset of the manager's bag is stamped as the workers' parent bag."""
    llm = _scripted_model([])
    tool = WorkerAgentTool(_simple_worker(llm), name="helper", description="Hi.")
    bagged = SecurityManager(
        LocalWorkspace(),
        capability_bag=CapabilityBag.from_grants(
            tools=["helper", "shell"], models=[MODEL_ID]
        ),
    )
    narrower = CapabilityBag.from_grants(tools=["helper"], models=[MODEL_ID])
    manager = build_worker_manager(
        llm, [tool], security_manager=bagged, capability_bag=narrower
    )
    assert tool.parent_bag == narrower
    assert manager.tool_executor.security_manager is bagged


class _RecordingCommunicator(MinimalCommunicator):
    def __init__(self) -> None:
        super().__init__()
        self.registered: List[str] = []

    async def aregister_agent(self, agent_id: str) -> None:
        self.registered.append(agent_id)
        await super().aregister_agent(agent_id)


def test_a_refused_build_leaves_every_caller_object_unchanged() -> None:
    """A build refused by the dry walk registers, stamps and clones nothing."""
    llm = _scripted_model([])
    first_worker = _simple_worker(llm)
    first = WorkerAgentTool(first_worker, name="first", description="First.")
    second = WorkerAgentTool(
        _simple_worker(llm),
        name="second",
        description="Second.",
        worker_bag=CapabilityBag.from_grants(models=[MODEL_ID]),
    )
    communicator = _RecordingCommunicator()
    with pytest.raises(ConfigurationError, match="second"):
        build_worker_manager(
            llm,
            [first, second],
            security_manager=SecurityManager(LocalWorkspace()),
            communicator=communicator,
        )
    assert communicator.registered == []
    assert first.communicator is None and second.communicator is None
    assert first.parent_agent_id == "manager"
    assert first_worker.tool_executor.security_manager is None


async def _grants_team(tmp_path, llm, **grants: List[str]) -> SimpleAgent:
    import fairlib.core.config as config_mod
    from fairlib.core.config_schemas import GrantsSettings

    config_mod.settings.security.grants = GrantsSettings(**grants)
    return await AgentFactory(llm).load_multi(_team_document(tmp_path))


@pytest.mark.asyncio
async def test_a_factory_team_under_grants_runs_its_workers_under_that_bag(
    tmp_path, restore_settings_singleton
) -> None:
    """security.grants is the team's bag; each worker runs under its attenuation."""
    adapter = _ScriptedAdapter(
        [
            _manager_delegates("Calculator", "12 * 7"),
            _worker_final("84"),
            _manager_final("The answer is 84."),
        ]
    )
    llm = ChatModel(adapter)
    manager = await _grants_team(
        tmp_path, llm, tools=["Calculator", "simple_calculator"], models=[MODEL_ID]
    )
    assert manager.tool_executor.security_manager is not None
    settings_bag = manager.tool_executor.security_manager.get_capability_bag()
    assert settings_bag is not None

    assert (await manager.arun("What is 12 * 7?")) == "The answer is 84."
    manager_bag, worker_bag, final_bag = adapter.seen_bags
    assert manager_bag == settings_bag and final_bag == settings_bag
    assert worker_bag is not None and worker_bag.is_subset_of(settings_bag)
    assert worker_bag.tools == frozenset({"simple_calculator"})


@pytest.mark.asyncio
async def test_grants_that_omit_a_worker_name_deny_its_delegation(
    tmp_path, restore_settings_singleton
) -> None:
    """The manager checks each worker's tool name against security.grants.tools."""
    from fairlib.core.events import ToolCallPostEvent

    llm = _scripted_model(
        [
            _manager_delegates("Calculator", "12 * 7"),
            _manager_final("Calculator was refused."),
        ]
    )
    manager = await _grants_team(
        tmp_path, llm, tools=["simple_calculator"], models=[MODEL_ID]
    )
    posts: List[ToolCallPostEvent] = []
    manager.events.subscribe(ToolCallPostEvent, posts.append)

    assert (await manager.arun("What is 12 * 7?")) == "Calculator was refused."
    (post,) = posts
    assert post.error is not None
    cause = post.error.__cause__
    assert isinstance(cause, CapabilityDeniedError)
    assert cause.resource == "Calculator"


@pytest.mark.asyncio
async def test_a_nested_worker_document_runs_under_the_settings_bag(
    tmp_path, restore_settings_singleton
) -> None:
    """A worker's own worker runs inside the settings grants, never wider."""
    import fairlib.core.config as config_mod
    from fairlib.core.config_schemas import GrantsSettings

    config = tmp_path / "nested.json"
    config.write_text(
        json.dumps(
            {
                "version": "1.0",
                "type": "multi_agent",
                "manager": {"prompts": {"role_definition": "Coordinates."}},
                "workers": {
                    "Researcher": {
                        "prompts": {"role_definition": "Researches."},
                        "agent": {"tools": [], "max_steps": 3},
                        "workers": {
                            "Calculator": {
                                "prompts": {"role_definition": "Does arithmetic."},
                                "agent": {
                                    "tools": ["SimpleCalculatorTool"],
                                    "max_steps": 3,
                                },
                            }
                        },
                    }
                },
                "max_delegation_steps": 4,
            }
        )
    )
    adapter = _ScriptedAdapter(
        [
            _manager_delegates("Researcher", "work out 12 * 7"),
            json.dumps(
                {
                    "thought": "delegate",
                    "action": {
                        "tool_name": "Calculator",
                        "tool_input": {"subtask": "12 * 7"},
                    },
                }
            ),
            _worker_final("84"),
            _worker_final("84"),
            _manager_final("84"),
        ]
    )
    llm = ChatModel(adapter)
    config_mod.settings.security.grants = GrantsSettings(
        tools=["Researcher", "Calculator", "simple_calculator"], models=[MODEL_ID]
    )
    manager = await AgentFactory(llm).load_multi(str(config))
    assert manager.tool_executor.security_manager is not None
    settings_bag = manager.tool_executor.security_manager.get_capability_bag()
    assert settings_bag is not None

    assert (await manager.arun("What is 12 * 7?")) == "84"
    assert "not granted" not in _delegation_observation(manager)
    assert len(adapter.seen_bags) == 5
    for bag in adapter.seen_bags:
        assert bag is not None and bag.is_subset_of(settings_bag)


@pytest.mark.parametrize("order", ["leaf-first", "mid-first"])
def test_a_worker_tool_reached_under_two_ceilings_is_refused(order: str) -> None:
    """A tool both on the roster and nested under another worker has no single ceiling."""
    llm = _scripted_model([])
    leaf_worker = _worker_with(llm, _ExternalProbeTool())
    leaf = WorkerAgentTool(leaf_worker, name="leaf", description="Leaf.")
    mid = WorkerAgentTool(_worker_with(llm, leaf), name="mid", description="Mid.")
    team = CapabilityBag.from_grants(
        tools=["leaf", "mid", "external_probe"], models=[MODEL_ID]
    )
    roster = [leaf, mid] if order == "leaf-first" else [mid, leaf]
    with pytest.raises(ConfigurationError, match="'leaf'") as info:
        build_worker_manager(
            llm,
            roster,
            security_manager=SecurityManager(LocalWorkspace(), capability_bag=team),
            capability_bag=team,
        )
    assert "two different capability ceilings" in str(info.value)
    assert leaf.parent_bag is None and mid.parent_bag is None
    assert leaf_worker.tool_executor.security_manager is None


def test_a_worker_tool_reached_twice_under_one_ceiling_builds() -> None:
    """The same tool reached on two paths under an equal ceiling is wired once."""
    llm = _scripted_model([])
    leaf = WorkerAgentTool(
        _worker_with(llm, _ExternalProbeTool()), name="leaf", description="Leaf."
    )
    team = CapabilityBag.from_grants(
        tools=["leaf", "mid", "external_probe"], models=[MODEL_ID]
    )
    mid = WorkerAgentTool(
        _worker_with(llm, leaf), name="mid", description="Mid.", worker_bag=team
    )
    build_worker_manager(
        llm,
        [leaf, mid],
        security_manager=SecurityManager(LocalWorkspace(), capability_bag=team),
        capability_bag=team,
    )
    assert leaf.parent_bag == team


class _DuckSecurityManager:
    """A security manager that is not a SecurityManager."""

    input_screen = None

    def bind_event_bus(self, bus: object) -> None:
        self.bus = bus


def test_a_security_manager_outside_the_interface_is_refused_typed() -> None:
    llm = _scripted_model([])
    leaf = WorkerAgentTool(_simple_worker(llm), name="leaf", description="Leaf.")
    with pytest.raises(ConfigurationError, match="_DuckSecurityManager") as info:
        build_worker_manager(
            llm,
            [leaf],
            security_manager=_DuckSecurityManager(),  # type: ignore[arg-type]
        )
    assert "SecurityManager" in str(info.value)
    assert leaf.parent_bag is None


def _leaf_tool(llm: ChatModel, **kwargs: object) -> WorkerAgentTool:
    return WorkerAgentTool(
        _worker_with(llm, _ExternalProbeTool()),
        name="leaf",
        description="Leaf.",
        **kwargs,  # type: ignore[arg-type]
    )


def _team(llm: ChatModel, tool: WorkerAgentTool, bag: CapabilityBag):
    return build_worker_manager(
        llm,
        [tool],
        security_manager=SecurityManager(LocalWorkspace(), capability_bag=bag),
        capability_bag=bag,
    )


_WIDE = CapabilityBag.from_grants(
    tools=["leaf", "external_probe", "shell"], path_prefixes=["/"], models=[MODEL_ID]
)
_NARROW = CapabilityBag.from_grants(tools=["leaf"], models=[MODEL_ID])


def test_a_worker_tool_wired_by_one_team_is_refused_by_a_team_under_another_ceiling() -> (
    None
):
    """The stamp an earlier build wrote is held to the later build's ceiling, before any change."""
    llm = _scripted_model([])
    leaf = _leaf_tool(llm)
    _team(llm, leaf, _WIDE)
    assert leaf.parent_bag == _WIDE
    with pytest.raises(ConfigurationError) as info:
        _team(llm, leaf, _NARROW)
    assert "'leaf'" in str(info.value)
    assert "parent_bag" in str(info.value)
    assert leaf.parent_bag == _WIDE


def test_a_reused_worker_tool_never_delegates_under_the_earlier_wider_team_bag() -> (
    None
):
    """The narrow team is never built, so no delegation of it runs under the wide stamp."""
    llm = _scripted_model([])
    leaf = _leaf_tool(
        llm,
        worker_bag=CapabilityBag.from_grants(tools=["shell"], path_prefixes=["/etc"]),
    )
    _team(llm, leaf, _WIDE)
    with pytest.raises(ConfigurationError, match="'leaf'"):
        _team(llm, leaf, _NARROW)


def test_a_hand_wired_parent_bag_other_than_the_builds_ceiling_is_refused() -> None:
    """A parent_bag set by hand is held to the build's ceiling, wider or narrower."""
    llm = _scripted_model([])
    for preset in (_WIDE, CapabilityBag.from_grants(tools=["leaf"])):
        leaf = _leaf_tool(llm, parent_bag=preset)
        with pytest.raises(ConfigurationError, match="'leaf'"):
            _team(llm, leaf, _NARROW)
        assert leaf.parent_bag == preset
        assert leaf.worker.tool_executor is not None
        assert leaf.worker.tool_executor.security_manager is None


def test_a_worker_tool_reused_in_an_identical_team_builds_again() -> None:
    """Reusing a tool under an equal ceiling, or with a hand-wired equal bag, still builds."""
    llm = _scripted_model([])
    leaf = _leaf_tool(llm)
    _team(llm, leaf, _NARROW)
    _team(llm, leaf, CapabilityBag.from_grants(tools=["leaf"], models=[MODEL_ID]))
    assert leaf.parent_bag == _NARROW
    preset = _leaf_tool(llm, parent_bag=_NARROW)
    _team(llm, preset, _NARROW)
    assert preset.parent_bag == _NARROW


def test_a_hand_wired_parent_bag_stands_in_a_team_built_with_no_ceiling() -> None:
    """With no capability_bag the build computes no ceiling, and the tool's own parent_bag is its bound."""
    llm = _scripted_model([])
    leaf = _leaf_tool(llm, parent_bag=_NARROW)
    build_worker_manager(llm, [leaf])
    assert leaf.parent_bag == _NARROW


class _RecordingWorker(AbstractAgent):
    """A bare worker that records each delegation it runs."""

    def __init__(self) -> None:
        self.runs: List[str] = []

    async def arun(self, user_input: object, **kwargs: object) -> str:  # type: ignore[override]
        self.runs.append(str(user_input))
        return "ran"


@pytest.mark.parametrize("worker_bag", [_WIDE, None], ids=["worker-bag", "derived"])
def test_a_worker_tool_wired_after_the_build_with_a_wider_parent_bag_is_refused(
    worker_bag: Optional[CapabilityBag],
) -> None:
    """A delegation whose child bag reaches outside the delegating run's bag ends the run typed."""
    narrow = CapabilityBag.from_grants(tools=["leaf", "late"], models=[MODEL_ID])
    adapter = _ScriptedAdapter(
        [_manager_delegates("late", "go"), _manager_final("done")]
    )
    llm = ChatModel(adapter)
    manager = _team(llm, _leaf_tool(llm), narrow)
    worker = _RecordingWorker()
    late = WorkerAgentTool(
        worker,
        name="late",
        description="Wired after the build.",
        parent_bag=_WIDE,
        worker_bag=worker_bag,
    )
    manager.tool_executor.tool_registry.register_tool(late)
    if worker_bag is None:
        # The derived child bag holds the worker's model only, inside the
        # narrow bag, so the delegation runs.
        assert asyncio.run(manager.arun("go")) == "done"
        assert worker.runs == ["go"]
        return
    with pytest.raises(CapabilityAttenuationError) as info:
        asyncio.run(manager.arun("go"))
    assert "'late'" in str(info.value)
    assert worker.runs == []
    assert len(adapter.seen_bags) == 1
    history = "\n".join(str(m.text) for m in manager.transcript.messages)
    assert "wider" not in history


def test_a_nested_tool_with_a_hand_set_parent_bag_names_its_delegators_child_bag() -> (
    None
):
    """With no capability_bag a nested tool is held to its delegator's child bag, and the refusal says so."""
    llm = _scripted_model([])
    bag = CapabilityBag.from_grants(
        tools=["leaf", "mid", "external_probe"], models=[MODEL_ID]
    )
    leaf = _leaf_tool(llm, parent_bag=bag)
    mid = WorkerAgentTool(
        _worker_with(llm, leaf), name="mid", description="Mid.", parent_bag=bag
    )
    with pytest.raises(ConfigurationError) as info:
        build_worker_manager(llm, [mid])
    text = str(info.value)
    assert "'leaf'" in text
    assert "its delegator's child bag" in text
    assert "'mid'" in text
    assert "capability ceiling" not in text


class _AdopterDelegate(AbstractTool):
    """An adopter's own delegation tool that binds a child manager itself."""

    name = "late"
    description = "Delegates under a manager of its own."
    input_schema = StringInput
    output_schema = TextResult
    side_effect = SideEffect.READ_ONLY
    reaches_network = False

    def __init__(self, worker: AbstractAgent, child_bag: CapabilityBag) -> None:
        self.worker = worker
        self.child_bag = child_bag

    async def acall(
        self, tool_input: StringInput, context: ToolCallContext
    ) -> ToolOutput:
        from fairlib.core.security_context import security_manager_scope

        child = SecurityManager(LocalWorkspace(), capability_bag=self.child_bag)
        with security_manager_scope(child):
            await self.worker.arun(tool_input.input)
        return TextResult(result="ran")


def test_an_adopter_delegation_binding_a_wider_manager_ends_the_run_typed() -> None:
    """The seam holds every binder: an adopter's own delegation tool gets the hold a worker tool gets."""
    narrow = CapabilityBag.from_grants(tools=["leaf", "late"], models=[MODEL_ID])
    adapter = _ScriptedAdapter(
        [
            json.dumps(
                {
                    "thought": "delegate",
                    "actions": [{"tool_name": "late", "tool_input": {"input": "go"}}],
                }
            ),
            _manager_final("done"),
        ]
    )
    llm = ChatModel(adapter)
    manager = _team(llm, _leaf_tool(llm), narrow)
    worker = _RecordingWorker()
    manager.tool_executor.tool_registry.register_tool(_AdopterDelegate(worker, _WIDE))
    with pytest.raises(CapabilityAttenuationError) as info:
        asyncio.run(manager.arun("go"))
    assert worker.runs == []
    assert len(adapter.seen_bags) == 1
    assert info.value.parent == narrow
    assert info.value.requested == _WIDE
    assert "shell" in str(info.value)
    history = "\n".join(str(m.text) for m in manager.transcript.messages)
    assert "wider" not in history


def test_a_delegation_inside_the_delegating_bag_runs_through_the_adopter_tool() -> None:
    """A child manager whose bag lies inside the delegating run's bag is bound and runs."""
    narrow = CapabilityBag.from_grants(tools=["leaf", "late"], models=[MODEL_ID])
    llm = _scripted_model(
        [
            json.dumps(
                {
                    "thought": "delegate",
                    "actions": [{"tool_name": "late", "tool_input": {"input": "go"}}],
                }
            ),
            _manager_final("done"),
        ]
    )
    manager = _team(llm, _leaf_tool(llm), narrow)
    worker = _RecordingWorker()
    inside = CapabilityBag.from_grants(models=[MODEL_ID])
    manager.tool_executor.tool_registry.register_tool(_AdopterDelegate(worker, inside))
    assert asyncio.run(manager.arun("go")) == "done"
    assert worker.runs == ["go"]


def test_a_worker_tool_refusal_names_the_tool_and_the_excess() -> None:
    """The worker tool's refusal names itself and carries the seam's excess text."""
    narrow = CapabilityBag.from_grants(tools=["leaf", "late"], models=[MODEL_ID])
    llm = _scripted_model([_manager_delegates("late", "go"), _manager_final("done")])
    manager = _team(llm, _leaf_tool(llm), narrow)
    worker = _RecordingWorker()
    late = WorkerAgentTool(
        worker,
        name="late",
        description="Wired after the build.",
        parent_bag=_WIDE,
        worker_bag=_WIDE,
    )
    manager.tool_executor.tool_registry.register_tool(late)
    with pytest.raises(CapabilityAttenuationError) as info:
        asyncio.run(manager.arun("go"))
    text = str(info.value)
    assert "'late'" in text
    assert "shell" in text
    assert type(info.value.__cause__) is CapabilityAttenuationError
    assert info.value.parent == narrow
    assert worker.runs == []


def test_a_worker_tool_refusal_carries_the_seams_requested_bag() -> None:
    """The tool's refusal carries the child bag the seam refused as requested."""
    narrow = CapabilityBag.from_grants(tools=["leaf", "late"], models=[MODEL_ID])
    llm = _scripted_model([_manager_delegates("late", "go"), _manager_final("done")])
    manager = _team(llm, _leaf_tool(llm), narrow)
    worker = _RecordingWorker()
    late = WorkerAgentTool(
        worker,
        name="late",
        description="Wired after the build.",
        parent_bag=_WIDE,
        worker_bag=_WIDE,
    )
    manager.tool_executor.tool_registry.register_tool(late)
    with pytest.raises(CapabilityAttenuationError) as info:
        asyncio.run(manager.arun("go"))
    seam = info.value.__cause__
    assert type(seam) is CapabilityAttenuationError
    assert seam.requested is not None
    assert info.value.requested == seam.requested
    assert info.value.requested == _WIDE
    assert worker.runs == []


class _FailingWorker(AbstractAgent):
    """A bare worker whose run fails, recording the manager bound while it runs."""

    def __init__(self) -> None:
        self.bound: List[object] = []

    async def arun(self, user_input: object, **kwargs: object) -> str:  # type: ignore[override]
        self.bound.append(current_security_manager())
        raise RuntimeError("worker failed")


def test_a_worker_that_raises_leaves_the_binding_it_found_on_a_direct_call() -> None:
    """The child binding is reset however the delegation ends, outside the executor too."""
    from fairlib.core.security_context import security_manager_scope

    bag = CapabilityBag.from_grants(tools=["late"], models=[MODEL_ID])
    outer = SecurityManager(LocalWorkspace(), capability_bag=bag)
    worker = _FailingWorker()
    tool = WorkerAgentTool(
        worker, name="late", description="Fails.", parent_bag=bag, worker_bag=bag
    )

    async def delegate() -> tuple:
        with security_manager_scope(outer):
            with pytest.raises(RuntimeError, match="worker failed"):
                await tool.acall(tool.input_schema(subtask="go"), call_context(tool))
            inside = current_security_manager()
        return inside, current_security_manager()

    inside, after = asyncio.run(delegate())
    assert len(worker.bound) == 1
    assert worker.bound[0] is not outer
    assert inside is outer
    assert after is None
