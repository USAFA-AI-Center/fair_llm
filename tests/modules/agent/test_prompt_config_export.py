"""Integration tests for prompt configuration export (#81)."""

from unittest.mock import AsyncMock, MagicMock

import pytest
from pydantic import BaseModel

from fairlib.core.errors import ConfigurationError
from fairlib.core.interfaces.llm import AbstractChatModel
from fairlib.core.interfaces.tools import (
    AbstractTool,
    SideEffect,
    TextResult,
    ToolOutput,
)
from fairlib.core.message import FinalAnswer, Message
from fairlib.core.prompt_snapshot import DATE_CONTEXT_MARKER
from fairlib.core.prompts import RoleDefinition
from fairlib.modules.action.executor import ToolExecutor
from fairlib.modules.action.tools.registry import ToolRegistry
from fairlib.modules.agent.prompt_snapshot_export import (
    apply_prompt_snapshot,
    export_prompt_snapshot,
    save_prompt_snapshot,
)
from fairlib.modules.agent.simple_agent import SimpleAgent
from fairlib.modules.planning.simple_react_planner import SimpleReActPlanner


def _fixed_output_tool(tool_name, schema, output):
    class _Tool(AbstractTool):
        name = tool_name
        description = "A read-only tool with a fixed output."
        input_schema = schema
        output_schema = TextResult
        side_effect = SideEffect.READ_ONLY

        async def acall(self, tool_input) -> ToolOutput:
            return TextResult(result=output)

    return _Tool()


def _real_executor(*tools):
    registry = ToolRegistry()
    for tool in tools:
        registry.register_tool(tool)
    return ToolExecutor(registry)


class _QueryInput(BaseModel):
    q: str


class _ListMemory:
    def __init__(self):
        self.history = []

    def add_message(self, message):
        self.history.append(message)

    async def aget_history(self):
        return list(self.history)

    def get_history(self):
        return list(self.history)

    def clear(self):
        self.history = []


def _render_without_date(planner) -> str:
    return planner.render_system_prompt().split(DATE_CONTEXT_MARKER, 1)[0]


@pytest.mark.asyncio
async def test_arun_with_prompt_snapshot_stores_snapshot_on_success():
    class _QueryInputLocal(BaseModel):
        q: str

    tool_executor = _real_executor(
        _fixed_output_tool("lookup", _QueryInputLocal, "observation")
    )
    llm = MagicMock(spec=AbstractChatModel)
    memory = _ListMemory()
    registry = ToolRegistry()
    registry.register_tool(
        _fixed_output_tool("lookup", _QueryInputLocal, "observation")
    )
    planner = SimpleReActPlanner(llm, registry)
    planner.prompt_builder.role_definition = RoleDefinition("You are a test agent.")

    planner.aplan = AsyncMock(return_value=FinalAnswer(text="done"))
    planner.format_turn_for_memory = MagicMock(
        side_effect=lambda item: Message(
            role="assistant", content=getattr(item, "text", repr(item))
        )
    )
    planner.format_observation_for_memory = MagicMock(
        side_effect=lambda tool_name, observation, call_id=None: Message(
            role="system", content=f"Observation: [{tool_name}] {observation}"
        )
    )

    agent = SimpleAgent(llm, planner, tool_executor, memory, max_steps=1)
    snapshot = await agent.arun_with_prompt_snapshot(
        "hello",
        snapshot_metadata={"demo": "prompt-export"},
    )

    assert agent.last_prompt_snapshot is snapshot
    assert snapshot.application_content["role_definition"] == "You are a test agent."
    assert snapshot.mandatory_instructions
    assert "lookup" in snapshot.rendered_tool_catalog
    assert snapshot.metadata["demo"] == "prompt-export"


@pytest.mark.asyncio
async def test_arun_with_prompt_snapshot_stores_snapshot_on_failure():
    llm = MagicMock(spec=AbstractChatModel)
    memory = _ListMemory()
    registry = ToolRegistry()
    planner = SimpleReActPlanner(llm, registry)
    planner.prompt_builder.role_definition = RoleDefinition("Role text.")
    planner.aplan = AsyncMock(side_effect=RuntimeError("boom"))
    planner.format_turn_for_memory = MagicMock()
    planner.format_observation_for_memory = MagicMock()

    agent = SimpleAgent(
        llm,
        planner,
        _real_executor(),
        memory,
        max_steps=1,
    )

    with pytest.raises(RuntimeError, match="boom"):
        await agent.arun_with_prompt_snapshot("hello")

    assert agent.last_prompt_snapshot is not None
    assert (
        agent.last_prompt_snapshot.application_content["role_definition"]
        == "Role text."
    )


def test_export_prompt_snapshot_is_deterministic_for_identical_agents():
    from fairlib.core.prompts import FormatInstruction

    llm = MagicMock(spec=AbstractChatModel)
    tool = _fixed_output_tool("lookup", _QueryInput, "x")

    def _build_agent() -> SimpleAgent:
        registry = ToolRegistry()
        registry.register_tool(tool)
        planner = SimpleReActPlanner(llm, registry)
        planner.prompt_builder.role_definition = RoleDefinition("Same role.")
        planner.prompt_builder.format_instructions.append(FormatInstruction("Rule."))
        return SimpleAgent(llm, planner, _real_executor(tool), _ListMemory())

    snap_a = export_prompt_snapshot(_build_agent())
    snap_b = export_prompt_snapshot(_build_agent())
    assert snap_a.deterministic_dict() == snap_b.deterministic_dict()


def test_apply_prompt_snapshot_restores_rendered_surface(tmp_path):
    llm = MagicMock(spec=AbstractChatModel)
    registry = ToolRegistry()
    registry.register_tool(_fixed_output_tool("lookup", _QueryInput, "x"))
    planner = SimpleReActPlanner(llm, registry)
    planner.prompt_builder.role_definition = RoleDefinition("Original role.")
    agent = SimpleAgent(
        llm,
        planner,
        _real_executor(_fixed_output_tool("lookup", _QueryInput, "x")),
        _ListMemory(),
    )
    before = _render_without_date(agent.planner)

    path = tmp_path / "snapshot.json"
    save_prompt_snapshot(agent, str(path), metadata={"source": "test"})

    agent.planner.prompt_builder.role_definition = RoleDefinition("Changed role.")
    agent.planner.invalidate_prompt_cache()
    after_change = _render_without_date(agent.planner)
    assert after_change != before

    apply_prompt_snapshot(path, agent)
    restored = _render_without_date(agent.planner)
    assert restored == before


def test_export_prompt_snapshot_requires_capture_capable_planner():
    llm = MagicMock(spec=AbstractChatModel)

    class _StubPlanner:
        prompt_builder = None

    agent = MagicMock()
    agent.planner = _StubPlanner()
    agent.llm = llm
    with pytest.raises(ConfigurationError):
        export_prompt_snapshot(agent)


def test_export_prompt_snapshot_cycle_raises_configuration_error():
    from fairlib.modules.agent.worker_manager import build_worker_manager
    from fairlib.modules.agent.worker_tool import WorkerAgentTool

    llm = MagicMock(spec=AbstractChatModel)
    dummy_worker = SimpleAgent(
        llm,
        SimpleReActPlanner(llm, ToolRegistry()),
        _real_executor(),
        _ListMemory(),
        stateless=True,
    )
    worker_tool = WorkerAgentTool(
        dummy_worker, name="alpha", description="alpha worker"
    )
    manager = build_worker_manager(llm, [worker_tool])
    manager.planner.tool_registry.register_tool(
        WorkerAgentTool(manager, name="self", description="manager as worker")
    )
    with pytest.raises(ConfigurationError, match="[Cc]ycle"):
        export_prompt_snapshot(manager)


def test_apply_prompt_snapshot_clears_stale_role_description():
    """Empty/cleared role_definition must sync agent.role_description, not leave stale text."""
    llm = MagicMock(spec=AbstractChatModel)
    registry = ToolRegistry()
    planner = SimpleReActPlanner(llm, registry)
    planner.prompt_builder.role_definition = RoleDefinition("Original role.")
    agent = SimpleAgent(
        llm,
        planner,
        _real_executor(),
        _ListMemory(),
        role_description="Original role.",
    )
    snapshot = export_prompt_snapshot(agent)
    payload = snapshot.to_dict()
    payload["application_content"]["role_definition"] = ""
    from fairlib.core.prompt_snapshot import PromptRunSnapshot

    apply_prompt_snapshot(PromptRunSnapshot.from_dict(payload), agent)
    assert agent.planner.prompt_builder.role_definition is None
    assert agent.role_description == ""


def test_apply_prompt_snapshot_updates_role_description_on_restore():
    llm = MagicMock(spec=AbstractChatModel)
    registry = ToolRegistry()
    planner = SimpleReActPlanner(llm, registry)
    planner.prompt_builder.role_definition = RoleDefinition("Original role.")
    agent = SimpleAgent(
        llm,
        planner,
        _real_executor(),
        _ListMemory(),
        role_description="Original role.",
    )
    snapshot = export_prompt_snapshot(agent)
    agent.planner.prompt_builder.role_definition = RoleDefinition("Changed role.")
    agent.role_description = "Changed role."
    agent.planner.invalidate_prompt_cache()
    apply_prompt_snapshot(snapshot, agent)
    assert agent.role_description == "Original role."
    assert agent.planner.prompt_builder.role_definition is not None
    assert agent.planner.prompt_builder.role_definition.text == "Original role."


def test_export_prompt_snapshot_allows_shared_worker_aliases():
    from fairlib.modules.agent.worker_manager import build_worker_manager
    from fairlib.modules.agent.worker_tool import WorkerAgentTool

    llm = MagicMock(spec=AbstractChatModel)
    shared_worker = SimpleAgent(
        llm,
        SimpleReActPlanner(llm, ToolRegistry()),
        _real_executor(),
        _ListMemory(),
        stateless=True,
    )
    manager = build_worker_manager(
        llm,
        [
            WorkerAgentTool(shared_worker, name="alpha", description="alpha"),
            WorkerAgentTool(shared_worker, name="beta", description="beta"),
        ],
    )
    snapshot = export_prompt_snapshot(manager)
    assert set(snapshot.workers) == {"alpha", "beta"}
    assert snapshot.workers["alpha"]["planner"] == snapshot.workers["beta"]["planner"]
