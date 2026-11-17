# tests/modules/agent/test_factory.py
"""Tests for the agent factory.

Guards the regression where the new duplicate-name guard on ToolRegistry.register_tool made a
config that lists the same tool twice hard-fail agent construction. The builder dedups the
config-level list with a warning instead, while the registry keeps rejecting genuine duplicates.

Also pins the prompts REPLACE contract at the factory boundary: a config's prompts
section replaces the planner's shipped default content wholesale, role_definition
included - a partial config does not produce a hybrid of shipped and configured
content on any of the three construction entry points.
"""

import json

import pytest

from fairlib.conformance.partners import ScriptedAdapter
from fairlib.core.chat_model import ChatModel
from fairlib.core.errors import ConfigurationError
from fairlib.modules.agent.factory import AgentFactory, load_agent, load_multi_agent
from fairlib.modules.agent.simple_agent import SimpleAgent
from fairlib.modules.agent.worker_tool import WorkerAgentTool
from fairlib.modules.planning.react_planner import ReActPlanner


def _build_tool_registry(agent_spec: dict):
    return AgentFactory(None)._build_tool_registry(agent_spec.get("tools", []))


def test_duplicate_tool_entry_raises_configuration_error() -> None:
    with pytest.raises(ConfigurationError, match="Duplicate tool"):
        _build_tool_registry(
            {"tools": ["SimpleCalculatorTool", "SimpleCalculatorTool"]}
        )


def test_unknown_tool_raises_configuration_error() -> None:
    with pytest.raises(ConfigurationError, match="Unknown tool"):
        _build_tool_registry({"tools": ["NoSuchTool"]})


def test_known_tool_is_registered() -> None:
    registry = _build_tool_registry({"tools": ["SimpleCalculatorTool"]})
    assert len(registry.get_all_tools()) == 1


def test_empty_spec_builds_empty_registry() -> None:
    assert _build_tool_registry({}).get_all_tools() == {}


@pytest.mark.asyncio
async def test_load_agent_partial_config_replaces_not_merges(tmp_path) -> None:
    """A prompts section that omits role_definition builds an agent with NO
    role - not the planner's shipped default. Replace semantics, where they
    actually bite: hand-written partial configs."""
    config = tmp_path / "agent.json"
    config.write_text(
        json.dumps(
            {
                "version": "1.0",
                "type": "agent",
                "prompts": {"format_instructions": ["Greet the user."]},
                "agent": {"tools": ["SimpleCalculatorTool"], "max_steps": 3},
            }
        )
    )

    agent = await load_agent(str(config), ChatModel(ScriptedAdapter([])))

    assert isinstance(agent.planner, ReActPlanner)
    builder = agent.planner.prompt_builder
    assert builder.role_definition is None
    assert len(builder.format_instructions) == 1  # the configured content did land


@pytest.mark.asyncio
async def test_load_agent_full_config_applies_role(tmp_path) -> None:
    config = tmp_path / "agent.json"
    config.write_text(
        json.dumps(
            {
                "version": "1.0",
                "type": "agent",
                "prompts": {"role_definition": "Configured role."},
                "agent": {"tools": [], "max_steps": 3},
            }
        )
    )

    agent = await load_agent(str(config), ChatModel(ScriptedAdapter([])))

    assert isinstance(agent.planner, ReActPlanner)
    role = agent.planner.prompt_builder.role_definition
    assert role is not None
    assert role.text == "Configured role."
    assert agent.role_description == "Configured role."


@pytest.mark.asyncio
async def test_a_role_change_after_a_load_reaches_role_description(tmp_path) -> None:
    from fairlib.core.prompts import RoleDefinition

    config = tmp_path / "agent.json"
    config.write_text(
        json.dumps(
            {
                "version": "1.0",
                "type": "agent",
                "prompts": {"role_definition": "Configured role."},
                "agent": {"tools": [], "max_steps": 3},
            }
        )
    )
    agent = await load_agent(str(config), ChatModel(ScriptedAdapter([])))

    assert isinstance(agent.planner, ReActPlanner)
    agent.planner.prompt_builder.role_definition = RoleDefinition("Changed role.")

    assert agent.role_description == "Changed role."


@pytest.mark.asyncio
async def test_a_manager_role_change_after_a_load_reaches_role_description(
    tmp_path,
) -> None:
    from fairlib.core.prompts import RoleDefinition

    config = tmp_path / "team.json"
    config.write_text(
        json.dumps(
            {
                "version": "1.0",
                "type": "multi_agent",
                "manager": {"prompts": {"role_definition": "Coordinates the team."}},
                "workers": {
                    "Researcher": {
                        "prompts": {"role_definition": "Researches."},
                        "agent": {"tools": [], "max_steps": 3},
                    }
                },
                "max_delegation_steps": 5,
            }
        )
    )
    manager = await load_multi_agent(str(config), ChatModel(ScriptedAdapter([])))
    assert manager.role_description == "Coordinates the team."

    assert isinstance(manager.planner, ReActPlanner)
    manager.planner.prompt_builder.role_definition = RoleDefinition("Leads.")

    assert manager.role_description == "Leads."


@pytest.mark.asyncio
async def test_load_multi_agent_partial_worker_prompts_replace(tmp_path) -> None:
    """The worker path (AgentFactory.load / load_multi_agent) obeys the same replace
    contract as load_agent: a role-less worker prompts section clears the
    shipped default role."""
    config = tmp_path / "team.json"
    config.write_text(
        json.dumps(
            {
                "version": "1.0",
                "type": "multi_agent",
                "manager": {"prompts": {"role_definition": "Coordinates the team."}},
                "workers": {
                    "Researcher": {
                        "prompts": {"format_instructions": ["Answer tersely."]},
                        "agent": {"tools": [], "max_steps": 3},
                    }
                },
                "max_delegation_steps": 5,
            }
        )
    )

    manager = await load_multi_agent(str(config), ChatModel(ScriptedAdapter([])))

    # The orchestrator is a plain SimpleAgent whose tools wrap the workers.
    registry = manager.planner.tool_registry
    assert registry is not None
    researcher_tool = registry.get_by_name("Researcher")
    assert isinstance(researcher_tool, WorkerAgentTool)
    worker = researcher_tool.worker
    assert isinstance(worker, SimpleAgent)
    assert isinstance(worker.planner, ReActPlanner)
    worker_builder = worker.planner.prompt_builder
    assert worker_builder.role_definition is None
    assert [fi.text for fi in worker_builder.format_instructions] == ["Answer tersely."]
    assert manager.role_description == "Coordinates the team."
    assert manager.max_steps == 5


@pytest.mark.asyncio
async def test_multi_agent_config_round_trips_through_export_multi(tmp_path) -> None:
    """export_multi recovers each worker from its WorkerAgentTool wrapper,
    preserving the multi_agent config schema."""
    config = tmp_path / "team.json"
    config.write_text(
        json.dumps(
            {
                "version": "1.0",
                "type": "multi_agent",
                "manager": {"prompts": {"role_definition": "Coordinates the team."}},
                "workers": {
                    "Researcher": {
                        "prompts": {"role_definition": "Finds facts."},
                        "agent": {"tools": [], "max_steps": 3},
                    }
                },
                "max_delegation_steps": 5,
            }
        )
    )

    manager = await load_multi_agent(str(config), ChatModel(ScriptedAdapter([])))
    extracted = AgentFactory().export_multi(manager).model_dump(mode="json")

    assert extracted["type"] == "multi_agent"
    assert extracted["max_delegation_steps"] == 5
    assert set(extracted["manager"]["workers"]) == {"Researcher"}
    assert (
        extracted["manager"]["workers"]["Researcher"]["prompts"]["content"][
            "role_definition"
        ]
        == "Finds facts."
    )


def test_unknown_planner_type_raises_typed_error(tmp_path) -> None:
    """A config naming a planner fairlib does not ship ("ManagerPlanner")
    must fail loudly and never silently load the default planner."""
    from fairlib.core.agent_config import parse_agent_document

    with pytest.raises(ConfigurationError):
        AgentFactory(ChatModel(ScriptedAdapter([]))).from_document(
            parse_agent_document(
                {
                    "prompts": {},
                    "agent": {"tools": [], "planner_type": "ManagerPlanner"},
                }
            )
        )


@pytest.mark.asyncio
async def test_load_prompts_into_agent_reaches_model_after_first_plan(tmp_path) -> None:
    """Hot-reload contract: prompts loaded AFTER the agent has planned must
    appear in the next built prompt. The planner prepares every call from its
    builder, so the next plan sees the new content."""
    from fairlib.core.message import Message
    from fairlib.core.tool_executor import ToolExecutor
    from fairlib.core.tool_registry import ToolRegistry
    from fairlib.modules.agent.factory import load_prompts_into_agent

    registry = ToolRegistry()
    llm = ChatModel(ScriptedAdapter([]))
    planner = ReActPlanner(llm=llm, tool_registry=registry)
    agent = SimpleAgent(
        llm,
        planner,
        tool_executor=ToolExecutor(registry),
    )
    history = [Message.user("hi")]
    planner._prepare_and_build_messages(history, Message.user("go"))  # primes the cache

    config = tmp_path / "prompts.json"
    config.write_text(
        json.dumps(
            {
                "version": "1.0",
                "type": "agent",
                "prompts": {"role_definition": "Hot-reloaded optimizer role."},
            }
        )
    )
    await load_prompts_into_agent(str(config), agent)

    prompt = planner._prepare_and_build_messages(history, Message.user("go"))[0].text
    assert "Hot-reloaded optimizer role." in prompt


@pytest.mark.asyncio
async def test_load_agent_rejects_non_int_max_steps(tmp_path) -> None:
    """A quoted number in a hand-edited config is a typed ConfigurationError
    at load time, not a raw TypeError from range() inside the agent loop."""
    import pytest

    from fairlib.core.errors import ConfigurationError

    config = tmp_path / "agent.json"
    config.write_text(
        json.dumps(
            {
                "version": "1.0",
                "type": "agent",
                "prompts": {},
                "agent": {"tools": [], "max_steps": "10"},
            }
        )
    )

    with pytest.raises(ConfigurationError):
        await load_agent(str(config), ChatModel(ScriptedAdapter([])))


@pytest.mark.asyncio
async def test_load_agent_rejects_out_of_range_max_steps(
    tmp_path, restore_settings_singleton
) -> None:
    import pytest

    import fairlib.core.config as config_mod
    from fairlib.core.errors import ConfigurationError

    # Below 1 is always rejected; above the ceiling only once one is set.
    config_mod.settings.limits.agent.max_steps_ceiling = 1000
    for bad in (0, -5, 999_999_999):
        config = tmp_path / "agent.json"
        config.write_text(
            json.dumps(
                {
                    "version": "1.0",
                    "type": "agent",
                    "prompts": {},
                    "agent": {"tools": [], "max_steps": bad},
                }
            )
        )
        with pytest.raises(ConfigurationError):
            await load_agent(str(config), ChatModel(ScriptedAdapter([])))


@pytest.mark.asyncio
async def test_load_agent_accepts_large_max_steps(tmp_path) -> None:
    config = tmp_path / "agent.json"
    config.write_text(
        json.dumps(
            {
                "version": "1.0",
                "type": "agent",
                "prompts": {},
                "agent": {"tools": [], "max_steps": 999_999_999},
            }
        )
    )
    agent = await load_agent(str(config), ChatModel(ScriptedAdapter([])))
    assert agent.max_steps == 999_999_999


@pytest.mark.asyncio
async def test_load_agent_rejects_unknown_planner_type(tmp_path) -> None:
    """The unknown-planner_type raise covers the file load path too, not
    only the multi-agent worker path."""
    import pytest

    from fairlib.core.errors import ConfigurationError

    config = tmp_path / "agent.json"
    config.write_text(
        json.dumps(
            {
                "version": "1.0",
                "type": "agent",
                "prompts": {},
                "agent": {"tools": [], "planner_type": "TotallyFakePlanner"},
            }
        )
    )

    with pytest.raises(ConfigurationError):
        await load_agent(str(config), ChatModel(ScriptedAdapter([])))


# The planner record a document carries.


@pytest.mark.parametrize("name", ["SimpleReActPlanner", "MultiActionReActPlanner"])
def test_a_removed_planner_name_is_refused_naming_the_supported_values(name) -> None:
    from fairlib.core.agent_config import parse_agent_document

    document = parse_agent_document(
        {"prompts": {}, "agent": {"tools": [], "planner_type": name}}
    )
    with pytest.raises(
        ConfigurationError,
        match=rf"Unknown planner_type '{name}'; supported values are \['ReActPlanner'\]",
    ):
        AgentFactory(ChatModel(ScriptedAdapter([]))).from_document(document)


@pytest.mark.asyncio
async def test_a_document_with_no_planner_record_builds_the_default_planner(
    tmp_path,
) -> None:
    from fairlib.modules.planning.react_planner import ReplyFormat

    config = tmp_path / "agent.json"
    config.write_text(
        json.dumps({"version": "1.3", "type": "agent", "agent": {"tools": []}})
    )

    agent = await load_agent(str(config), ChatModel(ScriptedAdapter([])))
    assert type(agent.planner) is ReActPlanner
    assert agent.planner.reply_format is ReplyFormat.JSON_ACTION
    assert agent.planner.max_actions_per_turn == 1


def test_a_planner_record_reads_the_planner_keywords() -> None:
    from fairlib.core.agent_config import parse_agent_document

    keywords = {"reply_format": "key_value"}
    spec = parse_agent_document(
        {
            "prompts": {},
            "agent": {"planner_keywords": keywords, "max_actions_per_turn": 1},
        }
    ).agent
    assert spec.planner_keywords == keywords
    assert spec.max_actions_per_turn == 1
    dumped = spec.model_dump(mode="json")
    assert dumped["planner_keywords"] == keywords


@pytest.mark.asyncio
@pytest.mark.parametrize("value", ["keyvalue", 1], ids=["unknown", "int"])
async def test_a_reply_format_keyword_react_planner_cannot_read_is_refused_at_load(
    tmp_path, value
) -> None:
    config = tmp_path / "agent.json"
    agent = {"tools": [], "planner_keywords": {"reply_format": value}}
    config.write_text(json.dumps({"version": "1.4", "type": "agent", "agent": agent}))

    with pytest.raises(ConfigurationError, match="'key_value' or 'json_action'"):
        await load_agent(str(config), ChatModel(ScriptedAdapter([])))


@pytest.mark.parametrize(
    "record, message",
    [
        ({"max_actions_per_turn": 0}, "greater than or equal to 1"),
        ({"max_actions_per_turn": True}, "'max_actions_per_turn' must be an integer"),
        ({"max_actions_per_turn": "2"}, "'max_actions_per_turn' must be an integer"),
        ({"max_actions_per_turn": 2.0}, "'max_actions_per_turn' must be an integer"),
    ],
    ids=["zero", "bool", "str", "float"],
)
def test_a_bad_planner_record_is_refused(record, message) -> None:
    from fairlib.core.agent_config import parse_agent_document

    with pytest.raises(ConfigurationError, match=message):
        parse_agent_document({"prompts": {}, "agent": {"tools": [], **record}})


def _builds_with_no_arguments(cls: type) -> bool:
    """True when every constructor parameter of cls has a default."""
    import inspect

    return all(
        parameter.default is not parameter.empty
        or parameter.kind in (parameter.VAR_POSITIONAL, parameter.VAR_KEYWORD)
        for parameter in inspect.signature(cls).parameters.values()
    )


def test_the_default_tool_map_is_every_exported_tool_that_builds_with_no_arguments() -> (
    None
):
    """A saved file names each tool by class name and load builds it with no
    arguments, so every exported tool that can be built that way is in the
    default map, and nothing else is."""
    import inspect

    import fairlib
    from fairlib.core.interfaces.tools import AbstractTool

    buildable = set()
    for name in fairlib.__all__:
        exported = getattr(fairlib, name)
        if (
            isinstance(exported, type)
            and issubclass(exported, AbstractTool)
            and not inspect.isabstract(exported)
            and _builds_with_no_arguments(exported)
        ):
            buildable.add(exported.__name__)

    default_map = AgentFactory().tool_classes
    assert set(default_map) == buildable
    for name in default_map:
        assert getattr(fairlib, name) is default_map[name]


def _worker(tool):
    from fairlib.core.tool_executor import ToolExecutor
    from fairlib.core.tool_registry import ToolRegistry

    llm = ChatModel(ScriptedAdapter([]))
    registry = ToolRegistry()
    registry.register_tool(tool)
    return SimpleAgent(
        llm,
        ReActPlanner(llm, registry),
        tool_executor=ToolExecutor(registry),
    )


@pytest.mark.asyncio
async def test_a_saved_calculator_and_calculus_team_loads_with_the_default_map(
    tmp_path,
) -> None:
    from fairlib.modules.action.tools.advanced_calculus_tool import (
        AdvancedCalculusTool,
    )
    from fairlib.modules.action.tools.builtin_tools.simple_calculator import (
        SimpleCalculatorTool,
    )
    from fairlib.modules.agent.factory import save_multi_agent_config
    from fairlib.modules.agent.worker_manager import build_worker_manager

    manager = build_worker_manager(
        ChatModel(ScriptedAdapter([])),
        [
            WorkerAgentTool(
                _worker(SimpleCalculatorTool()), name="Calculator", description="Math."
            ),
            WorkerAgentTool(
                _worker(AdvancedCalculusTool()),
                name="Calculus",
                description="Derivatives and integrals.",
            ),
        ],
    )
    path = tmp_path / "team.yaml"
    await save_multi_agent_config(manager, str(path))

    team = await load_multi_agent(str(path), ChatModel(ScriptedAdapter([])))

    registry = team.planner.tool_registry
    assert registry is not None
    calculator_tool = registry.get_by_name("Calculator")
    calculus_tool = registry.get_by_name("Calculus")
    assert isinstance(calculator_tool, WorkerAgentTool)
    assert isinstance(calculus_tool, WorkerAgentTool)
    calculator = calculator_tool.worker
    calculus = calculus_tool.worker
    assert calculator.tool_executor is not None
    assert calculus.tool_executor is not None
    assert [
        type(t) for t in calculator.tool_executor.tool_registry.get_all_tools().values()
    ] == [SimpleCalculatorTool]
    assert [
        type(t) for t in calculus.tool_executor.tool_registry.get_all_tools().values()
    ] == [AdvancedCalculusTool]


@pytest.mark.asyncio
async def test_load_agent_builds_the_calculus_tool_with_the_default_map(
    tmp_path,
) -> None:
    from fairlib.modules.action.tools.advanced_calculus_tool import (
        AdvancedCalculusTool,
    )

    config = tmp_path / "agent.json"
    config.write_text(
        json.dumps(
            {
                "version": "1.3",
                "type": "agent",
                "prompts": {"content": {"role_definition": "Does calculus."}},
                "agent": {"tools": ["AdvancedCalculusTool"], "max_steps": 3},
            }
        )
    )

    agent = await load_agent(str(config), ChatModel(ScriptedAdapter([])))

    tools = agent.tool_executor.tool_registry.get_all_tools()
    assert [type(tool) for tool in tools.values()] == [AdvancedCalculusTool]
    assert agent.planner.tool_registry is agent.tool_executor.tool_registry


def test_a_tool_classes_map_replaces_the_default_map() -> None:
    from fairlib.modules.action.tools.builtin_tools.simple_calculator import (
        SimpleCalculatorTool,
    )

    factory = AgentFactory(tool_classes={"SimpleCalculatorTool": SimpleCalculatorTool})
    with pytest.raises(ConfigurationError, match="Unknown tool"):
        factory._build_tool_registry(["AdvancedCalculusTool"])
