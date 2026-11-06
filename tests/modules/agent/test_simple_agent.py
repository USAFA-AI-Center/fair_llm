# <NOT_REVIEWED>
# test_simple_agent.py
import asyncio
from unittest.mock import AsyncMock

import pytest

from fairlib.core.message import (
    Action,
    FinalAnswer,
    Thought,
    ToolCallBatch,
    observation_text,
)
from fairlib.core.types import ModelNeeds, ToolCallContext
from fairlib.modules.agent.simple_agent import SimpleAgent


def test_agent_reaches_final_answer_pytest(mock_components):
    """
    A test for a successful agent run.
    """
    # Arrange
    agent = SimpleAgent(
        llm=mock_components["llm"],
        planner=mock_components["planner"],
        tool_executor=mock_components["tool_executor"],
        memory=mock_components["memory"],
    )

    # Configure the mock planner's async method to call 'search' tool and return finalanswer of weather. note: this loads two calls to aplan
    mock_components["planner"].aplan = AsyncMock(
        side_effect=[
            ToolCallBatch(
                thought=Thought(
                    text="The user wants to know the current weather, I must use the search tool to find it"
                ),
                actions=(Action(tool_name="search", tool_input="weather"),),
            ),
            FinalAnswer(text="It is sunny."),
        ]
    )
    # Observation message is returned by tool executor
    # SimpleAgent uses aexecute when available (for MCP tool support)
    mock_components["tool_executor"].aexecute = AsyncMock(
        return_value="Observation: sunny"
    )

    # Act
    result = asyncio.run(agent.arun("What's the weather?"))

    # Assert
    assert result == "It is sunny."
    mock_components["planner"].aplan.assert_awaited()
    mock_components["tool_executor"].aexecute.assert_awaited_once_with(
        "search", "weather"
    )


def test_the_planner_reads_the_view_of_the_log(mock_components):
    """The planner is handed the view the memory folds from the session log.

    A read folds the log, so which memory method the agent awaits is not
    pinned; what the planner reads is.
    """
    agent = SimpleAgent(
        llm=mock_components["llm"],
        planner=mock_components["planner"],
        tool_executor=mock_components["tool_executor"],
        memory=mock_components["memory"],
    )

    mock_components["planner"].aplan = AsyncMock(return_value=FinalAnswer(text="Done."))

    asyncio.run(agent.arun("first"))
    asyncio.run(agent.arun("second"))

    history = mock_components["planner"].aplan.await_args.args[0]
    assert [message.text for message in history] == ["first", "turn", "second"]


def _real_agent(role_description=None, **overrides):
    from fairlib.core.tool_executor import ToolExecutor
    from fairlib.core.tool_registry import ToolRegistry
    from fairlib.modules.memory.base import WorkingMemory
    from fairlib.modules.planning.react_planner import ReActPlanner, ReplyFormat
    from tests.modules.planning.scripted_model import reply_model

    llm = reply_model("Thought: t\nAction:\ntool_name: final_answer\ntool_input: done")
    registry = ToolRegistry()
    return SimpleAgent(
        llm=llm,
        planner=ReActPlanner(llm, registry, reply_format=ReplyFormat.KEY_VALUE),
        tool_executor=ToolExecutor(registry),
        memory=WorkingMemory(),
        role_description=role_description,
        **overrides,
    )


def test_role_description_constructor_parameter_is_the_planners_role():
    # role_description is one source: the planner's role definition, the
    # validator rewrite's system message, and a manager's view of a worker.
    agent = _real_agent(role_description="A Mars rover operator.")
    assert agent.role_description == "A Mars rover operator."
    assert agent.planner.prompt_builder.role_definition.text == (
        "A Mars rover operator."
    )
    assert "A Mars rover operator." in agent.planner.render_system_prompt()


def test_an_assigned_role_description_reaches_the_planner_prompt():
    agent = _real_agent()
    before = agent.planner.render_system_prompt()
    agent.role_description = "A careful librarian."
    assert agent.role_description == "A careful librarian."
    assert "A careful librarian." not in before
    assert "A careful librarian." in agent.planner.render_system_prompt()
    # Assigning None leaves the planner's role as it is.
    agent.role_description = None
    assert agent.role_description == "A careful librarian."


def test_a_role_description_beside_a_planner_without_prompt_configuration_is_held_by_the_agent(
    mock_components,
):
    from fairlib.core.errors import PromptConfigurationUnsupportedError

    planner = mock_components["planner"]
    planner.capture_prompt_configuration.side_effect = (
        PromptConfigurationUnsupportedError("none")
    )
    agent = SimpleAgent(
        llm=mock_components["llm"],
        planner=planner,
        tool_executor=mock_components["tool_executor"],
        memory=mock_components["memory"],
        role_description="A Mars rover operator.",
    )
    assert agent.role_description == "A Mars rover operator."
    planner.apply_prompt_configuration.assert_not_called()


def test_role_description_defaults_when_not_given(mock_components):
    agent = SimpleAgent(
        llm=mock_components["llm"],
        planner=mock_components["planner"],
        tool_executor=mock_components["tool_executor"],
        memory=mock_components["memory"],
    )
    assert agent.role_description == "A helpful AI assistant."


def test_an_executor_over_another_registry_is_refused_at_assignment():
    import pytest

    from fairlib.core.errors import ConfigurationError
    from fairlib.core.tool_executor import ToolExecutor
    from fairlib.core.tool_registry import ToolRegistry

    agent = _real_agent()
    kept = agent.tool_executor
    with pytest.raises(ConfigurationError, match="different objects"):
        agent.tool_executor = ToolExecutor(ToolRegistry())
    assert agent.tool_executor is kept


def test_an_executor_bound_to_another_bus_is_refused_at_assignment():
    import pytest

    from fairlib.core.errors import ConfigurationError
    from fairlib.core.event_bus import AgentEventBus
    from fairlib.core.tool_executor import ToolExecutor

    agent = _real_agent()
    kept = agent.tool_executor
    other = ToolExecutor(agent.planner.tool_registry)
    other.bind_event_bus(AgentEventBus())
    with pytest.raises(ConfigurationError, match="different event buses"):
        agent.tool_executor = other
    assert agent.tool_executor is kept


def test_an_object_that_only_claims_the_executor_class_is_refused_at_assignment():
    """The setter reads the real type, not a __class__ the object reports."""
    from fairlib.core.errors import ConfigurationError
    from fairlib.core.tool_executor import ToolExecutor

    class _Impostor:
        @property
        def __class__(self):
            return ToolExecutor

    agent = _real_agent()
    kept = agent.tool_executor
    with pytest.raises(
        ConfigurationError, match="SimpleAgent takes a ToolExecutor; got _Impostor"
    ):
        agent.tool_executor = _Impostor()
    assert agent.tool_executor is kept


def test_an_assigned_executor_is_bound_to_the_agents_bus():
    from fairlib.core.tool_executor import ToolExecutor

    agent = _real_agent()
    replacement = ToolExecutor(agent.planner.tool_registry)
    assert replacement.event_bus is None
    agent.tool_executor = replacement
    assert agent.tool_executor is replacement
    assert replacement.event_bus is agent.events


def test_a_planner_whose_prompt_configuration_cannot_be_captured_refuses_the_role(
    mock_components,
):
    from fairlib.core.errors import ConfigurationError

    planner = mock_components["planner"]
    planner.capture_prompt_configuration.side_effect = ConfigurationError(
        "the action schema cannot be built"
    )
    with pytest.raises(ConfigurationError, match="action schema cannot be built"):
        SimpleAgent(
            llm=mock_components["llm"],
            planner=planner,
            tool_executor=mock_components["tool_executor"],
            memory=mock_components["memory"],
            role_description="A Mars rover operator.",
        )
    agent = SimpleAgent(
        llm=mock_components["llm"],
        planner=planner,
        tool_executor=mock_components["tool_executor"],
        memory=mock_components["memory"],
    )
    with pytest.raises(ConfigurationError, match="action schema cannot be built"):
        agent.role_description
    with pytest.raises(ConfigurationError, match="action schema cannot be built"):
        agent.role_description = "A Mars rover operator."


def test_the_new_error_and_event_are_exported_from_fairlib():
    import fairlib
    from fairlib.core import errors, events

    assert fairlib.PromptConfigurationUnsupportedError is (
        errors.PromptConfigurationUnsupportedError
    )
    assert issubclass(
        errors.PromptConfigurationUnsupportedError, errors.ConfigurationError
    )
    assert fairlib.AddedNullsRemovedEvent is events.AddedNullsRemovedEvent


def test_the_agent_binds_its_bus_on_any_abstract_security_manager():
    """The agent hands its bus to the executor's manager through the interface."""
    from typing import List, Optional

    from fairlib.core.event_bus import AgentEventBus
    from fairlib.core.security_manager import SecurityManager
    from fairlib.core.tool_executor import ToolExecutor
    from fairlib.core.tool_registry import ToolRegistry
    from fairlib.modules.memory.base import WorkingMemory
    from fairlib.modules.planning.react_planner import ReActPlanner
    from fairlib.modules.security.local_workspace import LocalWorkspace
    from tests.modules.planning.scripted_model import reply_model

    bound: List[Optional[AgentEventBus]] = []

    class _BusRecording(SecurityManager):
        def bind_event_bus(self, events: Optional[AgentEventBus]) -> None:
            bound.append(events)

    llm = reply_model("Thought: t\nAction:\ntool_name: final_answer\ntool_input: done")
    registry = ToolRegistry()
    agent = SimpleAgent(
        llm=llm,
        planner=ReActPlanner(llm, registry),
        tool_executor=ToolExecutor(registry, _BusRecording(LocalWorkspace())),
        memory=WorkingMemory(),
    )
    assert bound == [agent.events]


def _gated_agent(llm, *tools, manager=None):
    from fairlib.core.tool_executor import ToolExecutor
    from fairlib.core.tool_registry import ToolRegistry
    from fairlib.modules.memory.base import WorkingMemory
    from fairlib.modules.planning.react_planner import ReActPlanner, ReplyFormat

    registry = ToolRegistry()
    for tool in tools:
        registry.register_tool(tool)
    return SimpleAgent(
        llm=llm,
        planner=ReActPlanner(llm, registry, reply_format=ReplyFormat.KEY_VALUE),
        tool_executor=ToolExecutor(registry, manager),
        memory=WorkingMemory(),
        max_steps=3,
    )


def _denials_of(agent):
    from fairlib.core.events import CapabilityDeniedEvent

    seen = []
    agent.events.subscribe(CapabilityDeniedEvent, seen.append)
    return seen


def test_a_model_denial_through_the_agent_publishes_exactly_one_event():
    """The agent's own model call refused by the bag is reported once."""
    from fairlib.core.capability_bag import CapabilityBag
    from fairlib.core.errors import CapabilityDeniedError
    from fairlib.core.security_manager import SecurityManager
    from fairlib.modules.security.local_workspace import LocalWorkspace
    from tests.modules.planning.scripted_model import gated_script_model

    llm = gated_script_model("never", model_name="denied-model")
    manager = SecurityManager(
        LocalWorkspace(), capability_bag=CapabilityBag.from_grants(tools=["x"])
    )
    agent = _gated_agent(llm, manager=manager)
    denials = _denials_of(agent)
    with pytest.raises(CapabilityDeniedError):
        asyncio.run(agent.arun("hi"))
    assert [(d.grant_kind, d.resource, d.tool_name) for d in denials] == [
        ("model", "denied-model", "")
    ]


def test_a_tool_calling_the_agents_bound_model_publishes_one_denial():
    """A tool whose call to the agent's own model is denied is reported once, by the model."""
    from fairlib.core.capability_bag import CapabilityBag
    from fairlib.core.interfaces.tools import AbstractTool
    from fairlib.core.message import Message
    from fairlib.core.security_context import security_manager_scope
    from fairlib.core.security_manager import SecurityManager
    from fairlib.core.types import SideEffect, StringInput, TextResult
    from fairlib.modules.security.local_workspace import LocalWorkspace
    from tests.modules.planning.scripted_model import gated_script_model

    llm = gated_script_model(
        'Thought: t\nAction:\ntool_name: ask_model\ntool_input: {"input": "q"}',
        'Thought: t\nAction:\ntool_name: final_answer\ntool_input: {"text": "done"}',
        model_name="agent-model",
    )

    class _AskModel(AbstractTool):
        name = "ask_model"
        description = "Asks the model."
        input_schema = StringInput
        output_schema = TextResult
        side_effect = SideEffect.READ_ONLY

        async def acall(self, tool_input, context: ToolCallContext):
            with security_manager_scope(
                SecurityManager(LocalWorkspace(), capability_bag=CapabilityBag())
            ):
                await llm.ainvoke([Message.user("q")])
            return TextResult(result="unreachable")

    agent = _gated_agent(llm, _AskModel())
    denials = _denials_of(agent)
    assert asyncio.run(agent.arun("hi")) == "done"
    assert [(d.grant_kind, d.resource) for d in denials] == [("model", "agent-model")]


_FINAL_DONE = (
    '{"thought": "t", "action": {"tool_name": "final_answer", '
    '"tool_input": {"text": "done"}}}'
)


def test_an_agent_built_without_an_executor_answers():
    """A toolless agent needs a model, a planner and a memory."""
    from fairlib.core.tool_executor import ToolExecutor
    from fairlib.modules.memory.base import WorkingMemory
    from fairlib.modules.planning.react_planner import ReActPlanner
    from tests.modules.planning.scripted_model import reply_model

    llm = reply_model(_FINAL_DONE)
    planner = ReActPlanner(llm)
    agent = SimpleAgent(llm, planner, WorkingMemory())
    assert isinstance(agent.tool_executor, ToolExecutor)
    assert agent.tool_executor.tool_registry is planner.tool_registry
    assert asyncio.run(agent.arun("hi")) == "done"


def test_an_agent_built_without_a_memory_is_refused():
    """Memory is a required argument; leaving it out is Python's TypeError."""
    from fairlib.modules.planning.react_planner import ReActPlanner
    from tests.modules.planning.scripted_model import reply_model

    llm = reply_model(_FINAL_DONE)
    with pytest.raises(TypeError, match="memory"):
        SimpleAgent(llm=llm, planner=ReActPlanner(llm))


def test_an_executor_in_the_memory_position_is_refused_naming_its_type():
    """An executor where memory goes fails typed, before anything binds."""
    from fairlib.core.errors import ConfigurationError
    from fairlib.core.tool_executor import ToolExecutor
    from fairlib.core.tool_registry import ToolRegistry
    from fairlib.modules.memory.base import WorkingMemory
    from fairlib.modules.planning.react_planner import ReActPlanner
    from tests.modules.planning.scripted_model import reply_model

    llm = reply_model(_FINAL_DONE)
    registry = ToolRegistry()
    planner = ReActPlanner(llm, registry)
    executor = ToolExecutor(registry)
    planner_bus = planner._event_bus
    with pytest.raises(
        ConfigurationError, match="SummarizingMemory as its memory; got ToolExecutor"
    ):
        SimpleAgent(llm, planner, executor, WorkingMemory())
    assert planner._event_bus is planner_bus
    assert executor.event_bus is None


def test_a_memory_that_only_claims_to_be_a_working_memory_is_refused():
    """The check reads the real type, not a __class__ the object reports."""
    from fairlib.core.errors import ConfigurationError
    from fairlib.modules.memory.base import WorkingMemory
    from fairlib.modules.planning.react_planner import ReActPlanner
    from tests.modules.planning.scripted_model import reply_model

    class _Impostor:
        @property
        def __class__(self):
            return WorkingMemory

    llm = reply_model(_FINAL_DONE)
    with pytest.raises(ConfigurationError, match="got _Impostor"):
        SimpleAgent(llm, ReActPlanner(llm), _Impostor())


def test_the_default_executor_is_bound_to_the_agents_bus():
    """The executor built for None gets the binding an explicit one gets."""
    from fairlib.core.event_bus import AgentEventBus
    from fairlib.modules.memory.base import WorkingMemory
    from fairlib.modules.planning.react_planner import ReActPlanner
    from tests.modules.planning.scripted_model import reply_model

    llm = reply_model(_FINAL_DONE)
    bus = AgentEventBus()
    agent = SimpleAgent(
        llm=llm, planner=ReActPlanner(llm), memory=WorkingMemory(), events=bus
    )
    assert agent.tool_executor.event_bus is bus


def test_a_planner_that_offers_no_registry_gets_an_executor_over_an_empty_one():
    """A planner whose tool_registry is None is paired with an empty registry."""
    from typing import Union

    from fairlib.core.interfaces.planner import AbstractPlanner
    from fairlib.core.message import FinalAnswer, Message, ToolCallBatch
    from fairlib.core.tool_registry import ToolRegistry
    from fairlib.modules.memory.base import WorkingMemory
    from tests.modules.planning.scripted_model import reply_model

    class _Toolless(AbstractPlanner):
        model_needs = ModelNeeds()

        async def aplan(
            self, messages, request, *, step, generation_options
        ) -> Union[ToolCallBatch, FinalAnswer]:
            return FinalAnswer(text="done")

        def format_turn_for_memory(
            self, step: Union[ToolCallBatch, FinalAnswer]
        ) -> Message:
            return Message.assistant(str(step))

        def format_observation_for_memory(
            self, tool_name: str, observation: str, call_id: str | None = None
        ) -> Message:
            return Message.user(observation_text(tool_name, observation))

    agent = SimpleAgent(
        llm=reply_model(""), planner=_Toolless(), memory=WorkingMemory()
    )
    registry = agent.tool_executor.tool_registry
    assert isinstance(registry, ToolRegistry)
    assert registry.get_all_tools() == {}


def test_an_explicit_executor_and_memory_are_kept():
    """Given collaborators are used as given."""
    from fairlib.core.tool_executor import ToolExecutor
    from fairlib.core.tool_registry import ToolRegistry
    from fairlib.modules.memory.base import WorkingMemory
    from fairlib.modules.planning.react_planner import ReActPlanner
    from tests.modules.planning.scripted_model import reply_model

    llm = reply_model(_FINAL_DONE)
    registry = ToolRegistry()
    executor = ToolExecutor(registry)
    memory = WorkingMemory(max_size=4)
    agent = SimpleAgent(
        llm, ReActPlanner(llm, registry), memory, tool_executor=executor
    )
    assert agent.tool_executor is executor
    assert agent.memory is memory


def test_a_mismatched_explicit_executor_is_still_refused():
    """The same-registry check holds an explicit executor to the planner's registry."""
    from fairlib.core.errors import ConfigurationError
    from fairlib.core.tool_executor import ToolExecutor
    from fairlib.core.tool_registry import ToolRegistry
    from fairlib.modules.memory.base import WorkingMemory
    from fairlib.modules.planning.react_planner import ReActPlanner
    from tests.modules.planning.scripted_model import reply_model

    llm = reply_model(_FINAL_DONE)
    with pytest.raises(ConfigurationError, match="different objects"):
        SimpleAgent(
            llm,
            ReActPlanner(llm),
            WorkingMemory(),
            tool_executor=ToolExecutor(ToolRegistry()),
        )


def test_assigning_none_to_tool_executor_installs_one_over_the_planners_registry():
    """The setter follows the constructor's rule for None."""
    from fairlib.core.tool_executor import ToolExecutor
    from fairlib.core.tool_registry import ToolRegistry
    from fairlib.modules.memory.base import WorkingMemory
    from fairlib.modules.planning.react_planner import ReActPlanner
    from tests.modules.planning.scripted_model import reply_model

    llm = reply_model(_FINAL_DONE)
    registry = ToolRegistry()
    explicit = ToolExecutor(registry)
    agent = SimpleAgent(
        llm, ReActPlanner(llm, registry), WorkingMemory(), tool_executor=explicit
    )
    agent.tool_executor = None
    assert agent.tool_executor is not explicit
    assert agent.tool_executor.tool_registry is registry
    assert agent.tool_executor.event_bus is agent.events


def test_a_tool_that_needs_a_security_manager_is_refused_under_the_default_executor():
    """The default executor has no security manager, so an isolated tool is refused."""
    from fairlib.core.errors import SandboxUnavailableError, ToolInvocationError
    from fairlib.core.events import ToolCallPostEvent
    from fairlib.core.interfaces.tools import AbstractTool
    from fairlib.core.sandbox import IsolationLevel
    from fairlib.core.types import SideEffect, StringInput, TextResult
    from fairlib.modules.memory.base import WorkingMemory
    from fairlib.modules.planning.react_planner import ReActPlanner
    from tests.modules.planning.scripted_model import gated_script_model

    ran = []

    class _Isolated(AbstractTool):
        name = "isolated_tool"
        description = "Runs only in a child."
        input_schema = StringInput
        output_schema = TextResult
        side_effect = SideEffect.READ_ONLY
        isolation = IsolationLevel.ISOLATED

        async def acall(self, tool_input, context: ToolCallContext):
            ran.append(tool_input)
            return TextResult(result="ran")

    llm = gated_script_model(
        '{"thought": "t", "action": {"tool_name": "isolated_tool", '
        '"tool_input": {"input": "x"}}}',
        _FINAL_DONE,
    )
    planner = ReActPlanner(llm)
    planner.tool_registry.register_tool(_Isolated())
    agent = SimpleAgent(llm=llm, planner=planner, memory=WorkingMemory(), max_steps=3)
    posts = []
    agent.events.subscribe(ToolCallPostEvent, posts.append)
    assert asyncio.run(agent.arun("hi")) == "done"
    assert ran == []
    assert [p.succeeded for p in posts] == [False]
    assert isinstance(posts[0].error, ToolInvocationError)
    assert isinstance(posts[0].error.__cause__, SandboxUnavailableError)
