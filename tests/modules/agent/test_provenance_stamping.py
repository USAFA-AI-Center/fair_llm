# <NOT_REVIEWED>
"""The agent writes Message.provenance, so a custom planner has nothing to write."""

from typing import Any, List

import pytest

from fairlib.conformance.partners import ScriptedAdapter
from fairlib.core.chat_model import ChatModel
from fairlib.core.errors import InvalidAgentInputError, PlannerParseError
from fairlib.core.interfaces.planner import AbstractPlanner
from fairlib.core.interfaces.tools import AbstractTool
from fairlib.core.message import (
    Action,
    FinalAnswer,
    Message,
    Provenance,
    TextBlock,
    Thought,
    ToolCallBatch,
    ToolCallBlock,
    current_request_index,
    normalize_user_input,
    observation_text,
)
from fairlib.core.tool_executor import ToolExecutor
from fairlib.core.tool_registry import ToolRegistry
from fairlib.core.types import (
    ModelNeeds,
    SideEffect,
    StringInput,
    TextResult,
    ToolCallContext,
    ToolOutput,
)
from fairlib.modules.agent.simple_agent import SimpleAgent
from fairlib.modules.memory.base import WorkingMemory
from tests.fake_adapter import fake_capabilities


class _Planner(AbstractPlanner):
    model_needs = ModelNeeds()

    def __init__(self, steps: List[Any]) -> None:
        self._steps = list(steps)

    async def aplan(self, history, request, *, step, generation_options):
        return self._next()

    def _next(self):
        step = self._steps.pop(0)
        if isinstance(step, Exception):
            raise step
        return step

    def format_turn_for_memory(self, step) -> Message:
        if isinstance(step, FinalAnswer):
            return Message.assistant(step.text)
        return Message.assistant(step.thought.text)

    def format_observation_for_memory(
        self, tool_name: str, observation: str, call_id: str | None = None
    ) -> Message:
        return Message.user(observation_text(tool_name, observation))


class _Echo(AbstractTool):
    name = "echo"
    description = "Echoes."
    input_schema = StringInput
    output_schema = TextResult
    side_effect = SideEffect.READ_ONLY

    async def acall(
        self, tool_input: StringInput, context: ToolCallContext
    ) -> ToolOutput:
        return TextResult(result=f"echo:{tool_input.input}")


def _agent(planner: AbstractPlanner, model: ChatModel, **kwargs) -> SimpleAgent:
    registry = ToolRegistry()
    registry.register_tool(_Echo())
    return SimpleAgent(
        llm=model,
        planner=planner,
        tool_executor=ToolExecutor(registry),
        memory=WorkingMemory(),
        **kwargs,
    )


def _call(provider_call_id=None) -> ToolCallBatch:
    return ToolCallBatch(
        thought=Thought(text="think"),
        actions=(
            Action(tool_name="echo", tool_input="x", provider_call_id=provider_call_id),
        ),
    )


@pytest.mark.asyncio
async def test_the_default_observation_is_stamped_when_it_is_committed():
    agent = _agent(
        _Planner([_call(), FinalAnswer(text="done")]), ChatModel(ScriptedAdapter([]))
    )
    await agent.arun("hi")
    history = await agent.memory.aget_history()
    assert [m.provenance for m in history] == [
        None,
        None,
        Provenance.OBSERVATION,
        None,
    ]
    assert history[2].metadata == {}
    assert current_request_index(history) == 0


@pytest.mark.asyncio
async def test_a_custom_planner_writes_no_provenance():
    class _OwnShape(_Planner):
        def format_observation_for_memory(self, tool_name, observation, call_id=None):
            return Message.user(observation_text(tool_name, observation))

    agent = _agent(
        _OwnShape([_call(), FinalAnswer(text="done")]), ChatModel(ScriptedAdapter([]))
    )
    assert await agent.arun("hi") == "done"
    history = await agent.memory.aget_history()
    assert history[2].provenance is Provenance.OBSERVATION
    assert current_request_index(history) == 0


@pytest.mark.asyncio
async def test_a_keyed_tool_observation_is_stamped_too():
    class _Native(_Planner):
        def format_turn_for_memory(self, step) -> Message:
            if isinstance(step, FinalAnswer):
                return Message.assistant(step.text)
            return Message(
                role="assistant",
                content=(
                    TextBlock(step.thought.text),
                    ToolCallBlock(
                        step.actions[0].provider_call_id, "echo", {"input": "x"}
                    ),
                ),
            )

        def format_observation_for_memory(self, tool_name, observation, call_id=None):
            return Message.tool_result(call_id, observation)

    agent = _agent(
        _Native([_call("c1"), FinalAnswer(text="done")]),
        ChatModel(
            ScriptedAdapter([], capabilities=fake_capabilities(tool_results=True))
        ),
    )
    assert await agent.arun("hi") == "done"
    history = await agent.memory.aget_history()
    assert history[2].role == "tool"
    assert history[2].provenance is Provenance.OBSERVATION


@pytest.mark.asyncio
async def test_a_parse_correction_is_stamped():
    planner = _Planner([PlannerParseError("nothing usable"), FinalAnswer(text="done")])
    agent = _agent(planner, ChatModel(ScriptedAdapter([])))
    await agent.arun("hi")
    history = await agent.memory.aget_history()
    assert history[1].provenance is Provenance.CORRECTION
    assert history[1].metadata == {}
    assert current_request_index(history) == 0


@pytest.mark.asyncio
async def test_the_note_after_repeated_calls_is_stamped():
    planner = _Planner([_call(), _call(), _call(), FinalAnswer(text="done")])
    agent = _agent(planner, ChatModel(ScriptedAdapter([])), repeated_call_threshold=2)
    await agent.arun("hi")
    history = await agent.memory.aget_history()
    notes = [m for m in history if m.provenance is Provenance.CORRECTION]
    assert notes
    assert all("echo" in m.text for m in notes)


class TestUserInput:
    @pytest.mark.parametrize("member", list(Provenance))
    def test_user_input_claiming_a_framework_origin_is_refused(self, member):
        with pytest.raises(InvalidAgentInputError, match="provenance"):
            normalize_user_input(Message.user("hi", provenance=member))

    @pytest.mark.parametrize(
        "key",
        [
            "fairlib.observation",
            "fairlib.correction",
            "fairlib.summary",
            "fairlib.re_grounded",
        ],
    )
    def test_metadata_is_the_callers_whatever_its_keys(self, key):
        message = Message.user("hi", metadata={key: True})
        assert normalize_user_input(message) == (message, "hi")
