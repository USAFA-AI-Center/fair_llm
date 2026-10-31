# <NOT_REVIEWED>
"""The agent writes Message.provenance, so a custom planner has nothing to write."""

from typing import Any, List

import pytest

from fairlib.core.errors import InvalidAgentInputError, PlannerParseError
from fairlib.core.generation_options import GENERATION_OPTION_NAMES
from fairlib.core.interfaces.llm import AbstractChatModel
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
    observation_text,
)
from fairlib.core.types import (
    ModelCapabilities,
    ModelDescription,
    SideEffect,
    StringInput,
    TextResult,
    ToolOutput,
)
from fairlib.modules.action.executor import ToolExecutor
from fairlib.modules.action.tools.registry import ToolRegistry
from fairlib.modules.agent.simple_agent import SimpleAgent
from fairlib.modules.agent.turn_normalize import normalize_user_input
from fairlib.modules.memory.base import WorkingMemory


class _Model(AbstractChatModel):
    """Never called: the planner returns its steps from a list."""

    tool_results = False

    def invoke(self, messages, **kwargs):
        return Message.assistant("")

    async def ainvoke(self, messages, **kwargs):
        return Message.assistant("")

    def stream(self, messages, **kwargs):
        yield Message.assistant("")

    async def astream(self, messages, **kwargs):
        yield Message.assistant("")

    def get_model_capabilities(self) -> ModelCapabilities:
        return ModelCapabilities(
            streaming=False,
            tool_calling=False,
            vision=False,
            max_context_window=None,
            generation_options=frozenset(GENERATION_OPTION_NAMES),
            tool_results=self.tool_results,
            max_stop_sequences=None,
            guaranteed_concurrent_calls=None,
        )

    def describe_config(self) -> ModelDescription:
        return ModelDescription(
            adapter="_Model", model_name="m", provider="mal", adapter_kwargs={}
        )


class _NativeModel(_Model):
    tool_results = True


class _Planner(AbstractPlanner):
    def __init__(self, steps: List[Any]) -> None:
        self._steps = list(steps)

    def plan(self, history, user_input=None, **kwargs):
        return self._next()

    async def aplan(self, history, user_input=None, **kwargs):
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


class _Echo(AbstractTool):
    name = "echo"
    description = "Echoes."
    input_schema = StringInput
    output_schema = TextResult
    side_effect = SideEffect.READ_ONLY

    async def acall(self, tool_input: StringInput) -> ToolOutput:
        return TextResult(result=f"echo:{tool_input.input}")


def _agent(planner: AbstractPlanner, model: AbstractChatModel, **kwargs) -> SimpleAgent:
    registry = ToolRegistry()
    registry.register_tool(_Echo())
    return SimpleAgent(
        llm=model,
        planner=planner,
        tool_executor=ToolExecutor(registry),
        memory=WorkingMemory(),
        **kwargs,
    )


def _call(call_id=None) -> ToolCallBatch:
    return ToolCallBatch(
        thought=Thought(text="think"),
        actions=(Action(tool_name="echo", tool_input="x", call_id=call_id),),
    )


@pytest.mark.asyncio
async def test_the_default_observation_is_stamped_when_it_is_committed():
    agent = _agent(_Planner([_call(), FinalAnswer(text="done")]), _Model())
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

    agent = _agent(_OwnShape([_call(), FinalAnswer(text="done")]), _Model())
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
                    ToolCallBlock(step.actions[0].call_id, "echo", {"input": "x"}),
                ),
            )

        def format_observation_for_memory(self, tool_name, observation, call_id=None):
            return Message.tool_result(call_id, observation)

    agent = _agent(_Native([_call("c1"), FinalAnswer(text="done")]), _NativeModel())
    assert await agent.arun("hi") == "done"
    history = await agent.memory.aget_history()
    assert history[2].role == "tool"
    assert history[2].provenance is Provenance.OBSERVATION


@pytest.mark.asyncio
async def test_a_parse_correction_is_stamped():
    planner = _Planner([PlannerParseError("nothing usable"), FinalAnswer(text="done")])
    agent = _agent(planner, _Model())
    await agent.arun("hi")
    history = await agent.memory.aget_history()
    assert history[1].provenance is Provenance.CORRECTION
    assert history[1].metadata == {}
    assert current_request_index(history) == 0


@pytest.mark.asyncio
async def test_the_note_after_repeated_calls_is_stamped():
    planner = _Planner([_call(), _call(), _call(), FinalAnswer(text="done")])
    agent = _agent(planner, _Model(), repeated_call_threshold=2)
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
