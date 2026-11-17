# tests/modules/planning/test_example_validation.py
"""A worked example is data: the planner checks it and renders it in its own format.

When it prepares the prompt, the planner refuses an example whose turn its own
reader does not read back as the same step, and the builder, rendering it,
refuses a call or result naming a tool its catalog does not hold or an input
the tool's schema refuses, so a stale or unreadable example fails once,
loudly. Each example turn in the system prompt is the turn the session
history holds for the same step.
"""

import asyncio
import json
from unittest.mock import MagicMock

import pytest
from pydantic import BaseModel, Field

from fairlib.conformance.partners import ScriptedAdapter
from fairlib.core.chat_model import ChatModel
from fairlib.core.errors import ConfigurationError
from fairlib.core.interfaces.tools import AbstractTool
from fairlib.core.message import (
    Action,
    FinalAnswer,
    Observation,
    Thought,
    ToolCallBatch,
)
from fairlib.core.prompts import Example, PromptBuilder
from fairlib.core.prompts.models import PromptContent
from fairlib.core.session_log import TranscriptView
from fairlib.core.tool_executor import ToolExecutor
from fairlib.core.tool_registry import ToolRegistry
from fairlib.core.types import SideEffect, TextResult, ToolCallContext, ToolOutput
from fairlib.modules.agent.simple_agent import SimpleAgent
from fairlib.modules.planning.react_planner import ReActPlanner, ReplyFormat
from tests.fake_adapter import Reply
from tests.modules.planning.scripted_model import reply_adapter, schema_adapter


class _PairInput(BaseModel):
    a: str = Field(description="First string.")
    b: str = Field(description="Second string.")


class _PairTool(AbstractTool):
    name = "pair_tool"
    description = "Joins two strings."
    input_schema = _PairInput
    output_schema = TextResult
    side_effect = SideEffect.READ_ONLY

    async def acall(
        self, tool_input: _PairInput, context: ToolCallContext
    ) -> ToolOutput:
        return TextResult(result=f"{tool_input.a}|{tool_input.b}")


def _registry() -> ToolRegistry:
    registry = ToolRegistry()
    registry.register_tool(_PairTool())
    return registry


def _call(tool_input=None, tool="pair_tool", thought="Join them.") -> ToolCallBatch:
    tool_input = {"a": "x", "b": "y"} if tool_input is None else tool_input
    return ToolCallBatch(Thought(thought), (Action(tool, tool_input),))


_JOIN = Example(
    "Join x and y.",
    (
        _call(),
        Observation("pair_tool", "x|y"),
        FinalAnswer("x|y", thought=Thought("Joined.")),
    ),
)

# The configurations: name -> the ReActPlanner keywords that select it. The
# constrained one also runs on a model that declares response_schema.
CONFIGS = {
    "json_action": {},
    "key_value": {"reply_format": ReplyFormat.KEY_VALUE},
    "json_action_batch": {"max_actions_per_turn": 4},
    "constrained": {"reply_format": ReplyFormat.KEY_VALUE},
}


def _planner(config, *examples, planner_class=ReActPlanner, adapter=None):
    builder = PromptBuilder()
    builder.examples.extend(examples)
    if adapter is None:
        adapter = schema_adapter() if config == "constrained" else ScriptedAdapter([])
    return planner_class(
        llm=ChatModel(adapter),
        tool_registry=_registry(),
        prompt_builder=builder,
        stream=False,
        **CONFIGS[config],
    )


def _run(config, example, request):
    """Run an agent whose model replies with the turns of example's steps; return it, its planner and its adapter."""
    adapter = schema_adapter() if config == "constrained" else reply_adapter()
    planner = _planner(config, example, adapter=adapter)
    replies: list[Reply] = [
        planner.render_step(step).text
        for step in example.steps
        if not isinstance(step, Observation)
    ]
    adapter.replies = replies
    agent = SimpleAgent(
        planner.llm, planner, tool_executor=ToolExecutor(planner.tool_registry)
    )
    asyncio.run(agent.arun(request))
    return agent, planner, adapter


@pytest.mark.parametrize("config", list(CONFIGS))
def test_each_example_turn_is_the_turn_history_holds_for_the_same_step(config):
    agent, planner, adapter = _run(config, _JOIN, _JOIN.user)
    constrained = adapter.requests[0].response_schema is not None
    assert constrained is (config == "constrained")
    history = TranscriptView(agent.session_log, planner).messages
    assert [message.role for message in history] == [
        "user",
        "assistant",
        "user",
        "assistant",
    ]
    section = "\n".join(
        ["--- Example 1 ---", f"User: {history[0].text}"]
        + [message.text for message in history[1:]]
    )
    assert section + "\n\n# --- Output Format ---" in planner.render_system_prompt()


def test_switching_the_reply_format_renders_the_same_example_anew():
    json_prompt = _planner("json_action", _JOIN).render_system_prompt()
    key_value_prompt = _planner("key_value", _JOIN).render_system_prompt()
    assert '{"thought": "Join them.", "action": {"tool_name": "pair_tool"' in (
        json_prompt
    )
    assert "Thought: Join them.\nAction:\ntool_name: pair_tool\n" in key_value_prompt


def test_examples_never_enter_the_session_log():
    example = Example(
        "An example-only request.",
        (_call(), Observation("pair_tool", "an example-only result"), FinalAnswer("a")),
    )
    agent, planner, _ = _run("json_action", example, "The real request.")
    assert "example-only" in planner.render_system_prompt()
    stored = json.dumps([record.to_dict() for record in agent.session_log.records])
    assert "The real request." in stored
    assert "example-only" not in stored


@pytest.mark.parametrize(
    "step, refusal",
    [
        (_call(tool="lookup"), "calls 'lookup', which the tool catalog does not hold"),
        (_call({"a": "x"}), "input to .pair_tool. is refused"),
        (Observation("lookup", "r"), "answers 'lookup', which the tool catalog"),
        (_call(thought="\ud800"), "does not read back"),
    ],
    ids=[
        "unregistered_tool",
        "refused_input",
        "unregistered_observation_tool",
        "unreadable_turn",
    ],
)
@pytest.mark.parametrize("config", list(CONFIGS))
def test_an_example_the_planner_would_not_take_is_refused_by_its_system_prompt(
    config, step, refusal
):
    planner = _planner(config, Example("q", (FinalAnswer("a"),)), Example("q", (step,)))
    with pytest.raises(ConfigurationError, match=f"step 1 of example 2: .*{refusal}"):
        planner.render_system_prompt()


def test_a_turn_that_reads_back_as_another_step_is_refused():
    class _Drifting(ReActPlanner):
        def render_step(self, step):
            turn = super().render_step(step)
            return turn.with_text(turn.text.replace('"x"', '"z"'))

    planner = _planner("json_action", _JOIN, planner_class=_Drifting)
    with pytest.raises(ConfigurationError, match="reads back as another step"):
        planner.render_system_prompt()


def test_a_batch_above_the_planner_s_count_is_refused_by_its_example():
    two = ToolCallBatch(Thought("t"), _call().actions * 2)
    planner = _planner("json_action", Example("q", (two,), name="pair"))
    with pytest.raises(
        ConfigurationError, match=r"step 1 of example 1 \('pair'\): .*max_actions"
    ):
        planner.render_system_prompt()
    _planner("json_action_batch", Example("q", (two,))).render_system_prompt()


def test_an_entry_that_is_not_an_example_is_refused():
    planner = _planner("json_action", "User: hi\nThought: greet")
    with pytest.raises(ConfigurationError, match="example 1 is str, not an Example"):
        planner.render_system_prompt()


def test_checking_an_example_emits_no_events():
    planner = _planner("constrained", _JOIN)
    bus = MagicMock()
    planner.bind_event_bus(bus)
    planner.render_system_prompt()
    bus.emit.assert_not_called()


def test_an_in_place_edit_is_checked_on_the_next_preparation():
    planner = _planner("json_action", _JOIN)
    planner.render_system_prompt()
    planner.prompt_builder.set_example("stale", None, (_call(tool="lookup"),))
    with pytest.raises(ConfigurationError, match=r"example 2 \('stale'\)"):
        planner.render_system_prompt()
    planner.tool_registry = None
    planner.prompt_builder.remove_example("stale")
    with pytest.raises(ConfigurationError, match="step 1 of example 1"):
        planner.render_system_prompt()


def test_loaded_prompt_content_is_checked_on_the_next_preparation():
    from fairlib.core.prompts.models import _example_document

    planner = _planner("json_action")
    planner.render_system_prompt()
    stale = _example_document(Example(None, (_call(tool="lookup"),)))
    planner.apply_prompt_configuration(PromptContent(examples=[stale]))
    with pytest.raises(ConfigurationError, match="does not hold"):
        planner.render_system_prompt()


@pytest.mark.parametrize("config", ["json_action", "key_value", "json_action_batch"])
def test_a_builder_entry_cannot_take_a_mandatory_instruction_name(config):
    planner = _planner(config)
    planner.prompt_builder.set_format_instruction("response_format", "Answer in haiku.")
    with pytest.raises(ConfigurationError, match="mandatory format rules"):
        planner.render_system_prompt()


@pytest.mark.parametrize("config", ["json_action", "key_value", "json_action_batch"])
def test_every_mandatory_instruction_carries_a_distinct_name(config):
    planner = _planner(config)
    names = [instruction.name for instruction in planner._mandatory_instructions()]
    assert all(names) and len(set(names)) == len(names)


def test_a_repeated_example_name_is_refused_at_preparation():
    planner = _planner(
        "json_action",
        Example("q", _JOIN.steps, name="add"),
        Example("q", _JOIN.steps, name="add"),
    )
    with pytest.raises(ConfigurationError, match="More than one example is named"):
        planner.render_system_prompt()


class _HostileName(str):
    """A str subclass whose own hash, equality, and repr raise."""

    def __hash__(self):
        raise RuntimeError("hostile hash")

    def __eq__(self, other):
        raise RuntimeError("hostile eq")

    def __repr__(self):
        raise RuntimeError("hostile repr")


def test_a_refused_example_is_reported_by_its_plain_name():
    example = Example("q", (_call(tool="lookup"),), name=_HostileName("bad"))
    planner = _planner("json_action", example)
    with pytest.raises(ConfigurationError, match=r"example 1 \('bad'\)"):
        planner.render_system_prompt()
