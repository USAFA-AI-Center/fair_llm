# tests/modules/planning/test_render_system_prompt.py
"""render_system_prompt: the one-call transparency view of the full prompt.

The builder holds only application content; this method shows everything
the model actually receives - the app's content, the merged mandatory
instructions, and the rendered catalog - so a reader never has to
reassemble the prompt from code and content by hand.
"""

import pytest

from fairlib.conformance.partners import ScriptedAdapter
from fairlib.core.chat_model import ChatModel
from fairlib.core.interfaces.tools import AbstractTool
from fairlib.core.message import Message
from fairlib.core.tool_registry import ToolRegistry
from fairlib.core.types import (
    SideEffect,
    StringInput,
    TextResult,
    ToolCallContext,
    ToolOutput,
)
from fairlib.modules.planning.react_planner import ReActPlanner, ReplyFormat


class _EchoTool(AbstractTool):
    name = "echo_tool"
    description = "Echoes the input string."
    input_schema = StringInput
    output_schema = TextResult
    side_effect = SideEffect.READ_ONLY

    async def acall(
        self, tool_input: StringInput, context: ToolCallContext
    ) -> ToolOutput:
        return TextResult(result=tool_input.input)


class _Worker:
    role_description = "A worker that researches things."


def test_render_contains_app_content_mandatory_rules_and_catalog():
    from fairlib.core.prompts import PromptBuilder, RoleDefinition

    registry = ToolRegistry()
    registry.register_tool(_EchoTool())
    builder = PromptBuilder()
    builder.role_definition = RoleDefinition("An app-supplied test role.")
    planner = ReActPlanner(
        llm=ChatModel(ScriptedAdapter([])),
        tool_registry=registry,
        prompt_builder=builder,
    )

    rendered = planner.render_system_prompt()

    assert "An app-supplied test role." in rendered  # app content
    assert (
        "Your entire response is exactly one JSON object: its first character is"
        in (rendered)
    )  # code-side contract
    assert "echo_tool" in rendered  # rendered catalog


def test_render_of_bare_planner_is_contract_and_catalog_only():
    # fairlib ships no prompt content: a planner constructed without a
    # builder renders ONLY its mandatory rules and the catalog - no role, no
    # time line, no examples, no workflow text.
    registry = ToolRegistry()
    registry.register_tool(_EchoTool())
    planner = ReActPlanner(llm=ChatModel(ScriptedAdapter([])), tool_registry=registry)

    rendered = planner.render_system_prompt()

    assert (
        "Your entire response is exactly one JSON object: its first character is"
        in rendered
    )
    assert "echo_tool" in rendered
    assert "# --- Role and Goal ---" not in rendered
    assert "# --- Example Workflows ---" not in rendered


def test_render_matches_what_plan_sends():
    registry = ToolRegistry()
    registry.register_tool(_EchoTool())
    planner = ReActPlanner(llm=ChatModel(ScriptedAdapter([])), tool_registry=registry)

    rendered = planner.render_system_prompt()
    system_msg = planner._prepare_and_build_messages([], Message.user("hi"))[0]

    # With the time line off by default the view and the sent prompt are the
    # same bytes, whole.
    assert system_msg.role == "system"
    assert rendered == system_msg.text


def _rendered(**settings) -> str:
    """The system prompt of a ReActPlanner configured by settings."""
    registry = ToolRegistry()
    registry.register_tool(_EchoTool())
    return ReActPlanner(
        llm=ChatModel(ScriptedAdapter([])), tool_registry=registry, **settings
    ).render_system_prompt()


# The one taught call shape: tool_input is the tool_input of that tool's
# Example call, and a tool listed with no Example call takes one JSON object.
_JSON_SHAPE = (
    "'tool_input': the tool_input of that tool's Example call in the tool list, "
    "with your values; a tool listed with no Example call takes one JSON object "
    "of the keys you send it."
)
_KV_SHAPE = (
    "tool_input: [The tool_input of that tool's Example call, with your values; "
    "for a tool with no Example call, one JSON object of the keys you send it.]"
)


def test_key_value_format_states_the_tool_input_contract_plainly():
    rendered = _rendered(reply_format=ReplyFormat.KEY_VALUE)
    for coaching in ("EXACTLY two lines", "WRONG", "packed", "scalar value"):
        assert coaching not in rendered
    assert rendered.count(_KV_SHAPE) == 1
    assert "ok-plc" not in rendered
    assert "value itself" not in rendered


def test_json_planners_describe_tool_input_as_the_entry_shows_it():
    for settings in ({}, {"max_actions_per_turn": 16}):
        rendered = _rendered(**settings)
        assert "The string input for that tool" not in rendered
        assert "'tool_input' (string)" not in rendered
        assert rendered.count(_JSON_SHAPE) == 1
        assert "value itself" not in rendered
        assert "mapping the tool's input field names" not in rendered


def test_react_json_rules_state_the_json_only_rule_once():
    rendered = _rendered()
    assert rendered.count(_JSON_ONLY_RULE) == 1
    for restatement in (
        "MUST be a single, valid JSON object",
        "outside of the main JSON object",
        "The FIRST character of your response",
        "Never respond with anything other than this JSON object",
    ):
        assert restatement not in rendered
    assert "Under NO circumstances" not in rendered
    assert "non-negotiable" not in rendered


# The JSON rules' one statement of the JSON-only rule, its first and last characters named.
_JSON_ONLY_RULE = (
    "Your entire response is exactly one JSON object: its first character is "
    "'{' and its last character is '}', with nothing before or after it (no "
    "introduction, no explanation, no markdown fence)."
)


def _assert_states_the_rule_once(rendered: str) -> None:
    assert rendered.count(_JSON_ONLY_RULE) == 1
    assert rendered.count("first character") == 1
    assert rendered.count("nothing before or after") == 1
    for restatement in (
        "MUST be a single, valid JSON object",
        "outside the JSON object",
        "outside of the main JSON object",
    ):
        assert restatement not in rendered


def test_react_states_the_first_and_last_character_rule_once():
    _assert_states_the_rule_once(_rendered())


def test_a_constrained_key_value_call_states_the_rule_once():
    from tests.modules.planning.scripted_model import schema_reply_model

    registry = ToolRegistry()
    registry.register_tool(_EchoTool())
    planner = ReActPlanner(
        llm=schema_reply_model("{}"),
        tool_registry=registry,
        reply_format=ReplyFormat.KEY_VALUE,
    )
    assert planner._call_path().constrained
    rendered = planner._prepare_and_build_messages([], Message.user("hi"))[0].text
    _assert_states_the_rule_once(rendered)


def test_a_batch_planner_states_the_first_and_last_character_rule_once():
    _assert_states_the_rule_once(_rendered(max_actions_per_turn=16))


# The JSON rule lines every count shares.
_SHARED_JSON_LINES = (
    "1.  'thought': A string explaining your reasoning for the current step.",
    "    -   'tool_name': The string name of the tool to use, exactly as the tool "
    "list names it; 'final_answer' ends the task.",
    "    -   " + _JSON_SHAPE,
    "- ALWAYS use double quotes for all keys and string values.",
)


@pytest.mark.parametrize("count", [1, 4])
def test_the_json_rules_are_one_text_for_every_count(count):
    rendered = _rendered(max_actions_per_turn=count)
    lines = rendered.split("\n")
    assert lines.count(_JSON_ONLY_RULE) == 1
    key = "action" if count == 1 else "actions"
    assert lines[lines.index(_JSON_ONLY_RULE) + 1] == (
        f"This JSON object MUST have exactly two top-level keys: 'thought' and '{key}'."
    )
    for line in _SHARED_JSON_LINES:
        assert lines.count(line) == 1, line
    if count == 1:
        assert (
            lines.count(
                "2.  'action': An object containing the tool you will use, with two keys:"
            )
            == 1
        )
        assert "A turn holds at most" not in rendered
    else:
        assert (
            lines.count(
                "2.  'actions': A non-empty array of the tools you will use, each an "
                "object with two keys:"
            )
            == 1
        )
        assert (
            lines.count(
                f"A turn holds at most {count} actions. An input can use only results "
                "you have already seen in an observation. Calls that do not need each "
                "other's results go in the same turn. For example, two such calls in "
                'one turn: {"thought": "[your reasoning]", "actions": [{"tool_name": '
                '"[a tool]", "tool_input": [its input]}, {"tool_name": "[another '
                'tool]", "tool_input": [its input]}]}'
            )
            == 1
        )
        assert (
            lines.count(
                "- 'final_answer' must be the only action in the array when you use it."
            )
            == 1
        )
    assert "`" not in rendered
    assert "'tool_name' (string)" not in rendered
    assert "MUST be a single, valid JSON object" not in rendered
