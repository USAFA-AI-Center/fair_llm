"""render_system_prompt: the one-call transparency view of the full prompt.

The builder holds only application content; this method shows everything
the model actually receives - the app's content, the merged mandatory
instructions, and the rendered catalog - so a reader never has to
reassemble the prompt from code and content by hand.
"""

from fairlib.core.interfaces.tools import (
    AbstractTool,
    SideEffect,
    StringInput,
    TextResult,
    ToolOutput,
)
from fairlib.modules.action.tools.registry import ToolRegistry
from fairlib.modules.planning.react_planner import ReActPlanner


class _EchoTool(AbstractTool):
    name = "echo_tool"
    description = "Echoes the input string."
    input_schema = StringInput
    output_schema = TextResult
    side_effect = SideEffect.READ_ONLY

    async def acall(self, tool_input: StringInput) -> ToolOutput:
        return TextResult(result=tool_input.input)


class _Worker:
    role_description = "A worker that researches things."


def test_render_contains_app_content_mandatory_rules_and_catalog():
    from fairlib.core.prompts import PromptBuilder, RoleDefinition

    registry = ToolRegistry()
    registry.register_tool(_EchoTool())
    builder = PromptBuilder()
    builder.role_definition = RoleDefinition("An app-supplied test role.")
    planner = ReActPlanner(llm=None, tool_registry=registry, prompt_builder=builder)

    rendered = planner.render_system_prompt()

    assert "An app-supplied test role." in rendered  # app content
    assert (
        "Your entire response is exactly one JSON object, with nothing before or after it"
        in (rendered)
    )  # code-side contract
    assert "echo_tool" in rendered  # rendered catalog


def test_render_of_bare_planner_is_contract_and_catalog_only():
    # fairlib ships no prompt content: a planner constructed without a
    # builder renders ONLY its mandatory rules and the catalog - no role, no
    # time line, no examples, no workflow text.
    registry = ToolRegistry()
    registry.register_tool(_EchoTool())
    planner = ReActPlanner(llm=None, tool_registry=registry)

    rendered = planner.render_system_prompt()

    assert (
        "Your entire response is exactly one JSON object, with nothing before or after it"
        in rendered
    )
    assert "echo_tool" in rendered
    assert "# --- Role and Goal ---" not in rendered
    assert "# --- Example Workflows ---" not in rendered


def test_render_matches_what_plan_sends():
    registry = ToolRegistry()
    registry.register_tool(_EchoTool())
    planner = ReActPlanner(llm=None, tool_registry=registry)

    rendered = planner.render_system_prompt()
    system_msg = planner._prepare_and_build_messages([], "hi")[0]

    # With the time line off by default the view and the sent prompt are the
    # same bytes, whole.
    assert system_msg.role == "system"
    assert rendered == system_msg.content


def _rendered(planner_class) -> str:
    registry = ToolRegistry()
    registry.register_tool(_EchoTool())
    return planner_class(llm=None, tool_registry=registry).render_system_prompt()


# The one taught call shape: tool_input is what that tool's catalog entry shows.
_JSON_SHAPE = (
    "'tool_input': exactly the input that tool's entry in the tool list shows "
    "(its 'Example call' object with your values)."
)
_KV_SHAPE = (
    "tool_input: [Exactly the input that tool's entry shows: its 'Example call' "
    "object with your values.]"
)


def test_simple_react_format_states_the_tool_input_contract_plainly():
    from fairlib.modules.planning.simple_react_planner import SimpleReActPlanner

    rendered = _rendered(SimpleReActPlanner)
    for coaching in ("EXACTLY two lines", "WRONG", "packed", "scalar value"):
        assert coaching not in rendered
    assert rendered.count(_KV_SHAPE) == 1
    assert "ok-plc" not in rendered
    assert "value itself" not in rendered


def test_json_planners_describe_tool_input_as_the_entry_shows_it():
    from fairlib.modules.planning.multi_action_planner import MultiActionReActPlanner

    for planner_class in (ReActPlanner, MultiActionReActPlanner):
        rendered = _rendered(planner_class)
        assert "The string input for that tool" not in rendered
        assert "'tool_input' (string)" not in rendered
        assert rendered.count(_JSON_SHAPE) == 1
        assert "value itself" not in rendered
        assert "mapping the tool's input field names" not in rendered


def test_react_json_rules_state_the_json_only_rule_once():
    rendered = _rendered(ReActPlanner)
    rule = (
        "Your entire response is exactly one JSON object, with nothing before "
        "or after it: no introduction, no explanation, no markdown fence."
    )
    assert rendered.count(rule) == 1
    for restatement in (
        "MUST be a single, valid JSON object",
        "outside of the main JSON object",
        "The FIRST character of your response",
        "Never respond with anything other than this JSON object",
    ):
        assert restatement not in rendered
    assert "Under NO circumstances" not in rendered
    assert "non-negotiable" not in rendered
