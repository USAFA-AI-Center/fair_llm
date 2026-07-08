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
from fairlib.modules.planning.manager_planner import ManagerPlanner
from fairlib.modules.planning.react_planner import ReActPlanner
from fairlib.modules.action.tools.registry import ToolRegistry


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

    assert "An app-supplied test role." in rendered        # app content
    assert "RESPONSE FORMAT (MANDATORY JSON)" in rendered  # code-side contract
    assert "echo_tool" in rendered                         # rendered catalog


def test_render_of_bare_planner_is_contract_and_catalog_only():
    # fairlib ships no prompt content: a planner constructed without a
    # builder renders ONLY its mandatory rules, the catalog, and the date
    # context - no role, no examples, no workflow text.
    registry = ToolRegistry()
    registry.register_tool(_EchoTool())
    planner = ReActPlanner(llm=None, tool_registry=registry)

    rendered = planner.render_system_prompt()

    assert "RESPONSE FORMAT (MANDATORY JSON)" in rendered
    assert "echo_tool" in rendered
    assert "# --- Role and Goal ---" not in rendered
    assert "# --- Example Workflows ---" not in rendered


def test_render_matches_what_plan_sends():
    registry = ToolRegistry()
    registry.register_tool(_EchoTool())
    planner = ReActPlanner(llm=None, tool_registry=registry)

    rendered = planner.render_system_prompt()
    system_msg = planner._prepare_and_build_messages([], "hi")[0]

    # The date-context section renders a fresh timestamp per call; everything
    # before it must match exactly.
    marker = "# --- Current Date Information ---"
    assert rendered.split(marker)[0] == system_msg.content.split(marker)[0]


def test_render_covers_worker_catalog_for_manager():
    planner = ManagerPlanner(llm=None, workers={"Researcher": _Worker()})
    rendered = planner.render_system_prompt()
    assert "Researcher" in rendered
    assert "RESPONSE FORMAT (MANDATORY)" in rendered
