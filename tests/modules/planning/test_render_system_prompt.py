"""render_system_prompt: the one-call transparency view of the full prompt.

The prompt files hold only editable content; this method shows everything
the model actually receives - file content, merged mandatory instructions,
and the rendered catalog - so a reader never has to reassemble the prompt
from code and data by hand.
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


def test_render_contains_file_content_mandatory_rules_and_catalog():
    registry = ToolRegistry()
    registry.register_tool(_EchoTool())
    planner = ReActPlanner(llm=None, tool_registry=registry)

    rendered = planner.render_system_prompt()

    assert "precise, reasoning agent" in rendered          # prompt-file content
    assert "RESPONSE FORMAT (MANDATORY JSON)" in rendered  # code-side contract
    assert "echo_tool" in rendered                         # rendered catalog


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
