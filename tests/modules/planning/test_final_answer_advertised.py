"""Every shipped planner's prepared prompt advertises the final_answer sentinel.

The invariant (documented on BaseReActPlanner._final_answer_instruction): a
prompt that never mentions final_answer produces a model that never emits it,
and the agent loop runs to max_steps instead of terminating. A planner may
advertise the sentinel as a catalog line (the base default) or inline in its
mandatory instructions (ManagerPlanner) - but it must advertise it somewhere,
and this test pins that for every planner fairlib ships.
"""

from fairlib.core.interfaces.tools import (
    AbstractTool,
    SideEffect,
    StringInput,
    TextResult,
    ToolOutput,
)
from fairlib.core.message import FINAL_ANSWER_TOOL
from fairlib.modules.action.tools.registry import ToolRegistry
from fairlib.modules.planning.manager_planner import ManagerPlanner
from fairlib.modules.planning.multi_action_planner import MultiActionReActPlanner
from fairlib.modules.planning.react_planner import ReActPlanner
from fairlib.modules.planning.simple_react_planner import SimpleReActPlanner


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


def _registry() -> ToolRegistry:
    registry = ToolRegistry()
    registry.register_tool(_EchoTool())
    return registry


def _system_prompt(planner) -> str:
    messages = planner._prepare_and_build_messages([], "test input")
    return "\n".join(m.content for m in messages if m.role == "system")


def test_react_planner_advertises_final_answer():
    planner = ReActPlanner(llm=None, tool_registry=_registry())
    assert FINAL_ANSWER_TOOL in _system_prompt(planner)


def test_simple_react_planner_advertises_final_answer():
    planner = SimpleReActPlanner(llm=None, tool_registry=_registry())
    assert FINAL_ANSWER_TOOL in _system_prompt(planner)


def test_multi_action_planner_advertises_final_answer():
    planner = MultiActionReActPlanner(
        llm=None, tool_registry=_registry(), max_actions_per_turn=4
    )
    assert FINAL_ANSWER_TOOL in _system_prompt(planner)


def test_manager_planner_advertises_final_answer_inline():
    # ManagerPlanner declines the catalog line (_final_answer_instruction
    # returns None); the sentinel must still reach the model through the
    # inline mandatory instructions.
    planner = ManagerPlanner(llm=None, workers={"Researcher": _Worker()})
    assert planner._final_answer_instruction() is None
    assert FINAL_ANSWER_TOOL in _system_prompt(planner)
