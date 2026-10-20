# <NOT_REVIEWED>
"""Every shipped planner's prepared prompt advertises the final_answer sentinel.

The invariant (documented on BaseTextPlanner._final_answer_instruction): a
prompt that never mentions final_answer produces a model that never emits it,
and the agent loop runs to max_steps instead of terminating. A planner may
advertise the sentinel as a catalog line (the base default) or inline in its
mandatory instructions - but it must advertise it somewhere,
and this test pins that for every planner fairlib ships.
"""

import re

import pytest

from fairlib.core.interfaces.tools import (
    AbstractTool,
    SideEffect,
    StringInput,
    TextResult,
    ToolOutput,
)
from fairlib.core.message import FINAL_ANSWER_TOOL
from fairlib.modules.action.tools.registry import ToolRegistry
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


# The call shape of the final_answer sentinel, stated once, in its catalog
# entry, generated from FinalAnswerInput like every other entry: the text
# field and the Example call {"text": "[text]"}.
_FIELD_LINE = "    text (string, required): The complete answer for the user."
_EXAMPLE_LINE = '    Example call: {"text": "[text]"}'


def _planners():
    return [
        SimpleReActPlanner(llm=None, tool_registry=_registry()),
        ReActPlanner(llm=None, tool_registry=_registry()),
        MultiActionReActPlanner(
            llm=None, tool_registry=_registry(), max_actions_per_turn=4
        ),
    ]


_PLANNER_IDS = ["simple_react", "react", "multi_action"]


def _response_format(planner) -> str:
    (instruction,) = [
        item
        for item in planner._mandatory_instructions()
        if item.name == "response_format"
    ]
    return instruction.render()


@pytest.mark.parametrize("planner", _planners(), ids=_PLANNER_IDS)
def test_final_answer_catalog_entry_shows_the_text_field_and_its_example_call(
    planner,
) -> None:
    lines = _system_prompt(planner).splitlines()
    (index,) = [i for i, line in enumerate(lines) if line.startswith("- final_answer:")]
    assert lines[index + 1] == _FIELD_LINE
    assert lines[index + 2] == _EXAMPLE_LINE


@pytest.mark.parametrize("planner", _planners(), ids=_PLANNER_IDS)
def test_final_answer_shape_renders_through_the_tool_catalog(planner) -> None:
    from fairlib.core.prompts import render_schema_hint
    from fairlib.core.tool_input_schema import FinalAnswerInput

    entry = planner._final_answer_instruction()
    assert entry is not None
    head, _, body = entry.render().partition("\n")
    assert head == f"- {FINAL_ANSWER_TOOL}: {entry.description}"
    assert body == render_schema_hint(FinalAnswerInput)
    assert "\n" not in entry.description


@pytest.mark.parametrize("planner", _planners(), ids=_PLANNER_IDS)
def test_format_instruction_leaves_the_final_answer_shape_to_the_catalog(
    planner,
) -> None:
    text = " ".join(_response_format(planner).split())
    assert "plain text" not in text
    assert '{"text"' not in text
    assert "complete answer as a string" not in text
    assert "whose tool_input is the complete answer." not in text


def test_every_system_prompt_states_the_final_answer_shape_once() -> None:
    for planner in _planners():
        system_prompt = _system_prompt(planner)
        assert system_prompt.count(_EXAMPLE_LINE) == 1, type(planner).__name__
        assert system_prompt.count(_FIELD_LINE) == 1, type(planner).__name__
        assert "plain text" not in system_prompt, type(planner).__name__


def _shipped_tool_names() -> set[str]:
    import importlib
    from pathlib import Path

    import fairlib
    from fairlib.core.interfaces.tools import AbstractTool

    # Import every fairlib module under the tools packages, namespace
    # packages included, so each shipped tool class is defined.
    root = Path(fairlib.__file__).parent
    for path in sorted((root / "modules" / "action" / "tools").rglob("*.py")):
        module = ".".join(("fairlib",) + path.relative_to(root).with_suffix("").parts)
        try:
            importlib.import_module(module)
        except ImportError:
            continue
    names: set[str] = set()
    pending = list(AbstractTool.__subclasses__())
    while pending:
        cls = pending.pop()
        pending.extend(cls.__subclasses__())
        name = cls.__dict__.get("name")
        if cls.__module__.startswith("fairlib.") and isinstance(name, str) and name:
            names.add(name)
    return names


@pytest.mark.parametrize("planner", _planners(), ids=_PLANNER_IDS)
def test_format_instructions_name_no_shipped_tool(planner) -> None:
    shipped = _shipped_tool_names()
    assert shipped, "the shipped tool scan found nothing"
    text = "\n".join(item.render() for item in planner._mandatory_instructions())
    entry = planner._final_answer_instruction()
    assert entry is not None
    text += "\n" + entry.render()
    named = sorted(
        name for name in shipped if re.search(rf"\b{re.escape(name)}\b", text)
    )
    assert named == []
