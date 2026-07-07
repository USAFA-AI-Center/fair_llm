"""Byte-exact prompt snapshots for the four text planners.

The shared-base extraction (task 9.6) must not change a single byte of any
planner's built prompt except the multi-action builder's deliberate pruning.
These tests pin the full message list each planner builds for a fixed
registry, history, and input against checked-in snapshot files.

Regenerating a snapshot is a DELIBERATE act: run with the environment
variable PLANNER_SNAPSHOT_WRITE=1 and commit the diff with an explanation.
A failing test prints a unified diff of what changed.
"""

import difflib
import os
import re
from pathlib import Path

from pydantic import BaseModel, Field

from fairlib.core.interfaces.tools import (
    AbstractTool,
    SideEffect,
    StringInput,
    TextResult,
    ToolOutput,
)
from fairlib.core.message import Message
from fairlib.modules.action.tools.registry import ToolRegistry

SNAPSHOT_DIR = Path(__file__).parent / "snapshots"
WRITE_MODE = os.environ.get("PLANNER_SNAPSHOT_WRITE") == "1"


class _PairInput(BaseModel):
    a: str = Field(description="First string.")
    b: str = Field(description="Second string.")


class _PairTool(AbstractTool):
    name = "pair_tool"
    description = "Joins two strings (a structured, two-field tool)."
    input_schema = _PairInput
    output_schema = TextResult
    side_effect = SideEffect.READ_ONLY

    async def acall(self, tool_input: _PairInput) -> ToolOutput:
        return TextResult(result=f"{tool_input.a}|{tool_input.b}")


class _EchoTool(AbstractTool):
    name = "echo_tool"
    description = "Echoes the input string."
    input_schema = StringInput
    output_schema = TextResult
    side_effect = SideEffect.READ_ONLY

    async def acall(self, tool_input: StringInput) -> ToolOutput:
        return TextResult(result=tool_input.input)


class _Worker:
    """Stands in for a BaseAgent; add_worker_dict reads role_description only."""

    def __init__(self, role_description: str):
        self.role_description = role_description


def _registry() -> ToolRegistry:
    registry = ToolRegistry()
    registry.register_tool(_PairTool())
    registry.register_tool(_EchoTool())
    return registry


def _history() -> list:
    return [
        Message(role="user", content="What is the capital of France?"),
        Message(role="assistant", content="Thought: I should look this up."),
        Message(role="system", content="Observation: [echo_tool] Paris"),
    ]


USER_INPUT = "Now compare it with the capital of Spain."


def _render(messages) -> str:
    parts = []
    for msg in messages:
        parts.append(f"=== {msg.role} ===")
        parts.append(msg.content)
    rendered = "\n".join(parts) + "\n"
    # Every PromptBuilder carries a DateContextMixin that renders the current
    # date and a microsecond timestamp into the system prompt; mask it so the
    # snapshot pins everything EXCEPT the intentionally time-varying section.
    return re.sub(
        r"\{'current_date':[^}]*\}", "<DATE_CONTEXT_MASKED>", rendered
    )


def _check(name: str, rendered: str) -> None:
    path = SNAPSHOT_DIR / f"{name}.txt"
    if WRITE_MODE:
        SNAPSHOT_DIR.mkdir(exist_ok=True)
        path.write_text(rendered)
        return
    assert path.exists(), (
        f"missing snapshot {path}; generate with PLANNER_SNAPSHOT_WRITE=1"
    )
    expected = path.read_text()
    if rendered != expected:
        diff = "\n".join(
            difflib.unified_diff(
                expected.splitlines(),
                rendered.splitlines(),
                fromfile=f"snapshot/{name}",
                tofile="current",
                lineterm="",
            )
        )
        raise AssertionError(f"prompt bytes changed for {name}:\n{diff}")


def test_react_planner_prompt_snapshot():
    from fairlib.modules.planning.react_planner import ReActPlanner

    planner = ReActPlanner(llm=None, tool_registry=_registry())
    messages = planner._prepare_and_build_messages(_history(), USER_INPUT)
    _check("react_planner", _render(messages))


def test_simple_react_planner_prompt_snapshot():
    from fairlib.modules.planning.simple_react_planner import SimpleReActPlanner

    planner = SimpleReActPlanner(llm=None, tool_registry=_registry())
    messages = planner._prepare_and_build_messages(_history(), USER_INPUT)
    _check("simple_react_planner", _render(messages))


def test_simple_react_planner_empty_input_snapshot():
    # SimpleReActPlanner synthesizes a continuation prompt when user_input is
    # empty and history is non-empty; the synthesized text is part of the
    # planner's prompt contract and is pinned here.
    from fairlib.modules.planning.simple_react_planner import SimpleReActPlanner

    planner = SimpleReActPlanner(llm=None, tool_registry=_registry())
    messages = planner._prepare_and_build_messages(_history(), "")
    _check("simple_react_planner_empty_input", _render(messages))


def test_multi_action_planner_prompt_snapshot():
    from fairlib.modules.planning.multi_action_planner import (
        MultiActionReActPlanner,
    )

    planner = MultiActionReActPlanner(
        llm=None, tool_registry=_registry(), max_actions_per_turn=16
    )
    messages = planner._prepare_and_build_messages(_history(), USER_INPUT)
    _check("multi_action_planner", _render(messages))


def test_multi_action_prompt_states_batching_rule_once():
    # Task 9.6 pruning invariants: the batching rule lives ONLY in the
    # mandatory format instructions, the ceiling is advertised once, and the
    # default builder carries exactly one (two-tool) example.
    from fairlib.modules.planning.multi_action_planner import (
        MultiActionReActPlanner,
    )

    planner = MultiActionReActPlanner(
        llm=None, tool_registry=_registry(), max_actions_per_turn=16
    )
    messages = planner._prepare_and_build_messages(_history(), USER_INPUT)
    system_prompt = messages[0].content
    assert (
        system_prompt.count(
            "Put SEVERAL actions in the array only when they are INDEPENDENT"
        )
        == 1
    ), "batching rule must be stated exactly once (in the mandatory rules)"
    assert system_prompt.count("Never issue more than 16") == 1
    # The builder's renderer numbers example sections; exactly one remains.
    assert "--- Example 1 ---" in system_prompt
    assert "--- Example 2 ---" not in system_prompt, (
        "the default builder keeps exactly one (two-tool) example"
    )
    assert '"tool_name": "get_weather"' in system_prompt, (
        "the retained example must be the two-tool batch demonstration"
    )


def test_manager_planner_prompt_snapshot():
    from fairlib.modules.planning.manager_planner import ManagerPlanner

    workers = {
        "Researcher": _Worker("Finds facts and figures on the web."),
        "Analyst": _Worker("Performs calculations and analysis."),
    }
    planner = ManagerPlanner(llm=None, workers=workers)
    messages = planner._prepare_and_build_messages(_history(), USER_INPUT)
    _check("manager_planner", _render(messages))


def test_user_builder_merge_snapshot():
    # The merge path for a user-supplied builder must also stay byte-stable:
    # mandatory instructions prepended, user content preserved after them.
    from fairlib.core.prompts import FormatInstruction, PromptBuilder, RoleDefinition
    from fairlib.modules.planning.react_planner import ReActPlanner

    builder = PromptBuilder()
    builder.role_definition = RoleDefinition("You are a custom test agent.")
    builder.format_instructions.append(
        FormatInstruction("# --- CUSTOM HOUSE RULE ---\nAlways answer in French.")
    )
    planner = ReActPlanner(llm=None, tool_registry=_registry(), prompt_builder=builder)
    messages = planner._prepare_and_build_messages(_history(), USER_INPUT)
    _check("react_planner_user_builder", _render(messages))
