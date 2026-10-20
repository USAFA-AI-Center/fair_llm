# <NOT_REVIEWED>
"""Byte-exact prompt snapshots for the four text planners.

fairlib ships no prompt content, so what these snapshots pin IS the
framework's entire contribution to the prompt: each planner's mandatory
format instructions and the rendered tool or worker catalog (plus the
user-builder merge path). These tests pin the full message list each
planner builds for a fixed registry, history, and input against checked-in
snapshot files.

Regenerating a snapshot is a DELIBERATE act: run with the environment
variable PLANNER_SNAPSHOT_WRITE=1 and commit the diff with an explanation.
A failing test prints a unified diff of what changed.
"""

import difflib
import os
from pathlib import Path

import pytest
from pydantic import BaseModel, Field

from fairlib.core.interfaces.tools import (
    AbstractTool,
    SideEffect,
    StringInput,
    TextResult,
    ToolOutput,
)
from fairlib.core.message import OBSERVATION_MARKER_KEY, Message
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
    side_effect = SideEffect.MUTATING

    async def acall(self, tool_input: StringInput) -> ToolOutput:
        return TextResult(result=tool_input.input)


def _registry() -> ToolRegistry:
    registry = ToolRegistry()
    registry.register_tool(_PairTool())
    registry.register_tool(_EchoTool())
    return registry


def _history() -> list:
    return [
        Message(role="user", content="What is the capital of France?"),
        Message(role="assistant", content="Thought: I should look this up."),
        Message(
            role="user",
            content="Observation: [echo_tool] Paris",
            metadata={OBSERVATION_MARKER_KEY: True},
        ),
    ]


USER_INPUT = "Now compare it with the capital of Spain."


def _render(messages) -> str:
    parts = []
    for msg in messages:
        parts.append(f"=== {msg.role} ===")
        parts.append(msg.content)
    return "\n".join(parts) + "\n"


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
    # Every text planner synthesizes a continuation prompt when user_input is
    # None (the loop's continuation signal) and history is non-empty; the
    # synthesized text is part of the planner's prompt contract and is
    # pinned here.
    from fairlib.modules.planning.simple_react_planner import SimpleReActPlanner

    planner = SimpleReActPlanner(llm=None, tool_registry=_registry())
    messages = planner._prepare_and_build_messages(_history(), None)
    _check("simple_react_planner_empty_input", _render(messages))


def test_react_planner_continuation_snapshot():
    from fairlib.modules.planning.react_planner import ReActPlanner

    planner = ReActPlanner(llm=None, tool_registry=_registry())
    messages = planner._prepare_and_build_messages(_history(), None)
    _check("react_planner_continuation", _render(messages))


def test_multi_action_planner_continuation_snapshot():
    from fairlib.modules.planning.multi_action_planner import (
        MultiActionReActPlanner,
    )

    planner = MultiActionReActPlanner(
        llm=None, tool_registry=_registry(), max_actions_per_turn=16
    )
    messages = planner._prepare_and_build_messages(_history(), None)
    _check("multi_action_planner_continuation", _render(messages))


def test_multi_action_planner_prompt_snapshot():
    from fairlib.modules.planning.multi_action_planner import (
        MultiActionReActPlanner,
    )

    planner = MultiActionReActPlanner(
        llm=None, tool_registry=_registry(), max_actions_per_turn=16
    )
    messages = planner._prepare_and_build_messages(_history(), USER_INPUT)
    _check("multi_action_planner", _render(messages))


def test_simple_react_planner_continuation_snapshot():
    from fairlib.modules.planning.simple_react_planner import SimpleReActPlanner

    planner = SimpleReActPlanner(llm=None, tool_registry=_registry())
    messages = planner._prepare_and_build_messages(_history(), None)
    _check("simple_react_planner_continuation", _render(messages))


# A fixed instant, so the snapshot with the time line on is byte-stable.
_PINNED_INSTANT = "2026-09-29T00:45:10-06:00"


@pytest.mark.parametrize(
    "kind",
    ["react", "simple_react", "multi_action"],
)
def test_planner_prompt_snapshot_with_the_time_line_on(
    kind, restore_settings_singleton
):
    from fairlib.core.config import settings_overlay

    kwargs = {"max_actions_per_turn": 16} if kind == "multi_action" else {}
    with settings_overlay(
        {
            "prompts.temporal_context": True,
            "prompts.temporal_context_time": _PINNED_INSTANT,
        }
    ):
        planner = _planner(kind, **kwargs)
        messages = planner._prepare_and_build_messages(_history(), USER_INPUT)
    _check(f"{kind}_planner_temporal_on", _render(messages))


def test_multi_action_prompt_states_batching_rule_once():
    # The planner states only its per-turn ceiling; the schedule is the
    # catalog's generated rule, stated once as the first catalog line, and
    # fairlib contributes no examples - the prompt is contract and catalog.
    from fairlib.core.prompts import render_scheduling_rule
    from fairlib.modules.planning.multi_action_planner import (
        MultiActionReActPlanner,
    )

    planner = MultiActionReActPlanner(
        llm=None, tool_registry=_registry(), max_actions_per_turn=16
    )
    messages = planner._prepare_and_build_messages(_history(), USER_INPUT)
    system_prompt = messages[0].content
    rule = render_scheduling_rule(True)
    assert system_prompt.count(rule) == 1
    assert f"# --- Available Tools ---\n{rule}\n" in system_prompt
    assert "INDEPENDENT" not in system_prompt
    assert "wait for its Observation" not in system_prompt
    assert system_prompt.count("at most 16") == 1
    # Data flow is a fact, not a schedule: stated once, next to the ceiling.
    fact = "An input can use only results you have already seen in an Observation."
    assert system_prompt.count(fact) == 1
    assert f"A turn holds at most 16 actions. {fact}" in system_prompt
    # The catalog's final_answer line says it is the only action of its turn.
    assert (
        system_prompt.count(
            "Use this as the only action to provide the final answer when the task "
            "is complete."
        )
        == 1
    )
    assert "--- Example" not in system_prompt, (
        "fairlib ships no examples; any example in a bare prompt is a leak"
    )


def _planner(kind: str, **kwargs):
    if kind == "react":
        from fairlib.modules.planning.react_planner import ReActPlanner

        return ReActPlanner(llm=None, tool_registry=_registry(), **kwargs)
    if kind == "simple_react":
        from fairlib.modules.planning.simple_react_planner import SimpleReActPlanner

        return SimpleReActPlanner(llm=None, tool_registry=_registry(), **kwargs)
    from fairlib.modules.planning.multi_action_planner import (
        MultiActionReActPlanner,
    )

    return MultiActionReActPlanner(llm=None, tool_registry=_registry(), **kwargs)


def _assert_no_schedule(system_prompt: str) -> None:
    from fairlib.core.prompts import render_scheduling_rule

    assert "Effect:" not in system_prompt
    assert render_scheduling_rule(True) not in system_prompt
    assert render_scheduling_rule(False) not in system_prompt


@pytest.mark.parametrize("kind", ["react", "simple_react"])
def test_react_and_simple_react_catalogs_carry_no_effect_line(kind):
    planner = _planner(kind)
    messages = planner._prepare_and_build_messages(_history(), USER_INPUT)
    _assert_no_schedule(messages[0].content)


def test_a_multi_action_planner_with_ceiling_one_shows_no_schedule():
    planner = _planner("multi_action", max_actions_per_turn=1)
    messages = planner._prepare_and_build_messages(_history(), USER_INPUT)
    _assert_no_schedule(messages[0].content)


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


def test_continuation_nudge_triggers_on_none_not_empty_string():
    """None is the one continuation signal. A None input with
    history synthesizes the nudge; an explicit empty string does not (it
    passes through and simply appends no user message)."""
    from fairlib.modules.planning.simple_react_planner import SimpleReActPlanner

    planner = SimpleReActPlanner(llm=None, tool_registry=_registry())
    history = _history()

    resolved_none = planner._resolve_user_input(history, None)
    assert resolved_none is not None
    assert "final_answer" in resolved_none

    resolved_empty = planner._resolve_user_input(history, "")
    assert resolved_empty == ""


def _system_prompts():
    from fairlib.modules.planning.multi_action_planner import (
        MultiActionReActPlanner,
    )
    from fairlib.modules.planning.react_planner import ReActPlanner
    from fairlib.modules.planning.simple_react_planner import SimpleReActPlanner

    planners = (
        ReActPlanner(llm=None, tool_registry=_registry()),
        SimpleReActPlanner(llm=None, tool_registry=_registry()),
        MultiActionReActPlanner(
            llm=None, tool_registry=_registry(), max_actions_per_turn=16
        ),
    )
    for planner in planners:
        messages = planner._prepare_and_build_messages(_history(), USER_INPUT)
        yield type(planner).__name__, messages[0].content


def test_every_demonstrated_action_block_carries_the_tool_name_line():
    """Every tool_input line a planner prompt shows sits under a tool_name line.

    A model that imitates the demonstrated shape over the stated rule
    reproduces what the examples show; a prompt whose examples show a
    tool_input line alone teaches the parser's failure. The check reads
    the rendered prompt, so it covers the template, every example, and
    the closing instruction of each text planner.
    """
    for name, system_prompt in _system_prompts():
        lines = system_prompt.splitlines()
        for index, line in enumerate(lines):
            if not line.startswith("tool_input:"):
                continue
            assert index > 0 and lines[index - 1].startswith("tool_name:"), (
                f"{name}: a demonstrated tool_input line has no tool_name line "
                f"above it: {line!r}"
            )
        assert "after the 'tool_input:' line" not in system_prompt, (
            f"{name}: the closing instruction names tool_input alone"
        )


# The section headers the builder writes; a planner's format text adds none.
_BUILDER_HEADERS = {
    "# --- Role and Goal ---",
    "# --- Current Time ---",
    "# --- Available Tools ---",
    "# --- Available Workers ---",
    "# --- Example Workflows ---",
    "# --- Output Format ---",
}


@pytest.mark.parametrize("kind", ["react", "simple_react", "multi_action"])
def test_no_planner_header_under_the_builders(kind):
    planner = _planner(kind)
    system_prompt = planner._prepare_and_build_messages(_history(), USER_INPUT)[
        0
    ].content
    headers = [line for line in system_prompt.splitlines() if line.startswith("#")]
    assert set(headers) <= _BUILDER_HEADERS, headers
    for marker in ("RESPONSE FORMAT", "JSON RULES", "ABSOLUTE RULE", "MANDATORY"):
        assert marker not in system_prompt


@pytest.mark.parametrize("kind", ["react", "simple_react", "multi_action"])
def test_no_backtick_outside_the_fence_sentence(kind):
    # The json fence is named only as what not to write; no other text in
    # the prompt carries Markdown code formatting.
    planner = _planner(kind)
    system_prompt = planner._prepare_and_build_messages(_history(), USER_INPUT)[
        0
    ].content
    assert "`" not in system_prompt.replace("```json", "")


def _constrained_planner(kind: str):
    """A planner whose model declares response_schema and carries any schema."""
    from tests.modules.planning.scripted_model import SchemaReplyModel

    planner = _planner(
        kind,
        **({"max_actions_per_turn": 16} if kind == "multi_action" else {}),
    )
    planner.llm = SchemaReplyModel("{}")
    return planner


@pytest.mark.parametrize("kind", ["react", "simple_react", "multi_action"])
def test_planner_prompt_snapshot_on_a_constrained_call(kind):
    planner = _constrained_planner(kind)
    assert planner._call_path().constrained
    messages = planner._prepare_and_build_messages(_history(), USER_INPUT)
    _check(f"{kind}_planner_constrained", _render(messages))


@pytest.mark.parametrize("kind", ["react", "multi_action"])
def test_a_json_planner_teaches_the_same_prompt_on_both_paths(kind):
    constrained = _constrained_planner(kind)
    text = _planner(
        kind, **({"max_actions_per_turn": 16} if kind == "multi_action" else {})
    )
    assert not text._call_path().constrained
    assert _render(
        constrained._prepare_and_build_messages(_history(), USER_INPUT)
    ) == _render(text._prepare_and_build_messages(_history(), USER_INPUT))
