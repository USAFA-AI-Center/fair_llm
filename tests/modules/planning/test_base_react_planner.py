"""Tests for BaseReActPlanner - the shared planner shell (task 9.6).

Covers what the base owns: the prepared-prompt cache and its invalidation
triggers, the per-turn cost drop the cache exists for, the parse preamble,
and the one documented final_answer sentinel policy.
"""

import asyncio

import pytest
from pydantic import BaseModel, Field

from fairlib.core.errors import PlannerParseError
from fairlib.core.interfaces.tools import (
    AbstractTool,
    SideEffect,
    TextResult,
    ToolOutput,
)
from fairlib.core.message import FinalAnswer, Message
from fairlib.core.prompts import PromptBuilder
from fairlib.modules.action.tools.registry import ToolRegistry
from fairlib.modules.planning.manager_planner import ManagerPlanner
from fairlib.modules.planning.multi_action_planner import MultiActionReActPlanner
from fairlib.modules.planning.react_planner import ReActPlanner
from fairlib.modules.planning.simple_react_planner import SimpleReActPlanner


class _FieldyInput(BaseModel):
    query: str = Field(description="What to look for.")
    limit: int = Field(default=3, description="How many results.")


def _make_tool(tool_name: str):
    class _Tool(AbstractTool):
        name = tool_name
        description = f"Test tool {tool_name}."
        input_schema = _FieldyInput
        output_schema = TextResult
        side_effect = SideEffect.READ_ONLY

        async def acall(self, tool_input) -> ToolOutput:
            return TextResult(result=tool_name)

    return _Tool()


def _registry(n: int = 12) -> ToolRegistry:
    registry = ToolRegistry()
    for i in range(n):
        registry.register_tool(_make_tool(f"tool_{i:02d}"))
    return registry


class _EchoLLM:
    """Returns a fixed response; records how many times it was invoked."""

    def __init__(self, content: str):
        self.content = content
        self.calls = 0

    async def ainvoke(self, messages):
        self.calls += 1
        return Message(role="assistant", content=self.content)


HISTORY = [Message(role="user", content="hello")]


# The prepared-prompt cache and its invalidation triggers.


def test_ten_step_run_prepares_the_builder_once(monkeypatch):
    """The acceptance criterion's cost bar: across a 10-step run with 10+
    tools, the builder is cloned and the catalog schema-rendered once, not
    per step - the dominant non-LLM planning cost stops scaling with steps."""
    import fairlib.core.prompts.items as items_mod

    clone_calls = {"n": 0}
    original_clone = PromptBuilder.clone

    def counting_clone(self):
        clone_calls["n"] += 1
        return original_clone(self)

    monkeypatch.setattr(PromptBuilder, "clone", counting_clone)

    schema_renders = {"n": 0}
    original_render = items_mod.render_schema_fields

    def counting_render(schema):
        schema_renders["n"] += 1
        return original_render(schema)

    monkeypatch.setattr(items_mod, "render_schema_fields", counting_render)

    planner = ReActPlanner(llm=None, tool_registry=_registry(12))
    for _ in range(10):
        planner._prepare_and_build_messages(HISTORY, "go")

    assert clone_calls["n"] == 1, "builder must be prepared once, not per step"
    assert schema_renders["n"] <= 12, (
        "each tool's schema renders at most once across the run"
    )


def test_cache_invalidates_on_registry_mutation():
    registry = _registry(2)
    planner = ReActPlanner(llm=None, tool_registry=registry)
    before = planner._prepare_and_build_messages(HISTORY, "go")[0].content
    assert "tool_99" not in before

    registry.register_tool(_make_tool("tool_99"))
    after = planner._prepare_and_build_messages(HISTORY, "go")[0].content
    assert "tool_99" in after, "a newly registered tool must appear in the prompt"


def test_cache_invalidates_on_tool_registry_assignment():
    """Swapping the registry object invalidates even when the fingerprint
    cannot see the change: same tool NAME, different description."""
    planner = ReActPlanner(llm=None, tool_registry=_registry(2))
    planner._prepare_and_build_messages(HISTORY, "go")

    class _Replacement(AbstractTool):
        name = "tool_00"
        description = "A replacement description the fingerprint cannot see."
        input_schema = _FieldyInput
        output_schema = TextResult
        side_effect = SideEffect.READ_ONLY

        async def acall(self, tool_input) -> ToolOutput:
            return TextResult(result="replaced")

    replacement = ToolRegistry()
    replacement.register_tool(_Replacement())
    replacement.register_tool(_make_tool("tool_01"))
    planner.tool_registry = replacement
    prompt = planner._prepare_and_build_messages(HISTORY, "go")[0].content
    assert "A replacement description the fingerprint cannot see." in prompt


def test_cache_invalidates_on_prompt_builder_assignment():
    from fairlib.core.prompts import RoleDefinition

    planner = ReActPlanner(llm=None, tool_registry=_registry(2))
    planner._prepare_and_build_messages(HISTORY, "go")

    replacement = PromptBuilder()
    replacement.role_definition = RoleDefinition("A very different role.")
    planner.prompt_builder = replacement
    prompt = planner._prepare_and_build_messages(HISTORY, "go")[0].content
    assert "A very different role." in prompt
    # The mandatory rules survive the swap - the parser contract cannot be
    # customized away.
    assert "RESPONSE FORMAT (MANDATORY JSON)" in prompt


def test_manager_cache_invalidates_when_a_worker_is_replaced():
    """Same name, new worker object: the identity-aware fingerprint must
    rebuild the prompt so the manager advertises the NEW role_description
    (pre-base code re-rendered the roster every plan call)."""

    class _Worker:
        def __init__(self, role_description):
            self.role_description = role_description

    planner = ManagerPlanner(
        llm=None, workers={"Researcher": _Worker("Finds and cites sources.")}
    )
    before = planner._prepare_and_build_messages(HISTORY, "go")[0].content
    assert "Finds and cites sources." in before

    planner.workers["Researcher"] = _Worker("Crunches numbers offline.")
    after = planner._prepare_and_build_messages(HISTORY, "go")[0].content
    assert "Crunches numbers offline." in after


def test_manager_cache_invalidates_when_a_worker_joins():
    class _Worker:
        def __init__(self, role_description):
            self.role_description = role_description

    workers = {"Researcher": _Worker("Finds things.")}
    planner = ManagerPlanner(llm=None, workers=workers)
    before = planner._prepare_and_build_messages(HISTORY, "go")[0].content
    assert "Cartographer" not in before

    workers["Cartographer"] = _Worker("Draws maps.")
    after = planner._prepare_and_build_messages(HISTORY, "go")[0].content
    assert "Cartographer" in after, (
        "a newly added worker must appear in the prompt"
    )


def test_prepared_builder_is_not_mutated_by_repeat_builds():
    """The cached builder is read-only across builds: repeated plans must not
    re-prepend mandatory rules or grow the catalog."""
    planner = ReActPlanner(llm=None, tool_registry=_registry(2))
    first = planner._prepare_and_build_messages(HISTORY, "go")[0].content
    for _ in range(5):
        again = planner._prepare_and_build_messages(HISTORY, "go")[0].content
    assert first.count("RESPONSE FORMAT (MANDATORY JSON)") == 1
    assert again.count("RESPONSE FORMAT (MANDATORY JSON)") == 1
    assert again.count("- tool_00:") == 1


# The parse preamble the base owns.


@pytest.mark.parametrize(
    "make_planner",
    [
        lambda: ReActPlanner(llm=_EchoLLM(None), tool_registry=_registry(1)),
        lambda: SimpleReActPlanner(llm=_EchoLLM(None), tool_registry=_registry(1)),
        lambda: MultiActionReActPlanner(
            llm=_EchoLLM(None), tool_registry=_registry(1), max_actions_per_turn=4
        ),
    ],
)
def test_non_string_completion_raises_typed_error_for_every_planner(make_planner):
    planner = make_planner()
    planner.llm.content = None
    with pytest.raises(PlannerParseError):
        asyncio.run(planner.aplan(HISTORY, "go"))


# The final_answer sentinel policy.


def test_final_answer_sentinel_is_case_insensitive_everywhere():
    """One documented policy (task 9.6): a model emitting 'Final_Answer'
    finishes cleanly on every planner instead of dispatching a ghost tool."""
    react = ReActPlanner(llm=None, tool_registry=_registry(1))
    step = react._parse_response(
        '{"thought": "done", "action": {"tool_name": "Final_Answer", "tool_input": "42"}}'
    )
    assert isinstance(step, FinalAnswer) and step.text == "42"

    simple = SimpleReActPlanner(llm=None, tool_registry=_registry(1))
    step = simple._parse_response(
        "Thought: done\nAction:\ntool_name: FINAL_ANSWER\ntool_input: 42"
    )
    assert isinstance(step, FinalAnswer)

    multi = MultiActionReActPlanner(
        llm=None, tool_registry=_registry(1), max_actions_per_turn=4
    )
    step = multi._parse_response(
        '{"thought": "done", "actions": [{"tool_name": "Final_answer", "tool_input": "42"}]}'
    )
    assert isinstance(step, FinalAnswer)

    class _Worker:
        role_description = "w"

    manager = ManagerPlanner(llm=None, workers={"W": _Worker()})
    step = manager._parse_json_response(
        'Thought: done\n{"tool_name": "FINAL_answer", "tool_input": "42"}'
    )
    assert isinstance(step, FinalAnswer)


# Independent-review regressions (PR #114 stage 5).


def test_cache_invalidates_on_same_name_replacement_after_gc():
    """MCP re-discovery drops the old tool BEFORE constructing its
    replacement, so CPython can hand the new object the freed address - an
    id()-based fingerprint compared equal there. The cache must hold the
    snapshot objects and compare by identity."""
    registry = _registry(2)
    planner = ReActPlanner(llm=None, tool_registry=registry)
    planner._prepare_and_build_messages(HISTORY, "go")

    class _Replacement(AbstractTool):
        name = "tool_00"
        description = "Replacement registered after the original was freed."
        input_schema = _FieldyInput
        output_schema = TextResult
        side_effect = SideEffect.READ_ONLY

        async def acall(self, tool_input) -> ToolOutput:
            return TextResult(result="replaced")

    # Mirror MCPToolRegistry re-discovery ordering: remove first, then build
    # the replacement.
    del registry._tools["tool_00"]
    registry.register_tool(_Replacement())
    prompt = planner._prepare_and_build_messages(HISTORY, "go")[0].content
    assert "Replacement registered after the original was freed." in prompt


def test_tool_calling_planners_reject_missing_registry():
    """The registry is required wherever the planner exists to call tools,
    enforced by the base setter at construction AND on later re-assignment
    (a tool-less prompt is a silent failure mode, not a configuration)."""
    from fairlib.core.errors import ConfigurationError

    with pytest.raises(ConfigurationError):
        ReActPlanner(llm=None, tool_registry=None)
    with pytest.raises(ConfigurationError):
        SimpleReActPlanner(llm=None, tool_registry=None)
    with pytest.raises(ConfigurationError):
        MultiActionReActPlanner(
            llm=None, tool_registry=None, max_actions_per_turn=4
        )

    planner = ReActPlanner(llm=None, tool_registry=_registry(1))
    with pytest.raises(ConfigurationError):
        planner.tool_registry = None


def test_invalidate_prompt_cache_picks_up_in_place_mutation():
    """The supported escape hatch for in-place edits: mutation alone is
    served stale (documented), invalidate_prompt_cache forces the rebuild."""
    from fairlib.core.prompts import RoleDefinition

    planner = ReActPlanner(llm=None, tool_registry=_registry(1))
    planner._prepare_and_build_messages(HISTORY, "go")

    planner.prompt_builder.role_definition = RoleDefinition("Hot-swapped role.")
    stale = planner._prepare_and_build_messages(HISTORY, "go")[0].content
    assert "Hot-swapped role." not in stale

    planner.invalidate_prompt_cache()
    fresh = planner._prepare_and_build_messages(HISTORY, "go")[0].content
    assert "Hot-swapped role." in fresh


@pytest.mark.parametrize(
    "degenerate",
    [
        '["step one"]',
        '"done"',
        'null',
        '{"thought": "done", "action": "final_answer"}',
    ],
)
def test_valid_json_wrong_shape_raises_typed_error(degenerate):
    """Valid JSON that is not the contract shape must raise
    PlannerParseError, never an untyped AttributeError that escapes the
    agent's retry path."""
    planner = ReActPlanner(llm=None, tool_registry=_registry(1))
    with pytest.raises(PlannerParseError):
        planner._parse_response(degenerate)


def test_direct_parser_call_with_none_raises_typed_error():
    """The base preamble guards the plan path; a direct parser call with a
    non-string must still fail TYPED at the parser boundary."""
    planners = [
        ReActPlanner(llm=None, tool_registry=_registry(1)),
        SimpleReActPlanner(llm=None, tool_registry=_registry(1)),
        MultiActionReActPlanner(
            llm=None, tool_registry=_registry(1), max_actions_per_turn=4
        ),
        ManagerPlanner(llm=None, workers={}),
    ]
    for planner in planners:
        with pytest.raises(PlannerParseError):
            planner._parse_response(None)
