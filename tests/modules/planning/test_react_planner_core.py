# <NOT_REVIEWED>
"""Tests for ReActPlanner's core, shared by every configuration.

Covers the prepared-prompt cache and its invalidation triggers, the per-turn
cost drop the cache exists for, the parse preamble, the default empty registry,
the generation options a call forwards, and the action boundary stop.
"""

import asyncio
from types import SimpleNamespace

import pytest

from fairlib.core.errors import ConfigurationError, PlannerParseError
from fairlib.core.interfaces.tools import AbstractTool
from fairlib.core.message import Message
from fairlib.core.prompts import PromptBuilder
from fairlib.core.prompts.items import ToolInstruction
from fairlib.core.types import ReplyFormat, SideEffect, TextResult, ToolOutput
from fairlib.modules.action.tools.registry import ToolRegistry
from fairlib.modules.planning.react_planner import ReActPlanner
from tests.modules.planning.scripted_model import (
    HISTORY,
    _FieldyInput,
    _make_tool,
    _registry,
)


def _key_value(llm, registry) -> ReActPlanner:
    """A key-value ReActPlanner."""
    return ReActPlanner(llm, registry, reply_format=ReplyFormat.KEY_VALUE)


class _EchoLLM:
    """Returns a fixed response; records how many times it was invoked."""

    def __init__(self, content: str):
        self.content = content
        self.calls = 0

    async def ainvoke(self, messages, **kwargs):
        self.calls += 1
        return Message.assistant(self.content)

    def describe_config(self):
        from fairlib.core.types import ModelDescription

        return ModelDescription(
            adapter="Mock", model_name="m", provider="mal", adapter_kwargs={}
        )

    # The options the model declares; stop among them, so the planner's own
    # call carries the action boundary.
    declared = frozenset({"max_tokens", "seed", "stop"})
    # The provider's stop-count limit; None is no limit.
    max_stop = None

    def get_model_capabilities(self):
        from fairlib.core.types import ModelCapabilities

        return ModelCapabilities(
            streaming=False,
            tool_calling=False,
            vision=False,
            max_context_window=None,
            generation_options=self.declared,
            tool_results=False,
            max_stop_sequences=self.max_stop,
            guaranteed_concurrent_calls=None,
        )


BOUNDARY = "\n<observation"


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
    original_render = items_mod.render_schema_hint

    def counting_render(schema, **kwargs):
        schema_renders["n"] += 1
        return original_render(schema, **kwargs)

    monkeypatch.setattr(items_mod, "render_schema_hint", counting_render)

    planner = ReActPlanner(llm=None, tool_registry=_registry(12))
    for _ in range(10):
        planner._prepare_and_build_messages(HISTORY, "go")

    assert clone_calls["n"] == 1, "builder must be prepared once, not per step"
    # Twelve tools and the final_answer entry, each rendered once.
    assert 1 <= schema_renders["n"] <= 13, (
        "each catalog entry's schema renders at most once across the run"
    )


def test_cache_invalidates_on_registry_mutation():
    registry = _registry(2)
    planner = ReActPlanner(llm=None, tool_registry=registry)
    before = planner._prepare_and_build_messages(HISTORY, "go")[0].text
    assert "tool_99" not in before

    registry.register_tool(_make_tool("tool_99"))
    after = planner._prepare_and_build_messages(HISTORY, "go")[0].text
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
    prompt = planner._prepare_and_build_messages(HISTORY, "go")[0].text
    assert "A replacement description the fingerprint cannot see." in prompt


def test_cache_invalidates_on_prompt_builder_assignment():
    from fairlib.core.prompts import RoleDefinition

    planner = ReActPlanner(llm=None, tool_registry=_registry(2))
    planner._prepare_and_build_messages(HISTORY, "go")

    replacement = PromptBuilder()
    replacement.role_definition = RoleDefinition("A very different role.")
    planner.prompt_builder = replacement
    prompt = planner._prepare_and_build_messages(HISTORY, "go")[0].text
    assert "A very different role." in prompt
    # The mandatory rules survive the swap - the parser contract cannot be
    # customized away.
    assert "Your entire response is exactly one JSON object" in prompt


def test_prepared_builder_is_not_mutated_by_repeat_builds():
    """The cached builder is read-only across builds: repeated plans must not
    re-prepend mandatory rules or grow the catalog."""
    planner = ReActPlanner(llm=None, tool_registry=_registry(2))
    first = planner._prepare_and_build_messages(HISTORY, "go")[0].text
    for _ in range(5):
        again = planner._prepare_and_build_messages(HISTORY, "go")[0].text
    assert first.count("Your entire response is exactly one JSON object") == 1
    assert again.count("Your entire response is exactly one JSON object") == 1
    assert again.count("- tool_00:") == 1


# The parse preamble every call runs.


def test_a_non_string_completion_raises_typed_error():
    class _NonText(_EchoLLM):
        async def ainvoke(self, messages, **kwargs):
            return SimpleNamespace(text=None, usage=None)

    planner = ReActPlanner(llm=_NonText("unused"), tool_registry=_registry(1))
    with pytest.raises(PlannerParseError):
        asyncio.run(planner.aplan(HISTORY, "go"))


# Independent-review regressions.


def test_prepared_builder_rejects_hand_written_tool_instructions():
    registry = _registry(1)
    planner = ReActPlanner(llm=None, tool_registry=registry)
    planner.prompt_builder.tool_instructions.append(
        ToolInstruction("fake", "hand-written catalog entry")
    )
    with pytest.raises(ConfigurationError, match="Hand-written tool_instructions"):
        planner._prepared_builder()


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
    prompt = planner._prepare_and_build_messages(HISTORY, "go")[0].text
    assert "Replacement registered after the original was freed." in prompt


def _catalog_names(planner: ReActPlanner) -> list:
    """The tool names the planner's rendered catalog lists, in order."""
    prompt = planner._prepare_and_build_messages(HISTORY, "go")[0].text
    catalog = prompt.split("# --- Available Tools ---", 1)[1].split("# ---", 1)[0]
    return [
        line[2:].split(":", 1)[0] for line in catalog.splitlines() if line[:2] == "- "
    ]


def test_a_planner_built_without_a_registry_offers_only_final_answer():
    """No registry means no tools: an empty registry and a catalog of final_answer."""
    planner = ReActPlanner(None)
    assert isinstance(planner.tool_registry, ToolRegistry)
    assert planner.tool_registry.get_all_tools() == {}
    assert _catalog_names(planner) == ["final_answer"]


def test_a_registry_built_for_none_takes_tools_registered_later():
    """The registry a None gives is the planner's own, so later tools reach the catalog."""
    planner = ReActPlanner(None)
    planner.tool_registry.register_tool(_make_tool("tool_00"))
    assert _catalog_names(planner) == ["tool_00", "final_answer"]


def test_assigning_none_gives_a_fresh_empty_registry():
    """The setter follows the constructor's rule: None is an empty registry."""
    registry = _registry(1)
    planner = ReActPlanner(None, registry)
    assert _catalog_names(planner) == ["tool_00", "final_answer"]
    planner.tool_registry = None
    assert planner.tool_registry is not registry
    assert planner.tool_registry.get_all_tools() == {}
    assert _catalog_names(planner) == ["final_answer"]


def test_invalidate_prompt_cache_picks_up_in_place_mutation():
    """The supported escape hatch for in-place edits: mutation alone is
    served stale (documented), invalidate_prompt_cache forces the rebuild."""
    from fairlib.core.prompts import RoleDefinition

    planner = ReActPlanner(llm=None, tool_registry=_registry(1))
    planner._prepare_and_build_messages(HISTORY, "go")

    planner.prompt_builder.role_definition = RoleDefinition("Hot-swapped role.")
    stale = planner._prepare_and_build_messages(HISTORY, "go")[0].text
    assert "Hot-swapped role." not in stale

    planner.invalidate_prompt_cache()
    fresh = planner._prepare_and_build_messages(HISTORY, "go")[0].text
    assert "Hot-swapped role." in fresh


@pytest.mark.parametrize(
    "degenerate",
    [
        '["step one"]',
        '"done"',
        "null",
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
    """The plan preamble guards the plan path; a direct parser call with a
    non-string must still fail TYPED at the parser boundary."""
    planners = [
        ReActPlanner(llm=None, tool_registry=_registry(1)),
        _key_value(None, _registry(1)),
    ]
    for planner in planners:
        with pytest.raises(PlannerParseError):
            planner._parse_response(None)


# Generation options and the usage a parse failure carries.


class _RecordingLLM(_EchoLLM):
    """Records the kwargs of every ainvoke call."""

    def __init__(self, content: str, usage=None):
        super().__init__(content)
        self.kwargs_seen = []
        self.usage = usage

    async def ainvoke(self, messages, **kwargs):
        self.calls += 1
        self.kwargs_seen.append(dict(kwargs))
        return Message.assistant(self.content, usage=self.usage)


def test_generation_options_are_forwarded_to_the_model_call():
    llm = _RecordingLLM(
        'Thought: t\nAction:\ntool_name: final_answer\ntool_input: {"text": "done"}'
    )
    planner = _key_value(llm, _registry(1))
    asyncio.run(
        planner.aplan(HISTORY, "q", generation_options={"max_tokens": 32, "seed": 3})
    )
    assert llm.kwargs_seen == [{"max_tokens": 32, "seed": 3, "stop": [BOUNDARY]}]


def test_no_generation_options_means_a_bare_model_call():
    llm = _RecordingLLM(
        'Thought: t\nAction:\ntool_name: final_answer\ntool_input: {"text": "d"}'
    )
    planner = _key_value(llm, _registry(1))
    asyncio.run(planner.aplan(HISTORY, "q"))
    # Only the planner's own action boundary: the model declares stop.
    assert llm.kwargs_seen == [{"stop": [BOUNDARY]}]


def test_a_parse_failure_carries_the_usage_of_the_call():
    from fairlib.core.message import DoneReason, Usage

    usage = Usage(prompt_tokens=9, completion_tokens=4, done_reason=DoneReason.LENGTH)
    llm = _RecordingLLM("Thought: I was cut", usage=usage)
    planner = _key_value(llm, _registry(1))
    with pytest.raises(PlannerParseError) as info:
        asyncio.run(planner.aplan(HISTORY, "q"))
    assert info.value.usage == usage
    assert info.value.raw_output == "Thought: I was cut"


def test_the_planner_refuses_transport_options_before_the_model_call():
    llm = _RecordingLLM(
        'Thought: t\nAction:\ntool_name: final_answer\ntool_input: {"text": "d"}'
    )
    planner = _key_value(llm, _registry(1))
    with pytest.raises(ConfigurationError, match="refused: 'extra_body'"):
        asyncio.run(
            planner.aplan(HISTORY, "q", generation_options={"extra_body": {"a": 1}})
        )
    assert llm.calls == 0


class TestActionBoundaryStop:
    """The planner's own call stops at the observation label when the model declares stop."""

    _FINAL = 'Thought: t\nAction:\ntool_name: final_answer\ntool_input: {"text": "d"}'

    def test_a_model_that_does_not_declare_stop_gets_none(self):
        llm = _RecordingLLM(self._FINAL)
        llm.declared = frozenset({"max_tokens"})
        asyncio.run(_key_value(llm, _registry(1)).aplan(HISTORY, "q"))
        assert llm.kwargs_seen == [{}]

    def test_a_caller_stop_is_kept_and_the_boundary_appended(self):
        llm = _RecordingLLM(self._FINAL)
        planner = _key_value(llm, _registry(1))
        asyncio.run(planner.aplan(HISTORY, "q", generation_options={"stop": "END"}))
        assert llm.kwargs_seen == [{"stop": ["END", BOUNDARY]}]

    def test_the_boundary_is_not_doubled(self):
        llm = _RecordingLLM(self._FINAL)
        planner = _key_value(llm, _registry(1))
        asyncio.run(
            planner.aplan(HISTORY, "q", generation_options={"stop": [BOUNDARY]})
        )
        assert llm.kwargs_seen == [{"stop": [BOUNDARY]}]

    def test_the_boundary_fits_a_limit_with_room(self):
        llm = _RecordingLLM(self._FINAL)
        llm.max_stop = 4
        planner = _key_value(llm, _registry(1))
        asyncio.run(
            planner.aplan(HISTORY, "q", generation_options={"stop": ["A", "B", "C"]})
        )
        assert llm.kwargs_seen == [{"stop": ["A", "B", "C", BOUNDARY]}]

    @pytest.mark.parametrize(
        "stop", [["A", "B", "C", "D"], ["A", "B", "C", "D", "E"]], ids=["4", "5"]
    )
    def test_a_boundary_past_the_limit_is_refused_before_the_model_call(self, stop):
        llm = _RecordingLLM(self._FINAL)
        llm.max_stop = 4
        planner = _key_value(llm, _registry(1))
        with pytest.raises(ConfigurationError) as info:
            asyncio.run(planner.aplan(HISTORY, "q", generation_options={"stop": stop}))
        text = str(info.value)
        assert "at most 4 stop sequences" in text
        assert f"the run's and the call's stops hold {len(stop)}" in text
        assert "action boundary" in text
        assert llm.calls == 0

    def test_a_run_stop_past_the_limit_is_refused_before_the_model_call(self):
        from fairlib.core.generation_options import generation_options_scope

        llm = _RecordingLLM(self._FINAL)
        llm.max_stop = 1
        planner = _key_value(llm, _registry(1))
        with generation_options_scope({"stop": "END"}):
            with pytest.raises(ConfigurationError, match="at most 1 stop sequence"):
                asyncio.run(planner.aplan(HISTORY, "q"))
        assert llm.calls == 0

    def test_a_limit_of_one_still_carries_the_boundary_alone(self):
        llm = _RecordingLLM(self._FINAL)
        llm.max_stop = 1
        asyncio.run(_key_value(llm, _registry(1)).aplan(HISTORY, "q"))
        assert llm.kwargs_seen == [{"stop": [BOUNDARY]}]

    def test_the_run_s_stop_is_the_effective_stop_and_is_not_changed(self):
        from fairlib.core.generation_options import (
            current_generation_options,
            generation_options_scope,
        )

        llm = _RecordingLLM(self._FINAL)
        planner = _key_value(llm, _registry(1))
        with generation_options_scope({"stop": ["END"]}):
            asyncio.run(planner.aplan(HISTORY, "q"))
            assert dict(current_generation_options()) == {"stop": ["END"]}
        assert llm.kwargs_seen == [{"stop": ["END", BOUNDARY]}]

    def test_a_tool_input_cut_at_the_boundary_ends_in_the_typed_parse_failure(self):
        """The cut reply fails to parse on every retry; nothing is dispatched."""
        from fairlib.modules.action.executor import ToolExecutor
        from fairlib.modules.agent.simple_agent import SimpleAgent
        from fairlib.modules.memory.base import WorkingMemory
        from tests.modules.planning.scripted_model import ReplyModel

        class _Recording(ReplyModel):
            def __init__(self, text):
                super().__init__(text)
                self.kwargs_seen = []

            async def ainvoke(self, messages, **kwargs):
                self.kwargs_seen.append(self._checked_call_options(kwargs))
                return self.invoke(messages)

        # What the model sends once the stop cut its reply at a tool input line
        # that began with the observation label: an Action with no tool_input.
        llm = _Recording("Thought: t\nAction:\ntool_name: tool_0\n")
        registry = _registry(1)
        agent = SimpleAgent(
            llm=llm,
            planner=_key_value(llm, registry),
            tool_executor=ToolExecutor(registry),
            memory=WorkingMemory(),
        )
        with pytest.raises(PlannerParseError):
            asyncio.run(agent.arun("go"))
        assert all(kwargs["stop"][-1] == BOUNDARY for kwargs in llm.kwargs_seen)
        assert len(llm.kwargs_seen) >= 2


def test_the_boundary_limit_counts_the_run_s_and_the_call_s_stops_together():
    from fairlib.core.generation_options import generation_options_scope

    llm = _RecordingLLM(TestActionBoundaryStop._FINAL)
    llm.max_stop = 2
    planner = _key_value(llm, _registry(1))
    with generation_options_scope({"stop": ["RUN"]}):
        with pytest.raises(ConfigurationError) as info:
            asyncio.run(
                planner.aplan(HISTORY, "q", generation_options={"stop": ["CALL"]})
            )
    assert "at most 2 stop sequences" in str(info.value)
    assert llm.calls == 0


def test_the_boundary_rides_the_run_s_and_the_call_s_stops_in_layer_order():
    from fairlib.core.generation_options import generation_options_scope

    llm = _RecordingLLM(TestActionBoundaryStop._FINAL)
    planner = _key_value(llm, _registry(1))
    with generation_options_scope({"stop": ["RUN", "BOTH"]}):
        asyncio.run(
            planner.aplan(HISTORY, "q", generation_options={"stop": ["BOTH", "CALL"]})
        )
    assert llm.kwargs_seen == [{"stop": ["RUN", "BOTH", "CALL", BOUNDARY]}]
