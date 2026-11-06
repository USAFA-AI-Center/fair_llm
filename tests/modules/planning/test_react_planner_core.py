# <NOT_REVIEWED>
"""Tests for ReActPlanner's core, shared by every configuration.

Covers the prepared-prompt cache and its invalidation triggers, the per-turn
cost drop the cache exists for, the parse preamble, the default empty registry,
the generation options a call forwards, and the action boundary stop.
"""

import asyncio
from types import SimpleNamespace

import pytest

from fairlib.conformance.partners import ScriptedAdapter
from fairlib.core.chat_model import ChatModel
from fairlib.core.errors import AdapterError, ConfigurationError, PlannerParseError
from fairlib.core.interfaces.tools import AbstractTool
from fairlib.core.message import Message
from fairlib.core.prompts import PromptBuilder
from fairlib.core.prompts.items import ToolInstruction
from fairlib.core.tool_registry import ToolRegistry
from fairlib.core.types import (
    ModelDescription,
    ReplyFormat,
    SideEffect,
    TextResult,
    ToolCallContext,
    ToolOutput,
)
from fairlib.modules.planning.react_planner import ReActPlanner
from tests.fake_adapter import FakeAdapter, fake_capabilities
from tests.modules.planning.scripted_model import (
    HISTORY,
    _FieldyInput,
    _make_tool,
    _registry,
)


def _key_value(llm, registry) -> ReActPlanner:
    """A key-value ReActPlanner."""
    return ReActPlanner(llm, registry, reply_format=ReplyFormat.KEY_VALUE)


def _echo_adapter(
    content,
    *,
    declared=frozenset({"max_tokens", "seed", "stop"}),
    max_stop=None,
    usage=None,
) -> FakeAdapter:
    """Returns a fixed response and records each request. declared is the options
    the model takes, stop among them so the planner's own call carries the action
    boundary, and max_stop the provider's stop-count limit (None is no limit)."""
    return FakeAdapter(
        Message.assistant(content, usage=usage),
        capabilities=fake_capabilities(
            streaming=False,
            generation_options=declared,
            max_stop_sequences=max_stop,
        ),
        description=ModelDescription("Mock", "m", "mal", {}),
    )


def _options_seen(adapter: FakeAdapter) -> list:
    """The options of each request the model received."""
    return [dict(request.options) for request in adapter.requests]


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

    planner = ReActPlanner(
        llm=ChatModel(ScriptedAdapter([])), tool_registry=_registry(12)
    )
    for _ in range(10):
        planner._prepare_and_build_messages(HISTORY, "go")

    assert clone_calls["n"] == 1, "builder must be prepared once, not per step"
    # Twelve tools and the final_answer entry, each rendered once.
    assert 1 <= schema_renders["n"] <= 13, (
        "each catalog entry's schema renders at most once across the run"
    )


def test_cache_invalidates_on_registry_mutation():
    registry = _registry(2)
    planner = ReActPlanner(llm=ChatModel(ScriptedAdapter([])), tool_registry=registry)
    before = planner._prepare_and_build_messages(HISTORY, "go")[0].text
    assert "tool_99" not in before

    registry.register_tool(_make_tool("tool_99"))
    after = planner._prepare_and_build_messages(HISTORY, "go")[0].text
    assert "tool_99" in after, "a newly registered tool must appear in the prompt"


def test_cache_invalidates_on_tool_registry_assignment():
    """Swapping the registry object invalidates even when the fingerprint
    cannot see the change: same tool NAME, different description."""
    planner = ReActPlanner(
        llm=ChatModel(ScriptedAdapter([])), tool_registry=_registry(2)
    )
    planner._prepare_and_build_messages(HISTORY, "go")

    class _Replacement(AbstractTool):
        name = "tool_00"
        description = "A replacement description the fingerprint cannot see."
        input_schema = _FieldyInput
        output_schema = TextResult
        side_effect = SideEffect.READ_ONLY

        async def acall(self, tool_input, context: ToolCallContext) -> ToolOutput:
            return TextResult(result="replaced")

    replacement = ToolRegistry()
    replacement.register_tool(_Replacement())
    replacement.register_tool(_make_tool("tool_01"))
    planner.tool_registry = replacement
    prompt = planner._prepare_and_build_messages(HISTORY, "go")[0].text
    assert "A replacement description the fingerprint cannot see." in prompt


def test_cache_invalidates_on_prompt_builder_assignment():
    from fairlib.core.prompts import RoleDefinition

    planner = ReActPlanner(
        llm=ChatModel(ScriptedAdapter([])), tool_registry=_registry(2)
    )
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
    planner = ReActPlanner(
        llm=ChatModel(ScriptedAdapter([])), tool_registry=_registry(2)
    )
    first = planner._prepare_and_build_messages(HISTORY, "go")[0].text
    for _ in range(5):
        again = planner._prepare_and_build_messages(HISTORY, "go")[0].text
    assert first.count("Your entire response is exactly one JSON object") == 1
    assert again.count("Your entire response is exactly one JSON object") == 1
    assert again.count("- tool_00:") == 1


# The parse preamble every call runs.


def test_a_reply_that_is_no_message_raises_typed_error():
    adapter = FakeAdapter((SimpleNamespace(text=None, usage=None),))
    planner = ReActPlanner(llm=ChatModel(adapter), tool_registry=_registry(1))
    with pytest.raises(AdapterError, match="no event"):
        asyncio.run(
            planner.aplan(
                [*HISTORY, Message.user("go")],
                Message.user("go"),
                step=0,
                generation_options={},
            )
        )


# Independent-review regressions.


def test_prepared_builder_rejects_hand_written_tool_instructions():
    registry = _registry(1)
    planner = ReActPlanner(llm=ChatModel(ScriptedAdapter([])), tool_registry=registry)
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
    planner = ReActPlanner(llm=ChatModel(ScriptedAdapter([])), tool_registry=registry)
    planner._prepare_and_build_messages(HISTORY, "go")

    class _Replacement(AbstractTool):
        name = "tool_00"
        description = "Replacement registered after the original was freed."
        input_schema = _FieldyInput
        output_schema = TextResult
        side_effect = SideEffect.READ_ONLY

        async def acall(self, tool_input, context: ToolCallContext) -> ToolOutput:
            return TextResult(result="replaced")

    # Mirror MCPToolSource re-discovery ordering: remove first, then build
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
    planner = ReActPlanner(ChatModel(ScriptedAdapter([])))
    assert isinstance(planner.tool_registry, ToolRegistry)
    assert planner.tool_registry.get_all_tools() == {}
    assert _catalog_names(planner) == ["final_answer"]


def test_a_registry_built_for_none_takes_tools_registered_later():
    """The registry a None gives is the planner's own, so later tools reach the catalog."""
    planner = ReActPlanner(ChatModel(ScriptedAdapter([])))
    planner.tool_registry.register_tool(_make_tool("tool_00"))
    assert _catalog_names(planner) == ["tool_00", "final_answer"]


def test_assigning_none_gives_a_fresh_empty_registry():
    """The setter follows the constructor's rule: None is an empty registry."""
    registry = _registry(1)
    planner = ReActPlanner(ChatModel(ScriptedAdapter([])), registry)
    assert _catalog_names(planner) == ["tool_00", "final_answer"]
    planner.tool_registry = None
    assert planner.tool_registry is not registry
    assert planner.tool_registry.get_all_tools() == {}
    assert _catalog_names(planner) == ["final_answer"]


def test_invalidate_prompt_cache_picks_up_in_place_mutation():
    """The supported escape hatch for in-place edits: mutation alone is
    served stale (documented), invalidate_prompt_cache forces the rebuild."""
    from fairlib.core.prompts import RoleDefinition

    planner = ReActPlanner(
        llm=ChatModel(ScriptedAdapter([])), tool_registry=_registry(1)
    )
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
    planner = ReActPlanner(
        llm=ChatModel(ScriptedAdapter([])), tool_registry=_registry(1)
    )
    with pytest.raises(PlannerParseError):
        planner._parse_response(degenerate)


# Generation options and the usage a parse failure carries.


def test_generation_options_are_forwarded_to_the_model_call():
    adapter = _echo_adapter(
        'Thought: t\nAction:\ntool_name: final_answer\ntool_input: {"text": "done"}'
    )
    llm = ChatModel(adapter)
    planner = _key_value(llm, _registry(1))
    asyncio.run(
        planner.aplan(
            [*HISTORY, Message.user("q")],
            Message.user("q"),
            step=0,
            generation_options={"max_tokens": 32, "seed": 3},
        )
    )
    assert _options_seen(adapter) == [{"max_tokens": 32, "seed": 3, "stop": [BOUNDARY]}]


def test_no_generation_options_means_a_bare_model_call():
    adapter = _echo_adapter(
        'Thought: t\nAction:\ntool_name: final_answer\ntool_input: {"text": "d"}'
    )
    llm = ChatModel(adapter)
    planner = _key_value(llm, _registry(1))
    asyncio.run(
        planner.aplan(
            [*HISTORY, Message.user("q")],
            Message.user("q"),
            step=0,
            generation_options={},
        )
    )
    # Only the planner's own action boundary: the model declares stop.
    assert _options_seen(adapter) == [{"stop": [BOUNDARY]}]


def test_a_parse_failure_carries_the_usage_of_the_call():
    from fairlib.core.message import DoneReason, Usage

    usage = Usage(prompt_tokens=9, completion_tokens=4, done_reason=DoneReason.LENGTH)
    llm = ChatModel(_echo_adapter("Thought: I was cut", usage=usage))
    planner = _key_value(llm, _registry(1))
    with pytest.raises(PlannerParseError) as info:
        asyncio.run(
            planner.aplan(
                [*HISTORY, Message.user("q")],
                Message.user("q"),
                step=0,
                generation_options={},
            )
        )
    assert info.value.usage == usage
    assert info.value.raw_output == "Thought: I was cut"


def test_the_planner_refuses_transport_options_before_the_model_call():
    adapter = _echo_adapter(
        'Thought: t\nAction:\ntool_name: final_answer\ntool_input: {"text": "d"}'
    )
    llm = ChatModel(adapter)
    planner = _key_value(llm, _registry(1))
    with pytest.raises(ConfigurationError, match="refused: 'extra_body'"):
        asyncio.run(
            planner.aplan(
                [*HISTORY, Message.user("q")],
                Message.user("q"),
                step=0,
                generation_options={"extra_body": {"a": 1}},
            )
        )
    assert adapter.requests == []


class TestActionBoundaryStop:
    """The planner's own call stops at the observation label when the model declares stop."""

    _FINAL = 'Thought: t\nAction:\ntool_name: final_answer\ntool_input: {"text": "d"}'

    def test_a_model_that_does_not_declare_stop_gets_none(self):
        adapter = _echo_adapter(self._FINAL, declared=frozenset({"max_tokens"}))
        llm = ChatModel(adapter)
        asyncio.run(
            _key_value(llm, _registry(1)).aplan(
                [*HISTORY, Message.user("q")],
                Message.user("q"),
                step=0,
                generation_options={},
            )
        )
        assert _options_seen(adapter) == [{}]

    def test_a_caller_stop_is_kept_and_the_boundary_appended(self):
        adapter = _echo_adapter(self._FINAL)
        llm = ChatModel(adapter)
        planner = _key_value(llm, _registry(1))
        asyncio.run(
            planner.aplan(
                [*HISTORY, Message.user("q")],
                Message.user("q"),
                step=0,
                generation_options={"stop": "END"},
            )
        )
        assert _options_seen(adapter) == [{"stop": ["END", BOUNDARY]}]

    def test_the_boundary_is_not_doubled(self):
        adapter = _echo_adapter(self._FINAL)
        llm = ChatModel(adapter)
        planner = _key_value(llm, _registry(1))
        asyncio.run(
            planner.aplan(
                [*HISTORY, Message.user("q")],
                Message.user("q"),
                step=0,
                generation_options={"stop": [BOUNDARY]},
            )
        )
        assert _options_seen(adapter) == [{"stop": [BOUNDARY]}]

    def test_the_boundary_fits_a_limit_with_room(self):
        adapter = _echo_adapter(self._FINAL, max_stop=4)
        llm = ChatModel(adapter)
        planner = _key_value(llm, _registry(1))
        asyncio.run(
            planner.aplan(
                [*HISTORY, Message.user("q")],
                Message.user("q"),
                step=0,
                generation_options={"stop": ["A", "B", "C"]},
            )
        )
        assert _options_seen(adapter) == [{"stop": ["A", "B", "C", BOUNDARY]}]

    @pytest.mark.parametrize(
        "stop", [["A", "B", "C", "D"], ["A", "B", "C", "D", "E"]], ids=["4", "5"]
    )
    def test_a_boundary_past_the_limit_is_refused_before_the_model_call(self, stop):
        adapter = _echo_adapter(self._FINAL, max_stop=4)
        llm = ChatModel(adapter)
        planner = _key_value(llm, _registry(1))
        with pytest.raises(ConfigurationError) as info:
            asyncio.run(
                planner.aplan(
                    [*HISTORY, Message.user("q")],
                    Message.user("q"),
                    step=0,
                    generation_options={"stop": stop},
                )
            )
        text = str(info.value)
        assert "at most 4 stop sequences" in text
        assert f"the run's and the call's stops hold {len(stop)}" in text
        assert "action boundary" in text
        assert adapter.requests == []

    def test_a_run_stop_past_the_limit_is_refused_before_the_model_call(self):
        from fairlib.core.generation_options import generation_options_scope

        adapter = _echo_adapter(self._FINAL, max_stop=1)
        llm = ChatModel(adapter)
        planner = _key_value(llm, _registry(1))
        with generation_options_scope({"stop": "END"}):
            with pytest.raises(ConfigurationError, match="at most 1 stop sequence"):
                asyncio.run(
                    planner.aplan(
                        [*HISTORY, Message.user("q")],
                        Message.user("q"),
                        step=0,
                        generation_options={},
                    )
                )
        assert adapter.requests == []

    def test_a_limit_of_one_still_carries_the_boundary_alone(self):
        adapter = _echo_adapter(self._FINAL, max_stop=1)
        llm = ChatModel(adapter)
        asyncio.run(
            _key_value(llm, _registry(1)).aplan(
                [*HISTORY, Message.user("q")],
                Message.user("q"),
                step=0,
                generation_options={},
            )
        )
        assert _options_seen(adapter) == [{"stop": [BOUNDARY]}]

    def test_the_run_s_stop_is_the_effective_stop_and_is_not_changed(self):
        from fairlib.core.generation_options import (
            current_generation_options,
            generation_options_scope,
        )

        adapter = _echo_adapter(self._FINAL)
        llm = ChatModel(adapter)
        planner = _key_value(llm, _registry(1))
        with generation_options_scope({"stop": ["END"]}):
            asyncio.run(
                planner.aplan(
                    [*HISTORY, Message.user("q")],
                    Message.user("q"),
                    step=0,
                    generation_options={},
                )
            )
            assert dict(current_generation_options()) == {"stop": ["END"]}
        assert _options_seen(adapter) == [{"stop": ["END", BOUNDARY]}]

    def test_a_tool_input_cut_at_the_boundary_ends_in_the_typed_parse_failure(self):
        """The cut reply fails to parse on every retry; nothing is dispatched."""
        from fairlib.core.tool_executor import ToolExecutor
        from fairlib.modules.agent.simple_agent import SimpleAgent
        from fairlib.modules.memory.base import WorkingMemory
        from tests.modules.planning.scripted_model import reply_adapter

        # What the model sends once the stop cut its reply at a tool input line
        # that began with the observation label: an Action with no tool_input.
        adapter = reply_adapter("Thought: t\nAction:\ntool_name: tool_0\n")
        llm = ChatModel(adapter)
        registry = _registry(1)
        agent = SimpleAgent(
            llm=llm,
            planner=_key_value(llm, registry),
            tool_executor=ToolExecutor(registry),
            memory=WorkingMemory(),
        )
        with pytest.raises(PlannerParseError):
            asyncio.run(agent.arun("go"))
        assert all(
            request.options["stop"][-1] == BOUNDARY for request in adapter.requests
        )
        assert len(adapter.requests) >= 2


def test_the_boundary_limit_counts_the_run_s_and_the_call_s_stops_together():
    from fairlib.core.generation_options import generation_options_scope

    adapter = _echo_adapter(TestActionBoundaryStop._FINAL, max_stop=2)
    llm = ChatModel(adapter)
    planner = _key_value(llm, _registry(1))
    with generation_options_scope({"stop": ["RUN"]}):
        with pytest.raises(ConfigurationError) as info:
            asyncio.run(
                planner.aplan(
                    [*HISTORY, Message.user("q")],
                    Message.user("q"),
                    step=0,
                    generation_options={"stop": ["CALL"]},
                )
            )
    assert "at most 2 stop sequences" in str(info.value)
    assert adapter.requests == []


def test_the_boundary_rides_the_run_s_and_the_call_s_stops_in_layer_order():
    from fairlib.core.generation_options import generation_options_scope

    adapter = _echo_adapter(TestActionBoundaryStop._FINAL)
    llm = ChatModel(adapter)
    planner = _key_value(llm, _registry(1))
    with generation_options_scope({"stop": ["RUN", "BOTH"]}):
        asyncio.run(
            planner.aplan(
                [*HISTORY, Message.user("q")],
                Message.user("q"),
                step=0,
                generation_options={"stop": ["BOTH", "CALL"]},
            )
        )
    assert _options_seen(adapter) == [{"stop": ["RUN", "BOTH", "CALL", BOUNDARY]}]
