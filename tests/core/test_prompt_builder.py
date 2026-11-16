# tests/core/test_prompt_builder.py
"""Tests for PromptBuilder assembly of the system prompt.

These replace the ad-hoc main-guard demonstration that used to live at
the bottom of fairlib/core/prompts.py. The demo built a prompt from a role, a tool registry,
and some hand-added items and printed it; here we build the same shape and assert on the
rendered string, so the behaviour runs in CI instead of only when someone runs the module.
"""

import json
import re
from datetime import datetime
from typing import List, Literal, Optional, Union

import pytest
from pydantic import AliasChoices, BaseModel, ConfigDict, Field
from typing_extensions import TypeAliasType

from fairlib.conformance.partners import (
    MinimalNativePlanner,
    MinimalPlanner,
    ScriptedAdapter,
)
from fairlib.core.chat_model import ChatModel
from fairlib.core.errors import ConfigurationError
from fairlib.core.interfaces.tools import AbstractTool
from fairlib.core.message import (
    Action,
    FinalAnswer,
    MediaBlock,
    Message,
    Observation,
    Provenance,
    Thought,
    ToolCallBatch,
    observation_text,
)
from fairlib.core.prompts import (
    Example,
    FormatInstruction,
    PromptBuilder,
    RoleDefinition,
)
from fairlib.core.tool_registry import ToolRegistry
from fairlib.core.types import (
    SideEffect,
    StringInput,
    TextResult,
    ToolCallContext,
    ToolOutput,
)


class _EchoTool(AbstractTool):
    """A minimal conforming tool: echoes its input. Only used to populate the builder."""

    input_schema = StringInput
    output_schema = TextResult
    side_effect = SideEffect.READ_ONLY

    def __init__(
        self, name: str = "echo_tool", description: str = "Echoes the user query back."
    ):
        self.name = name
        self.description = description

    async def acall(
        self, tool_input: StringInput, context: ToolCallContext
    ) -> ToolOutput:
        return TextResult(result=f"echo: {tool_input.input}")


def _call(tool_name: str = "echo_tool", text: str = "2+2") -> ToolCallBatch:
    return ToolCallBatch(Thought("Echo it."), (Action(tool_name, {"input": text}),))


# A whole worked example: a request, a call, its result and the answer.
_ADD = Example(
    "What is 2+2?",
    (
        _call(),
        Observation("echo_tool", "4"),
        FinalAnswer("4", thought=Thought("Done.")),
    ),
)


def _echo_registry() -> ToolRegistry:
    registry = ToolRegistry()
    registry.register_tool(_EchoTool())
    return registry


@pytest.fixture
def builder() -> PromptBuilder:
    """A builder populated the way the old prompts.py demo populated it."""
    registry = _echo_registry()
    registry.register_tool(
        _EchoTool("weather_tool", "Gets the current weather for a city.")
    )

    b = PromptBuilder()
    b.role_definition = RoleDefinition("You are a helpful AI assistant.")
    b.add_tool_registry(registry)
    b.format_instructions.append(
        FormatInstruction("Your response must contain a 'Thought' and an 'Action'.")
    )
    b.examples.append(_ADD)
    b.set_example_renderer(MinimalPlanner(ChatModel(ScriptedAdapter([])), registry))
    return b


def test_registry_tools_populate_instructions(builder: PromptBuilder) -> None:
    names = {t.name for t in builder.tool_instructions}
    assert {"echo_tool", "weather_tool"} <= names


def test_system_prompt_includes_each_configured_item(builder: PromptBuilder) -> None:
    prompt = builder.build_system_prompt_string()
    assert "You are a helpful AI assistant." in prompt  # role
    assert "echo_tool" in prompt  # tool from the registry
    assert "Thought" in prompt  # format instruction
    assert "What is 2+2?" in prompt  # example


def test_removing_a_tool_instruction_drops_it_from_the_prompt(
    builder: PromptBuilder,
) -> None:
    target = next(t for t in builder.tool_instructions if t.name == "weather_tool")
    builder.tool_instructions.remove(target)
    prompt = builder.build_system_prompt_string()
    assert "weather_tool" not in prompt


def _catalog_for(schema: type) -> str:
    """Render the tool catalog for a throwaway tool carrying the given schema."""

    class _SchemaTool(AbstractTool):
        name = "lookup"
        description = "Look something up."
        input_schema = schema
        output_schema = TextResult
        side_effect = SideEffect.READ_ONLY

        async def acall(
            self, tool_input, context: ToolCallContext
        ):  # pragma: no cover - not invoked here
            return TextResult(result="ok")

    registry = ToolRegistry()
    registry.register_tool(_SchemaTool())
    builder = PromptBuilder()
    builder.add_tool_registry(registry)
    return builder.render_tool_catalog()


def test_tool_catalog_renders_fields_types_and_requiredness() -> None:
    class _LookupInput(BaseModel):
        query: str = Field(description="What to look up.")
        limit: int = Field(default=5, description="Max results.")

    catalog = _catalog_for(_LookupInput)
    assert "- lookup: Look something up." in catalog
    assert "query (string, required): What to look up." in catalog
    assert "limit (integer, default 5): Max results." in catalog


def test_tool_catalog_labels_unions_generics_literals_and_enums() -> None:
    import enum
    from typing import List, Literal, Optional

    class _Choice(enum.Enum):
        A = "alpha"
        B = "beta"

    class _RichInput(BaseModel):
        maybe: Optional[str] = Field(default=None, description="optional text")
        modern: int | None = Field(default=None, description="PEP 604 optional")
        tags: List[str] = Field(default_factory=list, description="a list field")
        mode: Literal["fast", "safe"] = Field(
            default="fast", description="a literal field"
        )
        choice: _Choice = Field(default=_Choice.A, description="an enum field")

    catalog = _catalog_for(_RichInput)
    assert "maybe (string, optional): optional text" in catalog
    assert (
        "modern (integer, optional): PEP 604 optional" in catalog
    )  # PEP 604 unwrapped
    assert (
        "tags (array of string, optional): a list field" in catalog
    )  # element type unwrapped
    assert "mode (one of 'fast', 'safe'" in catalog  # literal values shown
    # An enum default renders as its value ('alpha'), not the member (_Choice.A),
    # so it reads the same way the enum's choices do.
    assert "choice (one of 'alpha', 'beta', default 'alpha'): an enum field" in catalog


def test_tool_catalog_unwraps_container_elements_and_nested_models() -> None:
    import enum
    from typing import List, Literal, Optional

    class _Choice(enum.Enum):
        A = "alpha"
        B = "beta"

    class _Point(BaseModel):
        x: int = Field(description="the x coord")
        y: int = Field(description="the y coord")

    class _DeepInput(BaseModel):
        # A list of literals must keep its allowed values, not collapse to "array".
        flags: List[Literal["on", "off"]] = Field(
            default_factory=list, description="toggles"
        )
        # A list of enums likewise enumerates the element's choices.
        picks: List[_Choice] = Field(default_factory=list, description="choices")
        # A nested model's fields are listed below it, each with its description.
        origin: _Point = Field(description="a nested point")
        # A list of nested models lists the item's fields.
        path: List[_Point] = Field(default_factory=list, description="a route")
        # An optional nested model lists them too; requiredness is separate.
        anchor: Optional[_Point] = Field(default=None, description="optional point")

    point = (
        "      x (integer, required): the x coord\n"
        "      y (integer, required): the y coord\n"
    )
    assert (
        "    flags (array of one of 'on', 'off', optional): toggles\n"
        "    picks (array of one of 'alpha', 'beta', optional): choices\n"
        f"    origin (_Point, required): a nested point\n{point}"
        f"    path (array of _Point, optional): a route\n{point}"
        f"    anchor (_Point, optional): optional point\n{point}"
    ) in _catalog_for(_DeepInput) + "\n"


def test_render_schema_hint_includes_a_valid_json_example() -> None:
    import enum
    import json
    from typing import List, Literal

    from fairlib.core.prompts import render_schema_hint

    class _Choice(enum.Enum):
        A = "alpha"
        B = "beta"

    class _Point(BaseModel):
        x: int = Field(description="x coord")
        y: int = Field(description="y coord")

    class _HintInput(BaseModel):
        name: str = Field(description="a name")
        where: _Point = Field(description="a nested point")
        mode: Literal["fast", "safe"] = Field(default="fast", description="a mode")
        pick: _Choice = Field(default=_Choice.A, description="an enum")
        tags: List[Literal["work", "urgent"]] = Field(
            default_factory=list, description="labels"
        )

    hint = render_schema_hint(_HintInput)
    # The field grammar is still present.
    assert "where (_Point, required): a nested point\n      x (integer" in hint
    # And a concrete, parseable example input follows, with the right shapes:
    assert "Example input:" in hint
    example = json.loads(hint.split("Example input:", 1)[1].strip())
    assert example["name"] == "[name]"  # a string field reads as its own slot
    assert example["where"] == {"x": 0, "y": 0}  # nested model expanded
    assert example["mode"] == "fast"  # an optional field shows its default
    assert example["pick"] == "alpha"  # the enum default, as its value
    # A default built by a factory is no concrete value, so the field stays out.
    assert "tags" not in example
    _HintInput.model_validate(example)


class _Tree(BaseModel):
    label: str = Field(description="the node's label")
    children: List["_Tree"] = Field(default_factory=list)


def test_tool_catalog_lists_every_level_of_nested_fields() -> None:
    # Each level is listed one indent deeper; a model met again inside
    # itself reads as its title and lists nothing more.
    class _Inner(BaseModel):
        deep: int = Field(description="deep value")

    class _Middle(BaseModel):
        inner: _Inner = Field(description="the inner model")

    class _OuterInput(BaseModel):
        mid: _Middle = Field(description="the middle model")
        tree: Optional[_Tree] = None

    from fairlib.core.prompts import render_schema_fields

    assert render_schema_fields(_OuterInput) == (
        "    mid (_Middle, required): the middle model\n"
        "      inner (_Inner, required): the inner model\n"
        "        deep (integer, required): deep value\n"
        "    tree (_Tree, optional)\n"
        "      label (string, required): the node's label\n"
        "      children (array of _Tree, optional)"
    )


def test_a_union_of_objects_lists_each_members_fields_under_its_name() -> None:
    from fairlib.core.prompts import render_schema_fields

    class Circle(BaseModel):
        radius: float = Field(description="the radius")

    class Square(BaseModel):
        side: float

    class _ShapeInput(BaseModel):
        shape: Union[Circle, Square, str] = Field(description="the shape")

    assert render_schema_fields(_ShapeInput) == (
        "    shape (Circle or Square or string, required): the shape\n"
        "      Circle:\n"
        "        radius (number, required): the radius\n"
        "      Square:\n"
        "        side (number, required)"
    )


def test_tool_catalog_follows_schema_field_renames() -> None:
    # The catalog is derived from the schema, so renaming a field propagates to
    # the prompt - it cannot go stale against the code the executor enforces.
    class _Before(BaseModel):
        original: str = Field(description="x")

    class _After(BaseModel):
        renamed: str = Field(description="x")

    assert "original (" in _catalog_for(_Before)
    assert "renamed (" in _catalog_for(_After)
    assert "original (" not in _catalog_for(_After)


def test_history_feeds_the_message_list_not_the_system_prompt(
    builder: PromptBuilder,
) -> None:
    # History is conversation, not static instruction: it belongs in the message list, so the
    # system prompt string must not carry it.
    convo = [Message.user("Hello there!"), Message.assistant("Hi!")]
    assert "Hello there!" not in builder.build_system_prompt_string()
    messages = builder.build_message_list(convo, "What is the capital of France?")
    assert messages[0].role == "system"
    assert any(m.text == "Hello there!" for m in messages)
    assert any(m.text == "What is the capital of France?" for m in messages)


def test_the_continuation_is_appended_after_any_history(builder: PromptBuilder) -> None:
    # The builder takes no turn for the continuation: a stored user turn of
    # the same text stays as stored and the continuation joins it.
    stored = Message.user("Solve it.", importance="pinned")
    messages = builder.build_message_list([stored], "Solve it.")
    assert messages[-1].role == "user"
    assert messages[-1].text == "Solve it.\n\nSolve it."


def test_no_continuation_leaves_the_history_as_the_last_turns(
    builder: PromptBuilder,
) -> None:
    history = [Message.user("Solve it."), Message.assistant("Done.")]
    messages = builder.build_message_list(history)
    assert messages[1:] == history


def test_system_prompt_bytes_stable_across_renders(builder: PromptBuilder) -> None:
    # With the time line off, two renders are the same bytes, so a provider
    # can cache the prompt.
    first = builder.build_system_prompt_string()
    second = builder.build_system_prompt_string()
    assert first == second
    assert "timestamp" not in first
    assert "{'current_date'" not in first


_PINNED = "2026-09-29T00:45:10-06:00"
_TIME_LINE = re.compile(
    r"^Current time: \d{4}-\d\d-\d\dT\d\d:\d\d:\d\d[+-]\d\d:\d\d "
    r"\((Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday)\)$"
)


def _time_section(prompt: str) -> List[str]:
    """The lines of the Current Time section, or an empty list when it is absent."""
    for part in prompt.split("\n\n"):
        if part.startswith("# --- Current Time ---\n"):
            return part.split("\n")[1:]
    return []


def test_the_time_line_is_off_by_default(
    builder: PromptBuilder, restore_settings_singleton
) -> None:
    import fairlib.core.config as config_mod

    assert config_mod.settings.prompts.temporal_context is False
    assert config_mod.settings.prompts.temporal_context_time is None
    assert builder.temporal_context is None
    assert builder.render_temporal_context() is None
    prompt = builder.build_system_prompt_string()
    for absent in ("Current Time", "Current time:", "Today is", "Current Date"):
        assert absent not in prompt
    assert prompt == builder.build_system_prompt_string()


def test_the_time_section_follows_the_role_and_precedes_the_catalog(
    builder: PromptBuilder, restore_settings_singleton
) -> None:
    from fairlib.core.config import settings_overlay

    with settings_overlay({"prompts.temporal_context": True}):
        prompt = builder.build_system_prompt_string()
        bare = PromptBuilder().build_system_prompt_string()
    headers = [line for line in prompt.split("\n") if line.startswith("# --- ")]
    assert headers[:3] == [
        "# --- Role and Goal ---",
        "# --- Current Time ---",
        "# --- Available Tools ---",
    ]
    lines = _time_section(prompt)
    assert len(lines) == 1 and _TIME_LINE.match(lines[0])
    assert bare.startswith("# --- Current Time ---\nCurrent time: ")


@pytest.mark.parametrize("attribute,setting", [(True, False), (False, True)])
def test_builder_attribute_beats_the_setting(
    builder: PromptBuilder, restore_settings_singleton, attribute, setting
) -> None:
    from fairlib.core.config import settings_overlay

    builder.temporal_context = attribute
    with settings_overlay({"prompts.temporal_context": setting}):
        prompt = builder.build_system_prompt_string()
        line = builder.render_temporal_context()
    assert bool(_time_section(prompt)) is attribute
    assert (line is not None) is attribute


def test_keyword_beats_the_attribute(builder: PromptBuilder) -> None:
    builder.temporal_context = True
    assert (
        _time_section(builder.build_system_prompt_string(temporal_context=False)) == []
    )
    builder.temporal_context = False
    on = builder.build_system_prompt_string(temporal_context=True)
    assert len(_time_section(on)) == 1


def test_pinned_instant_renders_exactly(
    builder: PromptBuilder, restore_settings_singleton, monkeypatch
) -> None:
    import fairlib.core.prompts.builders as builders_mod
    from fairlib.core.config import settings_overlay

    class _NoClock(datetime):
        @classmethod
        def now(cls, tz=None):
            raise AssertionError("the clock is read although an instant is pinned")

    monkeypatch.setattr(builders_mod, "datetime", _NoClock)
    builder.temporal_context = True
    with settings_overlay({"prompts.temporal_context_time": _PINNED}):
        line = builder.render_temporal_context()
        prompt = builder.build_system_prompt_string()
    assert line == "Current time: 2026-09-29T00:45:10-06:00 (Tuesday)"
    assert _time_section(prompt) == [line]


def test_the_live_clock_line_is_local_iso_time_to_the_second(
    builder: PromptBuilder,
) -> None:
    builder.temporal_context = True
    line = builder.render_temporal_context()
    assert line is not None and _TIME_LINE.match(line)
    lines = _time_section(builder.build_system_prompt_string())
    assert len(lines) == 1 and _TIME_LINE.match(lines[0])


def test_example_workflows_render_before_output_format(builder: PromptBuilder) -> None:
    prompt = builder.build_system_prompt_string()
    assert prompt.index("# --- Example Workflows ---") < prompt.index(
        "# --- Output Format ---"
    )
    assert prompt.rstrip().endswith(
        "Your response must contain a 'Thought' and an 'Action'."
    )


def test_the_weekday_never_comes_from_strftime(
    builder: PromptBuilder, monkeypatch
) -> None:
    import fairlib.core.prompts.builders as builders_mod

    class _NoStrftime(datetime):
        @classmethod
        def now(cls, tz=None):
            return cls(2026, 9, 29, 0, 45, 10)

        def strftime(self, fmt):
            raise AssertionError("the weekday must not follow the locale")

    monkeypatch.setattr(builders_mod, "datetime", _NoStrftime)
    builder.temporal_context = True
    line = builder.render_temporal_context()
    assert line is not None and _TIME_LINE.match(line)
    assert line.startswith("Current time: 2026-09-29T00:45:10")
    assert line.endswith(" (Tuesday)")


def test_setting_a_named_instruction_replaces_it_in_place() -> None:
    b = PromptBuilder()
    b.format_instructions.append(FormatInstruction("first"))
    b.set_format_instruction("tone", "Be brief.")
    b.format_instructions.append(FormatInstruction("last"))
    b.set_format_instruction("tone", "Be thorough.")
    assert [fi.text for fi in b.format_instructions] == [
        "first",
        "Be thorough.",
        "last",
    ]
    assert [fi.name for fi in b.format_instructions] == [None, "tone", None]


def test_setting_a_name_no_entry_carries_appends_it() -> None:
    b = PromptBuilder()
    b.set_example("add", "one", (_call(),))
    b.set_example("multiply", "two", (_call(),))
    b.set_example("add", "three", (FinalAnswer("3"),))
    assert [(ex.name, ex.user, ex.steps) for ex in b.examples] == [
        ("add", "three", (FinalAnswer("3"),)),
        ("multiply", "two", (_call(),)),
    ]


def test_removing_a_named_entry_drops_only_that_entry() -> None:
    b = PromptBuilder()
    b.set_example("add", "one", (_call(),))
    b.set_example("multiply", "two", (_call(),))
    b.set_format_instruction("tone", "Be brief.")
    b.remove_example("add")
    b.remove_format_instruction("tone")
    assert [ex.user for ex in b.examples] == ["two"]
    assert b.format_instructions == []


def test_removing_a_name_no_entry_carries_is_refused() -> None:
    b = PromptBuilder()
    with pytest.raises(ConfigurationError, match="No example is named 'missing'"):
        b.remove_example("missing")
    with pytest.raises(ConfigurationError, match="No format instruction is named"):
        b.remove_format_instruction("missing")


@pytest.mark.parametrize("name", ["", None, 3])
def test_an_entry_name_must_be_a_non_empty_string(name) -> None:
    b = PromptBuilder()
    with pytest.raises(ConfigurationError, match="non-empty string"):
        b.set_format_instruction(name, "text")
    with pytest.raises(ConfigurationError, match="non-empty string"):
        b.set_example(name, "text", (_call(),))


def test_names_never_render() -> None:
    plain, named = PromptBuilder(), PromptBuilder()
    plain.format_instructions.append(FormatInstruction("Be brief."))
    plain.examples.append(Example("an example", (_call(),)))
    named.set_format_instruction("tone", "Be brief.")
    named.set_example("sample", "an example", (_call(),))
    for b in (plain, named):
        b.add_tool_registry(_echo_registry())
        b.set_example_renderer(_minimal())
    assert named.build_system_prompt_string(
        temporal_context=False
    ) == plain.build_system_prompt_string(temporal_context=False)


def test_check_names_refuses_a_name_two_entries_share() -> None:
    b = PromptBuilder()
    b.format_instructions.extend(
        [FormatInstruction("a", name="tone"), FormatInstruction("b", name="tone")]
    )
    with pytest.raises(
        ConfigurationError, match="More than one format instruction is named 'tone'"
    ):
        b.check_names()


def test_check_names_refuses_a_reserved_name() -> None:
    b = PromptBuilder()
    b.set_format_instruction("response_format", "my own format")
    with pytest.raises(ConfigurationError, match="mandatory format rules"):
        b.check_names(reserved={"response_format"})
    b.check_names(reserved={"json_rules"})


def test_a_subclass_that_never_sets_a_name_reads_as_unnamed() -> None:
    from fairlib.core.prompts import PromptContent

    class _LegacyInstruction(FormatInstruction):
        def __init__(self, text):
            self.text = text

    b = PromptBuilder()
    b.format_instructions.append(_LegacyInstruction("rule"))
    b.check_names()
    assert PromptContent.from_builder(b).format_instructions == ["rule"]


class _HostileName(str):
    """A str subclass whose own hash, equality, ordering, and repr raise."""

    def __hash__(self):
        raise RuntimeError("hostile hash")

    def __eq__(self, other):
        raise RuntimeError("hostile eq")

    def __ne__(self, other):
        raise RuntimeError("hostile ne")

    def __lt__(self, other):
        raise RuntimeError("hostile lt")

    def __repr__(self):
        raise RuntimeError("hostile repr")


def test_a_str_subclass_name_is_read_as_plain_text() -> None:
    from fairlib.core.prompts.models import PromptContent

    b = PromptBuilder()
    b.format_instructions.append(FormatInstruction("a", name=_HostileName("tone")))
    b.examples.append(Example("x", (_call(),), name=_HostileName("sample")))
    b.check_names()
    with pytest.raises(ConfigurationError, match="'tone'"):
        b.check_names(reserved={"tone"})
    b.set_format_instruction(_HostileName("tone"), "b")
    assert [(fi.name, fi.text) for fi in b.format_instructions] == [("tone", "b")]
    assert type(PromptContent.from_builder(b).examples[0]["name"]) is str
    b.remove_example(_HostileName("sample"))
    assert b.examples == []


def test_repeated_str_subclass_names_are_refused_typed() -> None:
    b = PromptBuilder()
    b.examples.append(Example("x", (_call(),), name=_HostileName("sample")))
    b.examples.append(Example("y", (_call(),), name=_HostileName("sample")))
    with pytest.raises(ConfigurationError, match="'sample'"):
        b.check_names()


def test_a_name_that_is_not_a_string_is_refused_typed() -> None:
    b = PromptBuilder()
    b.format_instructions.append(FormatInstruction("a", name=5))  # pyright: ignore[reportArgumentType]
    with pytest.raises(ConfigurationError, match="must be a string; got int"):
        b.check_names()
    with pytest.raises(ConfigurationError, match="non-empty string; got int"):
        b.set_example(5, "x", (_call(),))  # pyright: ignore[reportArgumentType]


def _minimal(
    planner_class: type[MinimalPlanner] | type[MinimalNativePlanner] = MinimalPlanner,
):
    return planner_class(ChatModel(ScriptedAdapter([])), ToolRegistry())


# An Example is built from the step values; each row breaks one rule.
@pytest.mark.parametrize(
    "fields, refusal",
    [
        (("q", ()), "at least one step"),
        (("q", [_call()][0]), "list or tuple"),
        (("q", (Message.user("hi"),)), "step 1 is Message"),
        ((3, (_call(),)), "user is int"),
        (
            ("q", (_call(), Observation("other_tool", "x"))),
            "step 2 answers 'other_tool'",
        ),
        (
            (
                "q",
                (_call(), Observation("echo_tool", "a"), Observation("echo_tool", "b")),
            ),
            "step 3 answers no call",
        ),
        (("q", (FinalAnswer("a"), _call())), "final answer is the last step"),
        (("q", (_call(), _call())), "step 2 follows a call with no result"),
        (("q", (_call(), FinalAnswer("a"))), "step 2 follows a call with no result"),
        (
            (
                "q",
                (
                    _call(),
                    Observation(
                        "echo_tool", "x", media=(MediaBlock("image/png", b"x"),)
                    ),
                ),
            ),
            "carries media",
        ),
        (("q", (_call(),), 5), "name must be a string; got int"),
        (("q", (_call(),), ""), "name must be a non-blank string; got ''"),
        (("q", (_call(),), " \n"), "name must be a non-blank string"),
    ],
)
def test_an_example_breaking_a_construction_rule_is_refused(fields, refusal):
    with pytest.raises(ConfigurationError, match=refusal):
        Example(*fields)


def test_an_example_may_open_on_a_result_and_end_on_a_call() -> None:
    mid_run = Example(None, (Observation("echo_tool", "4"), _call()), name="mid")
    assert mid_run.user is None and mid_run.name == "mid"
    assert mid_run.steps == (Observation("echo_tool", "4"), _call())


def test_the_example_section_writes_each_turn_its_renderer_writes(
    builder: PromptBuilder,
) -> None:
    builder.examples.append(Example(None, (Observation("echo_tool", "8"), _call())))
    prompt = builder.build_system_prompt_string(temporal_context=False)
    planner = _minimal()
    answer = _ADD.steps[2]
    assert isinstance(answer, FinalAnswer)
    section = "\n".join(
        [
            "# --- Example Workflows ---",
            "--- Example 1 ---",
            "User: What is 2+2?",
            planner.render_step(_call()).text,
            observation_text("echo_tool", "4"),
            planner.render_step(answer).text,
            "",
            "--- Example 2 ---",
            observation_text("echo_tool", "8"),
            planner.render_step(_call()).text,
        ]
    )
    assert section + "\n\n# --- Output Format ---" in prompt


def test_a_builder_holding_examples_without_a_renderer_refuses_to_render() -> None:
    b = PromptBuilder()
    b.build_system_prompt_string()
    b.examples.append(_ADD)
    with pytest.raises(ConfigurationError, match="no planner to render"):
        b.build_system_prompt_string()


@pytest.mark.parametrize(
    "steps",
    [
        (
            ToolCallBatch(
                Thought(""),
                (Action("echo_tool", {"input": "x"}, provider_call_id="p"),),
            ),
        ),
        (Observation("echo_tool", "4"), FinalAnswer("4")),
    ],
    ids=["tool_call_turn", "tool_result_turn"],
)
def test_a_native_turn_is_refused_in_an_example(steps) -> None:
    b = PromptBuilder()
    b.add_tool_registry(_echo_registry())
    b.examples.append(Example("q", steps))
    b.set_example_renderer(_minimal(MinimalNativePlanner))
    with pytest.raises(ConfigurationError, match="native tool-call turn"):
        b.build_system_prompt_string()


def _stale(*steps) -> Example:
    return Example("q", steps, name="stale")


@pytest.mark.parametrize(
    "entry, refusal",
    [
        (
            _stale(_call("lookup")),
            "step 1 of example 2 \\('stale'\\): it calls 'lookup', which the tool "
            "catalog does not hold",
        ),
        (
            _stale(ToolCallBatch(Thought("t"), (Action("echo_tool", {"text": "x"}),))),
            "step 1 of example 2 \\('stale'\\): its input to 'echo_tool' is refused",
        ),
        (
            _stale(Observation("removed_tool", "r"), FinalAnswer("a")),
            "step 1 of example 2 \\('stale'\\): it answers 'removed_tool', which the "
            "tool catalog does not hold",
        ),
        ("User: hi\nThought: greet", "example 2 is str, not an Example"),
    ],
    ids=[
        "unregistered_tool",
        "refused_input",
        "unregistered_observation_tool",
        "not_an_example",
    ],
)
def test_an_example_its_tool_catalog_would_not_take_is_refused_at_render(
    entry, refusal
) -> None:
    b = PromptBuilder()
    b.add_tool_registry(_echo_registry())
    b.examples.extend([_ADD, entry])
    b.set_example_renderer(_minimal())
    with pytest.raises(ConfigurationError, match=f"PromptBuilder: {refusal}"):
        b.build_system_prompt_string()


def test_the_example_renderer_must_be_a_planner() -> None:
    with pytest.raises(ConfigurationError, match="AbstractPlanner"):
        PromptBuilder().set_example_renderer(object())  # pyright: ignore[reportArgumentType]


def test_a_clone_renders_through_the_same_planner() -> None:
    class _Uncopyable(MinimalPlanner):
        def __deepcopy__(self, memo):
            raise AssertionError("a clone must not copy its renderer")

    b = PromptBuilder()
    b.add_tool_registry(_echo_registry())
    b.examples.append(_ADD)
    b.set_example_renderer(_minimal(_Uncopyable))
    assert b.clone().build_system_prompt_string() == b.build_system_prompt_string()


# The catalog entry carries the same example input the executor's refusal hint
# carries, from the one generator, so a model sees the call shape before its
# first call rather than only after a refusal.


class _NoFields(BaseModel):
    pass


class _Subtask(BaseModel):
    subtask: str = Field(description="The subtask.")


class _Bounded(BaseModel):
    path: str = Field(description="A path.")
    count: int = Field(ge=1, description="At least one.")
    ratio: float = Field(gt=0.5, le=2.0, description="Above a half.")
    below: int = Field(lt=-3, description="Below minus three.")
    offset: int = Field(default=0, ge=0, description="Has a default.")
    limit: Optional[int] = Field(
        default=None, ge=1, description="Optional, no default."
    )
    mode: Literal["fast", "safe"] = Field(description="A required choice.")
    tags: list[str] = Field(description="Required labels.")


def _catalog_body(schema: type[BaseModel]) -> str:
    from fairlib.core.prompts import ToolCatalogEntry

    rendered = ToolCatalogEntry("[tool]", "[summary]", schema).render()
    head, _, body = rendered.partition("\n")
    assert head == "- [tool]: [summary]"
    return body


@pytest.mark.parametrize("schema", [_Subtask, StringInput, _Bounded])
def test_catalog_entry_renders_the_refusal_hint_for_the_same_schema(schema) -> None:
    from fairlib.core.prompts import render_schema_example, render_schema_hint

    body = _catalog_body(schema)
    assert body == render_schema_hint(schema)
    assert body.endswith(f"\n    Example input: {render_schema_example(schema)}")


def test_catalog_entry_for_a_closed_field_less_schema_shows_the_empty_call() -> None:
    from fairlib.core.prompts import render_schema_hint

    body = _catalog_body(_NoFields)
    assert body == (
        "    Input: none; send the empty object {} as its tool_input.\n"
        "    Example input: {}"
    )
    assert body == render_schema_hint(_NoFields)


class _OpenBag(BaseModel):
    """Takes any keys: the schema declares no field and allows extra keys."""

    model_config = ConfigDict(extra="allow")


def test_an_open_bag_schema_renders_no_example_call() -> None:
    from fairlib.core.prompts import render_schema_hint

    body = _catalog_body(_OpenBag)
    assert body == "    Input: the tool did not define fields."
    assert "Example" not in body
    assert body == render_schema_hint(_OpenBag)


def test_catalog_entry_single_text_field_shows_the_json_object_form() -> None:
    assert _catalog_body(_Subtask).endswith(
        '\n    Example input: {"subtask": "[subtask]"}'
    )
    assert _catalog_body(StringInput).endswith(
        '\n    Example input: {"input": "[input]"}'
    )


def test_schema_example_is_a_valid_call_for_its_schema() -> None:
    import json

    from fairlib.core.prompts import render_schema_example

    example = json.loads(render_schema_example(_Bounded))
    assert example == {
        "path": "[path]",
        "count": 1,
        "ratio": 1.5,
        "below": -4,
        "offset": 0,
        "mode": "fast",
        "tags": ["[tags]"],
    }
    # An optional field without a concrete default is left out: any value
    # there would be invented and would change what the tool does.
    assert "limit" not in example
    _Bounded.model_validate(example)


def test_schema_example_for_the_read_file_schema_omits_the_open_limit() -> None:
    import json

    from fairlib.core.prompts import render_schema_example
    from fairlib.modules.action.tools.builtin_tools.read_file import ReadFileInput

    example = json.loads(render_schema_example(ReadFileInput))
    assert example == {"path": "[path]", "start_line": 1}
    ReadFileInput.model_validate(example)


class _AliasOnlyPath(BaseModel):
    path: str = Field(alias="file", description="The file.")


class _AliasChoicesPath(BaseModel):
    path: str = Field(validation_alias=AliasChoices("filename"))


class _WithNestedAlias(BaseModel):
    target: _AliasOnlyPath


def test_an_alias_only_field_is_rendered_and_exemplified_by_its_alias() -> None:
    from fairlib.core.prompts import render_schema_hint

    hint = render_schema_hint(_AliasOnlyPath)
    assert "    file (string, required): The file." in hint
    assert 'Example input: {"file": "[file]"}' in hint
    assert "path" not in hint
    _AliasOnlyPath.model_validate(json.loads(hint.split("Example input: ")[1]))


def test_an_alias_choices_field_is_rendered_by_its_one_choice() -> None:
    from fairlib.core.prompts import render_schema_example

    example = json.loads(render_schema_example(_AliasChoicesPath))
    assert example == {"filename": "[filename]"}
    _AliasChoicesPath.model_validate(example)


def test_a_nested_models_fields_are_rendered_by_their_wire_keys() -> None:
    from fairlib.core.prompts import render_schema_example, render_schema_fields

    assert "\n      file (string, required)" in render_schema_fields(_WithNestedAlias)
    example = json.loads(render_schema_example(_WithNestedAlias))
    assert example == {"target": {"file": "[file]"}}
    _WithNestedAlias.model_validate(example)


class _NameReadPath(BaseModel):
    model_config = ConfigDict(validate_by_name=True)

    path: str


@pytest.mark.parametrize(
    ("schema", "wire"), [(_AliasOnlyPath, "file"), (_NameReadPath, "path")]
)
def test_a_field_is_rendered_and_read_by_its_one_wire_key(schema, wire) -> None:
    from fairlib.core.errors import ToolInputValidationError
    from fairlib.core.prompts import render_schema_example
    from fairlib.core.tool_input_schema import input_schema_keys, validate_tool_input

    _ByName = schema
    example = json.loads(render_schema_example(_ByName))
    assert example == {wire: f"[{wire}]"}
    _ByName.model_validate(example)
    assert input_schema_keys(_ByName) == (wire,)
    read = validate_tool_input(_ByName, json.dumps({wire: "a.txt"}), tool_name="t")
    assert read.model_dump(by_alias=True) == {wire: "a.txt"}
    other = "path" if wire == "file" else "file"
    with pytest.raises(ToolInputValidationError):
        validate_tool_input(_ByName, json.dumps({other: "a.txt"}), tool_name="t")


Nested = TypeAliasType("Nested", List[Union[int, "Nested"]])
Later = TypeAliasType("Later", Union[List["Later"], int])


class _Recursive(BaseModel):
    v: Nested  # type: ignore[valid-type]
    w: Later  # type: ignore[valid-type]


def test_a_recursive_type_alias_renders_its_name_where_it_recurs() -> None:
    from fairlib.core.prompts import render_schema_hint

    assert render_schema_hint(_Recursive) == (
        "    v (array of integer or Nested, required)\n"
        "    w (array of Later or integer, required)\n"
        '    Example input: {"v": [0], "w": [[]]}'
    )


# The catalog hint of every shipped tool input schema, captured before the
# renderer read the input JSON Schema; the rendering must not drift.
_SHIPPED_HINTS = {
    ("fairlib.core.types", "StringInput"): (
        '    input (string, required)\n    Example input: {"input": "[input]"}'
    ),
    ("fairlib.modules.action.tools.advanced_calculus_tool", "CalculusInput"): (
        "    operation (one of 'derivative', 'integral', required): What to compute.\n"
        "    expression (string, required): The function in Python math syntax, e.g. 'x**2 + sin(x)'.\n"
        "    variable (string, required): The variable to differentiate or integrate by, e.g. 'x'.\n"
        "    lower (string, optional): Lower bound of a definite integral, e.g. '0'. Give lower and upper together; omit both for an indefinite integral or a derivative.\n"
        "    upper (string, optional): Upper bound of a definite integral, e.g. 'pi' or 'oo'.\n"
        '    Example input: {"operation": "derivative", "expression": "[expression]", "variable": "[variable]"}'
    ),
    ("fairlib.modules.action.tools.builtin_tools.edit_file", "EditFileInput"): (
        "    path (string, required): File path relative to the tool's root directory.\n"
        "    old_string (string, required): The exact text to replace, copied from the file with its indentation; must occur exactly once.\n"
        "    new_string (string, required): The text to put in its place.\n"
        '    Example input: {"path": "[path]", "old_string": "[old_string]", "new_string": "[new_string]"}'
    ),
    ("fairlib.modules.action.tools.builtin_tools.glob_tool", "GlobInput"): (
        "    pattern (string, required): Glob pattern relative to the root, e.g. '**/*.py' or 'src/*.md'.\n"
        "    limit (integer, default 100): Maximum number of matches to return, most-recently-modified first.\n"
        '    Example input: {"pattern": "[pattern]", "limit": 100}'
    ),
    ("fairlib.modules.action.tools.builtin_tools.grep_tool", "GrepInput"): (
        "    pattern (string, required): Regular expression to search for in file contents.\n"
        "    path (string, default ''): File or directory within the root to search; empty searches the whole root.\n"
        "    glob (string, optional): Optional glob to restrict which files are searched, matched at any depth below path, so '*.py' chooses every .py file, those directly in path included. One pattern per call; leave it out to search every file.\n"
        "    ignore_case (boolean, default false): Match case-insensitively when true.\n"
        "    max_matches (integer, default 200): Maximum number of matching lines to return.\n"
        '    Example input: {"pattern": "[pattern]", "path": "", "ignore_case": false, "max_matches": 200}'
    ),
    ("fairlib.modules.action.tools.builtin_tools.list_dir", "ListDirInput"): (
        "    path (string, default ''): Directory path relative to the root; empty lists the root itself.\n"
        '    Example input: {"path": ""}'
    ),
    ("fairlib.modules.action.tools.builtin_tools.read_file", "ReadFileInput"): (
        "    path (string, required): File path relative to the tool's root directory.\n"
        "    start_line (integer, default 1): Number of the first line to read; the file's first line is 1.\n"
        "    limit (integer, optional): Maximum number of lines to return; omit to read to the byte cap.\n"
        '    Example input: {"path": "[path]", "start_line": 1}'
    ),
    ("fairlib.modules.action.tools.builtin_tools.replace_file", "ReplaceFileInput"): (
        "    path (string, required): File path relative to the tool's root directory.\n"
        "    content (string, required): The file's whole new text.\n"
        '    Example input: {"path": "[path]", "content": "[content]"}'
    ),
    (
        "fairlib.modules.action.tools.builtin_tools.simple_calculator",
        "CalculatorInput",
    ): (
        "    expression (string, required): An arithmetic expression, e.g. '10 + 5 * (2 - 3)'.\n"
        '    Example input: {"expression": "[expression]"}'
    ),
    ("fairlib.modules.action.tools.builtin_tools.shell_tool", "ShellInput"): (
        "    command (string, required): The shell command line to run from the tool's root directory.\n"
        "    timeout (integer, optional): Seconds before the command and everything it started are ended; the partial output returns marked timed out. At least 1. Omit it to use the configured default.\n"
        '    Example input: {"command": "[command]"}'
    ),
    ("fairlib.modules.action.tools.builtin_tools.write_file", "WriteFileInput"): (
        "    path (string, required): File path relative to the tool's root directory.\n"
        "    content (string, required): The full text content to write to the new file.\n"
        '    Example input: {"path": "[path]", "content": "[content]"}'
    ),
    ("fairlib.modules.action.tools.code_execution_tool", "CodeExecutionInput"): (
        "    test_file (string, required): Path of the pytest test module, relative to the tool's root directory. It runs from a copy of the root, as python -m pytest <test_file> would, so it imports the code under test by its module name: from solution import add for solution.py. Async tests are not supported.\n"
        '    Example input: {"test_file": "[test_file]"}'
    ),
    ("fairlib.modules.action.tools.grading_tool", "GradeCodeInput"): (
        "    rubric_file (string, required): Path of the file holding the grading rubric, relative to the tool's root directory.\n"
        "    code_file (string, required): Path of the file holding the full code submission to grade, relative to the tool's root directory.\n"
        "    test_results_file (string, required): Path of the file holding the unit-test results for the submission, relative to the tool's root directory.\n"
        "    static_analysis_file (string, required): Path of the file holding the static-analysis findings for the submission, relative to the tool's root directory.\n"
        "    logic_review_file (string, required): Path of the file holding the logic and efficiency review of the submission, relative to the tool's root directory.\n"
        '    Example input: {"rubric_file": "[rubric_file]", "code_file": "[code_file]", "test_results_file": "[test_results_file]", "static_analysis_file": "[static_analysis_file]", "logic_review_file": "[logic_review_file]"}'
    ),
    ("fairlib.modules.action.tools.grading_tool", "GradeEssayInput"): (
        "    rubric_file (string, required): Path of the file holding the grading rubric, relative to the tool's root directory.\n"
        "    essay_file (string, required): Path of the file holding the full essay to grade, relative to the tool's root directory.\n"
        "    content_feedback_file (string, required): Path of the file holding the content analysis of the essay, relative to the tool's root directory.\n"
        "    style_feedback_file (string, required): Path of the file holding the writing-style analysis of the essay, relative to the tool's root directory.\n"
        "    fact_check_results_file (string, required): Path of the file holding the fact-checking results for the essay, relative to the tool's root directory.\n"
        '    Example input: {"rubric_file": "[rubric_file]", "essay_file": "[essay_file]", "content_feedback_file": "[content_feedback_file]", "style_feedback_file": "[style_feedback_file]", "fact_check_results_file": "[fact_check_results_file]"}'
    ),
    ("fairlib.modules.action.tools.run_python_tool", "RunPythonInput"): (
        "    file (string, required): Path of the Python file to run, relative to the tool's root directory. It runs as a script from the root, so it can import the modules beside it and open the root's files by relative path.\n"
        '    Example input: {"file": "[file]"}'
    ),
    ("fairlib.modules.action.tools.rag_tool", "RAGQueryInput"): (
        "    query (string, required): A natural language query or claim to look up in the knowledge base.\n"
        '    Example input: {"query": "[query]"}'
    ),
    ("fairlib.modules.agent.worker_tool", "WorkerSubtaskInput"): (
        "    subtask (string, required): The complete, self-contained subtask for this worker.\n"
        '    Example input: {"subtask": "[subtask]"}'
    ),
}


@pytest.mark.parametrize(("module", "name"), sorted(_SHIPPED_HINTS))
def test_every_shipped_input_schema_renders_its_captured_hint(module, name) -> None:
    import importlib

    from fairlib.core.prompts import render_schema_hint

    schema = getattr(importlib.import_module(module), name)
    assert render_schema_hint(schema) == _SHIPPED_HINTS[(module, name)]


def test_only_a_described_field_carries_a_description() -> None:
    from fairlib.core.prompts import render_schema_fields

    class _Mixed(BaseModel):
        model_config = ConfigDict(extra="forbid")
        a: str = Field(description="d")
        b: str

    assert render_schema_fields(_Mixed) == (
        "    a (string, required): d\n    b (string, required)"
    )


def _observation_message(text: str) -> Message:
    return Message.user(f"Observation: {text}", provenance=Provenance.OBSERVATION)


def test_build_message_list_joins_an_observation_with_the_input(
    builder: PromptBuilder,
) -> None:
    history = [
        Message.user("What is 2 + 3?"),
        Message.assistant("I will use the calculator."),
        _observation_message("5"),
    ]
    messages = builder.build_message_list(history, "Continue.")
    assert [m.role for m in messages] == ["system", "user", "assistant", "user"]
    assert messages[-1].text == "Observation: 5\n\nContinue."


def test_build_message_list_never_returns_adjacent_user_turns(
    builder: PromptBuilder,
) -> None:
    history = [
        Message.user("q"),
        Message.user("more of q"),
        Message.assistant("a"),
        _observation_message("1"),
        _observation_message("2"),
    ]
    messages = builder.build_message_list(history, "Continue.")
    roles = [m.role for m in messages]
    assert all(not (a == b == "user") for a, b in zip(roles, roles[1:]))
    assert messages[-1].text == "Observation: 1\n\nObservation: 2\n\nContinue."


def test_memory_history_is_not_changed_by_the_join(builder: PromptBuilder) -> None:
    history = [
        Message.user("q"),
        Message.assistant("a"),
        _observation_message("5"),
    ]
    snapshot = list(history)
    builder.build_message_list(history, "Continue.")
    assert history == snapshot
    assert history[-1].provenance is Provenance.OBSERVATION


class _WritingTool(_EchoTool):
    """A tool that changes state; it never runs alongside another call."""

    side_effect = SideEffect.MUTATING


@pytest.mark.parametrize("show_scheduling", [False, True])
def test_add_tool_registry_renders_effect_lines_and_one_rule_only_with_show_scheduling(
    show_scheduling: bool,
) -> None:
    from fairlib.core.prompts import render_scheduling_rule

    registry = ToolRegistry()
    registry.register_tool(_EchoTool("look_up", "[summary]"))
    registry.register_tool(_WritingTool("write_down", "[summary]"))
    builder = PromptBuilder()
    builder.add_tool_registry(registry, show_scheduling=show_scheduling)
    catalog = builder.render_tool_catalog()

    rule = render_scheduling_rule(True)
    if not show_scheduling:
        assert "Effect:" not in catalog
        assert rule not in catalog
        return
    lines = catalog.splitlines()
    assert lines[0] == rule
    assert catalog.count(rule) == 1
    assert "    Effect: read_only; may run at the same time as adjacent calls." in lines
    assert (
        "    Effect: mutating; runs by itself, after the calls before it in the turn,"
        " still in that turn." in lines
    )
    assert catalog.count("Effect:") == 2


@pytest.mark.parametrize("value", ["false", "true", 1, 0, "", [], 1.0])
def test_the_time_line_switch_refuses_anything_but_a_bool_or_none(
    builder: PromptBuilder, value: object
) -> None:
    with pytest.raises(ConfigurationError, match=type(value).__name__):
        builder.temporal_context = value  # type: ignore[assignment]
    assert builder.temporal_context is None


def test_the_time_line_switch_survives_clone_and_content_round_trip(
    builder: PromptBuilder,
) -> None:
    from fairlib.core.prompts.models import PromptContent

    for value in (True, False, None):
        builder.temporal_context = value
        assert builder.clone().temporal_context is value
        fresh = PromptContent.from_builder(builder).apply_to(PromptBuilder())
        assert fresh.temporal_context is value
