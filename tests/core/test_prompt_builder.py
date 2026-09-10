"""Tests for PromptBuilder assembly of the system prompt.

These replace the ad-hoc main-guard demonstration that used to live at
the bottom of fairlib/core/prompts.py. The demo built a prompt from a role, a tool registry,
and some hand-added items and printed it; here we build the same shape and assert on the
rendered string, so the behaviour runs in CI instead of only when someone runs the module.
"""

import pytest
from pydantic import BaseModel, Field

from fairlib.core.errors import ConfigurationError
from fairlib.core.interfaces.tools import (
    AbstractTool,
    SideEffect,
    StringInput,
    TextResult,
    ToolOutput,
)
from fairlib.core.message import Message
from fairlib.core.prompts import (
    Example,
    FormatInstruction,
    History,
    PromptBuilder,
    RoleDefinition,
)
from fairlib.modules.action.tools.registry import ToolRegistry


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

    async def acall(self, tool_input: StringInput) -> ToolOutput:
        return TextResult(result=f"echo: {tool_input.input}")


@pytest.fixture
def builder() -> PromptBuilder:
    """A builder populated the way the old prompts.py demo populated it."""
    registry = ToolRegistry()
    registry.register_tool(_EchoTool())
    registry.register_tool(
        _EchoTool("weather_tool", "Gets the current weather for a city.")
    )

    b = PromptBuilder()
    b.role_definition = RoleDefinition("You are a helpful AI assistant.")
    b.add_tool_registry(registry)
    b.format_instructions.append(
        FormatInstruction("Your response must contain a 'Thought' and an 'Action'.")
    )
    b.examples.append(
        Example(
            'User: What is 2+2?\nAction: {"tool_name": "echo_tool", "tool_input": "2+2"}'
        )
    )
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

        async def acall(self, tool_input):  # pragma: no cover - not invoked here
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
        # A nested model is expanded one level so the model sees the shape.
        origin: _Point = Field(description="a nested point")
        # A list of nested models combines both: array of an expanded object.
        path: List[_Point] = Field(default_factory=list, description="a route")
        # An optional nested model still expands; requiredness is separate.
        anchor: Optional[_Point] = Field(default=None, description="optional point")

    catalog = _catalog_for(_DeepInput)
    assert "flags (array of one of 'on', 'off', optional): toggles" in catalog
    assert "picks (array of one of 'alpha', 'beta', optional): choices" in catalog
    assert (
        "origin (object {x (integer), y (integer)}, required): a nested point"
        in catalog
    )
    assert (
        "path (array of object {x (integer), y (integer)}, optional): a route"
        in catalog
    )
    assert (
        "anchor (object {x (integer), y (integer)}, optional): optional point"
        in catalog
    )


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
    assert "where (object {x (integer), y (integer)}, required): a nested point" in hint
    # And a concrete, parseable example call follows, with the right shapes:
    assert "Example call:" in hint
    example = json.loads(hint.split("Example call:", 1)[1].strip())
    assert example["where"] == {"x": 0, "y": 0}  # nested model expanded
    assert example["mode"] == "fast"  # first literal choice
    assert example["pick"] == "alpha"  # first enum value
    assert example["tags"] == ["work"]  # one-element array of first literal


def test_tool_catalog_bounds_nested_model_depth() -> None:
    # Expansion stops after one level so a deep tree cannot blow up the line:
    # the second-level model renders as its bare name, not its fields.
    class _Inner(BaseModel):
        deep: int = Field(description="deep value")

    class _Middle(BaseModel):
        inner: _Inner = Field(description="the inner model")

    class _OuterInput(BaseModel):
        mid: _Middle = Field(description="the middle model")

    catalog = _catalog_for(_OuterInput)
    # One level expands (mid -> its inner field); the next level stops at the name.
    assert "mid (object {inner (_Inner)}, required): the middle model" in catalog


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
    convo = [Message("user", "Hello there!"), Message("assistant", "Hi!")]
    builder.history = History(convo)
    assert "Hello there!" not in builder.build_system_prompt_string()
    messages = builder.build_message_list(convo, "What is the capital of France?")
    assert messages[0].role == "system"
    assert any(m.content == "Hello there!" for m in messages)
    assert any(m.content == "What is the capital of France?" for m in messages)


def test_repeated_user_input_is_not_dropped(builder: PromptBuilder) -> None:
    # A user repeating an earlier message verbatim ("yes", "ok") is a NEW
    # turn: only the LAST history entry (the validator path's pre-committed
    # user turn) suppresses the append. Matching anywhere in history would
    # invoke the model with no current user turn.
    history = [
        Message(role="user", content="yes"),
        Message(role="assistant", content="Great, done."),
    ]
    messages = builder.build_message_list(history, "yes")
    user_turns = [m for m in messages if m.role == "user" and m.content == "yes"]
    assert len(user_turns) == 2
    assert messages[-1].role == "user" and messages[-1].content == "yes"


def test_precommitted_last_user_turn_is_not_duplicated(builder: PromptBuilder) -> None:
    # The validator path commits the user turn before building; the builder
    # must not append it a second time.
    history = [
        Message(role="assistant", content="Earlier answer."),
        Message(role="user", content="What is 2+2?"),
    ]
    messages = builder.build_message_list(history, "What is 2+2?")
    user_turns = [
        m for m in messages if m.role == "user" and m.content == "What is 2+2?"
    ]
    assert len(user_turns) == 1


def test_system_prompt_bytes_stable_across_renders(builder: PromptBuilder) -> None:
    # The date section renders a human-readable date line, stable within a
    # day: per-call timestamp bytes would defeat provider prompt caching.
    first = builder.build_system_prompt_string()
    second = builder.build_system_prompt_string()
    assert first == second
    assert "timestamp" not in first
    assert "{'current_date'" not in first


def test_date_context_none_disables_the_section(builder: PromptBuilder) -> None:
    builder.date_context = None
    assert "Current Date Information" not in builder.build_system_prompt_string()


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
    b.set_example("add", "one")
    b.set_example("multiply", "two")
    assert [(ex.name, ex.text) for ex in b.examples] == [
        ("add", "one"),
        ("multiply", "two"),
    ]


def test_removing_a_named_entry_drops_only_that_entry() -> None:
    b = PromptBuilder()
    b.set_example("add", "one")
    b.set_example("multiply", "two")
    b.set_format_instruction("tone", "Be brief.")
    b.remove_example("add")
    b.remove_format_instruction("tone")
    assert [ex.text for ex in b.examples] == ["two"]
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
        b.set_example(name, "text")


def test_names_never_render() -> None:
    plain, named = PromptBuilder(), PromptBuilder()
    plain.format_instructions.append(FormatInstruction("Be brief."))
    plain.examples.append(Example("an example"))
    named.set_format_instruction("tone", "Be brief.")
    named.set_example("sample", "an example")
    assert named.build_system_prompt_string(
        include_date_context=False
    ) == plain.build_system_prompt_string(include_date_context=False)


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

    class _LegacyExample(Example):
        def __init__(self, text):
            self.text = text

    b = PromptBuilder()
    b.format_instructions.append(_LegacyInstruction("rule"))
    b.examples.append(_LegacyExample("sample"))
    b.check_names()
    content = PromptContent.from_builder(b)
    assert content.format_instructions == ["rule"]
    assert content.examples == ["sample"]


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
    b.examples.append(Example("x", name=_HostileName("sample")))
    b.check_names()
    with pytest.raises(ConfigurationError, match="'tone'"):
        b.check_names(reserved={"tone"})
    b.set_format_instruction(_HostileName("tone"), "b")
    assert [(fi.name, fi.text) for fi in b.format_instructions] == [("tone", "b")]
    assert type(PromptContent.from_builder(b).examples[0].name) is str
    b.remove_example(_HostileName("sample"))
    assert b.examples == []


def test_repeated_str_subclass_names_are_refused_typed() -> None:
    b = PromptBuilder()
    b.examples.append(Example("x", name=_HostileName("sample")))
    b.examples.append(Example("y", name=_HostileName("sample")))
    with pytest.raises(ConfigurationError, match="'sample'"):
        b.check_names()


def test_a_name_that_is_not_a_string_is_refused_typed() -> None:
    b = PromptBuilder()
    b.format_instructions.append(FormatInstruction("a", name=5))
    with pytest.raises(ConfigurationError, match="must be a string; got int"):
        b.check_names()
    with pytest.raises(ConfigurationError, match="non-empty string; got int"):
        b.set_example(5, "x")
