# tests/core/test_catalog_example_call.py
"""A catalog entry's directive no-field line and the example renderer seam of render_schema_hint."""

from __future__ import annotations

import importlib
import json
from typing import Any, Callable, List, Tuple
from unittest.mock import AsyncMock, MagicMock

import pytest
from pydantic import BaseModel, ConfigDict, Field

from fairlib.core.errors import ConfigurationError, FairlibError
from fairlib.core.prompts import (
    PromptBuilder,
    ToolCatalogEntry,
    render_schema_example,
    render_schema_fields,
    render_schema_hint,
)
from fairlib.core.prompts.schema_render import (
    NO_FIELDS_CLOSED_LINE,
    NO_FIELDS_OPEN_LINE,
    NO_FIELDS_UNLISTED_LINE,
)
from fairlib.core.tool_input_schema import FinalAnswerInput, UnlistedKeysInput
from fairlib.core.tool_registry import ToolRegistry
from fairlib.core.types import MediaResult
from fairlib.modules.planning.key_value_reply import key_value_example_call
from fairlib.modules.planning.react_planner import _json_example_call
from tests.core.test_prompt_builder import _SHIPPED_HINTS


class _Country(BaseModel):
    country: str = Field(description="The country to look up.")


class _Closed(BaseModel):
    model_config = ConfigDict(extra="forbid")


class _Open(BaseModel):
    model_config = ConfigDict(extra="allow")


class _Unlisted(UnlistedKeysInput):
    pass


# The directive lines.


def test_the_directive_lines_are_the_ruled_text() -> None:
    assert NO_FIELDS_CLOSED_LINE == (
        "    Input: none; send the empty object {} as its tool_input."
    )
    assert NO_FIELDS_OPEN_LINE == "    Input: the tool did not define fields."
    assert NO_FIELDS_UNLISTED_LINE == (
        "    Input: the tool declared fields that are not listed here."
    )


@pytest.mark.parametrize(
    ("schema", "line"),
    [
        (_Closed, NO_FIELDS_CLOSED_LINE),
        (_Open, NO_FIELDS_OPEN_LINE),
        (_Unlisted, NO_FIELDS_UNLISTED_LINE),
    ],
)
def test_a_schema_with_no_fields_renders_its_directive_field_line(schema, line) -> None:
    assert render_schema_fields(schema) == line


class _HalfDescribed(BaseModel):
    country: str = Field(description="The country to look up.")
    year: int


def test_a_field_line_carries_a_description_only_when_the_field_has_one() -> None:
    assert render_schema_fields(_HalfDescribed) == (
        "    country (string, required): The country to look up.\n"
        "    year (integer, required)"
    )


@pytest.mark.parametrize(
    ("schema", "hint"),
    [
        (_Closed, NO_FIELDS_CLOSED_LINE + "\n    Example input: {}"),
        (_Open, NO_FIELDS_OPEN_LINE),
        (_Unlisted, NO_FIELDS_UNLISTED_LINE),
    ],
)
def test_only_the_closed_no_field_hint_shows_an_example(schema, hint) -> None:
    assert render_schema_hint(schema) == hint


def test_only_the_unlisted_line_says_declared() -> None:
    assert "declared" not in NO_FIELDS_CLOSED_LINE
    assert "declared" not in NO_FIELDS_OPEN_LINE
    assert "declared" not in render_schema_hint(_Open)
    assert "declared" in NO_FIELDS_UNLISTED_LINE


# The example renderer seam.


def _recording(result: Callable[[str, str], str]) -> Tuple[Callable, List[tuple]]:
    calls: List[tuple] = []

    def renderer(name: str, input_text: str) -> str:
        calls.append((name, input_text))
        return result(name, input_text)

    return renderer, calls


def test_the_renderer_gets_the_tool_name_and_the_example_text() -> None:
    renderer, calls = _recording(lambda name, text: f"<{name}> {text}")
    hint = render_schema_hint(_Country, tool_name="lookup", example_call=renderer)
    assert calls == [("lookup", render_schema_example(_Country))]
    assert hint == (
        "    country (string, required): The country to look up.\n"
        '    Example call: <lookup> {"country": "[country]"}'
    )


def test_the_renderer_gets_the_empty_object_for_a_closed_no_field_schema() -> None:
    renderer, calls = _recording(lambda name, text: f"<{name}> {text}")
    hint = render_schema_hint(_Closed, tool_name="clock", example_call=renderer)
    assert calls == [("clock", "{}")]
    assert hint == NO_FIELDS_CLOSED_LINE + "\n    Example call: <clock> {}"


@pytest.mark.parametrize("schema", [_Open, _Unlisted])
def test_the_renderer_is_never_called_for_an_open_no_field_schema(schema) -> None:
    renderer, calls = _recording(lambda name, text: text)
    hint = render_schema_hint(schema, tool_name="bag", example_call=renderer)
    assert calls == []
    assert hint == render_schema_fields(schema)


def test_a_call_of_several_lines_is_indented_under_the_label() -> None:
    renderer, _ = _recording(lambda name, text: f"first\nsecond {text}\nthird")
    hint = render_schema_hint(_Country, tool_name="lookup", example_call=renderer)
    assert hint.split("\n")[1:] == [
        "    Example call:",
        "        first",
        '        second {"country": "[country]"}',
        "        third",
    ]


def test_the_shipped_composers_return_the_call_text_only() -> None:
    assert _json_example_call("t", "{}") == '{"tool_name": "t", "tool_input": {}}'
    assert key_value_example_call("t", "{}") == "tool_name: t\ntool_input: {}"


def test_with_no_renderer_the_hint_shows_the_input_object_alone() -> None:
    assert render_schema_hint(_Country) == (
        "    country (string, required): The country to look up.\n"
        '    Example input: {"country": "[country]"}'
    )


# The private call composers through the seam, byte for byte.

_COMPOSED = [
    (
        _json_example_call,
        _Country,
        "    country (string, required): The country to look up.\n"
        '    Example call: {"tool_name": "tool", "tool_input": {"country": "[country]"}}',
    ),
    (
        _json_example_call,
        _Closed,
        NO_FIELDS_CLOSED_LINE
        + '\n    Example call: {"tool_name": "tool", "tool_input": {}}',
    ),
    (_json_example_call, _Open, NO_FIELDS_OPEN_LINE),
    (
        _json_example_call,
        FinalAnswerInput,
        "    text (string, required): The complete answer for the user.\n"
        '    Example call: {"tool_name": "tool", "tool_input": {"text": "[text]"}}',
    ),
    (
        key_value_example_call,
        _Country,
        "    country (string, required): The country to look up.\n"
        "    Example call:\n"
        "        tool_name: tool\n"
        '        tool_input: {"country": "[country]"}',
    ),
    (
        key_value_example_call,
        _Closed,
        NO_FIELDS_CLOSED_LINE
        + "\n    Example call:\n        tool_name: tool\n        tool_input: {}",
    ),
    (key_value_example_call, _Open, NO_FIELDS_OPEN_LINE),
    (
        key_value_example_call,
        FinalAnswerInput,
        "    text (string, required): The complete answer for the user.\n"
        "    Example call:\n"
        "        tool_name: tool\n"
        '        tool_input: {"text": "[text]"}',
    ),
]


@pytest.mark.parametrize(("composer", "schema", "hint"), _COMPOSED)
def test_a_composer_renders_the_whole_call_through_the_seam(
    composer, schema, hint
) -> None:
    assert render_schema_hint(schema, tool_name="tool", example_call=composer) == hint


def _json_call(hint: str) -> Any:
    last = hint.split("\n")[-1]
    prefix = "    Example call: "
    assert last.startswith(prefix)
    return json.loads(last[len(prefix) :])


@pytest.mark.parametrize(("module", "name"), sorted(_SHIPPED_HINTS))
def test_every_shipped_schema_renders_a_json_call_of_its_own_example(
    module, name
) -> None:
    schema = getattr(importlib.import_module(module), name)
    hint = render_schema_hint(schema, tool_name=name, example_call=_json_example_call)
    assert _json_call(hint) == {
        "tool_name": name,
        "tool_input": json.loads(render_schema_example(schema)),
    }


@pytest.mark.parametrize(
    "name", ['say "hi"', "back\\slash", "caf\u00e9_\u65e5\u672c"], ids=repr
)
def test_a_json_call_reads_back_the_name_it_was_given(name) -> None:
    hint = render_schema_hint(_Country, tool_name=name, example_call=_json_example_call)
    assert _json_call(hint)["tool_name"] == name


def test_a_catalog_entry_calls_its_own_tool() -> None:
    entry = ToolCatalogEntry(
        "lookup_capital",
        "Returns the capital city of a country.",
        _Country,
        example_call=_json_example_call,
    )
    assert entry.render() == (
        "- lookup_capital: Returns the capital city of a country.\n"
        "    country (string, required): The country to look up.\n"
        '    Example call: {"tool_name": "lookup_capital", "tool_input": '
        '{"country": "[country]"}}'
    )


def test_an_mcp_tool_entry_calls_the_name_it_is_registered_under() -> None:
    from fairlib.modules.mcp.client.mcp_tool_adapter import MCPToolAdapter

    client = MagicMock()
    client.name = "server"
    client.call_tool = AsyncMock(return_value=MediaResult(result="ok"))
    adapter = MCPToolAdapter(
        client,
        {
            "name": "search",
            "description": "Searches.",
            "inputSchema": {
                "properties": {"query": {"type": "string"}},
                "required": ["query"],
            },
        },
        name_prefix="mcp_server_",
    )
    registry = ToolRegistry()
    registry.register_tool(adapter)
    builder = PromptBuilder()
    builder.add_tool_registry(registry, example_call=_json_example_call)
    (entry,) = builder.tool_instructions
    assert _json_call(entry.render()) == {
        "tool_name": "mcp_server_search",
        "tool_input": {"query": "[query]"},
    }


# The seam's refusals.


def test_a_renderer_without_a_tool_name_is_refused() -> None:
    with pytest.raises(ConfigurationError, match="tool name"):
        render_schema_hint(_Country, example_call=_json_example_call)


def test_a_tool_name_without_a_renderer_is_refused_naming_the_tool() -> None:
    with pytest.raises(ConfigurationError, match="'lookup'"):
        render_schema_hint(_Country, tool_name="lookup")


def test_a_tool_name_that_is_not_text_is_refused() -> None:
    with pytest.raises(ConfigurationError, match="int"):
        render_schema_hint(_Country, tool_name=7, example_call=_json_example_call)  # pyright: ignore[reportArgumentType]


def test_a_renderer_that_is_not_callable_is_refused_by_the_hint() -> None:
    with pytest.raises(ConfigurationError, match="'lookup'"):
        render_schema_hint(_Country, tool_name="lookup", example_call="Example call")  # pyright: ignore[reportArgumentType]


def test_a_renderer_that_is_not_callable_is_refused_by_the_entry() -> None:
    with pytest.raises(ConfigurationError, match="'lookup'"):
        ToolCatalogEntry("lookup", "Looks up.", _Country, example_call=42)  # pyright: ignore[reportArgumentType]


def test_a_renderer_that_is_not_callable_is_refused_by_add_tool_registry() -> None:
    with pytest.raises(ConfigurationError, match="callable"):
        PromptBuilder().add_tool_registry(ToolRegistry(), example_call=42)  # pyright: ignore[reportArgumentType]


class _Text(str):
    pass


@pytest.mark.parametrize(
    "result",
    [None, b'{"country": "[country]"}', _Text('{"country": "[country]"}')],
    ids=["none", "bytes", "str-subclass"],
)
def test_a_renderer_result_that_is_not_exact_text_is_refused(result) -> None:
    with pytest.raises(ConfigurationError, match="'lookup'"):
        render_schema_hint(
            _Country, tool_name="lookup", example_call=lambda name, text: result
        )


def test_a_renderer_result_that_drops_the_input_text_is_refused() -> None:
    with pytest.raises(ConfigurationError, match="'lookup'"):
        render_schema_hint(
            _Country,
            tool_name="lookup",
            example_call=lambda name, text: f"CALL {name}",
        )


@pytest.mark.parametrize("raised", [RuntimeError("broke"), ValueError("bad value")])
def test_a_renderer_that_raises_is_refused_naming_the_tool_and_the_error(
    raised,
) -> None:
    def renderer(name: str, text: str) -> str:
        raise raised

    with pytest.raises(ConfigurationError) as caught:
        render_schema_hint(_Country, tool_name="lookup", example_call=renderer)
    message = str(caught.value)
    assert "'lookup'" in message
    assert type(raised).__name__ in message
    assert str(raised) in message
    assert caught.value.__cause__ is raised


def test_a_fairlib_error_from_the_renderer_passes_unchanged() -> None:
    error = FairlibError("the renderer's own refusal")

    def renderer(name: str, text: str) -> str:
        raise error

    with pytest.raises(FairlibError) as caught:
        render_schema_hint(_Country, tool_name="lookup", example_call=renderer)
    assert caught.value is error
