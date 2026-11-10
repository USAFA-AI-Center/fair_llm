# <NOT_REVIEWED>
# tests/core/test_mcp_specs.py
"""fairlib.core.mcp_specs: the MCP prompt and resource specs refuse a bad value when built."""

from typing import Any, Dict

import pytest

from fairlib.core.errors import ConfigurationError
from fairlib.core.mcp_specs import MCPPromptArgument, MCPPromptSpec, MCPResourceSpec


def _prompt(**overrides: Any) -> MCPPromptSpec:
    fields: Dict[str, Any] = {
        "name": "greet",
        "description": "Greets.",
        "messages": (("user", "Hello {who}."), ("assistant", "Hi.")),
        "arguments": (MCPPromptArgument(name="who", required=True),),
    }
    fields.update(overrides)
    return MCPPromptSpec(**fields)


def _resource(**overrides: Any) -> MCPResourceSpec:
    fields: Dict[str, Any] = {
        "uri": "fairlib://policy/grading",
        "name": "grading",
        "text": "Grade fairly.",
    }
    fields.update(overrides)
    return MCPResourceSpec(**fields)


def test_well_formed_specs_build_and_render() -> None:
    spec = _prompt()
    assert spec.render({"who": "Ada"}) == (
        ("user", "Hello Ada."),
        ("assistant", "Hi."),
    )
    assert _resource().text == "Grade fairly."
    assert MCPPromptArgument(name="who").required is False


@pytest.mark.parametrize(
    "overrides,match",
    [
        ({"name": ""}, "MCPPromptArgument.name"),
        ({"name": 3}, "MCPPromptArgument.name"),
        ({"description": None}, "MCPPromptArgument.description"),
        ({"required": "yes"}, "MCPPromptArgument.required"),
        ({"required": 1}, "MCPPromptArgument.required"),
    ],
)
def test_a_prompt_argument_refuses_a_bad_field(
    overrides: Dict[str, Any], match: str
) -> None:
    fields: Dict[str, Any] = {"name": "who"}
    fields.update(overrides)
    with pytest.raises(ConfigurationError, match=match):
        MCPPromptArgument(**fields)


@pytest.mark.parametrize(
    "overrides,match",
    [
        ({"name": ""}, "MCPPromptSpec.name"),
        ({"name": None}, "MCPPromptSpec.name"),
        ({"description": 1}, "MCPPromptSpec.description"),
        ({"messages": [("user", "hi")]}, "MCPPromptSpec.messages"),
        ({"messages": ("user", "hi")}, r"MCPPromptSpec.messages\[0\]"),
        (
            {"messages": (("user", "hi", "extra"),)},
            r"messages\[0\] must be a \(role, text\) pair; it holds 3 items\.",
        ),
        (
            {"messages": (("user",),)},
            r"messages\[0\] must be a \(role, text\) pair; it holds 1 items\.",
        ),
        ({"messages": (["user", "hi"],)}, r"MCPPromptSpec.messages\[0\]"),
        ({"messages": (("system", "hi"),)}, "'user' or 'assistant'"),
        ({"messages": ((None, "hi"),)}, r"MCPPromptSpec.messages\[0\] role"),
        ({"messages": (("user", "hi"), ("tool", "x"))}, r"messages\[1\]"),
        ({"messages": (("user", b"hi"),)}, r"MCPPromptSpec.messages\[0\] text"),
        ({"messages": (("user", None),)}, r"MCPPromptSpec.messages\[0\] text"),
        ({"arguments": [MCPPromptArgument(name="who")]}, "MCPPromptSpec.arguments"),
        ({"arguments": ("who",)}, r"MCPPromptSpec.arguments\[0\]"),
        (
            {
                "arguments": (
                    MCPPromptArgument(name="who"),
                    MCPPromptArgument(name="who", required=True),
                )
            },
            "MCPPromptSpec.arguments names 'who' twice.",
        ),
    ],
)
def test_a_prompt_spec_refuses_a_bad_field(
    overrides: Dict[str, Any], match: str
) -> None:
    with pytest.raises(ConfigurationError, match=match):
        _prompt(**overrides)


@pytest.mark.parametrize(
    "overrides,match",
    [
        ({"uri": ""}, "MCPResourceSpec.uri"),
        ({"uri": None}, "MCPResourceSpec.uri"),
        ({"name": 2}, "MCPResourceSpec.name"),
        ({"text": b"bytes"}, "MCPResourceSpec.text"),
        ({"description": None}, "MCPResourceSpec.description"),
        ({"mime_type": None}, "MCPResourceSpec.mime_type"),
    ],
)
def test_a_resource_spec_refuses_a_bad_field(
    overrides: Dict[str, Any], match: str
) -> None:
    with pytest.raises(ConfigurationError, match=match):
        _resource(**overrides)


@pytest.mark.parametrize("template", ["Hello {who.x}.", "Hello {who[x]}.", "{0}"])
def test_a_placeholder_that_does_not_render_leaves_the_text_unchanged(
    template: str,
) -> None:
    spec = _prompt(messages=(("user", template),))
    assert spec.render({"who": "Ada"}) == (("user", template),)
