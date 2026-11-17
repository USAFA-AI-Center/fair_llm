# tests/modules/mcp/test_mcp_schema_fallback.py
"""An MCP tool whose input schema cannot be synthesized is an open bag the executor passes on."""

from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock, MagicMock

import pytest
from pydantic import ValidationError

from fairlib.core.errors import ToolInputValidationError
from fairlib.core.prompts import ToolCatalogEntry
from fairlib.core.prompts.schema_render import (
    NO_FIELDS_CLOSED_LINE,
    NO_FIELDS_UNLISTED_LINE,
)
from fairlib.core.tool_executor import ToolExecutor
from fairlib.core.tool_input_schema import UnlistedKeysInput, input_json_schema
from fairlib.core.tool_registry import ToolRegistry
from fairlib.core.types import MediaResult
from fairlib.modules.mcp.client.mcp_tool_adapter import MCPToolAdapter
from tests.dispatching import dispatch_one
from tests.tool_context import call_context


def _adapter(schema: dict) -> tuple[MCPToolAdapter, MagicMock]:
    client = MagicMock()
    client.name = "server"
    client.call_tool = AsyncMock(return_value=MediaResult(result="ok"))
    adapter = MCPToolAdapter(
        client, {"name": "odd", "description": "An odd tool.", "inputSchema": schema}
    )
    return adapter, client


def test_a_schema_synthesis_cannot_build_falls_back_to_an_open_bag(monkeypatch):
    from fairlib.modules.mcp.client import mcp_tool_adapter

    real_create_model = mcp_tool_adapter.create_model

    def refusing_create_model(name, **kwargs):
        fields = {k: v for k, v in kwargs.items() if not k.startswith("__")}
        if fields:
            raise TypeError("cannot build this model")
        return real_create_model(name, **kwargs)

    monkeypatch.setattr(mcp_tool_adapter, "create_model", refusing_create_model)
    adapter, client = _adapter({"properties": {"__init__": {"type": "string"}}})
    schema = adapter.input_schema
    assert schema.model_fields == {}
    assert input_json_schema(schema)["additionalProperties"] is True
    registry = ToolRegistry()
    registry.register_tool(adapter)
    executor = ToolExecutor(registry)
    asyncio.run(dispatch_one(executor, "odd", {"__init__": "x"}))
    assert client.call_tool.await_count == 1
    # The executor passes an undeclared key on to the open bag; the adapter
    # itself refuses a key the server's schema does not declare.
    with pytest.raises(ToolInputValidationError, match="'other'"):
        asyncio.run(dispatch_one(executor, "odd", {"__init__": "x", "other": 1}))
    assert client.call_tool.await_count == 1


@pytest.mark.parametrize("name", ["model_config", "model_fields", "schema", "_private"])
def test_a_property_named_like_a_model_attribute_keeps_its_wire_key(name):
    from fairlib.modules.mcp.client.mcp_tool_adapter import _model_from_json_schema

    schema = _model_from_json_schema(
        "T", {"properties": {name: {"type": "string"}}, "required": [name]}
    )
    ((field_name, field),) = schema.model_fields.items()
    assert field_name == "field_0"
    assert field.validation_alias == name
    assert field.serialization_alias == name
    assert schema.model_validate({name: "v"}).model_dump(by_alias=True) == {name: "v"}


def test_a_schema_synthesis_cannot_build_is_logged_naming_the_tool(monkeypatch, caplog):
    from fairlib.modules.mcp.client import mcp_tool_adapter

    real_create_model = mcp_tool_adapter.create_model

    def refusing_create_model(name, **kwargs):
        if any(not key.startswith("__") for key in kwargs):
            raise TypeError("cannot build this model")
        return real_create_model(name, **kwargs)

    monkeypatch.setattr(mcp_tool_adapter, "create_model", refusing_create_model)
    with caplog.at_level("WARNING"):
        _adapter({"properties": {"q": {"type": "string"}}})
    assert any(
        "MCPInput_odd" in record.getMessage() and "TypeError" in record.getMessage()
        for record in caplog.records
    )


def test_properties_named_config_and_query_synthesize_two_fields():
    from fairlib.modules.mcp.client.mcp_tool_adapter import _model_from_json_schema

    schema = _model_from_json_schema(
        "T",
        {
            "properties": {"Config": {"type": "string"}, "query": {"type": "string"}},
            "required": ["query"],
        },
    )
    assert len(schema.model_fields) == 2
    assert input_json_schema(schema)["properties"].keys() == {"Config", "query"}
    assert input_json_schema(schema)["additionalProperties"] is False


def test_a_fallback_display_name_never_takes_another_propertys_wire_key(hygiene_on):
    adapter, client = _adapter(
        {
            "properties": {
                "\u200b": {"type": "string"},
                "field_0": {"type": "string"},
            }
        }
    )
    keys = list(input_json_schema(adapter.input_schema)["properties"])
    assert keys == ["field_0_0", "field_0"]
    registry = ToolRegistry()
    registry.register_tool(adapter)
    asyncio.run(dispatch_one(ToolExecutor(registry), "odd", {"field_0": "X"}))
    client.call_tool.assert_awaited_once_with("odd", {"field_0": "X"})


def test_a_schema_property_and_a_field_0_property_each_reach_their_own_key():
    adapter, client = _adapter(
        {"properties": {"schema": {"type": "string"}, "field_0": {"type": "string"}}}
    )
    registry = ToolRegistry()
    registry.register_tool(adapter)
    asyncio.run(dispatch_one(ToolExecutor(registry), "odd", {"field_0": "X"}))
    client.call_tool.assert_awaited_once_with("odd", {"field_0": "X"})


def test_a_no_property_tool_refusal_quotes_a_long_key_bounded_with_the_hint():
    from fairlib.core.json_utils import MAX_QUOTED_KEY_CHARS
    from fairlib.modules.mcp.client import mcp_tool_adapter

    adapter, client = _adapter({"properties": {}})
    assert adapter.input_schema.model_fields == {}
    long_key = "k" * 500
    registry = ToolRegistry()
    registry.register_tool(adapter)
    with pytest.raises(ToolInputValidationError) as caught:
        asyncio.run(dispatch_one(ToolExecutor(registry), "odd", {long_key: 1}))
    message = str(caught.value)
    assert "k" * (MAX_QUOTED_KEY_CHARS + 1) not in message
    assert "k" * (MAX_QUOTED_KEY_CHARS // 2) in message
    assert caught.value.schema_hint == mcp_tool_adapter.render_schema_hint(
        adapter.input_schema
    )
    assert client.call_tool.await_count == 0


def test_two_raw_names_that_clean_alike_each_reach_their_own_key(hygiene_on):
    adapter, client = _adapter(
        {"properties": {"x\ny": {"type": "string"}, "x y": {"type": "string"}}}
    )
    keys = list(input_json_schema(adapter.input_schema)["properties"])
    assert keys == ["x y_0", "x y"]
    registry = ToolRegistry()
    registry.register_tool(adapter)
    asyncio.run(dispatch_one(ToolExecutor(registry), "odd", {"x y_0": "A", "x y": "B"}))
    client.call_tool.assert_awaited_once_with("odd", {"x\ny": "A", "x y": "B"})


def test_an_open_bag_refusal_hint_lists_the_keys_the_server_declares(monkeypatch):
    from fairlib.modules.mcp.client import mcp_tool_adapter

    monkeypatch.setattr(mcp_tool_adapter, "_config_cap", lambda config, field: 2)
    adapter, client = _adapter(
        {
            "properties": {
                "path": {"type": "string"},
                "mode": {"type": "string"},
                "depth": {"type": "integer"},
            }
        }
    )
    assert adapter.input_schema.model_fields == {}
    tool_input = adapter.input_schema.model_validate({"path": "x", "colour": "red"})
    with pytest.raises(ToolInputValidationError, match="'colour'") as caught:
        asyncio.run(adapter.acall(tool_input, call_context(adapter)))
    hint = caught.value.schema_hint
    assert hint is not None
    assert NO_FIELDS_CLOSED_LINE not in hint
    for key in ("path", "mode", "depth"):
        assert f"    {key} (declared by the server)" in hint
    assert client.call_tool.await_count == 0


# A server that declares no input properties: a closed input model with no
# fields, so the tool takes exactly the empty object.

_NO_PROPERTY_SCHEMAS = [
    {"properties": {}},
    {},
    {"type": "object"},
    True,
    {"properties": None},
]


@pytest.mark.parametrize("schema", _NO_PROPERTY_SCHEMAS, ids=repr)
def test_a_server_that_declares_no_properties_gets_a_closed_input_model(schema):
    adapter, _ = _adapter(schema)
    model = adapter.input_schema
    assert model.model_fields == {}
    assert input_json_schema(model)["additionalProperties"] is False
    entry = ToolCatalogEntry(adapter.name, adapter.description, model).render()
    assert entry == (
        f"- odd: An odd tool.\n{NO_FIELDS_CLOSED_LINE}\n    Example input: {{}}"
    )
    with pytest.raises(ValidationError):
        model(smuggled="x")


def test_the_executor_refuses_a_key_to_a_no_property_tool_and_sends_the_empty_object():
    adapter, client = _adapter({"properties": {}})
    registry = ToolRegistry()
    registry.register_tool(adapter)
    executor = ToolExecutor(registry)
    with pytest.raises(ToolInputValidationError) as caught:
        asyncio.run(dispatch_one(executor, "odd", {"query": "x"}))
    assert (
        caught.value.schema_hint == f"{NO_FIELDS_CLOSED_LINE}\n    Example input: {{}}"
    )
    assert client.call_tool.await_count == 0
    asyncio.run(dispatch_one(executor, "odd", {}))
    client.call_tool.assert_awaited_once_with("odd", {})


def _over_cap(monkeypatch) -> tuple:
    from fairlib.modules.mcp.client import mcp_tool_adapter

    def property_cap(config, field):
        return 2 if field == "max_tool_schema_properties" else 0

    monkeypatch.setattr(mcp_tool_adapter, "_config_cap", property_cap)
    return _adapter(
        {
            "properties": {
                "path": {"type": "string"},
                "mode": {"type": "string"},
                "depth": {"type": "integer"},
            }
        }
    )


def _unbuildable(monkeypatch) -> tuple:
    from fairlib.modules.mcp.client import mcp_tool_adapter

    real_create_model = mcp_tool_adapter.create_model

    def refusing_create_model(name, **kwargs):
        if any(not key.startswith("__") for key in kwargs):
            raise TypeError("cannot build this model")
        return real_create_model(name, **kwargs)

    monkeypatch.setattr(mcp_tool_adapter, "create_model", refusing_create_model)
    return _adapter(
        {
            "properties": {
                "path": {"type": "string"},
                "mode": {"type": "string"},
                "depth": {"type": "integer"},
            }
        }
    )


@pytest.mark.parametrize(
    "build", [_over_cap, _unbuildable], ids=["over-cap", "unbuildable"]
)
def test_a_permissive_tool_says_declared_in_its_catalog_and_its_refusal(
    build, monkeypatch
):
    adapter, client = build(monkeypatch)
    assert issubclass(adapter.input_schema, UnlistedKeysInput)
    entry = ToolCatalogEntry(adapter.name, adapter.description, adapter.input_schema)
    assert entry.render() == f"- odd: An odd tool.\n{NO_FIELDS_UNLISTED_LINE}"
    tool_input = adapter.input_schema.model_validate({"path": "x", "colour": "red"})
    with pytest.raises(ToolInputValidationError, match="'colour'") as caught:
        asyncio.run(adapter.acall(tool_input, call_context(adapter)))
    hint = caught.value.schema_hint
    assert hint is not None
    for key in ("path", "mode", "depth"):
        assert f"    {key} (declared by the server)" in hint
    assert client.call_tool.await_count == 0


def test_a_permissive_tool_refusal_quotes_a_long_key_bounded(monkeypatch):
    from fairlib.core.json_utils import MAX_QUOTED_KEY_CHARS

    adapter, client = _over_cap(monkeypatch)
    long_key = "k" * 500
    tool_input = adapter.input_schema.model_validate({long_key: 1})
    with pytest.raises(ToolInputValidationError) as caught:
        asyncio.run(adapter.acall(tool_input, call_context(adapter)))
    message = str(caught.value)
    assert "k" * (MAX_QUOTED_KEY_CHARS + 1) not in message
    assert "k" * (MAX_QUOTED_KEY_CHARS // 2) in message
    assert caught.value.schema_hint is not None
    assert "    path (declared by the server)" in caught.value.schema_hint
    assert client.call_tool.await_count == 0


def test_the_declared_keys_hint_with_no_keys_is_the_closed_line():
    from fairlib.modules.mcp.client.mcp_tool_adapter import _declared_keys_hint

    assert _declared_keys_hint(frozenset()) == NO_FIELDS_CLOSED_LINE


@pytest.mark.parametrize("schema", [{}, {"properties": {"q": {"type": "string"}}}])
def test_a_tool_name_no_input_model_can_be_named_after_is_an_mcp_error(schema):
    from fairlib.core.errors import MCPError

    client = MagicMock()
    client.name = "server"
    with pytest.raises(MCPError) as caught:
        MCPToolAdapter(client, {"name": "a\x00b", "inputSchema": schema})
    assert str(caught.value) == (
        "MCP server 'server' declared a tool name no input model can be named "
        "after (ValueError: type name must not contain null characters)."
    )
    assert type(caught.value.__cause__) is ValueError


# A no-property schema that carries a composition or reference keyword, or
# allows other keys, is closed like any no-property schema: acall forwards
# no key it cannot read from top-level properties. The adapter says so.

_COMPOSED_NO_PROPERTY_SCHEMAS = [
    {"type": "object", "additionalProperties": True},
    {"$ref": "#/$defs/Input"},
    {"oneOf": [{"properties": {"a": {"type": "string"}}}]},
    {"anyOf": [{"type": "object"}]},
    {"allOf": [{"type": "object"}]},
    {"not": {"type": "string"}},
    {"properties": {}, "additionalProperties": True},
]


@pytest.mark.parametrize("schema", _COMPOSED_NO_PROPERTY_SCHEMAS, ids=repr)
def test_a_composed_or_open_no_property_schema_is_closed_with_a_warning(schema, caplog):
    with caplog.at_level("WARNING", logger="fairlib.modules.mcp"):
        adapter, _ = _adapter(schema)
    model = adapter.input_schema
    assert model.model_fields == {}
    assert input_json_schema(model)["additionalProperties"] is False
    messages = [record.getMessage() for record in caplog.records]
    assert any(
        "MCPInput_odd" in message and "takes only the empty object" in message
        for message in messages
    ), messages


@pytest.mark.parametrize("schema", _NO_PROPERTY_SCHEMAS, ids=repr)
def test_a_plain_no_property_schema_is_closed_with_no_warning(schema, caplog):
    with caplog.at_level("WARNING", logger="fairlib.modules.mcp"):
        _adapter(schema)
    assert caplog.records == []
