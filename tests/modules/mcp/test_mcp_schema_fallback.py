# <NOT_REVIEWED>
"""An MCP tool whose input schema cannot be synthesized is an open bag the executor passes on."""

from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock, MagicMock

import pytest

from fairlib.core.errors import ToolInputValidationError
from fairlib.core.tool_input_schema import input_json_schema
from fairlib.modules.action.executor import ToolExecutor
from fairlib.modules.action.tools.registry import ToolRegistry
from fairlib.modules.mcp.client.mcp_tool_adapter import MCPToolAdapter


def _adapter(schema: dict) -> tuple[MCPToolAdapter, MagicMock]:
    client = MagicMock()
    client.name = "server"
    client.call_tool = AsyncMock(return_value="ok")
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
    asyncio.run(executor.aexecute("odd", {"__init__": "x"}))
    assert client.call_tool.await_count == 1
    # The executor passes an undeclared key on to the open bag; the adapter
    # itself refuses a key the server's schema does not declare.
    with pytest.raises(ToolInputValidationError, match="'other'"):
        asyncio.run(executor.aexecute("odd", {"__init__": "x", "other": 1}))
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
    asyncio.run(ToolExecutor(registry).aexecute("odd", {"field_0": "X"}))
    client.call_tool.assert_awaited_once_with("odd", {"field_0": "X"})


def test_a_schema_property_and_a_field_0_property_each_reach_their_own_key():
    adapter, client = _adapter(
        {"properties": {"schema": {"type": "string"}, "field_0": {"type": "string"}}}
    )
    registry = ToolRegistry()
    registry.register_tool(adapter)
    asyncio.run(ToolExecutor(registry).aexecute("odd", {"field_0": "X"}))
    client.call_tool.assert_awaited_once_with("odd", {"field_0": "X"})


def test_an_open_bag_refusal_quotes_a_long_key_bounded_with_the_hint():
    from fairlib.core.json_utils import MAX_QUOTED_KEY_CHARS
    from fairlib.modules.mcp.client import mcp_tool_adapter

    adapter, client = _adapter({"properties": {}})
    assert adapter.input_schema.model_fields == {}
    long_key = "k" * 500
    tool_input = adapter.input_schema.model_validate({long_key: 1})
    with pytest.raises(ToolInputValidationError) as caught:
        asyncio.run(adapter.acall(tool_input))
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
    asyncio.run(ToolExecutor(registry).aexecute("odd", {"x y_0": "A", "x y": "B"}))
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
        asyncio.run(adapter.acall(tool_input))
    hint = caught.value.schema_hint
    assert "(no input)" not in hint
    for key in ("path", "mode", "depth"):
        assert f"    {key} (declared by the server)" in hint
    assert client.call_tool.await_count == 0
