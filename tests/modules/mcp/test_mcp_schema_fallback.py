"""An MCP tool whose input schema cannot be synthesized is an open bag the executor passes on."""

from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock, MagicMock

import pytest

from fairlib.core.errors import ToolInputValidationError
from fairlib.core.interfaces.tools import accepts_undeclared_keys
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
    assert accepts_undeclared_keys(schema)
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
    assert field.alias == name
    assert schema.model_validate({name: "v"}).model_dump(by_alias=True) == {name: "v"}
