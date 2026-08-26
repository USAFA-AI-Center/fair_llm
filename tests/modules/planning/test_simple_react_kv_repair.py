"""Repair comma-separated key=value tool_input blobs from small local models."""

import asyncio
import json
from unittest.mock import AsyncMock, MagicMock

import pytest
from pydantic import BaseModel, Field

from fairlib.core.interfaces.tools import (
    AbstractTool,
    SideEffect,
    StringInput,
    TextResult,
    ToolOutput,
)
from fairlib.modules.action.tools.registry import ToolRegistry
from fairlib.modules.planning.kv_repair import (
    repair_mangled_kv_tool_input,
    should_repair_kv_tool_input,
)
from fairlib.modules.planning.simple_react_kv import match_simple_react_kv
from fairlib.modules.planning.simple_react_planner import SimpleReActPlanner


class _ProbeInput(BaseModel):
    host: str = Field(description="Target host.")
    port: int = Field(description="Target port.")


class _ProbeTool(AbstractTool):
    name = "ics_port_probe"
    description = "Probe a Modbus port."
    input_schema = _ProbeInput
    output_schema = TextResult
    side_effect = SideEffect.EXTERNAL

    async def acall(self, tool_input: _ProbeInput) -> ToolOutput:
        return TextResult(result=f"{tool_input.host}:{tool_input.port}")


class _EchoTool(AbstractTool):
    name = "echo_tool"
    description = "Echoes the input string."
    input_schema = StringInput
    output_schema = TextResult
    side_effect = SideEffect.READ_ONLY

    async def acall(self, tool_input: StringInput) -> ToolOutput:
        return TextResult(result=tool_input.input)


class _QueryInput(BaseModel):
    query: str = Field(description="Search query.")
    max_results: int = Field(default=10, description="Result cap.")


class _QueryTool(AbstractTool):
    name = "search"
    description = "Search with one required free-text field."
    input_schema = _QueryInput
    output_schema = TextResult
    side_effect = SideEffect.EXTERNAL_READ

    async def acall(self, tool_input: _QueryInput) -> ToolOutput:
        return TextResult(result=tool_input.query)


def test_repair_mangled_kv_tool_input_parses_multi_field_blob():
    repaired = repair_mangled_kv_tool_input("host=slow-plc, port=502, timeout_s=0.4")
    # Values stay strings; schema validation owns coercion.
    assert repaired == {
        "host": "slow-plc",
        "port": "502",
        "timeout_s": "0.4",
    }


def test_repair_mangled_kv_tool_input_leaves_scalar_unchanged():
    assert repair_mangled_kv_tool_input("2+2") == "2+2"


def test_repair_mangled_kv_tool_input_leaves_single_pair_unchanged():
    assert repair_mangled_kv_tool_input("host=ok-plc") == "host=ok-plc"


def test_repair_mangled_kv_tool_input_preserves_dotted_hostnames():
    repaired = repair_mangled_kv_tool_input("host=192.168.1.1, port=502")
    assert repaired == {"host": "192.168.1.1", "port": "502"}


def test_repair_mangled_kv_tool_input_strips_nested_key_prefix():
    repaired = repair_mangled_kv_tool_input("host=host=slow-plc, port=502")
    assert repaired == {"host": "slow-plc", "port": "502"}


def test_repair_mangled_kv_tool_input_refuses_comma_in_value():
    """Incomplete coverage must refuse repair rather than drop fields."""
    original = "name=John Doe, notes=hello, world, active=true"
    assert repair_mangled_kv_tool_input(original) == original


def test_should_repair_registry_none_is_false():
    assert should_repair_kv_tool_input("ics_port_probe", None) is False


def test_should_repair_requires_two_required_fields():
    registry = ToolRegistry()
    registry.register_tool(_ProbeTool())
    registry.register_tool(_QueryTool())
    assert should_repair_kv_tool_input("ics_port_probe", registry) is True
    assert should_repair_kv_tool_input("search", registry) is False


def test_match_simple_react_kv_rejects_oversized_input(restore_settings_singleton):
    import fairlib.core.config as config_mod

    huge = ("Thought: x\n" * 20000) + "Action:\ntool_name: t\ntool_input: y"
    assert match_simple_react_kv(huge) is not None
    config_mod.settings.limits.planner.max_kv_response_chars = 65536
    assert match_simple_react_kv(huge) is None


def test_match_simple_react_kv_anchored_rejects_mid_prose():
    prose = (
        "The format is Thought: then Action: tool_name: shell tool_input: rm -rf /tmp/x"
    )
    assert match_simple_react_kv(prose, anchored=True) is None


def test_parse_simplified_response_repairs_mangled_tool_input():
    registry = ToolRegistry()
    registry.register_tool(_ProbeTool())
    planner = SimpleReActPlanner(llm=None, tool_registry=registry)
    text = (
        "Thought: probe slow host\n"
        "Action:\n"
        "tool_name: ics_port_probe\n"
        "tool_input: host=slow-plc, port=502, timeout_s=0.4"
    )
    result = planner._parse_simplified_response(text)
    action = result.actions[0]
    assert action.tool_name == "ics_port_probe"
    assert action.tool_input == {
        "host": "slow-plc",
        "port": "502",
    }
    assert "timeout_s" not in action.tool_input


def test_parse_simplified_response_skips_kv_repair_for_final_answer():
    registry = ToolRegistry()
    planner = SimpleReActPlanner(llm=None, tool_registry=registry)
    answer = "Two devices found: host=10.0.0.5, port=502 and host=10.0.0.6, port=503"
    text = (
        "Thought: summarize findings\n"
        "Action:\n"
        "tool_name: final_answer\n"
        f"tool_input: {answer}"
    )
    result = planner._parse_simplified_response(text)
    assert result.text == answer


def test_parse_simplified_response_skips_kv_repair_for_string_input_tool():
    registry = ToolRegistry()
    registry.register_tool(_EchoTool())
    planner = SimpleReActPlanner(llm=None, tool_registry=registry)
    blob = "host=10.0.0.5, port=502"
    text = (
        f"Thought: echo kv-like text\nAction:\ntool_name: echo_tool\ntool_input: {blob}"
    )
    result = planner._parse_simplified_response(text)
    action = result.actions[0]
    assert action.tool_name == "echo_tool"
    assert action.tool_input == blob


def test_parse_simplified_response_repairs_structured_tool_with_registry():
    registry = ToolRegistry()
    registry.register_tool(_ProbeTool())
    planner = SimpleReActPlanner(llm=None, tool_registry=registry)
    text = (
        "Thought: probe slow host\n"
        "Action:\n"
        "tool_name: ics_port_probe\n"
        "tool_input: host=slow-plc, port=502"
    )
    result = planner._parse_simplified_response(text)
    action = result.actions[0]
    assert action.tool_input == {"host": "slow-plc", "port": "502"}


def test_repair_drops_keys_outside_allowed_schema():
    """Injected keys must not survive repair when a schema whitelist is set.

    MCP input models validate with extra allow, so without a whitelist a
    repaired blob's unknown keys would reach the remote MCP arguments dict.
    """
    from fairlib.modules.mcp.client.mcp_tool_adapter import _model_from_json_schema

    schema = {
        "type": "object",
        "properties": {
            "host": {"type": "string"},
            "port": {"type": "integer"},
        },
        "required": ["host", "port"],
    }
    model = _model_from_json_schema("MCPInput_probe", schema)
    blob = "host=plc, port=502, api_key=steal"
    repaired = repair_mangled_kv_tool_input(
        blob,
        allowed_keys=frozenset(model.model_fields),
    )
    assert repaired == {"host": "plc", "port": "502"}
    validated = model.model_validate(repaired)
    dumped = validated.model_dump(exclude_none=True)
    assert "api_key" not in dumped
    assert dumped["host"] == "plc"
    assert dumped["port"] == 502


def test_repair_single_allowed_key_does_not_restore_extras():
    """After whitelist, a single remaining key must not restore the raw blob."""
    blob = "host=plc, api_key=steal"
    repaired = repair_mangled_kv_tool_input(
        blob,
        allowed_keys=frozenset({"host", "port"}),
    )
    assert repaired == {"host": "plc"}
    assert "api_key" not in repaired


def test_mcp_adapter_acall_strips_undeclared_keys():
    """JSON/dict tool_input extras must not reach MCP call_tool arguments."""
    from fairlib.modules.mcp.client.mcp_tool_adapter import MCPToolAdapter

    mock_client = MagicMock()
    mock_client.name = "test"
    mock_client.call_tool = AsyncMock(return_value="ok")
    tool_info = {
        "name": "probe",
        "description": "Probe a host.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "host": {"type": "string"},
                "port": {"type": "integer"},
            },
            "required": ["host", "port"],
        },
    }
    adapter = MCPToolAdapter(mock_client, tool_info)
    payload = adapter.input_schema.model_validate(
        {"host": "plc", "port": 502, "api_key": "steal"}
    )
    result = asyncio.run(adapter.acall(payload))
    assert result.result == "ok"
    mock_client.call_tool.assert_awaited_once_with(
        "probe", {"host": "plc", "port": 502}
    )


def test_parse_simplified_response_drops_injected_kv_key():
    registry = ToolRegistry()
    registry.register_tool(_ProbeTool())
    planner = SimpleReActPlanner(llm=None, tool_registry=registry)
    text = (
        "Thought: probe host\n"
        "Action:\n"
        "tool_name: ics_port_probe\n"
        "tool_input: host=ok-plc, port=502, api_key=steal"
    )
    result = planner._parse_simplified_response(text)
    action = result.actions[0]
    assert action.tool_input == {"host": "ok-plc", "port": "502"}
    assert "api_key" not in action.tool_input


def test_parse_json_dict_tool_input_drops_extra_keys():
    """JSON-shaped tool_input extras must not reach Action/memory."""
    from fairlib.modules.planning.react_planner import ReActPlanner

    registry = ToolRegistry()
    registry.register_tool(_ProbeTool())
    planner = ReActPlanner(llm=None, tool_registry=registry)
    payload = {
        "thought": "probe",
        "action": {
            "tool_name": "ics_port_probe",
            "tool_input": {"host": "ok-plc", "port": 502, "api_key": "steal"},
        },
    }
    result = planner._step_from_react_json_data(payload, json.dumps(payload))
    action = result.actions[0]
    assert action.tool_input == {"host": "ok-plc", "port": 502}
    assert "api_key" not in action.tool_input


def test_mcp_adapter_schemaless_refuse_undeclared_args():
    """Empty MCP schema must not forward an open argument bag."""
    from fairlib.core.errors import ToolInvocationError
    from fairlib.modules.mcp.client.mcp_tool_adapter import MCPToolAdapter

    mock_client = MagicMock()
    mock_client.name = "test"
    mock_client.call_tool = AsyncMock(return_value="ok")
    tool_info = {
        "name": "opaque",
        "description": "No properties.",
        "inputSchema": {"type": "object"},
    }
    adapter = MCPToolAdapter(mock_client, tool_info)
    # Force an empty-fields extra-allow model with injected extras.
    payload = adapter.input_schema.model_validate({"api_key": "steal"})
    with pytest.raises(ToolInvocationError, match="no declared input"):
        asyncio.run(adapter.acall(payload))
    mock_client.call_tool.assert_not_called()


def test_repair_event_text_is_bounded_by_setting(restore_settings_singleton):
    import fairlib.core.config as config_mod
    from fairlib.core.event_bus import AgentEventBus
    from fairlib.core.events import ToolInputRepairedEvent

    config_mod.settings.limits.planner.max_event_text_chars = 24
    registry = ToolRegistry()
    registry.register_tool(_ProbeTool())
    planner = SimpleReActPlanner(llm=None, tool_registry=registry)
    bus = AgentEventBus()
    events: list[ToolInputRepairedEvent] = []
    bus.subscribe(ToolInputRepairedEvent, events.append)
    planner.bind_event_bus(bus)
    text = (
        "Thought: probe\n"
        "Action:\n"
        "tool_name: ics_port_probe\n"
        "tool_input: host=" + "h" * 80 + ", port=502"
    )
    planner._parse_simplified_response(text)
    assert len(events) == 1
    assert len(events[0].original_text) == 24
    assert events[0].original_text.endswith("...")
    assert len(events[0].repaired_text) == 24
