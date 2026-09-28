"""Field=value tool_input text from small local models, read through aplan."""

import asyncio
import json
from unittest.mock import AsyncMock, MagicMock

import pytest
from pydantic import BaseModel, Field

from fairlib.core.errors import ToolInputValidationError
from fairlib.core.event_bus import AgentEventBus
from fairlib.core.events import ToolInputRepairedEvent
from fairlib.core.interfaces.tools import (
    AbstractTool,
    SideEffect,
    StringInput,
    TextResult,
    ToolOutput,
)
from fairlib.core.message import FinalAnswer
from fairlib.modules.action.executor import ToolExecutor
from fairlib.modules.action.tools.registry import ToolRegistry
from fairlib.modules.planning.simple_react_kv import match_simple_react_kv
from fairlib.modules.planning.simple_react_planner import SimpleReActPlanner
from tests.modules.planning.scripted_model import plan_text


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


def _registry(*tools: AbstractTool) -> ToolRegistry:
    registry = ToolRegistry()
    for tool in tools:
        registry.register_tool(tool)
    return registry


def _plan(registry: ToolRegistry, text: str):
    bus = AgentEventBus()
    events: list[ToolInputRepairedEvent] = []
    bus.subscribe(ToolInputRepairedEvent, events.append)
    return plan_text(SimpleReActPlanner, registry, text, bus=bus), events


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


def test_an_undeclared_key_is_not_read_and_the_executor_refuses_it():
    """timeout_s is not a field of the probe: nothing is read, and the text is refused."""
    registry = _registry(_ProbeTool())
    text = (
        "Thought: probe slow host\n"
        "Action:\n"
        "tool_name: ics_port_probe\n"
        "tool_input: host=slow-plc, port=502, timeout_s=0.4"
    )
    step, events = _plan(registry, text)
    action = step.actions[0]
    assert action.tool_name == "ics_port_probe"
    assert action.tool_input == "host=slow-plc, port=502, timeout_s=0.4"
    assert events == []
    with pytest.raises(ToolInputValidationError) as caught:
        asyncio.run(
            ToolExecutor(registry).aexecute("ics_port_probe", action.tool_input)
        )
    assert caught.value.schema_hint is not None


def test_parse_simplified_response_skips_kv_repair_for_final_answer():
    answer = "Two devices found: host=10.0.0.5, port=502 and host=10.0.0.6, port=503"
    text = (
        "Thought: summarize findings\n"
        "Action:\n"
        "tool_name: final_answer\n"
        f"tool_input: {answer}"
    )
    step, events = _plan(_registry(_ProbeTool()), text)
    assert isinstance(step, FinalAnswer)
    assert step.text == answer
    assert events == []


def test_parse_simplified_response_skips_kv_repair_for_string_input_tool():
    blob = "host=10.0.0.5, port=502"
    text = (
        f"Thought: echo kv-like text\nAction:\ntool_name: echo_tool\ntool_input: {blob}"
    )
    step, events = _plan(_registry(_EchoTool()), text)
    action = step.actions[0]
    assert action.tool_name == "echo_tool"
    assert action.tool_input == blob
    assert events == []


def test_aplan_reads_a_structured_tools_field_text():
    text = (
        "Thought: probe slow host\n"
        "Action:\n"
        "tool_name: ics_port_probe\n"
        "tool_input: host=slow-plc, port=502"
    )
    step, events = _plan(_registry(_ProbeTool()), text)
    assert step.actions[0].tool_input == {"host": "slow-plc", "port": "502"}
    assert len(events) == 1


@pytest.mark.parametrize(
    "blob", ["host=plc, port=502, api_key=steal", "host=plc, api_key=steal"]
)
def test_an_injected_undeclared_key_is_not_read_for_an_mcp_schema(blob: str):
    """MCP input models validate with extra allow, so a read must never carry an undeclared key.

    Text naming a field the schema does not declare is not read at all, and
    no event fires.
    """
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
    text = f"Thought: probe\nAction:\ntool_name: {adapter.name}\ntool_input: {blob}"
    step, events = _plan(_registry(adapter), text)
    assert step.actions[0].tool_input == blob
    assert events == []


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


def test_an_injected_kv_key_is_not_read():
    text = (
        "Thought: probe host\n"
        "Action:\n"
        "tool_name: ics_port_probe\n"
        "tool_input: host=ok-plc, port=502, api_key=steal"
    )
    step, events = _plan(_registry(_ProbeTool()), text)
    assert step.actions[0].tool_input == "host=ok-plc, port=502, api_key=steal"
    assert events == []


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

    config_mod.settings.limits.planner.max_event_text_chars = 24
    text = (
        "Thought: probe\n"
        "Action:\n"
        "tool_name: ics_port_probe\n"
        "tool_input: host=" + "h" * 80 + ", port=502"
    )
    _, events = _plan(_registry(_ProbeTool()), text)
    assert len(events) == 1
    assert len(events[0].original_text) == 24
    assert events[0].original_text.endswith("...")
    assert len(events[0].repaired_text) == 24
