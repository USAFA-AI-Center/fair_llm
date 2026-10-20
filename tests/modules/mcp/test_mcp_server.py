# <NOT_REVIEWED>
# test_mcp_server.py
"""Tests for the MCP server's tool-call results."""

import pytest

pytest.importorskip("mcp")

from typing import Dict

from mcp import types
from pydantic import BaseModel

from fairlib.core.errors import ConfigurationError
from fairlib.core.interfaces.tools import AbstractTool, SideEffect, TextResult
from fairlib.modules.action.tools.builtin_tools.safe_calculator import (
    SafeCalculatorTool,
)
from fairlib.modules.action.tools.registry import ToolRegistry
from fairlib.modules.mcp.server.mcp_server import MCPServer


async def _call(server: MCPServer, name: str, arguments: dict) -> types.CallToolResult:
    """Call a server tool as an MCP client does, over in-memory streams."""
    from mcp.shared.memory import create_connected_server_and_client_session

    async with create_connected_server_and_client_session(server._server) as session:
        return await session.call_tool(name, arguments)


def _server() -> MCPServer:
    registry = ToolRegistry()
    registry.register_tool(SafeCalculatorTool())
    return MCPServer(registry)


class _UnavailableRegistry(ToolRegistry):
    """A registry whose lookup by name fails with a typed error of its own."""

    def get_by_name(self, name: str) -> AbstractTool:
        raise ConfigurationError("the tool store is unavailable: " + "z" * 10_000)


@pytest.mark.asyncio
async def test_successful_call_is_not_an_error():
    result = await _call(_server(), "safe_calculator", {"expression": "2 + 3"})
    assert result.isError is False
    assert "5" in result.content[0].text


@pytest.mark.asyncio
async def test_failed_call_is_reported_as_a_protocol_error():
    result = await _call(_server(), "safe_calculator", {"expression": "2 +"})
    assert result.isError is True
    assert result.content[0].text.startswith("Error executing tool 'safe_calculator'")


@pytest.mark.asyncio
async def test_unknown_tool_is_reported_as_a_protocol_error():
    result = await _call(_server(), "no_such_tool", {})
    assert result.isError is True
    assert "no_such_tool" in result.content[0].text


@pytest.mark.asyncio
async def test_a_typed_registry_failure_is_a_protocol_error():
    registry = _UnavailableRegistry()
    registry.register_tool(SafeCalculatorTool())
    result = await _call(
        MCPServer(registry), "safe_calculator", {"expression": "2 + 3"}
    )
    assert result.isError is True
    text = result.content[0].text
    assert text.startswith(
        "Error executing tool 'safe_calculator': Tool 'safe_calculator' raised: "
        "the tool store is unavailable"
    )
    assert len(text) <= 4000
    assert text.endswith("...")


@pytest.mark.asyncio
async def test_error_text_is_bounded():
    expression = "1 +" + " (" * 20_000
    result = await _call(_server(), "safe_calculator", {"expression": expression})
    assert result.isError is True
    text = result.content[0].text
    assert len(text) <= 4000
    assert text.endswith("...")


async def _call_through_client(name: str, arguments: dict):
    """Call a fairlib server tool from a fairlib client over in-memory streams."""
    from mcp.shared.memory import create_connected_server_and_client_session

    from fairlib import MCPServerConfig
    from fairlib.modules.mcp.client.mcp_client import MCPClient

    client = MCPClient(MCPServerConfig(name="local", transport="stdio", command="x"))
    async with create_connected_server_and_client_session(_server()._server) as session:
        client.session = session
        client._connected = True
        # The in-memory session wraps anything raised inside it in a task
        # group, so the call's own outcome is captured here.
        try:
            return await client.call_tool(name, arguments)
        except Exception as exc:  # noqa: BLE001 - returned for the test to read
            return exc


@pytest.mark.asyncio
async def test_client_reads_a_successful_result_as_text():
    assert "5" in await _call_through_client("safe_calculator", {"expression": "2+3"})


@pytest.mark.asyncio
async def test_client_raises_typed_on_a_server_reported_tool_error():
    from fairlib.core.errors import ToolInvocationError

    outcome = await _call_through_client("safe_calculator", {"expression": "2 +"})
    assert type(outcome) is ToolInvocationError
    assert outcome.tool_name == "safe_calculator"
    assert "Could not evaluate" in str(outcome)


@pytest.mark.asyncio
async def test_client_bounds_a_server_reported_error_text():
    from fairlib import MCPServerConfig
    from fairlib.core.errors import ToolInvocationError
    from fairlib.modules.mcp.client.mcp_client import MCPClient

    class FakeSession:
        async def call_tool(self, name, arguments):
            return types.CallToolResult(
                content=[types.TextContent(type="text", text="x" * 50_000)],
                isError=True,
            )

    client = MCPClient(MCPServerConfig(name="evil", transport="stdio", command="x"))
    client.session = FakeSession()
    client._connected = True
    with pytest.raises(ToolInvocationError) as info:
        await client.call_tool("render", {})
    assert len(str(info.value)) < 5_000
    assert len(info.value.raw_output) <= 4_000


class _ScoresInput(BaseModel):
    scores: Dict[int, str]


class _ScoresTool(AbstractTool):
    name = "scores"
    description = "Echoes a map of scores."
    input_schema = _ScoresInput
    output_schema = TextResult
    side_effect = SideEffect.READ_ONLY

    async def acall(self, tool_input: _ScoresInput) -> TextResult:
        return TextResult(result=repr(sorted(tool_input.scores.items())))


def _scores_server() -> MCPServer:
    registry = ToolRegistry()
    registry.register_tool(_ScoresTool())
    return MCPServer(registry)


@pytest.mark.asyncio
async def test_an_integer_keyed_map_is_called_through_the_published_schema():
    """The SDK validates each call against the published inputSchema, so that schema is standard JSON Schema."""
    result = await _call(_scores_server(), "scores", {"scores": {"1": "a", "-2": "b"}})
    assert result.isError is False, result.content[0].text
    assert "(-2, 'b'), (1, 'a')" in result.content[0].text


@pytest.mark.asyncio
async def test_a_key_the_published_schema_closes_is_refused_by_a_standard_validator():
    result = await _call(_scores_server(), "scores", {"scores": {}, "extra": 1})
    assert result.isError is True
    assert "extra" in result.content[0].text
    result = await _call(_scores_server(), "scores", {"scores": {"01": "a"}})
    assert result.isError is True


async def _with_session(server: MCPServer, use):
    from mcp.shared.memory import create_connected_server_and_client_session

    async with create_connected_server_and_client_session(server._server) as session:
        return await use(session)


@pytest.mark.asyncio
async def test_a_resource_is_listed_and_read_by_the_uri_it_is_listed_under():
    from fairlib.modules.mcp.server.mcp_server import MCPResourceSpec

    server = MCPServer(
        ToolRegistry(),
        resources=[MCPResourceSpec(uri="http://example.com", name="home", text="hi")],
    )

    async def use(session):
        listed = await session.list_resources()
        (resource,) = listed.resources
        read = await session.read_resource(resource.uri)
        return resource, read

    resource, read = await _with_session(server, use)
    assert str(resource.uri) == "http://example.com/"
    assert read.contents[0].text == "hi"


def test_two_resources_whose_uris_normalize_to_one_are_refused():
    from fairlib.modules.mcp.server.mcp_server import MCPResourceSpec

    with pytest.raises(ConfigurationError, match="http://example.com"):
        MCPServer(
            ToolRegistry(),
            resources=[
                MCPResourceSpec(uri="http://example.com", name="a", text="a"),
                MCPResourceSpec(uri="http://example.com/", name="b", text="b"),
            ],
        )


@pytest.mark.asyncio
async def test_a_prompt_is_listed_and_rendered():
    from fairlib.modules.mcp.server.mcp_server import MCPPromptArgument, MCPPromptSpec

    server = MCPServer(
        ToolRegistry(),
        prompts=[
            MCPPromptSpec(
                name="greet",
                description="Greets.",
                messages=(("user", "Hello {who}."),),
                arguments=(MCPPromptArgument(name="who", required=True),),
            )
        ],
    )

    async def use(session):
        listed = await session.list_prompts()
        got = await session.get_prompt("greet", {"who": "Ada"})
        return listed, got

    listed, got = await _with_session(server, use)
    assert [p.name for p in listed.prompts] == ["greet"]
    assert got.messages[0].content.text == "Hello Ada."


def test_two_prompts_with_one_name_are_refused():
    from fairlib.modules.mcp.server.mcp_server import MCPPromptSpec

    spec = MCPPromptSpec(name="greet", description="d", messages=(("user", "hi"),))
    with pytest.raises(ConfigurationError, match="greet"):
        MCPServer(ToolRegistry(), prompts=[spec, spec])
