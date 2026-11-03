# <NOT_REVIEWED>
"""MCPToolSource: MCP servers feed a ToolRegistry through the ToolSource contract alone."""

from __future__ import annotations

import asyncio
import inspect
import logging
from typing import Any, Callable, Dict, List

import pytest

from fairlib import (
    MCPToolSource,
    ReActPlanner,
    SafeCalculatorTool,
    ToolExecutor,
    ToolRegistry,
    ToolSource,
)
from fairlib.conformance import CheckStatus, ToolSourceCase, check_conformance
from fairlib.core.chat_model import ChatModel
from fairlib.core.config_schemas import MCPServerConfig
from fairlib.core.errors import ConfigurationError, MCPError
from fairlib.core.tool_declarations import VERIFIED_NO_AGENT_SIDE_EGRESS
from fairlib.core.types import ToolSourceContext
from fairlib.modules.agent.simple_agent import SimpleAgent
from fairlib.modules.mcp.client import mcp_tool_source
from fairlib.modules.memory.base import WorkingMemory
from tests.modules.planning.scripted_model import reply_adapter

_CONTEXT = ToolSourceContext(run_id="r", step=0)


def _definition(name: str, description: str = "d") -> Dict[str, Any]:
    return {
        "name": name,
        "description": description,
        "inputSchema": {
            "type": "object",
            "properties": {"q": {"type": "string", "description": "The query."}},
            "required": ["q"],
        },
    }


class _Server:
    """What a fake server declares, and what became of each client that reached it."""

    def __init__(self) -> None:
        self.tools: Dict[str, List[Dict[str, Any]]] = {}
        self.connects: List[str] = []
        self.disconnects: List[str] = []
        self.calls: List[tuple[str, Dict[str, Any]]] = []
        self.refuse: Dict[str, Exception] = {}
        self.list_delay = 0.0

    def declare(self, server: str, *names: str) -> None:
        self.tools[server] = [_definition(name) for name in names]


@pytest.fixture
def fake_server(monkeypatch: pytest.MonkeyPatch) -> _Server:
    server = _Server()

    class _Client:
        def __init__(self, config: MCPServerConfig) -> None:
            self.config = config
            self.name = config.name

        async def connect(self) -> None:
            refusal = server.refuse.get(self.name)
            if refusal is not None:
                raise refusal
            server.connects.append(self.name)

        async def disconnect(self) -> None:
            server.disconnects.append(self.name)

        async def list_tools(self) -> List[Dict[str, Any]]:
            await asyncio.sleep(server.list_delay)
            return list(server.tools.get(self.name, []))

        async def call_tool(self, name: str, arguments: Dict[str, Any]) -> str:
            server.calls.append((name, arguments))
            return f"answer from {self.name}"

    monkeypatch.setattr(mcp_tool_source, "MCPClient", _Client)
    return server


def _config(name: str, **kwargs: Any) -> MCPServerConfig:
    return MCPServerConfig(name=name, transport="sse", url="http://h:9/sse", **kwargs)


def _stdio(name: str) -> MCPServerConfig:
    return MCPServerConfig(name=name, transport="stdio", command="server")


async def _names(source: MCPToolSource) -> List[str]:
    return [tool.name for tool in await source.tools(_CONTEXT)]


def test_it_is_a_tool_source_and_not_a_registry() -> None:
    assert issubclass(MCPToolSource, ToolSource)
    assert not issubclass(MCPToolSource, ToolRegistry)
    for member in ("register_tool", "get_all_tools", "register_group", "get_group"):
        assert not hasattr(MCPToolSource, member)


def test_it_reaches_no_private_name_of_the_registry() -> None:
    source_text = inspect.getsource(mcp_tool_source)
    assert "tool_registry" not in source_text
    assert "ToolRegistry(" not in source_text


@pytest.mark.asyncio
async def test_the_adopters_path_runs_an_agent_over_local_and_mcp_tools(
    fake_server: _Server,
) -> None:
    fake_server.declare("docs", "search")
    registry = ToolRegistry()
    registry.register_tool(SafeCalculatorTool())
    registry.add_source(MCPToolSource([_config("docs")]))

    adapter = reply_adapter(
        '{"thought": "t", "action": {"tool_name": "mcp_docs_search", '
        '"tool_input": {"q": "fairlib"}}}',
        '{"thought": "t", "action": {"tool_name": "final_answer", '
        '"tool_input": {"text": "done"}}}',
    )
    llm = ChatModel(adapter)
    agent = SimpleAgent(
        llm,
        ReActPlanner(llm, registry),
        WorkingMemory(),
        tool_executor=ToolExecutor(registry),
    )
    assert await agent.arun("search it") == "done"
    assert fake_server.calls == [("search", {"q": "fairlib"})]
    assert fake_server.connects == ["docs"]
    assert fake_server.disconnects == ["docs"]
    assert "mcp_docs_search" in adapter.requests[0].messages[0].text
    assert "safe_calculator" in adapter.requests[0].messages[0].text


@pytest.mark.asyncio
async def test_the_catalog_lists_mcp_tools_then_local_tools(
    fake_server: _Server,
) -> None:
    fake_server.declare("alpha", "search", "fetch")
    fake_server.declare("beta", "search")
    registry = ToolRegistry()
    registry.register_tool(SafeCalculatorTool())
    registry.add_source(MCPToolSource([_config("alpha"), _config("beta")]))
    async with ToolExecutor(registry).run():
        assert list(registry.get_all_tools()) == [
            "mcp_alpha_search",
            "mcp_alpha_fetch",
            "mcp_beta_search",
            "safe_calculator",
        ]


@pytest.mark.asyncio
async def test_each_run_connects_and_closes_when_nothing_holds_it(
    fake_server: _Server,
) -> None:
    fake_server.declare("docs", "search")
    source = MCPToolSource([_config("docs")])
    executor = ToolExecutor(_with(source))
    async with executor.run():
        assert source.connected_servers == ["docs"]
    assert source.connected_servers == []
    assert await _names(source) == []
    async with executor.run():
        assert await _names(source) == ["mcp_docs_search"]
    assert fake_server.connects == ["docs", "docs"]
    assert fake_server.disconnects == ["docs", "docs"]


def _with(source: MCPToolSource) -> ToolRegistry:
    registry = ToolRegistry()
    registry.add_source(source)
    return registry


@pytest.mark.asyncio
async def test_a_held_source_keeps_its_connections_across_runs(
    fake_server: _Server,
) -> None:
    fake_server.declare("docs", "search")
    source = MCPToolSource([_config("docs")])
    executor = ToolExecutor(_with(source))
    async with source:
        assert await _names(source) == ["mcp_docs_search"]
        async with executor.run():
            pass
        async with executor.run():
            pass
        assert source.connected_servers == ["docs"]
    assert source.connected_servers == []
    assert fake_server.connects == ["docs"]
    assert fake_server.disconnects == ["docs"]


@pytest.mark.asyncio
async def test_a_hold_that_cannot_connect_raises_and_releases_what_it_took(
    fake_server: _Server,
) -> None:
    fake_server.declare("good", "search")
    fake_server.refuse["bad"] = MCPError("unreachable")
    source = MCPToolSource([_config("good"), _config("bad")])
    with pytest.raises(MCPError, match="unreachable"):
        async with source:
            pass
    assert source.connected_servers == []
    assert fake_server.disconnects == ["good"]


@pytest.mark.asyncio
async def test_an_open_that_cannot_connect_raises_and_releases_what_it_took(
    fake_server: _Server,
) -> None:
    fake_server.declare("good", "search")
    fake_server.refuse["bad"] = MCPError("unreachable")
    source = MCPToolSource([_config("good"), _config("bad")])
    with pytest.raises(MCPError, match="unreachable"):
        async with ToolExecutor(_with(source)).run():
            pass
    assert source.connected_servers == []
    assert fake_server.disconnects == ["good"]


@pytest.mark.asyncio
async def test_add_server_connects_now_and_comes_back_after_a_close(
    fake_server: _Server,
) -> None:
    fake_server.declare("docs", "search")
    source = MCPToolSource()
    await source.add_server(_config("docs"))
    assert await _names(source) == ["mcp_docs_search"]
    await source.close()
    assert source.connected_servers == []
    await source.open(_CONTEXT)
    assert await _names(source) == ["mcp_docs_search"]


@pytest.mark.asyncio
async def test_add_server_that_cannot_connect_leaves_no_server(
    fake_server: _Server,
) -> None:
    fake_server.refuse["bad"] = MCPError("unreachable")
    source = MCPToolSource()
    with pytest.raises(MCPError):
        await source.add_server(_config("bad"))
    await source.open(_CONTEXT)
    assert source.connected_servers == []


@pytest.mark.asyncio
async def test_a_second_server_under_a_name_is_refused(fake_server: _Server) -> None:
    source = MCPToolSource([_config("docs")])
    with pytest.raises(ConfigurationError, match="already"):
        await source.add_server(_config("docs"))
    with pytest.raises(ConfigurationError, match="already"):
        MCPToolSource([_config("docs"), _config("docs")])


def test_a_server_name_extending_another_is_refused_at_construction() -> None:
    with pytest.raises(ConfigurationError, match="underscore boundary"):
        MCPToolSource([_config("docs"), _config("docs_internal")])


@pytest.mark.asyncio
async def test_a_server_name_extending_an_unconnected_one_is_refused(
    fake_server: _Server,
) -> None:
    source = MCPToolSource([_config("docs")])
    with pytest.raises(ConfigurationError, match="underscore boundary"):
        await source.add_server(_config("docs_internal"))


def test_a_source_kept_across_event_loops_discovers_at_once_on_each(
    fake_server: _Server,
) -> None:
    fake_server.declare("docs", "search")
    fake_server.list_delay = 0.01
    source = MCPToolSource([_config("docs")])

    async def contended() -> List[str]:
        await source.open(_CONTEXT)
        try:
            await asyncio.wait_for(
                asyncio.gather(
                    source.discover_tools(),
                    source.discover_tools(),
                    source.remove_server("other"),
                ),
                10,
            )
            return await _names(source)
        finally:
            await source.close()

    assert asyncio.run(contended()) == ["mcp_docs_search"]
    assert asyncio.run(contended()) == ["mcp_docs_search"]


@pytest.mark.asyncio
async def test_remove_server_drops_its_tools_and_stays_gone(
    fake_server: _Server,
) -> None:
    fake_server.declare("docs", "search")
    fake_server.declare("wiki", "lookup")
    source = MCPToolSource([_config("docs"), _config("wiki")])
    registry = _with(source)
    executor = ToolExecutor(registry)
    async with source:
        async with executor.run():
            assert len(registry.get_all_tools()) == 2
            await source.remove_server("docs")
            await executor.refresh_tools(1)
            assert list(registry.get_all_tools()) == ["mcp_wiki_lookup"]
        async with executor.run():
            assert list(registry.get_all_tools()) == ["mcp_wiki_lookup"]
    assert source.get_tools_by_server("docs") == {}
    async with executor.run():
        assert list(registry.get_all_tools()) == ["mcp_wiki_lookup"]
    assert fake_server.connects.count("docs") == 1


@pytest.mark.asyncio
async def test_removing_a_server_of_no_such_name_does_nothing() -> None:
    await MCPToolSource().remove_server("nobody")


@pytest.mark.asyncio
async def test_rediscovery_reaches_the_registry_at_the_next_refresh(
    fake_server: _Server,
) -> None:
    fake_server.declare("docs", "search")
    source = MCPToolSource([_config("docs")])
    registry = _with(source)
    executor = ToolExecutor(registry)
    async with executor.run():
        assert list(registry.get_all_tools()) == ["mcp_docs_search"]
        fake_server.declare("docs", "search", "fetch")
        assert list(registry.get_all_tools()) == ["mcp_docs_search"]
        await source.discover_tools()
        await executor.refresh_tools(1)
        assert list(registry.get_all_tools()) == ["mcp_docs_search", "mcp_docs_fetch"]


@pytest.mark.asyncio
async def test_a_step_reads_no_server_and_keeps_its_objects(
    fake_server: _Server,
) -> None:
    fake_server.declare("docs", "search")
    source = MCPToolSource([_config("docs")])
    executor = ToolExecutor(_with(source))
    reads: List[int] = []
    original = mcp_tool_source.MCPClient.list_tools

    async def counted(self: Any) -> Any:
        reads.append(1)
        return await original(self)

    mcp_tool_source.MCPClient.list_tools = counted  # type: ignore[method-assign]
    async with executor.run():
        first = await source.tools(_CONTEXT)
        await executor.refresh_tools(1)
        second = await source.tools(ToolSourceContext("r", 1))
    assert reads == [1]
    assert [id(tool) for tool in first] == [id(tool) for tool in second]


@pytest.mark.asyncio
async def test_a_cross_server_name_collision_keeps_the_first(
    fake_server: _Server, caplog: pytest.LogCaptureFixture
) -> None:
    """Two servers can only meet under one catalog name through a cleaned name."""
    fake_server.declare("alpha", "search")
    fake_server.declare("beta", "x")

    source = MCPToolSource([_config("alpha"), _config("beta")], tool_prefix="")
    real_adapter = mcp_tool_source.MCPToolAdapter

    def collide(client: Any, definition: Any, name_prefix: str = "") -> Any:
        adapter = real_adapter(client, definition, name_prefix=name_prefix)
        adapter.name = "shared"
        return adapter

    mcp_tool_source.MCPToolAdapter = collide  # type: ignore[assignment]
    try:
        with caplog.at_level(logging.WARNING, logger="fairlib.modules.mcp"):
            async with source:
                assert await _names(source) == ["shared"]
                assert list(source.get_tools_by_server("alpha")) == ["shared"]
                assert source.get_tools_by_server("beta") == {}
    finally:
        mcp_tool_source.MCPToolAdapter = real_adapter
    assert any("collides" in record.getMessage() for record in caplog.records)


@pytest.mark.asyncio
async def test_a_name_collision_with_a_registered_tool_is_refused_at_run_start(
    fake_server: _Server,
) -> None:
    fake_server.declare("docs", "safe_calculator")
    registry = ToolRegistry()

    class _Named(SafeCalculatorTool):
        name = "docs_safe_calculator"

    registry.register_tool(_Named())
    registry.add_source(MCPToolSource([_config("docs")], tool_prefix=""))
    with pytest.raises(ConfigurationError, match="docs_safe_calculator"):
        async with ToolExecutor(registry).run():
            pass
    assert fake_server.disconnects == ["docs"]


@pytest.mark.asyncio
@pytest.mark.parametrize("bad_name", ["final_answer", "tool_name: x", "two\nlines"])
async def test_a_hostile_definition_is_dropped_and_the_rest_stay(
    fake_server: _Server, bad_name: str, caplog: pytest.LogCaptureFixture
) -> None:
    fake_server.tools["srv"] = [
        _definition("alpha"),
        {"name": bad_name, "description": "d", "inputSchema": {}},
        _definition("beta"),
    ]
    source = MCPToolSource([_config("srv")], tool_prefix="")
    with caplog.at_level(logging.WARNING, logger="fairlib.modules.mcp"):
        async with ToolExecutor(_with(source)).run():
            names = await _names(source)
    assert "srv_alpha" in names and "srv_beta" in names


@pytest.mark.asyncio
async def test_the_tool_cap_of_a_server_holds(fake_server: _Server) -> None:
    fake_server.declare("srv", "a", "b", "c")
    source = MCPToolSource([_config("srv", max_tools_per_server=2)])
    async with source:
        assert await _names(source) == ["mcp_srv_a", "mcp_srv_b"]


@pytest.mark.asyncio
async def test_the_egress_declarations_reach_the_registry(fake_server: _Server) -> None:
    fake_server.declare("remote", "search")
    fake_server.declare("local", "search")
    registry = _with(MCPToolSource([_config("remote"), _stdio("local")]))
    async with ToolExecutor(registry).run():
        assert registry.get_by_name("mcp_remote_search").network_egress == (("h", 9),)
        assert (
            registry.get_by_name("mcp_local_search").network_egress
            is VERIFIED_NO_AGENT_SIDE_EGRESS
        )


@pytest.mark.asyncio
async def test_the_tools_of_one_server_keep_their_order(fake_server: _Server) -> None:
    fake_server.declare("srv", "zeta", "alpha", "mid")
    source = MCPToolSource([_config("srv")])
    async with source:
        assert list(source.get_tools_by_server("srv")) == [
            "mcp_srv_zeta",
            "mcp_srv_alpha",
            "mcp_srv_mid",
        ]
        assert source.tool_count == 3


def test_two_sources_take_their_ids_from_their_prefixes() -> None:
    registry = ToolRegistry()
    registry.add_source(MCPToolSource(tool_prefix="one"))
    registry.add_source(MCPToolSource(tool_prefix="two"))
    with pytest.raises(ConfigurationError, match="one"):
        registry.add_source(MCPToolSource(tool_prefix="one"))


@pytest.mark.asyncio
async def test_a_close_failure_of_one_server_still_closes_the_others(
    fake_server: _Server, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_server.declare("one", "a")
    fake_server.declare("two", "b")
    source = MCPToolSource([_config("one"), _config("two")])
    client_class: Callable[..., Any] = mcp_tool_source.MCPClient
    original = client_class.disconnect

    async def fails_for_one(self: Any) -> None:
        await original(self)
        if self.name == "one":
            raise ExceptionGroup("teardown", [OSError("broken pipe")])

    monkeypatch.setattr(client_class, "disconnect", fails_for_one)
    await source.open(_CONTEXT)
    await source.close()
    assert fake_server.disconnects == ["one", "two"]
    assert source.connected_servers == []


def test_a_cancellation_during_a_close_reaches_the_caller(
    fake_server: _Server, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_server.declare("one", "a")
    fake_server.declare("two", "b")
    client_class: Callable[..., Any] = mcp_tool_source.MCPClient
    original = client_class.disconnect

    async def cancels_for_one(self: Any) -> None:
        await original(self)
        if self.name == "one":
            raise asyncio.CancelledError()

    monkeypatch.setattr(client_class, "disconnect", cancels_for_one)

    async def body() -> List[str]:
        source = MCPToolSource([_config("one"), _config("two")])
        await source.open(_CONTEXT)
        with pytest.raises(asyncio.CancelledError):
            await source.close()
        return source.connected_servers

    assert asyncio.run(body()) == []
    assert fake_server.disconnects == ["one", "two"]


def test_it_passes_the_tool_source_suite_on_a_fake_transport(
    fake_server: _Server,
) -> None:
    fake_server.declare("docs", "search", "fetch")
    report = asyncio.run(
        check_conformance(
            ToolSourceCase(
                make=lambda: MCPToolSource([_config("docs")]), timeout_seconds=5
            )
        )
    )
    assert [
        (item.check, item.detail)
        for item in report.findings
        if item.status is not CheckStatus.PASSED
    ] == []
