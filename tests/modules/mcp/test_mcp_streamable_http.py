# tests/modules/mcp/test_mcp_streamable_http.py
"""The Streamable HTTP transport, the request headers and the bearer token.

Every connection test runs against a real FastMCP server under uvicorn on a
loopback port, behind a middleware that requires the bearer token and
records every request it sees; nothing is mocked. Each server is started
and stopped by the test that uses it, and every wait is bounded.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
from types import MappingProxyType
from typing import Any, AsyncGenerator, Dict, List, Optional, Tuple

import pytest

pytest.importorskip("mcp")

import uvicorn
from mcp.server.fastmcp import FastMCP
from pydantic import SecretStr
from starlette.responses import JSONResponse, Response

from fairlib import (
    LocalWorkspace,
    MCPServerConfig,
    MCPToolSource,
    SecurityManager,
    ToolExecutor,
    ToolRegistry,
)
from fairlib.conformance import CheckStatus, ToolSourceCase, check_conformance
from fairlib.core.errors import ConfigurationError, MCPError, ToolInvocationError
from fairlib.modules.mcp.client.mcp_client import MCPClient
from fairlib.modules.mcp.client.mcp_tool_adapter import _mcp_static_egress

# Distinctive enough that a search of any text for it is meaningful.
TOKEN = "fairlib-test-token-5f1c9a8e7b2d4c6a"
WRONG_TOKEN = "fairlib-wrong-token-0a1b2c3d4e5f6a7b"
EXTRA_HEADER = ("X-Fairlib-Case", "streamable-http")


class _Request:
    """One request the gate saw: its method, path and lower-cased headers."""

    def __init__(self, method: str, path: str, headers: Dict[str, str]) -> None:
        self.method = method
        self.path = path
        self.headers = headers


class _Gate:
    """An ASGI middleware that requires the bearer token and records each request.

    With deny set, every request is answered 401 whatever it carries; with
    redirect_to set, every request is answered 307 to that URL.
    """

    def __init__(self, inner: Any, token: str, redirect_to: Optional[str] = None):
        self.inner = inner
        self.token = token
        self.redirect_to = redirect_to
        self.deny = False
        self.seen: List[_Request] = []

    async def __call__(self, scope: Any, receive: Any, send: Any) -> None:
        if scope["type"] != "http":
            await self.inner(scope, receive, send)
            return
        headers = {
            key.decode("latin-1").lower(): value.decode("latin-1")
            for key, value in scope["headers"]
        }
        self.seen.append(_Request(scope["method"], scope["path"], headers))
        if self.redirect_to is not None:
            response = Response(status_code=307, headers={"location": self.redirect_to})
            await response(scope, receive, send)
            return
        if self.deny or headers.get("authorization") != f"Bearer {self.token}":
            response = JSONResponse({"error": "unauthorized"}, status_code=401)
            await response(scope, receive, send)
            return
        await self.inner(scope, receive, send)


def _mcp() -> FastMCP:
    server = FastMCP("srv", log_level="WARNING")

    @server.tool()
    def echo(text: str) -> str:
        return f"echo: {text}"

    @server.tool()
    async def slow(seconds: float) -> str:
        await asyncio.sleep(seconds)
        return "done"

    return server


class _Served:
    """A gated app served by uvicorn on a loopback port, in the test's loop."""

    def __init__(self, gate: _Gate, path: str) -> None:
        self.gate = gate
        self.path = path
        self.url = ""
        self.port = 0
        self._server: Optional[uvicorn.Server] = None
        self._loop_task: Optional[asyncio.Task[None]] = None

    async def start(self) -> None:
        config = uvicorn.Config(
            self.gate,
            host="127.0.0.1",
            port=0,
            log_config=None,
            log_level="warning",
            ws="none",
        )
        config.load()
        server = uvicorn.Server(config)
        server.lifespan = config.lifespan_class(config)
        await asyncio.wait_for(server.startup(), 20)
        port = server.servers[0].sockets[0].getsockname()[1]
        self.port = port
        self.url = f"http://127.0.0.1:{port}{self.path}"
        self._server = server
        self._loop_task = asyncio.create_task(server.main_loop())

    async def stop(self) -> None:
        server, task = self._server, self._loop_task
        if server is None or task is None:
            return
        server.should_exit = True
        await asyncio.wait_for(task, 20)
        await asyncio.wait_for(server.shutdown(), 20)


@contextlib.asynccontextmanager
async def _streamable_http_server(
    token: str = TOKEN, redirect_to: Optional[str] = None
) -> AsyncGenerator[_Served, None]:
    served = _Served(_Gate(_mcp().streamable_http_app(), token, redirect_to), "/mcp")
    await served.start()
    try:
        yield served
    finally:
        await served.stop()


@contextlib.asynccontextmanager
async def _sse_server(token: str = TOKEN) -> AsyncGenerator[_Served, None]:
    served = _Served(_Gate(_mcp().sse_app(), token), "/sse")
    await served.start()
    try:
        yield served
    finally:
        await served.stop()


def _config(url: str, **overrides: Any) -> MCPServerConfig:
    fields: Dict[str, Any] = {
        "name": "srv",
        "transport": "streamable_http",
        "url": url,
        "auth_token": TOKEN,
        "timeout": 10,
    }
    fields.update(overrides)
    return MCPServerConfig(**fields)


def _connection_tasks() -> List[str]:
    return [
        task.get_name()
        for task in asyncio.all_tasks()
        if task.get_name().startswith("mcp-connection-")
    ]


def _chain_text(error: BaseException) -> str:
    """str, repr and args of error and of everything reachable through its causes and groups."""
    parts: List[str] = []
    pending: List[BaseException] = [error]
    seen: set[int] = set()
    while pending:
        current = pending.pop()
        if id(current) in seen:
            continue
        seen.add(id(current))
        parts.append(str(current))
        parts.append(repr(current))
        parts.append(repr(current.args))
        if isinstance(current, BaseExceptionGroup):
            pending.extend(current.exceptions)
        for following in (current.__cause__, current.__context__):
            if following is not None:
                pending.append(following)
    return "\n".join(parts)


# 1. Validation at construction.


def test_each_transport_builds_with_its_own_fields() -> None:
    MCPServerConfig(name="a", transport="stdio", command="server", args=["x"])
    MCPServerConfig(name="b", transport="sse", url="https://h.example/sse")
    MCPServerConfig(
        name="c",
        transport="streamable_http",
        url="https://h.example/mcp",
        headers={"X-Team": "fair"},
        auth_token=SecretStr("t"),
    )
    MCPServerConfig(
        name="d", transport="sse", url="http://localhost/sse", auth_token=SecretStr("t")
    )
    MCPServerConfig(
        name="e",
        transport="streamable_http",
        url="http://127.0.0.1:8/",
        auth_token=SecretStr("t"),
    )
    MCPServerConfig(
        name="f",
        transport="streamable_http",
        url="http://[::1]:8/mcp",
        auth_token=SecretStr("t"),
    )


def test_a_config_builds_from_any_mapping_of_field_to_value() -> None:
    """A read-only mapping that is not a dict builds a config, since the
    config is built from a mapping of field to value."""
    config = MCPServerConfig.model_validate(
        MappingProxyType(
            {"name": "g", "transport": "sse", "url": "https://h.example/sse"}
        )
    )
    assert config.url == "https://h.example/sse"


@pytest.mark.parametrize(
    ("kwargs", "code"),
    [
        ({"transport": "sse"}, "url_required"),
        ({"transport": "streamable_http"}, "url_required"),
        ({"transport": "stdio"}, "command_required"),
        ({"transport": "sse", "url": "ftp://h.example/sse"}, "url_scheme"),
        ({"transport": "streamable_http", "url": "http:///mcp"}, "url_host"),
        ({"transport": "streamable_http", "url": "mcp.example/mcp"}, "url_scheme"),
        (
            {"transport": "sse", "url": "http://h/sse", "command": "x"},
            "stdio_field_on_http",
        ),
        (
            {"transport": "sse", "url": "http://h/sse", "args": ["x"]},
            "stdio_field_on_http",
        ),
        (
            {"transport": "streamable_http", "url": "http://h/mcp", "env": {"A": "1"}},
            "stdio_field_on_http",
        ),
        (
            {"transport": "stdio", "command": "x", "url": "http://h/mcp"},
            "http_field_on_stdio",
        ),
        (
            {"transport": "stdio", "command": "x", "headers": {"A": "1"}},
            "http_field_on_stdio",
        ),
        (
            {"transport": "stdio", "command": "x", "auth_token": "t"},
            "http_field_on_stdio",
        ),
        (
            {
                "transport": "sse",
                "url": "http://h/sse",
                "headers": {"Authorization": "Bearer x"},
            },
            "authorization_header",
        ),
        (
            {
                "transport": "streamable_http",
                "url": "http://h/mcp",
                "headers": {"authorization": "x"},
            },
            "authorization_header",
        ),
        (
            {
                "transport": "streamable_http",
                "url": "http://h/mcp",
                "headers": {"X-A\r\nX-B": "1"},
            },
            "header_line_break",
        ),
        (
            {
                "transport": "streamable_http",
                "url": "http://h/mcp",
                "headers": {"X-A": "1\n2"},
            },
            "header_line_break",
        ),
        (
            {
                "transport": "streamable_http",
                "url": "http://mcp.example/mcp",
                "auth_token": "t",
            },
            "token_over_plain_http",
        ),
        (
            {"transport": "sse", "url": "http://10.0.0.5/sse", "auth_token": "t"},
            "token_over_plain_http",
        ),
    ],
)
def test_a_config_whose_fields_do_not_fit_its_transport_is_refused_when_built(
    kwargs: Dict[str, Any], code: str
) -> None:
    with pytest.raises(ConfigurationError) as info:
        MCPServerConfig(name="srv", **kwargs)
    assert f"({code})" in str(info.value)


@pytest.mark.parametrize(
    ("kwargs", "code"),
    [
        (
            {
                "transport": "streamable_http",
                "url": "http://mcp.example/mcp",
                "auth_token": TOKEN,
            },
            "token_over_plain_http",
        ),
        (
            {"transport": "stdio", "command": "x", "auth_token": TOKEN},
            "http_field_on_stdio",
        ),
        (
            {
                "transport": "sse",
                "url": "https://h.example/sse",
                "auth_token": TOKEN,
                "headers": {"Authorization": f"Bearer {TOKEN}"},
            },
            "authorization_header",
        ),
        (
            {
                "transport": "streamable_http",
                "url": "https://h.example/mcp",
                "auth_token": TOKEN,
                "headers": {"X-A": f"{TOKEN}\n"},
            },
            "header_line_break",
        ),
        (
            {
                "transport": "sse",
                "url": f"ftp://h.example/{TOKEN}",
                "auth_token": TOKEN,
            },
            "url_scheme",
        ),
        (
            {
                "transport": "streamable_http",
                "url": "https://h.example/mcp",
                "headers": {f"X-{TOKEN}\r\n": "1"},
            },
            "header_line_break",
        ),
        (
            {"transport": "sse", "url": "https://h.example/sse", "auth_token": [TOKEN]},
            "auth_token_type",
        ),
        (
            {
                "transport": "streamable_http",
                "url": "https://h.example/mcp",
                "headers": {"X-Key": [TOKEN]},
            },
            "headers_type",
        ),
        (
            {
                "transport": "streamable_http",
                "url": "https://h.example/mcp",
                "headers": f"X-Key: {TOKEN}",
            },
            "headers_type",
        ),
        ([TOKEN], "not_a_mapping"),
        (
            {
                "transport": "sse",
                "url": f"{TOKEN}://h.example/mcp",
                "auth_token": TOKEN,
            },
            "url_scheme",
        ),
        (
            {
                "transport": "streamable_http",
                "url": f"http://{TOKEN}/mcp",
                "auth_token": TOKEN,
            },
            "token_over_plain_http",
        ),
    ],
)
def test_a_refusal_of_a_config_built_with_a_token_never_renders_the_token(
    kwargs: Any, code: str
) -> None:
    """A construction refusal is a ConfigurationError whose text, repr, args
    and cause chain hold the refusal word and never the token, a header name,
    a header value or a part of the URL, a credential field of the wrong type
    and an input that is not a mapping included."""
    with pytest.raises(ConfigurationError) as info:
        if isinstance(kwargs, dict):
            MCPServerConfig(name="srv", **kwargs)
        else:
            MCPServerConfig.model_validate(kwargs)
    assert f"({code})" in str(info.value)
    assert TOKEN not in _chain_text(info.value)


@pytest.mark.parametrize(
    ("kwargs", "key"),
    [
        (
            {"transport": "sse", "url": "https://h.example/sse", "auth_tokn": TOKEN},
            "auth_tokn",
        ),
        ({"transport": "stdio", "command": "x", "timout": 5}, "timout"),
    ],
)
def test_a_key_the_config_does_not_declare_is_refused_naming_the_key(
    kwargs: Dict[str, Any], key: str
) -> None:
    """A key the config does not declare is refused when the config is built,
    the refusal naming the key and never its value, so a token under a
    misspelt name is never dropped and the config never connects without it."""
    with pytest.raises(ConfigurationError) as info:
        MCPServerConfig(name="srv", **kwargs)
    assert "(unknown_field)" in str(info.value)
    assert f"'{key}'" in str(info.value)
    assert TOKEN not in _chain_text(info.value)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("transport", "field"),
    [("stdio", "command"), ("sse", "url"), ("streamable_http", "url")],
)
async def test_an_unvalidated_config_without_its_transport_field_is_refused_at_connect(
    transport: str, field: str
) -> None:
    """A config built past validation and lacking the field its transport
    needs is refused before any SDK call, by a ConfigurationError naming it."""
    config = MCPServerConfig.model_construct(name="srv", transport=transport, timeout=2)
    client = MCPClient(config)
    with pytest.raises(MCPError) as info:
        await client.connect()
    assert isinstance(info.value.__cause__, ConfigurationError)
    assert field in str(info.value.__cause__)
    assert transport in str(info.value.__cause__)
    assert _connection_tasks() == []


# 2. The token's text is never rendered.


def test_the_token_is_absent_from_repr_str_and_the_json_dump() -> None:
    config = _config("https://h.example/mcp", headers={"X-A": "1"})
    assert config.auth_token is not None
    assert config.auth_token.get_secret_value() == TOKEN
    rendered = "\n".join(
        [
            repr(config),
            str(config),
            str(config.model_dump(mode="json")),
            str(config.model_dump()),
        ]
    )
    assert TOKEN not in rendered
    assert config.model_dump(mode="json")["auth_token"] == "**********"


def test_a_config_rebuilt_from_its_dump_keeps_the_token_and_its_mask() -> None:
    """A config built from another's model_dump, its auth_token a SecretStr,
    builds, holds the same token and still renders it masked."""
    config = _config("https://h.example/mcp", headers={"X-A": "1"})
    rebuilt = MCPServerConfig(**config.model_dump())
    assert rebuilt.auth_token is not None
    assert rebuilt.auth_token.get_secret_value() == TOKEN
    assert rebuilt == config
    assert TOKEN not in "\n".join(
        [repr(rebuilt), str(rebuilt), str(rebuilt.model_dump())]
    )


# 3. The round trip with the right token.


@pytest.mark.asyncio
async def test_the_right_token_lists_and_calls_tools_through_the_source_and_the_executor() -> (
    None
):
    async with _streamable_http_server() as served:
        source = MCPToolSource([_config(served.url)])
        registry = ToolRegistry()
        registry.add_source(source)
        executor = ToolExecutor(registry)
        async with executor.run():
            assert sorted(registry.get_all_tools()) == ["mcp_srv_echo", "mcp_srv_slow"]
            assert await executor.aexecute("mcp_srv_echo", {"text": "hi"}) == "echo: hi"
        assert source.connected_servers == []
    assert all(
        r.headers.get("authorization") == f"Bearer {TOKEN}" for r in served.gate.seen
    )


@pytest.mark.asyncio
async def test_the_client_lists_and_calls_tools_directly() -> None:
    async with _streamable_http_server() as served:
        async with MCPClient(_config(served.url)) as client:
            assert sorted(t["name"] for t in await client.list_tools()) == [
                "echo",
                "slow",
            ]
            assert (
                await client.call_tool("echo", {"text": "direct"})
            ).result == "echo: direct"


# 4. A wrong or missing token.


@pytest.mark.asyncio
@pytest.mark.parametrize("token", [WRONG_TOKEN, None])
async def test_a_refused_token_is_an_mcp_error_naming_401_without_the_token(
    token: Optional[str], caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.DEBUG)
    async with _streamable_http_server() as served:
        client = MCPClient(_config(served.url, auth_token=token))
        with pytest.raises(MCPError) as info:
            await client.connect()
        assert client._connection_task is None
        assert not client.is_connected
    text = str(info.value)
    assert "401" in text
    assert "refused the credentials" in text
    chain = _chain_text(info.value)
    assert TOKEN not in chain
    assert WRONG_TOKEN not in chain
    assert TOKEN not in caplog.text
    assert WRONG_TOKEN not in caplog.text


# 5. Extra headers.


@pytest.mark.asyncio
async def test_extra_headers_arrive_on_every_request() -> None:
    name, value = EXTRA_HEADER
    async with _streamable_http_server() as served:
        async with MCPClient(_config(served.url, headers={name: value})) as client:
            await client.call_tool("echo", {"text": "x"})
    assert len(served.gate.seen) >= 4
    assert all(r.headers.get(name.lower()) == value for r in served.gate.seen)
    assert all(
        r.headers.get("authorization") == f"Bearer {TOKEN}" for r in served.gate.seen
    )


# 6. A redirect to another origin.


@pytest.mark.asyncio
async def test_a_redirect_to_another_origin_is_not_followed() -> None:
    async with _streamable_http_server() as other:
        async with _streamable_http_server(redirect_to=other.url) as redirecting:
            client = MCPClient(_config(redirecting.url))
            with pytest.raises(MCPError) as info:
                await client.connect()
        assert redirecting.gate.seen
        assert other.gate.seen == []
    assert TOKEN not in _chain_text(info.value)


# 7. Disconnect.


@pytest.mark.asyncio
async def test_disconnect_terminates_the_session_and_leaves_no_connection_task() -> (
    None
):
    async with _streamable_http_server() as served:
        async with MCPClient(_config(served.url)) as client:
            assert _connection_tasks() == ["mcp-connection-srv"]
            await client.disconnect()
            assert client._connection_task is None
            assert not client.is_connected
            assert _connection_tasks() == []
            assert [r.method for r in served.gate.seen][-1] == "DELETE"


# 8. A tool slower than the timeout.


@pytest.mark.asyncio
async def test_a_tool_slower_than_the_timeout_is_a_timeout_error() -> None:
    async with _streamable_http_server() as served:
        async with MCPClient(_config(served.url, timeout=1)) as client:
            with pytest.raises(ToolInvocationError) as info:
                await client.call_tool("slow", {"seconds": 5})
            assert info.value.kind is ToolInvocationError.Kind.TIMEOUT
            assert info.value.retryable
            assert (
                await client.call_tool("echo", {"text": "after"})
            ).result == "echo: after"


# 9. A 401 mid-session.


@pytest.mark.asyncio
async def test_a_401_mid_session_is_a_connection_error_without_the_token(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.DEBUG)
    async with _streamable_http_server() as served:
        async with MCPClient(_config(served.url, timeout=10)) as client:
            assert (
                await client.call_tool("echo", {"text": "first"})
            ).result == "echo: first"
            served.gate.deny = True
            started = asyncio.get_running_loop().time()
            with pytest.raises(ToolInvocationError) as info:
                await client.call_tool("echo", {"text": "second"})
            elapsed = asyncio.get_running_loop().time() - started
            assert info.value.kind is ToolInvocationError.Kind.CONNECTION
            assert info.value.retryable is False
            assert "401" in str(info.value)
            assert elapsed < 8
            assert not client.is_connected
            with pytest.raises(ToolInvocationError) as again:
                await client.call_tool("echo", {"text": "third"})
            assert again.value.kind is ToolInvocationError.Kind.CONNECTION
        assert _connection_tasks() == []
    chain = _chain_text(info.value)
    assert TOKEN not in chain
    assert TOKEN not in caplog.text


# 10. SSE with the token and headers.


@pytest.mark.asyncio
async def test_sse_sends_the_token_and_the_headers_on_every_request() -> None:
    name, value = EXTRA_HEADER
    async with _sse_server() as served:
        config = MCPServerConfig(
            name="srv",
            transport="sse",
            url=served.url,
            auth_token=SecretStr(TOKEN),
            headers={name: value},
            timeout=10,
        )
        async with MCPClient(config) as client:
            assert (
                await client.call_tool("echo", {"text": "sse"})
            ).result == "echo: sse"
    assert len(served.gate.seen) >= 3
    assert all(
        r.headers.get("authorization") == f"Bearer {TOKEN}" for r in served.gate.seen
    )
    assert all(r.headers.get(name.lower()) == value for r in served.gate.seen)


@pytest.mark.asyncio
async def test_sse_with_a_wrong_token_is_an_mcp_error_naming_401() -> None:
    async with _sse_server() as served:
        config = MCPServerConfig(
            name="srv",
            transport="sse",
            url=served.url,
            auth_token=SecretStr(WRONG_TOKEN),
            timeout=10,
        )
        client = MCPClient(config)
        with pytest.raises(MCPError) as info:
            await client.connect()
    assert "401" in str(info.value)
    assert WRONG_TOKEN not in _chain_text(info.value)


# 11. The egress declaration.


@pytest.mark.parametrize(
    ("url", "egress"),
    [
        ("https://mcp.example/mcp", (("mcp.example", 443),)),
        ("http://localhost/mcp", (("localhost", 80),)),
        ("https://mcp.example:8443/mcp", (("mcp.example", 8443),)),
    ],
)
def test_streamable_http_declares_the_server_host_and_port(
    url: str, egress: Tuple[Tuple[str, int], ...]
) -> None:
    client = MCPClient(
        MCPServerConfig(name="srv", transport="streamable_http", url=url)
    )
    assert _mcp_static_egress(client) == egress


@pytest.mark.asyncio
async def test_an_egress_policy_that_denies_the_host_blocks_the_call() -> None:
    async with _streamable_http_server() as served:
        registry = ToolRegistry()
        registry.add_source(MCPToolSource([_config(served.url)]))
        manager = SecurityManager(
            LocalWorkspace(), allowed_egress=[("allowed.example", 443)]
        )
        executor = ToolExecutor(registry, manager)
        async with executor.run():
            assert registry.get_by_name("mcp_srv_echo").network_egress == (
                ("127.0.0.1", served.port),
            )
            with pytest.raises(ToolInvocationError) as info:
                await executor.aexecute("mcp_srv_echo", {"text": "blocked"})
            assert info.value.kind is ToolInvocationError.Kind.EGRESS_DENIED


# 12. Conformance over the real transport.


@pytest.mark.asyncio
async def test_the_source_passes_the_tool_source_suite_over_streamable_http() -> None:
    async with _streamable_http_server() as served:
        report = await check_conformance(
            ToolSourceCase(
                make=lambda: MCPToolSource([_config(served.url)]), timeout_seconds=10
            )
        )
    assert [
        (item.check, item.detail)
        for item in report.findings
        if item.status is not CheckStatus.PASSED
    ] == []


@pytest.mark.asyncio
async def test_a_transport_that_dies_quietly_ends_the_call_as_a_connection_error(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A 401 on the SDK's own notification ends its writer without failing the
    transport, so the call's send meets a closed channel: the client is
    disconnected and the call is CONNECTION, typed, with no raw error."""
    caplog.set_level(logging.DEBUG)
    async with _streamable_http_server() as served:
        async with MCPClient(_config(served.url, timeout=20)) as client:
            served.gate.deny = True
            started = asyncio.get_running_loop().time()
            with pytest.raises(ToolInvocationError) as info:
                await client.call_tool("echo", {"text": "x"})
            elapsed = asyncio.get_running_loop().time() - started
            assert info.value.kind is ToolInvocationError.Kind.CONNECTION
            assert info.value.retryable is False
            assert elapsed < 10
            assert not client.is_connected
            assert client._connection_task is None
            assert _connection_tasks() == []
            served.gate.deny = False
            await client.connect()
            assert (
                await client.call_tool("echo", {"text": "again"})
            ).result == "echo: again"
        assert _connection_tasks() == []
    assert "ping" in str(info.value)
    assert info.value.__cause__ is not None
    assert TOKEN not in _chain_text(info.value)
    assert TOKEN not in caplog.text
