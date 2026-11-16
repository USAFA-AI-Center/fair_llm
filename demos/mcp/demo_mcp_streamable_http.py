# demos/mcp/demo_mcp_streamable_http.py
"""
Connect an agent to a token-protected MCP server over Streamable HTTP.

Overview:
    This demo starts a small MCP server in this process, served over
    Streamable HTTP on a loopback port behind a gate that requires a bearer
    token, the way a hosted MCP server is served. It first tries to connect
    with a wrong token, so you see the typed refusal fairlib raises, naming
    the HTTP status and never the token. Then it connects with the right
    token through an MCPToolSource, gives an agent the server's tools, and
    asks a question only the server can answer.

Teaches:
    - MCPServerConfig(transport="streamable_http", url=, auth_token=): the
        HTTP transport hosted MCP servers offer, with the token sent as the
        Authorization header on every request
    - auth_token is a SecretStr: the config's repr shows a mask, never the
        token, and so does any error, log or trace
    - MCPError at connect: a server that refuses the credentials is named
        by its HTTP status
    - MCPToolSource and ToolRegistry.add_source: the server's tools offered
        on a registry, named mcp_<server>_<tool>
    - The egress declaration: the tool declares the server's host and port,
        so a network egress policy can see it

You will see:
    The refusal of the wrong token, the config with its token masked, the
    tools the server offers, each tool call with the input the model wrote
    and the observation it read back, and the agent's answer.

Prerequisites:
    - Packages: pip install "fair-llm[local,mcp]"
    - Hardware: a GPU with about 16 GB
    - Model: qwen25-7b; set FAIR_LLM_DEMO_MODEL to override

Run:
    python demos/mcp/demo_mcp_streamable_http.py
"""

import asyncio
import os
import secrets
from typing import Any, Callable

import uvicorn
from mcp.server.fastmcp import FastMCP
from pydantic import SecretStr
from starlette.responses import JSONResponse

from fairlib import (
    ChatModel,
    HuggingFaceAdapter,
    MCPError,
    MCPServerConfig,
    MCPToolSource,
    ReActPlanner,
    SimpleAgent,
    ToolCallPostEvent,
    ToolExecutor,
    ToolRegistry,
)

MODEL_NAME = os.getenv("FAIR_LLM_DEMO_MODEL", "qwen25-7b")

OFFICES = {
    "smith": ("Fairchild Hall 2F31", "Tuesday and Thursday, 1400 to 1600"),
    "okafor": ("Fairchild Hall 2E12", "Monday, 0900 to 1100"),
    "lindqvist": ("McDermott Library 3C04", "Wednesday, 1300 to 1500"),
}

REQUEST = "Where is Dr. Austin Smith's office, and when are the office hours?"


def build_directory_server() -> FastMCP:
    """An MCP server with one tool: the faculty directory lookup."""
    server = FastMCP("directory", log_level="WARNING")

    @server.tool()
    def office_of(last_name: str) -> str:
        """Return a faculty member's office and office hours by last name."""
        entry = OFFICES.get(last_name.strip().lower().removeprefix("dr. "))
        if entry is None:
            return f"No faculty member named {last_name!r} in the directory."
        office, hours = entry
        return f"Office {office}; office hours {hours}."

    return server


class BearerGate:
    """An ASGI middleware that answers 401 to any request without the token."""

    def __init__(self, app: Callable[..., Any], token: str) -> None:
        self.app = app
        self.token = token

    async def __call__(self, scope: Any, receive: Any, send: Any) -> None:
        if scope["type"] == "http":
            headers = dict(scope["headers"])
            expected = f"Bearer {self.token}".encode()
            if headers.get(b"authorization") != expected:
                refusal = JSONResponse({"error": "unauthorized"}, status_code=401)
                await refusal(scope, receive, send)
                return
        await self.app(scope, receive, send)


async def start_server(token: str) -> tuple[uvicorn.Server, asyncio.Task[None], str]:
    """Serve the gated directory server on a free loopback port; return its URL."""
    app = BearerGate(build_directory_server().streamable_http_app(), token)
    config = uvicorn.Config(app, host="127.0.0.1", port=0, log_level="warning")
    server = uvicorn.Server(config)
    task = asyncio.create_task(server.serve())
    while not server.started and not task.done():
        await asyncio.sleep(0.05)
    if task.done():
        # A server that stopped before it started, such as one whose bind
        # failed, ends the demo with that failure.
        await task
    port = server.servers[0].sockets[0].getsockname()[1]
    return server, task, f"http://127.0.0.1:{port}/mcp"


def on_tool_call(event: ToolCallPostEvent) -> None:
    """Print the input the model wrote and the observation it read back."""
    print(f"  [{event.tool_name}] input: {event.tool_input}")
    print(f"  [{event.tool_name}] observation: {event.observation}")


async def main() -> None:
    print(f"Loading {MODEL_NAME} via the HuggingFaceAdapter...")
    llm = ChatModel(
        HuggingFaceAdapter(MODEL_NAME, do_sample=False), options={"max_tokens": 256}
    )

    token = secrets.token_urlsafe(24)
    server, server_task, url = await start_server(token)
    print(f"\nThe directory server is up at {url}, behind a bearer-token gate.")

    # A wrong token: the server answers 401, and fairlib raises a typed
    # MCPError naming the status. The token is nowhere in it.
    wrong = MCPServerConfig(
        name="directory",
        transport="streamable_http",
        url=url,
        auth_token=SecretStr("not-it"),
    )
    print("\nConnecting with a wrong token...")
    try:
        async with MCPToolSource([wrong]):
            pass
    except MCPError as error:
        print(f"  MCPError: {error}")

    # The right token. Plain http is accepted here because the host is
    # loopback; a token to any other host travels over https only.
    config = MCPServerConfig(
        name="directory",
        transport="streamable_http",
        url=url,
        auth_token=SecretStr(token),
    )
    print(f"\nThe config, with its token masked: {config!r}")

    source = MCPToolSource([config])
    registry = ToolRegistry()
    registry.add_source(source)
    # A source no block holds connects at the start of each run and closes at
    # its end. Holding it lists the tools before the run, over the connection
    # the run then uses.
    async with source:
        print("\nThe tools the directory server offers, as this client names them:")
        for name, tool in source.get_tools_by_server("directory").items():
            print(f"  {name}: {tool.description}")
            print(f"    declared egress: {tool.network_egress}")

        agent = SimpleAgent(
            llm=llm,
            planner=ReActPlanner(llm, registry),
            tool_executor=ToolExecutor(registry),
            max_steps=4,
        )
        agent.events.subscribe(ToolCallPostEvent, on_tool_call)
        print(f"\nRequest: {REQUEST}")
        answer = await agent.arun(REQUEST)
        print(f"Answer: {answer}")

    server.should_exit = True
    await server_task
    print("\nThe directory server is down.")


if __name__ == "__main__":
    asyncio.run(main())
