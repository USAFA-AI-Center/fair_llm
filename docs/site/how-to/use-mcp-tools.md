<!-- guide: ch01 "The FAIR Agentic Framework Explained", section "How MCP Fits into fairlib"; ch05 "Core Framework Modules (A Deep Dive)", section "The MCP Integration Layer (modules/mcp/)"; ch11 "The Agent's Toolkit: Building and Integrating Tools", sections "The MCP Module Inside fairlib", "Composing Local and MCP Tools", "Security Notes You Should Take Seriously"; ch13 "Installing fairlib and Running the Demos", section "MCP and External Tooling Demos" -->

# How to use MCP tools

Use MCP tools when a capability lives in an MCP server rather than in a Python class of your project.
An `MCPToolSource` offers the server's tools on your `ToolRegistry`, beside your local tools.
The MCP components need the `mcp` extra: `pip install "fair-llm[mcp]"`.

## 1. Add the server's tools to the registry

An `MCPServerConfig` names one server and how to reach it.
Register your local tools as usual, then pass an `MCPToolSource` of the server to `ToolRegistry.add_source`:

```python
import sys

from fairlib import MCPServerConfig, MCPToolSource, SimpleCalculatorTool, ToolRegistry

notebook = MCPServerConfig(
    name="notebook",
    transport="stdio",  # (1)!
    command=sys.executable,
    args=["notebook_mcp_server.py"],
)
registry = ToolRegistry()
registry.register_tool(SimpleCalculatorTool())
source = MCPToolSource([notebook])
registry.add_source(source)  # (2)!
```

1.  fairlib starts a `stdio` server as a child process and talks to it over its stdin and stdout.
2.  Every tool of this source is named `mcp_<server>_<tool>`, such as `mcp_notebook_save_note`.

[Tools](../concepts/tools.md#mcp-tools) shows a Streamable HTTP server and a second source under its own `tool_prefix`.

## 2. Build the agent on that registry

The planner and the executor use the registry as they use one with no source:

```python
from fairlib import ReActPlanner, SimpleAgent, ToolExecutor

agent = SimpleAgent(
    llm, ReActPlanner(llm, registry), tool_executor=ToolExecutor(registry)
)
print(await agent.arun("Save this note: Dentist moved to Friday at 3pm."))
```

Each run connects to the servers and closes them at its end.
A server that cannot be reached raises `MCPError`.

## 3. Keep the connection across runs

Closing a stdio server ends its child process, and so its state.
Hold the source with `async with` to keep one connection for several runs:

```python
async with source:
    print(list(source.get_tools_by_server("notebook")))
    await agent.arun("Save this note: Dentist moved to Friday at 3pm.")
    await agent.arun("Save this note: Call the bank.")
```

## The result

Inside the block, both runs reach one server process:

```text
['mcp_notebook_save_note']
mcp_notebook_save_note True Saved note 1: Dentist moved to Friday at 3pm.
mcp_notebook_save_note True Saved note 2: Call the bank.
```

Without the block, each run starts a fresh server, and both notes read `Saved note 1`.
Each line comes from a `ToolCallPostEvent` callback that prints `tool_name`, `succeeded` and `observation`, as in [How to subscribe to events](subscribe-to-events.md).

!!! warning "A server's text is text you did not write"
    A server writes its tool names, descriptions, schemas and results, and all of it reaches the model.
    Trust a server only as far as you trust its owner.
    `MCPServerConfig` caps what one server adds to the catalog: `max_tool_description_chars`, `max_tool_schema_properties` and `max_tools_per_server`.
    `ToolExecutor(registry, max_observation_chars=...)` caps each tool result.
    Every cap is 0, off, by default.
    Caps and text hygiene bound and clean the text.
    They do not judge what a tool result claims.

??? note "Serve your own tools over MCP"
    `MCPServer` serves the tools of a `ToolExecutor` over stdio, so other MCP clients can call them:

    ```python
    from fairlib import LocalWorkspace, MCPServer, SecurityManager, ToolExecutor

    executor = ToolExecutor(registry, SecurityManager(LocalWorkspace()))
    MCPServer(executor).run()
    ```

    Every call goes through that executor, so its security manager screens each one.
    `MCPServer` refuses an executor with no security manager with `ConfigurationError`.

## See also

- Concept: [Tools](../concepts/tools.md#mcp-tools), and [Security](../concepts/security.md) for the manager that screens a served call.
- Demos in `demos/mcp/`:
    - [`demo_mcp_agent_tool_calling.py`](https://github.com/USAFA-AI-Center/fair_llm/blob/main/demos/mcp/demo_mcp_agent_tool_calling.py): local file tools and a search server's tools in one agent;
    - [`demo_mcp_streamable_http.py`](https://github.com/USAFA-AI-Center/fair_llm/blob/main/demos/mcp/demo_mcp_streamable_http.py): a token-protected server over Streamable HTTP, and the typed refusal of a wrong token;
    - [`demo_mcp_server.py`](https://github.com/USAFA-AI-Center/fair_llm/blob/main/demos/mcp/demo_mcp_server.py): your own tool served with `MCPServer` and called back through `MCPToolSource`.
- Guide: chapter "The Agent's Toolkit: Building and Integrating Tools", sections "The MCP Module Inside fairlib" and "Composing Local and MCP Tools".
