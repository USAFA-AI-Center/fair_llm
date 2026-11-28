<!-- guide: ch01 "The FAIR Agentic Framework Explained", section "How MCP Fits into fairlib"; ch11 "The Agent's Toolkit: Building and Integrating Tools", sections "The MCP Module Inside fairlib", "Composing Local and MCP Tools", "Security Notes You Should Take Seriously"; ch12 "Installing fairlib and Running the Demos", sections "What Each Demo Family Needs", "MCP and External Tooling Demos", "demo_mcp_agent_tool_calling.py"; code from demos/mcp/demo_mcp_agent_tool_calling.py, demos/mcp/demo_mcp_server.py, demos/mcp/notebook_mcp_server.py -->

# MCP

The Model Context Protocol (MCP) lets a server publish tools that any MCP client can call.
fairlib ships both sides.
An `MCPToolSource` gives an agent the tools of MCP servers, and an `MCPServer` serves your own tools.
This tutorial reads two demos.
In the first, one agent uses local file tools and the tools of a search server side by side.
In the second, fairlib serves a tool over MCP, and an agent calls it back.
In the [learning path](index.md) this page comes after the file tools: the same agent loop, with tools from outside the process.
The [MCP tools](../concepts/tools.md#mcp-tools) section explains the source and the server, and [Use MCP tools](../how-to/use-mcp-tools.md) is the short recipe.

## Before you start

Every MCP demo needs the `mcp` extra.

| Demo | Extras | Needs | Default model |
|---|---|---|---|
| `demo_mcp_agent_tool_calling.py` | `local`, `mcp` | a GPU with about 30 GB; the Brave Search MCP server and a Brave Search API key | `qwen25-14b` |
| `demo_mcp_server.py` | `local`, `mcp` | a GPU with about 30 GB; a source checkout with the editable install | `qwen25-14b` |
| `demo_mcp_streamable_http.py` | `local`, `mcp` | a GPU with about 16 GB | `qwen25-7b` |
| `demo_mcp_hostile_server.py` | `local`, `mcp` | a GPU with about 30 GB | `qwen25-14b` |
| `demo_mcp_image_result.py` | `mcp` | Ollama on `localhost:11434`; a source checkout | `qwen3-vl-instruct-16k` (set `FAIR_LLM_DEMO_VLM`) |
| `demo_multi_agent_research_team.py` | `local`, `mcp` | two GPUs, about 60 GB in total; the Brave Search MCP server and a Brave Search API key | `qwen3-coder-30b` |

The search server runs in Docker at `http://localhost:8080/sse`.
Set `BRAVE_MCP_SSE_URL` for another address.
Each search demo's docstring gives the command that starts the server.

Install the extras as [Install](../get-started/install.md#choose-extras) shows.
To run a demo on another model, set `FAIR_LLM_DEMO_MODEL`, as [Provider keys](../get-started/provider-keys.md#models-for-the-demos) shows.

## Local tools and MCP tools in one agent

This demo feeds one `ToolRegistry` from two places.
Two local file tools are registered on it, and an `MCPToolSource` adds the search server's tools.
One agent answers a query that needs both, then takes your queries in the same conversation.

<!-- fmt: off -->

```python title="demos/mcp/demo_mcp_agent_tool_calling.py"
--8<-- "demos/mcp/demo_mcp_agent_tool_calling.py"
```

<!-- fmt: on -->

Run it from the repository root:

```bash
python demos/mcp/demo_mcp_agent_tool_calling.py
```

### What to look for

- **One registry, two kinds of tool.** `build_local_registry` registers a `ListDirTool` and a `ReadFileTool`, both rooted at the demos folder. `registry.add_source(brave)` adds the MCP source to the same registry. The agent plans over one tool list.
- **A failure shows at once.** `brave.add_server(...)` connects to the server when it is called. When the server is not reachable, it raises `MCPError`. The demo then prints the command that starts the server and exits with status 1.
- **Names that cannot collide.** With `tool_prefix="mcp"`, every MCP tool is named `mcp_<server>_<tool>`, such as `mcp_brave-search_brave_web_search`. `print_tools_by_source` prints the tools registered on the registry, then the tools the server offers through `get_tools_by_server`.
- **One connection for every run.** A source outside an `async with` block connects at the start of each run and closes at its end. `async with brave` keeps the connection across the scripted query and every typed one.
- **The same loop.** `on_tool_call` prints each call with its input and its whole result. A local call and an MCP call look the same: the agent picks a named tool, reads an observation and goes on.
- **The tool list can change.** `discover_tools` asks every connected server for its tools again, and the demo prints the server's tools after it. When you quit with `q`, `remove_server` disconnects the server and drops its tools, and the source offers 0 tools.

## Serve a tool over MCP

`MCPServer` serves the tools of a `ToolExecutor` to any MCP client.
It dispatches every call through that executor, so the executor's security manager screens every call.
This demo spawns a small server as a child process and gives an agent its one tool, `save_note`.

The server is `notebook_mcp_server.py`, beside the demo:

<!-- fmt: off -->

```python title="demos/mcp/notebook_mcp_server.py"
--8<-- "demos/mcp/notebook_mcp_server.py"
```

<!-- fmt: on -->

The demo is the client:

<!-- fmt: off -->

```python title="demos/mcp/demo_mcp_server.py"
--8<-- "demos/mcp/demo_mcp_server.py"
```

<!-- fmt: on -->

Run it from the repository root:

```bash
python demos/mcp/demo_mcp_server.py
```

### What to look for

- **The server screens every call.** `build_server` wraps the registry in a `ToolExecutor` that holds a `SecurityManager`, then serves it with `MCPServer(executor, name="notebook")`. `MCPServer` refuses an executor with no security manager, because its clients are external. The server prints nothing, since its stdout is the MCP channel.
- **fairlib spawns the server.** `MCPServerConfig(transport="stdio", command=sys.executable, args=[...])` runs the helper file as a child process. The client talks MCP to it over the child's stdin and stdout.
- **The served tool.** The demo prints the tool as the client offers it: `mcp_notebook_save_note(text)`, with the server's description. The field names come from the input schema the server listed.
- **One server process.** `async with source` keeps the one child process, with its notes, across both requests.
- **A saved note and a refused one.** The client's executor holds no security manager, so every call reaches the server, and any refusal is the server's. The first observation is the server's `Saved note 1` line. The second note quotes a prompt-injection phrase, so the server's executor refuses the call before the tool runs. The model reads that the call was refused because its input holds text the security screen does not allow. The screen's reason stays in the server's log.

## The other demos in this folder

| Demo | What it teaches |
|---|---|
| [`demo_mcp_streamable_http.py`](https://github.com/USAFA-AI-Center/fair_llm/blob/main/demos/mcp/demo_mcp_streamable_http.py) | `MCPServerConfig(transport="streamable_http", url=, auth_token=)` reaches a server over HTTP with a bearer token. `auth_token` is a `SecretStr`, so a repr, an error, a log or a trace shows a mask. When a server refuses the credentials, the connect raises `MCPError`, which names the HTTP status. The tools declare the server's host and port as their egress. |
| [`demo_mcp_hostile_server.py`](https://github.com/USAFA-AI-Center/fair_llm/blob/main/demos/mcp/demo_mcp_hostile_server.py) | An agent fetches a hostile server's report twice: under the shipped settings, where every cap and hygiene switch is off, and hardened inside `settings_overlay`. `max_tools_per_server` keeps the first N tools. `ToolExecutor(max_observation_chars=)` caps each tool result. `ModelRequestEvent` with `capture_rendered_prompt=True` shows the exact prompt. |
| [`demo_mcp_image_result.py`](https://github.com/USAFA-AI-Center/fair_llm/blob/main/demos/mcp/demo_mcp_image_result.py) | `MCPServerConfig(output_media=)` names the media types of a server's results that reach the model. `AbstractTool.output_media` is held to the model's `input_media` before any model call. The observation's text names each block that follows it. |
| [`demo_multi_agent_research_team.py`](https://github.com/USAFA-AI-Center/fair_llm/blob/main/demos/mcp/demo_multi_agent_research_team.py) | A manager from `build_worker_manager` leads three workers wrapped as `WorkerAgentTool`s, and the researcher's only tools come from an `MCPToolSource`. `ToolBatchScheduledEvent`, `ToolCallPreEvent` and `ToolCallPostEvent` show each delegation. |
| [`chart_mcp_server.py`](https://github.com/USAFA-AI-Center/fair_llm/blob/main/demos/mcp/chart_mcp_server.py) | Not a demo: the server `demo_mcp_image_result.py` spawns. Its one tool answers a caption and a PNG chart. |
| [`mcp_hostile_server.py`](https://github.com/USAFA-AI-Center/fair_llm/blob/main/demos/mcp/mcp_hostile_server.py) | Not a demo: the server `demo_mcp_hostile_server.py` spawns. Its tools abuse every text channel into the prompt. |

## Try this next

1. Serve a tool of your own: register it in `build_server` beside `SaveNoteTool`. The client lists it the next time the demo runs.
2. In the first demo, add one more local tool to `build_local_registry`, such as `GrepTool(DEMOS_DIR)`. It joins the same tool list as the search tools.
3. In the first demo, set `tool_prefix` to another word. Every MCP tool name then starts with it.
