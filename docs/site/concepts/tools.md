<!-- guide: ch11 "The Agent's Toolkit: Building and Integrating Tools", sections "What a fairlib Tool Is", "The Three Parts Every Beginner Should Care About", "The Tool Lifecycle", "What the Executor Does Around Every Call", "Declaring What a Tool Touches", "Why the Description Matters So Much", "MCP Tools: Extending fairlib Beyond Local Classes", "The MCP Module Inside fairlib", "Composing Local and MCP Tools", "A Tool Builder Checklist"; ch02 "Under the Hood - How a fairlib Agent Thinks and Acts", section "From Thought to Action: The ToolExecutor" -->

# Tools

Tools are how the model's reasoning touches the world.
A tool is a Python class with typed input and output.
This page covers the tool contract, what a tool declares, the registry and executor that run it, MCP tools, and how to prove a tool.

## The idea

A tool implements `AbstractTool`, the contract in `core/interfaces/tools.py`.
It declares five attributes:

- `name`, which the model calls the tool by;
- `description`, which tells the model what the tool is for;
- `input_schema`, a Pydantic model whose fields are what the tool takes;
- `output_schema`, a subclass of `ToolOutput` that holds what the tool returns;
- `side_effect`, such as `SideEffect.READ_ONLY` or `SideEffect.MUTATING`.

It implements one abstract method, `#!python async def acall(self, tool_input, context)`.
`acall` receives an `input_schema` instance that the executor has already validated.
It returns an `output_schema` instance.

A `ToolRegistry` holds the tools.
A `ToolExecutor` runs each call the planner returns.

## Why it matters

A model should not be trusted to do some tasks on its own.
Exact arithmetic, live information and deterministic program logic belong in code.
A tool puts that code behind a name, a schema and a description.

The pattern to remember: descriptions drive selection, code performs the work, and observations drive the next step.

## A small example

This tool writes text into a controlled output directory.
fairlib's own `WriteFileTool` is the full version of the idea.

```python
import asyncio
from pathlib import Path

from pydantic import BaseModel, Field

from fairlib import (
    AbstractTool,
    SideEffect,
    TextResult,
    ToolCallContext,
    ToolInvocationError,
)


class WriteInput(BaseModel):
    filename: str = Field(description="A plain file name, with no directory.")
    content: str = Field(description="The text to write.")


class FileWriterTool(AbstractTool):
    name = "file_writer"
    description = (
        "Write text content to a file inside the safe output directory. "
        "Use it when the user asks you to save notes, text, reports, or code."
    )
    input_schema = WriteInput
    output_schema = TextResult  # (1)!
    side_effect = SideEffect.MUTATING
    output_dir = Path("agent_output")

    async def acall(
        self, tool_input: WriteInput, context: ToolCallContext
    ) -> TextResult:
        filename = tool_input.filename
        if filename in ("", "..") or Path(filename).name != filename:
            raise ToolInvocationError(  # (2)!
                f"'{filename}' is not a plain file name.", tool_name=self.name
            )
        path = self.output_dir / filename
        await asyncio.to_thread(self.output_dir.mkdir, exist_ok=True)  # (3)!
        await asyncio.to_thread(path.write_text, tool_input.content, "utf-8")
        return TextResult(
            result=f"Wrote {len(tool_input.content)} characters to {path}"
        )
```

1.  `TextResult` renders its text as written.
    The default `ToolOutput` renders the output as JSON.
2.  The schema already checked the input's fields.
    `acall` checks only what the schema cannot: that the name has no directory part.
3.  The file calls block, so the tool hands them to a thread.
    The event loop stays free for other calls.

Register the tool, then give the same registry to the planner and the executor:

```python
from fairlib import ReActPlanner, SimpleAgent, ToolExecutor, ToolRegistry

registry = ToolRegistry()
registry.register_tool(FileWriterTool())

planner = ReActPlanner(llm, registry)
agent = SimpleAgent(llm, planner, tool_executor=ToolExecutor(registry))
```

`ToolRegistry` refuses a tool that lacks one of the five attributes.
It also refuses a second tool under a name it already holds.
Both refusals raise `ConfigurationError`.
The name `final_answer` is reserved: the planner uses it to end a task.

## The full picture

### The catalog the model reads

The model never reads your class.
It reads the tool catalog, which the planner generates from the registry for every request.
For the file writer, the entry reads (wrapped here):

```text
- file_writer: Write text content to a file inside the safe output
  directory. Use it when the user asks you to save notes, text, reports,
  or code.
    filename (string, required): A plain file name, with no directory.
    content (string, required): The text to write.
    Example call: {"tool_name": "file_writer", "tool_input":
      {"filename": "[filename]", "content": "[content]"}}
```

You write two things: the `description`, and a `Field(description=...)` on each input field.
A vague description leads to vague tool use.
The [Prompts](prompts.md) page covers the rest of the prompt.

### What the executor does around every call

`ToolExecutor` is the concrete class that runs tools.
You do not write one.
You pass it a registry, and the agent drives it.
For each call, it does this work in order:

1.  It finds the tool by name.
    An unknown name fails the call, and the observation lists the tool names.
2.  It validates the input against `input_schema`.
    A missing field, a wrong type or an undeclared key is refused with `ToolInputValidationError`.
3.  It asks the authorizers, if any, whether the call may run.
    A `Deny` stops the call before the tool runs.
4.  It applies the security manager, when it holds one.
5.  It runs `acall`, in the agent's process or in a child, as the tool's declarations and the compute bounds ask.
6.  It turns an untyped exception from `acall` into `ToolInvocationError`.
    Every `ToolInvocationError` carries `tool_name`, so a caller routes on it without parsing text.
7.  It renders the output with `render()` into the observation.

A failed call never raises out of the batch.
It becomes a result that carries the typed error.
Its observation is the error's text.
The model reads that observation on the next step and can repair the call.
So `acall` raises `ToolInvocationError` when it cannot finish.
It never returns an error string.

The executor reports each call as typed events: a `ToolCallPreEvent` before dispatch and exactly one `ToolCallPostEvent` after it.
The [Events and errors](events.md) page covers them.
The [agent loop](agent-loop.md#the-executor) page shows which calls run at the same time.

### Declaring what a tool touches

A tool tells fairlib what it touches through declarations on the class.
The executor and the security manager read them.
The tool does not enforce them itself.

| Declaration | What it states |
|---|---|
| `side_effect` | Required. `MUTATING` if the tool changes local state at all. `EXTERNAL_READ` if it only reads from outside and repeating the call is harmless. `EXTERNAL` if it reaches outside in any other way. Otherwise `READ_ONLY`. |
| `reaches_network`, `network_egress` | A tool that opens network connections sets `reaches_network = True`. It lists each `(host, port)` it connects to in `network_egress`. |
| `isolation` | Where `acall` itself runs. See below. |
| `exec_isolation` | The level at which each command or program the tool runs through its workspace runs. |
| `path_grants` | The host paths an isolated child may read and write, as `PathGrants(read=..., write=...)`. Only a `MUTATING` tool declares a write path. |

`isolation` takes `None` or an `IsolationLevel`:

- With `None`, the default, `acall` runs in the agent's process unless a compute bound names the tool.
- `IsolationLevel.BOUNDED` runs it in a resource-bounded child once compute bounds are configured.
- `IsolationLevel.ISOLATED` always runs it in a confined child.

A tool declares `isolation` when its own Python must run in the child.
It declares `exec_isolation` when it runs commands.
Such a tool's `acall` stays in the agent's process.
Each command runs in a child.
A tool declares one of the two, never both.
`ShellTool`, `CodeExecutionTool` and `RunPythonTool` declare `exec_isolation = IsolationLevel.ISOLATED`.

!!! warning "The security manager acts only when the executor holds one"
    With no `SecurityManager`, nothing is screened.
    A tool that must run in a child is then refused.
    Pass one to every `ToolExecutor` whose tools touch files, programs or the network.
    The [Security](security.md) page covers it.

### MCP tools

A local class is one way to give an agent a tool.
MCP (Model Context Protocol) is the other.
An agent uses the tools of an MCP server through the same planner, registry and executor.

An `MCPToolSource` connects to one or more MCP servers, each described by an `MCPServerConfig`.
Pass it to `ToolRegistry.add_source`:

```python
from fairlib import MCPServerConfig, MCPToolSource, SimpleCalculatorTool, ToolRegistry

registry = ToolRegistry()
registry.register_tool(SimpleCalculatorTool())

registry.add_source(  # (1)!
    MCPToolSource(
        [
            MCPServerConfig(
                name="filesystem",
                transport="stdio",
                command="python",
                args=["your_mcp_server.py"],
            )
        ]
    )
)
```

1.  Every tool of this source is named `mcp_<server>_<tool>`.

The source wraps each tool a server declares so it satisfies `AbstractTool`, with `side_effect` set to `EXTERNAL`.
Its `tool_prefix`, `"mcp"` by default, starts every tool's name.
So an MCP tool cannot collide with a local one.
A second source in the same registry takes its own `tool_prefix`:

```python
import os

registry.add_source(
    MCPToolSource(
        [
            MCPServerConfig(
                name="docs",
                transport="streamable_http",
                url="https://mcp.example.edu/mcp",
                auth_token=os.environ["DOCS_MCP_TOKEN"],
            )
        ],
        tool_prefix="hosted",
    )
)
```

`transport` is `"stdio"` for a subprocess server, `"streamable_http"` for an HTTP server, or `"sse"` for the older SSE transport.
Each run connects to the servers and raises `MCPError` when one cannot be reached.
A name the registry or another source already holds is refused with `ConfigurationError`.

`ToolSource` is an interface.
You can write one for another kind of remote catalog.

### Prove a tool

Run fairlib's tool conformance suite on a tool before a model calls it.
The suite dispatches the tool through a real registry and executor, the way an agent does:

```python
import asyncio

from fairlib import ToolCase, check_conformance


async def check_file_writer() -> None:
    report = await check_conformance(
        ToolCase(
            make=FileWriterTool,
            example_input={"filename": "notes.txt", "content": "hello"},  # (1)!
            failing_input={"filename": "../notes.txt", "content": "hello"},  # (2)!
        )
    )
    print(report.render())


asyncio.run(check_file_writer())
```

1.  A call that must succeed.
2.  A call the tool must refuse with `ToolInvocationError`.

The report gives each check one line: passed, failed, not applicable, or not observed.
A report with a check not observed says "not proven" rather than "conforms".
For the file writer, the `observation_backstop` check is not observed.
That check needs an observation long enough to cut.
The file writer's observation is only 44 characters.

Awaiting `acall` directly skips every check the executor makes.

### A tool builder checklist

- Is the tool narrow? A model does better with several clear tools than with one sprawling tool.
- Is the input small and explicit, and does each field carry a description?
- Is the description specific enough to tell the tool apart from nearby tools?
- Does a failure raise `ToolInvocationError`?
- Does the tool declare what it touches: its `side_effect`, its network targets and its isolation?
- Have you run `check_conformance(ToolCase(...))` on it?
