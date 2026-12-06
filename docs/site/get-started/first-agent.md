<!-- guide: ch01 "The FAIR Agentic Framework Explained", sections "Getting Started: Your First fairlib Agent", "A Minimal First Example", "The Anatomy of a fairlib Agent"; ch12 "Installing fairlib and Running the Demos", section "Three Good First Modifications"; ch05 "Core Framework Modules (A Deep Dive)", section "The Gateway to the World: The Model Abstraction Layer (modules/mal/)"; code from demos/getting_started/demo_single_agent_calculator.py -->

# Quickstart

This page builds the smallest fairlib agent and runs one question through it.
The agent has one model and one calculator tool.

## The idea

A first agent joins a model, its tools and a planner in one `SimpleAgent`.
Every larger demo repeats this pattern.

## Why it matters

The model is only one component.
The loop around it is what turns it into an agent.
Once you understand this small block of code, new capabilities read as additions to the same architecture.

## A small example

```python
import asyncio

from fairlib import (
    ChatModel,
    HuggingFaceAdapter,
    ReActPlanner,
    SimpleAgent,
    SimpleCalculatorTool,
    ToolRegistry,
)

llm = ChatModel(HuggingFaceAdapter("qwen25-7b", do_sample=False))  # (1)!

registry = ToolRegistry()
registry.register_tool(SimpleCalculatorTool())  # (2)!

planner = ReActPlanner(llm, registry)  # (3)!

agent = SimpleAgent(
    llm=llm,
    planner=planner,  # (4)!
    max_steps=10,  # (5)!
)
print(asyncio.run(agent.arun("What is (100 + 50) / 25?")))  # (6)!
```

1.  The model. A `ChatModel` drives one adapter, and the rest of the agent talks only to the `ChatModel`.
    This line needs the `local` extra and a GPU with about 16 GB.
2.  The tools. The calculator's name is `simple_calculator`.
3.  The planner decides the next step. fairlib ships one planner, `ReActPlanner`.
4.  The agent builds its `ToolExecutor` from the planner's registry.
    The executor finds a tool in the registry, checks the input against the tool's schema, and runs it.
    Pass `tool_executor=` only to configure one, for example with a `SecurityManager`.
5.  A run that takes more steps than this ends in `MaxStepsExceeded`.
6.  One user turn through the loop. It returns the answer text.

The model line is the only line that names a provider.
[Provider keys](provider-keys.md) shows that line for each backend.
The [first agent tutorial](../tutorials/first-agent.md) and the [agent loop](../concepts/agent-loop.md) page follow one question through the loop.

## The full picture

Each part of the agent plays one role:

| Role | Component | Job |
|---|---|---|
| The brain | `ReActPlanner` | Decides the next step. It turns the model's reply into a `ToolCallBatch` or a `FinalAnswer`. |
| The model interface | `ChatModel` and an adapter | Talks to one provider. You change the backend without redesigning the agent. |
| The hands | `ToolRegistry` and `ToolExecutor` | Hold the tools and run the one the planner names. |
| The memory | `SessionLog` | Keeps the current conversation. It carries over from run to run until you reset it. |
| The immune system | `SecurityManager` | Screens each tool call's input. It acts only when you pass it to the `ToolExecutor`. |

The calculator demo builds the same agent.
It also sets a role and prints each tool call as it happens:

```bash
python demos/getting_started/demo_single_agent_calculator.py
```
