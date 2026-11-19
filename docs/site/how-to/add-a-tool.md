<!-- guide: ch11 "The Agent's Toolkit: Building and Integrating Tools", sections "What a fairlib Tool Is", "The Three Parts Every Beginner Should Care About", "The Tool Lifecycle", "3. Implement the Tool Class", "4. Register the Tool", "5. Let the Agent Use It", "What the Executor Does Around Every Call", "Declaring What a Tool Touches" -->

# How to add a tool

Add a tool when the agent needs something a model should not do on its own: exact math, a lookup in your data, or a call to a service.
This recipe writes a small lookup tool, gives it to an agent and shows what the model reads.

## 1. Describe the input

The input is a Pydantic model.
Give each field a description, because the model reads it.

```python
from pydantic import BaseModel, Field


class RoomInput(BaseModel):
    course: str = Field(description="A course number, such as 'CS 210'.")
```

## 2. Write the tool class

A tool implements `AbstractTool`.
It declares five attributes and implements `acall`:

```python
from fairlib import (
    AbstractTool,
    SideEffect,
    TextResult,
    ToolCallContext,
    ToolInvocationError,
)

ROOMS = {"CS 210": "Fairchild 2E12", "CS 364": "Fairchild 6H40"}


class RoomFinderTool(AbstractTool):
    name = "room_finder"  # (1)!
    description = (
        "Find the classroom where a course meets. "
        "Use it when the user asks where a class is."
    )
    input_schema = RoomInput
    output_schema = TextResult  # (2)!
    side_effect = SideEffect.READ_ONLY  # (3)!

    async def acall(
        self, tool_input: RoomInput, context: ToolCallContext
    ) -> TextResult:
        room = ROOMS.get(tool_input.course)
        if room is None:
            raise ToolInvocationError(  # (4)!
                f"No room is listed for '{tool_input.course}'.", tool_name=self.name
            )
        return TextResult(result=f"{tool_input.course} meets in {room}.")
```

1.  The name the model calls the tool by.
    `final_answer` is reserved.
2.  `TextResult` renders its text as written.
    A `ToolOutput` subclass of your own decides its observation text in `render()`.
3.  The tool only reads.
    A tool that changes state declares `MUTATING`, and one that reaches the network declares more.
    The [Tools](../concepts/tools.md#declaring-what-a-tool-touches) page lists the declarations.
4.  A tool that cannot finish raises `ToolInvocationError`.
    It never returns an error string.

`acall` receives input the executor has already checked against `RoomInput`.
It checks only what the schema cannot.

## 3. Register it

Put the tool in a `ToolRegistry`.
Give the same registry to the planner and the executor:

```python
from fairlib import ReActPlanner, SimpleAgent, ToolExecutor, ToolRegistry

registry = ToolRegistry()
registry.register_tool(RoomFinderTool())

planner = ReActPlanner(llm, registry)
agent = SimpleAgent(llm, planner, tool_executor=ToolExecutor(registry))
```

`llm` is the `ChatModel` from the [Quickstart](../get-started/first-agent.md).

## 4. Read what the model reads

The planner generates the tool catalog from the registry:

```python
print(planner.render_system_prompt())
```

The tool's entry in that prompt reads:

```text
- room_finder: Find the classroom where a course meets. Use it when the user asks where a class is.
    course (string, required): A course number, such as 'CS 210'.
    Example call: {"tool_name": "room_finder", "tool_input": {"course": "[course]"}}
```

## The result

Run the agent:

```python
print(await agent.arun("Where does CS 210 meet?"))
```

The model calls the tool, reads its observation and answers:

```text
CS 210 meets in Fairchild 2E12.
```

A course the tool does not know fails the call.
The failure does not end the run.
The model reads the error's text as the observation and decides what to do next.

Before you rely on the tool, [run the tool conformance suite](run-conformance.md) on it.

## See also

- Concept: [Tools](../concepts/tools.md), and [The agent loop](../concepts/agent-loop.md#the-executor) for what the executor does with each call.
- Demos in `demos/custom_tools/`:
    - [`demo_tool_catalog_and_validation.py`](https://github.com/USAFA-AI-Center/fair_llm/blob/main/demos/custom_tools/demo_tool_catalog_and_validation.py): a nested input schema, the catalog generated from it, and the rejections of malformed calls.
    - [`demo_typed_tool_registry.py`](https://github.com/USAFA-AI-Center/fair_llm/blob/main/demos/custom_tools/demo_typed_tool_registry.py): give an agent one named group of a larger registry.
    - [`demo_per_run_tool_state.py`](https://github.com/USAFA-AI-Center/fair_llm/blob/main/demos/custom_tools/demo_per_run_tool_state.py): a tool that keeps its state per run.
- Guide: chapter "The Agent's Toolkit: Building and Integrating Tools", sections "The Tool Lifecycle" and "Declaring What a Tool Touches".
