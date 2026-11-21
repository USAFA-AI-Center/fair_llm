<!-- guide: ch03 "Advanced Capabilities - From Single Agents to Collaborative Systems", sections "Multi-Agent Collaboration: The "Committee of Agents"", "Technical Implementation:"; ch10 "The Network - Architecting Agent Communication", section "Where a Communicator Plugs In" -->

# How to build a team

Build a team when one agent's task spans several domains.
Each worker gets a narrow role and its own tools, and a manager delegates to them.
In fairlib a worker is a tool: the manager's model calls it like any other tool.

## 1. Build each worker

A worker is an ordinary `SimpleAgent` with a `role_description` and its own tools:

```python
from fairlib import (
    ReActPlanner,
    SimpleAgent,
    SimpleCalculatorTool,
    ToolExecutor,
    ToolRegistry,
)


def create_worker(llm, tools, role):
    registry = ToolRegistry()
    for tool in tools:
        registry.register_tool(tool)
    return SimpleAgent(
        llm,
        ReActPlanner(llm, registry),
        tool_executor=ToolExecutor(registry),
        role_description=role,
    )


analyst = create_worker(
    llm,
    [SimpleCalculatorTool()],
    "Analyst: works out one math question with a calculator.",
)
registrar = create_worker(
    llm, [RoomFinderTool()], "Registrar: finds where a course meets."
)
```

`RoomFinderTool` is the tool from [How to add a tool](add-a-tool.md).

## 2. Wrap each worker as a tool

`WorkerAgentTool` wraps any agent as a typed tool.
The manager reads its `description` in the tool catalog:

```python
from fairlib import SideEffect, WorkerAgentTool

workers = [
    WorkerAgentTool(
        analyst,
        name="analyst",
        description=analyst.role_description,
        side_effect=SideEffect.READ_ONLY,  # (1)!
    ),
    WorkerAgentTool(
        registrar,
        name="registrar",
        description=registrar.role_description,
        side_effect=SideEffect.READ_ONLY,
    ),
]
```

1.  Workers run side by side only when they declare `READ_ONLY` or `EXTERNAL_READ`.
    The default, `EXTERNAL`, runs delegations one at a time.

## 3. Build the manager

`build_worker_manager` builds the manager as a plain `SimpleAgent` over the worker tools:

```python
from fairlib import build_worker_manager

manager = build_worker_manager(llm, workers)
print(await manager.arun("Where does CS 210 meet, and what is 37 * 43?"))
```

The manager's model calls a worker with `{"subtask": "..."}`.
The worker runs its own loop on a fresh session log.
Only its final answer comes back to the manager, as the call's observation.

## The result

The manager's first reply holds an `"actions"` array with both delegations:

```json
{"thought": "Two independent parts.", "actions": [
  {"tool_name": "registrar", "tool_input": {"subtask": "Find the room for CS 210."}},
  {"tool_name": "analyst", "tool_input": {"subtask": "Calculate 37 * 43."}}]}
```

The executor runs the two at once.
A `ToolBatchScheduledEvent` on `manager.events` shows them in one parallel group.
Each worker's answer becomes an observation, and the manager answers:

```text
CS 210 meets in Fairchild 2E12, and 37 * 43 is 1591.
```

A worker that fails becomes a failure observation for the manager.
A security refusal that ends the worker's run is the exception: it ends the manager's run too.

??? note "Collect each worker's summary"
    In step 3, add `communicator=mail`.
    Each worker's summary then reaches your own code after the run:

    ```python
    from fairlib import InMemoryCommunicator

    mail = InMemoryCommunicator()
    manager = build_worker_manager(llm, workers, communicator=mail)

    summary = await mail.areceive_message("manager")  # (1)!
    ```

    1.  `None` when no summary waits.
        The summary is a role `"tool"` message, and its metadata names the worker.

    A worker tool posts to one team, so each team needs its own `WorkerAgentTool` instances.
    The manager's model never reads the mailbox.

## See also

- Concept: [The agent loop](../concepts/agent-loop.md#the-executor), for which calls run at the same time, and [Security](../concepts/security.md#the-capability-bag), for the grants a worker runs under.
- Demos in `demos/multi_agent/`:
    - [`demo_worker_fanout.py`](https://github.com/USAFA-AI-Center/fair_llm/blob/main/demos/multi_agent/demo_worker_fanout.py): two workers delegated in one turn and run at once;
    - [`demo_multi_agent_isolation.py`](https://github.com/USAFA-AI-Center/fair_llm/blob/main/demos/multi_agent/demo_multi_agent_isolation.py): a capability bag that narrows what one worker may do;
    - [`demo_custom_communicator.py`](https://github.com/USAFA-AI-Center/fair_llm/blob/main/demos/multi_agent/demo_custom_communicator.py): a communicator of your own, proved and passed to the manager.
- Guide: chapter "Advanced Capabilities - From Single Agents to Collaborative Systems", section "Multi-Agent Collaboration: The Committee of Agents"; chapter "The Network - Architecting Agent Communication", section "Where a Communicator Plugs In".
