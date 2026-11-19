<!-- guide: addendum "Addendum: The Agent's Cognitive Data Pipeline", section "A Final Debugging Perspective"; ch11 "The Agent's Toolkit: Building and Integrating Tools", section "What the Executor Does Around Every Call" -->

# How to subscribe to events

Subscribe to events when your code must react to what an agent does: show progress, log tool calls, or keep a record of a run.
Every `SimpleAgent` run publishes typed events on its `AgentEventBus`.
Read them there, rather than counting messages or matching error text.

## 1. Write a callback for one event type

A callback takes the event and returns nothing:

```python
from fairlib import AgentStepEvent, ToolCallPostEvent


def on_step(event: AgentStepEvent) -> None:
    print(f"step {event.step} of {event.max_steps}")


def on_tool(event: ToolCallPostEvent) -> None:
    print(f"  {event.tool_name} -> {event.observation}")
```

Subscribers run inside the agent loop, so keep each one fast.

## 2. Subscribe it on the agent's bus

The agent's bus is `agent.events`.
`subscribe` takes an event type and a callback, and returns a handle:

```python
step_handle = agent.events.subscribe(AgentStepEvent, on_step)
agent.events.subscribe(ToolCallPostEvent, on_tool)

print(await agent.arun("What is 18 + 27?"))

agent.events.unsubscribe(step_handle)
```

To share one bus between several components, create an `AgentEventBus` and pass it to the agent as `events=`.

## 3. Or take every event

`subscribe_all` takes a callback for every event.
It also receives each session log record as the log appends it:

```python
def on_any(event: object) -> None:
    print(type(event).__name__)


agent.events.subscribe_all(on_any)
```

Subscribing to the base class `FairlibEvent` is refused with `EventBusError`, because no event has that exact type.

## 4. Record the whole run

A `TraceRecorder` subscribes to the bus and keeps the run as an `AgentRunTrace`:

```python
from fairlib import AgentRunTrace, TraceRecorder

recorder = TraceRecorder(agent.events)
answer = await recorder.arun(agent, "What is 18 + 27?")
await recorder.trace.save("run_trace.json")

trace = await AgentRunTrace.load("run_trace.json")  # (1)!
```

1.  The trace holds every event of the run in order, how the run ended and its answer.
    The recorder keeps the trace even when the run raises.

## The result

With the step and tool callbacks, a calculator agent prints:

```text
step 0 of 10
  simple_calculator -> The result of '18 + 27' is 45
step 1 of 10
18 + 27 is 45.
```

The `subscribe_all` callback sees the whole run in order.
It starts with the session's `Status` and `Commit` records and `AgentRunStartEvent`, and ends with `AgentRunEndEvent`.

## See also

- Concept: [Events and errors](../concepts/events.md), with the events of each stage and the errors a run raises.
- Demos in `demos/events/`:
    - [`demo_event_bus.py`](https://github.com/USAFA-AI-Center/fair_llm/blob/main/demos/events/demo_event_bus.py): a live activity monitor built from subscriptions alone;
    - [`demo_subscribe_all.py`](https://github.com/USAFA-AI-Center/fair_llm/blob/main/demos/events/demo_subscribe_all.py): a timeline of every event, with an event of the application's own;
    - [`demo_structured_trace_export.py`](https://github.com/USAFA-AI-Center/fair_llm/blob/main/demos/events/demo_structured_trace_export.py): a trace grouped by step, saved and loaded back;
    - [`demo_streaming_agent.py`](https://github.com/USAFA-AI-Center/fair_llm/blob/main/demos/events/demo_streaming_agent.py): the stream events of a run with streaming on.
- Guide: chapter "Addendum: The Agent's Cognitive Data Pipeline", section "A Final Debugging Perspective".
