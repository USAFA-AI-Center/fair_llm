<!-- guide: addendum "Addendum: The Agent's Cognitive Data Pipeline", sections "The Data Pipeline: A Step-by-Step Flow", "A Final Debugging Perspective"; ch02 "Under the Hood - How a fairlib Agent Thinks and Acts", section "A Debugging Checklist for the Core Loop"; ch11 "The Agent's Toolkit: Building and Integrating Tools", section "What the Executor Does Around Every Call"; ch13 "Installing fairlib and Running the Demos", section "What Each Demo Family Needs"; code from demos/events/demo_subscribe_all.py, demos/events/demo_structured_trace_export.py -->

# Events and traces

Every `SimpleAgent` run publishes typed events on its `AgentEventBus`.
You answer "where did this run go wrong?" with those events, not with guesses.
This tutorial reads two demos.
The first keeps a timeline of every event a run carries, with one subscription.
The second records a run as a trace, saves it as JSON and reads it back.
In the [learning path](index.md) this page closes the single-agent part, before the team demos.
The [Events and errors](../concepts/events.md) page lists the events of each stage, and [Subscribe to events](../how-to/subscribe-to-events.md) is the short recipe.

## Before you start

| Demo | Extras | Needs | Default model |
|---|---|---|---|
| `demo_subscribe_all.py` | `local` | a GPU with about 16 GB | `qwen25-7b` |
| `demo_structured_trace_export.py` | `local` | a GPU with about 16 GB | `qwen25-7b` |
| `demo_event_bus.py` | `local` | a GPU with about 16 GB | `qwen25-7b` |
| `demo_streaming_agent.py` | `local`, `grammar` | a GPU with about 16 GB | `Qwen/Qwen2.5-7B-Instruct` |

Install the extras as [Install](../get-started/install.md#choose-extras) shows.
To run a demo on another model, set `FAIR_LLM_DEMO_MODEL`, as [Provider keys](../get-started/provider-keys.md#models-for-the-demos) shows.

## Every event, with one subscription

`AgentEventBus` delivers each event to the subscribers of its exact type.
`subscribe_all` adds a callback that receives every event.
This demo's `Timeline` subscribes to everything and notes each event with the time it arrived.
The application also declares an event of its own, `QuestionAskedEvent`, and emits it before the run.

<!-- fmt: off -->

```python title="demos/events/demo_subscribe_all.py"
--8<-- "demos/events/demo_subscribe_all.py"
```

<!-- fmt: on -->

Run it from the repository root:

```bash
python demos/events/demo_subscribe_all.py
```

### What to look for

- **The refusal.** `main()` first subscribes `timeline.record` to the `FairlibEvent` base class. Exact-type dispatch would never deliver anything to that subscription, so the bus raises `EventBusError`. The message names `subscribe_all`.
- **Three subscriptions.** `subscribe_all(timeline.record)` takes every event. `subscribe(QuestionAskedEvent, on_question)` and `subscribe(ToolCallPostEvent, on_tool_call)` each take one type. Each subscription gets an event once, and each call returns a `SubscriptionHandle` that `unsubscribe` takes.
- **One bus for the whole run.** `build_agent` passes the bus as `events=`. So every event of the run travels on it, the model's and the tools' included.
- **Your own event.** `QuestionAskedEvent` is a frozen dataclass that subclasses `FairlibEvent` directly. `bus.emit` sends it, and `on_question` prints it before the run starts.
- **The timeline.** After the answer, the demo prints every entry in order with its time. You will see the run's start and end, each step, each model request and call, and the tool call. `subscribe_all` also receives each session log record, such as `Commit`, as the log appends it.

## Record a run as a trace

A `TraceRecorder` subscribes to the bus the agent publishes on.
It builds an `AgentRunTrace` that you can save as JSON and load later.
This demo records one run, a session of two runs, and a run that fails.

<!-- fmt: off -->

```python title="demos/events/demo_structured_trace_export.py"
--8<-- "demos/events/demo_structured_trace_export.py"
```

<!-- fmt: on -->

Run it from the repository root:

```bash
python demos/events/demo_structured_trace_export.py
```

### What to look for

- **One recorded run.** `recorder.arun(agent, question)` calls `agent.arun`, returns its answer and keeps the run's trace on `recorder.trace`. The demo prints the trace's run id, output and status, then every event in order.
- **Events grouped by step.** `print_steps` prints the trace's records grouped by agent step. Under each step you will see the roles the model received, the model call with its token usage, and the tool call with its observation. `describe` writes those lines from each record's `event_type` and `payload`. Any other record prints the names of its fields.
- **Save and load.** `trace.save(path)` writes the trace as JSON, and `AgentRunTrace.load(saved)` reads it back, grouped by step again. Both are async.
- **A session.** `with TraceRecorder(bus)` records every event the bus carries while the block is open. Here it holds two plain `agent.arun` calls, and `finish` builds one trace of both.
- **A failed run keeps its trace.** With `agent.max_steps = 1`, the run raises `MaxStepsExceeded`. The recorder stores the trace before the error propagates. The demo prints its status, its error type and message, and its one `TraceStepRecord`.

## The other demos in this folder

| Demo | What it teaches |
|---|---|
| [`demo_event_bus.py`](https://github.com/USAFA-AI-Center/fair_llm/blob/main/demos/events/demo_event_bus.py) | A live activity monitor built from event-bus subscriptions alone: `AgentStepEvent`, `ToolCallPreEvent`, `ToolCallPostEvent`, and `MemorySummarizedEvent` when the agent's compactor changes the view. `subscribe` returns a handle that `unsubscribe` detaches. |
| [`demo_streaming_agent.py`](https://github.com/USAFA-AI-Center/fair_llm/blob/main/demos/events/demo_streaming_agent.py) | `SimpleAgent(stream=True)` and `ReActPlanner(stream=True)` stream each model call as `ModelStreamStartEvent`, `ModelStreamChunkEvent` and `ModelStreamEndEvent`. `ModelStreamAnswerEvent` carries the final-answer text that the planner's `stream_filter()` recovers. |

## Try this next

1. In the timeline demo, build the model with `capture_rendered_prompt=True` and subscribe a callback to `ModelRequestEvent` that prints `event.rendered`. You will see the exact prompt the model read.
2. Subscribe to `PlannerParseErrorEvent` in either demo. It fires on every reply the planner cannot read, with the raw output.
3. Load a saved trace in a new Python session with `AgentRunTrace.load`, and walk its steps without running the agent again.
