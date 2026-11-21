<!-- guide: addendum "Addendum: The Agent's Cognitive Data Pipeline", sections "The Data Pipeline: A Step-by-Step Flow", "Visualizing the Data Pipeline", "A Final Debugging Perspective"; ch02 "Under the Hood - How a fairlib Agent Thinks and Acts", section "A Debugging Checklist for the Core Loop"; ch11 "The Agent's Toolkit: Building and Integrating Tools", section "What the Executor Does Around Every Call" -->

# Events and errors

Every `SimpleAgent` run publishes typed events, and every failure is a typed error.
Together they tell you what happened in a run without guessing.
This page covers the events of each stage, the order of one step, the errors a run raises and how to record a whole run.

## The idea

Each agent has an `AgentEventBus`, read as `agent.events`.
You subscribe to it:

- `subscribe(event_type, callback)` delivers the events of one type.
- `subscribe_all(callback)` delivers every event.
  It also receives each session log record as the log appends it, such as a `Commit`, a `Status` or a `Pending`.

A failure crosses a fairlib boundary as a subclass of `FairlibError`.
You catch it by type and know which stage failed.

## Why it matters

When an agent gives a poor answer, it is tempting to say that the model failed.
A better question is this: at which stage of the pipeline did the failure begin?
Very often the cause is earlier than the model.
It can be weak prompt content, an unclear tool description, missing history, a reply that did not parse, or an observation that told the model too little.

Events and errors let you answer that question with evidence.
Subscribe to them.
Do not infer state by counting messages or matching error text.

## A small example

This agent prints each step and each tool result, and records the run:

```python
from fairlib import (
    AgentStepEvent,
    ReActPlanner,
    SimpleAgent,
    SimpleCalculatorTool,
    ToolCallPostEvent,
    ToolExecutor,
    ToolRegistry,
    TraceRecorder,
)


def on_step(event: AgentStepEvent) -> None:
    print(f"step {event.step} of {event.max_steps}")


def on_tool(event: ToolCallPostEvent) -> None:
    if event.succeeded:
        print(f"  {event.tool_name} -> {event.observation}")
    else:
        print(f"  {event.tool_name} failed: {event.error}")  # (1)!


registry = ToolRegistry()
registry.register_tool(SimpleCalculatorTool())
agent = SimpleAgent(
    llm, ReActPlanner(llm, registry), tool_executor=ToolExecutor(registry)
)
agent.events.subscribe(AgentStepEvent, on_step)
agent.events.subscribe(ToolCallPostEvent, on_tool)

recorder = TraceRecorder(agent.events)  # (2)!
answer = await recorder.arun(agent, "What is 45 * 11?")
await recorder.trace.save("run_trace.json")
```

1.  `event.error` is the typed `ToolInvocationError` of the failed call.
2.  The recorder subscribes to the bus and builds an `AgentRunTrace` of the run.

In this run, the model first writes `45 x 11`, which the calculator cannot read:

```text
step 0 of 10
  simple_calculator failed: Could not evaluate expression '45 x 11': invalid syntax (<unknown>, line 1)
step 1 of 10
  simple_calculator -> The result of '45 * 11' is 495
step 2 of 10
```

The failed call did not stop the run.
The model read its observation and fixed the call on step 1.
On step 2 it gave the final answer.

## The full picture

### The events of each stage

Each stage of the pipeline has its own events:

| Stage | Events |
|---|---|
| The run and its steps | `AgentRunStartEvent` and `AgentRunEndEvent` frame a run. `AgentStepEvent` starts each step. |
| The prompt | `ModelRequestEvent` fires once per model call. `ModelInvocationEvent` reports each call's duration and token usage, never its content. |
| The parse | `PlannerParseErrorEvent` fires on every reply the planner cannot read, with the raw output. |
| The tools | `ToolCallPreEvent` fires before each call. Exactly one `ToolCallPostEvent` follows, even on failure. |
| The memory | `MemorySummarizedEvent` fires each time a compactor changes the view, and names what it dropped. |
| The loop | `LoopGuardTrippedEvent` fires when the model makes the same call with the same input and gets the same result again. |
| The model call | `DegradedResponseEvent` fires when a model call raises a `DegradedResponse`, such as on a rate limit or a timeout. |

`ToolCallPostEvent` holds `succeeded`, the `observation`, the typed `error` on a failure, and a copy of the `output` on success.
Read these fields rather than parsing observations.

The setting `agent.loop_guard.repeated_call_threshold`, 2 by default, sets how many times counts as a repeat.

Subscribers run synchronously, inside the agent loop.
A slow subscriber stalls the loop, so keep each callback fast.
`subscribe` and `subscribe_all` return a handle, and `unsubscribe(handle)` removes the subscription.

### The order of one step

In order, one step of `SimpleAgent` does this:

1.  It lets its compactor, if it has one, change the view, then reads the transcript.
2.  It publishes an `AgentStepEvent`.
3.  It runs the pre-model lifecycle hook, which may end the run with an answer of its own.
4.  It asks each context provider for messages.
    They join the front of the run's request turn for this model request.
    The log never stores them.
5.  It calls the planner.
6.  It hands a `ToolCallBatch` to the executor.
    Then it passes each result through the input screen, the post-tool hook and the action verifier, when each is configured.
7.  It writes the step and its observations to the session log in one append.

The executor publishes each `ToolCallPostEvent` inside step 6, as the call settles.
So the post event comes before the screen, the hook and the verifier read the result.

The hooks and the verifier are passed to the run: `agent.arun(..., lifecycle_hooks=..., action_verifier=...)`.

### The errors a run raises

`arun` returns the final answer text, or a `NeedsInput` when a call waits for a person.
Otherwise it raises one of these:

| Error | When |
|---|---|
| `PlannerParseError` | The model's replies broke the format on every attempt of a step. `agent.max_parse_attempts` bounds the attempts: 2 by default, counting the first. Each failed attempt fires a `PlannerParseErrorEvent`, and the agent sends a correction before the next. |
| `MaxStepsExceeded` | The loop reached `max_steps`, 10 by default, without a final answer. |
| `AdapterError` | The model call failed. A failure the adapter can classify is a `DegradedResponse`, a subclass. Its `kind` names what went wrong, and `retryable` and `should_compress` say how to recover. The agent fires a `DegradedResponseEvent` and lets the error through. |

!!! warning "A failed tool call does not raise"
    A tool call that fails does not raise out of `arun`.
    Its `ToolInvocationError` rides on the `ToolCallPostEvent`, and its text becomes the observation the model reads next.
    The exception is a refusal that ends the run, such as an authorizer's `Deny(reason, ends_run=True)`.
    The [Security](security.md#refusals-the-model-reads-and-refusals-that-end-the-run) page lists them.

These are the headline types.
fairlib's errors all subclass `FairlibError`, and [`core/errors.py`](https://github.com/USAFA-AI-Center/fair_llm/blob/main/fairlib/core/errors.py) holds them all.
A few more you will meet:

- `ConfigurationError`: a component or setting is wired wrong, usually before any model call.
- `InvalidAgentInputError`: `arun` was given input it cannot run.
- `ToolInvocationError`: a tool call failed. It carries `tool_name` and a `kind`, such as `VALIDATION` or `REFUSED`. `ToolInputValidationError` is its subclass for input that does not match the schema.

### Record a run

A `TraceRecorder` subscribes to an agent's bus and builds an `AgentRunTrace`.
`recorder.arun(agent, question)` records one run, as the example shows.
`await trace.save(path)` writes the trace as JSON.
`await AgentRunTrace.load(path)` reads it back.

The trace holds every event of the run in order, with how the run ended and its answer or error.

### Read the exact prompt

To see what the model received, build the model with `ChatModel(adapter, capture_rendered_prompt=True)`.
Then each `ModelRequestEvent` carries the request as text in its `rendered` field, on the bus and in the trace.
Capture is off by default, because the text carries user data.
The [Prompts](prompts.md#read-the-exact-context) page shows the subscription.

!!! tip "Read the prompt before you add to it"
    Read the rendered prompt of a failing run before you add words to your own prompt.
    If a sentence you want to add explains how to read fairlib, such as what an observation or a refusal means, the gap is in fairlib's context, not in your prompt.

### Where to look first

Walk through the [loop's checklist](agent-loop.md#debugging-the-loop) with these events:

| Question | Evidence |
|---|---|
| Did the planner receive the right history and request? | `AgentStepEvent`, and the transcript |
| Did the prompt hold the right instructions, examples and tools? | `ModelRequestEvent.rendered` |
| Did the reply match the expected format? | `PlannerParseErrorEvent` |
| Did the executor call the intended tool with the intended input? | `ToolCallPreEvent` and `ToolCallPostEvent` |
| Did the observation reach the session log? | `subscribe_all`, which receives each `Commit` |
