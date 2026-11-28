<!-- guide: ch02 "Under the Hood - How a fairlib Agent Thinks and Acts", sections "The Core Loop: A Walk Through SimpleAgent.arun()", "The Planner: The Agent's Brain", "Anatomy of a Prompt", "The Magic Revealed: Deconstructing the Key-Value Format Rules", "From Thought to Action: The ToolExecutor", "Completing the Loop: Memory and Observation", "A Debugging Checklist for the Core Loop", "Try This Next" -->

# The agent loop

An agent answers a request by repeating one step until it has an answer.
In each step, the planner decides, the executor acts, and the agent records the result.
This page follows one request through that loop.

## The idea

You call `agent.arun("your query")` on a `SimpleAgent`.
The agent appends your query to its session log.
Then it runs the ReAct (Reason + Act) cycle:

1. The planner reads the conversation and decides the next step.
2. The executor runs the tools that step names.
3. The agent writes the results back into its session log.

The loop ends when the planner returns a final answer.

## Why it matters

From the outside, an agent can feel mysterious.
Once you watch a request move through the loop, the system becomes inspectable.
An inspectable system is easier to debug, extend and trust.

Each part of the loop has one job.
You can point at the line where the agent plans.
You can point at the line where it executes a tool.
You can point at the line where it writes the observation back into memory.

## A small example

Take the calculator agent from the [first agent tutorial](../tutorials/first-agent.md).
Inside its async `main`, print the prompt, run one turn, and print the transcript:

```python
print(planner.render_system_prompt())  # (1)!

answer = await agent.arun("What is 45 * 11?")  # (2)!

for message in agent.transcript.messages:  # (3)!
    print(message)
```

1.  The system prompt the planner builds.
    Its sections run in this order: role, the optional current time, tools, examples, format.
2.  One user turn through the loop.
    It returns the final answer text.
3.  The planner's steps, the selected tools and the observations, in order.

## The full picture

### One step of the loop

The loop lives in `SimpleAgent.arun`, in `modules/agent/simple_agent.py`.
Each step does the same seven things.

1.  **History retrieval.**
    The agent reads its transcript.
    The transcript is the view of its `SessionLog` as a sequence of `Message` objects.
    When the agent has a compactor, the compactor may shrink that view first.
2.  **Planning.**
    The agent calls `planner.aplan(history, request, step=step, generation_options=options)`.
    On the first step, `request` is the user's message, and the history ends on it.
    On a later step of the turn, `request` is `None`.
    When observations follow the request, the planner adds a short continuation turn.
    That turn asks the model to compare the request with the observations.
    It asks for `final_answer` once the task is done or cannot be completed.
3.  **Decision.**
    The planner returns a `FinalAnswer` or a `ToolCallBatch`.
    A `FinalAnswer` ends the loop, and `arun` returns the answer text.
    A `ToolCallBatch` holds the step's `Thought` and its `Action`s.
4.  **Execution.**
    The agent passes the batch's actions to `ToolExecutor.aexecute_batch`.
    A single action is a batch of one.
5.  **Observation.**
    The executor runs each call and returns one `ToolCallResult` per call.
    Each result holds the observation text.
    That text is the tool's output, or the text of a typed error when the call failed.
6.  **Memory update.**
    The agent appends the step and one `Observation` per call to the session log, in one write.
    The log stores these values, not text.
7.  **Loop.**
    The next planning call has the previous step's `Thought` and observations as context.

!!! note "When the loop stops"
    The loop runs until the planner returns a `FinalAnswer`.
    If it never does, the loop stops after `max_steps` steps, 10 by default.
    Then `arun` raises `MaxStepsExceeded`.

### How the model reads the session log

The planner renders the stored values each time the transcript is read.
`render_step` writes a step as an assistant turn.
`render_observation` writes each observation as a user turn.
That turn holds the observation block: `<observation tool="NAME">`, the result, then `</observation>`.
This observation is the new information the planner reads in the next step.
It lets the agent react to the results of its actions.

A worker in a multi-agent team runs each delegation on a fresh session log.
A caller that wants an unrelated run to start empty awaits `session_log.reset()`.
The [Memory](memory.md) page covers the session log, compaction and retrieval.

### The planner

A planner implements `AbstractPlanner`.
fairlib ships one, `ReActPlanner`, in `modules/planning/react_planner.py`.
Two constructor keywords fit it to different models.

The reply format, `reply_format`, sets how the model writes each reply:

=== "JSON_ACTION"

    ```python
    planner = ReActPlanner(llm, tool_registry)
    ```

    The default.
    The model writes one JSON object per reply.

=== "KEY_VALUE"

    ```python
    from fairlib import ReplyFormat

    planner = ReActPlanner(llm, tool_registry, reply_format=ReplyFormat.KEY_VALUE)
    ```

    The model writes `Thought:`, `Action:`, `tool_name:` and `tool_input:` lines.
    It suits a small model that struggles to write a whole JSON reply on every turn.

The second setting, `max_actions_per_turn`, bounds the tool calls in one reply.
The default is 1.
Above 1, a JSON reply may hold an `"actions"` array of independent calls.
The agent dispatches them in one turn.
A key-value planner takes one action per reply.
It refuses a larger count with `ConfigurationError`.

The planner reads each reply strictly.
A reply that breaks the format raises `PlannerParseError`.
The agent then sends the model a correction and asks again.
The setting `agent.max_parse_attempts` bounds the attempts.
Its default is 2, counting the first.
When they run out, `arun` raises `PlannerParseError`.
The agent never acts on a reply it could not read.
The [Planner](planner.md) page covers reply formats, constrained decoding and writing your own planner.

### The executor

`ToolExecutor.aexecute_batch`, in `core/tool_executor.py`, runs the batch.
For each call, the executor does these things in order:

1. It finds the tool in the `ToolRegistry`.
2. It validates the input against the tool's `input_schema`.
3. It runs the configured authorizers.
4. When it has a `SecurityManager`, it runs the manager's checks.
5. It awaits the tool's `acall`.

Adjacent calls whose tools declare `READ_ONLY` or `EXTERNAL_READ` may run at the same time.
The setting `tool_dispatch.parallel_read_only` allows this, and it is on by default.
Every other call runs alone, in order.

!!! warning "A failed call is an observation"
    A failed call never raises out of the batch.
    It becomes a `ToolCallResult` that carries a typed `ToolInvocationError`.
    Its observation is the error's text.
    A refusal that ends the run is the exception, such as an authorizer's `Deny(reason, ends_run=True)`.
    `SimpleAgent` raises it, and no model reads it.
    The [Security](security.md#refusals-the-model-reads-and-refusals-that-end-the-run) page lists them.

The [Tools](tools.md) page covers the tool contract, its declarations and the executor's checks in full.

## Debugging the loop

When an agent misbehaves, walk through the loop in order:

1. Did the planner receive the right history and current request?
2. Did the prompt builder assemble the right instructions, examples and tool descriptions?
3. Did the model return output in the format the planner expects?
4. Did the executor call the intended tool with the intended input?
5. Did the observation reach the session log in a way the next planning step can use?

To answer the second question, read the exact prompt and each request, as the [Prompts](prompts.md#read-the-exact-context) page shows.

The contracts behind the loop are in the [API reference](../reference/interfaces.md).
