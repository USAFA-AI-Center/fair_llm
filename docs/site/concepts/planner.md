<!-- guide: ch01 "The FAIR Agentic Framework Explained", section "The Anatomy of a fairlib Agent"; ch02 "Under the Hood - How a fairlib Agent Thinks and Acts", sections "The Planner: The Agent's "Brain"", "The "Magic" Revealed: Deconstructing the Key-Value Format Rules"; ch05 "Core Framework Modules (A Deep Dive)", section "The Brain: The Cognitive and Planning Modules"; ch07 "The Architect's Room - Advanced Planning and Orchestration", section "Step 3: Creating the PlanGenerator"; addendum "Addendum: The Agent's Cognitive Data Pipeline", section "A Final Debugging Perspective" -->

# Planner

The planner decides the agent's next step.
It calls the model, reads the reply, and returns either tool calls or a final answer.
This page covers what a planner returns, how `ReActPlanner` reads a reply, and how to write your own planner.

## The idea

A planner implements `AbstractPlanner`.
Its async `aplan` method reads the conversation and returns the next step.
That step is one of two values:

- A `ToolCallBatch` holds the step's `Thought` and its `Action`s.
  Each `Action` names a tool and gives it an input.
- A `FinalAnswer` holds the answer text.
  It ends the loop.

fairlib ships one planner, `ReActPlanner`, in `modules/planning/react_planner.py`.
It asks the model for a reply in a fixed format and parses the reply strictly.

## Why it matters

The planner is the component that shapes an agent's behavior most.
It holds the logic that calls the model and parses its reply.
Its reasoning comes almost entirely from its prompt, which the [Prompts](prompts.md) page covers.

The planner never acts on a reply it cannot read.
So a reply that breaks the format never becomes a tool call.

## A small example

A `ReActPlanner` needs a `ChatModel` and the `ToolRegistry` whose tools it offers:

```python
from fairlib import ReActPlanner

planner = ReActPlanner(llm, tool_registry)
print(planner.render_system_prompt())  # (1)!
```

1.  The system prompt a call would send.
    It holds the tool catalog and the format rules the planner's reader parses.

Asked "What is 45 * 11?", the model replies with one JSON object in the default format:

```json
{"thought": "I need exact arithmetic.", "action": {"tool_name": "simple_calculator", "tool_input": {"expression": "45 * 11"}}}
```

The planner parses this reply into a `ToolCallBatch` with one `Action`.
After the tool's observation, the model ends the task with the reserved tool name `final_answer`:

```json
{"thought": "I have the result.", "action": {"tool_name": "final_answer", "tool_input": {"text": "45 * 11 is 495."}}}
```

The planner parses that reply into a `FinalAnswer`.

## The full picture

### Two settings fit the planner to a model

Both settings are constructor keywords, and both are fixed when the planner is built.

The reply format, `reply_format`, sets how the model writes each reply.
`ReplyFormat.JSON_ACTION`, the default, asks for one JSON object per reply.
`ReplyFormat.KEY_VALUE` asks for simple lines instead:

```python
from fairlib import ReActPlanner, ReplyFormat

planner = ReActPlanner(llm, tool_registry, reply_format=ReplyFormat.KEY_VALUE)
```

The same step then reads like this:

```text
Thought: I need exact arithmetic.
Action:
tool_name: simple_calculator
tool_input: {"expression": "45 * 11"}
```

The key-value format suits a small model that struggles to write a whole JSON reply on every turn.

The second setting, `max_actions_per_turn`, bounds the tool calls in one reply.
The default is 1.
Above 1, a JSON reply may hold an `"actions"` array of up to that many independent calls.
A key-value planner takes one action per reply.
It refuses a larger count with `ConfigurationError`.

### The format rules match the reader

The planner merges its own format rules ahead of yours, so you cannot remove them.
For the key-value format, the function `key_value_format_instructions` returns the rules.
It lives in `modules/planning/key_value_reply.py`, beside the reader that parses the reply.
The rules read like this (long lines are wrapped here):

```text
On every turn, you MUST provide your reasoning in a 'Thought'
and your action in an 'Action' block.
Your response must use this exact key-value format:

Thought: [Your analysis and step-by-step reasoning for what to do next.]
Action:
tool_name: [The name of the ONE tool to use, or 'final_answer']
tool_input: [The tool_input of that tool's Example call, with your
values; for a tool with no Example call, one JSON object of the keys
you send it.]

The Action block is the 'tool_name:' line, then the 'tool_input:'
line. Never write the tool name and its input together on one line.

==> IMPORTANT: Every Action block carries BOTH lines, 'tool_name:'
and then 'tool_input:'. Your response MUST end immediately after
that Action block.
```

The rules name exactly the labels the reader looks for.
Each tool's catalog entry shows its Example call in the same lines.
The rules and the reader live in one module, so the prompt and the parser cannot drift apart.

Besides these rules, the planner adds only the tool catalog and the continuation turn.
The default `PromptBuilder` is empty.
So the role, the workflow guidance and the worked examples are yours.

### Constrained decoding

A model may declare that it takes a response schema.
The setting `planner.constrained_decoding` is on by default.
With it on, a model that declares `response_schema` and accepts the planner's action schema gets that schema on the call.
The model's reply is then held to the JSON action schema, whatever `reply_format` says.
That call's prompt teaches the JSON rules.

Any other call takes the text path.
There the planner reads the reply in its `reply_format`.
So `reply_format` matters only on the text path.

### A reply the planner cannot read

A reply that breaks the format raises `PlannerParseError`, and the agent asks again, as the [Agent loop](agent-loop.md#the-planner) page shows.

!!! tip "Read the reply the planner rejected"
    `PlannerParseErrorEvent` fires on every reply the planner cannot read, with the raw output.
    The [Events and errors](events.md) page shows how to subscribe to it.

### Write your own planner

A planner is any class that implements `AbstractPlanner`, from `core/interfaces/planner.py`.
It has one declaration and three abstract methods:

```python
from fairlib import AbstractPlanner, ModelNeeds


class MyPlanner(AbstractPlanner):
    model_needs = ModelNeeds()  # (1)!

    def __init__(self, llm, tool_registry):  # (2)!
        ...

    async def aplan(self, messages, request, *, step, generation_options):  # (3)!
        ...

    def render_step(self, step):  # (4)!
        ...

    def render_observation(self, tool_name, observation, call_id):  # (5)!
        ...
```

1.  What the planner requires of its model.
    A planner that needs only plain text declares `ModelNeeds()`.
2.  The agent document and the conformance suite build the planner with its model and its registry.
3.  Returns the next step: a `ToolCallBatch` or a `FinalAnswer`.
    It raises `PlannerParseError` when a reply holds nothing usable.
4.  Writes a stored step as the assistant turn that `aplan` reads back.
5.  Writes one stored tool result as the turn that answers its call.

A planner that owns a model also overrides the `llm` property.
A planner that offers tools overrides the `tool_registry` property.
The docstrings of `AbstractPlanner` state the full contract.
The [API reference](../reference/agent-and-planner.md) renders them.

Prove a planner with its conformance suite before an agent runs it:

```python
import asyncio

from fairlib import PlannerCase, check_conformance

report = asyncio.run(check_conformance(PlannerCase(make=MyPlanner)))
print(report.render())
```

The suite builds the planner as `MyPlanner(llm, tool_registry)`.
The report gives each check of the contract one line.

The demo [`demo_custom_planner.py`](https://github.com/USAFA-AI-Center/fair_llm/blob/main/demos/planner/demo_custom_planner.py) writes a whole working planner, `LinePlanner`.
Its model replies with one line, and the demo proves it with this suite before an agent runs it.
[How to tune the planner](../how-to/tune-the-planner.md#6-or-write-your-own-planner) walks its parts.
