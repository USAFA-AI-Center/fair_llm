<!-- guide: ch02 "Under the Hood - How a fairlib Agent Thinks and Acts", sections "The Art of Prompt Engineering: PromptBuilder and Prompt Items", "Anatomy of a Prompt", "Developer Customization: How to Change Your Agent's "Personality"", "Changing the Agent's Role (The Easiest & Most Common Override)", "Teaching the Agent New Tricks (Changing the Examples)"; ch06 "The Prompt Engineering Workbench - Advanced Techniques", sections "Prompt Engineering in fairlib Is About Reliability, Not Just Style", "Assembling Complex Prompts with PromptBuilder", "Adding Your Own Format Rules", "Dynamic Prompts - Changing the Role Between Runs", "Context Reinforcement: Keeping the Agent on Track", "A Prompt Reliability Checklist"; addendum "Addendum: The Agent's Cognitive Data Pipeline", section "A Final Debugging Perspective" -->

# Prompts

The model supplies the reasoning.
The prompt channels that reasoning into replies the planner can read.
This page covers how fairlib builds the prompt, which parts you write, and how to read the exact text the model receives.

## The idea

A `PromptBuilder` holds the static parts of the system prompt.
The builder and its items live in the `core/prompts/` package.
Every planner call prepares a copy of the builder from `planner.prompt_builder`.

fairlib splits the prompt in two:

- The planner owns the parts that must match its code.
  These are the format rules its reader parses and the tool catalog it generates from each tool's schema.
- The application owns the rest.
  That is the role, its own format instructions and its examples.

Data that changes with each run travels in a user turn, not in the builder.

## Why it matters

In fairlib, prompt engineering is about reliability more than style.
A prompt built from typed parts is easier to steer, easier to debug and more consistent across runs.
A plain f-string that works for one request becomes brittle with tools, examples and strict format rules.

The planner reads the builder on every call.
So an edit to the builder reaches the next call.

## A small example

Set a role, add a named format rule and add one worked example:

```python
from fairlib import (
    Action,
    FinalAnswer,
    Observation,
    ReActPlanner,
    RoleDefinition,
    Thought,
    ToolCallBatch,
)

planner = ReActPlanner(llm, tool_registry)  # (1)!

planner.prompt_builder.role_definition = RoleDefinition(
    "You are a careful math assistant. Compute with a tool, never from memory."
)
planner.prompt_builder.set_format_instruction(
    "answer_style",
    "Write the final answer in at most three sentences.",
)
planner.prompt_builder.set_example(
    "multiply",
    "What is 12 * 7?",
    (
        ToolCallBatch(
            Thought("I need exact arithmetic, so I use the calculator."),
            (Action("simple_calculator", {"expression": "12 * 7"}),),
        ),
        Observation("simple_calculator", "The result of '12 * 7' is 84"),
        FinalAnswer("12 * 7 is 84.", thought=Thought("I have the result.")),
    ),
)

print(planner.render_system_prompt())  # (2)!
```

1.  The registry holds `SimpleCalculatorTool`, whose name is `simple_calculator`.
2.  The system prompt a call would send.

The printed prompt has four sections, in this order:

```text
# --- Role and Goal ---
# --- Available Tools ---
# --- Example Workflows ---
# --- Output Format ---
```

The Output Format section starts with the planner's own rules.
Your `answer_style` rule follows them.

## The full picture

### The sections of a prompt

The builder combines its items into the system prompt.
Its sections run in this order: role, the optional current time, tools, examples, format.

- **RoleDefinition** is the highest-level instruction.
  It tells the agent who it is and what its goal is.
  A new planner has no role.
- **The tool catalog** holds one entry for each tool in the `ToolRegistry`, plus one for `final_answer`.
  The planner generates it on every call.
  The [Tools](tools.md) page shows an entry.
- **Example** holds a few-shot worked example.
  fairlib ships no examples, so you add your own.
- **FormatInstruction** states one rule about how the model writes its reply.
  The planner's own rules come first.

The sections you fill hold fairlib's own item types: a `RoleDefinition`, `FormatInstruction`s and `Example`s.
The export and the name checks read them, so put your text into these types.

### The role

Set `planner.prompt_builder.role_definition` to a `RoleDefinition`.
The role stays set until you change it again.

Some role text depends on state known only just before a run.
Fill a template with `str.format`, and set the result as the role before the run:

```python
from fairlib import RoleDefinition

template = "Primary objective: {goal}. Context: {context}."
planner.prompt_builder.role_definition = RoleDefinition(
    template.format(
        goal="summarize quarterly reports",
        context="The user is a financial analyst",
    )
)
```

Keep the request itself in the user's input, not in the role.
A rule about what the agent may do, such as a privacy rule, belongs in the role.

### Format instructions

The builder holds a list of format instructions in `format_instructions`.
`set_format_instruction(name, text)` adds a named instruction.
If an instruction with that name exists, the call replaces its text in place.
`remove_format_instruction(name)` removes it.

The name is never rendered.
It lets you replace or remove the instruction later.
It also travels with the text when you export the agent's configuration.

!!! warning "Two names belong to the planner"
    The names `response_format` and `json_rules` belong to the planner's own rules.
    The builder accepts them.
    The planner refuses them with `ConfigurationError` when it prepares the prompt.
    So the refusal comes from the next call or from `render_system_prompt()`.

### Examples

An `Example` holds an optional user request and the steps of its run.
The steps are the values a run commits to its session log:

- a `ToolCallBatch`, which is a `Thought` and its `Action`s;
- the `Observation` that answers each call;
- a `FinalAnswer`.

You never write the reply format yourself.
The planner renders every example with the same `render_step` and `render_observation` that write the session history.
So the example shows the model exactly the turns it is asked to write.
A key-value planner renders the same examples in key-value lines.

`set_example(name, user, steps)` adds a named example, or replaces the one with that name.
`remove_example(name)` removes it.
You can also append an `Example` to `planner.prompt_builder.examples`.

The planner checks every example each time it renders the prompt.
A bad example raises `ConfigurationError` before any model call.
An example may not call or answer a tool that the catalog does not hold.
Its inputs must also pass the tool's `input_schema`.

### The tool catalog is generated

The planner builds the catalog from the registry on every call, as the [Tools](tools.md#the-catalog-the-model-reads) page shows.
Do not write a list of tools into a role or a prompt by hand.
A hand-written list drifts from the code.
The catalog already gives the model every tool.

### Context providers

A context provider adds messages to every model request of a run.
It implements `ContextProvider`, with an `id` and an async `provide` method.
`SimpleAgent` and `build_worker_manager` both take `context_providers=`.

```python
from fairlib import ContextProvider, Message, SimpleAgent


class Reminder(ContextProvider):
    id = "reminder"

    def __init__(self, text: str):
        self.text = text

    async def provide(self, view, request):
        return [Message.user(self.text)]


reminder = Reminder("Cite the source file for every claim.")
agent = SimpleAgent(llm, planner, tool_executor=executor, context_providers=[reminder])
```

The agent asks each provider for messages on every model request.
It places them at the front of the run's request turn.
That turn is the user turn that holds the run's input.
The agent keeps none of these messages in the session log.

Use a provider for the application's own rules, such as a citation rule or a scope limit.
Do not use one to repeat fairlib's format rules.
The planner sends those rules on every call.
The agent sends a correction when a reply breaks them.

### Read the exact context

`planner.render_system_prompt()` returns the system prompt a call would send.
To see each whole request, build the `ChatModel` with `capture_rendered_prompt=True`.
Then read `ModelRequestEvent.rendered`:

```python
from fairlib import AgentEventBus, ChatModel, ModelRequestEvent, SimpleAgent

llm = ChatModel(adapter, capture_rendered_prompt=True)  # (1)!
events = AgentEventBus()
events.subscribe(ModelRequestEvent, lambda event: print(event.rendered))
agent = SimpleAgent(llm, planner, tool_executor=executor, events=events)
```

1.  Capture is off by default, because the text carries user data.

!!! tip "A growing prompt is a symptom"
    If a model keeps breaking the format, read the exact context before you add prompt text.
    A sentence that explains how to read fairlib's own output points at a gap in fairlib, not in your prompt.

### A prompt checklist

When an agent becomes inconsistent, review the prompt:

- Is the role specific enough to narrow behavior?
- Do your format instructions agree with the planner's rules, which come first in the Output Format section?
- Do the examples show the exact steps the model should imitate?
- Do each tool's description and field descriptions say enough for accurate tool selection?
- Are you asking a small model to follow a format that is too strict for it?
- Have you read the exact prompt and the exact request?
