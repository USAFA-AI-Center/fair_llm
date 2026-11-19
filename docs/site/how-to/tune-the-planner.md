<!-- guide: ch02 "Under the Hood - How a fairlib Agent Thinks and Acts", section "The Planner: The Agent's "Brain""; ch06 "The Prompt Engineering Workbench - Advanced Techniques", sections "Adding Your Own Format Rules", "Example: Adding an Answer-Style Instruction", "Context Reinforcement: Keeping the Agent on Track" -->

# How to tune the planner

Tune the planner when the model's replies do not fit your task: it makes one call at a time where it could make several, or it needs a rule or a fact the prompt does not hold.
This recipe changes `ReActPlanner`'s settings and its prompt content, and ends with a planner of your own.

## 1. Read what the planner sends

Start from the exact text the model reads:

```python
print(planner.render_system_prompt())
```

It holds your role and rules, the tool catalog and the planner's own format rules.
To see each whole request, build the `ChatModel` with `capture_rendered_prompt=True`, as [Prompts](../concepts/prompts.md#read-the-exact-context) shows.

## 2. Let one reply hold several calls

`max_actions_per_turn` bounds the tool calls in one reply.
The default is 1:

```python
from fairlib import ReActPlanner, SimpleAgent, ToolBatchScheduledEvent, ToolExecutor

planner = ReActPlanner(llm, registry, max_actions_per_turn=4)
agent = SimpleAgent(
    llm, planner, tool_executor=ToolExecutor(registry, max_parallel_tools=4)
)


def on_batch(event: ToolBatchScheduledEvent) -> None:
    for group in event.groups:
        print("parallel" if group.parallel else "sequential", group.tool_names)


agent.events.subscribe(ToolBatchScheduledEvent, on_batch)
print(await agent.arun("What is 18 * 4, and what is 250 / 5?"))
```

The executor runs adjacent `READ_ONLY` and `EXTERNAL_READ` calls at once, up to `max_parallel_tools`.
[Planner](../concepts/planner.md#two-settings-fit-the-planner-to-a-model) explains this setting and the reply format.

## 3. Check that the reply is held to the tool schemas

Constrained decoding is on by default, through the setting `planner.constrained_decoding`.
[Planner](../concepts/planner.md#constrained-decoding) explains which calls carry the schema.
`ModelRequestEvent.response_schema_digest` is set on each call that carried it, and `None` on the others.

## 4. Add a rule of your own

A named format instruction adds one rule about how the model writes its reply:

```python
planner.prompt_builder.set_format_instruction(
    "answer_style", "Write the final answer in at most three sentences."
)
```

Every call renders it after the planner's own rules.
[Prompts](../concepts/prompts.md#format-instructions) shows how to replace or remove it.

## 5. Tell the model the date

Turn on the Current Time section of the builder:

```python
planner.prompt_builder.temporal_context = True
```

The prompt then holds a section such as `Current time: 2026-11-19T20:41:35+00:00 (Thursday)`, read from the local clock on each call unless the setting `prompts.temporal_context_time` pins it.
The setting `prompts.temporal_context`, off by default, does the same for every builder.

## 6. Or write your own planner

Write a planner when the model should reply in a format `ReActPlanner` does not read.
The demo [`demo_custom_planner.py`](https://github.com/USAFA-AI-Center/fair_llm/blob/main/demos/planner/demo_custom_planner.py) writes `LinePlanner`, whose model replies with one line: `CALL <tool> <input>` or `ANSWER <text>`.
Its parts are:

- `model_needs = ModelNeeds()` declares that it needs nothing of its model beyond text.
- The `llm`, `tool_registry` and `max_actions_per_turn` properties return its model, its registry and 1.
- `aplan` joins adjacent user turns with `coalesce_user_turns`, sends them after its system prompt, and parses the reply.
  Conformance checks that no model call holds two user turns in a row.
- A reply it cannot read raises `PlannerParseError`, whose message is the correction the model reads.
- The system prompt builds its catalog with `PromptBuilder.add_tool_registry` and `render_tool_catalog`, so no tool text is written by hand.
- `render_step` writes a stored step in the planner's own format.
- `render_observation` wraps a tool result with `observation_text`.

[Planner](../concepts/planner.md#write-your-own-planner) explains the contract.

Prove it, then run an agent on it:

```python
from fairlib import PlannerCase, check_conformance

report = await check_conformance(PlannerCase(make=LinePlanner))
print(report.render())

agent = SimpleAgent(
    llm, LinePlanner(llm, registry), tool_executor=ToolExecutor(registry)
)
print(await agent.arun("What is 4821 * 37?"))
```

## The result

In step 2, a model that batches both sums gives one parallel group and one answer:

```text
parallel ('simple_calculator', 'simple_calculator')
18 * 4 is 72, and 250 / 5 is 50.
```

In step 6, the report opens with `LinePlanner (AbstractPlanner): conforms` and gives each check one line.
The agent then calls the calculator from a `CALL` line and answers `4821 * 37 is 178377.`

## See also

- Concept: [Planner](../concepts/planner.md), and [Prompts](../concepts/prompts.md) for the role, format instructions and examples.
- Demos in `demos/planner/`:
    - [`demo_multi_tool_turn.py`](https://github.com/USAFA-AI-Center/fair_llm/blob/main/demos/planner/demo_multi_tool_turn.py): two lookups in one reply, run in parallel;
    - [`demo_constrained_tool_input.py`](https://github.com/USAFA-AI-Center/fair_llm/blob/main/demos/planner/demo_constrained_tool_input.py): replies held to the tool schemas on two routes;
    - [`demo_named_prompt_instructions.py`](https://github.com/USAFA-AI-Center/fair_llm/blob/main/demos/planner/demo_named_prompt_instructions.py): named instructions and an example saved, edited and loaded back;
    - [`demo_temporal_context.py`](https://github.com/USAFA-AI-Center/fair_llm/blob/main/demos/planner/demo_temporal_context.py): the same question with and without the Current Time section;
    - [`demo_custom_planner.py`](https://github.com/USAFA-AI-Center/fair_llm/blob/main/demos/planner/demo_custom_planner.py): a planner of your own, proved and run.
- Guide: chapter "Under the Hood - How a fairlib Agent Thinks and Acts", section "The Planner: The Agent's "Brain""; chapter "The Prompt Engineering Workbench - Advanced Techniques", section "Adding Your Own Format Rules".
