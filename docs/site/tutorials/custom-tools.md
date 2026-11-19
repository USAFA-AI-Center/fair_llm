<!-- guide: ch11 "The Agent's Toolkit: Building and Integrating Tools", sections "What a fairlib Tool Is", "The Tool Lifecycle", "What the Executor Does Around Every Call", "Declaring What a Tool Touches", "Why the Description Matters So Much"; ch13 "Installing fairlib and Running the Demos", sections "How to Approach the Demos as a Learner", "What Each Demo Family Needs", "Three Good First Modifications"; code from demos/custom_tools/demo_tool_catalog_and_validation.py, demos/custom_tools/demo_per_run_tool_state.py -->

# Custom tools

This tutorial reads two demos that write a tool of their own.
The first shows how one Pydantic schema writes the tool's catalog entry and checks the tool's input.
The second shows a tool that keeps state for each agent run.
It is the second stop of the [learning path](index.md): one agent, now with tools you write.
The [Tools](../concepts/tools.md) page explains the tool contract, and [Add a tool](../how-to/add-a-tool.md) is the short recipe.

## Before you start

The demos in `demos/custom_tools/` run a Hugging Face model on a local GPU.
Each needs the `local` extra.

| Demo | Hardware | Default model |
|---|---|---|
| `demo_tool_catalog_and_validation.py` | a GPU with about 16 GB | `qwen25-7b` |
| `demo_per_run_tool_state.py` | a GPU with about 16 GB | `qwen25-7b` |
| `demo_typed_tool_registry.py` | a GPU with about 30 GB | `qwen25-14b` |
| `demo_response_pool_template_cycling.py` | a GPU with about 30 GB | `qwen25-14b` |

Install the extra as [Install](../get-started/install.md#choose-extras) shows.
To run a demo on another model, set `FAIR_LLM_DEMO_MODEL`, as [Provider keys](../get-started/provider-keys.md#models-for-the-demos) shows.

## One schema writes the catalog and checks the input

The model never reads your tool class.
It reads the tool catalog, which the planner generates from the registry.
This demo declares a `schedule_event` tool with a nested input schema: an object, an enum and a list of literals.
It prints the catalog generated from that schema.
It sends two malformed calls that the executor rejects before the tool runs.
Then an agent calls the tool.

<!-- fmt: off -->

```python title="demos/custom_tools/demo_tool_catalog_and_validation.py"
--8<-- "demos/custom_tools/demo_tool_catalog_and_validation.py"
```

<!-- fmt: on -->

Run it from the repository root:

```bash
python demos/custom_tools/demo_tool_catalog_and_validation.py
```

### What to look for

- **The generated catalog.** `show_generated_catalog` prints `planner.render_system_prompt()`. The `schedule_event` entry lists every field of `ScheduleEventInput` with its type and its `Field(description=...)`. The nested `Location` fields sit under `location`, and `priority` shows its three values and its default. Nobody wrote that text by hand.
- **Two rejections.** `show_validation_rejection` calls the executor directly with two bad inputs. A string where `location` must be an object fails the schema. A `zip` key that `Location` does not declare is refused too, and the message names the dotted path `location.zip`. Each `ToolInputValidationError` carries a `schema_hint`: the expected fields and an example input. That hint is what the model reads when it sends a bad call.
- **The typed value and its observation.** `on_tool_call` prints two things for the agent's call. `event.output` is the `ScheduledEvent` the tool returned, as typed fields. `event.observation` is the sentence that `ScheduledEvent.render()` wrote. The model reads only the sentence.
- **The loop transcript.** `print_history` prints every message of `agent.transcript.messages`. The tool's observation reaches the model wrapped in an `<observation tool="schedule_event">` block.

## A tool that keeps state per run

One tool object serves every run of the agent.
So a tool that keeps state must keep it apart for each run.
This demo's `ExpenseLogTool` keeps one list of expenses per run, keyed by the run's id.

<!-- fmt: off -->

```python title="demos/custom_tools/demo_per_run_tool_state.py"
--8<-- "demos/custom_tools/demo_per_run_tool_state.py"
```

<!-- fmt: on -->

Run it from the repository root:

```bash
python demos/custom_tools/demo_per_run_tool_state.py
```

### What to look for

- **The hook.** The executor awaits `on_run_start` once per run, before the run's first model call. The `ToolRunContext` it passes carries the run's id, and the tool opens that run's list there.
- **The key.** Each call's `ToolCallContext` carries the same `run_id`. `acall` records the expense under it and returns the run's running total.
- **The declaration.** The tool changes state it holds, so it declares `side_effect = SideEffect.MUTATING`.
- **Two runs.** `main()` runs the agent twice and prints what the tool holds after each run. The second run has a new id. The first run's two expenses stay under their own id, and the second run's total counts only the taxi ride.
- **The reset.** `main()` calls `agent.session_log.reset()` before each run. The runs are unrelated, so the second run does not read the first run's turns.

## The other demos in this folder

| Demo | What it teaches |
|---|---|
| [`demo_typed_tool_registry.py`](https://github.com/USAFA-AI-Center/fair_llm/blob/main/demos/custom_tools/demo_typed_tool_registry.py) | `ToolRegistry.register_group` and `get_group` scope an agent's tools to one named group of a larger registry. `ToolRegistry.get` looks a tool up by its class. A refused lookup raises a `ToolLookupError`: `ToolNotFoundError`, `AmbiguousToolError` or `ToolGroupNotFoundError`. |
| [`demo_response_pool_template_cycling.py`](https://github.com/USAFA-AI-Center/fair_llm/blob/main/demos/custom_tools/demo_response_pool_template_cycling.py) | `ResponsePool` fills reply templates in order behind a tool. Its `state` and `load_state` save and restore the cursor as a `ResponsePoolState`. |

## Try this next

1. Add a second tool to the catalog demo's registry, and watch which tool the planner chooses for a request.
2. Weaken the `description` of `ScheduleEventTool` to "Schedules things." and compare the agent's call. The model chooses a tool largely by its description.
3. Remove the `render()` method from `ScheduledEvent`. The default `render()` writes the output as JSON, and the observation the model reads changes to match.
