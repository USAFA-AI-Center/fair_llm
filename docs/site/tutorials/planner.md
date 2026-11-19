<!-- guide: ch02 "Under the Hood - How a fairlib Agent Thinks and Acts", sections "The Planner: The Agent's "Brain"", "The "Magic" Revealed: Deconstructing the Key-Value Format Rules", "A Debugging Checklist for the Core Loop"; ch07 "The Architect's Room - Advanced Planning and Orchestration", section "A Critical Look at the ReAct Planner"; ch11 "The Agent's Toolkit: Building and Integrating Tools", section "Why the Description Matters So Much"; ch13 "Installing fairlib and Running the Demos", section "What Each Demo Family Needs"; code from demos/planner/demo_reply_formats.py, demos/planner/demo_custom_planner.py -->

# The planner

The planner decides the agent's next step.
It calls the model, reads the reply, and returns tool calls or a final answer.
This tutorial reads two demos.
The first shows what each `ReActPlanner` reply format asks the model to write, and how a reply parses.
The second writes a planner of its own.
In the [learning path](index.md), this page looks inside the single agent before the team demos.
The [Planner](../concepts/planner.md) page explains the planner, and [Tune the planner](../how-to/tune-the-planner.md) is the short recipe.

## Before you start

| Demo | Extras | Needs | Default model |
|---|---|---|---|
| `demo_reply_formats.py` | `local` | a GPU with about 16 GB | `qwen25-7b` |
| `demo_custom_planner.py` | `local` | a GPU with about 16 GB | `qwen25-7b` |
| `demo_constrained_tool_input.py` | `grammar` | a GPU with about 16 GB; Ollama on `localhost:11434` | `qwen2.5:14b` (Ollama), `qwen25-7b` (Hugging Face) |
| `demo_multi_tool_turn.py` | `local` | a GPU with about 16 GB | `qwen25-7b` |
| `demo_named_prompt_instructions.py` | `local` | a GPU with about 16 GB | `qwen25-7b` |
| `demo_temporal_context.py` | `local` | a GPU with about 16 GB | `qwen25-7b` |

Install the extras as [Install](../get-started/install.md#choose-extras) shows.
To run a demo on another model, set `FAIR_LLM_DEMO_MODEL`, as [Provider keys](../get-started/provider-keys.md#models-for-the-demos) shows.

## What each reply format asks for

One agent answers the same arithmetic question twice.
Between the runs, the demo installs a second planner.
The first asks for `KEY_VALUE` replies, and the second asks for `JSON_ACTION` replies.

<!-- fmt: off -->

```python title="demos/planner/demo_reply_formats.py"
--8<-- "demos/planner/demo_reply_formats.py"
```

<!-- fmt: on -->

Run it from the repository root:

```bash
python demos/planner/demo_reply_formats.py
```

### What to look for

- **The prompt states the format.** The model is built with `capture_rendered_prompt=True`, and `main()` subscribes to `ModelRequestEvent`. So `requests[0].rendered` is the exact prompt of the agent's first call. Its Output Format section asks for `Thought:`, `Action:`, `tool_name:` and `tool_input:` lines in the key-value run, and for one JSON object in the JSON run.
- **The reply and the step it parsed into.** `main()` prints the agent's first reply from `agent.transcript.messages`. `show_step` prints the `ToolCallBatch` the session log stored for it: the thought and the `simple_calculator` action. The two replies look different, but they parse into the same kind of step.
- **The final answer.** The demo prints the final answer and the number of model calls the run made.
- **Why constrained decoding is off.** Both planners are built with `constrained_decoding=False`. On a model that declares `response_schema`, a constrained call asks for the JSON action schema whatever the reply format says. The reply format matters only on the text path.
- **Installing a planner.** `agent.planner = planner` runs the same checks as the constructor. The new planner must share the agent's model and the executor's registry. `agent.session_log.reset()` runs before each run, so neither run reads the other's turns.

## Write your own planner

fairlib ships one planner, `ReActPlanner`.
A planner of your own implements `AbstractPlanner`.
This demo's `LinePlanner` asks the model for a one-line reply: `CALL`, a tool name and the tool input as a JSON object, or `ANSWER` and the answer.
The demo proves the planner with the planner conformance suite over a scripted model.
Then a `SimpleAgent` runs one question on it with a real model.

<!-- fmt: off -->

??? example "demos/planner/demo_custom_planner.py"

    ```python title="demos/planner/demo_custom_planner.py"
    --8<-- "demos/planner/demo_custom_planner.py"
    ```

<!-- fmt: on -->

Run it from the repository root:

```bash
python demos/planner/demo_custom_planner.py
```

### What to look for

- **The declaration and the properties.** `model_needs = ModelNeeds()` says the planner needs nothing of its model beyond a chat reply. The `llm` and `tool_registry` properties return what the constructor was given. `max_actions_per_turn` returns 1, because one line holds one call.
- **A generated catalog.** `system_prompt` builds the tool catalog with `PromptBuilder.add_tool_registry` and `render_tool_catalog`. The `example_call` function writes each entry's example in the planner's own `CALL` syntax, so no tool text is written by hand. A tool name with a space is refused with `ConfigurationError` before any model call, because a `CALL` line ends the name at its first space.
- **The request is never sent twice.** `aplan` receives the messages the model reads, the request, the step number and the run's `generation_options`. On the step that answers the request, `messages` already ends with it. On a continuation, `request` is `None`. Either way the planner sends `messages` as given. `build_request` joins adjacent user turns with `coalesce_user_turns`.
- **Parsing.** `parse` turns an `ANSWER` line into a `FinalAnswer` and a `CALL` line into a `ToolCallBatch` holding one `Action`. Each step carries the reply's `usage` and `raw_text`. Any other reply raises `PlannerParseError`, whose message is the correction the model reads.
- **Rendering the history.** The session log keeps each step and tool result as a value. `render_step` writes a stored step back in the planner's reply format, so the model sees its own format. `render_observation` returns the tool result as a user turn holding `observation_text`, fairlib's observation block.
- **The conformance report.** `check_conformance(PlannerCase(make=LinePlanner))` builds the planner as `LinePlanner(llm, registry)` over a scripted model. The report prints one line per row. Each row passes, and the stream filter row is not applicable, since `LinePlanner` streams no answer.
- **The run.** With `show_steps=True` the planner prints each step it receives: the step number, the request (on step 0, `None` after it) and the generation options. Then it prints the model's one-line reply. `main()` passes `generation_options={"max_tokens": 96}` to `arun`, and the planner forwards them to the model.

## The other demos in this folder

| Demo | What it teaches |
|---|---|
| [`demo_constrained_tool_input.py`](https://github.com/USAFA-AI-Center/fair_llm/blob/main/demos/planner/demo_constrained_tool_input.py) | `ReActPlanner(constrained_decoding=True)` sends an action schema built from every tool's `input_schema` with each call, when the model declares the `response_schema` generation option. `ModelRequestEvent.response_schema_digest` is set when a call carried a schema. |
| [`demo_multi_tool_turn.py`](https://github.com/USAFA-AI-Center/fair_llm/blob/main/demos/planner/demo_multi_tool_turn.py) | `ReActPlanner(max_actions_per_turn=4)` lets one reply hold up to four actions. Read-only calls in a batch run in parallel, under `ToolExecutor(parallel_read_only=, max_parallel_tools=)`. `ToolBatchScheduledEvent` reports the executor's scheduling decision. |
| [`demo_named_prompt_instructions.py`](https://github.com/USAFA-AI-Center/fair_llm/blob/main/demos/planner/demo_named_prompt_instructions.py) | `PromptBuilder` addresses each format instruction and worked example by name. The names travel through `save_agent_config` and `load_prompts_into_agent`, which fires `PromptsReloadedEvent`. An example that calls a tool the catalog does not hold is refused with `ConfigurationError` before any model call. |
| [`demo_temporal_context.py`](https://github.com/USAFA-AI-Center/fair_llm/blob/main/demos/planner/demo_temporal_context.py) | `PromptBuilder.temporal_context` adds a Current Time section to the system prompt. `ReActPlanner(prompt_builder=...)` renders its prompt from the builder you pass. |

## Try this next

1. Run the reply-format demo on a smaller model through `FAIR_LLM_DEMO_MODEL`.
2. Give `LinePlanner` a second tool, and watch how the model chooses between them.
3. After the custom planner's run, print each message of `agent.transcript.messages`. You will see the steps that `render_step` wrote and the observations that `render_observation` wrote.
