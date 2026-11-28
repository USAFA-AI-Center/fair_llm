<!-- guide: ch01 "How It Works: The ReAct Cycle in Action", "Getting Started: Your First fairlib Agent", "Try This Next"; ch02 "How to Read This Chapter Like a Builder", "Try This Next"; ch12 "Installing fairlib and Running the Demos", sections "Your First 90 Minutes with fairlib", "What Each Demo Family Needs", "demo_single_agent_calculator.py", "demo_advanced_calculator_calculus.py", "Three Good First Modifications"; code from demos/getting_started/demo_single_agent_calculator.py -->

# Your first agent

This tutorial reads the smallest complete fairlib agent.
It has one model, one calculator tool and a chat loop.
The calculator demos are good first stops because they show the basic architecture without many moving parts.
This is the first stop of the [learning path](index.md).
Every later tutorial builds on the pattern it teaches.

## Before you start

The demos in `demos/getting_started/` run a Hugging Face model on a local GPU.

| Demo | Extras | Hardware | Default model |
|---|---|---|---|
| `demo_single_agent_calculator.py` | `local` | a GPU with about 16 GB | `qwen25-7b` |
| `demo_advanced_calculator_calculus.py` | `local`, `math` | a GPU with about 30 GB | `qwen25-14b` |

Install the extras as [Install](../get-started/install.md#choose-extras) shows, for example `pip install -e ".[local,math]"` in a clone.
The model downloads on first use.
To run a demo on another model, set `FAIR_LLM_DEMO_MODEL`, as [Provider keys](../get-started/provider-keys.md#models-for-the-demos) shows.

## The pattern

A first agent is assembled in four steps:

1. Choose a model adapter.
2. Create a `ToolRegistry` and register one or more tools.
3. Create a planner from the model and the registry.
4. Assemble everything into a `SimpleAgent`.

The agent builds its `ToolExecutor` from the planner's registry.
Pass `tool_executor=` only to configure one, for example with a `SecurityManager`.

You will see this pattern in the demos again and again.
Repetition is how the framework teaches its architecture.

## The code

The demo is `demos/getting_started/demo_single_agent_calculator.py`.
Its docstring lists the packages, the hardware and the model it needs.

<!-- fmt: off -->

```python title="demos/getting_started/demo_single_agent_calculator.py"
--8<-- "demos/getting_started/demo_single_agent_calculator.py"
```

<!-- fmt: on -->

Run it from the repository root:

```bash
python demos/getting_started/demo_single_agent_calculator.py
```

## What to look for

- The demo prints the agent's tools, then waits for a question.
- Each calculator call prints before the agent's answer, as a `[tool]` line with the tool, the input the agent chose and the result. The line comes from `on_tool_call`, which `main()` subscribes to `ToolCallPostEvent`.
- `main()` calls `agent.arun` once for each question you type. Type `exit` or `quit` to end.

## What happens on one question

Ask the agent "What is (100 + 50) / 25?".
The agent runs the ReAct (Reason + Act) cycle:

1.  **Plan.** The planner sends the conversation and the tool catalog to the model. The model sees that the task needs exact arithmetic and chooses `simple_calculator`.
2.  **Act.** The planner returns a `ToolCallBatch`: a Thought and one `Action`. The Action names the tool and gives it the expression as input.
3.  **Execute.** The `ToolExecutor` finds the calculator in the registry, checks the input against its schema, and awaits its `acall()` method.
4.  **Observe.** The calculator returns a result that renders as "The result of '(100 + 50) / 25' is 6". The agent appends the step and this observation to its session log.
5.  **Plan again.** The planner calls the model again, with the observation in the conversation. The model has what it needs, so the planner returns a `FinalAnswer`.
6.  **Respond.** `arun` returns the answer text to the user.

The [agent loop](../concepts/agent-loop.md) page follows each of these steps through the code.

## The other demos in this folder

| Demo | What it teaches |
|---|---|
| [`demo_advanced_calculator_calculus.py`](https://github.com/USAFA-AI-Center/fair_llm/blob/main/demos/getting_started/demo_advanced_calculator_calculus.py) | One agent with two tools: `SimpleCalculatorTool` for arithmetic and `AdvancedCalculusTool` for derivatives and integrals. The model picks one per question. Each calculus result prints from the typed `CalculusResult` on the event. It needs the `math` extra. |

The calculus demo is a good second demo.
It moves from one agent with one tool to one agent with many capabilities, and the pattern stays the same.

## Try this next

Run the demo, then change one thing at a time:

1. Change the role definition.
2. Add a second tool.
3. Observe how the agent's behavior changes.

To swap the model, change only the import and the line that builds it.
For example, the same model on an Ollama server is `ChatModel(OllamaAdapter("qwen2.5:7b"))`.
[Swap a model](../how-to/swap-a-model.md) shows the other providers.

!!! tip "See what the model reads"
    Print `planner.render_system_prompt()` before the run.
    After the run, print each message of `agent.transcript.messages`.
    You will see the planner's steps, the selected tools and the observations.
