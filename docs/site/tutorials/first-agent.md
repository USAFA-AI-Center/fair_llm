<!-- guide: ch01 "How It Works: The ReAct Cycle in Action", "Getting Started: Your First fairlib Agent", "Try This Next"; ch02 "How to Read This Chapter Like a Builder", "Try This Next"; code from demos/getting_started/demo_single_agent_calculator.py -->

# Your first agent

This tutorial reads the smallest complete fairlib agent.
It has one model, one calculator tool and a chat loop.
The calculator demos are good first stops because they show the basic architecture without many moving parts.

## The pattern

A first agent is assembled in five steps:

1. Choose a model adapter.
2. Create a `ToolRegistry` and register one or more tools.
3. Create a `ToolExecutor`.
4. Create a planner from the model and the registry.
5. Assemble everything into a `SimpleAgent`.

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

## Try this next

Run the demo, then change one thing at a time:

1. Change the role definition.
2. Add a second tool.
3. Observe how the agent's behavior changes.

!!! tip "See what the model reads"
    Print `planner.render_system_prompt()` before the run.
    After the run, print each message of `agent.transcript.messages`.
    You will see the planner's steps, the selected tools and the observations.
