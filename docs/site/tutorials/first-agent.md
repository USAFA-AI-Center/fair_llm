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

1.  **Plan.** The planner sees that the task needs exact arithmetic. It decides to use `simple_calculator`, the calculator tool.
2.  **Act.** The planner emits an `Action` that names the tool and gives it the expression as input.
3.  **Execute.** The `ToolExecutor` finds the calculator in the registry and awaits its `acall()` method.
4.  **Observe.** The calculator returns a result that renders as "The result of '(100 + 50) / 25' is 6". The agent stores it as an observation in its session log.
5.  **Plan again.** The planner sees the observation and has what it needs. It emits a `FinalAnswer`.
6.  **Respond.** The agent returns the final text to the user.

The [agent loop](../concepts/agent-loop.md) page follows each of these steps through the code.

## Try this next

Change one thing at a time, and watch how the agent's behavior changes:

1. Change the role definition.
2. Add a second tool.
3. Switch the planner's reply format, if your model supports it.

!!! tip "See what the model reads"
    Print `planner.render_system_prompt()` before the run.
    After the run, print each message of `agent.transcript.messages`.
    You will see the planner's steps, the selected tools and the observations.
