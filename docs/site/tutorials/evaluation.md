<!-- guide: ch12 "Installing fairlib and Running the Demos", sections "What Each Demo Family Needs", "Structured Output and Evaluation Demos", "demo_evaluation_grid.py"; ch13 "The Horizon - Present Power and Future Potential", sections "What fairlib Leaves to Your Deployment", "A Sensible Roadmap Toward More Operational Use", "Good Next Projects for Students and Contributors"; code from demos/evaluation/demo_evaluation_grid.py -->

# Evaluation

A change to an agent is a claim that it works better.
An evaluation tests that claim on your own tasks.
This tutorial reads the one demo in `demos/evaluation/`.
It declares three arithmetic word problems, runs two versions of an agent over them, and writes a report that puts the two side by side.
In the [learning path](index.md) evaluation comes after reliability: first hold one answer to a rule, then measure an agent over many tasks.
The [Events and errors](../concepts/events.md#record-a-run) page explains the trace a checker can read, and [Evaluate an agent](../how-to/evaluate-an-agent.md) is the short recipe.

## Before you start

| Demo | Extras | Needs | Default model |
|---|---|---|---|
| `demo_evaluation_grid.py` | `local` | a GPU with about 16 GB | `qwen25-7b` |

Install the extras as [Install](../get-started/install.md#choose-extras) shows.
To run the demo on another model, set `FAIR_LLM_DEMO_MODEL`, as [Provider keys](../get-started/provider-keys.md#models-for-the-demos) shows.

## Two versions of one agent

Each task is a `TaskSpec` with its own checker, and a checker reads only the final answer.
One builder function returns a new `SimpleAgent` for every run, built with or without the calculator tool.
`arun_cell` runs each version over the three tasks and writes the evidence to a folder of its own.
`write_report` then writes a `SUMMARY.md` with one row per version.

<!-- fmt: off -->

```python title="demos/evaluation/demo_evaluation_grid.py"
--8<-- "demos/evaluation/demo_evaluation_grid.py"
```

<!-- fmt: on -->

Run it from the repository root:

```bash
python demos/evaluation/demo_evaluation_grid.py
```

### What to look for

- **The tasks.** `TASKS` holds three `TaskSpec(task_id=, prompt=, check=)` entries: `pencils`, `product` and `fuel`. The agent receives the prompt and never sees the checker.
- **The checker.** `states(number)` returns a `Checker`, an async function of a `CheckContext`. It looks for the number in `context.answer`, with thousands separators ignored. It returns a `CheckResult` whose `reason` says why, and the reason is kept as evidence.
- **The builder.** `arithmetic_agents(llm, with_calculator)` returns an `AgentBuilder`: an async function of a task and its workspace that returns a new agent. Every run gets a new registry, planner and agent, with its own session log, so no run sees another run's history.
- **The cells.** `arun_cell(..., out_dir=OUT_DIR, label="calculator")` runs every task once as one cell, named by its label. The demo prints each cell's directory and its evidence files: `tasks.jsonl`, `calls.jsonl` and `cell.json`.
- **Each task's result.** `cell.tasks` holds one `TaskResult` per task. The demo prints its verdict, its step, model-call and tool-call counts, the agent's answer and the checker's reason. The counts come from the run's typed events.
- **The report.** `write_report(OUT_DIR)` reads every cell under the folder and returns the paths it wrote. The first is `SUMMARY.md`, and the demo prints it: one row for `calculator` and one for `no-tools`.
- **The comparison.** The calculator version passes where the no-tools version's arithmetic fails. The evidence stays in `demos/evaluation/outputs/`, to open after the run.

This folder holds one demo.
The [Reliability](reliability.md) tutorial holds an answer to a schema during one run, and the [Autograders](autograders.md) tutorial grades work with committees of agents.

## Try this next

1. Add a fourth task to `TASKS` with a prompt and a checker of your own. Both versions run it on the next run.
2. Change `ROLE`, run the cells again into a new folder, and call `write_report(new_folder, before=OUT_DIR)`. It also writes `DIFF.md`, which matches each label against the earlier run and marks a regression.
3. Build an evaluation set for your own agent. Write one `AgentBuilder` that returns it, declare each task as a `TaskSpec` with its own `Checker`, and run them with `arun_cell`.
