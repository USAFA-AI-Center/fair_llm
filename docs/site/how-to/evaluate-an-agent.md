<!-- guide: ch12 "Installing fairlib and Running the Demos", section "demo_evaluation_grid.py"; ch13 "The Horizon - Present Power and Future Potential", sections "A Sensible Roadmap Toward More Operational Use", "Good Next Projects for Students and Contributors" -->

# How to evaluate an agent

Evaluate an agent when you change it and want to know whether the change helps.
This recipe runs two versions of an agent on your own tasks and compares them.

## 1. Declare each task with its own checker

A `TaskSpec` holds a task's id, the prompt the agent receives and the checker that judges the run.
The agent never sees the checker.
A `Checker` is an async function that reads a `CheckContext` and returns a `CheckResult`:

```python
from fairlib import CheckContext, Checker, CheckResult, TaskSpec


def states(number: str) -> Checker:
    async def check(context: CheckContext) -> CheckResult:
        if number in context.answer.replace(",", ""):
            return CheckResult(passed=True, reason=f"the answer states {number}")
        return CheckResult(passed=False, reason=f"the answer does not state {number}")

    return check


TASKS = [
    TaskSpec(
        task_id="product",
        prompt="What is 3847 multiplied by 2916?",
        check=states("11217852"),
    ),
    TaskSpec(task_id="sum", prompt="What is 4821 plus 1379?", check=states("6200")),
]
```

Besides `answer`, a checker can read `workspace`, the folder the run's file tools were rooted at, and `trace`, the run's record.

## 2. Write one builder

An `AgentBuilder` is an async function of a task and its workspace.
It returns a new agent for every run, so no run sees another run's history:

```python
from pathlib import Path

from fairlib import (
    AbstractAgent,
    AgentBuilder,
    ReActPlanner,
    SimpleAgent,
    SimpleCalculatorTool,
    ToolRegistry,
)


def arithmetic_agents(llm, with_calculator: bool) -> AgentBuilder:
    async def build(task: TaskSpec, workspace: Path) -> AbstractAgent:
        registry = ToolRegistry()
        if with_calculator:
            registry.register_tool(SimpleCalculatorTool())
        return SimpleAgent(llm, ReActPlanner(llm, registry), max_steps=6)

    return build
```

The keyword `with_calculator` makes two versions of one agent.

## 3. Run each version as a cell

`arun_cell` runs every task once and writes the cell's evidence to a folder of its own:

```python
from fairlib import arun_cell

OUT = Path("eval_outputs")
for label, with_calculator in [("calculator", True), ("no-tools", False)]:
    cell = await arun_cell(
        arithmetic_agents(llm, with_calculator), TASKS, out_dir=OUT, label=label
    )
    print(label, f"{cell.successes} of {len(cell.tasks)} passed")
    for result in cell.tasks:
        print(" ", result.task_id, result.success, result.reason)
```

## 4. Write the report

`write_report` reads every cell under the folder and writes `SUMMARY.md`, one row per label:

```python
from fairlib import write_report

summary = write_report(OUT)[0]
print(summary.read_text())
```

## The result

When the version without the calculator gets the product wrong, the loop prints:

```text
calculator 2 of 2 passed
  product True the answer states 11217852
  sum True the answer states 6200
no-tools 1 of 2 passed
  product False the answer does not state 11217852
  sum True the answer states 6200
```

The output folder holds one cell per label, and the summary beside them:

```text
eval_outputs/
    calculator/rep1/    tasks.jsonl  calls.jsonl  cell.json
    no-tools/rep1/      tasks.jsonl  calls.jsonl  cell.json
    SUMMARY.md
```

`SUMMARY.md` gives each label its success count, its parse failures, refused and failed tool calls, and its failed task ids.
Run the cells again after each change, into a new folder.
`write_report(new_folder, before=OUT)` then also writes `DIFF.md`, which matches each label against the earlier run and marks a regression.

## See also

- Concept: [Events and errors](../concepts/events.md#record-a-run), for the trace a checker reads.
- How-to: [Validate and retry](validate-and-retry.md), to hold each answer to a schema during a run.
- Demo: [`demos/evaluation/demo_evaluation_grid.py`](https://github.com/USAFA-AI-Center/fair_llm/blob/main/demos/evaluation/demo_evaluation_grid.py), three word problems run by two versions of an agent.
- Guide: chapter "Installing fairlib and Running the Demos", section "demo_evaluation_grid.py"; chapter "The Horizon - Present Power and Future Potential", section "Good Next Projects for Students and Contributors".
