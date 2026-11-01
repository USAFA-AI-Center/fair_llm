# <NOT_REVIEWED>
"""
Evaluate your own agent on your own tasks, and compare two versions of it.

Overview:
    An evaluation runs an agent on tasks you declare and records what
    happened. The demo declares three arithmetic word problems as TaskSpec
    entries, each with an async checker that reads only the final answer, and
    writes one async builder that returns a new SimpleAgent for every run. The
    same builder, made with and without the calculator tool, gives two
    versions of the agent. arun_cell runs
    each version over the three tasks as one cell, named by its label, and
    writes the cell's evidence to a directory of its own. write_report then
    reads every cell under the output folder and writes SUMMARY.md, one row
    per label, so the two versions can be read side by side.

Teaches:
    - TaskSpec(task_id=, prompt=, check=): one task the agent is evaluated
        on; the agent receives the prompt and never sees the checker
    - Checker: an async function that reads a CheckContext (the final answer,
        the run's workspace and its trace) and returns a CheckResult after the
        run
    - CheckResult(passed=, reason=): the verdict, and why, kept as evidence
    - AgentBuilder: an async function of a task and its workspace that returns
        a new agent for each run of the task
    - arun_cell(builder, tasks, out_dir=, label=): runs every task once
        and returns a CellResult
    - CellResult.directory, CellResult.successes and CellResult.tasks: where
        the cell's evidence is (tasks.jsonl, calls.jsonl, cell.json), how
        many tasks passed, and one TaskResult per task
    - TaskResult: the verdict and its reason, the answer, and the step,
        model-call and tool-call counts read from the run's typed events
    - write_report: writes SUMMARY.md over every cell in the output folder

You will see:
    For each version, the cell's evidence directory and its files, then for
    each task the verdict, the counts, the agent's answer and the checker's
    reason. Last, the SUMMARY.md table with one row for "calculator" and one
    for "no-tools". The evidence stays in demos/evaluation/outputs/ to open
    after the run.

Prerequisites:
    - Packages: pip install "fair-llm[local]"
    - Hardware: a GPU with about 16 GB
    - Model: qwen25-7b; set FAIR_LLM_DEMO_MODEL to override

Run:
    python demos/evaluation/demo_evaluation_grid.py
"""

import asyncio
import os
from pathlib import Path

from fairlib import (
    AbstractAgent,
    AbstractChatModel,
    AgentBuilder,
    ChatModel,
    CheckContext,
    CheckResult,
    HuggingFaceAdapter,
    ReActPlanner,
    RoleDefinition,
    SafeCalculatorTool,
    SimpleAgent,
    TaskSpec,
    ToolRegistry,
    WorkingMemory,
    arun_cell,
    write_report,
)

MODEL_NAME = os.environ.get("FAIR_LLM_DEMO_MODEL", "qwen25-7b")
OUT_DIR = Path(__file__).parent / "outputs"

ROLE = (
    "You solve arithmetic word problems. "
    "End your answer with the final number written in digits."
)


def states(context: CheckContext, number: str) -> CheckResult:
    """Whether the answer states number, with thousands separators ignored."""
    if number in context.answer.replace(",", ""):
        return CheckResult(passed=True, reason=f"found {number} in the final answer")
    return CheckResult(passed=False, reason=f"{number} is not in the final answer")


# Each checker reads only the final answer; these tasks write no files, so
# the workspace goes unread.
async def pencils_are_correct(context: CheckContext) -> CheckResult:
    """37 boxes of 144 pencils is 5328; 5328 - 1250 = 4078."""
    return states(context, "4078")


async def product_is_correct(context: CheckContext) -> CheckResult:
    """3847 * 2916 = 11217852."""
    return states(context, "11217852")


async def fuel_is_correct(context: CheckContext) -> CheckResult:
    """1374 miles at 28.5 miles per gallon is 48.21 gallons, to two places."""
    return states(context, "48.21")


TASKS = [
    TaskSpec(
        task_id="pencils",
        prompt=(
            "A school orders 37 boxes of 144 pencils each and hands out "
            "1250 pencils. How many pencils are left?"
        ),
        check=pencils_are_correct,
    ),
    TaskSpec(
        task_id="product",
        prompt="What is 3847 multiplied by 2916?",
        check=product_is_correct,
    ),
    TaskSpec(
        task_id="fuel",
        prompt=(
            "A truck drives 1374 miles and gets 28.5 miles per gallon. "
            "How many gallons does it use, rounded to two decimal places?"
        ),
        check=fuel_is_correct,
    ),
]


def arithmetic_agents(llm: AbstractChatModel, with_calculator: bool) -> AgentBuilder:
    """A builder of new arithmetic agents, with or without the calculator."""

    async def build(task: TaskSpec, workspace: Path) -> AbstractAgent:
        # A new registry, planner and memory on every call, so no run sees
        # another run's history.
        registry = ToolRegistry()
        if with_calculator:
            registry.register_tool(SafeCalculatorTool())
        planner = ReActPlanner(llm, registry)
        planner.prompt_builder.role_definition = RoleDefinition(ROLE)
        return SimpleAgent(
            llm=llm, planner=planner, memory=WorkingMemory(), max_steps=6
        )

    return build


async def main() -> None:
    print(f"Loading {MODEL_NAME}...")
    llm = ChatModel(
        HuggingFaceAdapter(MODEL_NAME, do_sample=False), options={"max_tokens": 512}
    )

    # Two versions of the agent, each run over the same tasks as one cell.
    print("\nRunning the calculator version...")
    calculator_cell = await arun_cell(
        arithmetic_agents(llm, with_calculator=True),
        TASKS,
        out_dir=OUT_DIR,
        label="calculator",
    )
    print("Running the no-tools version...")
    no_tools_cell = await arun_cell(
        arithmetic_agents(llm, with_calculator=False),
        TASKS,
        out_dir=OUT_DIR,
        label="no-tools",
    )

    for cell in (calculator_cell, no_tools_cell):
        print(f"\n=== Cell {cell.directory} ===")
        for evidence in sorted(cell.directory.iterdir()):
            print(f"  evidence: {evidence.name}, {evidence.stat().st_size} bytes")
        print(f"{cell.successes} of {len(cell.tasks)} tasks passed")
        for result in cell.tasks:
            verdict = "passed" if result.success else "failed"
            print(
                f"  {result.task_id}: {verdict}; steps: {result.steps}, "
                f"model calls: {result.model_calls}, tool calls: {result.tool_calls}"
            )
            print(f"    answer: {result.answer}")
            print(f"    reason: {result.reason}")
            if result.error_type is not None:
                print(f"    error: {result.error_type}: {result.error_text}")

    summary_path = write_report(OUT_DIR)[0]
    print(f"\n=== {summary_path} ===")
    print(summary_path.read_text())


if __name__ == "__main__":
    asyncio.run(main())
