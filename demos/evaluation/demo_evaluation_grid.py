# <NOT_REVIEWED>
"""
Evaluate your own agent on your own tasks, and compare two versions of it.

Overview:
    An evaluation runs an agent on tasks you declare and records what
    happened. The demo declares three arithmetic word problems as TaskSpec
    entries, each with a checker that reads only the final answer, and
    writes one AbstractEvaluationComposition whose build_agent returns a new
    SimpleAgent for every run. The same composition, built with and without
    the calculator tool, gives two versions of the agent. arun_cell runs
    each version over the three tasks as one cell, named by its label, and
    writes the cell's evidence to a directory of its own. write_report then
    reads every cell under the output folder and writes SUMMARY.md, one row
    per label, so the two versions can be read side by side.

Teaches:
    - TaskSpec(task_id=, prompt=, check=): one task the agent is evaluated
        on; the agent receives the prompt and never sees the checker
    - Checker: a function of the final answer and the run's workspace that
        decides success after the run
    - AbstractEvaluationComposition.build_agent: returns a new agent for
        each run of a task, declared to return AbstractAgent
    - arun_cell(composition, tasks, out_dir=, label=): runs every task once
        and returns a CellResult
    - CellResult.directory, CellResult.successes and CellResult.tasks: where
        the cell's evidence is (tasks.jsonl, calls.jsonl, cell.json), how
        many tasks passed, and one TaskResult per task
    - TaskResult: the verdict, the answer, and the step, model-call and
        tool-call counts read from the run's typed events
    - write_report: writes SUMMARY.md over every cell in the output folder

You will see:
    For each version, the cell's evidence directory and its files, then for
    each task the verdict, the counts and the agent's answer. Last, the
    SUMMARY.md table with one row for "calculator" and one for "no-tools".
    The evidence stays in demos/evaluation/outputs/ to open after the run.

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
    AbstractEvaluationComposition,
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


def mentions(answer: str, number: str) -> bool:
    """Whether the answer states number, with thousands separators ignored."""
    return number in answer.replace(",", "")


# Each checker reads only the final answer; these tasks write no files, so
# the workspace goes unread.
def pencils_are_correct(answer: str, workspace: Path) -> bool:
    """37 boxes of 144 pencils is 5328; 5328 - 1250 = 4078."""
    return mentions(answer, "4078")


def product_is_correct(answer: str, workspace: Path) -> bool:
    """3847 * 2916 = 11217852."""
    return mentions(answer, "11217852")


def fuel_is_correct(answer: str, workspace: Path) -> bool:
    """1374 miles at 28.5 miles per gallon is 48.21 gallons, to two places."""
    return mentions(answer, "48.21")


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


class ArithmeticAgents(AbstractEvaluationComposition):
    """Builds a new arithmetic agent for every run, with or without the calculator."""

    def __init__(self, llm: AbstractChatModel, with_calculator: bool) -> None:
        self.llm = llm
        self.with_calculator = with_calculator

    def build_agent(self, task: TaskSpec, workspace: Path) -> AbstractAgent:
        # A new registry, planner and memory on every call, so no run sees
        # another run's history.
        registry = ToolRegistry()
        if self.with_calculator:
            registry.register_tool(SafeCalculatorTool())
        planner = ReActPlanner(self.llm, registry)
        planner.prompt_builder.role_definition = RoleDefinition(ROLE)
        return SimpleAgent(
            llm=self.llm, planner=planner, memory=WorkingMemory(), max_steps=6
        )


async def main() -> None:
    print(f"Loading {MODEL_NAME}...")
    llm = HuggingFaceAdapter(
        MODEL_NAME, options={"max_tokens": 512, "do_sample": False}
    )

    # Two versions of the agent, each run over the same tasks as one cell.
    print("\nRunning the calculator version...")
    calculator_cell = await arun_cell(
        ArithmeticAgents(llm, with_calculator=True),
        TASKS,
        out_dir=OUT_DIR,
        label="calculator",
    )
    print("Running the no-tools version...")
    no_tools_cell = await arun_cell(
        ArithmeticAgents(llm, with_calculator=False),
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
            if result.error_type is not None:
                print(f"    error: {result.error_type}: {result.error_text}")

    summary_path = write_report(OUT_DIR)[0]
    print(f"\n=== {summary_path} ===")
    print(summary_path.read_text())


if __name__ == "__main__":
    asyncio.run(main())
