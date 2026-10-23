# <NOT_REVIEWED>
# demo_write_run_fix.py

"""
Write, run, fix: an agent works until a check the application wrote passes.

The application makes a case folder and puts two files in it: task.md, the
spec of one small function, and check.py, the application's own check of
it. check.py imports solution, runs a fixed set of cases (edge cases among
them), prints one line per case with the expected and the actual value, and
exits 1 if any case fails and 0 when every case passes. The agent writes
solution.py, runs check.py, reads what failed, changes the code, and runs
the check again, until check.py exits 0. Whether the code works is decided
by that exit code, never by the model's own claim.

The agent's tools are all rooted at the case folder: write_file, edit_file
and read_file, and run_python (RunPythonTool), which runs a file of the
folder as a script in an isolated child on copies of the folder's files.
The executor holds BasicSecurityManager.from_settings(settings), so every
run is confined, and each run's wall-clock bound stops code that never ends.

Everything the demo prints about the run comes off the agent's event bus:
each file the agent writes or edits, with the code; each run of a script,
numbered, with its exit status and the tail of its output, as the model
read it; and a BoundedRunEvent per run naming the isolation level the child
reached. At the end it prints the verdict, taken from the last run of
check.py on the bus, and solution.py as it is on disk. A first draft that
passes at once is a legitimate run; the fix loop shows when it misses a
case.

Prerequisites:
    pip install "fair-llm[local]"
    Linux with Landlock ABI 4 or later and seccomp, which the isolated child
    of RunPythonTool needs.
    A GPU for the local model. Set FAIR_LLM_DEMO_MODEL to choose another
    HuggingFace model alias.

Run:
    python demos/demo_write_run_fix.py
"""

import asyncio
import os
import re
import tempfile
from pathlib import Path

from fairlib import (
    BasicSecurityManager,
    BoundedRunEvent,
    EditFileTool,
    FairlibError,
    HuggingFaceAdapter,
    ReActPlanner,
    ReadFileTool,
    RoleDefinition,
    RunPythonTool,
    SimpleAgent,
    ToolCallPostEvent,
    ToolExecutor,
    ToolRegistry,
    WorkingMemory,
    WriteFileTool,
    settings,
)

MODEL_NAME = os.environ.get("FAIR_LLM_DEMO_MODEL", "qwen25-14b")

# Each run of a script is stopped after this many seconds.
RUN_WALL_SECONDS = 30

# Enough agent steps for several write-run-fix rounds.
MAX_STEPS = 20

# How many lines of a run's output the console shows.
OUTPUT_TAIL_LINES = 16

TASK_MD = """\
# average_grade

Write solution.py defining average_grade(scores).

- scores is a list of numbers.
- Return the mean of the scores as a float rounded to one decimal place,
  rounding halves up as the number is written in decimal: a mean of 84.25
  is 84.3.
- Every score must be from 0 to 100 inclusive; any other score raises
  ValueError.
- An empty list raises ValueError.
"""

# The application's check. The agent may read it and run it; its exit code
# is the only thing that says the solution works.
CHECK_PY = """\
import sys

from solution import average_grade

CASES = [
    ([90, 80], 85.0),
    ([100], 100.0),
    ([0, 100], 50.0),
    ([70, 71, 71], 70.7),
    ([84, 84.5], 84.3),
    ([0, 0.5], 0.3),
    ([1.15], 1.2),
    ([84.21], 84.2),
    ([84, 84, 84.14], 84.0),
    ([], ValueError),
    ([50, 101], ValueError),
    ([-1, 80], ValueError),
]

failures = 0
for scores, expected in CASES:
    wanted = "ValueError" if expected is ValueError else repr(expected)
    try:
        actual = average_grade(list(scores))
        got = repr(actual)
        passed = (
            expected is not ValueError
            and type(actual) is float
            and actual == expected
        )
    except Exception as exc:
        got = f"{type(exc).__name__}: {exc}"
        passed = expected is ValueError and isinstance(exc, ValueError)
    if not passed:
        failures += 1
    verdict = "PASS" if passed else "FAIL"
    print(f"{verdict}  average_grade({scores!r}): expected {wanted}, got {got}")

print(f"{len(CASES) - failures} of {len(CASES)} cases pass")
sys.exit(1 if failures else 0)
"""

QUESTION = (
    "Implement the function this spec describes, in solution.py:\n\n"
    f"{TASK_MD}\n"
    "check.py in the folder is the check of it, and it alone decides whether "
    "your code works. Run check.py, and keep fixing solution.py until it "
    "exits 0."
)

# A run_python observation opens with its status line, such as
# "Python run (exit 1):".
STATUS_LINE = re.compile(r"^Python run \((?P<status>[^)]*)\):")


def input_field(event: ToolCallPostEvent, name: str) -> str:
    """One field of a call's input, as the planner sent it."""
    if isinstance(event.tool_input, dict):
        return str(event.tool_input.get(name, ""))
    return str(event.tool_input)


def run_status(event: ToolCallPostEvent) -> str:
    """The status of one run_python call: "exit 0", "exit 1", "timed out", ..."""
    match = STATUS_LINE.match(event.observation)
    if not event.succeeded or match is None:
        return "failed: " + event.observation.splitlines()[0]
    return match.group("status")


def indented(text: str) -> str:
    """text with every line indented, so code stands apart from the log."""
    return "\n".join("    " + line for line in text.splitlines())


class CaseLog:
    """What the agent did in the case folder, as its event bus reported it."""

    def __init__(self) -> None:
        self.runs = 0
        self.check_runs: list[ToolCallPostEvent] = []
        # A run's BoundedRunEvent arrives before its ToolCallPostEvent; its
        # line is held here and printed under the run it belongs to.
        self.sandbox_line = ""

    def on_tool_call(self, event: ToolCallPostEvent) -> None:
        """Print one returned tool call: the code written, or the run's outcome."""
        path = input_field(event, "path")
        if event.tool_name == "write_file":
            print(f"\n[write_file {path}]")
            print(indented(input_field(event, "content")))
        elif event.tool_name == "edit_file":
            print(f"\n[edit_file {path}] replace:")
            print(indented(input_field(event, "old_string")))
            print("  with:")
            print(indented(input_field(event, "new_string")))
        elif event.tool_name == "run_python":
            self.runs += 1
            file = os.path.normpath(input_field(event, "file"))
            if file == "check.py":
                self.check_runs.append(event)
            print(f"\n[run_python {file}] run {self.runs}: {run_status(event)}")
            tail = event.observation.splitlines()[1:][-OUTPUT_TAIL_LINES:]
            print(indented("\n".join(tail)))
            if self.sandbox_line:
                print(self.sandbox_line)
                self.sandbox_line = ""
            return
        else:
            print(f"\n[{event.tool_name} {path}]")
        if not event.succeeded:
            print(f"  failed: {event.observation}")

    def on_bounded_run(self, event: BoundedRunEvent) -> None:
        """Keep the isolation level one sandboxed run reached and how it ended."""
        achieved = event.achieved.value if event.achieved is not None else "none"
        self.sandbox_line = (
            f"  [BoundedRunEvent] required={event.required.value} "
            f"achieved={achieved} outcome={event.outcome.value} "
            f"duration={event.duration_seconds:.2f}s"
        )


def build_agent(llm: HuggingFaceAdapter, case: Path) -> SimpleAgent:
    """An agent whose tools write, edit, read and run files of the case folder."""
    registry = ToolRegistry()
    registry.register_tool(WriteFileTool(case))
    registry.register_tool(EditFileTool(case))
    registry.register_tool(ReadFileTool(case))
    registry.register_tool(RunPythonTool(case, wall_seconds=RUN_WALL_SECONDS))

    security = BasicSecurityManager.from_settings(settings)
    print(
        "Isolation levels this host reaches: "
        + ", ".join(sorted(level.value for level in security.available_levels()))
    )
    executor = ToolExecutor(registry, security)

    planner = ReActPlanner(llm, registry)
    planner.prompt_builder.role_definition = RoleDefinition(
        "You are a programming agent working in one case folder. check.py is "
        "the application's check of the code you write, and only its exit code "
        "says whether the code works. Work in a loop: create solution.py with "
        "write_file; run check.py with run_python; read every FAIL line and any "
        "traceback in its output; change solution.py with edit_file; then run "
        "check.py again. edit_file replaces old_string, which must match the "
        "file's current text exactly once, indentation included: before an "
        "edit, read solution.py with read_file and copy old_string from what "
        "it shows, since your earlier edits have changed the file. Prefer "
        "replacing the whole function at once. Repeat until run_python reports "
        "exit 0 for check.py, and only then give your final answer, saying what "
        "you had to fix. Never change check.py."
    )

    return SimpleAgent(
        llm=llm,
        planner=planner,
        tool_executor=executor,
        memory=WorkingMemory(),
        max_steps=MAX_STEPS,
    )


async def main() -> None:
    print(f"Loading {MODEL_NAME} via the HuggingFaceAdapter...")
    llm = HuggingFaceAdapter(MODEL_NAME, max_new_tokens=1024, temperature=0.2)

    with tempfile.TemporaryDirectory() as tmp:
        case = Path(tmp).resolve()
        (case / "task.md").write_text(TASK_MD)
        (case / "check.py").write_text(CHECK_PY)
        print(f"Case folder: {case}")
        print(f"\ntask.md:\n{indented(TASK_MD)}")
        print(f"\ncheck.py, written by the application:\n{indented(CHECK_PY)}\n")

        agent = build_agent(llm, case)
        log = CaseLog()
        agent.events.subscribe(ToolCallPostEvent, log.on_tool_call)
        agent.events.subscribe(BoundedRunEvent, log.on_bounded_run)

        print(f"Task:\n{indented(QUESTION)}")
        try:
            answer = await agent.arun(QUESTION)
            print("\n" + "=" * 60)
            print(f"Agent answer:\n{answer}")
        except FairlibError as exc:
            print("\n" + "=" * 60)
            print(f"The agent stopped without an answer: {type(exc).__name__}: {exc}")
        print("=" * 60)

        print(f"\nScript runs: {log.runs}. Runs of check.py: {len(log.check_runs)}.")
        if (case / "check.py").read_text() != CHECK_PY:
            print(
                "Verdict: undecided. check.py on disk is not the application's "
                "copy, so its runs decide nothing."
            )
        elif not log.check_runs:
            print("Verdict: not shown to work. The agent never ran check.py.")
        else:
            status = run_status(log.check_runs[-1])
            if status == "exit 0":
                print("Verdict: working. The last run of check.py exited 0.")
            else:
                print(f"Verdict: not working. The last run of check.py: {status}.")

        solution = case / "solution.py"
        if solution.is_file():
            print(f"\nsolution.py on disk:\n{indented(solution.read_text())}")
        else:
            print("\nThe agent never wrote solution.py.")


if __name__ == "__main__":
    asyncio.run(main())
