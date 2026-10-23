# <NOT_REVIEWED>
# demo_write_run_fix.py

"""
Write, run, fix: an agent works until a check the application wrote passes.

The application makes a case folder and puts two files in it: task.md, the
spec of one small function, and check.py, the application's own check of
it. check.py imports solution, runs a fixed set of cases (empty input,
invalid input that must raise ValueError, boundary values, units out of
order or repeated), prints one PASS or FAIL line per case with the expected
and the actual value, and exits 1 if any case fails and 0 when every case
passes. The agent creates solution.py, runs check.py, reads what failed,
reads solution.py and edits the exact text that is wrong, and runs the check
again, until check.py exits 0. Whether the code works is decided by that
exit code, never by the model's own claim.

The agent's tools are all rooted at the case folder: write_file, which
creates a new file and refuses one that exists; edit_file, which changes an
existing file by replacing one exact, unique piece of its text with new
text, and whose refusal shows the file's own lines where the edit was likely
meant; read_file; and run_python (RunPythonTool), which runs a file of the
folder as a script in an isolated child on copies of the folder's files.
The executor holds BasicSecurityManager.from_settings(settings), so every
run is confined, and each run's wall-clock bound stops code that never ends.

Everything the demo prints about the run comes off the agent's event bus,
read as typed objects: each ToolCallPostEvent carries the call's input and,
when the call succeeded, its typed output, so a run of a script is a
PythonRunResult whose exit_code, stdout, stderr and timed_out the demo reads
directly. The console shows each file the agent writes, with the code, each
edit, as the old text and the new text, and each run, numbered, with its
exit status and its output as the model read it, plus a BoundedRunEvent per
run naming the isolation level the child reached. At the end it prints the
verdict, the exit code of the last run of check.py, and solution.py as it is
on disk. A first draft that passes at once is a legitimate run; the fix loop
shows when it misses a case.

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
import tempfile
from pathlib import Path

from fairlib import (
    BasicSecurityManager,
    BoundedRunEvent,
    EditFileTool,
    FairlibError,
    HuggingFaceAdapter,
    PythonRunResult,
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

# How many lines of each output stream of a run the console shows.
OUTPUT_TAIL_LINES = 20

TASK_MD = """\
# parse_duration

Write solution.py defining parse_duration(text), which returns the number of
seconds a duration string stands for, as an int.

- A duration is one or more parts written together, each a whole number
  followed by a unit: h (hours), m (minutes) or s (seconds). "1h30m" is
  5400 and "45s" is 45.
- The units appear in the order h, m, s, each at most once, and any of them
  may be left out: "2h5s" is 7205. A number may be 0, and it may be more
  than 59: "90m" is 5400.
- Anything else raises ValueError: an empty string, a unit out of order or
  repeated, a number without a unit, a unit without a number, a space, a
  sign, or a decimal point.
"""

# The application's check. The agent may read it and run it; its exit code
# is the only thing that says the solution works.
CHECK_PY = """\
import sys

from solution import parse_duration

CASES = [
    ("1h30m", 5400),
    ("45s", 45),
    ("2h5s", 7205),
    ("90m", 5400),
    ("0s", 0),
    ("1h0m0s", 3600),
    ("", ValueError),
    ("30m1h", ValueError),
    ("1h1h", ValueError),
    ("5", ValueError),
    ("h", ValueError),
    ("1h 30m", ValueError),
    ("-5s", ValueError),
    ("1.5h", ValueError),
]

failures = 0
for text, expected in CASES:
    wanted = "ValueError" if expected is ValueError else repr(expected)
    try:
        actual = parse_duration(text)
        got = repr(actual)
        passed = (
            expected is not ValueError
            and type(actual) is int
            and actual == expected
        )
    except Exception as exc:
        got = f"{type(exc).__name__}: {exc}"
        passed = expected is ValueError and isinstance(exc, ValueError)
    if not passed:
        failures += 1
    verdict = "PASS" if passed else "FAIL"
    print(f"{verdict}  parse_duration({text!r}): expected {wanted}, got {got}")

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


def indented(text: str) -> str:
    """text with every line indented, so code and output stand apart from the log."""
    return "\n".join("    " + line for line in text.splitlines())


def last_lines(text: str) -> str:
    """The last OUTPUT_TAIL_LINES lines of text."""
    return "\n".join(text.splitlines()[-OUTPUT_TAIL_LINES:])


class CaseLog:
    """What the agent did in the case folder, as its event bus reported it."""

    def __init__(self) -> None:
        self.runs = 0
        self.check_results: list[PythonRunResult] = []
        # A run's BoundedRunEvent arrives before its ToolCallPostEvent; its
        # line is held here and printed under the run it belongs to.
        self.sandbox_line = ""

    def on_tool_call(self, event: ToolCallPostEvent) -> None:
        """Print one returned tool call: a write, an edit, or a run's outcome."""
        tool_input = event.tool_input if isinstance(event.tool_input, dict) else {}
        if event.tool_name == "write_file":
            print(f"\n[write_file {tool_input.get('path')}]")
            print(indented(str(tool_input.get("content", ""))))
        elif event.tool_name == "edit_file":
            print(f"\n[edit_file {tool_input.get('path')}] old text:")
            print(indented(str(tool_input.get("old_string", ""))))
            print("  new text:")
            print(indented(str(tool_input.get("new_string", ""))))
        elif event.tool_name == "run_python":
            self.runs += 1
            file = os.path.normpath(str(tool_input.get("file")))
            print(f"\n[run_python {file}] run {self.runs}:")
            if isinstance(event.output, PythonRunResult):
                result = event.output
                if file == "check.py":
                    self.check_results.append(result)
                if result.timed_out:
                    print("  timed out")
                else:
                    print(f"  exit code {result.exit_code}")
                if result.stdout:
                    print(f"  stdout:\n{indented(last_lines(result.stdout))}")
                if result.stderr:
                    print(f"  stderr:\n{indented(last_lines(result.stderr))}")
            if self.sandbox_line:
                print(self.sandbox_line)
                self.sandbox_line = ""
        else:
            print(f"\n[{event.tool_name} {tool_input.get('path')}]")
        if not event.succeeded:
            print(f"  failed, and the model read:\n{indented(event.observation)}")

    def on_bounded_run(self, event: BoundedRunEvent) -> None:
        """Keep the isolation level one sandboxed run reached and how it ended."""
        achieved = event.achieved.value if event.achieved is not None else "none"
        self.sandbox_line = (
            f"  [BoundedRunEvent] required={event.required.value} "
            f"achieved={achieved} outcome={event.outcome.value} "
            f"duration={event.duration_seconds:.2f}s"
        )


def build_agent(llm: HuggingFaceAdapter, case: Path) -> SimpleAgent:
    """An agent whose tools create, edit, read and run files of the case folder."""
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
        "says whether the code works. write_file creates a new file and "
        "refuses one that exists, so create solution.py with it once. To "
        "change solution.py after that, read it with read_file, then use "
        "edit_file with old_string copied exactly from the file's current "
        "text and new_string the text to put there. If edit_file refuses, its "
        "message shows the file's lines where the edit was likely meant: copy "
        "old_string from those lines and edit again. Run check.py with "
        "run_python after every change, and read every FAIL line and any "
        "traceback in its output. Repeat until run_python reports exit 0 for "
        "check.py, and only then give your final answer, saying what you had "
        "to fix. Never change check.py."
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

        exit_codes = [result.exit_code for result in log.check_results]
        print(
            f"\nScript runs: {log.runs}. Exit codes of check.py, in order: {exit_codes}"
        )
        if (case / "check.py").read_text() != CHECK_PY:
            print(
                "Verdict: undecided. check.py on disk is not the application's "
                "copy, so its runs decide nothing."
            )
        elif not log.check_results:
            print("Verdict: not shown to work. The agent never ran check.py.")
        elif log.check_results[-1].exit_code == 0:
            print("Verdict: working. The last run of check.py exited 0.")
        else:
            last = log.check_results[-1]
            ending = "timed out" if last.timed_out else f"exited {last.exit_code}"
            print(f"Verdict: not working. The last run of check.py {ending}.")

        solution = case / "solution.py"
        if solution.is_file():
            print(f"\nsolution.py on disk:\n{indented(solution.read_text())}")
        else:
            print("\nThe agent never wrote solution.py.")


if __name__ == "__main__":
    asyncio.run(main())
