# <REVIEWED_APPROVED>
# demos/file_tools/demo_write_run_fix.py
"""
Run, fix: an agent repairs buggy code until the application's check passes.

Overview:
    The application writes three files into a case folder: task.md, the
    spec of one function; solution.py, which implements it with bugs; and
    check.py, the application's own check. The agent reads check.py,
    rewrites solution.py and runs check.py until it exits 0. That exit code
    decides whether the fix works, not the model's claim. The agent runs
    code only through RunPythonTool, which runs a script of the folder in an
    isolated child and gives no shell. demo_sandboxed_edit_run gives the
    agent a confined shell instead.

Teaches:
    - EditFileTool, ReplaceFileTool, ReadFileTool: change, rewrite and read
        the files of one folder
    - RunPythonTool: runs a script of the folder in an isolated child; a
        BoundedRunEvent reports the isolation level the child reached
    - SecurityManager.from_settings: the security manager that confines
        each run
    - ToolCallPostEvent.output: a call's typed output, here a PythonRunResult
        or a ReplaceResult

You will see:
    The buggy solution.py the agent starts from, each edit and rewrite it
    makes, and each run with its exit code and output, then the verdict from
    the last run of check.py and solution.py as it is on disk.

Prerequisites:
    - Packages: pip install "fair-llm[local]"
    - Hardware: two GPUs, about 60 GB in total
    - Sandbox: Linux x86_64 with Landlock ABI 4 or later and seccomp
    - Model: qwen3-coder-30b; set FAIR_LLM_DEMO_MODEL to override

Run:
    python demos/file_tools/demo_write_run_fix.py
"""

import asyncio
import os
import tempfile
from pathlib import Path

from fairlib import (
    BoundedRunEvent,
    ChatModel,
    EditFileTool,
    FairlibError,
    HuggingFaceAdapter,
    LocalWorkspace,
    PythonRunResult,
    ReActPlanner,
    ReadFileTool,
    ReplaceFileTool,
    ReplaceResult,
    RoleDefinition,
    RunPythonTool,
    SecurityManager,
    SimpleAgent,
    ToolCallPostEvent,
    ToolExecutor,
    ToolRegistry,
    settings,
)

MODEL_NAME = os.getenv("FAIR_LLM_DEMO_MODEL", "qwen3-coder-30b")

# Each run of a script is stopped after this many seconds.
RUN_WALL_SECONDS = 30

# Enough agent steps for several run-fix rounds.
MAX_STEPS = 20

# How many lines of each output stream of a run the console shows.
OUTPUT_TAIL_LINES = 20

TASK_MD = """\
# parse_duration

parse_duration(text) returns the number of seconds a duration string stands
for, as an int.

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

# The application's starting code: it implements most of the spec, and
# check.py fails on it.
BUGGY_SOLUTION_PY = """\
UNIT_SECONDS = {"h": 360, "m": 60, "s": 1}


def parse_duration(text):
    total = 0
    number = ""
    for char in text:
        if char.isdigit():
            number += char
        elif char in UNIT_SECONDS:
            if not number:
                raise ValueError(f"unit {char!r} without a number")
            total += int(number) * UNIT_SECONDS[char]
            number = ""
        else:
            raise ValueError(f"unexpected character {char!r}")
    if number:
        raise ValueError(f"number {number!r} without a unit")
    return total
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
    "solution.py in the folder implements this spec:\n\n"
    f"{TASK_MD}\n"
    "but check.py, the check of it, fails. check.py alone decides whether the "
    "code works. Fix solution.py until check.py exits 0, without changing "
    "check.py."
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
        """Print one returned tool call: a rewrite, an edit, or a run's outcome."""
        tool_input = event.tool_input if isinstance(event.tool_input, dict) else {}
        if event.tool_name == "replace_file":
            print(f"\n[{event.tool_name} {tool_input.get('path')}]")
            if isinstance(event.output, ReplaceResult):
                result = event.output
                print(f"  {result.path}, {result.bytes_written} bytes, now reads:")
                if result.excerpt is None:
                    print("    (too long to show)")
                else:
                    print(indented(result.excerpt))
            else:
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


def build_agent(llm: ChatModel, case: Path) -> SimpleAgent:
    """An agent whose tools edit, rewrite, read and run case-folder files."""
    registry = ToolRegistry()
    registry.register_tool(EditFileTool(case))
    registry.register_tool(ReplaceFileTool(case))
    registry.register_tool(ReadFileTool(case))
    registry.register_tool(RunPythonTool(case, wall_seconds=RUN_WALL_SECONDS))

    security = SecurityManager.from_settings(settings, LocalWorkspace())
    print(
        "Isolation levels this host reaches: "
        + ", ".join(sorted(level.value for level in security.available_levels()))
    )
    executor = ToolExecutor(registry, security)

    planner = ReActPlanner(llm, registry)
    planner.prompt_builder.role_definition = RoleDefinition(
        "You are a programming agent working in one case folder. check.py is "
        "the application's check of solution.py, and only its exit code "
        "says whether the code works. Run check.py with run_python after "
        "every change, and read every FAIL line and any traceback in its "
        "output. Repeat until run_python reports exit 0 for "
        "check.py, and only then give your final answer, saying what you had "
        "to fix. Never change check.py."
    )

    return SimpleAgent(
        llm=llm,
        planner=planner,
        tool_executor=executor,
        max_steps=MAX_STEPS,
    )


async def main() -> None:
    print(f"Loading {MODEL_NAME} via the HuggingFaceAdapter...")
    llm = ChatModel(
        HuggingFaceAdapter(MODEL_NAME, do_sample=False), options={"max_tokens": 1024}
    )

    with tempfile.TemporaryDirectory() as tmp:
        case = Path(tmp).resolve()
        (case / "task.md").write_text(TASK_MD)
        (case / "solution.py").write_text(BUGGY_SOLUTION_PY)
        (case / "check.py").write_text(CHECK_PY)
        print(f"Case folder: {case}")
        print(
            "\nsolution.py, the application's starting code:\n"
            f"{indented(BUGGY_SOLUTION_PY)}"
        )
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

        solution = (case / "solution.py").read_text()
        print(f"\nsolution.py on disk:\n{indented(solution)}")


if __name__ == "__main__":
    asyncio.run(main())
