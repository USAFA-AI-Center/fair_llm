# <NOT_REVIEWED>
# demos/autograders/demo_committee_of_agents_coding_autograder.py
"""
A committee of agents grades programming assignments against a rubric.

Overview:
    For each submission a manager SimpleAgent delegates to worker agents:
    code_runner runs the assignment's tests with CodeExecutionTool,
    static_analyzer reviews style and logic_reviewer the approach; then the
    manager calls GradeCodeFromRubricTool. Every tool works on a temporary
    case folder (solution.py, test_solution.py, rubric.txt, reviews/), so no
    model copies code into a tool input. With no arguments the demo grades
    built-in samples; --help lists the flags that grade your own files.

Teaches:
    - build_worker_manager and WorkerAgentTool: a manager whose tools are
        other agents
    - CodeExecutionTool, SecurityManager and CapabilityBag: student code
        runs in an isolated child process
    - BoundedRunEvent: the isolation level each test run reached
    - ToolCallPostEvent: each review is filed from the typed result the call
        carried

You will see:
    Each seat's tool calls and how the scheduler grouped each manager turn,
    then one FINAL SCORE line per submission. The reports are written to
    demos/autograders/outputs/coding_autograder/.

Prerequisites:
    - Packages: pip install "fair-llm[local]" pytest
    - Hardware: a GPU with about 30 GB
    - Sandbox: Linux x86_64 with Landlock ABI 4 or later and seccomp; elsewhere
        the run is refused and the report says so
    - Model: Qwen/Qwen2.5-14B-Instruct; set FAIR_LLM_DEMO_MODEL to override

Run:
    python demos/autograders/demo_committee_of_agents_coding_autograder.py
"""

import argparse
import asyncio
import json
import os
import tempfile
from pathlib import Path
from typing import List, Optional, Tuple

# The helpers both committee demos share.
from autograder_common import (
    CaseClerk,
    create_agent,
    format_report,
    score_line,
    show_schedule,
    watch_seat,
)

from fairlib import (
    AbstractTool,
    Action,
    AgentEventBus,
    BoundedRunEvent,
    CapabilityBag,
    ChatModel,
    CodeExecutionTool,
    CodeTestReport,
    DocumentProcessor,
    Example,
    FairlibError,
    FinalAnswer,
    GradeCodeFromRubricTool,
    HuggingFaceAdapter,
    LocalWorkspace,
    Observation,
    PromptBuilder,
    ReadFileTool,
    RoleDefinition,
    SecurityManager,
    SideEffect,
    SimpleAgent,
    Thought,
    ToolBatchScheduledEvent,
    ToolCallBatch,
    ToolCallPostEvent,
    WorkerAgentTool,
    build_worker_manager,
    settings,
)

# One model plays every seat for the whole batch. The grade must tell an
# excellent submission from an average one, and a 7B grader scores them
# alike, so the default is a 14B instruct model; override with
# FAIR_LLM_DEMO_MODEL to experiment.
MODEL_NAME = os.getenv("FAIR_LLM_DEMO_MODEL", "Qwen/Qwen2.5-14B-Instruct")

# The wall clock each test run may take, the child's start-up included.
# A submission that loops forever is reported as timed out at this bound.
GRADING_WALL_SECONDS = 60

# The files of one submission's case folder. The tests import the code under
# test by its module name, so the submission is saved as solution.py.
CODE_FILE = "solution.py"
TESTS_FILE = "test_solution.py"
RUBRIC_FILE = "rubric.txt"
TEST_RESULTS_FILE = "reviews/test_results.txt"

# Each reviewer's report is filed under the name of the seat that wrote it.
REVIEW_FILES = {
    "static_analyzer": "reviews/static_analysis.txt",
    "logic_reviewer": "reviews/logic_review.txt",
}

# The grading tool's input: the five files it grades from.
GRADE_INPUT = {
    "rubric_file": RUBRIC_FILE,
    "code_file": CODE_FILE,
    "test_results_file": TEST_RESULTS_FILE,
    "static_analysis_file": REVIEW_FILES["static_analyzer"],
    "logic_review_file": REVIEW_FILES["logic_reviewer"],
}


DEFAULT_OUTPUT = Path(__file__).parent / "outputs" / "coding_autograder"

# The built-in samples the demo grades
SAMPLE_RUBRIC = """Programming Assignment 1: Calculator Functions

Implement add, subtract, multiply, divide and power for any numbers.

1. Correctness (40 points)
   - All unit tests pass (30 pts)
   - Edge cases handled: negative numbers and exponents (10 pts)
2. Code quality (25 points)
   - Follows PEP 8 style (10 pts)
   - Clear, meaningful names (10 pts)
   - No unnecessary complexity (5 pts)
3. Documentation (20 points)
   - Every function has a docstring (10 pts)
   - Docstrings describe parameters and return values (10 pts)
4. Error handling (15 points)
   - Division by zero raises ValueError with a clear message (15 pts)

TOTAL: 100 points. A: 90-100, B: 80-89, C: 70-79, D: 60-69, F: below 60.
"""

SAMPLE_SUBMISSIONS = {
    "student1_excellent.txt": '''"""Assignment 1: calculator functions."""


def add(a, b):
    """Return the sum of a and b."""
    return a + b


def subtract(a, b):
    """Return a minus b."""
    return a - b


def multiply(a, b):
    """Return the product of a and b."""
    return a * b


def divide(a, b):
    """Return a divided by b.

    Raises ValueError when b is zero.
    """
    if b == 0:
        raise ValueError("Cannot divide by zero")
    return a / b


def power(base, exponent):
    """Return base raised to exponent, for any real exponent."""
    return base**exponent
''',
    "student2_average.txt": """# Basic calculator functions


def add(a, b):
    # adds two numbers
    return a + b


def subtract(a, b):
    return a - b


def multiply(a, b):
    result = a * b
    return result


def divide(a, b):
    if b != 0:
        return a / b
    else:
        return None


def power(base, exp):
    result = 1
    for i in range(int(exp)):
        result = result * base
    return result
""",
    "student3_poor.txt": """def add(x,y):
    return x+y
def subtract(x,y):
    return x-y
def multiply(x,y):
    answer=0
    for i in range(y):
        answer=answer+x
    return answer
def divide(x,y):
    return x/y
def power(x,y):
    pass
""",
}

SAMPLE_TESTS = """import pytest

from solution import add, divide, multiply, power, subtract


def expect(actual, expected):
    if actual != expected:
        pytest.fail(f"expected {expected!r}, got {actual!r}")


def test_add():
    expect(add(2, 3), 5)
    expect(add(-1, -1), -2)


def test_subtract():
    expect(subtract(10, 5), 5)
    expect(subtract(5, -3), 8)


def test_multiply():
    expect(multiply(3, 4), 12)
    expect(multiply(-2, -3), 6)


def test_divide():
    expect(divide(7, 2), 3.5)


def test_divide_by_zero():
    with pytest.raises((ValueError, ZeroDivisionError)):
        divide(10, 0)


def test_power():
    expect(power(2, 3), 8)
    expect(power(5, 0), 1)


def test_power_negative_exponent():
    expect(power(2, -1), 0.5)
"""


def write_samples(folder: Path) -> Tuple[Path, Path, Path]:
    """Write the built-in samples into folder; return the submissions, rubric and tests paths."""
    submissions = folder / "submissions"
    submissions.mkdir()
    for name, code in SAMPLE_SUBMISSIONS.items():
        (submissions / name).write_text(code, encoding="utf-8")
    rubric = folder / "rubric.txt"
    rubric.write_text(SAMPLE_RUBRIC, encoding="utf-8")
    tests = folder / "test_calculator.txt"
    tests.write_text(SAMPLE_TESTS, encoding="utf-8")
    return submissions, rubric, tests


def write_case_folder(case: Path, code: str, rubric: str, tests: Optional[str]) -> None:
    """Fill one submission's case folder with the files the committee reads.

    Without tests (--no-run) the test results file is written now, saying
    so, since there is no test run to file it.
    """
    (case / CODE_FILE).write_text(code, encoding="utf-8")
    (case / RUBRIC_FILE).write_text(rubric, encoding="utf-8")
    if tests is not None:
        (case / TESTS_FILE).write_text(tests, encoding="utf-8")
    else:
        (case / "reviews").mkdir()
        (case / TEST_RESULTS_FILE).write_text(
            "Test execution was disabled for this run.", encoding="utf-8"
        )


def on_bounded_run(event: BoundedRunEvent) -> None:
    """Show one test run: the isolation level its child reached and how it ended."""
    achieved = event.achieved.value if event.achieved is not None else "none"
    print(
        f"[BoundedRunEvent] {event.entry_point} required={event.required.value} "
        f"achieved={achieved} outcome={event.outcome.value} "
        f"duration={event.duration_seconds:.2f}s"
    )


def build_committee(
    llm: ChatModel, case: Path, clerk: CaseClerk, run_tests: bool
) -> SimpleAgent:
    """Build the manager over the committee, every tool rooted at the case folder."""
    # The reviewers are ordinary SimpleAgents that read the case
    # folder with read_file; wrapping one in a WorkerAgentTool puts it on
    # the manager's roster, and the manager model reads the description.
    # READ_ONLY is the author's assertion that a reviewer mutates nothing,
    # which lets the executor run several reviews concurrently in one turn.
    static_analyzer = create_agent(
        llm,
        "A senior developer. Read the file the subtask names with read_file, "
        "then review its style, clarity, comments and complexity without "
        "running it, and report your findings as your final answer.",
        [ReadFileTool(case)],
        watch_seat(AgentEventBus(), "static_analyzer"),
    )
    logic_reviewer = create_agent(
        llm,
        "A principal software architect. Read the file the subtask names with "
        "read_file, then review its algorithmic approach, logic, edge cases "
        "and efficiency, and report your findings as your final answer.",
        [ReadFileTool(case)],
        watch_seat(AgentEventBus(), "logic_reviewer"),
    )
    committee: List[AbstractTool] = [
        WorkerAgentTool(
            static_analyzer,
            name="static_analyzer",
            description=(
                "Delegate a static code review to a senior developer who reads "
                "a file of the case folder and checks its style, clarity, "
                "comments and complexity without running it. Name the file in "
                f"the subtask. The review is filed as {REVIEW_FILES['static_analyzer']}."
            ),
            side_effect=SideEffect.READ_ONLY,
        ),
        WorkerAgentTool(
            logic_reviewer,
            name="logic_reviewer",
            description=(
                "Delegate a conceptual review to a principal architect who "
                "reads a file of the case folder and assesses its algorithmic "
                "approach, logic and efficiency. Name the file in the subtask. "
                f"The review is filed as {REVIEW_FILES['logic_reviewer']}."
            ),
            side_effect=SideEffect.READ_ONLY,
        ),
    ]

    # The code_runner runs untrusted student code, so its executor holds a
    # security manager that runs the tests in an isolated child, with a
    # capability bag granting the test tool, the case folder it reads and
    # the model. Its wrapper keeps WorkerAgentTool's conservative EXTERNAL
    # default: the scheduler runs it alone as a sequential barrier.
    if run_tests:
        run_tests_tool = CodeExecutionTool(case, wall_seconds=GRADING_WALL_SECONDS)
        bag = CapabilityBag.for_tools(
            [run_tests_tool],
            path_prefixes=[str(case)],
            models=[llm.describe_config().model_name],
        )
        security = SecurityManager.from_settings(settings, LocalWorkspace())
        runner_bus = watch_seat(AgentEventBus(), "code_runner")
        runner_bus.subscribe(BoundedRunEvent, on_bounded_run)

        # The test report is the run's typed CodeTestReport, filed whole;
        # a run that was refused files the refusal the model read.
        def file_test_report(event: ToolCallPostEvent) -> None:
            if isinstance(event.output, CodeTestReport):
                clerk.save(TEST_RESULTS_FILE, event.output.render())
            else:
                clerk.save(
                    TEST_RESULTS_FILE, f"The tests did not run: {event.observation}"
                )

        runner_bus.subscribe(ToolCallPostEvent, file_test_report)
        code_runner = create_agent(
            llm,
            "A QA engineer. Run the test file the subtask names with "
            "run_code_with_tests, once. Then report how many tests passed and "
            "failed, and which, as your final answer.",
            [run_tests_tool],
            runner_bus,
            security_manager=security.with_capability_bag(bag),
        )
        committee.insert(
            0,
            WorkerAgentTool(
                code_runner,
                name="code_runner",
                description=(
                    "Delegate test execution to a QA engineer who runs a pytest "
                    "file of the case folder in an isolated sandbox and reports "
                    "the results. Name the test file in the subtask. The test "
                    f"report is filed as {TEST_RESULTS_FILE}."
                ),
            ),
        )

    # The rubric aligner's seat is the grading tool itself, rooted at the
    # case folder: the manager names the files, and the tool reads them.
    committee.append(GradeCodeFromRubricTool(llm, case))

    # Application prompt content for the manager: fairlib ships only the
    # mandatory JSON format rules, and a local model needs a role and worked
    # examples of the turn shapes to hit the contract reliably. The examples
    # teach delegation, grading, recovering from a review not filed yet,
    # the final answer and a grading tool that keeps failing.
    grade = Action("grade_code_from_rubric", GRADE_INPUT)
    review_logic = Action(
        "logic_reviewer",
        {"subtask": f"Review {CODE_FILE} for its logic, edge cases and efficiency."},
    )
    grading_failed = Observation(
        "grade_code_from_rubric",
        "Error in tool 'grade_code_from_rubric': No grade was produced ...",
    )
    builder = PromptBuilder()
    builder.role_definition = RoleDefinition(
        "You are the lead developer coordinating a code review committee. "
        f"The submission is {CODE_FILE} in the case folder, beside the "
        f"assignment's tests ({TESTS_FILE}) and its rubric ({RUBRIC_FILE}). "
        "Every tool reads the case folder by relative path, so a subtask names "
        "the files to work on and never contains code. Each review is filed "
        "into reviews/ when its delegation returns."
    )
    builder.examples.append(
        Example(
            "Grade the submission in the case folder.",
            (
                ToolCallBatch(
                    Thought(
                        "The two reviews are independent, so I delegate both "
                        "in one turn."
                    ),
                    (
                        Action(
                            "static_analyzer",
                            {
                                "subtask": f"Review {CODE_FILE} for style, "
                                "comments and complexity."
                            },
                        ),
                        review_logic,
                    ),
                ),
            ),
        )
    )
    builder.examples.append(
        Example(
            None,
            (
                Observation("logic_reviewer", "<the last review>"),
                ToolCallBatch(Thought("Every review is filed, so I grade."), (grade,)),
            ),
        )
    )
    builder.examples.append(
        Example(
            None,
            (
                Observation(
                    "grade_code_from_rubric",
                    "Error in tool 'grade_code_from_rubric': File "
                    f"'{REVIEW_FILES['logic_reviewer']}' does not exist. ...",
                ),
                ToolCallBatch(
                    Thought("The logic review is not filed yet, so I delegate it."),
                    (review_logic,),
                ),
            ),
        )
    )
    builder.examples.append(
        Example(
            None,
            (
                Observation(
                    "grade_code_from_rubric",
                    '{"graded_criteria": [...], "overall_feedback": "...", '
                    '"final_score": 72}',
                ),
                FinalAnswer(
                    "Graded: final score 72.",
                    thought=Thought("The grade is in, so I finish."),
                ),
            ),
        )
    )
    builder.examples.append(
        Example(
            None,
            (
                grading_failed,
                ToolCallBatch(
                    Thought("Grading failed once, so I call it once more."), (grade,)
                ),
                grading_failed,
                FinalAnswer(
                    "No grade was produced: the grading tool failed twice.",
                    thought=Thought(
                        "Grading failed twice, so there is no grade to report."
                    ),
                ),
            ),
        )
    )

    manager_bus = watch_seat(AgentEventBus(), "manager")
    manager_bus.subscribe(ToolBatchScheduledEvent, show_schedule)
    manager_bus.subscribe(ToolCallPostEvent, clerk.file_result)
    return build_worker_manager(
        llm, committee, prompt_builder=builder, events=manager_bus, max_steps=10
    )


def manager_task(label: str, run_tests: bool) -> str:
    """The manager's task: the workflow, which names files and never holds code."""
    steps = [
        f"Delegate to static_analyzer and logic_reviewer for their reviews of "
        f"{CODE_FILE}. Both are read-only, so you may delegate to both in the "
        "same turn and they will run concurrently."
    ]
    if run_tests:
        steps.insert(0, f"Delegate to code_runner to run the tests in {TESTS_FILE}.")
    steps += [
        "Once every review is filed, call grade_code_from_rubric with exactly "
        f"this input: {json.dumps(GRADE_INPUT)}. If it reports that a file does "
        "not exist, delegate the review that files it, then call it again.",
        "STOP CONDITION: once grade_code_from_rubric returns a grade, do NOT "
        "delegate again; your next turn is the single final_answer action "
        "stating that grade's final_score. If grade_code_from_rubric fails for "
        "any other reason, call it once more; if it fails again, your "
        "final_answer says that no grade was produced and states no score.",
    ]
    return (
        f"Coordinate your committee to grade {label} for the calculator "
        "programming assignment. Workflow: "
        + " ".join(f"{i}. {step}" for i, step in enumerate(steps, start=1))
    )


async def main(
    submissions_dir: str,
    rubric_path: str,
    output_dir: str,
    tests_path: Optional[str] = None,
    run_tests: bool = True,
) -> None:
    """Grade every submission in submissions_dir and write one report each."""
    # The rubric, the tests and each submission are read whole. A file that
    # is missing, unreadable or not UTF-8 text is a typed error, said here.
    doc_proc = DocumentProcessor()
    try:
        rubric = await doc_proc.read_file_text(rubric_path)
        tests = (
            await doc_proc.read_file_text(tests_path)
            if run_tests and tests_path
            else None
        )
        submissions = await doc_proc.load_whole_documents(submissions_dir)
    except (OSError, ImportError, FairlibError) as exc:
        print(f"Could not read the input files: {type(exc).__name__}: {exc}")
        return
    if not rubric:
        print(f"The rubric {rubric_path} holds no text.")
        return
    if run_tests and not tests:
        print(f"The tests {tests_path} hold no text.")
        return
    if not submissions:
        print(f"No submissions found in {submissions_dir}.")
        return

    llm = ChatModel(
        HuggingFaceAdapter(
            MODEL_NAME,
            do_sample=False,
        ),
        options={"max_tokens": 2048},
    )

    # The committee grades anonymous labels and a case folder that holds the
    # code as solution.py, so a file name such as student1_excellent cannot
    # reach a reviewer and bias the grade. Each submission is labelled by
    # its position in the batch.
    labels = [f"Submission {i}" for i in range(1, len(submissions) + 1)]
    print("\nThe committee sees anonymous labels only:")
    for label, submission in zip(labels, submissions):
        print(f"  {label} = {submission.metadata['source']}")

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    summary: List[str] = []
    for label, submission in zip(labels, submissions):
        filename = Path(submission.metadata["source"]).name
        print(f"\n=== Grading {label} ({filename}, run tests: {run_tests}) ===")
        with tempfile.TemporaryDirectory(prefix="case_") as tmp:
            case = Path(tmp).resolve()
            write_case_folder(case, submission.page_content, rubric, tests)
            clerk = CaseClerk(case, REVIEW_FILES)
            manager = build_committee(llm, case, clerk, run_tests)
            try:
                answer = await manager.arun(manager_task(label, run_tests))
            except FairlibError as exc:
                answer = f"The manager stopped without an answer: {type(exc).__name__}: {exc}"
            print(f"[manager] final answer:\n{answer}")

        # The grade is the grading tool's typed result, kept by the clerk;
        # the manager's final answer is its own summary of it.
        report = output_path / f"{Path(filename).stem}_grade_report.txt"
        report.write_text(
            format_report(filename, clerk.grade, answer), encoding="utf-8"
        )
        summary.append(f"{label} ({filename}): {score_line(clerk.grade)}")

    print("\n=== Grades ===")
    for line in summary:
        print(f"  {line}")
    print(f"\nGrade reports written to {output_path.resolve()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=(
            "Multi-Agent AI Programming Autograder. With no input files it "
            "grades its built-in sample submissions."
        )
    )
    parser.add_argument(
        "--submissions",
        type=str,
        default=None,
        help="Directory with student code submissions (.txt). Needs --rubric.",
    )
    parser.add_argument(
        "--rubric",
        type=str,
        default=None,
        help="Path to the grading rubric .txt file.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=str(DEFAULT_OUTPUT),
        help="Directory to save grade reports (default: demos/autograders/outputs/coding_autograder).",
    )
    parser.add_argument(
        "--tests",
        type=str,
        default=None,
        help=(
            "Path to the pytest unit tests file (.txt), whose tests import from "
            "solution. Required with --submissions unless --no-run is given."
        ),
    )
    parser.add_argument(
        "--no-run",
        action="store_true",
        help="Disable code execution. The grader will only perform static analysis.",
    )
    args = parser.parse_args()

    run_tests_flag = not args.no_run
    own_files = (args.submissions, args.rubric, args.tests)

    if any(own_files):
        # Grading your own files: the submissions need their rubric, and
        # running them needs the tests they run against.
        if not args.submissions:
            parser.error(
                "--rubric and --tests grade your own files: give --submissions too"
            )
        if not args.rubric:
            parser.error("--submissions needs --rubric")
        if run_tests_flag and not args.tests:
            parser.error("--submissions needs --tests unless --no-run is given")
        if not Path(args.submissions).is_dir():
            parser.error(f"--submissions {args.submissions} is not a directory")
        for flag, path in (("--rubric", args.rubric), ("--tests", args.tests)):
            if path and not Path(path).is_file():
                parser.error(f"{flag} {path} is not a file")
        asyncio.run(
            main(args.submissions, args.rubric, args.output, args.tests, run_tests_flag)
        )
    else:
        with tempfile.TemporaryDirectory(prefix="coding_autograder_") as tmp:
            submissions_dir, rubric_file, tests_file = write_samples(Path(tmp))
            print(f"No input files given: using the built-in samples written to {tmp}")
            asyncio.run(
                main(
                    str(submissions_dir),
                    str(rubric_file),
                    args.output,
                    str(tests_file),
                    run_tests_flag,
                )
            )
