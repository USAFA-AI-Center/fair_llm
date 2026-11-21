# fairlib/modules/action/tools/code_execution_tool.py
"""
Code execution tool.

Runs a pytest test module of the tool's root in an isolated child, against
the code the root holds. The tool itself runs in the agent's process: it
reads every file of its root there and runs fairlib's driver,
code_drivers.run_tests, through the call's workspace, run_entry_point at
IsolationLevel.ISOLATED. The files reach the driver as its arguments, plain
data. The driver reads its level, writes the files as copies in
a run directory of its own, runs pytest in-process on the test module there
with OutcomeCounter, a plugin that counts the test outcomes, and returns the
exit code, the counts and the report, which become a CodeTestReport here.
"""

import importlib.util
from pathlib import Path
from typing import Annotated

from pydantic import AfterValidator, BaseModel, Field, model_validator
from pydantic_core import PydanticCustomError

from fairlib.core.errors import ConfigurationError, ResourceBoundExceededError
from fairlib.core.limits import bounded
from fairlib.core.optional_deps import missing_extra_error
from fairlib.core.sandbox import Bound, BoundedResult
from fairlib.core.types import ToolCallContext, ToolOutput
from fairlib.modules.action.tools._rooted import (
    RootedCodeTool,
    checked_relative_path,
    wall_stop_text,
)
from fairlib.modules.security.code_drivers import RAISED_TEXT_CHARS, tail

_TESTS_DRIVER = "fairlib.modules.security.code_drivers:run_tests"
"""The driver the isolated child runs: fairlib's own entry point.

run_tests takes the root's files, a mapping of each root-relative path to
the file's bytes as base64 text, and the test module's root-relative path.
It refuses unless its process is confined at the isolated level, then runs
pytest on the test module as python -m pytest <test_file> would from the
root, from a run directory of copies, and returns pytest's exit code, the
test counts and the tails of pytest's report and standard error, the run
directory rewritten out of them so a traceback names solution.py, as the
root has it. A set-up failure before any code of the root runs returns only
a setup_error. A MemoryError is not caught, and one pytest noted is raised
after its run, so the run's memory bound, not the tests, is what the
worker reports."""

_RESULT_KEYS = frozenset(
    {"exit_code", "report", "stderr", "collected", "passed", "failed", "skipped"}
)
_COUNT_KEYS = ("collected", "passed", "failed", "skipped")


class CodeExecutionInput(BaseModel):
    """The pytest test module to run, within the tool's root."""

    test_file: Annotated[str, AfterValidator(checked_relative_path)] = Field(
        description=(
            "Path of the pytest test module, relative to the tool's root "
            "directory. It runs from a copy of the root, as python -m pytest "
            "<test_file> would, so it imports the code under test by its "
            "module name: from solution import add for solution.py. Async "
            "tests are not supported."
        )
    )


class CodeTestReport(ToolOutput):
    """The outcome of one grading run: pytest's exit code, the test counts, its output.

    passed is true only when the driver ran to its end, pytest exited 0, at
    least one test was collected, every collected test passed, and none
    failed, errored, was skipped or was marked as an expected failure. A
    run the wall bound ended has timed_out true and exit_code -1, an empty
    stdout, and a stderr holding a note naming the bound after anything
    that reached the child's descriptors past pytest's capture; the report
    pytest was building is lost with the child. A run
    that produced no pytest exit code (a raise in the child, or a result
    the driver did not leave) has exit_code -1, passed false and timed_out
    false. The counts are zero for a run that produced none.
    """

    # The class name starts with Test; this keeps pytest from collecting it
    # in a module that imports it.
    __test__ = False

    exit_code: int
    passed: bool
    stdout: str
    stderr: str
    timed_out: bool
    tests_collected: int = Field(default=0, ge=0)
    tests_passed: int = Field(default=0, ge=0)
    tests_failed: int = Field(default=0, ge=0)
    tests_skipped: int = Field(default=0, ge=0)

    @model_validator(mode="after")
    def _holds_its_invariants(self) -> "CodeTestReport":
        if self.timed_out and (self.exit_code != -1 or self.passed):
            raise PydanticCustomError(
                "code_test_report_timed_out",
                "a timed-out report has exit_code -1 and is not passed",
            )
        if self.passed and not _all_passed(
            self.exit_code,
            self.tests_collected,
            self.tests_passed,
            self.tests_failed,
            self.tests_skipped,
        ):
            raise PydanticCustomError(
                "code_test_report_passed",
                "a passed report has exit_code 0 and every collected test passed",
            )
        return self

    def render(self) -> str:
        if self.timed_out:
            status = "timed out"
        else:
            status = (
                f"exit {self.exit_code}, {'passed' if self.passed else 'not passed'}"
            )
        counts = (
            f"Tests: {self.tests_collected} collected, {self.tests_passed} passed, "
            f"{self.tests_failed} failed, {self.tests_skipped} skipped"
        )
        return (
            f"Pytest Output ({status}):\n{counts}\nSTDOUT:\n{self.stdout}\n\n"
            f"STDERR:\n{self.stderr}"
        )


def _all_passed(
    exit_code: int, collected: int, passed: int, failed: int, skipped: int
) -> bool:
    """Whether the counts are a pass: exit 0 and every collected test passed."""
    return (
        exit_code == 0
        and collected > 0
        and passed == collected
        and failed == 0
        and skipped == 0
    )


def _not_graded(note: str, stderr: str = "") -> CodeTestReport:
    """A report for a run that produced no pytest exit code: never a pass."""
    text = note if not stderr else f"{note}\n{stderr}"
    return CodeTestReport(
        exit_code=-1, passed=False, stdout="", stderr=tail(text), timed_out=False
    )


def _count(value: object) -> int:
    """value when it is a non-negative int (never a bool), else -1."""
    if type(value) is int and value >= 0:
        return value
    return -1


def _grade(result: BoundedResult) -> CodeTestReport:
    """The report for a child run that ended on its own.

    A raise in the child is not a pass, and neither is a result of any
    shape but the driver's own: the code under test runs in the driver's
    interpreter and can change what the driver returns. A driver that
    reports it could not set the run up raises ConfigurationError; the code
    under test can forge that report like any other result.
    """
    value = result.value
    if (
        result.raised is None
        and type(value) is dict
        and frozenset(value) == {"setup_error"}
        and type(value["setup_error"]) is str
    ):
        raise ConfigurationError(
            "The grading driver reported that it could not set the run up in "
            "the isolated child: "
            f"{bounded(value['setup_error'], RAISED_TEXT_CHARS)}"
        )
    if result.raised is not None:
        return _not_graded(
            "The tests did not run to the end: "
            f"{bounded(result.raised.type_name, 200)}: "
            f"{bounded(result.raised.text, RAISED_TEXT_CHARS)}",
            result.stderr,
        )
    counts = (
        [_count(value[key]) for key in _COUNT_KEYS]
        if type(value) is dict and frozenset(value) == _RESULT_KEYS
        else [-1]
    )
    if (
        type(value) is not dict
        or frozenset(value) != _RESULT_KEYS
        or type(value["exit_code"]) is not int
        or type(value["report"]) is not str
        or type(value["stderr"]) is not str
        or min(counts) < 0
    ):
        return _not_graded(
            "The test run left no report of the expected shape, so it is not "
            "graded as passed.",
            result.stderr,
        )
    exit_code = value["exit_code"]
    collected, passed, failed, skipped = counts
    return CodeTestReport(
        exit_code=exit_code,
        passed=_all_passed(exit_code, collected, passed, failed, skipped),
        stdout=tail(value["report"]),
        stderr=tail(value["stderr"]),
        timed_out=False,
        tests_collected=collected,
        tests_passed=passed,
        tests_failed=failed,
        tests_skipped=skipped,
    )


class CodeExecutionTool(RootedCodeTool):
    """Runs a pytest test file of its root against the root's code in an isolated child.

    The tool is confined to one root directory, as the rooted file tools
    are: the test file is a path relative to it, and a path that leaves it,
    by a link included, is refused. The tool runs in the agent's process
    and reads every regular file of the root there, binary files included,
    except the __pycache__ directories, as RunPythonTool does: a link out
    of the root or to a directory, a broken link, a special file, an
    unreadable file and files past what one run may send are refused, typed
    and naming the path; nothing is skipped silently. The files reach the
    child through the call's workspace, which the executor builds from its
    security manager: the tool declares exec_isolation as
    IsolationLevel.ISOLATED, and context.workspace.run_entry_point runs
    fairlib's driver, code_drivers.run_tests, at that level on the manager's
    workspace, held to one BoundedRunEvent. The driver reads the level it
    runs at and refuses below it. It runs pytest on the test file as
    python -m pytest <test_file> would from the root, so the test imports
    the code under test by its own module name. The child is never granted
    the root, by design: pytest and the code under test work on copies in
    the child's own run directory, so the code cannot change the test file,
    the submission or anything else in the root. Where no manager is bound,
    or its workspace cannot reach that level, the workspace refuses the call
    with SandboxUnavailableError. The tool needs pytest in the agent's
    environment, and the child imports it from there. pytest comes with the
    code extra: pip install "fair-llm[code]".

    wall_seconds is required and greater than 0, a deliberate exception to
    fairlib's limits being off by default, for the code-running tools only:
    a run with no wall bound never returns from code that loops forever.
    The workspace clamps it to the manager's compute_bounds=, limits.compute
    and an entry named for the tool under bounded_tools= or
    limits.compute.tools.

    Exactly three outcomes are a grade: the driver's report, a raise in
    the child (not passed) and a run the wall bound ended (timed_out). The
    report passes only when pytest exited 0 and every collected test ran
    and passed: a skip, an expected failure, or a run that collected
    nothing is not a pass. Each test counts once however many subtests it
    runs, and a failing subtest fails its test. Every other failure of the
    run passes through as the workspace raised it and is never a grade:
    SandboxWorkerError when the child died outside the tests (os._exit in
    the submission included), SandboxUnavailableError,
    ResourceBoundExceededError for any bound but the wall, and
    ConfigurationError when the driver reports it could not set the run up
    (a report the code under test can forge like any other).

    A MemoryError raised in a test, during collection, in pytest itself, or
    while the driver sets the run up or builds its result ends the run
    rather than failing a test or reading as a set-up failure: under a
    memory bound it is ResourceBoundExceededError for the memory bound, and
    with no memory bound it is a raise in the child, a report that is not
    passed with exit_code -1 whose stderr names the MemoryError and, for one
    raised while pytest ran, carries the tail of pytest's report, where its
    summary is. The code under test can raise MemoryError itself, with the
    same outcome; neither is a pass.

    In the report and its stderr the files read by their paths relative to
    the root, as the model names them to its tools: the driver rewrites the
    absolute path of the child's own case directory out of pytest's output,
    a traceback's and a collection error's included, and nothing else.

    The grade is what the confined run reports, not a tamper-proof one:
    the code under test shares the interpreter with the driver and can
    change what the driver returns. pytest plugins are
    not auto-loaded, so pytest-asyncio and anyio are not loaded and an
    async test fails, an ini file of the root is not read, and anything
    that uses multiprocessing fails in the child.
    """

    name = "run_code_with_tests"
    description = (
        "Runs a pytest test file in an isolated sandbox, as python -m pytest "
        "<test_file> would from the tool's root directory. test_file is a path "
        "relative to the root; the tests import the code under test by its "
        "module name (from solution import add for solution.py) and can open "
        "the root's files by relative path. Returns pytest's exit code, "
        "whether the tests passed, the counts of collected, passed, failed and "
        "skipped tests, the test report, and whether the run timed out. Async "
        "tests are not supported, and a skipped test is not a pass. The run "
        "works on copies of the root's files, so it cannot change them; it has "
        "no network access and cannot use multiprocessing."
    )
    input_schema = CodeExecutionInput
    output_schema = CodeTestReport

    def __init__(self, root: "str | Path | None", wall_seconds: float) -> None:
        """Confine the tool to root and bound each run by wall_seconds.

        Raises:
            ConfigurationError: root is missing or not a directory, or
                wall_seconds is not a number greater than 0 and finite.
            MissingExtraError: pytest is not installed; it comes with the
                code extra.
        """
        if importlib.util.find_spec("pytest") is None:
            missing_extra_error(
                extra="code", purpose="CodeExecutionTool", package="pytest"
            )
        super().__init__(root, wall_seconds)

    async def acall(
        self, tool_input: CodeExecutionInput, context: ToolCallContext
    ) -> ToolOutput:
        """Run the test file in an isolated child on copies of the root.

        Raises:
            SandboxUnavailableError: The call's workspace holds no backend,
                as with no security manager bound, it cannot run a child at
                the isolated level, or its result reports a weaker level.
            ConfigurationError: The driver reported that it could not set
                the run up in the child.
            ToolInvocationError: The test file is missing, outside the
                root or not a regular file, or a file of the root cannot be
                sent.
            SandboxWorkerError: The child failed outside the tests.
            ResourceBoundExceededError: A bound other than the wall stopped
                the run; under a memory bound, that includes a MemoryError
                raised anywhere in the driver, a test or the collection
                included.
        """
        test_file, files = await self._case_files(tool_input.test_file)
        try:
            result = await context.workspace.run_entry_point(
                _TESTS_DRIVER,
                {"files": files, "test_file": test_file},
                limits=self._bounds,
            )
        except ResourceBoundExceededError as exc:
            if exc.bound is not Bound.WALL:
                raise
            return CodeTestReport(
                exit_code=-1,
                passed=False,
                stdout="",
                stderr=wall_stop_text(exc),
                timed_out=True,
            )
        return _grade(result)
