# <NOT_REVIEWED>
# fairlib.modules.action/tools/code_execution_tool.py
"""
Code execution tool.

Runs student code against a pytest test module in an isolated child. The
tool itself runs in the agent's process and hands the work to the security
manager's asandbox_code_execution, which runs fairlib's fixed pytest driver
(_DRIVER below) at IsolationLevel.ISOLATED. The student code and the test
code reach the driver as bindings, plain data, and are never spliced into
the driver's source. The driver writes them as files in a run directory of
its own, runs pytest in-process there with a small plugin that counts the
test outcomes, and leaves the exit code, the counts and the report in its
result global, which becomes a CodeTestReport here.
"""

import importlib.util

from pydantic import BaseModel, Field, model_validator
from pydantic_core import PydanticCustomError

from fairlib.core.errors import (
    ConfigurationError,
    ResourceBoundExceededError,
    SandboxUnavailableError,
)
from fairlib.core.interfaces.tools import AbstractTool, SideEffect, ToolOutput
from fairlib.core.limits import bounded
from fairlib.core.sandbox import Bound, BoundedResult, ComputeBounds, IsolationLevel
from fairlib.core.security_context import current_security_manager

_REPORT_CAP_CHARS = 64 * 1024
"""The most characters of each captured stream a report keeps, the driver's
cap and this module's alike: the tail is kept, where pytest puts its summary."""

_TRUNCATED = "[... earlier output truncated ...]\n"

_RAISED_TEXT_CHARS = 4000
"""The most characters of an exception raised in the child a report shows."""

_MEMORY_ERROR_LEAD = "pytest's run raised MemoryError; pytest's report:\n"

_MEMORY_REPORT_CHARS = _RAISED_TEXT_CHARS - len(_MEMORY_ERROR_LEAD) - len(_TRUNCATED)
"""The most characters of pytest's report the driver's MemoryError carries:
its tail, where pytest puts its summary, sized so the whole message fits
_RAISED_TEXT_CHARS and the report shows it uncut."""

_COUNTER_SOURCE = """
import contextlib
import io
import os
import sys


class _FairlibCounter:
    def __init__(self):
        self.collected = 0
        self.collection_failures = 0
        self.called = set()
        self.failed_ids = set()
        self.skipped_ids = set()
        self.memory_error = False

    def _note(self, call):
        if call.excinfo is not None and call.excinfo.errisinstance(MemoryError):
            self.memory_error = True

    def pytest_runtest_makereport(self, item, call):
        self._note(call)

    def pytest_exception_interact(self, node, call, report):
        self._note(call)

    def pytest_internalerror(self, excrepr, excinfo):
        if excinfo.errisinstance(MemoryError):
            self.memory_error = True

    def pytest_collection_finish(self, session):
        self.collected = len(session.items)

    def pytest_collectreport(self, report):
        if report.failed:
            self.collection_failures += 1

    def pytest_runtest_logreport(self, report):
        if hasattr(report, "wasxfail"):
            self.skipped_ids.add(report.nodeid)
        elif report.failed:
            self.failed_ids.add(report.nodeid)
        elif report.skipped:
            self.skipped_ids.add(report.nodeid)
        elif report.when == "call" and report.passed:
            self.called.add(report.nodeid)

    def counts(self):
        skipped = self.skipped_ids - self.failed_ids
        passed = self.called - self.failed_ids - skipped
        return {
            "collected": self.collected,
            "passed": len(passed),
            "failed": len(self.failed_ids) + self.collection_failures,
            "skipped": len(skipped),
        }
"""
"""The driver's counting plugin: fairlib's own source text, the head of _DRIVER.

It counts each collected test item once, by its node id, however many
reports the item makes (pytest reports each subtest as a call report of
its item). An item passes only when it has a passing call report and no
failed or skipped report in any phase; an item with a failed report is
failed (a failing subtest fails its item), and one with a skipped report or
an expected failure, and none failed, is skipped. A collection error counts
as one failure. It also notes a MemoryError raised in any test phase,
during collection, or in pytest itself, which pytest would otherwise report
as a failure or an internal error."""

_DRIVER = (
    _COUNTER_SOURCE
    + f"""

def _fairlib_tail(text, cap={_REPORT_CAP_CHARS}):
    if len(text) <= cap:
        return text
    return {_TRUNCATED!r} + text[-cap:]


_fairlib_setup_error = None
try:
    _fairlib_run_dir = os.path.join(os.getcwd(), "run")
    os.mkdir(_fairlib_run_dir)
    os.chdir(_fairlib_run_dir)
    for _fairlib_name, _fairlib_text in (
        ("student_code.py", student_code),
        ("test_submission.py", test_code),
        (
            "temp_student_code.py",
            "import sys\\n\\nimport student_code\\n\\nsys.modules[__name__] = student_code\\n",
        ),
        ("pytest.ini", ""),
    ):
        with open(
            os.path.join(_fairlib_run_dir, _fairlib_name), "w", encoding="utf-8"
        ) as _fairlib_handle:
            _fairlib_handle.write(_fairlib_text)
    _fairlib_ini = os.path.join(_fairlib_run_dir, "pytest.ini")
    os.environ["PYTEST_DISABLE_PLUGIN_AUTOLOAD"] = "1"
    sys.path.insert(0, _fairlib_run_dir)
    import pytest
except MemoryError:
    raise
except BaseException as _fairlib_exc:
    _fairlib_setup_error = type(_fairlib_exc).__name__ + ": " + str(_fairlib_exc)

if _fairlib_setup_error is not None:
    result = {{"setup_error": _fairlib_tail(_fairlib_setup_error)}}
else:
    _fairlib_counter = _FairlibCounter()
    _fairlib_out = io.StringIO()
    _fairlib_err = io.StringIO()
    with contextlib.redirect_stdout(_fairlib_out), contextlib.redirect_stderr(
        _fairlib_err
    ):
        _fairlib_code = pytest.main(
            [
                "-q",
                "-p",
                "no:cacheprovider",
                "-c",
                _fairlib_ini,
                "--rootdir",
                _fairlib_run_dir,
                "--confcutdir",
                _fairlib_run_dir,
                "test_submission.py",
            ],
            plugins=[_fairlib_counter],
        )
    if _fairlib_counter.memory_error:
        raise MemoryError(
            {_MEMORY_ERROR_LEAD!r}
            + _fairlib_tail(_fairlib_out.getvalue(), {_MEMORY_REPORT_CHARS})
        )
    result = {{
        "exit_code": int(_fairlib_code),
        "report": _fairlib_tail(_fairlib_out.getvalue()),
        "stderr": _fairlib_tail(_fairlib_err.getvalue()),
        **_fairlib_counter.counts(),
    }}
"""
)
"""The fixed driver the isolated child runs: fairlib's own source text.

It reads the submission and the tests from its student_code and test_code
globals and first sets the run up: it writes them with the
temp_student_code alias module and an empty pytest.ini into a run
subdirectory of the child's working directory (so nothing is left at the
top level, where files come back as artifacts) and imports pytest. A
failure there, before any student code runs, leaves only a setup_error in
its result; a MemoryError there is not caught. Then it runs pytest.main
in-process with the cache plugin off, plugin autoloading off, and the ini
file, the rootdir and the conftest cutoff pinned to that directory, so no
pytest.ini above it can redirect the run. The counting plugin of
_COUNTER_SOURCE, passed to pytest.main, counts the collected test items
and how many of them passed, failed or were skipped, each item once.
pytest's output is captured in-process and its tail kept. When a test, the
collection or pytest itself raised MemoryError, the driver raises
MemoryError after pytest.main returns instead of leaving a result, its
message carrying the tail of pytest's report that fits _RAISED_TEXT_CHARS;
a MemoryError while it sets up or builds the result propagates as it is. No
step of the driver catches a MemoryError, so the run's memory bound, not
the student's tests or the set-up, is what the worker reports."""

_RESULT_KEYS = frozenset(
    {"exit_code", "report", "stderr", "collected", "passed", "failed", "skipped"}
)
_COUNT_KEYS = ("collected", "passed", "failed", "skipped")


class CodeExecutionInput(BaseModel):
    """The student code and the test code to run it against."""

    student_code: str = Field(description="The student's Python source under test.")
    test_code: str = Field(
        description=(
            "The pytest test module to run against the student code. It "
            "imports the code under test from the module student_code. Async "
            "tests are not supported."
        )
    )


class CodeTestReport(ToolOutput):
    """The outcome of one grading run: pytest's exit code, the test counts, its output.

    passed is true only when the driver ran to its end, pytest exited 0, at
    least one test was collected, every collected test passed, and none
    failed, errored, was skipped or was marked as an expected failure. A
    run the wall bound ended has timed_out true and exit_code -1. A run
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


def _tail(text: str) -> str:
    """text with only its last _REPORT_CAP_CHARS characters, marked when cut."""
    if len(text) <= _REPORT_CAP_CHARS:
        return text
    return _TRUNCATED + text[-_REPORT_CAP_CHARS:]


def _not_graded(note: str, stderr: str = "") -> CodeTestReport:
    """A report for a run that produced no pytest exit code: never a pass."""
    text = note if not stderr else f"{note}\n{stderr}"
    return CodeTestReport(
        exit_code=-1, passed=False, stdout="", stderr=_tail(text), timed_out=False
    )


def _count(value: object) -> int:
    """value when it is a non-negative int (never a bool), else -1."""
    if type(value) is int and value >= 0:
        return value
    return -1


def _grade(result: BoundedResult) -> CodeTestReport:
    """The report for a child run that ended on its own.

    A raise in the child is not a pass, and neither is a result global of
    any shape but the driver's own: the student code runs in the driver's
    interpreter and can overwrite it. A driver that reports it could not
    set the run up raises ConfigurationError; student code can forge that
    report like any other result.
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
            f"{bounded(value['setup_error'], _RAISED_TEXT_CHARS)}"
        )
    if result.raised is not None:
        return _not_graded(
            "The tests did not run to the end: "
            f"{bounded(result.raised.type_name, 200)}: "
            f"{bounded(result.raised.text, _RAISED_TEXT_CHARS)}",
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
        stdout=_tail(value["report"]),
        stderr=_tail(value["stderr"]),
        timed_out=False,
        tests_collected=collected,
        tests_passed=passed,
        tests_failed=failed,
        tests_skipped=skipped,
    )


class CodeExecutionTool(AbstractTool):
    """Runs student code against pytest tests in an isolated child and reports the grade.

    The tool runs in the agent's process and reaches the child through the
    security manager bound for the dispatch (the executor binds its own):
    asandbox_code_execution runs fairlib's fixed pytest driver at
    IsolationLevel.ISOLATED, which runs on Linux x86_64 with Landlock ABI 4
    or later and seccomp. Where no manager is bound, or it cannot reach
    that level, the call raises SandboxUnavailableError. pytest must be
    installed in the agent's environment; the child imports it from there.

    Exactly three outcomes are a grade: the driver's report, a raise in
    the child (not passed) and a run the wall bound ended (timed_out). The
    report passes only when pytest exited 0 and every collected test ran
    and passed: a skip, an expected failure, or a run that collected
    nothing is not a pass. Each test counts once however many subtests it
    runs, and a failing subtest fails its test. Every other failure of the
    run passes through as the manager raised it and is never a grade:
    SandboxWorkerError when the child died outside the tests (os._exit in
    the submission included), SandboxUnavailableError,
    ResourceBoundExceededError for any bound but the wall, and
    ConfigurationError when the driver reports it could not set the run up
    (a report the student code can forge like any other).

    A MemoryError raised in a test, during collection, in pytest itself, or
    while the driver sets the run up or builds its result ends the run
    rather than failing a test or reading as a set-up failure: under a
    memory bound it is ResourceBoundExceededError for the memory bound, and
    with no memory bound it is a raise in the child, a report that is not
    passed with exit_code -1 whose stderr names the MemoryError and, for one
    raised while pytest ran, carries the tail of pytest's report, where its
    summary is. Student code can raise MemoryError itself, with the same
    outcome; neither is a pass.

    The grade is what the confined run reports, not a tamper-proof one:
    the student code shares the driver's interpreter. pytest plugins are
    not auto-loaded, so pytest-asyncio and anyio are not loaded and an
    async test fails, and anything that uses multiprocessing fails in the
    child.
    """

    name = "run_code_with_tests"
    description = (
        "Runs a student's Python code against pytest unit tests in an isolated "
        "sandbox and returns pytest's exit code, whether the tests passed, the "
        "counts of collected, passed, failed and skipped tests, the test "
        "report, and whether the run timed out. The tests import the code "
        "under test from the module student_code; async tests are not "
        "supported, and a skipped test is not a pass. The code runs with no "
        "network access, writes only its own working directory, reads only "
        "that directory, the interpreter and its libraries, and cannot use "
        "multiprocessing."
    )
    input_schema = CodeExecutionInput
    output_schema = CodeTestReport
    # Runs a child that writes files, so it mutates local state.
    side_effect = SideEffect.MUTATING
    required_capability = "code_execution"

    def __init__(self, wall_seconds: float = 0) -> None:
        """Build the tool with the wall-clock bound each grading run takes.

        Args:
            wall_seconds: The wall-clock seconds each run may take, the
                child's start-up included; 0 leaves it to limits.compute
                (whose 0 is unlimited, so a hung run then never returns).
                The value is clamped to limits.compute, never widened past
                it.

        Raises:
            ConfigurationError: wall_seconds is negative, not finite, or
                not a number.
        """
        # ComputeBounds validates the value; a bool, a negative value,
        # NaN and an infinity are refused there, typed.
        self._bounds = ComputeBounds(wall_seconds=wall_seconds)

    @property
    def wall_seconds(self) -> float:
        """The wall-clock seconds each run may take; 0 leaves it to limits.compute."""
        return self._bounds.wall_seconds

    async def acall(self, tool_input: CodeExecutionInput) -> ToolOutput:
        """Run the tests against the student code in an isolated child.

        Raises:
            SandboxUnavailableError: No security manager is bound, or it
                cannot run a child at the isolated level on this host.
            ConfigurationError: pytest is not installed, or the driver
                reported that it could not set the run up in the child.
            SandboxWorkerError: The child failed outside the tests.
            ResourceBoundExceededError: A bound other than the wall stopped
                the run; under a memory bound, that includes a MemoryError
                raised anywhere in the driver, a test or the collection
                included.
        """
        manager = current_security_manager()
        if manager is None:
            raise SandboxUnavailableError(
                f"{self.name} runs the tests in an isolated child through the "
                "security manager the executor binds, and none is bound. Build "
                "the agent's executor with one: ToolExecutor(registry, "
                "BasicSecurityManager.from_settings(settings)).",
                required=IsolationLevel.ISOLATED,
                available=(),
            )
        if importlib.util.find_spec("pytest") is None:
            raise ConfigurationError(
                f"{self.name} runs the tests with pytest, which is not installed "
                "in this environment: pip install pytest."
            )
        try:
            result = await manager.asandbox_code_execution(
                _DRIVER,
                bindings={
                    "student_code": tool_input.student_code,
                    "test_code": tool_input.test_code,
                },
                bounds=self._bounds if self._bounds.wall_seconds else None,
            )
        except ResourceBoundExceededError as exc:
            if exc.bound is not Bound.WALL:
                raise
            # The output the run wrote before the bound comes back with the
            # report, already bounded by the error that carries it.
            partial_stderr = exc.stderr or ""
            return CodeTestReport(
                exit_code=-1,
                passed=False,
                stdout=exc.stdout or "",
                stderr=(
                    (partial_stderr + "\n" if partial_stderr else "")
                    + f"The run was stopped at the wall-clock bound of {exc.limit} "
                    "seconds; the code may contain an infinite loop."
                ),
                timed_out=True,
            )
        return _grade(result)
