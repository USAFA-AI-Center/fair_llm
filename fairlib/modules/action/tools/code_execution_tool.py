# <NOT_REVIEWED>
# fairlib.modules.action/tools/code_execution_tool.py
"""
Code execution tool.

Runs a pytest test module of the tool's root in an isolated child, against
the code the root holds. The tool itself runs in the agent's process: it
reads every file of its root there and hands the work to the security
manager's asandbox_code_execution, which runs fairlib's fixed pytest driver
(_DRIVER below) at IsolationLevel.ISOLATED. The files reach the driver as
bindings, plain data, never spliced into the driver's source. The driver
writes them as copies in a run directory of its own, runs pytest in-process
on the test module there with a small plugin that counts the test outcomes,
and leaves the exit code, the counts and the report in its result global,
which becomes a CodeTestReport here.
"""

import importlib.util
from typing import Annotated

from pydantic import AfterValidator, BaseModel, Field, model_validator
from pydantic_core import PydanticCustomError

from fairlib.core.errors import ConfigurationError, ResourceBoundExceededError
from fairlib.core.interfaces.tools import ToolOutput
from fairlib.core.limits import bounded
from fairlib.core.sandbox import Bound, BoundedResult
from fairlib.modules.action.tools._rooted import (
    COPY_SOURCE,
    RELATIVE_SOURCE,
    TAIL_SOURCE,
    TRUNCATED,
    RootedCodeTool,
    checked_relative_path,
    tail,
    wall_stop_text,
)

_RAISED_TEXT_CHARS = 4000
"""The most characters of an exception raised in the child a report shows."""

_MEMORY_ERROR_LEAD = "pytest's run raised MemoryError; pytest's report:\n"

_MEMORY_REPORT_CHARS = _RAISED_TEXT_CHARS - len(_MEMORY_ERROR_LEAD) - len(TRUNCATED)
"""The most characters of pytest's report the driver's MemoryError carries:
its tail, where pytest puts its summary, sized so the whole message fits
_RAISED_TEXT_CHARS and the report shows it uncut."""

_COUNTER_SOURCE = """
import base64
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
    + TAIL_SOURCE
    + COPY_SOURCE
    + RELATIVE_SOURCE
    + f"""

_fairlib_setup_error = None
try:
    _fairlib_run_dir = os.path.join(os.getcwd(), "run")
    _fairlib_case_dir = os.path.join(_fairlib_run_dir, "case")
    os.mkdir(_fairlib_run_dir)
    os.mkdir(_fairlib_case_dir)
    _fairlib_copy(files, _fairlib_case_dir)
    _fairlib_ini = os.path.join(_fairlib_run_dir, "pytest.ini")
    with open(_fairlib_ini, "w", encoding="utf-8") as _fairlib_handle:
        _fairlib_handle.write("")
    os.chdir(_fairlib_case_dir)
    os.environ["PYTEST_DISABLE_PLUGIN_AUTOLOAD"] = "1"
    sys.path.insert(0, _fairlib_case_dir)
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
                _fairlib_case_dir,
                "--confcutdir",
                _fairlib_case_dir,
                os.path.join(_fairlib_case_dir, *test_file.split("/")),
            ],
            plugins=[_fairlib_counter],
        )
    if _fairlib_counter.memory_error:
        raise MemoryError(
            {_MEMORY_ERROR_LEAD!r}
            + _fairlib_tail(
                _fairlib_relative(_fairlib_out.getvalue(), _fairlib_case_dir),
                {_MEMORY_REPORT_CHARS},
            )
        )
    result = {{
        "exit_code": int(_fairlib_code),
        "report": _fairlib_tail(
            _fairlib_relative(_fairlib_out.getvalue(), _fairlib_case_dir)
        ),
        "stderr": _fairlib_tail(
            _fairlib_relative(_fairlib_err.getvalue(), _fairlib_case_dir)
        ),
        **_fairlib_counter.counts(),
    }}
"""
)
"""The fixed driver the isolated child runs: fairlib's own source text.

It reads the root's files from its files global, a mapping of each
root-relative path to the file's bytes as base64 text, and the test
module's root-relative path from its test_file global. It first sets the
run up: it writes the files as copies into a case directory under a run
subdirectory of the child's working directory (so nothing is left at the
top level, where files come back as artifacts), keeping their relative
paths, writes an empty pytest.ini beside the case directory, makes the
case directory the working directory and the first entry of sys.path, and
imports pytest. A failure there, before any code of the root runs, leaves
only a setup_error in its result; a MemoryError there is not caught. Then
it runs pytest.main in-process on the test module, named by its path in
the case directory so no file name reads as an option, as python -m
pytest <test_file> would from the root, with the cache plugin off, plugin
autoloading off, the ini file pinned to its own empty one, and the rootdir
and the conftest cutoff pinned to the case directory, so no ini file of
the root or above it can redirect the run. The counting plugin of
_COUNTER_SOURCE, passed to pytest.main, counts the collected test items
and how many of them passed, failed or were skipped, each item once.
pytest's output is captured in-process, the absolute path of the case
directory in it rewritten as RELATIVE_SOURCE does (a traceback or a
collection error names solution.py, as the root has it), and its tail
kept. When a test, the
collection or pytest itself raised MemoryError, the driver raises
MemoryError after pytest.main returns instead of leaving a result, its
message carrying the tail of pytest's report that fits _RAISED_TEXT_CHARS;
a MemoryError while it sets up or builds the result propagates as it is. No
step of the driver catches a MemoryError, so the run's memory bound, not
the tests or the set-up, is what the worker reports."""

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

    A raise in the child is not a pass, and neither is a result global of
    any shape but the driver's own: the code under test runs in the
    driver's interpreter and can overwrite it. A driver that reports it
    could not set the run up raises ConfigurationError; the code under test
    can forge that report like any other result.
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
    child through the security manager bound for the dispatch (the executor
    binds its own): asandbox_code_execution runs fairlib's fixed pytest
    driver at IsolationLevel.ISOLATED, which runs on Linux x86_64 with
    Landlock ABI 4 or later and seccomp. The driver runs pytest on the test
    file as python -m pytest <test_file> would from the root, so the test
    imports the code under test by its own module name. The child is never
    granted the root, by design: pytest and the code under test work on
    copies in the child's own run directory, so the code cannot change the
    test file, the submission or anything else in the root. Where no
    manager is bound, or it cannot reach that level, the call raises
    SandboxUnavailableError. pytest must be installed in the agent's
    environment; the child imports it from there.

    wall_seconds is required and greater than 0, a deliberate exception to
    fairlib's limits being off by default, for the code-running tools only:
    a run with no wall bound never returns from code that loops forever.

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
    the code under test shares the driver's interpreter. pytest plugins are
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

    async def acall(self, tool_input: CodeExecutionInput) -> ToolOutput:
        """Run the test file in an isolated child on copies of the root.

        Raises:
            SandboxUnavailableError: No security manager is bound, or it
                cannot run a child at the isolated level on this host.
            ConfigurationError: pytest is not installed, or the driver
                reported that it could not set the run up in the child.
            ToolInvocationError: The test file is missing, outside the
                root or not a regular file, or a file of the root cannot be
                sent.
            SandboxWorkerError: The child failed outside the tests.
            ResourceBoundExceededError: A bound other than the wall stopped
                the run; under a memory bound, that includes a MemoryError
                raised anywhere in the driver, a test or the collection
                included.
        """
        manager = self._bound_manager()
        if importlib.util.find_spec("pytest") is None:
            raise ConfigurationError(
                f"{self.name} runs the tests with pytest, which is not installed "
                "in this environment: pip install pytest."
            )
        test_file, files = await self._case_files(tool_input.test_file)
        try:
            result = await manager.asandbox_code_execution(
                _DRIVER,
                bindings={"files": files, "test_file": test_file},
                bounds=self._bounds,
            )
        except ResourceBoundExceededError as exc:
            if exc.bound is not Bound.WALL:
                raise
            return CodeTestReport(
                exit_code=-1,
                passed=False,
                stdout=exc.stdout or "",
                stderr=wall_stop_text(exc),
                timed_out=True,
            )
        return _grade(result)
