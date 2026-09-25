# fairlib.modules.action/tools/code_execution_tool.py
"""
Code execution tool.

Runs student code against a pytest test module in an isolated child. The
tool itself runs in the agent's process and hands the work to the security
manager's asandbox_code_execution, which runs fairlib's fixed pytest driver
(_DRIVER below) at IsolationLevel.ISOLATED. The student code and the test
code reach the driver as bindings, plain data, and are never spliced into
the driver's source. The driver writes them as files in a run directory of
its own, runs pytest in-process there and leaves the exit code and the
report in its result global, which becomes a CodeTestReport here.
"""

import importlib.util
from typing import Optional

from pydantic import BaseModel, Field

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

_DRIVER = f"""
import contextlib
import io
import os
import sys

_fairlib_run_dir = os.path.join(os.getcwd(), "run")
os.mkdir(_fairlib_run_dir)
os.chdir(_fairlib_run_dir)


def _fairlib_write(name, text):
    with open(os.path.join(_fairlib_run_dir, name), "w", encoding="utf-8") as handle:
        handle.write(text)


def _fairlib_tail(text):
    if len(text) <= {_REPORT_CAP_CHARS}:
        return text
    return {_TRUNCATED!r} + text[-{_REPORT_CAP_CHARS}:]


_fairlib_write("student_code.py", student_code)
_fairlib_write("test_submission.py", test_code)
_fairlib_write(
    "temp_student_code.py",
    "import sys\\n\\nimport student_code\\n\\nsys.modules[__name__] = student_code\\n",
)
_fairlib_ini = os.path.join(_fairlib_run_dir, "pytest.ini")
_fairlib_write("pytest.ini", "")
os.environ["PYTEST_DISABLE_PLUGIN_AUTOLOAD"] = "1"
sys.path.insert(0, _fairlib_run_dir)

import pytest

_fairlib_out = io.StringIO()
_fairlib_err = io.StringIO()
with contextlib.redirect_stdout(_fairlib_out), contextlib.redirect_stderr(_fairlib_err):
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
        ]
    )
result = {{
    "exit_code": int(_fairlib_code),
    "report": _fairlib_tail(_fairlib_out.getvalue()),
    "stderr": _fairlib_tail(_fairlib_err.getvalue()),
}}
"""
"""The fixed driver the isolated child runs: fairlib's own source text.

It reads the submission and the tests from its student_code and test_code
globals, writes them with the temp_student_code alias module and an empty
pytest.ini into a run subdirectory of the child's working directory (so
nothing is left at the top level, where files come back as artifacts),
and runs pytest.main in-process there with the cache plugin off, plugin
autoloading off, and the ini file, the rootdir and the conftest cutoff
pinned to that directory, so no pytest.ini above it can redirect the run.
pytest's output is captured in-process and its tail kept."""

_RESULT_KEYS = frozenset({"exit_code", "report", "stderr"})


class CodeExecutionInput(BaseModel):
    """The student code and the test code to run it against."""

    student_code: str = Field(description="The student's Python source under test.")
    test_code: str = Field(
        description="The pytest test module to run against the student code."
    )


class CodeTestReport(ToolOutput):
    """The outcome of one grading run: pytest's exit code, its output, and the flags.

    passed is true only when the driver ran to its end and pytest exited 0.
    A run the wall bound ended has timed_out true and exit_code -1, and so
    does every run that produced no pytest exit code (exit_code -1, passed
    false): a raise in the child, or a result the driver did not leave.
    """

    # The class name starts with Test; this keeps pytest from collecting it
    # in a module that imports it.
    __test__ = False

    exit_code: int
    passed: bool
    stdout: str
    stderr: str
    timed_out: bool

    def render(self) -> str:
        if self.timed_out:
            status = "timed out"
        else:
            status = (
                f"exit {self.exit_code}, {'passed' if self.passed else 'not passed'}"
            )
        return f"Pytest Output ({status}):\nSTDOUT:\n{self.stdout}\n\nSTDERR:\n{self.stderr}"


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


def _grade(result: BoundedResult) -> CodeTestReport:
    """The report for a child run that ended on its own.

    A raise in the child is not a pass, and neither is a result global of
    any shape but the driver's own: the student code runs in the driver's
    interpreter and can overwrite it.
    """
    if result.raised is not None:
        return _not_graded(
            "The tests did not run to the end: "
            f"{bounded(result.raised.type_name, 200)}: "
            f"{bounded(result.raised.text, _RAISED_TEXT_CHARS)}",
            result.stderr,
        )
    value = result.value
    if (
        type(value) is not dict
        or frozenset(value) != _RESULT_KEYS
        or type(value["exit_code"]) is not int
        or type(value["report"]) is not str
        or type(value["stderr"]) is not str
    ):
        return _not_graded(
            "The test run left no report of the expected shape, so it is not "
            "graded as passed.",
            result.stderr,
        )
    exit_code = value["exit_code"]
    return CodeTestReport(
        exit_code=exit_code,
        passed=exit_code == 0,
        stdout=_tail(value["report"]),
        stderr=_tail(value["stderr"]),
        timed_out=False,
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
    the child (not passed) and a run the wall bound ended (timed_out).
    Every other failure of the run passes through as the manager raised it
    and is never a grade: SandboxWorkerError when the child died outside
    the tests (os._exit in the submission included), SandboxUnavailableError,
    and ResourceBoundExceededError for any bound but the wall.

    The grade is what the confined run reports, not a tamper-proof one:
    the student code shares the driver's interpreter. pytest plugins are
    not auto-loaded, so async tests need no plugin or fail, and anything
    that uses multiprocessing fails in the child.
    """

    name = "run_code_with_tests"
    description = (
        "Runs a student's Python code against pytest unit tests in an isolated "
        "sandbox and returns pytest's exit code, whether the tests passed, the "
        "test report, and whether the run timed out. The code runs with no "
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
        """
        Args:
            wall_seconds: The wall-clock seconds each run may take, the
                child's start-up included; 0 leaves it to limits.compute
                (whose 0 is unlimited, so a hung run then never returns).
                A per-call value is clamped to limits.compute, never
                widened past it.

        Raises:
            ConfigurationError: wall_seconds is negative, not finite, or
                not a number.
        """
        # ComputeBounds validates the value; a bool, a negative value,
        # NaN and an infinity are refused there, typed.
        bounds = ComputeBounds(wall_seconds=wall_seconds)
        self.wall_seconds: float = bounds.wall_seconds
        self._bounds: Optional[ComputeBounds] = bounds if bounds.wall_seconds else None

    async def acall(self, tool_input: CodeExecutionInput) -> ToolOutput:
        """Run the tests against the student code in an isolated child.

        Raises:
            SandboxUnavailableError: No security manager is bound, or it
                cannot run a child at the isolated level on this host.
            ConfigurationError: pytest is not installed.
            SandboxWorkerError: The child failed outside the tests.
            ResourceBoundExceededError: A bound other than the wall stopped
                the run.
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
                bounds=self._bounds,
            )
        except ResourceBoundExceededError as exc:
            if exc.bound is not Bound.WALL:
                raise
            return CodeTestReport(
                exit_code=-1,
                passed=False,
                stdout="",
                stderr=(
                    f"The run was stopped at the wall-clock bound of {exc.limit} "
                    "seconds; the code may contain an infinite loop."
                ),
                timed_out=True,
            )
        return _grade(result)
