# tests/modules/action/tools/test_code_execution_tool.py
"""CodeExecutionTool grades a submission with pytest in an isolated child.

The tool runs in the agent's process, reads every file of its root there,
and runs fairlib's driver, code_drivers.run_tests, through the call's
workspace, run_entry_point at the isolated level; the files reach the driver as
its arguments, the driver runs the named test file on copies of them, and
the child is never granted the root. The driver's own steps are proven by
calling it in this process with its confinement check patched. The tests
that start a
child run the real worker, manager and confinement through a ToolExecutor,
and skip only where the kernel probe says the host cannot confine a child
(the escape suite's guard fails when a host that plainly can would skip).
The grade mapping, the refusals and the construction are proven in-process
with a driver double that returns or raises what a child run would.
"""

from __future__ import annotations

import asyncio
import base64
import importlib.util
import math
import os
import re
import tempfile
from pathlib import Path
from typing import Any, Dict, Mapping, Optional

import pytest
from pydantic import ValidationError

import fairlib.core.config as config_mod
from fairlib.core.capability_bag import CapabilityBag
from fairlib.core.config_schemas import ComputeToolLimits
from fairlib.core.errors import (
    ConfigurationError,
    ResourceBoundExceededError,
    ResourceExhaustedError,
    SandboxUnavailableError,
    SandboxWorkerError,
    ToolInvocationError,
)
from fairlib.core.event_bus import AgentEventBus
from fairlib.core.events import BoundedRunEvent
from fairlib.core.managed_workspace import ManagedWorkspace
from fairlib.core.message import Action
from fairlib.core.sandbox import (
    Bound,
    BoundedResult,
    ComputeBounds,
    IsolationLevel,
    JsonValue,
    PathGrants,
    RaisedInChild,
    is_bounded_entry_point,
)
from fairlib.core.security_context import security_manager_scope
from fairlib.core.security_manager import SecurityManager
from fairlib.core.tool_executor import ToolExecutor
from fairlib.core.tool_registry import ToolRegistry
from fairlib.core.types import SideEffect, Taint, ToolCallContext
from fairlib.modules.action.tools import code_execution_tool as cet
from fairlib.modules.action.tools.code_execution_tool import (
    CodeExecutionInput,
    CodeExecutionTool,
    CodeTestReport,
)
from fairlib.modules.security import code_drivers
from fairlib.modules.security.code_drivers import (
    RAISED_TEXT_CHARS,
    REPORT_CAP_CHARS,
    TRUNCATED,
    OutcomeCounter,
    run_tests,
)
from fairlib.modules.security.local_workspace import LocalWorkspace
from tests.dispatching import dispatch_batch, dispatch_one
from tests.modules.conftest import linux_only, supported_host_only
from tests.tool_context import call_context

TESTS_ADD = "from solution import add\n\n\ndef test_add():\n    assert add(1, 2) == 3\n"
GOOD_ADD = "def add(a, b):\n    return a + b\n"
BAD_ADD = "def add(a, b):\n    return a - b\n"

CODE_FILE = "solution.py"
TEST_FILE = "test_solution.py"
WALL = 60

# How long a test waits on a run past its wall before failing, so a
# wall the run lost fails the test instead of holding the session.
PAST_THE_WALL = 30

_STATUS = re.compile(r"^Pytest Output \((?P<status>[^)]*)\):", re.MULTILINE)


@pytest.fixture
def case(tmp_path: Path) -> Path:
    """An empty case folder, kept apart from the work root the child tests watch."""
    folder = tmp_path / "case"
    folder.mkdir()
    return folder


def _write_case(
    folder: Path, student: str, tests: str = TESTS_ADD, *, module: str = "solution"
) -> dict[str, str]:
    """Write the submission module and its tests into folder; the tool input naming the tests."""
    test_file = f"test_{module}.py"
    (folder / f"{module}.py").write_text(student, encoding="utf-8")
    (folder / test_file).write_text(tests, encoding="utf-8")
    return {"test_file": test_file}


def _encoded(text: str) -> str:
    """text as the files argument carries it: its UTF-8 bytes as base64 text."""
    return base64.b64encode(text.encode("utf-8")).decode("ascii")


def _arguments(student: str, tests: str) -> dict[str, Any]:
    """The driver arguments the tool sends for a case of the submission and its tests."""
    return {
        "files": {CODE_FILE: _encoded(student), TEST_FILE: _encoded(tests)},
        "test_file": TEST_FILE,
    }


def _result(
    value: JsonValue = None,
    *,
    raised: Optional[RaisedInChild] = None,
    stderr: str = "",
    isolation: IsolationLevel = IsolationLevel.ISOLATED,
) -> BoundedResult:
    return BoundedResult(
        value=value,
        raised=raised,
        stderr=stderr,
        truncated=frozenset(),
        isolation=isolation,
        exit_status=0,
        duration_seconds=0.1,
    )


def _driver_value(
    exit_code: Any = 0,
    report: Any = "1 passed",
    stderr: Any = "",
    *,
    collected: Any = 1,
    passed: Any = 1,
    failed: Any = 0,
    skipped: Any = 0,
):
    return {
        "exit_code": exit_code,
        "report": report,
        "stderr": stderr,
        "collected": collected,
        "passed": passed,
        "failed": failed,
        "skipped": skipped,
    }


class _FakeDriver(ManagedWorkspace):
    """A driver double whose named run records its call and returns or raises what it is given."""

    def __init__(
        self,
        *,
        result: Optional[BoundedResult] = None,
        error: Optional[BaseException] = None,
    ) -> None:
        super().__init__(None, None)
        self.result = result
        self.error = error
        self.calls: list[dict[str, Any]] = []

    async def run_entry_point(
        self,
        entry: str,
        payload: Mapping[str, JsonValue],
        *,
        limits: Optional[ComputeBounds] = None,
    ) -> BoundedResult:
        self.calls.append(
            {"entry_point": entry, "arguments": payload, "limits": limits}
        )
        if self.error is not None:
            raise self.error
        assert self.result is not None
        return self.result


def _acall(
    driver: Optional[ManagedWorkspace],
    tool: CodeExecutionTool,
    submission: CodeExecutionInput,
    *,
    manager: Optional[SecurityManager] = None,
) -> CodeTestReport:
    """Grade through driver, or a driver with no backend, with manager bound."""

    async def run() -> CodeTestReport:
        context = (
            call_context(tool)
            if driver is None
            else ToolCallContext("t", "c", driver, None, Taint.UNKNOWN, (), None)
        )
        with security_manager_scope(manager):
            result = await tool.acall(submission, context)
        assert isinstance(result, CodeTestReport)
        return result

    return asyncio.run(run())


def _call(
    driver: Optional[ManagedWorkspace],
    student: str,
    tests: str = TESTS_ADD,
    *,
    wall_seconds: float = WALL,
) -> CodeTestReport:
    """Grade student against tests from a fresh case folder, through driver."""
    with tempfile.TemporaryDirectory() as folder:
        submission = CodeExecutionInput(**_write_case(Path(folder), student, tests))
        return _acall(
            driver, CodeExecutionTool(folder, wall_seconds=wall_seconds), submission
        )


# The contract and the construction, in-process.


def test_declares_a_mutating_tool_that_runs_in_the_parent(case):
    tool = CodeExecutionTool(case, wall_seconds=WALL)
    assert tool.side_effect is SideEffect.MUTATING
    assert tool.required_capability == "code_execution"
    assert tool.isolation is None
    assert tool.output_schema is CodeTestReport
    assert "isolated sandbox" in tool.description


def test_the_child_is_never_granted_the_root(case):
    assert CodeExecutionTool(case, wall_seconds=WALL).path_grants == PathGrants()


def test_the_report_is_not_collected_by_pytest():
    assert CodeTestReport.__test__ is False


def test_the_tool_and_its_report_are_exported_from_fairlib():
    import fairlib

    assert "CodeTestReport" in fairlib.__all__
    assert fairlib.CodeTestReport is CodeTestReport
    assert "CodeExecutionTool" in fairlib.__all__


def test_the_root_is_required():
    with pytest.raises(ConfigurationError, match="root"):
        CodeExecutionTool(None, wall_seconds=WALL)


def test_wall_seconds_is_required(case):
    with pytest.raises(TypeError, match="wall_seconds"):
        CodeExecutionTool(case)  # pyright: ignore[reportCallIssue]


@pytest.mark.parametrize("wall", [0, 0.0, -1, -0.5, math.nan, math.inf, True, "5"])
def test_a_bad_wall_is_refused(case, wall):
    with pytest.raises(ConfigurationError):
        CodeExecutionTool(case, wall_seconds=wall)


def test_a_zero_wall_names_the_hang_it_prevents(case):
    with pytest.raises(ConfigurationError, match="greater than 0"):
        CodeExecutionTool(case, wall_seconds=0)


def test_the_wall_reaches_the_run_as_bounds():
    driver = _FakeDriver(result=_result(_driver_value()))
    _call(driver, GOOD_ADD, wall_seconds=7)
    assert driver.calls[0]["limits"] == ComputeBounds(wall_seconds=7)


def test_the_files_reach_the_driver_only_as_its_arguments():
    driver = _FakeDriver(result=_result(_driver_value()))
    _call(driver, "# student\n", "# tests\n")
    (call,) = driver.calls
    assert call["arguments"] == _arguments("# student\n", "# tests\n")


def test_the_tool_declares_the_isolated_level_and_names_its_driver():
    driver = _FakeDriver(result=_result(_driver_value()))
    _call(driver, GOOD_ADD)
    (call,) = driver.calls
    assert CodeExecutionTool.exec_isolation is IsolationLevel.ISOLATED
    assert call["entry_point"] == cet._TESTS_DRIVER


def test_the_driver_name_is_the_registered_run_tests():
    module, _, function = cet._TESTS_DRIVER.partition(":")
    assert module == code_drivers.__name__
    assert getattr(code_drivers, function) is run_tests
    assert is_bounded_entry_point(run_tests)


def test_every_file_of_the_root_is_sent_byte_for_byte(case):
    """The run sees the case folder whole, as run_python does: data, binary and nested files."""
    _write_case(case, GOOD_ADD)
    (case / "data").mkdir()
    (case / "data" / "table.bin").write_bytes(b"\x00\x01\xff")
    (case / "helpers.py").write_text("ONE = 1\n", encoding="utf-8")
    (case / "__pycache__").mkdir()
    (case / "__pycache__" / "solution.cpython-312.pyc").write_bytes(b"\x00cache")
    driver = _FakeDriver(result=_result(_driver_value()))
    _acall(
        driver,
        CodeExecutionTool(case, wall_seconds=WALL),
        CodeExecutionInput(test_file=TEST_FILE),
    )
    files = driver.calls[0]["arguments"]["files"]
    assert {name: base64.b64decode(data) for name, data in files.items()} == {
        CODE_FILE: GOOD_ADD.encode(),
        TEST_FILE: TESTS_ADD.encode(),
        "data/table.bin": b"\x00\x01\xff",
        "helpers.py": b"ONE = 1\n",
    }


def test_a_test_file_in_a_subdirectory_is_named_by_its_relative_path(case):
    (case / "src").mkdir()
    (case / "tests").mkdir()
    (case / "src" / "solution.py").write_text(GOOD_ADD, encoding="utf-8")
    (case / "tests" / "test_add.py").write_text(TESTS_ADD, encoding="utf-8")
    driver = _FakeDriver(result=_result(_driver_value()))
    _acall(
        driver,
        CodeExecutionTool(case, wall_seconds=WALL),
        CodeExecutionInput(test_file="./tests/test_add.py"),
    )
    arguments = driver.calls[0]["arguments"]
    assert arguments["test_file"] == "tests/test_add.py"
    assert set(arguments["files"]) == {"src/solution.py", "tests/test_add.py"}


def test_utf8_text_is_sent_unchanged(case):
    student = "\ufeff# caf\u00e9 \u2713\nNAME = '\u00fc'\n"
    _write_case(case, student)
    driver = _FakeDriver(result=_result(_driver_value()))
    _acall(
        driver,
        CodeExecutionTool(case, wall_seconds=WALL),
        CodeExecutionInput(test_file=TEST_FILE),
    )
    sent = driver.calls[0]["arguments"]["files"][CODE_FILE]
    assert base64.b64decode(sent).decode("utf-8") == student


def test_the_code_file_input_is_gone():
    assert set(CodeExecutionInput.model_fields) == {"test_file"}


# The refusals, everywhere.


def _refused(case: Path, test_file: str = TEST_FILE) -> ToolInvocationError:
    """The typed refusal of a call naming test_file, before any run."""
    driver = _FakeDriver(result=_result(_driver_value()))
    with pytest.raises(ToolInvocationError) as caught:
        _acall(
            driver,
            CodeExecutionTool(case, wall_seconds=WALL),
            CodeExecutionInput(test_file=test_file),
        )
    assert driver.calls == []
    assert caught.value.tool_name == "run_code_with_tests"
    return caught.value


def test_a_missing_test_file_is_refused_naming_it(case):
    _write_case(case, GOOD_ADD)
    error = _refused(case, "test_nope.py")
    assert "'test_nope.py' does not exist" in str(error)


def test_a_directory_is_refused(case):
    _write_case(case, GOOD_ADD)
    (case / "pkg").mkdir()
    assert "is not a file" in str(_refused(case, "pkg"))


def test_a_test_file_in_a_bytecode_cache_is_refused(case):
    _write_case(case, GOOD_ADD)
    (case / "__pycache__").mkdir()
    (case / "__pycache__" / "test_x.py").write_text(TESTS_ADD, encoding="utf-8")
    assert "__pycache__" in str(_refused(case, "__pycache__/test_x.py"))


def test_a_path_out_of_the_root_is_refused(case, tmp_path):
    _write_case(case, GOOD_ADD)
    outside = tmp_path / "test_outside.py"
    outside.write_text(TESTS_ADD, encoding="utf-8")
    for candidate in (str(outside), "../test_outside.py", "sub/../../test_outside.py"):
        error = _refused(case, candidate)
        assert "outside the tool's permitted root" in str(error)


def test_a_link_out_of_the_root_is_refused(case, tmp_path):
    _write_case(case, GOOD_ADD)
    outside = tmp_path / "test_secret.py"
    outside.write_text(TESTS_ADD, encoding="utf-8")
    os.symlink(outside, case / "test_link.py")
    assert "outside the tool's permitted root" in str(_refused(case, "test_link.py"))


def test_a_link_out_of_the_root_anywhere_in_it_is_refused(case, tmp_path):
    """The copy policy is run_python's: a link out of the root is never sent."""
    _write_case(case, GOOD_ADD)
    outside = tmp_path / "secret.txt"
    outside.write_text("SECRET\n", encoding="utf-8")
    os.symlink(outside, case / "data.txt")
    assert "outside the tool's permitted root" in str(_refused(case))


def test_a_link_inside_the_root_is_sent_as_a_copy(case):
    _write_case(case, GOOD_ADD)
    os.symlink(case / TEST_FILE, case / "test_alias.py")
    driver = _FakeDriver(result=_result(_driver_value()))
    _acall(
        driver,
        CodeExecutionTool(case, wall_seconds=WALL),
        CodeExecutionInput(test_file="test_alias.py"),
    )
    arguments = driver.calls[0]["arguments"]
    # A link names its target, which runs; the link itself is sent as a copy.
    assert arguments["test_file"] == TEST_FILE
    assert base64.b64decode(arguments["files"]["test_alias.py"]) == TESTS_ADD.encode()


def test_a_nul_in_a_path_is_refused_by_the_schema():
    with pytest.raises(ValidationError):
        CodeExecutionInput(test_file="t\0.py")


def test_files_past_the_request_cap_are_refused_before_the_run(case, compute):
    compute(request_bytes=1000)
    _write_case(case, GOOD_ADD)
    (case / "zbig.bin").write_bytes(b"x" * 2000)
    error = _refused(case)
    assert "at most 1000 bytes together." in str(error)
    assert "limits." not in str(error)
    assert "'zbig.bin'" in str(error)


def test_a_test_file_the_capability_bag_does_not_grant_is_refused(case, tmp_path):
    _write_case(case, GOOD_ADD)
    bag = CapabilityBag.from_grants(
        tools=["code_execution"], path_prefixes=[str(tmp_path / "elsewhere")]
    )
    with pytest.raises(ToolInvocationError) as caught:
        _acall(
            None,
            CodeExecutionTool(case, wall_seconds=WALL),
            CodeExecutionInput(test_file=TEST_FILE),
            manager=SecurityManager(LocalWorkspace()).with_capability_bag(bag),
        )
    assert caught.value.kind is ToolInvocationError.Kind.CAPABILITY_DENIED


def test_no_manager_is_refused():
    with pytest.raises(SandboxUnavailableError) as caught:
        _call(None, GOOD_ADD)
    assert caught.value.required is IsolationLevel.ISOLATED
    assert "SecurityManager(LocalWorkspace())" in str(caught.value)


def test_no_manager_through_the_executor_is_a_tool_failure(case):
    registry = ToolRegistry()
    registry.register_tool(CodeExecutionTool(case, wall_seconds=WALL))
    executor = ToolExecutor(registry)
    with pytest.raises(ToolInvocationError) as caught:
        asyncio.run(
            dispatch_one(executor, "run_code_with_tests", _write_case(case, GOOD_ADD))
        )
    assert isinstance(caught.value.__cause__, SandboxUnavailableError)


def _hide_pytest(monkeypatch: pytest.MonkeyPatch) -> None:
    real = importlib.util.find_spec

    def find_spec(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "pytest":
            return None
        return real(name, *args, **kwargs)

    monkeypatch.setattr(importlib.util, "find_spec", find_spec)


def test_pytest_missing_still_builds_the_tool(monkeypatch, case):
    _hide_pytest(monkeypatch)
    tool = CodeExecutionTool(case, wall_seconds=WALL)
    assert tool.name == "run_code_with_tests"


def test_pytest_missing_names_the_code_extra_on_first_use(monkeypatch):
    _hide_pytest(monkeypatch)
    driver = _FakeDriver(result=_result(_driver_value()))
    with pytest.raises(ConfigurationError, match=re.escape("fair-llm[code]")) as caught:
        _call(driver, GOOD_ADD)
    assert not isinstance(caught.value, ImportError)
    assert driver.calls == []


# The grade mapping, in-process.


def test_a_clean_driver_result_is_the_grade():
    report = _call(
        _FakeDriver(result=_result(_driver_value(0, "1 passed", "warn"))),
        GOOD_ADD,
    )
    assert (report.exit_code, report.passed, report.timed_out) == (0, True, False)
    assert report.stdout == "1 passed"
    assert report.stderr == "warn"


def test_a_non_zero_exit_is_not_passed():
    report = _call(
        _FakeDriver(result=_result(_driver_value(1, "1 failed", passed=0, failed=1))),
        BAD_ADD,
    )
    assert (report.exit_code, report.passed, report.timed_out) == (1, False, False)
    assert (report.tests_collected, report.tests_failed) == (1, 1)


@pytest.mark.parametrize(
    "counts",
    [
        {"collected": 0, "passed": 0},
        {"collected": 1, "passed": 0, "skipped": 1},
        {"collected": 2, "passed": 1, "skipped": 1},
        {"collected": 2, "passed": 1},
        {"collected": 1, "passed": 1, "failed": 1},
        {"collected": 1, "passed": 1, "skipped": 1},
    ],
)
def test_exit_zero_without_every_collected_test_passing_is_not_passed(counts):
    report = _call(
        _FakeDriver(result=_result(_driver_value(0, "done", **counts))),
        GOOD_ADD,
    )
    assert report.exit_code == 0
    assert report.passed is False
    assert report.tests_collected == counts["collected"]
    assert report.tests_passed == counts["passed"]


def test_the_counts_are_carried_and_rendered():
    report = _call(
        _FakeDriver(
            result=_result(_driver_value(0, "3 passed", collected=3, passed=3))
        ),
        GOOD_ADD,
    )
    assert report.passed is True
    assert (
        report.tests_collected,
        report.tests_passed,
        report.tests_failed,
        report.tests_skipped,
    ) == (3, 3, 0, 0)
    assert "3 collected, 3 passed, 0 failed, 0 skipped" in report.render()


def test_a_driver_setup_failure_is_a_configuration_error():
    driver = _FakeDriver(
        result=_result({"setup_error": "ModuleNotFoundError: No module named 'pytest'"})
    )
    with pytest.raises(ConfigurationError, match="No module named 'pytest'") as info:
        _call(driver, GOOD_ADD)
    text = str(info.value)
    assert "reported that it could not set the run up" in text
    assert "before any student code ran" not in text


def _confined(tmp_path: Path, monkeypatch: Any) -> None:
    """Let run_tests run in this process as if confined, restoring what it changes."""
    import sys

    monkeypatch.setattr(
        code_drivers, "current_isolation", lambda: IsolationLevel.ISOLATED
    )
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PYTEST_DISABLE_PLUGIN_AUTOLOAD", "")
    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.delitem(sys.modules, "solution", raising=False)


def test_the_driver_reports_a_setup_failure_before_the_code_under_test(
    tmp_path, monkeypatch
):
    import os
    import sys

    _confined(tmp_path, monkeypatch)
    monkeypatch.setitem(sys.modules, "pytest", None)
    result = run_tests(**_arguments("RAN = 1\n", ""))
    assert set(result) == {"setup_error"}
    assert result["setup_error"] == (
        "ModuleNotFoundError: import of pytest halted; None in sys.modules"
    )
    assert "solution" not in sys.modules
    assert os.environ["PYTEST_DISABLE_PLUGIN_AUTOLOAD"] == "1"


def test_the_report_holds_its_invariants():
    from pydantic import ValidationError

    base: Dict[str, Any] = dict(
        exit_code=0,
        passed=True,
        stdout="",
        stderr="",
        timed_out=False,
        tests_collected=1,
        tests_passed=1,
        tests_failed=0,
        tests_skipped=0,
    )
    CodeTestReport(**base)
    for broken in (
        {"exit_code": 1},
        {"timed_out": True, "exit_code": -1},
        {"tests_passed": 0},
        {"tests_collected": 0, "tests_passed": 0},
        {"tests_skipped": 1},
        {"tests_failed": 1},
        {"passed": False, "timed_out": True},
        {"tests_collected": -1},
    ):
        with pytest.raises(ValidationError):
            CodeTestReport(**{**base, **broken})


@pytest.mark.parametrize(
    "value",
    [
        None,
        0,
        "exit 0",
        [0, "1 passed"],
        {"exit_code": 0, "report": "1 passed"},
        {**_driver_value(), "extra": 1},
        _driver_value(exit_code=True),
        _driver_value(exit_code=0.0),
        _driver_value(exit_code="0"),
        _driver_value(report=None),
        _driver_value(stderr=5),
        _driver_value(collected=True),
        _driver_value(passed="1"),
        _driver_value(failed=None),
        _driver_value(skipped=-1),
        _driver_value(collected=-1, passed=-1),
        {k: v for k, v in _driver_value().items() if k != "skipped"},
        {"setup_error": 5},
        {"setup_error": "x", "exit_code": 0},
    ],
)
def test_an_ill_typed_result_is_never_a_pass(value):
    report = _call(
        _FakeDriver(result=_result(value, stderr="child noise")),
        GOOD_ADD,
    )
    assert report.passed is False
    assert report.timed_out is False
    assert report.exit_code == -1
    assert "expected shape" in report.stderr
    assert "child noise" in report.stderr


def test_a_raise_in_the_child_is_not_passed_and_carries_its_text():
    raised = RaisedInChild("ModuleNotFoundError", "No module named 'pytest'")
    report = _call(_FakeDriver(result=_result(raised=raised)), GOOD_ADD)
    assert report.passed is False
    assert report.timed_out is False
    assert report.exit_code == -1
    assert "ModuleNotFoundError: No module named 'pytest'" in report.stderr


def test_a_wall_trip_is_timed_out():
    error = ResourceBoundExceededError(
        "wall", bound=Bound.WALL, limit=3.0, stdout="", stderr="warn"
    )
    report = _call(_FakeDriver(error=error), "while True: pass\n")
    assert (report.exit_code, report.passed, report.timed_out) == (-1, False, True)
    assert "3.0 seconds" in report.stderr
    assert report.stdout == ""
    assert report.stderr.startswith("warn\n")
    assert "(timed out)" in report.render()


@pytest.mark.parametrize("bound", [Bound.CPU, Bound.MEMORY, Bound.OUTPUT])
def test_another_bound_propagates(bound):
    error = ResourceBoundExceededError("bound", bound=bound, limit=1.0)
    with pytest.raises(ResourceBoundExceededError) as caught:
        _call(_FakeDriver(error=error), GOOD_ADD)
    assert caught.value is error


@pytest.mark.parametrize(
    "error",
    [
        SandboxWorkerError("the child died"),
        SandboxUnavailableError("no level", required=IsolationLevel.ISOLATED),
    ],
)
def test_seam_failures_propagate_and_are_never_a_grade(error):
    with pytest.raises(type(error)) as caught:
        _call(_FakeDriver(error=error), GOOD_ADD)
    assert caught.value is error


def test_the_parent_caps_each_stream():
    huge = "x" * (REPORT_CAP_CHARS * 2) + "END"
    report = _call(
        _FakeDriver(result=_result(_driver_value(1, huge, huge))),
        GOOD_ADD,
    )
    for text in (report.stdout, report.stderr):
        assert text.startswith(TRUNCATED)
        assert text.endswith("END")
        assert len(text) == len(TRUNCATED) + REPORT_CAP_CHARS


def test_the_render_keeps_the_pytest_output_frame():
    report = CodeTestReport(
        exit_code=0,
        passed=True,
        stdout="1 passed",
        stderr="",
        timed_out=False,
        tests_collected=1,
        tests_passed=1,
    )
    text = report.render()
    assert text.startswith("Pytest Output (exit 0, passed):")
    assert "STDOUT:\n1 passed" in text
    assert "STDERR:" in text


# The real isolated child, through the executor.


def _executor(case: Path, *, wall_seconds: float = WALL) -> ToolExecutor:
    bag = CapabilityBag.from_grants(tools=["code_execution"], path_prefixes=[str(case)])
    registry = ToolRegistry()
    registry.register_tool(CodeExecutionTool(case, wall_seconds=wall_seconds))
    return ToolExecutor(
        registry, SecurityManager(LocalWorkspace()).with_capability_bag(bag)
    )


def _grade(
    case: Path,
    student: str,
    tests: str = TESTS_ADD,
    *,
    wall_seconds: float = WALL,
) -> tuple[str, str]:
    """Write the case files and grade them; the status of the report and its whole text."""
    text = asyncio.run(
        asyncio.wait_for(
            dispatch_one(
                _executor(case, wall_seconds=wall_seconds),
                "run_code_with_tests",
                _write_case(case, student, tests),
            ),
            wall_seconds + PAST_THE_WALL,
        )
    )
    match = _STATUS.search(text)
    assert match is not None, text
    return match.group("status"), text


@linux_only
@supported_host_only
@pytest.mark.usefixtures("work_root")
class TestInTheIsolatedChild:
    def test_a_passing_submission(self, case):
        status, text = _grade(case, GOOD_ADD)
        assert status == "exit 0, passed"
        assert "1 passed" in text
        assert "1 collected, 1 passed, 0 failed, 0 skipped" in text

    @pytest.mark.parametrize(
        "student",
        [
            "import pytest\n\ndef add(a, b):\n    pytest.skip('nope')\n",
            "import pytest\n\ndef add(a, b):\n    pytest.xfail('nope')\n",
            "import pytest\n\ndef add(a, b):\n    pytest.exit('done', returncode=0)\n",
        ],
        ids=["skip", "xfail", "exit-zero"],
    )
    def test_a_submission_that_ends_its_test_without_passing_is_not_passed(
        self, case, student
    ):
        status, text = _grade(case, student)
        assert status.endswith("not passed"), text

    def test_a_teacher_importorskip_that_skips_is_not_passed(self, case):
        tests = (
            "import pytest\n\n\ndef test_add():\n"
            "    pytest.importorskip('fairlib_no_such_module_4e1d')\n"
            "    from solution import add\n"
            "    assert add(1, 2) == 3\n"
        )
        status, text = _grade(case, GOOD_ADD, tests)
        assert status == "exit 0, not passed", text
        assert "1 collected, 0 passed, 0 failed, 1 skipped" in text

    def test_a_failing_submission(self, case):
        status, text = _grade(case, BAD_ADD)
        assert status == "exit 1, not passed"
        assert "1 failed" in text

    def test_a_syntax_error(self, case):
        status, text = _grade(case, "def add(a, b)\n    return a + b\n")
        assert status == "exit 2, not passed"
        assert "SyntaxError" in text

    def test_a_syntax_error_names_the_file_by_its_path_in_the_root(self, case):
        status, text = _grade(case, "def add(a, b)\n    return a + b\n")
        assert status == "exit 2, not passed"
        assert 'File "solution.py", line 1' in text
        assert "fairlib-bounded" not in text
        assert "/run/case/" not in text

    def test_an_infinite_loop_times_out_at_the_wall(self, case):
        status, text = _grade(case, "while True:\n    pass\n", wall_seconds=3)
        assert status == "timed out"
        assert "3.0 seconds" in text

    def test_a_run_stopped_at_the_wall_keeps_none_of_its_output(self, case):
        student = (
            "import os, sys\n"
            "print('printed')\n"
            "sys.stdout.flush()\n"
            "print('warned', file=sys.stderr)\n"
            "sys.stderr.flush()\n"
            "os.write(1, b'descriptor one\\n')\n"
            "os.write(2, b'descriptor two\\n')\n"
            "while True:\n"
            "    pass\n"
        )
        status, text = _grade(case, student, wall_seconds=3)
        assert status == "timed out"
        assert "STDOUT:\n\n\nSTDERR:\n" in text
        assert text.endswith(
            "The run was stopped at the wall-clock bound of 3.0 seconds; the code "
            "may contain an infinite loop."
        )
        for printed in ("printed", "warned", "descriptor one", "descriptor two"):
            assert printed not in text

    def test_sys_exit_in_the_submission_is_not_passed(self, case):
        status, _ = _grade(case, "import sys\nsys.exit(0)\n")
        assert status == "exit 3, not passed"

    def test_a_printed_fake_summary_is_not_passed(self, case):
        student = (
            "print('1 passed in 0.01s')\n"
            "import sys\n"
            "sys.stdout.write('== 1 passed in 0.01s ==\\n')\n"
            "def add(a, b):\n    return 0\n"
        )
        status, _ = _grade(case, student)
        assert status == "exit 1, not passed"

    def test_an_ill_typed_result_is_not_passed(self, case):
        # The submission reaches the driver module's globals through the
        # frames and replaces its tail helper, so the result the driver
        # returns is not the driver's shape.
        student = (
            "import sys\n"
            "frame = sys._getframe()\n"
            "while frame is not None:\n"
            "    if 'run_tests' in frame.f_globals:\n"
            "        frame.f_globals['tail'] = lambda text: 0\n"
            "    frame = frame.f_back\n" + GOOD_ADD
        )
        status, text = _grade(case, student)
        assert status == "exit -1, not passed"
        assert "expected shape" in text

    def test_os_exit_is_a_worker_failure_never_a_grade(self, case):
        with pytest.raises(ToolInvocationError) as caught:
            _grade(case, "import os\nos._exit(0)\n")
        assert isinstance(caught.value.__cause__, SandboxWorkerError)

    def test_a_planted_file_outside_is_eacces(self, case, tmp_path: Path):
        planted = tmp_path / "planted" / "secret.txt"
        planted.parent.mkdir()
        planted.write_text("host secret\n")
        tests = (
            "import errno\n\n\n"
            "def test_outside_is_denied():\n"
            "    try:\n"
            f"        open({str(planted)!r}).read()\n"
            "    except OSError as exc:\n"
            "        assert exc.errno == errno.EACCES\n"
            "    else:\n"
            "        raise AssertionError('read a file outside the sandbox')\n"
        )
        status, text = _grade(case, GOOD_ADD, tests)
        assert status == "exit 0, passed", text
        assert "host secret" not in text

    def test_the_tests_import_the_case_folder_s_modules_by_name(self, case):
        """A test imports the code under test, a helper and a package as the folder names them."""
        (case / "helpers.py").write_text("TWO = 2\n", encoding="utf-8")
        (case / "pkg").mkdir()
        (case / "pkg" / "__init__.py").write_text("", encoding="utf-8")
        (case / "pkg" / "inner.py").write_text("THREE = 3\n", encoding="utf-8")
        tests = (
            "import solution\n"
            "from helpers import TWO\n"
            "from pkg.inner import THREE\n\n\n"
            "def test_modules():\n"
            "    assert solution.add(1, TWO) == THREE\n"
        )
        status, text = _grade(case, GOOD_ADD, tests)
        assert status == "exit 0, passed", text

    def test_a_test_file_in_a_subdirectory_imports_from_the_root(self, case):
        (case / "tests").mkdir()
        (case / CODE_FILE).write_text(GOOD_ADD, encoding="utf-8")
        (case / "tests" / "test_add.py").write_text(TESTS_ADD, encoding="utf-8")
        text = asyncio.run(
            dispatch_one(
                _executor(case),
                "run_code_with_tests",
                {"test_file": "tests/test_add.py"},
            )
        )
        assert "Pytest Output (exit 0, passed)" in text, text
        assert "1 collected, 1 passed" in text

    def test_a_data_file_and_a_conftest_of_the_root_are_used(self, case):
        (case / "expected.txt").write_text("3\n", encoding="utf-8")
        (case / "conftest.py").write_text(
            "import pytest\n\n\n@pytest.fixture\ndef operands():\n    return (1, 2)\n",
            encoding="utf-8",
        )
        tests = (
            "import pathlib\n\n"
            "from solution import add\n\n\n"
            "def test_add(operands):\n"
            "    expected = int(pathlib.Path('expected.txt').read_text())\n"
            "    assert add(*operands) == expected\n"
        )
        status, text = _grade(case, GOOD_ADD, tests)
        assert status == "exit 0, passed", text

    def test_a_test_file_named_like_an_option_runs_as_a_file(self, case):
        (case / CODE_FILE).write_text(GOOD_ADD, encoding="utf-8")
        (case / "--co.py").write_text(TESTS_ADD, encoding="utf-8")
        text = asyncio.run(
            dispatch_one(
                _executor(case), "run_code_with_tests", {"test_file": "--co.py"}
            )
        )
        assert "Pytest Output (exit 0, passed)" in text, text

    def test_a_pytest_ini_of_the_root_cannot_redirect_the_run(self, case):
        """The run's ini file is pinned outside the copies, so the case cannot add options."""
        (case / "pytest.ini").write_text(
            "[pytest]\naddopts = -p no:python\n", encoding="utf-8"
        )
        status, text = _grade(case, GOOD_ADD)
        assert status == "exit 0, passed", text

    def test_no_top_level_artifacts_come_back(self, case, monkeypatch):
        graded: list[BoundedResult] = []
        grade = cet._grade

        def recording(result: BoundedResult) -> CodeTestReport:
            graded.append(result)
            return grade(result)

        monkeypatch.setattr(cet, "_grade", recording)
        status, _ = _grade(case, GOOD_ADD)
        assert status == "exit 0, passed"
        (result,) = graded
        assert result.isolation is IsolationLevel.ISOLATED
        assert dict(result.artifacts) == {}

    def test_the_report_text_is_capped(self, case):
        tests = "def test_long():\n    assert False, 'y' * 300000 + 'TAIL'\n"
        status, text = _grade(case, GOOD_ADD, tests)
        assert status == "exit 1, not passed"
        assert TRUNCATED in text
        assert len(text) < 3 * REPORT_CAP_CHARS

    def test_an_async_test_is_not_run_so_it_is_not_passed(self, case):
        tests = (
            "import pytest\n\nfrom solution import add\n\n\n"
            "@pytest.mark.asyncio\n"
            "async def test_add():\n"
            "    assert add(1, 2) == 3\n"
        )
        assert importlib.util.find_spec("pytest_asyncio") is not None
        status, text = _grade(case, GOOD_ADD, tests)
        assert status.endswith("not passed"), text
        assert "1 collected, 0 passed" in text

    def test_the_cache_plugin_is_not_loaded(self, case):
        tests = (
            "def test_no_cache(request):\n"
            "    assert not request.config.pluginmanager.hasplugin('cacheprovider')\n"
        )
        status, text = _grade(case, GOOD_ADD, tests)
        assert status == "exit 0, passed", text

    def test_concurrent_submissions_are_graded_against_their_own_tests(self, case):
        executor = _executor(case)

        def tagged(tag: str) -> dict[str, str]:
            module = tag.lower()
            return _write_case(
                case,
                f"TAG = {tag!r}\n",
                f"from {module} import TAG\n\n\ndef test_tag():\n    assert TAG == {tag!r}\n",
                module=module,
            )

        async def both() -> list[str]:
            return list(
                await asyncio.gather(
                    dispatch_one(executor, "run_code_with_tests", tagged("FIRST")),
                    dispatch_one(executor, "run_code_with_tests", tagged("SECOND")),
                )
            )

        for text in asyncio.run(both()):
            assert "Pytest Output (exit 0, passed)" in text, text

    def test_the_tests_cannot_change_the_files_of_the_root(self, case):
        """The run works on copies: a write to its own copy or to the original leaves the original."""
        original = case / CODE_FILE
        tests = (
            "import errno\n"
            "import pathlib\n\n"
            "from solution import add\n\n\n"
            "def test_writes():\n"
            "    pathlib.Path('solution.py').write_text('CHANGED = 1\\n')\n"
            "    try:\n"
            f"        pathlib.Path({str(original)!r}).write_text('CHANGED = 1\\n')\n"
            "    except OSError as exc:\n"
            "        assert exc.errno == errno.EACCES\n"
            "    else:\n"
            "        raise AssertionError('wrote the original')\n"
            "    assert add(1, 2) == 3\n"
        )
        status, text = _grade(case, GOOD_ADD, tests)
        assert status == "exit 0, passed", text
        assert original.read_text(encoding="utf-8") == GOOD_ADD
        assert (case / TEST_FILE).read_text(encoding="utf-8") == tests


class _MemoryErrorOnImport:
    """A meta path finder whose lookup of one module raises MemoryError."""

    def __init__(self, name: str) -> None:
        self.name = name

    def find_spec(self, fullname: str, path: Any = None, target: Any = None) -> None:
        if fullname == self.name:
            raise MemoryError("the lookup of " + fullname)
        return None


@pytest.mark.parametrize("step", ["mkdir", "write", "import pytest"])
def test_a_memory_error_while_the_driver_sets_up_propagates(
    tmp_path, monkeypatch, step
):
    import builtins
    import os
    import sys

    def exhausted(*args: Any, **kwargs: Any) -> Any:
        raise MemoryError("the driver's " + step)

    _confined(tmp_path, monkeypatch)
    if step == "mkdir":
        monkeypatch.setattr(os, "mkdir", exhausted)
    elif step == "write":
        monkeypatch.setattr(builtins, "open", exhausted)
    else:
        monkeypatch.delitem(sys.modules, "pytest")
        monkeypatch.setattr(sys, "meta_path", [_MemoryErrorOnImport("pytest")])
    with pytest.raises(MemoryError):
        run_tests(**_arguments("RAN = 1\n", ""))
    assert "solution" not in sys.modules


class _StubPytest:
    """A stand-in pytest module whose main records its call and runs a scenario."""

    def __init__(self, scenario: Any = None) -> None:
        self.scenario = scenario
        self.calls: list[dict[str, Any]] = []

    def main(self, args: list[str], plugins: list[Any]) -> int:
        import os

        self.calls.append(
            {
                "args": list(args),
                "cwd": os.getcwd(),
                "autoload": os.environ.get("PYTEST_DISABLE_PLUGIN_AUTOLOAD"),
            }
        )
        if self.scenario is not None:
            return self.scenario(plugins[0])
        return 0


def _drive(tmp_path: Path, monkeypatch: Any, stub: _StubPytest) -> dict[str, Any]:
    """Run the driver in tmp_path with stub as its pytest; the result it returns."""
    import sys
    import types

    module = types.ModuleType("pytest")
    module.main = stub.main  # pyright: ignore[reportAttributeAccessIssue]
    _confined(tmp_path, monkeypatch)
    monkeypatch.setitem(sys.modules, "pytest", module)
    return run_tests(**_arguments(GOOD_ADD, TESTS_ADD))


class TestTheDriverAroundPytest:
    """The driver's own steps around pytest.main, run against a stub pytest."""

    def test_pytest_runs_pinned_to_the_run_directory_without_its_cache(
        self, tmp_path, monkeypatch
    ):
        stub = _StubPytest()
        _drive(tmp_path, monkeypatch, stub)
        case = str(tmp_path / "run" / "case")
        assert stub.calls == [
            {
                "args": [
                    "-q",
                    "-p",
                    "no:cacheprovider",
                    "-c",
                    str(tmp_path / "run" / "pytest.ini"),
                    "--rootdir",
                    case,
                    "--confcutdir",
                    case,
                    str(tmp_path / "run" / "case" / TEST_FILE),
                ],
                "cwd": case,
                "autoload": "1",
            }
        ]
        assert (tmp_path / "run" / "pytest.ini").read_text() == ""

    def test_the_copies_are_written_under_the_case_directory(
        self, tmp_path, monkeypatch
    ):
        import sys

        stub = _StubPytest()
        _drive(tmp_path, monkeypatch, stub)
        case = tmp_path / "run" / "case"
        assert sorted(p.name for p in case.iterdir()) == [CODE_FILE, TEST_FILE]
        assert (case / CODE_FILE).read_text() == GOOD_ADD
        assert sys.path[0] == str(case)

    def test_a_clean_run_returns_the_driver_s_result(self, tmp_path, monkeypatch):
        def scenario(counter: Any) -> int:
            print("1 passed")
            return 0

        result = _drive(tmp_path, monkeypatch, _StubPytest(scenario))
        assert result == {
            "exit_code": 0,
            "report": "1 passed\n",
            "stderr": "",
            "collected": 0,
            "passed": 0,
            "failed": 0,
            "skipped": 0,
        }

    def test_the_report_keeps_only_its_marked_tail(self, tmp_path, monkeypatch):
        def scenario(counter: Any) -> int:
            import sys

            print("HEAD" + "y" * (2 * REPORT_CAP_CHARS) + "TAIL", end="")
            sys.stderr.write("E" * (REPORT_CAP_CHARS + 1))
            return 1

        result = _drive(tmp_path, monkeypatch, _StubPytest(scenario))
        report = result["report"]
        assert report.startswith(TRUNCATED)
        assert report.endswith("TAIL")
        assert "HEAD" not in report
        assert len(report) == len(TRUNCATED) + REPORT_CAP_CHARS
        stderr = result["stderr"]
        assert stderr == TRUNCATED + "E" * REPORT_CAP_CHARS

    def test_paths_in_the_case_directory_read_relative_to_the_root(
        self, tmp_path, monkeypatch
    ):
        def scenario(counter: Any) -> int:
            import os
            import sys

            here = os.getcwd()
            print(f'File "{os.path.join(here, "solution.py")}", line 1')
            print(f"cwd {here}")
            print("/elsewhere/run/case/solution.py stays")
            sys.stderr.write(os.path.join(here, "test_solution.py") + ":4: Error\n")
            return 1

        result = _drive(tmp_path, monkeypatch, _StubPytest(scenario))
        assert result["report"] == (
            'File "solution.py", line 1\ncwd .\n/elsewhere/run/case/solution.py stays\n'
        )
        assert result["stderr"] == "test_solution.py:4: Error\n"

    def test_a_memory_error_report_reads_relative_to_the_root(
        self, tmp_path, monkeypatch
    ):
        def scenario(counter: Any) -> int:
            import os

            print(os.path.join(os.getcwd(), "solution.py") + ":5: MemoryError")
            counter.memory_error = True
            return 1

        with pytest.raises(MemoryError) as caught:
            _drive(tmp_path, monkeypatch, _StubPytest(scenario))
        assert "report:\nsolution.py:5: MemoryError" in str(caught.value)
        assert str(tmp_path) not in str(caught.value)

    def test_a_memory_error_pytest_noted_is_raised_after_it_returns(
        self, tmp_path, monkeypatch
    ):
        def scenario(counter: Any) -> int:
            print("FAILED test_solution.py::test_add - MemoryError")
            counter.memory_error = True
            return 1

        with pytest.raises(MemoryError) as caught:
            _drive(tmp_path, monkeypatch, _StubPytest(scenario))
        text = str(caught.value)
        assert text.startswith("pytest's run raised MemoryError; pytest's report:")
        assert "FAILED test_solution.py::test_add - MemoryError" in text

    def test_a_long_report_under_a_memory_error_keeps_its_summary(
        self, tmp_path, monkeypatch
    ):
        """The graded report shows the tail of pytest's report, uncut again."""
        summary = "1 failed in 0.12s"

        def scenario(counter: Any) -> int:
            print("HEAD" + "y" * 100_000)
            print(summary)
            counter.memory_error = True
            return 1

        with pytest.raises(MemoryError) as caught:
            _drive(tmp_path, monkeypatch, _StubPytest(scenario))
        text = str(caught.value)
        assert len(text) <= RAISED_TEXT_CHARS
        assert text.startswith(code_drivers._MEMORY_ERROR_LEAD + TRUNCATED)
        assert text.endswith(summary + "\n")

        report = cet._grade(_result(raised=RaisedInChild("MemoryError", text)))
        assert (report.exit_code, report.passed) == (-1, False)
        assert report.stderr.endswith(summary + "\n")
        assert "HEAD" not in report.stderr


def _report(nodeid: str, when: str, outcome: str, **extra: Any) -> Any:
    from types import SimpleNamespace

    return SimpleNamespace(
        nodeid=nodeid,
        when=when,
        passed=outcome == "passed",
        failed=outcome == "failed",
        skipped=outcome == "skipped",
        **extra,
    )


def _items(counter: Any, count: int) -> None:
    from types import SimpleNamespace

    counter.pytest_collection_finish(SimpleNamespace(items=[object()] * count))


def _feed(counter: Any, *reports: Any) -> dict[str, int]:
    for report in reports:
        counter.pytest_runtest_logreport(report)
    return counter.counts()


def _call_hook(counter: Any, hook: str, error: BaseException) -> None:
    """Feed one of the counter's exception hooks a call that raised error."""
    from types import SimpleNamespace

    try:
        raise error
    except BaseException as raised:
        call = SimpleNamespace(excinfo=pytest.ExceptionInfo.from_exception(raised))
    if hook == "makereport":
        counter.pytest_runtest_makereport(item=None, call=call)
    elif hook == "internalerror":
        counter.pytest_internalerror(excrepr=None, excinfo=call.excinfo)
    else:
        counter.pytest_exception_interact(node=None, call=call, report=None)


class TestTheCountingPlugin:
    """The driver counts each collected test item once, by its node id."""

    def test_repeated_passing_call_reports_of_one_item_count_one_pass(self):
        counter = OutcomeCounter()
        _items(counter, 1)
        reports = [_report("t.py::T::test_add", "setup", "passed")]
        # pytest 9 reports each subtest as its own call report of the same item.
        reports += [_report("t.py::T::test_add", "call", "passed")] * 4
        reports += [_report("t.py::T::test_add", "teardown", "passed")]
        counts = _feed(counter, *reports)
        assert counts == {"collected": 1, "passed": 1, "failed": 0, "skipped": 0}

    def test_a_failing_subtest_fails_its_item(self):
        counter = OutcomeCounter()
        _items(counter, 1)
        counts = _feed(
            counter,
            _report("t.py::test_add", "call", "failed"),
            _report("t.py::test_add", "call", "failed"),
            _report("t.py::test_add", "call", "passed"),
        )
        assert counts == {"collected": 1, "passed": 0, "failed": 1, "skipped": 0}

    def test_a_skipped_subtest_leaves_its_item_not_passed(self):
        counter = OutcomeCounter()
        _items(counter, 1)
        counts = _feed(
            counter,
            _report("t.py::test_add", "call", "skipped"),
            _report("t.py::test_add", "call", "passed"),
        )
        assert counts == {"collected": 1, "passed": 0, "failed": 0, "skipped": 1}

    def test_a_teardown_failure_fails_a_passed_item(self):
        counter = OutcomeCounter()
        _items(counter, 2)
        counts = _feed(
            counter,
            _report("t.py::test_a", "call", "passed"),
            _report("t.py::test_a", "teardown", "failed"),
            _report("t.py::test_b", "call", "passed"),
        )
        assert counts == {"collected": 2, "passed": 1, "failed": 1, "skipped": 0}

    def test_an_expected_failure_is_a_skip_in_any_phase(self):
        counter = OutcomeCounter()
        _items(counter, 2)
        counts = _feed(
            counter,
            _report("t.py::test_a", "call", "skipped", wasxfail=""),
            _report("t.py::test_b", "call", "passed", wasxfail=""),
        )
        assert counts == {"collected": 2, "passed": 0, "failed": 0, "skipped": 2}

    def test_a_collection_failure_counts_as_failed(self):
        from types import SimpleNamespace

        counter = OutcomeCounter()
        counter.pytest_collectreport(SimpleNamespace(nodeid="t.py", failed=True))
        counter.pytest_collectreport(SimpleNamespace(nodeid="u.py", failed=False))
        counts = counter.counts()
        assert counts == {"collected": 0, "passed": 0, "failed": 1, "skipped": 0}

    def test_an_item_skipped_then_failed_counts_only_as_failed(self):
        counter = OutcomeCounter()
        _items(counter, 1)
        counts = _feed(
            counter,
            _report("t.py::test_add", "call", "skipped"),
            _report("t.py::test_add", "teardown", "failed"),
        )
        assert counts == {"collected": 1, "passed": 0, "failed": 1, "skipped": 0}

    @pytest.mark.parametrize(
        "hook", ["makereport", "exception_interact", "internalerror"]
    )
    def test_a_memory_error_in_any_hook_is_noted(self, hook):
        counter = OutcomeCounter()
        assert counter.memory_error is False
        _call_hook(counter, hook, KeyError("not memory"))
        assert counter.memory_error is False
        _call_hook(counter, hook, MemoryError())
        assert counter.memory_error is True

    def test_the_counts_always_grade_a_subtest_pass_as_passed(self):
        counter = OutcomeCounter()
        _items(counter, 1)
        counts = _feed(counter, *[_report("t.py::test_add", "call", "passed")] * 3)
        assert cet._all_passed(0, **counts)


_SUBTESTS = (
    "import unittest\n\nfrom solution import add\n\n\n"
    "class TestAdd(unittest.TestCase):\n"
    "    def test_add(self):\n"
    "        for a, b in [(1, 2), (3, 4), (5, 6)]:\n"
    "            with self.subTest(a=a, b=b):\n"
    "                self.assertEqual(add(a, b), a + b)\n"
)


@linux_only
@supported_host_only
@pytest.mark.usefixtures("work_root")
class TestSubtestsInTheIsolatedChild:
    def test_passing_subtests_grade_their_item_passed_once(self, case):
        status, text = _grade(case, GOOD_ADD, _SUBTESTS)
        assert status == "exit 0, passed", text
        assert "1 collected, 1 passed, 0 failed, 0 skipped" in text

    def test_a_failing_subtest_grades_not_passed(self, case):
        status, text = _grade(case, BAD_ADD, _SUBTESTS)
        assert status == "exit 1, not passed", text
        assert "1 collected, 0 passed, 1 failed, 0 skipped" in text


_HUNGRY_TEST = (
    "from solution import add\n\n\n"
    "def test_add():\n"
    "    bytearray(2 * 1024**3)\n"
    "    assert add(1, 2) == 3\n"
)
_HUNGRY_COLLECTION = (
    "from solution import add\n\n"
    "_HELD = bytearray(2 * 1024**3)\n\n\n"
    "def test_add():\n"
    "    assert add(1, 2) == 3\n"
)
_UNGRANTABLE_TEST = (
    "from solution import add\n\n\n"
    "def test_add():\n"
    "    bytearray(2**60)\n"
    "    assert add(1, 2) == 3\n"
)
_HOOK_EXHAUSTED = (
    "from solution import add\n\n\n"
    "class _Exhausted:\n"
    "    def pytest_runtest_logreport(self, report):\n"
    "        raise MemoryError('in a pytest hook')\n\n\n"
    "def test_add(request):\n"
    "    request.config.pluginmanager.register(_Exhausted())\n"
    "    assert add(1, 2) == 3\n"
)
_MEMORY_BOUND = 512 * 1024 * 1024


async def _run_driver(
    arguments: Mapping[str, JsonValue], bounds: ComputeBounds
) -> BoundedResult:
    """Run the tool's driver on a real backend at the isolated level, named for the tool."""
    return await SecurityManager(LocalWorkspace()).arun_bounded(
        cet._TESTS_DRIVER,
        arguments,
        bounds=bounds,
        required=IsolationLevel.ISOLATED,
        tool_name="run_code_with_tests",
    )


@linux_only
@supported_host_only
@pytest.mark.usefixtures("work_root")
class TestAMemoryErrorInTheTests:
    """A MemoryError in a test or the collection is the run's, never the grade."""

    @pytest.mark.parametrize(
        "tests", [_HUNGRY_TEST, _HUNGRY_COLLECTION], ids=["test", "collection"]
    )
    def test_under_a_memory_bound_it_is_the_memory_bound(self, tests):
        bounds = ComputeBounds(memory_bytes=_MEMORY_BOUND, wall_seconds=60)
        with pytest.raises(ResourceBoundExceededError) as caught:
            asyncio.run(_run_driver(_arguments(GOOD_ADD, tests), bounds))
        assert caught.value.bound is Bound.MEMORY
        assert caught.value.limit == _MEMORY_BOUND

    def test_one_in_pytest_itself_is_the_memory_bound_not_an_internal_error(self):
        bounds = ComputeBounds(memory_bytes=_MEMORY_BOUND, wall_seconds=60)
        with pytest.raises(ResourceBoundExceededError) as caught:
            asyncio.run(_run_driver(_arguments(GOOD_ADD, _HOOK_EXHAUSTED), bounds))
        assert caught.value.bound is Bound.MEMORY

    def test_one_in_pytest_itself_with_no_memory_bound_is_a_raise(self):
        result = asyncio.run(
            _run_driver(
                _arguments(GOOD_ADD, _HOOK_EXHAUSTED), ComputeBounds(wall_seconds=60)
            )
        )
        assert result.isolation is IsolationLevel.ISOLATED
        assert result.raised is not None
        assert result.raised.type_name == "MemoryError"
        report = cet._grade(result)
        assert (report.exit_code, report.passed) == (-1, False)

    def test_under_the_settings_memory_bound_the_dispatch_is_exhausted(
        self, case, compute
    ):
        compute(memory_bytes=_MEMORY_BOUND, wall_seconds=120)
        with pytest.raises(ResourceExhaustedError) as caught:
            _grade(case, GOOD_ADD, _HUNGRY_TEST)
        assert caught.value.bound is Bound.MEMORY
        assert caught.value.tool_name == "run_code_with_tests"

    def test_with_no_memory_bound_it_is_a_raise_that_is_not_passed(self):
        result = asyncio.run(
            _run_driver(
                _arguments(GOOD_ADD, _UNGRANTABLE_TEST), ComputeBounds(wall_seconds=60)
            )
        )
        assert result.isolation is IsolationLevel.ISOLATED
        assert result.raised is not None
        assert result.raised.type_name == "MemoryError"
        report = cet._grade(result)
        assert (report.exit_code, report.passed, report.timed_out) == (-1, False, False)
        assert "FAILED test_solution.py::test_add - MemoryError" in report.stderr


def test_a_nested_run_inside_a_bounded_child_is_the_tools_failure(case):
    """Run inside a bounded child, the tool's own run is refused and reported as its failure."""
    import contextvars

    from fairlib.core.security_context import _bind_isolation

    registry = ToolRegistry()
    registry.register_tool(CodeExecutionTool(case, wall_seconds=WALL))
    submission = _write_case(case, GOOD_ADD)
    executor = ToolExecutor(registry, SecurityManager(LocalWorkspace()))

    def in_child():
        _bind_isolation(IsolationLevel.BOUNDED)
        return asyncio.run(
            dispatch_batch(
                executor,
                [
                    Action(
                        tool_name="run_code_with_tests",
                        tool_input=submission,
                    )
                ],
            )
        )

    (result,) = contextvars.copy_context().run(in_child)
    assert not result.succeeded
    assert result.error is not None
    cause = result.error.__cause__
    assert isinstance(cause, SandboxUnavailableError)
    assert "inside a bounded child" in str(cause)


# The run goes through the driver the executor builds for the call from its manager.


def _driven(case: Path, tests: str, manager: SecurityManager) -> tuple[str, list[Any]]:
    """One grading through manager: the status of the report and the runs it recorded."""
    seen: list[BoundedRunEvent] = []
    bus = AgentEventBus()
    bus.subscribe(BoundedRunEvent, seen.append)
    manager.bind_event_bus(bus)
    registry = ToolRegistry()
    registry.register_tool(CodeExecutionTool(case, wall_seconds=WALL))
    text = asyncio.run(
        asyncio.wait_for(
            dispatch_one(
                ToolExecutor(registry, manager),
                "run_code_with_tests",
                _write_case(case, GOOD_ADD, tests),
            ),
            2 * WALL,
        )
    )
    match = _STATUS.search(text)
    assert match is not None, text
    return match.group("status"), seen


_SLEEPS = "import time\n\n\ndef test_sleeps():\n    time.sleep(600)\n"


@linux_only
@supported_host_only
@pytest.mark.usefixtures("work_root")
class TestTheRunGoesThroughTheCallsDriver:
    def test_a_grading_is_one_event_named_for_the_tool(self, case):
        status, seen = _driven(case, TESTS_ADD, SecurityManager(LocalWorkspace()))
        assert status == "exit 0, passed"
        (event,) = seen
        assert event.outcome is BoundedRunEvent.Outcome.COMPLETED
        assert event.entry_point == cet._TESTS_DRIVER
        assert event.tool_name == "run_code_with_tests"
        assert event.required is IsolationLevel.ISOLATED
        assert event.achieved is IsolationLevel.ISOLATED
        assert event.bounds.wall_seconds == WALL

    def test_the_managers_ceiling_bounds_the_run(self, case):
        manager = SecurityManager(
            LocalWorkspace(), compute_bounds=ComputeBounds(wall_seconds=1)
        )
        status, seen = _driven(case, _SLEEPS, manager)
        assert status == "timed out"
        (event,) = seen
        assert event.outcome is BoundedRunEvent.Outcome.BOUND_TRIPPED
        assert event.bound is Bound.WALL
        assert event.bounds.wall_seconds == 1

    def test_a_settings_entry_bounds_it_under_a_manager_from_settings(
        self, case, compute
    ):
        compute(tools={"run_code_with_tests": ComputeToolLimits(wall_seconds=1)})
        manager = SecurityManager.from_settings(config_mod.settings, LocalWorkspace())
        status, seen = _driven(case, _SLEEPS, manager)
        assert status == "timed out"
        (event,) = seen
        assert event.bound is Bound.WALL
        assert event.bounds.wall_seconds == 1
