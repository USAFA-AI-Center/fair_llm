# <NOT_REVIEWED>
"""CodeExecutionTool grades a submission with pytest in an isolated child.

The tool runs in the agent's process and hands fairlib's fixed driver to
the security manager's asandbox_code_execution; the submission and the
tests reach the child as bindings. The tests that start a child run the
real worker, manager and confinement through a ToolExecutor, and skip only
where the kernel probe says the host cannot confine a child (the escape
suite's guard fails when a host that plainly can would skip). The grade
mapping, the refusals and the construction are proven in-process with a
manager double that returns or raises what a child run would.
"""

from __future__ import annotations

import asyncio
import importlib.util
import math
import re
from pathlib import Path
from typing import Any, Mapping, Optional

import pytest

from fairlib.core.capability_bag import CapabilityBag
from fairlib.core.errors import (
    ConfigurationError,
    ResourceBoundExceededError,
    ResourceExhaustedError,
    SandboxUnavailableError,
    SandboxWorkerError,
    ToolInvocationError,
)
from fairlib.core.interfaces.security import AbstractSecurityManager
from fairlib.core.interfaces.tools import SideEffect
from fairlib.core.message import Action
from fairlib.core.sandbox import (
    Bound,
    BoundedResult,
    ComputeBounds,
    IsolationLevel,
    JsonValue,
    RaisedInChild,
)
from fairlib.core.security_context import security_manager_scope
from fairlib.modules.action.executor import ToolExecutor
from fairlib.modules.action.tools import code_execution_tool as cet
from fairlib.modules.action.tools.code_execution_tool import (
    CodeExecutionInput,
    CodeExecutionTool,
    CodeTestReport,
)
from fairlib.modules.action.tools.registry import ToolRegistry
from fairlib.modules.security.basic_security_manager import BasicSecurityManager
from tests.modules.conftest import linux_only, supported_host_only

TESTS_ADD = (
    "from student_code import add\n\n\ndef test_add():\n    assert add(1, 2) == 3\n"
)
GOOD_ADD = "def add(a, b):\n    return a + b\n"
BAD_ADD = "def add(a, b):\n    return a - b\n"

_STATUS = re.compile(r"^Pytest Output \((?P<status>[^)]*)\):", re.MULTILINE)


def _submission(student: str, tests: str = TESTS_ADD) -> CodeExecutionInput:
    return CodeExecutionInput(student_code=student, test_code=tests)


def _result(
    value: JsonValue = None,
    *,
    raised: Optional[RaisedInChild] = None,
    stderr: str = "",
) -> BoundedResult:
    return BoundedResult(
        value=value,
        raised=raised,
        stdout="",
        stderr=stderr,
        truncated=frozenset(),
        isolation=IsolationLevel.ISOLATED,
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


class _FakeManager(AbstractSecurityManager):
    """A manager double whose code run returns or raises what it is given."""

    def __init__(
        self,
        *,
        result: Optional[BoundedResult] = None,
        error: Optional[BaseException] = None,
    ) -> None:
        self.result = result
        self.error = error
        self.calls: list[dict[str, Any]] = []

    def validate_input(self, input_data: Any, schema: Optional[dict] = None) -> bool:
        return True

    async def asandbox_code_execution(
        self,
        code: str,
        *,
        language: str = "python",
        bindings: Optional[Mapping[str, JsonValue]] = None,
        bounds: Optional[ComputeBounds] = None,
    ) -> BoundedResult:
        self.calls.append({"code": code, "bindings": bindings, "bounds": bounds})
        if self.error is not None:
            raise self.error
        assert self.result is not None
        return self.result


def _call(
    manager: Optional[AbstractSecurityManager],
    submission: CodeExecutionInput,
    tool: Optional[CodeExecutionTool] = None,
) -> CodeTestReport:
    async def run() -> CodeTestReport:
        with security_manager_scope(manager):
            result = await (tool or CodeExecutionTool()).acall(submission)
        assert isinstance(result, CodeTestReport)
        return result

    return asyncio.run(run())


# The contract and the construction, in-process.


def test_declares_a_mutating_tool_that_runs_in_the_parent():
    tool = CodeExecutionTool()
    assert tool.side_effect is SideEffect.MUTATING
    assert tool.required_capability == "code_execution"
    assert tool.isolation is None
    assert tool.output_schema is CodeTestReport
    assert "isolated sandbox" in tool.description


def test_the_report_is_not_collected_by_pytest():
    assert CodeTestReport.__test__ is False


def test_the_module_function_is_gone():
    assert not hasattr(cet, "sandbox_code_execution")


def test_the_report_is_not_exported_from_fairlib():
    import fairlib

    assert "CodeTestReport" not in fairlib.__all__
    assert "CodeExecutionTool" in fairlib.__all__


def test_wall_seconds_defaults_to_the_settings():
    assert CodeExecutionTool().wall_seconds == 0


def test_wall_seconds_is_read_only():
    tool = CodeExecutionTool(wall_seconds=7)
    with pytest.raises(AttributeError):
        tool.wall_seconds = 1  # type: ignore[misc]
    assert tool.wall_seconds == 7


@pytest.mark.parametrize("wall", [-1, -0.5, math.nan, math.inf, True, "5"])
def test_a_bad_wall_is_refused(wall):
    with pytest.raises(ConfigurationError):
        CodeExecutionTool(wall_seconds=wall)


def test_the_wall_reaches_the_run_as_bounds():
    manager = _FakeManager(result=_result(_driver_value()))
    _call(manager, _submission(GOOD_ADD), CodeExecutionTool(wall_seconds=7))
    assert manager.calls[0]["bounds"] == ComputeBounds(wall_seconds=7)


def test_no_wall_passes_no_bounds():
    manager = _FakeManager(result=_result(_driver_value()))
    _call(manager, _submission(GOOD_ADD))
    assert manager.calls[0]["bounds"] is None


def test_model_text_reaches_the_child_only_as_bindings():
    marker = "STUDENT_MARKER_7f3a"
    tests_marker = "TESTS_MARKER_9c2b"
    manager = _FakeManager(result=_result(_driver_value()))
    _call(manager, _submission(f"# {marker}\n", f"# {tests_marker}\n"))
    call = manager.calls[0]
    assert call["code"] == cet._DRIVER
    assert marker not in call["code"]
    assert tests_marker not in call["code"]
    assert call["bindings"] == {
        "student_code": f"# {marker}\n",
        "test_code": f"# {tests_marker}\n",
    }


# The refusals, everywhere.


def test_no_manager_is_refused():
    with pytest.raises(SandboxUnavailableError) as caught:
        _call(None, _submission(GOOD_ADD))
    assert caught.value.required is IsolationLevel.ISOLATED
    assert "ToolExecutor(registry" in str(caught.value)


def test_no_manager_through_the_executor_is_a_tool_failure():
    registry = ToolRegistry()
    registry.register_tool(CodeExecutionTool())
    executor = ToolExecutor(registry)
    with pytest.raises(ToolInvocationError) as caught:
        asyncio.run(
            executor.aexecute(
                "run_code_with_tests",
                {"student_code": GOOD_ADD, "test_code": TESTS_ADD},
            )
        )
    assert isinstance(caught.value.__cause__, SandboxUnavailableError)


def test_pytest_missing_names_the_install(monkeypatch):
    real = importlib.util.find_spec

    def find_spec(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "pytest":
            return None
        return real(name, *args, **kwargs)

    monkeypatch.setattr(importlib.util, "find_spec", find_spec)
    manager = _FakeManager(result=_result(_driver_value()))
    with pytest.raises(ConfigurationError, match="pip install pytest"):
        _call(manager, _submission(GOOD_ADD))
    assert manager.calls == []


# The grade mapping, in-process.


def test_a_clean_driver_result_is_the_grade():
    report = _call(
        _FakeManager(result=_result(_driver_value(0, "1 passed", "warn"))),
        _submission(GOOD_ADD),
    )
    assert (report.exit_code, report.passed, report.timed_out) == (0, True, False)
    assert report.stdout == "1 passed"
    assert report.stderr == "warn"


def test_a_non_zero_exit_is_not_passed():
    report = _call(
        _FakeManager(result=_result(_driver_value(1, "1 failed", passed=0, failed=1))),
        _submission(BAD_ADD),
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
        _FakeManager(result=_result(_driver_value(0, "done", **counts))),
        _submission(GOOD_ADD),
    )
    assert report.exit_code == 0
    assert report.passed is False
    assert report.tests_collected == counts["collected"]
    assert report.tests_passed == counts["passed"]


def test_the_counts_are_carried_and_rendered():
    report = _call(
        _FakeManager(
            result=_result(_driver_value(0, "3 passed", collected=3, passed=3))
        ),
        _submission(GOOD_ADD),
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
    manager = _FakeManager(
        result=_result({"setup_error": "ModuleNotFoundError: No module named 'pytest'"})
    )
    with pytest.raises(ConfigurationError, match="No module named 'pytest'") as info:
        _call(manager, _submission(GOOD_ADD))
    text = str(info.value)
    assert "reported that it could not set the run up" in text
    assert "before any student code ran" not in text


def test_the_driver_reports_a_setup_failure_before_the_student_code(
    tmp_path, monkeypatch
):
    import os
    import sys

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PYTEST_DISABLE_PLUGIN_AUTOLOAD", "")
    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.setitem(sys.modules, "pytest", None)
    monkeypatch.delitem(sys.modules, "student_code", raising=False)
    scope: dict[str, Any] = {"student_code": "RAN = 1\n", "test_code": ""}
    exec(compile(cet._DRIVER, "<driver>", "exec"), scope)
    assert set(scope["result"]) == {"setup_error"}
    assert "pytest" in scope["result"]["setup_error"]
    assert "student_code" not in sys.modules
    assert os.environ["PYTEST_DISABLE_PLUGIN_AUTOLOAD"] == "1"


def test_the_report_holds_its_invariants():
    from pydantic import ValidationError

    base = dict(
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
        _FakeManager(result=_result(value, stderr="child noise")),
        _submission(GOOD_ADD),
    )
    assert report.passed is False
    assert report.timed_out is False
    assert report.exit_code == -1
    assert "expected shape" in report.stderr
    assert "child noise" in report.stderr


def test_a_raise_in_the_child_is_not_passed_and_carries_its_text():
    raised = RaisedInChild("ModuleNotFoundError", "No module named 'pytest'")
    report = _call(_FakeManager(result=_result(raised=raised)), _submission(GOOD_ADD))
    assert report.passed is False
    assert report.timed_out is False
    assert report.exit_code == -1
    assert "ModuleNotFoundError: No module named 'pytest'" in report.stderr


def test_a_wall_trip_is_timed_out():
    error = ResourceBoundExceededError(
        "wall", bound=Bound.WALL, limit=3.0, stdout="collected 2 items", stderr="warn"
    )
    report = _call(_FakeManager(error=error), _submission("while True: pass\n"))
    assert (report.exit_code, report.passed, report.timed_out) == (-1, False, True)
    assert "3.0 seconds" in report.stderr
    assert report.stdout == "collected 2 items"
    assert report.stderr.startswith("warn\n")
    assert "(timed out)" in report.render()


@pytest.mark.parametrize("bound", [Bound.CPU, Bound.MEMORY, Bound.OUTPUT])
def test_another_bound_propagates(bound):
    error = ResourceBoundExceededError("bound", bound=bound, limit=1.0)
    with pytest.raises(ResourceBoundExceededError) as caught:
        _call(_FakeManager(error=error), _submission(GOOD_ADD))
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
        _call(_FakeManager(error=error), _submission(GOOD_ADD))
    assert caught.value is error


def test_the_parent_caps_each_stream():
    huge = "x" * (cet._REPORT_CAP_CHARS * 2) + "END"
    report = _call(
        _FakeManager(result=_result(_driver_value(1, huge, huge))),
        _submission(GOOD_ADD),
    )
    for text in (report.stdout, report.stderr):
        assert text.startswith(cet._TRUNCATED)
        assert text.endswith("END")
        assert len(text) == len(cet._TRUNCATED) + cet._REPORT_CAP_CHARS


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


class _RecordingManager(BasicSecurityManager):
    """The real manager, keeping the last code-run result for inspection."""

    last: Optional[BoundedResult] = None

    async def asandbox_code_execution(self, code, **kwargs):  # type: ignore[override]
        result = await super().asandbox_code_execution(code, **kwargs)
        type(self).last = result
        return result


def _executor(
    tool: Optional[CodeExecutionTool] = None,
    manager: Optional[BasicSecurityManager] = None,
) -> ToolExecutor:
    bag = CapabilityBag.from_grants(tools=["code_execution"])
    registry = ToolRegistry()
    registry.register_tool(tool or CodeExecutionTool())
    return ToolExecutor(
        registry, (manager or BasicSecurityManager()).with_capability_bag(bag)
    )


def _grade(
    executor: ToolExecutor, student: str, tests: str = TESTS_ADD
) -> tuple[str, str]:
    """The status of the report and its whole text."""
    text = asyncio.run(
        executor.aexecute(
            "run_code_with_tests", {"student_code": student, "test_code": tests}
        )
    )
    match = _STATUS.search(text)
    assert match is not None, text
    return match.group("status"), text


@linux_only
@supported_host_only
@pytest.mark.usefixtures("work_root")
class TestInTheIsolatedChild:
    def test_a_passing_submission(self):
        status, text = _grade(_executor(), GOOD_ADD)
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
        self, student
    ):
        status, text = _grade(_executor(), student)
        assert status.endswith("not passed"), text

    def test_a_teacher_importorskip_that_skips_is_not_passed(self):
        tests = (
            "import pytest\n\n\ndef test_add():\n"
            "    pytest.importorskip('fairlib_no_such_module_4e1d')\n"
            "    from student_code import add\n"
            "    assert add(1, 2) == 3\n"
        )
        status, text = _grade(_executor(), GOOD_ADD, tests)
        assert status == "exit 0, not passed", text
        assert "1 collected, 0 passed, 0 failed, 1 skipped" in text

    def test_a_failing_submission(self):
        status, text = _grade(_executor(), BAD_ADD)
        assert status == "exit 1, not passed"
        assert "1 failed" in text

    def test_a_syntax_error(self):
        status, text = _grade(_executor(), "def add(a, b)\n    return a + b\n")
        assert status == "exit 2, not passed"
        assert "SyntaxError" in text

    def test_an_infinite_loop_times_out_at_the_wall(self):
        executor = _executor(CodeExecutionTool(wall_seconds=3))
        status, text = _grade(executor, "while True:\n    pass\n")
        assert status == "timed out"
        assert "3.0 seconds" in text

    def test_sys_exit_in_the_submission_is_not_passed(self):
        status, _ = _grade(_executor(), "import sys\nsys.exit(0)\n")
        assert status == "exit 3, not passed"

    def test_a_printed_fake_summary_is_not_passed(self):
        student = (
            "print('1 passed in 0.01s')\n"
            "import sys\n"
            "sys.stdout.write('== 1 passed in 0.01s ==\\n')\n"
            "def add(a, b):\n    return 0\n"
        )
        status, _ = _grade(_executor(), student)
        assert status == "exit 1, not passed"

    def test_an_ill_typed_result_is_not_passed(self):
        # The submission reaches the driver's globals through the frames
        # and replaces its tail helper, so the result it leaves is not the
        # driver's shape.
        student = (
            "import sys\n"
            "frame = sys._getframe()\n"
            "while frame is not None:\n"
            "    if '_fairlib_tail' in frame.f_globals:\n"
            "        frame.f_globals['_fairlib_tail'] = lambda text: 0\n"
            "    frame = frame.f_back\n" + GOOD_ADD
        )
        status, text = _grade(_executor(), student)
        assert status == "exit -1, not passed"
        assert "expected shape" in text

    def test_os_exit_is_a_worker_failure_never_a_grade(self):
        with pytest.raises(ToolInvocationError) as caught:
            _grade(_executor(), "import os\nos._exit(0)\n")
        assert isinstance(caught.value.__cause__, SandboxWorkerError)

    def test_a_planted_file_outside_is_eacces(self, tmp_path: Path):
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
        status, text = _grade(_executor(), GOOD_ADD, tests)
        assert status == "exit 0, passed", text
        assert "host secret" not in text

    @pytest.mark.parametrize(
        "tests",
        [
            "from temp_student_code import TAG\n\n\ndef test_tag():\n    assert TAG == 'X'\n",
            "import temp_student_code\n\n\ndef test_tag():\n    assert temp_student_code.TAG == 'X'\n",
            "import temp_student_code as legacy\n\n\ndef test_tag():\n    assert legacy.TAG == 'X'\n",
        ],
    )
    def test_the_legacy_module_name_resolves_to_the_submission(self, tests):
        status, text = _grade(_executor(), "TAG = 'X'\n", tests)
        assert status == "exit 0, passed", text

    def test_the_test_text_is_never_edited(self):
        status, text = _grade(
            _executor(),
            "NAME = 'from temp_student_code'\n",
            "from student_code import NAME\n\n\n"
            "def test_name():\n    assert NAME == 'from temp_student_code'\n",
        )
        assert status == "exit 0, passed", text

    def test_no_top_level_artifacts_come_back(self):
        _RecordingManager.last = None
        status, _ = _grade(_executor(manager=_RecordingManager()), GOOD_ADD)
        assert status == "exit 0, passed"
        assert _RecordingManager.last is not None
        assert dict(_RecordingManager.last.artifacts) == {}

    def test_the_report_text_is_capped(self):
        tests = "def test_long():\n    assert False, 'y' * 300000 + 'TAIL'\n"
        status, text = _grade(_executor(), GOOD_ADD, tests)
        assert status == "exit 1, not passed"
        assert cet._TRUNCATED in text
        assert len(text) < 3 * cet._REPORT_CAP_CHARS

    def test_an_async_test_is_not_run_so_it_is_not_passed(self):
        tests = (
            "import pytest\n\nfrom student_code import add\n\n\n"
            "@pytest.mark.asyncio\n"
            "async def test_add():\n"
            "    assert add(1, 2) == 3\n"
        )
        assert importlib.util.find_spec("pytest_asyncio") is not None
        status, text = _grade(_executor(), GOOD_ADD, tests)
        assert status.endswith("not passed"), text
        assert "1 collected, 0 passed" in text

    def test_the_cache_plugin_is_not_loaded(self):
        tests = (
            "def test_no_cache(request):\n"
            "    assert not request.config.pluginmanager.hasplugin('cacheprovider')\n"
        )
        status, text = _grade(_executor(), GOOD_ADD, tests)
        assert status == "exit 0, passed", text

    def test_concurrent_submissions_are_graded_against_their_own_tests(self):
        executor = _executor()

        def tagged(tag: str) -> dict[str, str]:
            return {
                "student_code": f"TAG = {tag!r}\n",
                "test_code": (
                    "from student_code import TAG\n\n\n"
                    f"def test_tag():\n    assert TAG == {tag!r}\n"
                ),
            }

        async def both() -> list[str]:
            return list(
                await asyncio.gather(
                    executor.aexecute("run_code_with_tests", tagged("FIRST")),
                    executor.aexecute("run_code_with_tests", tagged("SECOND")),
                )
            )

        for text in asyncio.run(both()):
            assert "Pytest Output (exit 0, passed)" in text, text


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

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PYTEST_DISABLE_PLUGIN_AUTOLOAD", "")
    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.delitem(sys.modules, "student_code", raising=False)
    if step == "mkdir":
        monkeypatch.setattr(os, "mkdir", exhausted)
    elif step == "write":
        monkeypatch.setattr(builtins, "open", exhausted)
    else:
        monkeypatch.delitem(sys.modules, "pytest")
        monkeypatch.setattr(sys, "meta_path", [_MemoryErrorOnImport("pytest")])
    scope: dict[str, Any] = {"student_code": "RAN = 1\n", "test_code": ""}
    with pytest.raises(MemoryError):
        exec(compile(cet._DRIVER, "<driver>", "exec"), scope)
    assert "result" not in scope
    assert "student_code" not in sys.modules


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
    """Run the driver in tmp_path with stub as its pytest; its globals after the run."""
    import sys
    import types

    module = types.ModuleType("pytest")
    module.main = stub.main  # type: ignore[attr-defined]
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PYTEST_DISABLE_PLUGIN_AUTOLOAD", "")
    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.setitem(sys.modules, "pytest", module)
    monkeypatch.delitem(sys.modules, "student_code", raising=False)
    scope: dict[str, Any] = {"student_code": GOOD_ADD, "test_code": TESTS_ADD}
    exec(compile(cet._DRIVER, "<driver>", "exec"), scope)
    return scope


class TestTheDriverAroundPytest:
    """The driver's own steps around pytest.main, run against a stub pytest."""

    def test_pytest_runs_pinned_to_the_run_directory_without_its_cache(
        self, tmp_path, monkeypatch
    ):
        stub = _StubPytest()
        _drive(tmp_path, monkeypatch, stub)
        run = str(tmp_path / "run")
        assert stub.calls == [
            {
                "args": [
                    "-q",
                    "-p",
                    "no:cacheprovider",
                    "-c",
                    str(tmp_path / "run" / "pytest.ini"),
                    "--rootdir",
                    run,
                    "--confcutdir",
                    run,
                    "test_submission.py",
                ],
                "cwd": run,
                "autoload": "1",
            }
        ]
        assert (tmp_path / "run" / "pytest.ini").read_text() == ""

    def test_a_clean_run_leaves_the_driver_s_result(self, tmp_path, monkeypatch):
        def scenario(counter: Any) -> int:
            print("1 passed")
            return 0

        scope = _drive(tmp_path, monkeypatch, _StubPytest(scenario))
        assert scope["result"] == {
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

            print("HEAD" + "y" * (2 * cet._REPORT_CAP_CHARS) + "TAIL", end="")
            sys.stderr.write("E" * (cet._REPORT_CAP_CHARS + 1))
            return 1

        scope = _drive(tmp_path, monkeypatch, _StubPytest(scenario))
        report = scope["result"]["report"]
        assert report.startswith(cet._TRUNCATED)
        assert report.endswith("TAIL")
        assert "HEAD" not in report
        assert len(report) == len(cet._TRUNCATED) + cet._REPORT_CAP_CHARS
        stderr = scope["result"]["stderr"]
        assert stderr == cet._TRUNCATED + "E" * cet._REPORT_CAP_CHARS

    def test_a_memory_error_pytest_noted_is_raised_after_it_returns(
        self, tmp_path, monkeypatch
    ):
        def scenario(counter: Any) -> int:
            print("FAILED test_submission.py::test_add - MemoryError")
            counter.memory_error = True
            return 1

        with pytest.raises(MemoryError) as caught:
            _drive(tmp_path, monkeypatch, _StubPytest(scenario))
        text = str(caught.value)
        assert text.startswith("pytest's run raised MemoryError; pytest's report:")
        assert "FAILED test_submission.py::test_add - MemoryError" in text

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
        assert len(text) <= cet._RAISED_TEXT_CHARS
        assert text.startswith(cet._MEMORY_ERROR_LEAD + cet._TRUNCATED)
        assert text.endswith(summary + "\n")

        report = cet._grade(_result(raised=RaisedInChild("MemoryError", text)))
        assert (report.exit_code, report.passed) == (-1, False)
        assert report.stderr.endswith(summary + "\n")
        assert "HEAD" not in report.stderr


def _counter() -> Any:
    """A fresh instance of the driver's counting plugin, from the driver's own text."""
    namespace: dict[str, Any] = {}
    exec(compile(cet._COUNTER_SOURCE, "counter", "exec"), namespace)
    return namespace["_FairlibCounter"]()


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

    def test_the_driver_carries_the_counter_source(self):
        assert cet._DRIVER.startswith(cet._COUNTER_SOURCE)

    def test_repeated_passing_call_reports_of_one_item_count_one_pass(self):
        counter = _counter()
        _items(counter, 1)
        reports = [_report("t.py::T::test_add", "setup", "passed")]
        # pytest 9 reports each subtest as its own call report of the same item.
        reports += [_report("t.py::T::test_add", "call", "passed")] * 4
        reports += [_report("t.py::T::test_add", "teardown", "passed")]
        counts = _feed(counter, *reports)
        assert counts == {"collected": 1, "passed": 1, "failed": 0, "skipped": 0}

    def test_a_failing_subtest_fails_its_item(self):
        counter = _counter()
        _items(counter, 1)
        counts = _feed(
            counter,
            _report("t.py::test_add", "call", "failed"),
            _report("t.py::test_add", "call", "failed"),
            _report("t.py::test_add", "call", "passed"),
        )
        assert counts == {"collected": 1, "passed": 0, "failed": 1, "skipped": 0}

    def test_a_skipped_subtest_leaves_its_item_not_passed(self):
        counter = _counter()
        _items(counter, 1)
        counts = _feed(
            counter,
            _report("t.py::test_add", "call", "skipped"),
            _report("t.py::test_add", "call", "passed"),
        )
        assert counts == {"collected": 1, "passed": 0, "failed": 0, "skipped": 1}

    def test_a_teardown_failure_fails_a_passed_item(self):
        counter = _counter()
        _items(counter, 2)
        counts = _feed(
            counter,
            _report("t.py::test_a", "call", "passed"),
            _report("t.py::test_a", "teardown", "failed"),
            _report("t.py::test_b", "call", "passed"),
        )
        assert counts == {"collected": 2, "passed": 1, "failed": 1, "skipped": 0}

    def test_an_expected_failure_is_a_skip_in_any_phase(self):
        counter = _counter()
        _items(counter, 2)
        counts = _feed(
            counter,
            _report("t.py::test_a", "call", "skipped", wasxfail=""),
            _report("t.py::test_b", "call", "passed", wasxfail=""),
        )
        assert counts == {"collected": 2, "passed": 0, "failed": 0, "skipped": 2}

    def test_a_collection_failure_counts_as_failed(self):
        from types import SimpleNamespace

        counter = _counter()
        counter.pytest_collectreport(SimpleNamespace(nodeid="t.py", failed=True))
        counter.pytest_collectreport(SimpleNamespace(nodeid="u.py", failed=False))
        counts = counter.counts()
        assert counts == {"collected": 0, "passed": 0, "failed": 1, "skipped": 0}

    def test_an_item_skipped_then_failed_counts_only_as_failed(self):
        counter = _counter()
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
        counter = _counter()
        assert counter.memory_error is False
        _call_hook(counter, hook, KeyError("not memory"))
        assert counter.memory_error is False
        _call_hook(counter, hook, MemoryError())
        assert counter.memory_error is True

    def test_the_counts_always_grade_a_subtest_pass_as_passed(self):
        counter = _counter()
        _items(counter, 1)
        counts = _feed(counter, *[_report("t.py::test_add", "call", "passed")] * 3)
        assert cet._all_passed(0, **counts)


_SUBTESTS = (
    "import unittest\n\nfrom student_code import add\n\n\n"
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
    def test_passing_subtests_grade_their_item_passed_once(self):
        status, text = _grade(_executor(), GOOD_ADD, _SUBTESTS)
        assert status == "exit 0, passed", text
        assert "1 collected, 1 passed, 0 failed, 0 skipped" in text

    def test_a_failing_subtest_grades_not_passed(self):
        status, text = _grade(_executor(), BAD_ADD, _SUBTESTS)
        assert status == "exit 1, not passed", text
        assert "1 collected, 0 passed, 1 failed, 0 skipped" in text


_HUNGRY_TEST = (
    "from student_code import add\n\n\n"
    "def test_add():\n"
    "    bytearray(2 * 1024**3)\n"
    "    assert add(1, 2) == 3\n"
)
_HUNGRY_COLLECTION = (
    "from student_code import add\n\n"
    "_HELD = bytearray(2 * 1024**3)\n\n\n"
    "def test_add():\n"
    "    assert add(1, 2) == 3\n"
)
_UNGRANTABLE_TEST = (
    "from student_code import add\n\n\n"
    "def test_add():\n"
    "    bytearray(2**60)\n"
    "    assert add(1, 2) == 3\n"
)
_HOOK_EXHAUSTED = (
    "from student_code import add\n\n\n"
    "class _Exhausted:\n"
    "    def pytest_runtest_logreport(self, report):\n"
    "        raise MemoryError('in a pytest hook')\n\n\n"
    "def test_add(request):\n"
    "    request.config.pluginmanager.register(_Exhausted())\n"
    "    assert add(1, 2) == 3\n"
)
_MEMORY_BOUND = 512 * 1024 * 1024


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
            asyncio.run(
                BasicSecurityManager().asandbox_code_execution(
                    cet._DRIVER,
                    bindings={"student_code": GOOD_ADD, "test_code": tests},
                    bounds=bounds,
                )
            )
        assert caught.value.bound is Bound.MEMORY
        assert caught.value.limit == _MEMORY_BOUND

    def test_one_in_pytest_itself_is_the_memory_bound_not_an_internal_error(self):
        bounds = ComputeBounds(memory_bytes=_MEMORY_BOUND, wall_seconds=60)
        with pytest.raises(ResourceBoundExceededError) as caught:
            asyncio.run(
                BasicSecurityManager().asandbox_code_execution(
                    cet._DRIVER,
                    bindings={"student_code": GOOD_ADD, "test_code": _HOOK_EXHAUSTED},
                    bounds=bounds,
                )
            )
        assert caught.value.bound is Bound.MEMORY

    def test_one_in_pytest_itself_with_no_memory_bound_is_a_raise(self):
        result = asyncio.run(
            BasicSecurityManager().asandbox_code_execution(
                cet._DRIVER,
                bindings={"student_code": GOOD_ADD, "test_code": _HOOK_EXHAUSTED},
                bounds=ComputeBounds(wall_seconds=60),
            )
        )
        assert result.raised is not None
        assert result.raised.type_name == "MemoryError"
        report = cet._grade(result)
        assert (report.exit_code, report.passed) == (-1, False)

    def test_under_the_settings_memory_bound_the_dispatch_is_exhausted(self, compute):
        compute(memory_bytes=_MEMORY_BOUND, wall_seconds=120)
        executor = _executor(CodeExecutionTool(wall_seconds=60))
        with pytest.raises(ResourceExhaustedError) as caught:
            _grade(executor, GOOD_ADD, _HUNGRY_TEST)
        assert caught.value.bound is Bound.MEMORY
        assert caught.value.tool_name == "run_code_with_tests"

    def test_with_no_memory_bound_it_is_a_raise_that_is_not_passed(self):
        result = asyncio.run(
            BasicSecurityManager().asandbox_code_execution(
                cet._DRIVER,
                bindings={"student_code": GOOD_ADD, "test_code": _UNGRANTABLE_TEST},
                bounds=ComputeBounds(wall_seconds=60),
            )
        )
        assert result.raised is not None
        assert result.raised.type_name == "MemoryError"
        report = cet._grade(result)
        assert (report.exit_code, report.passed, report.timed_out) == (-1, False, False)
        assert "FAILED test_submission.py::test_add - MemoryError" in report.stderr


def test_a_nested_run_inside_a_bounded_child_is_the_tools_failure():
    """Run inside a bounded child, the tool's own run is refused and reported as its failure."""
    import contextvars

    from fairlib.core.security_context import _bind_isolation

    registry = ToolRegistry()
    registry.register_tool(CodeExecutionTool())
    executor = ToolExecutor(registry, BasicSecurityManager())

    def in_child():
        _bind_isolation(IsolationLevel.BOUNDED)
        return asyncio.run(
            executor.aexecute_batch(
                [
                    Action(
                        tool_name="run_code_with_tests",
                        tool_input={"student_code": GOOD_ADD, "test_code": TESTS_ADD},
                    )
                ]
            )
        )

    (result,) = contextvars.copy_context().run(in_child)
    assert not result.succeeded
    assert result.error is not None
    cause = result.error.__cause__
    assert isinstance(cause, SandboxUnavailableError)
    assert "limits.compute.tools" in str(cause)
