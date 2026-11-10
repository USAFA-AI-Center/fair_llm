# <NOT_REVIEWED>
# tests/modules/action/tools/test_run_python_tool.py
"""RunPythonTool runs a Python file of its root as a script in an isolated child.

The tool runs in the agent's process, reads every file of its root there and
runs fairlib's driver, code_drivers.run_script, through the call's
workspace, run_entry_point at the isolated level with the files as its
arguments; the driver writes copies into the child's own run directory and
runs the entry file with runpy. The construction, the copy policy, the
refusals and the result mapping are proven in-process with a driver double;
the run itself is proven in the real isolated child through a ToolExecutor,
skipped only where the kernel probe says the host cannot confine a child.
"""

from __future__ import annotations

import asyncio
import base64
import math
import os
import re
from pathlib import Path
from typing import Any, Mapping, Optional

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
from fairlib.modules.action.tools import run_python_tool as rpt
from fairlib.modules.action.tools.run_python_tool import (
    PythonRunResult,
    RunPythonInput,
    RunPythonTool,
)
from fairlib.modules.security import code_drivers
from fairlib.modules.security.code_drivers import REPORT_CAP_CHARS, TRUNCATED
from fairlib.modules.security.local_workspace import LocalWorkspace
from tests.dispatching import dispatch_one
from tests.modules.conftest import linux_only, supported_host_only
from tests.tool_context import call_context

WALL = 60

# How long a test waits on a run past its wall before failing, so a
# wall the run lost fails the test instead of holding the session.
PAST_THE_WALL = 30

_STATUS = re.compile(r"^Python run \((?P<status>[^)]*)\):", re.MULTILINE)


@pytest.fixture
def case(tmp_path: Path) -> Path:
    """An empty case folder, kept apart from the work root the child tests watch."""
    folder = tmp_path / "case"
    folder.mkdir()
    return folder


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


def _driver_value(exit_code: Any = 0, stdout: Any = "", stderr: Any = "") -> Any:
    return {"exit_code": exit_code, "stdout": stdout, "stderr": stderr}


class _FakeDriver(ManagedWorkspace):
    """A driver double whose named run records its call and returns or raises what it is given."""

    def __init__(
        self,
        *,
        result: Optional[BoundedResult] = None,
        error: Optional[BaseException] = None,
    ) -> None:
        super().__init__(None, None)
        self.result = result if result is not None else _result(_driver_value())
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


def _call(
    driver: Optional[ManagedWorkspace],
    case: Path,
    file: str = "main.py",
    *,
    wall_seconds: float = WALL,
    manager: Optional[SecurityManager] = None,
) -> PythonRunResult:
    """Run file through driver, or a driver with no backend, with manager bound."""

    async def run() -> PythonRunResult:
        tool = RunPythonTool(case, wall_seconds=wall_seconds)
        context = (
            call_context(tool)
            if driver is None
            else ToolCallContext("t", "c", driver, None, Taint.UNKNOWN, (), None)
        )
        with security_manager_scope(manager):
            result = await tool.acall(RunPythonInput(file=file), context)
        assert isinstance(result, PythonRunResult)
        return result

    return asyncio.run(run())


def _sent(driver: _FakeDriver) -> dict[str, bytes]:
    """The files the one call sent, decoded."""
    (call,) = driver.calls
    return {
        path: base64.b64decode(data)
        for path, data in call["arguments"]["files"].items()
    }


def _refused(case: Path, file: str = "main.py") -> ToolInvocationError:
    """The typed refusal of a call to run file, before any run starts."""
    driver = _FakeDriver()
    with pytest.raises(ToolInvocationError) as caught:
        _call(driver, case, file)
    assert driver.calls == []
    assert caught.value.tool_name == "run_python"
    return caught.value


# The contract and the construction, in-process.


def test_declares_a_mutating_code_tool_that_runs_in_the_parent(case):
    tool = RunPythonTool(case, wall_seconds=WALL)
    assert tool.name == "run_python"
    assert tool.side_effect is SideEffect.MUTATING
    assert tool.required_capability == "code_execution"
    assert tool.isolation is None
    assert tool.input_schema is RunPythonInput
    assert tool.output_schema is PythonRunResult
    assert "isolated sandbox" in tool.description


def test_the_child_is_never_granted_the_root(case):
    assert RunPythonTool(case, wall_seconds=WALL).path_grants == PathGrants()


def test_the_tool_and_its_result_are_exported():
    import fairlib

    assert "RunPythonTool" in fairlib.__all__
    assert fairlib.RunPythonTool is RunPythonTool
    assert "PythonRunResult" in fairlib.__all__
    assert fairlib.PythonRunResult is PythonRunResult


def test_the_root_is_required():
    with pytest.raises(ConfigurationError, match="root"):
        RunPythonTool(None, wall_seconds=WALL)


def test_wall_seconds_is_required(case):
    with pytest.raises(TypeError, match="wall_seconds"):
        RunPythonTool(case)  # type: ignore[call-arg]


@pytest.mark.parametrize("wall", [0, 0.0, -1, -0.5, math.nan, math.inf, True, "5"])
def test_a_bad_wall_is_refused(case, wall):
    with pytest.raises(ConfigurationError):
        RunPythonTool(case, wall_seconds=wall)


def test_the_wall_reaches_the_run_as_bounds(case):
    (case / "main.py").write_text("print(1)\n")
    driver = _FakeDriver()
    _call(driver, case, wall_seconds=7)
    assert driver.calls[0]["limits"] == ComputeBounds(wall_seconds=7)


def test_no_manager_is_refused(case):
    (case / "main.py").write_text("print(1)\n")
    with pytest.raises(SandboxUnavailableError) as caught:
        _call(None, case)
    assert caught.value.required is IsolationLevel.ISOLATED
    assert "SecurityManager(LocalWorkspace())" in str(caught.value)


# What is sent: every regular file of the root, as bytes, never in the source.


def test_every_file_of_the_root_is_sent_byte_for_byte(case):
    (case / "main.py").write_text("import helper\n", encoding="utf-8")
    (case / "helper.py").write_text("X = 'caf\u00e9'\n", encoding="utf-8")
    (case / "pkg").mkdir()
    (case / "pkg" / "__init__.py").write_text("")
    (case / "pkg" / "data.bin").write_bytes(bytes(range(256)))
    (case / "latin.txt").write_bytes("caf\u00e9".encode("latin-1"))
    driver = _FakeDriver()
    _call(driver, case)
    assert _sent(driver) == {
        "main.py": b"import helper\n",
        "helper.py": "X = 'caf\u00e9'\n".encode("utf-8"),
        "pkg/__init__.py": b"",
        "pkg/data.bin": bytes(range(256)),
        "latin.txt": "caf\u00e9".encode("latin-1"),
    }
    assert driver.calls[0]["arguments"]["entry"] == "main.py"


def test_the_tool_declares_the_isolated_level_and_names_its_driver(case):
    (case / "main.py").write_text("print(1)\n")
    driver = _FakeDriver()
    _call(driver, case)
    (call,) = driver.calls
    assert RunPythonTool.exec_isolation is IsolationLevel.ISOLATED
    assert call["entry_point"] == rpt._SCRIPT_DRIVER
    assert set(call["arguments"]) == {"files", "entry"}


def test_the_driver_name_is_the_registered_run_script():
    module, _, function = rpt._SCRIPT_DRIVER.partition(":")
    assert module == code_drivers.__name__
    assert getattr(code_drivers, function) is code_drivers.run_script
    assert is_bounded_entry_point(code_drivers.run_script)


def test_an_entry_in_a_subdirectory_is_named_by_its_relative_path(case):
    (case / "src").mkdir()
    (case / "src" / "app.py").write_text("print(1)\n")
    driver = _FakeDriver()
    _call(driver, case, "src/app.py")
    assert driver.calls[0]["arguments"]["entry"] == "src/app.py"


def test_bytecode_caches_are_not_sent(case):
    (case / "main.py").write_text("print(1)\n")
    (case / "__pycache__").mkdir()
    (case / "__pycache__" / "main.cpython-312.pyc").write_bytes(b"\x00cache")
    (case / "pkg" / "__pycache__").mkdir(parents=True)
    (case / "pkg" / "__pycache__" / "m.pyc").write_bytes(b"\x00cache")
    driver = _FakeDriver()
    _call(driver, case)
    assert set(_sent(driver)) == {"main.py"}


def test_a_link_to_a_file_inside_the_root_is_sent_as_a_copy(case):
    (case / "main.py").write_text("print(1)\n")
    (case / "real.txt").write_text("data\n")
    os.symlink(case / "real.txt", case / "alias.txt")
    driver = _FakeDriver()
    _call(driver, case)
    assert _sent(driver)["alias.txt"] == b"data\n"


# The refusals, each naming the file, before any run.


def test_a_missing_entry_is_refused(case):
    assert "'main.py' does not exist" in str(_refused(case))


def test_a_directory_entry_is_refused(case):
    (case / "pkg").mkdir()
    assert "is not a file" in str(_refused(case, "pkg"))


def test_an_entry_out_of_the_root_is_refused(case, tmp_path):
    outside = tmp_path / "outside.py"
    outside.write_text("print(1)\n")
    for candidate in (str(outside), "../outside.py", "sub/../../outside.py"):
        assert "outside the tool's permitted root" in str(_refused(case, candidate))


def test_an_entry_linked_out_of_the_root_is_refused(case, tmp_path):
    outside = tmp_path / "outside.py"
    outside.write_text("print(1)\n")
    os.symlink(outside, case / "main.py")
    assert "outside the tool's permitted root" in str(_refused(case))


def test_a_link_out_of_the_root_anywhere_in_it_is_refused(case, tmp_path):
    (case / "main.py").write_text("print(1)\n")
    secret = tmp_path / "secret.txt"
    secret.write_text("host secret\n")
    (case / "data").mkdir()
    os.symlink(secret, case / "data" / "leak.txt")
    error = _refused(case)
    assert "'data/leak.txt'" in str(error)
    assert "outside the tool's permitted root" in str(error)


def test_a_link_to_a_directory_is_refused(case):
    (case / "main.py").write_text("print(1)\n")
    (case / "real").mkdir()
    os.symlink(case / "real", case / "linked")
    error = _refused(case)
    assert "'linked'" in str(error)
    assert "link to a directory" in str(error)


def test_a_broken_link_is_refused(case):
    (case / "main.py").write_text("print(1)\n")
    os.symlink(case / "gone.txt", case / "dangling.txt")
    assert "'dangling.txt' does not exist" in str(_refused(case))


def test_a_special_file_is_refused(case):
    (case / "main.py").write_text("print(1)\n")
    os.mkfifo(case / "pipe")
    assert "'pipe' is not a file" in str(_refused(case))


def test_a_file_name_that_is_not_utf8_is_refused(case):
    (case / "main.py").write_text("print(1)\n")
    os.close(os.open(os.fsencode(case) + b"/bad\xff.txt", os.O_CREAT | os.O_WRONLY))
    assert "not UTF-8" in str(_refused(case))


def test_an_unreadable_directory_is_refused(case):
    if os.geteuid() == 0:
        pytest.skip("root reads every directory")
    (case / "main.py").write_text("print(1)\n")
    locked = case / "locked"
    locked.mkdir()
    locked.chmod(0)
    try:
        error = _refused(case)
    finally:
        locked.chmod(0o755)
    assert "'locked'" in str(error)


def test_files_past_the_request_cap_are_refused_naming_the_one_that_overflows(
    case, compute
):
    compute(request_bytes=1000)
    (case / "main.py").write_text("print(1)\n")
    (case / "zbig.bin").write_bytes(b"x" * 2000)
    error = _refused(case)
    assert "'zbig.bin'" in str(error)
    assert "at most 1000 bytes together." in str(error)
    assert "limits." not in str(error)


def test_a_file_the_capability_bag_does_not_grant_is_refused(case, tmp_path):
    (case / "main.py").write_text("print(1)\n")
    bag = CapabilityBag.from_grants(
        tools=["code_execution"], path_prefixes=[str(tmp_path / "elsewhere")]
    )
    with pytest.raises(ToolInvocationError) as caught:
        _call(
            None,
            case,
            manager=SecurityManager(LocalWorkspace()).with_capability_bag(bag),
        )
    assert caught.value.kind is ToolInvocationError.Kind.CAPABILITY_DENIED


def test_a_nul_in_the_path_is_refused_by_the_schema():
    with pytest.raises(ValidationError):
        RunPythonInput(file="a\0.py")


# The result mapping, in-process.


def test_the_driver_result_is_the_run(case):
    (case / "main.py").write_text("print(1)\n")
    result = _call(
        _FakeDriver(result=_result(_driver_value(3, "out\n", "err\n"))), case
    )
    assert (result.exit_code, result.stdout, result.stderr) == (3, "out\n", "err\n")
    assert result.timed_out is False
    assert result.render().startswith("Python run (exit 3):")


@pytest.mark.parametrize(
    "value",
    [
        None,
        0,
        {"exit_code": 0},
        {**_driver_value(), "extra": 1},
        _driver_value(exit_code=True),
        _driver_value(exit_code="0"),
        _driver_value(stdout=None),
        _driver_value(stderr=5),
    ],
)
def test_an_ill_typed_result_has_no_exit_code(case, value):
    (case / "main.py").write_text("print(1)\n")
    result = _call(_FakeDriver(result=_result(value, stderr="child noise")), case)
    assert result.exit_code is None
    assert result.timed_out is False
    assert "expected shape" in result.stderr
    assert "child noise" in result.stderr
    assert "(no exit code)" in result.render()


def test_a_raise_in_the_child_has_no_exit_code_and_carries_its_text(case):
    (case / "main.py").write_text("print(1)\n")
    raised = RaisedInChild("MemoryError", "out of memory")
    result = _call(_FakeDriver(result=_result(raised=raised)), case)
    assert result.exit_code is None
    assert "MemoryError: out of memory" in result.stderr


def test_a_wall_trip_is_timed_out(case):
    (case / "main.py").write_text("print(1)\n")
    error = ResourceBoundExceededError(
        "wall", bound=Bound.WALL, limit=3.0, stdout="", stderr="warn"
    )
    result = _call(_FakeDriver(error=error), case)
    assert (result.exit_code, result.timed_out) == (None, True)
    assert result.stdout == ""
    assert result.stderr.startswith("warn\n")
    assert "3.0 seconds" in result.stderr
    assert result.render().startswith("Python run (timed out):")


@pytest.mark.parametrize("bound", [Bound.CPU, Bound.MEMORY, Bound.OUTPUT])
def test_another_bound_propagates(case, bound):
    (case / "main.py").write_text("print(1)\n")
    error = ResourceBoundExceededError("bound", bound=bound, limit=1.0)
    with pytest.raises(ResourceBoundExceededError) as caught:
        _call(_FakeDriver(error=error), case)
    assert caught.value is error


def test_a_worker_failure_propagates(case):
    (case / "main.py").write_text("print(1)\n")
    error = SandboxWorkerError("the child died")
    with pytest.raises(SandboxWorkerError) as caught:
        _call(_FakeDriver(error=error), case)
    assert caught.value is error


def test_the_parent_caps_each_stream(case):
    (case / "main.py").write_text("print(1)\n")
    huge = "x" * (REPORT_CAP_CHARS * 2) + "END"
    result = _call(_FakeDriver(result=_result(_driver_value(0, huge, huge))), case)
    for text in (result.stdout, result.stderr):
        assert text.startswith(TRUNCATED)
        assert text.endswith("END")
        assert len(text) == len(TRUNCATED) + REPORT_CAP_CHARS


def test_the_result_holds_its_invariant():
    with pytest.raises(ValidationError):
        PythonRunResult(exit_code=0, stdout="", stderr="", timed_out=True)


# The real isolated child, through the executor.


def _executor(case: Path, *, wall_seconds: float = WALL) -> ToolExecutor:
    bag = CapabilityBag.from_grants(tools=["code_execution"], path_prefixes=[str(case)])
    registry = ToolRegistry()
    registry.register_tool(RunPythonTool(case, wall_seconds=wall_seconds))
    return ToolExecutor(
        registry, SecurityManager(LocalWorkspace()).with_capability_bag(bag)
    )


def _run(
    case: Path, file: str = "main.py", *, wall_seconds: float = WALL
) -> tuple[str, str]:
    """The status of the run and its whole observation."""
    text = asyncio.run(
        asyncio.wait_for(
            dispatch_one(
                _executor(case, wall_seconds=wall_seconds), "run_python", {"file": file}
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
    def test_a_clean_run_exits_0_with_its_output(self, case):
        (case / "main.py").write_text(
            "import sys\nprint('hello')\nprint('oops', file=sys.stderr)\n"
        )
        status, text = _run(case)
        assert status == "exit 0"
        assert "STDOUT:\nhello\n" in text
        assert "STDERR:\noops\n" in text

    def test_sys_exit_codes_are_honored(self, case):
        (case / "main.py").write_text("import sys\nprint('before')\nsys.exit(3)\n")
        status, text = _run(case)
        assert status == "exit 3"
        assert "before" in text

    def test_sys_exit_with_a_message_exits_1_and_prints_it(self, case):
        (case / "main.py").write_text("import sys\nsys.exit('bad input')\n")
        status, text = _run(case)
        assert status == "exit 1"
        assert "STDERR:\nbad input" in text

    def test_an_uncaught_exception_exits_1_with_its_traceback(self, case):
        (case / "main.py").write_text("def f():\n    raise ValueError('boom')\n\nf()\n")
        status, text = _run(case)
        assert status == "exit 1"
        assert "Traceback (most recent call last):" in text
        assert 'main.py", line 4' in text
        assert "ValueError: boom" in text
        assert "runpy" not in text

    def test_a_syntax_error_exits_1_naming_the_line(self, case):
        (case / "main.py").write_text("x = 1\ndef f(:\n")
        status, text = _run(case)
        assert status == "exit 1"
        assert "SyntaxError" in text
        assert "line 2" in text

    def test_the_entry_runs_as_main_and_imports_its_siblings(self, case):
        (case / "helper.py").write_text("def add(a, b):\n    return a + b\n")
        (case / "main.py").write_text(
            "from helper import add\n"
            "if __name__ == '__main__':\n"
            "    print('sum', add(2, 3))\n"
        )
        status, text = _run(case)
        assert status == "exit 0", text
        assert "sum 5" in text

    def test_an_entry_in_a_subdirectory_imports_from_its_own_directory(self, case):
        (case / "src").mkdir()
        (case / "src" / "util.py").write_text("NAME = 'util'\n")
        (case / "src" / "app.py").write_text("import util\nprint(util.NAME)\n")
        status, text = _run(case, "src/app.py")
        assert status == "exit 0", text
        assert "STDOUT:\nutil\n" in text

    def test_a_data_file_of_the_root_is_readable(self, case):
        (case / "data").mkdir()
        (case / "data" / "input.txt").write_text("3\n4\n")
        (case / "blob.bin").write_bytes(bytes(range(256)))
        (case / "main.py").write_text(
            "nums = [int(n) for n in open('data/input.txt')]\n"
            "print(sum(nums), len(open('blob.bin', 'rb').read()))\n"
        )
        status, text = _run(case)
        assert status == "exit 0", text
        assert "STDOUT:\n7 256\n" in text

    def test_standard_input_reads_as_empty(self, case):
        (case / "main.py").write_text(
            "try:\n    input()\nexcept EOFError:\n    print('no input')\n"
        )
        status, text = _run(case)
        assert status == "exit 0", text
        assert "no input" in text

    def test_the_output_is_capped_keeping_its_tail(self, case):
        (case / "main.py").write_text(
            f"print('HEAD' + 'y' * {2 * REPORT_CAP_CHARS} + 'TAIL')\n"
        )
        status, text = _run(case)
        assert status == "exit 0"
        assert TRUNCATED in text
        assert "TAIL" in text
        assert "HEAD" not in text
        assert len(text) < 2 * REPORT_CAP_CHARS

    def test_an_infinite_loop_times_out_at_the_wall(self, case):
        (case / "main.py").write_text("while True:\n    pass\n")
        status, text = _run(case, wall_seconds=3)
        assert status == "timed out"
        assert "3.0 seconds" in text

    def test_a_run_stopped_at_the_wall_keeps_only_what_it_wrote_to_its_descriptors(
        self, case
    ):
        (case / "main.py").write_text(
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
        status, text = _run(case, wall_seconds=3)
        assert status == "timed out"
        assert "STDOUT:\n\n\nSTDERR:\ndescriptor one\ndescriptor two\n\n" in text
        assert text.endswith("the code may contain an infinite loop.")
        assert "printed" not in text
        assert "warned" not in text

    def test_the_run_cannot_change_the_files_of_the_root(self, case):
        original = case / "data.txt"
        original.write_text("original\n")
        (case / "main.py").write_text(
            "import errno\n"
            "open('data.txt', 'w').write('changed\\n')\n"
            "print('copy now', open('data.txt').read().strip())\n"
            "try:\n"
            f"    open({str(original)!r}, 'w').write('changed\\n')\n"
            "except OSError as exc:\n"
            "    print('original denied', exc.errno == errno.EACCES)\n"
        )
        status, text = _run(case)
        assert status == "exit 0", text
        assert "copy now changed" in text
        assert "original denied True" in text
        assert original.read_text() == "original\n"
        assert sorted(p.name for p in case.iterdir()) == ["data.txt", "main.py"]

    def test_a_traceback_names_each_file_by_its_path_in_the_root(self, case):
        (case / "solution.py").write_text(
            "def check(x):\n    if x < 0:\n        raise ValueError('negative')\n"
        )
        (case / "main.py").write_text("from solution import check\n\ncheck(-1)\n")
        status, text = _run(case)
        assert status == "exit 1", text
        assert 'File "main.py", line 3, in <module>' in text
        assert 'File "solution.py", line 3, in check' in text
        assert "fairlib-bounded" not in text
        assert "/run/" not in text

    def test_a_syntax_error_in_an_imported_module_names_its_path_in_the_root(
        self, case
    ):
        (case / "pkg").mkdir()
        (case / "pkg" / "broken.py").write_text("def f(:\n    pass\n")
        (case / "main.py").write_text("import pkg.broken\n")
        status, text = _run(case)
        assert status == "exit 1", text
        assert 'File "pkg/broken.py", line 1' in text
        assert "fairlib-bounded" not in text

    def test_the_run_directory_reads_as_the_root_in_both_streams(self, case):
        (case / "main.py").write_text(
            "import os\nimport warnings\n"
            "print(__file__, os.getcwd())\n"
            "warnings.warn('careful')\n"
        )
        status, text = _run(case)
        assert status == "exit 0", text
        assert "STDOUT:\nmain.py .\n" in text
        assert "main.py:4: UserWarning: careful" in text
        assert "fairlib-bounded" not in text

    def test_text_that_only_looks_like_a_run_path_is_kept(self, case):
        (case / "main.py").write_text(
            "print('/tmp/run/solution.py and run/solution.py')\n"
        )
        status, text = _run(case)
        assert status == "exit 0", text
        assert "STDOUT:\n/tmp/run/solution.py and run/solution.py\n" in text


_MEMORY_BOUND = 512 * 1024 * 1024


def _driver_arguments(source: str) -> dict[str, JsonValue]:
    return {
        "files": {"main.py": base64.b64encode(source.encode()).decode("ascii")},
        "entry": "main.py",
    }


@linux_only
@supported_host_only
@pytest.mark.usefixtures("work_root")
class TestAMemoryErrorInTheScript:
    """A MemoryError in the script is the run's, never an exit code."""

    def test_under_a_memory_bound_it_is_the_memory_bound(self):
        bounds = ComputeBounds(memory_bytes=_MEMORY_BOUND, wall_seconds=WALL)
        with pytest.raises(ResourceBoundExceededError) as caught:
            asyncio.run(
                SecurityManager(LocalWorkspace()).arun_bounded(
                    rpt._SCRIPT_DRIVER,
                    _driver_arguments("held = bytearray(2 * 1024**3)\n"),
                    bounds=bounds,
                    required=IsolationLevel.ISOLATED,
                    tool_name="run_python",
                )
            )
        assert caught.value.bound is Bound.MEMORY
        assert caught.value.limit == _MEMORY_BOUND

    def test_with_no_memory_bound_it_is_a_raise_with_no_exit_code(self):
        result = asyncio.run(
            SecurityManager(LocalWorkspace()).arun_bounded(
                rpt._SCRIPT_DRIVER,
                _driver_arguments("held = bytearray(2**60)\n"),
                bounds=ComputeBounds(wall_seconds=WALL),
                required=IsolationLevel.ISOLATED,
                tool_name="run_python",
            )
        )
        assert result.isolation is IsolationLevel.ISOLATED
        assert result.raised is not None
        assert result.raised.type_name == "MemoryError"
        outcome = rpt._outcome(result)
        assert (outcome.exit_code, outcome.timed_out) == (None, False)
        assert "MemoryError" in outcome.stderr

    def test_through_the_executor_under_the_settings_bound_the_run_is_exhausted(
        self, case, compute
    ):
        compute(memory_bytes=_MEMORY_BOUND, wall_seconds=120)
        (case / "main.py").write_text("held = bytearray(2 * 1024**3)\n")
        with pytest.raises(ResourceExhaustedError) as caught:
            asyncio.run(
                dispatch_one(_executor(case), "run_python", {"file": "main.py"})
            )
        assert caught.value.bound is Bound.MEMORY
        assert caught.value.tool_name == "run_python"


# The run goes through the driver the executor builds for the call from its manager.


def _driven(
    case: Path, manager: SecurityManager, file: str = "main.py"
) -> tuple[str, list[BoundedRunEvent]]:
    """One dispatch through manager: the status of the run and the runs it recorded."""
    seen: list[BoundedRunEvent] = []
    bus = AgentEventBus()
    bus.subscribe(BoundedRunEvent, seen.append)
    manager.bind_event_bus(bus)
    registry = ToolRegistry()
    registry.register_tool(RunPythonTool(case, wall_seconds=WALL))
    text = asyncio.run(
        asyncio.wait_for(
            dispatch_one(ToolExecutor(registry, manager), "run_python", {"file": file}),
            2 * WALL,
        )
    )
    match = _STATUS.search(text)
    assert match is not None, text
    return match.group("status"), seen


_SLEEPS = "import time\ntime.sleep(600)\n"


@linux_only
@supported_host_only
@pytest.mark.usefixtures("work_root")
class TestTheRunGoesThroughTheCallsDriver:
    def test_a_run_is_one_event_named_for_the_tool(self, case):
        (case / "main.py").write_text("print('hello')\n")
        status, seen = _driven(case, SecurityManager(LocalWorkspace()))
        assert status == "exit 0"
        (event,) = seen
        assert event.outcome is BoundedRunEvent.Outcome.COMPLETED
        assert event.entry_point == rpt._SCRIPT_DRIVER
        assert event.tool_name == "run_python"
        assert event.required is IsolationLevel.ISOLATED
        assert event.achieved is IsolationLevel.ISOLATED
        assert event.bounds.wall_seconds == WALL

    def test_the_managers_ceiling_bounds_the_run(self, case):
        (case / "main.py").write_text(_SLEEPS)
        manager = SecurityManager(
            LocalWorkspace(), compute_bounds=ComputeBounds(wall_seconds=1)
        )
        status, seen = _driven(case, manager)
        assert status == "timed out"
        (event,) = seen
        assert event.outcome is BoundedRunEvent.Outcome.BOUND_TRIPPED
        assert event.bound is Bound.WALL
        assert event.bounds.wall_seconds == 1

    def test_an_entry_named_for_it_on_the_manager_bounds_the_run(self, case):
        (case / "main.py").write_text(_SLEEPS)
        manager = SecurityManager(
            LocalWorkspace(),
            bounded_tools={"run_python": ComputeBounds(wall_seconds=1)},
        )
        status, seen = _driven(case, manager)
        assert status == "timed out"
        (event,) = seen
        assert event.bound is Bound.WALL
        assert event.bounds.wall_seconds == 1

    def test_a_settings_entry_bounds_it_under_a_manager_from_settings(
        self, case, compute
    ):
        compute(tools={"run_python": ComputeToolLimits(wall_seconds=1)})
        (case / "main.py").write_text(_SLEEPS)
        manager = SecurityManager.from_settings(config_mod.settings, LocalWorkspace())
        status, seen = _driven(case, manager)
        assert status == "timed out"
        (event,) = seen
        assert event.bound is Bound.WALL
        assert event.bounds.wall_seconds == 1
