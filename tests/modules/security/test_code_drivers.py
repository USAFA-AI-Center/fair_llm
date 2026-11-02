# <NOT_REVIEWED>
"""The code tools' driver runs only in a confined child and keeps every step of a run.

The helpers are plain functions, tested as such. run_script is called in
this process with current_isolation patched to answer the isolated level, so
its steps can be read directly; the pytest process runs at no level, so
unpatched it refuses here, and through a bounded child it refuses there, before
it writes anything.
"""

from __future__ import annotations

import base64
import contextvars
import io
import os
import sys
from pathlib import Path
from typing import Any, Callable, Mapping

import pytest

from fairlib.core.errors import SandboxUnavailableError
from fairlib.core.sandbox import ComputeBounds, IsolationLevel, is_bounded_entry_point
from fairlib.core.security_context import _bind_isolation
from fairlib.modules.security import code_drivers, code_run
from fairlib.modules.security.code_drivers import (
    REPORT_CAP_CHARS,
    TRUNCATED,
    copy_files,
    relative_paths,
    run_script,
    tail,
)
from fairlib.modules.security.local_workspace import LocalWorkspace
from tests.modules.conftest import PATIENCE_SECONDS, linux_only, run_named

_SCRIPT_DRIVER = "fairlib.modules.security.code_drivers:run_script"


def _files(**sources: str) -> dict[str, str]:
    """A files argument of Python files: each module name (a double underscore
    for a slash) as a root-relative .py path, mapped to its text as base64."""
    return {
        name.replace("__", "/") + ".py": base64.b64encode(text.encode("utf-8")).decode(
            "ascii"
        )
        for name, text in sources.items()
    }


# The helpers.


def test_a_text_within_the_cap_is_kept_whole() -> None:
    assert tail("short") == "short"
    exact = "x" * REPORT_CAP_CHARS
    assert tail(exact) == exact


def test_a_text_past_the_cap_keeps_its_tail_marked() -> None:
    text = "HEAD" + "y" * REPORT_CAP_CHARS + "END"
    kept = tail(text)
    assert kept.startswith(TRUNCATED)
    assert kept.endswith("END")
    assert "HEAD" not in kept
    assert len(kept) == len(TRUNCATED) + REPORT_CAP_CHARS


def test_the_cap_can_be_given() -> None:
    assert tail("abcdef", 3) == TRUNCATED + "def"
    assert tail("abc", 3) == "abc"


def test_copy_files_writes_each_file_under_its_relative_path(tmp_path: Path) -> None:
    files = {
        "main.py": base64.b64encode(b"print(1)\n").decode("ascii"),
        "pkg/sub/data.bin": base64.b64encode(bytes(range(256))).decode("ascii"),
    }
    copy_files(files, str(tmp_path))
    assert (tmp_path / "main.py").read_bytes() == b"print(1)\n"
    assert (tmp_path / "pkg" / "sub" / "data.bin").read_bytes() == bytes(range(256))


def test_relative_paths_rewrites_only_the_directory_given() -> None:
    directory = "/tmp/fairlib-bounded-x/run"
    text = (
        f'File "{directory}/main.py", line 1\n'
        f"cwd {directory}\n"
        "/tmp/run/solution.py and run/solution.py\n"
    )
    assert relative_paths(text, directory) == (
        'File "main.py", line 1\ncwd .\n/tmp/run/solution.py and run/solution.py\n'
    )


# run_script, called in this process.


def test_the_driver_is_a_registered_entry_point() -> None:
    assert is_bounded_entry_point(run_script)


def test_unconfined_it_refuses_and_writes_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    argv = list(sys.argv)
    with pytest.raises(SandboxUnavailableError) as caught:
        run_script(_files(main="open('ran.txt', 'w').write('ran')\n"), "main.py")
    assert caught.value.required is IsolationLevel.ISOLATED
    assert "Nothing was run" in str(caught.value)
    assert list(tmp_path.iterdir()) == []
    assert os.getcwd() == str(tmp_path)
    assert sys.argv == argv


def _isolated() -> IsolationLevel:
    return IsolationLevel.ISOLATED


class TestADriverReadsItsLevel:
    """A driver refuses by the level it runs at, and reads nothing of the kernel."""

    @pytest.mark.parametrize("driver", [run_script, code_drivers.run_tests])
    def test_it_runs_at_the_isolated_level_in_an_unconfined_process(
        self, driver: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.chdir(tmp_path)
        monkeypatch.setattr(sys, "path", list(sys.path))
        monkeypatch.setattr(sys, "argv", list(sys.argv))
        monkeypatch.setattr(sys, "stdin", sys.stdin)
        monkeypatch.setenv("PYTEST_DISABLE_PLUGIN_AUTOLOAD", "")
        monkeypatch.delitem(sys.modules, "test_a", raising=False)
        source = "def test_it():\n    pass\n"

        def at_isolated() -> Mapping[str, Any]:
            _bind_isolation(IsolationLevel.ISOLATED)
            return driver(_files(test_a=source), "test_a.py")

        assert contextvars.copy_context().run(at_isolated)["exit_code"] == 0

    @pytest.mark.parametrize("driver", [run_script, code_drivers.run_tests])
    @pytest.mark.parametrize("level", [IsolationLevel.BOUNDED, None])
    def test_it_refuses_below_the_isolated_level_with_nothing_written(
        self,
        driver: Any,
        level: Any,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.chdir(tmp_path)

        def below() -> None:
            if level is not None:
                _bind_isolation(level)
            driver(_files(main="print('ran')"), "main.py")

        with pytest.raises(SandboxUnavailableError, match="isolated level"):
            contextvars.copy_context().run(below)
        assert list(tmp_path.iterdir()) == []

    def test_neither_code_module_holds_a_kernel_check(self) -> None:
        for module in (code_drivers, code_run):
            assert not hasattr(module, "confinement_gap")
            assert not hasattr(module, "prctl")
            assert "security.confinement" not in Path(module.__file__).read_text()


@pytest.fixture
def confined(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Callable[..., Mapping[str, Any]]:
    """Run run_script here as if confined, restoring what it changes in this process."""
    monkeypatch.setattr(code_drivers, "current_isolation", _isolated)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.setattr(sys, "argv", list(sys.argv))
    monkeypatch.setattr(sys, "stdin", sys.stdin)

    def run(entry: str = "main.py", **sources: str) -> Mapping[str, Any]:
        return run_script(_files(**sources), entry)

    return run


def test_a_clean_run_exits_0_with_its_output(confined, tmp_path) -> None:
    result = confined(
        main="import sys\nprint('hello')\nprint('oops', file=sys.stderr)\n"
    )
    assert result == {"exit_code": 0, "stdout": "hello\n", "stderr": "oops\n"}
    run_dir = tmp_path / "run"
    assert os.getcwd() == str(run_dir)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["run"]
    assert (run_dir / "main.py").is_file()


@pytest.mark.parametrize(
    "ending, code, stderr",
    [
        ("sys.exit()", 0, ""),
        ("sys.exit(None)", 0, ""),
        ("sys.exit(3)", 3, ""),
        ("sys.exit(True)", 1, ""),
        ("sys.exit('bad input')", 1, "bad input\n"),
    ],
)
def test_system_exit_sets_the_code_as_the_interpreter_would(
    confined, ending, code, stderr
) -> None:
    result = confined(main=f"import sys\nprint('before')\n{ending}\n")
    assert result == {"exit_code": code, "stdout": "before\n", "stderr": stderr}


def test_an_exception_prints_its_traceback_from_the_entry_relative_to_the_root(
    confined,
) -> None:
    result = confined(
        main="from solution import check\n\ncheck(-1)\n",
        solution="def check(x):\n    raise ValueError('negative')\n",
    )
    assert result["exit_code"] == 1
    stderr = result["stderr"]
    assert stderr.startswith("Traceback (most recent call last):\n")
    assert 'File "main.py", line 3, in <module>' in stderr
    assert 'File "solution.py", line 2, in check' in stderr
    assert stderr.endswith("ValueError: negative\n")
    assert "runpy" not in stderr
    assert "code_drivers" not in stderr
    assert "/run/" not in stderr


def test_the_entry_runs_as_main_from_its_own_directory(confined) -> None:
    result = confined(
        "src/app.py",
        src__util="NAME = 'util'\n",
        src__app=(
            "import os, sys\nimport util\n"
            "print(__name__, util.NAME, sys.argv, os.getcwd() == os.path.abspath('.'))\n"
            "print(__file__)\n"
        ),
    )
    assert result["exit_code"] == 0, result
    assert result["stdout"] == "__main__ util ['src/app.py'] True\nsrc/app.py\n"


def test_standard_input_reads_as_empty(confined) -> None:
    result = confined(
        main="try:\n    input()\nexcept EOFError:\n    print('no input')\n"
    )
    assert result["stdout"] == "no input\n"
    assert isinstance(sys.stdin, io.StringIO)


def test_each_stream_keeps_its_tail(confined) -> None:
    result = confined(main=f"print('HEAD' + 'y' * {2 * REPORT_CAP_CHARS} + 'TAIL')\n")
    assert result["stdout"].startswith(TRUNCATED)
    assert result["stdout"].endswith("TAIL\n")
    assert len(result["stdout"]) == len(TRUNCATED) + REPORT_CAP_CHARS


def test_a_memory_error_is_not_caught(confined) -> None:
    with pytest.raises(MemoryError):
        confined(main="raise MemoryError('hungry')\n")


def test_files_that_are_not_base64_are_a_raise_before_the_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(code_drivers, "current_isolation", _isolated)
    monkeypatch.chdir(tmp_path)
    with pytest.raises(ValueError):
        run_script({"main.py": "not base64!"}, "main.py")


# run_script in a real child below the isolated level.


@linux_only
@pytest.mark.usefixtures("work_root")
def test_in_a_bounded_child_it_refuses_and_leaves_no_artifact() -> None:
    result = run_named(
        LocalWorkspace(),
        _SCRIPT_DRIVER,
        {
            "files": _files(main="open('ran.txt', 'w').write('ran')\n"),
            "entry": "main.py",
        },
        ComputeBounds(wall_seconds=PATIENCE_SECONDS),
        required=IsolationLevel.BOUNDED,
    )
    assert result.isolation is IsolationLevel.BOUNDED
    assert result.raised is not None
    assert result.raised.type_name == "SandboxUnavailableError"
    assert "isolated level" in result.raised.text
    assert dict(result.artifacts) == {}
    assert result.value is None


# run_tests, called in this process.

_TESTS_DRIVER = "fairlib.modules.security.code_drivers:run_tests"


def test_the_test_driver_is_a_registered_entry_point() -> None:
    assert is_bounded_entry_point(code_drivers.run_tests)


def test_unconfined_the_test_driver_refuses_and_writes_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("PYTEST_DISABLE_PLUGIN_AUTOLOAD", raising=False)
    path = list(sys.path)
    with pytest.raises(SandboxUnavailableError) as caught:
        code_drivers.run_tests(
            _files(solution="RAN = 1\n", test_solution="def test_x():\n    pass\n"),
            "test_solution.py",
        )
    assert caught.value.required is IsolationLevel.ISOLATED
    assert "Nothing was run" in str(caught.value)
    assert list(tmp_path.iterdir()) == []
    assert os.getcwd() == str(tmp_path)
    assert sys.path == path
    assert "PYTEST_DISABLE_PLUGIN_AUTOLOAD" not in os.environ


@linux_only
@pytest.mark.usefixtures("work_root")
def test_in_a_bounded_child_the_test_driver_refuses_and_leaves_no_artifact() -> None:
    result = run_named(
        LocalWorkspace(),
        _TESTS_DRIVER,
        {
            "files": _files(
                solution="open('ran.txt', 'w').write('ran')\n",
                test_solution="import solution\n\n\ndef test_x():\n    pass\n",
            ),
            "test_file": "test_solution.py",
        },
        ComputeBounds(wall_seconds=PATIENCE_SECONDS),
        required=IsolationLevel.BOUNDED,
    )
    assert result.isolation is IsolationLevel.BOUNDED
    assert result.raised is not None
    assert result.raised.type_name == "SandboxUnavailableError"
    assert "isolated level" in result.raised.text
    assert dict(result.artifacts) == {}
    assert result.value is None


def test_the_memory_error_report_fits_the_raised_text_a_report_shows() -> None:
    lead = code_drivers._MEMORY_ERROR_LEAD
    assert lead == "pytest's run raised MemoryError; pytest's report:\n"
    assert (
        len(lead) + len(TRUNCATED) + code_drivers._MEMORY_REPORT_CHARS
        == code_drivers.RAISED_TEXT_CHARS
    )


# OutcomeCounter, the test driver's counting plugin.


def _logreport(nodeid: str, when: str, outcome: str, **extra: Any) -> Any:
    from types import SimpleNamespace

    return SimpleNamespace(
        nodeid=nodeid,
        when=when,
        passed=outcome == "passed",
        failed=outcome == "failed",
        skipped=outcome == "skipped",
        **extra,
    )


def test_a_fresh_counter_counts_nothing() -> None:
    counter = code_drivers.OutcomeCounter()
    assert counter.counts() == {"collected": 0, "passed": 0, "failed": 0, "skipped": 0}
    assert counter.memory_error is False


def test_the_counter_counts_a_mixed_run_each_item_once() -> None:
    from types import SimpleNamespace

    counter = code_drivers.OutcomeCounter()
    counter.pytest_collectreport(SimpleNamespace(failed=True))
    counter.pytest_collection_finish(SimpleNamespace(items=[object()] * 5))
    for report in (
        _logreport("t.py::test_pass", "setup", "passed"),
        _logreport("t.py::test_pass", "call", "passed"),
        _logreport("t.py::test_pass", "teardown", "passed"),
        _logreport("t.py::test_fail", "call", "failed"),
        _logreport("t.py::test_skip", "setup", "skipped"),
        _logreport("t.py::test_xfail", "call", "skipped", wasxfail="reason"),
        _logreport("t.py::test_xpass", "call", "passed", wasxfail="reason"),
    ):
        counter.pytest_runtest_logreport(report)
    assert counter.counts() == {"collected": 5, "passed": 1, "failed": 2, "skipped": 3}


def test_the_counter_is_a_plugin_pytest_accepts() -> None:
    """pytest validates each hook against its spec when the plugin registers."""
    from _pytest.config import PytestPluginManager

    manager = PytestPluginManager()
    counter = code_drivers.OutcomeCounter()
    manager.register(counter)
    hooks = (
        manager.hook.pytest_runtest_makereport,
        manager.hook.pytest_exception_interact,
        manager.hook.pytest_internalerror,
        manager.hook.pytest_collection_finish,
        manager.hook.pytest_collectreport,
        manager.hook.pytest_runtest_logreport,
    )
    assert [
        any(impl.plugin is counter for impl in hook.get_hookimpls()) for hook in hooks
    ] == [True] * len(hooks)
