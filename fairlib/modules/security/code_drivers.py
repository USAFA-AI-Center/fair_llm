# <NOT_REVIEWED>
# fairlib/modules/security/code_drivers.py
"""The drivers fairlib's code tools run inside an isolated child, and their helpers.

RunPythonTool runs run_script, and CodeExecutionTool runs run_tests, through
the run_entry_point of its call's workspace at IsolationLevel.ISOLATED. A driver is
fairlib's own code, registered with bounded_entry_point; the files it runs
are the model's. Before it writes anything it reads the level
it runs at (current_isolation), and refuses below IsolationLevel.ISOLATED, so
anywhere but in a child at that level it runs nothing.

The helpers are shared by the tools and the drivers: tail keeps the end of a
captured stream, the cap a tool's report and its driver both apply;
copy_files writes the files of the tool's root into the child's own run
directory; relative_paths rewrites that directory out of the captured
output, so the files read by their paths relative to the root. OutcomeCounter
is the pytest plugin run_tests counts the test outcomes with.
"""

import base64
import contextlib
import io
import os
import sys
import traceback
from typing import Any, Mapping

from fairlib.core.errors import SandboxUnavailableError
from fairlib.core.limits import exact_isinstance, exception_text, exception_type_name
from fairlib.core.sandbox import IsolationLevel, JsonValue, bounded_entry_point
from fairlib.core.security_context import current_isolation

__all__ = [
    "RAISED_TEXT_CHARS",
    "REPORT_CAP_CHARS",
    "TRUNCATED",
    "OutcomeCounter",
    "copy_files",
    "relative_paths",
    "run_script",
    "run_tests",
    "tail",
]

REPORT_CAP_CHARS = 64 * 1024
"""The most characters of each captured stream a code tool's report keeps,
its driver's cap and its own alike: the tail is kept, where a run's summary
and its traceback are."""

TRUNCATED = "[... earlier output truncated ...]\n"
"""The mark that leads a stream tail cut."""

RAISED_TEXT_CHARS = 4000
"""The most characters of an exception raised in the child a code tool's
report shows."""

_MEMORY_ERROR_LEAD = "pytest's run raised MemoryError; pytest's report:\n"
"""The lead of the MemoryError run_tests raises when pytest's run raised one."""

_MEMORY_REPORT_CHARS = RAISED_TEXT_CHARS - len(_MEMORY_ERROR_LEAD) - len(TRUNCATED)
"""The most characters of pytest's report run_tests's MemoryError carries:
its tail, where pytest puts its summary, sized so the whole message fits
RAISED_TEXT_CHARS and the report shows it uncut."""

_RUN_DIRECTORY = "run"
_CASE_DIRECTORY = "case"


def tail(text: str, cap: int = REPORT_CAP_CHARS) -> str:
    """text with only its last cap characters, led by TRUNCATED when cut."""
    if len(text) <= cap:
        return text
    return TRUNCATED + text[-cap:]


def copy_files(files: Mapping[str, str], directory: str) -> None:
    """Write each file of files under directory, keeping its relative path.

    files maps each root-relative path, with / as its separator, to the
    file's bytes as base64 text, as RootedCodeTool sends them.
    """
    for name, data in files.items():
        path = os.path.join(directory, *name.split("/"))
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as handle:
            handle.write(base64.b64decode(data))


def relative_paths(text: str, directory: str) -> str:
    """text with directory rewritten so the files in it read by their relative paths.

    Every occurrence of directory followed by a separator is removed, so a
    traceback's /tmp/.../run/solution.py reads solution.py, and the bare
    directory reads as '.'. The model can pass those paths back to its
    tools; the child's own directory is a path no tool of the agent's can
    reach. Only that exact directory, a temporary path of the child's own,
    is rewritten, so other text that resembles a path is left as written.
    """
    return text.replace(directory + os.sep, "").replace(directory, ".")


def _refuse_below_isolated() -> None:
    """Raise SandboxUnavailableError unless this process runs at the isolated level."""
    level = current_isolation()
    if level is not IsolationLevel.ISOLATED:
        shown = "no level" if level is None else f"the {level.value} level"
        raise SandboxUnavailableError(
            "A code tool's driver runs only in a child at the isolated level, and "
            f"this process runs at {shown}. Nothing was run.",
            required=IsolationLevel.ISOLATED,
            available=(),
        )


def _exit_code(given: object) -> int:
    """The exit code a SystemExit carrying given ends a run with, as the interpreter sets it.

    None is 0 and an int is itself; anything else is printed to standard
    error and is 1.
    """
    if given is None:
        return 0
    if isinstance(given, int):
        return int(given)
    sys.stderr.write(f"{given}\n")
    return 1


def _print_traceback(exc: BaseException, path: str) -> None:
    """Print the traceback of exc to standard error from the first frame in path on.

    It renders the script's own exception as the interpreter would, in the
    confined child the script runs in, so the frames of the driver and of
    runpy above the script are left out. An exception with no frame in
    path, such as a SyntaxError in it, prints without a stack.
    """
    frames = exc.__traceback__
    while frames is not None and frames.tb_frame.f_code.co_filename != path:
        frames = frames.tb_next
    traceback.print_exception(type(exc), exc, frames)


@bounded_entry_point
def run_script(files: Mapping[str, str], entry: str) -> dict[str, JsonValue]:
    """Run the file entry of files as python <entry> would, and return how it ended.

    Refused with SandboxUnavailableError, before anything is written, when
    this process does not run at the isolated level. files maps each
    root-relative path to the file's bytes as base64 text, and entry is the
    root-relative path of the file to run. Every file is written into a run
    subdirectory of the working directory, keeping the relative paths, so
    nothing is left at the top level, where files come back as artifacts.
    The entry runs there as __main__, with the run directory as the working
    directory, the entry's own directory first on sys.path, sys.argv
    holding the entry's path, and an empty standard input.

    The result holds exit_code, stdout and stderr. The entry's standard
    output and error are captured in this process, the run directory
    rewritten out of them as relative_paths does, and their tails kept. A
    SystemExit sets the exit code as the interpreter would (None is 0, an
    int is itself, anything else is printed to standard error and is 1),
    and any other exception prints its traceback, from the entry's first
    frame on, and is 1. A MemoryError is not caught, so the run's memory
    bound, not the entry, is what the worker reports.
    """
    _refuse_below_isolated()
    import runpy

    run_dir = os.path.join(os.getcwd(), _RUN_DIRECTORY)
    os.mkdir(run_dir)
    copy_files(files, run_dir)
    path = os.path.join(run_dir, *entry.split("/"))
    os.chdir(run_dir)
    sys.path.insert(0, os.path.dirname(path))
    sys.argv = [entry]
    sys.stdin = io.StringIO("")

    out = io.StringIO()
    err = io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        try:
            runpy.run_path(path, run_name="__main__")
            code = 0
        except SystemExit as exc:
            code = _exit_code(exc.code)
        except MemoryError:
            raise
        except BaseException as exc:
            _print_traceback(exc, path)
            code = 1
    return {
        "exit_code": code,
        "stdout": tail(relative_paths(out.getvalue(), run_dir)),
        "stderr": tail(relative_paths(err.getvalue(), run_dir)),
    }


class OutcomeCounter:
    """The pytest plugin run_tests counts the outcomes of a run with.

    It counts each collected test item once, by its node id, however many
    reports the item makes (pytest reports each subtest as a call report of
    its item). An item passes only when it has a passing call report and no
    failed or skipped report in any phase; an item with a failed report is
    failed (a failing subtest fails its item), and one with a skipped
    report or an expected failure, and none failed, is skipped. A
    collection error counts as one failure. It also notes a MemoryError
    raised in any test phase, during collection, or in pytest itself, which
    pytest would otherwise report as a failure or an internal error.
    """

    def __init__(self) -> None:
        self.collected = 0
        self.collection_failures = 0
        self.called: set[str] = set()
        self.failed_ids: set[str] = set()
        self.skipped_ids: set[str] = set()
        self.memory_error = False

    def _note(self, call: Any) -> None:
        if call.excinfo is not None and exact_isinstance(
            call.excinfo.value, MemoryError
        ):
            self.memory_error = True

    def pytest_runtest_makereport(self, item: Any, call: Any) -> None:
        self._note(call)

    def pytest_exception_interact(self, node: Any, call: Any, report: Any) -> None:
        self._note(call)

    def pytest_internalerror(self, excrepr: Any, excinfo: Any) -> None:
        if exact_isinstance(excinfo.value, MemoryError):
            self.memory_error = True

    def pytest_collection_finish(self, session: Any) -> None:
        self.collected = len(session.items)

    def pytest_collectreport(self, report: Any) -> None:
        if report.failed:
            self.collection_failures += 1

    def pytest_runtest_logreport(self, report: Any) -> None:
        if hasattr(report, "wasxfail"):
            self.skipped_ids.add(report.nodeid)
        elif report.failed:
            self.failed_ids.add(report.nodeid)
        elif report.skipped:
            self.skipped_ids.add(report.nodeid)
        elif report.when == "call" and report.passed:
            self.called.add(report.nodeid)

    def counts(self) -> dict[str, int]:
        """The run's counts: collected, passed, failed and skipped items."""
        skipped = self.skipped_ids - self.failed_ids
        passed = self.called - self.failed_ids - skipped
        return {
            "collected": self.collected,
            "passed": len(passed),
            "failed": len(self.failed_ids) + self.collection_failures,
            "skipped": len(skipped),
        }


@bounded_entry_point
def run_tests(files: Mapping[str, str], test_file: str) -> dict[str, JsonValue]:
    """Run the test module test_file of files as python -m pytest would, and return how it ended.

    Refused with SandboxUnavailableError, before anything is written, when
    this process does not run at the isolated level. files maps each
    root-relative path to the file's bytes as base64 text, and test_file is
    the root-relative path of the test module. It first sets the run up: it
    writes the files as copies into a case directory under a run
    subdirectory of the working directory (so nothing is left at the top
    level, where files come back as artifacts), keeping their relative
    paths, writes an empty pytest.ini beside the case directory, makes the
    case directory the working directory and the first entry of sys.path,
    turns plugin autoloading off and imports pytest. A failure there, before
    any code of the root runs, returns only a setup_error, the failure's
    type and message; a MemoryError there is not caught.

    Then it runs pytest.main in this process on the test module, named by
    its path in the case directory so no file name reads as an option, with
    the cache plugin off, the ini file pinned to its own empty one, and the
    rootdir and the conftest cutoff pinned to the case directory, so no ini
    file of the root or above it can redirect the run. An OutcomeCounter
    passed to pytest.main counts the outcomes. The result holds exit_code,
    report (pytest's standard output), stderr and the counts; both texts
    are captured in this process, the case directory rewritten out of them
    as relative_paths does, and their tails kept. When a test, the
    collection or pytest itself raised MemoryError, it raises MemoryError
    after pytest.main returns instead, its message carrying the tail of
    pytest's report that fits RAISED_TEXT_CHARS. No step catches a
    MemoryError, so the run's memory bound, not the tests or the set-up, is
    what the worker reports.
    """
    _refuse_below_isolated()
    try:
        run_dir = os.path.join(os.getcwd(), _RUN_DIRECTORY)
        case_dir = os.path.join(run_dir, _CASE_DIRECTORY)
        os.mkdir(run_dir)
        os.mkdir(case_dir)
        copy_files(files, case_dir)
        ini = os.path.join(run_dir, "pytest.ini")
        with open(ini, "w", encoding="utf-8") as handle:
            handle.write("")
        os.chdir(case_dir)
        os.environ["PYTEST_DISABLE_PLUGIN_AUTOLOAD"] = "1"
        sys.path.insert(0, case_dir)
        import pytest
    except MemoryError:
        raise
    except BaseException as exc:
        return {
            "setup_error": tail(f"{exception_type_name(exc)}: {exception_text(exc)}")
        }

    counter = OutcomeCounter()
    out = io.StringIO()
    err = io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = pytest.main(
            [
                "-q",
                "-p",
                "no:cacheprovider",
                "-c",
                ini,
                "--rootdir",
                case_dir,
                "--confcutdir",
                case_dir,
                os.path.join(case_dir, *test_file.split("/")),
            ],
            plugins=[counter],
        )
    if counter.memory_error:
        raise MemoryError(
            _MEMORY_ERROR_LEAD
            + tail(relative_paths(out.getvalue(), case_dir), _MEMORY_REPORT_CHARS)
        )
    return {
        "exit_code": int(code),
        "report": tail(relative_paths(out.getvalue(), case_dir)),
        "stderr": tail(relative_paths(err.getvalue(), case_dir)),
        **counter.counts(),
    }
