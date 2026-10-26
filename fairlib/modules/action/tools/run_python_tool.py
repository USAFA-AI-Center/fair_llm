# <NOT_REVIEWED>
# fairlib.modules.action/tools/run_python_tool.py
"""
Run-Python tool.

Runs a Python file of the tool's root as a script in an isolated child, as
python <file> would from the root. The tool itself runs in the agent's
process: it reads every file of its root there and hands the work to the
security manager's asandbox_code_execution, which runs fairlib's fixed driver
(_DRIVER below) at IsolationLevel.ISOLATED. The files reach the driver as
bindings, plain data, never spliced into the driver's source. The driver
writes them as copies in a run directory of its own, runs the entry file
there with runpy, and leaves its exit code and its captured output in its
result global, which becomes a PythonRunResult here.
"""

from typing import Annotated, Optional

from pydantic import AfterValidator, BaseModel, Field, model_validator
from pydantic_core import PydanticCustomError

from fairlib.core.errors import ResourceBoundExceededError
from fairlib.core.interfaces.tools import ToolOutput
from fairlib.core.limits import bounded
from fairlib.core.sandbox import Bound, BoundedResult
from fairlib.modules.action.tools._rooted import (
    COPY_SOURCE,
    RELATIVE_SOURCE,
    TAIL_SOURCE,
    RootedCodeTool,
    checked_relative_path,
    tail,
    wall_stop_text,
)

_RAISED_TEXT_CHARS = 4000
"""The most characters of an exception raised in the child a result shows."""

_DRIVER = (
    """
import base64
import contextlib
import io
import os
import runpy
import sys
import traceback
"""
    + TAIL_SOURCE
    + COPY_SOURCE
    + RELATIVE_SOURCE
    + """

_fairlib_run_dir = os.path.join(os.getcwd(), "run")
os.mkdir(_fairlib_run_dir)
_fairlib_copy(files, _fairlib_run_dir)
_fairlib_entry = os.path.join(_fairlib_run_dir, *entry.split("/"))
os.chdir(_fairlib_run_dir)
sys.path.insert(0, os.path.dirname(_fairlib_entry))
sys.argv = [entry]
sys.stdin = io.StringIO("")

_fairlib_out = io.StringIO()
_fairlib_err = io.StringIO()
with contextlib.redirect_stdout(_fairlib_out), contextlib.redirect_stderr(
    _fairlib_err
):
    try:
        runpy.run_path(_fairlib_entry, run_name="__main__")
        _fairlib_code = 0
    except SystemExit as _fairlib_exit:
        _fairlib_given = _fairlib_exit.code
        if _fairlib_given is None:
            _fairlib_code = 0
        elif isinstance(_fairlib_given, int):
            _fairlib_code = int(_fairlib_given)
        else:
            print(_fairlib_given, file=sys.stderr)
            _fairlib_code = 1
    except MemoryError:
        raise
    except BaseException as _fairlib_exc:
        _fairlib_tb = _fairlib_exc.__traceback__
        while (
            _fairlib_tb is not None
            and _fairlib_tb.tb_frame.f_code.co_filename != _fairlib_entry
        ):
            _fairlib_tb = _fairlib_tb.tb_next
        traceback.print_exception(type(_fairlib_exc), _fairlib_exc, _fairlib_tb)
        _fairlib_code = 1

result = {
    "exit_code": _fairlib_code,
    "stdout": _fairlib_tail(
        _fairlib_relative(_fairlib_out.getvalue(), _fairlib_run_dir)
    ),
    "stderr": _fairlib_tail(
        _fairlib_relative(_fairlib_err.getvalue(), _fairlib_run_dir)
    ),
}
"""
)
"""The fixed driver the isolated child runs: fairlib's own source text.

It reads the root's files from its files global, a mapping of each
root-relative path to the file's bytes as base64 text, and the entry file's
root-relative path from its entry global. It writes every file into a run
subdirectory of the child's working directory, keeping the relative paths
(so nothing is left at the top level, where files come back as artifacts),
and runs the entry there as python <entry> would: as __main__, with the run
directory as the working directory, the entry's own directory first on
sys.path, sys.argv holding the entry's path, and an empty standard input.
The entry's standard output and error are captured in-process, the
absolute path of the run directory in them rewritten as RELATIVE_SOURCE
does (a traceback names solution.py, as the root has it), and their tails
kept. A SystemExit sets the exit code as the interpreter would (None
is 0, an int is itself, anything else is printed to standard error and is
1), and any other exception prints its traceback, from the entry's first
frame on, and is 1. A MemoryError is not caught, so the run's memory bound,
not the entry, is what the worker reports."""

_RESULT_KEYS = frozenset({"exit_code", "stdout", "stderr"})


class RunPythonInput(BaseModel):
    """The Python file to run, within the tool's root."""

    file: Annotated[str, AfterValidator(checked_relative_path)] = Field(
        description=(
            "Path of the Python file to run, relative to the tool's root "
            "directory. It runs as a script from the root, so it can import "
            "the modules beside it and open the root's files by relative path."
        )
    )


class PythonRunResult(ToolOutput):
    """The outcome of one run: its exit code, its output, and whether it timed out.

    exit_code is the code the run exited with, as the interpreter reports
    it: 0 for a clean end, the code sys.exit was given, and 1 for an
    uncaught exception, whose traceback is in stderr. It is None when the
    run produced no exit code: the wall bound ended it (timed_out is then
    true), it raised outside the file, or it left no result of the
    driver's shape.
    """

    exit_code: Optional[int]
    stdout: str
    stderr: str
    timed_out: bool

    @model_validator(mode="after")
    def _holds_its_invariant(self) -> "PythonRunResult":
        if self.timed_out and self.exit_code is not None:
            raise PydanticCustomError(
                "python_run_result_timed_out",
                "a timed-out result has no exit code",
            )
        return self

    def render(self) -> str:
        if self.timed_out:
            status = "timed out"
        elif self.exit_code is None:
            status = "no exit code"
        else:
            status = f"exit {self.exit_code}"
        return (
            f"Python run ({status}):\nSTDOUT:\n{self.stdout}\n\nSTDERR:\n{self.stderr}"
        )


def _no_exit_code(note: str, stderr: str) -> PythonRunResult:
    """A result for a run that produced no exit code."""
    text = note if not stderr else f"{note}\n{stderr}"
    return PythonRunResult(
        exit_code=None, stdout="", stderr=tail(text), timed_out=False
    )


def _outcome(result: BoundedResult) -> PythonRunResult:
    """The result of a child run that ended on its own.

    A raise in the child, and a result global of any shape but the
    driver's own, has no exit code: the file runs in the driver's
    interpreter and can overwrite that global.
    """
    if result.raised is not None:
        return _no_exit_code(
            "The run did not finish: "
            f"{bounded(result.raised.type_name, 200)}: "
            f"{bounded(result.raised.text, _RAISED_TEXT_CHARS)}",
            result.stderr,
        )
    value = result.value
    if (
        type(value) is not dict
        or frozenset(value) != _RESULT_KEYS
        or type(value["exit_code"]) is not int
        or type(value["stdout"]) is not str
        or type(value["stderr"]) is not str
    ):
        return _no_exit_code(
            "The run left no result of the expected shape, so it has no exit code.",
            result.stderr,
        )
    return PythonRunResult(
        exit_code=value["exit_code"],
        stdout=tail(value["stdout"]),
        stderr=tail(value["stderr"]),
        timed_out=False,
    )


class RunPythonTool(RootedCodeTool):
    """Runs a Python file of its root as a script in an isolated child.

    The tool is confined to one root directory, as the rooted file tools
    are: the file to run is a path relative to it, and a path that leaves
    it, by a link included, is refused. The tool runs in the agent's
    process and reads every regular file of the root there, binary files
    included, except the __pycache__ directories, which hold the
    interpreter's bytecode cache. A link out of the root or to a directory,
    a broken link, a special file, an unreadable file and files past what
    one run may send are refused, typed and naming the path; nothing is
    skipped silently. The files reach the child through the security
    manager bound for the dispatch (the executor binds its own):
    asandbox_code_execution runs fairlib's fixed driver at
    IsolationLevel.ISOLATED, which runs on Linux x86_64 with Landlock ABI 4
    or later and seccomp. Where no manager is bound, or it cannot reach
    that level, the call raises SandboxUnavailableError.

    The child is never granted the root, by design: the driver writes the
    files as copies in the child's own run directory and runs the entry
    there, so the run can import the modules beside the entry and read the
    root's data files, and nothing it writes changes the originals.

    wall_seconds is required and greater than 0, a deliberate exception to
    fairlib's limits being off by default, for the code-running tools only:
    a run with no wall bound never returns from code that loops forever. A
    run the wall bound ended is a result with timed_out true. Every other
    failure of the run passes through as the manager raised it:
    SandboxWorkerError when the child died outside the file (os._exit in
    the file included), SandboxUnavailableError, and
    ResourceBoundExceededError for any bound but the wall.

    The output is what the interpreter's sys.stdout and sys.stderr received;
    output a program writes to the process's own descriptors is not in it.
    In both streams the files read by their paths relative to the root, as
    the model names them to its tools: the driver rewrites the absolute
    path of the child's own run directory out of them, and nothing else.
    The result is what the confined run reports, not a tamper-proof one: the
    file shares the driver's interpreter. Anything that uses multiprocessing
    fails in the child.
    """

    name = "run_python"
    description = (
        "Runs a Python file as a script in an isolated sandbox, as "
        "python <file> would from the tool's root directory, and returns its "
        "exit code, its standard output and error, and whether it timed out. "
        "file is a path relative to the root; the script can import the "
        "modules beside it and open the root's files by relative path. It "
        "runs on copies of the root's files, so nothing it writes changes "
        "them. It reads no standard input, has no network access, and cannot "
        "use multiprocessing."
    )
    input_schema = RunPythonInput
    output_schema = PythonRunResult

    async def acall(self, tool_input: RunPythonInput) -> ToolOutput:
        """Run the file as a script in an isolated child on copies of the root.

        Raises:
            SandboxUnavailableError: No security manager is bound, or it
                cannot run a child at the isolated level on this host.
            ToolInvocationError: The file is missing, outside the root or not
                a regular file, or a file of the root cannot be sent.
            SandboxWorkerError: The child failed outside the file.
            ResourceBoundExceededError: A bound other than the wall stopped
                the run.
        """
        manager = self._bound_manager()
        entry, files = await self._case_files(tool_input.file)
        try:
            result = await manager.asandbox_code_execution(
                _DRIVER,
                bindings={"files": files, "entry": entry},
                bounds=self._bounds,
            )
        except ResourceBoundExceededError as exc:
            if exc.bound is not Bound.WALL:
                raise
            return PythonRunResult(
                exit_code=None,
                stdout=exc.stdout or "",
                stderr=wall_stop_text(exc),
                timed_out=True,
            )
        return _outcome(result)
