# <NOT_REVIEWED>
# fairlib/modules/action/tools/run_python_tool.py
"""
Run-Python tool.

Runs a Python file of the tool's root as a script in an isolated child, as
python <file> would from the root. The tool itself runs in the agent's
process: it reads every file of its root there and runs fairlib's driver,
code_drivers.run_script, through the call's workspace, run_entry_point at
IsolationLevel.ISOLATED. The files reach the driver as its arguments, plain
data. The driver reads its level, writes the files as copies in a
run directory of its own, runs the entry file there with runpy, and returns
its exit code and its captured output, which become a PythonRunResult here.
"""

from typing import Annotated, Optional

from pydantic import AfterValidator, BaseModel, Field, model_validator
from pydantic_core import PydanticCustomError

from fairlib.core.errors import ResourceBoundExceededError
from fairlib.core.limits import bounded
from fairlib.core.sandbox import Bound, BoundedResult
from fairlib.core.types import ToolCallContext, ToolOutput
from fairlib.modules.action.tools._rooted import (
    RootedCodeTool,
    checked_relative_path,
    wall_stop_text,
)
from fairlib.modules.security.code_drivers import RAISED_TEXT_CHARS, tail

_SCRIPT_DRIVER = "fairlib.modules.security.code_drivers:run_script"
"""The driver the isolated child runs: fairlib's own entry point.

run_script takes the root's files, a mapping of each root-relative path to
the file's bytes as base64 text, and the entry file's root-relative path. It
refuses unless its process is confined at the isolated level, then runs the
entry as python <entry> would, from a run directory of copies, and returns
its exit code and the tails of its standard output and error, the run
directory rewritten out of them so a traceback names solution.py, as the
root has it. A MemoryError is not caught, so the run's memory bound, not the
entry, is what the worker reports."""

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

    A raise in the child, and a result of any shape but the driver's own,
    has no exit code: the file runs in the driver's interpreter and can
    change what the driver returns.
    """
    if result.raised is not None:
        return _no_exit_code(
            "The run did not finish: "
            f"{bounded(result.raised.type_name, 200)}: "
            f"{bounded(result.raised.text, RAISED_TEXT_CHARS)}",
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
    skipped silently. The files reach the child through the call's
    workspace, which the executor builds from its security manager: the
    tool declares exec_isolation as IsolationLevel.ISOLATED, and
    context.workspace.run_entry_point runs fairlib's driver,
    code_drivers.run_script, at that level on the manager's workspace, held
    to one BoundedRunEvent. The driver reads the level it runs at and
    refuses below it. Where no manager is bound, or its workspace cannot
    reach that level, the workspace refuses the call with
    SandboxUnavailableError.

    The child is never granted the root, by design: the driver writes the
    files as copies in the child's own run directory and runs the entry
    there, so the run can import the modules beside the entry and read the
    root's data files, and nothing it writes changes the originals.

    wall_seconds is required and greater than 0, a deliberate exception to
    fairlib's limits being off by default, for the code-running tools only:
    a run with no wall bound never returns from code that loops forever.
    The workspace clamps it to the manager's compute_bounds=, limits.compute
    and an entry named for the tool under bounded_tools= or
    limits.compute.tools. A run the wall bound ended is a result with
    timed_out true and an empty stdout; its stderr holds what the file
    wrote to the process's own descriptors, either of them, before the
    bound, then a note naming the bound. What it printed through sys.stdout
    and sys.stderr is lost with the child. Every other failure of the run
    passes through as the workspace raised it:
    SandboxWorkerError when the child died outside the file (os._exit in
    the file included), SandboxUnavailableError, and
    ResourceBoundExceededError for any bound but the wall.

    The output of a run that ends on its own is what the interpreter's
    sys.stdout and sys.stderr received; output a program writes to the
    process's own descriptors is not in it.
    In both streams the files read by their paths relative to the root, as
    the model names them to its tools: the driver rewrites the absolute
    path of the child's own run directory out of them, and nothing else.
    The result is what the confined run reports, not a tamper-proof one: the
    file shares the interpreter with the driver and can change what it
    returns. Anything that uses multiprocessing fails in the child.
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

    async def acall(
        self, tool_input: RunPythonInput, context: ToolCallContext
    ) -> ToolOutput:
        """Run the file as a script in an isolated child on copies of the root.

        Raises:
            SandboxUnavailableError: The call's workspace holds no backend,
                as with no security manager bound, it cannot run a child at
                the isolated level, or its result reports a weaker level.
            ToolInvocationError: The file is missing, outside the root or not
                a regular file, or a file of the root cannot be sent.
            SandboxWorkerError: The child failed outside the file.
            ResourceBoundExceededError: A bound other than the wall stopped
                the run.
        """
        entry, files = await self._case_files(tool_input.file)
        try:
            result = await context.workspace.run_entry_point(
                _SCRIPT_DRIVER, {"files": files, "entry": entry}, limits=self._bounds
            )
        except ResourceBoundExceededError as exc:
            if exc.bound is not Bound.WALL:
                raise
            return PythonRunResult(
                exit_code=None,
                stdout="",
                stderr=wall_stop_text(exc),
                timed_out=True,
            )
        return _outcome(result)
