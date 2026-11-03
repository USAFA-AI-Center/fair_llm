# <NOT_REVIEWED>
# action/tools/builtin_tools/shell_tool.py

"""
The shell tool: run a shell command through its call's workspace.

ShellTool declares exec_isolation as IsolationLevel.ISOLATED, its programs as
executables and its root as its path grant, and runs each command as sh -c
by context.workspace.exec with the root as its working directory. The
workspace runs it at that level: the command writes only the root, cut to
the capability bag's path prefixes, reads only what that level grants plus
the declared programs, and opens no network or listening socket. It can
still read any path's metadata and see which processes exist.

Each stream keeps its first 1 MiB, or less under limits.compute.output_bytes,
and a longer one is marked truncated; the call still succeeds. A wall, the
call's own timeout or one from limits.compute, the manager's compute_bounds
or an entry named for the tool, returns the output read by then marked timed
out. The command's whole process group ends when its foreground exits, so a
background process's later output is lost.
"""

from pathlib import Path
from typing import Optional, Sequence, Tuple

from pydantic import BaseModel, Field, field_validator, model_validator
from pydantic_core import PydanticCustomError

from fairlib.core.errors import (
    CapabilityDeniedError,
    ConfigurationError,
    ToolInvocationError,
)
from fairlib.core.limits import limit, optional_float
from fairlib.core.sandbox import ComputeBounds, ExecResult, IsolationLevel
from fairlib.core.tool_declarations import program_names_refusal
from fairlib.core.types import SideEffect, ToolCallContext, ToolOutput
from fairlib.modules.action.tools._rooted import _RootedTool

DEFAULT_SHELL_EXECUTABLES: Tuple[str, ...] = (
    "sh",
    "python3",
    "python",
    "ls",
    "cat",
    "head",
    "tail",
    "wc",
    "grep",
    "sort",
    "uniq",
    "sed",
    "find",
    "mkdir",
    "cp",
    "mv",
    "rm",
    "ln",
    "echo",
    "env",
    "date",
    "diff",
)
"""The host programs a ShellTool declares by default.

Each comes from a package every Debian and Ubuntu system has installed
(coreutils, dash, grep, sed, findutils, diffutils), plus the running
interpreter as python3 and python, which start it as it was started whatever
its directory holds. A host lacking one refuses every call, naming it. Passing
executables replaces this set, so adding one program reads
ShellTool(root, executables=(*DEFAULT_SHELL_EXECUTABLES, "git")).
"""

# Always declared, whatever a caller passes: the shell that runs the command
# and the interpreter.
_ALWAYS_DECLARED: Tuple[str, ...] = ("sh", "python3")

# The shell's status for a command it found but could not execute; at the
# isolated level, a program the tool does not declare.
_NOT_RUNNABLE = 126

# Bytes kept of each of stdout and stderr, the call's output cap; the
# workspace clamps it with limits.compute.output_bytes.
_OUTPUT_CAP_BYTES = 1024 * 1024


def _text(data: bytes, cut: bool) -> str:
    """One stream as text, marked when the workspace cut it to its head.

    Invalid UTF-8 is replaced, never raised.
    """
    text = data.decode("utf-8", errors="replace")
    if cut:
        text += f"\n[output truncated: the first {len(data)} bytes are kept]"
    return text


class ShellInput(BaseModel):
    """A shell command and an optional wall-clock timeout."""

    command: str = Field(
        description="The shell command line to run from the tool's root directory."
    )
    timeout: Optional[int] = Field(
        default=None,
        ge=1,
        description=(
            "Seconds before the command and everything it started are ended; "
            "the partial output returns marked timed out. At least 1. Omit it "
            "to use the configured default."
        ),
    )

    @field_validator("command")
    @classmethod
    def _a_command_a_program_argument_can_carry(cls, value: str) -> str:
        """Refuse a command holding a NUL byte, which no program argument carries.

        The command is passed to sh as one argument, and an argument ends at
        its first NUL, so such a command could never start.
        """
        if "\0" in value:
            raise PydanticCustomError(
                "command_not_executable",
                "command holds a NUL byte, which no program argument can carry",
            )
        return value

    @field_validator("timeout")
    @classmethod
    def _a_number_a_wait_can_hold(cls, value: Optional[int]) -> Optional[int]:
        """Refuse a timeout no finite float holds, which no wait can be set to.

        This bounds the value's domain, not the policy: the ceiling is
        limits.shell.max_timeout_seconds alone.
        """
        if value is not None and optional_float(value) is None:
            raise PydanticCustomError(
                "timeout_not_representable",
                "timeout must be a number of seconds a float can hold",
            )
        return value


class ShellResult(ToolOutput):
    """The outcome of a shell command: exit code, captured output, timeout flag.

    A non-zero exit_code is still a successful tool call - the command ran and
    the agent should read the result; a signal that ended the shell reads as
    its negative number. timed_out is true only when a wall ended the
    command, in which case exit_code is -1 and stdout and stderr hold the
    output read by then.
    """

    command: str
    exit_code: int
    stdout: str
    stderr: str
    timed_out: bool

    @model_validator(mode="after")
    def _timed_out_has_no_exit_code(self) -> "ShellResult":
        if self.timed_out and self.exit_code != -1:
            raise PydanticCustomError(
                "shell_result_timed_out",
                "a timed-out result has exit_code -1",
            )
        return self

    def render(self) -> str:
        status = "timed out" if self.timed_out else f"exit {self.exit_code}"
        parts = [f"$ {self.command}  ({status})"]
        if self.stdout.strip():
            parts.append("stdout:\n" + self.stdout.rstrip())
        if self.stderr.strip():
            parts.append("stderr:\n" + self.stderr.rstrip())
        if not self.stdout.strip() and not self.stderr.strip():
            parts.append("(no output)")
        return "\n".join(parts)


def _describe(programs: Sequence[str]) -> str:
    """The description the model reads, naming the programs the tool declares."""
    if "timeout" in programs:
        timeout_command = (
            "kill 0, and the timeout command when it fires, end the whole "
            "command with exit -15; use this tool's timeout field instead"
        )
    else:
        timeout_command = (
            "kill 0 ends the whole command with exit -15; the timeout command "
            "is not available, so use this tool's timeout field instead"
        )
    return (
        "Run a shell command with sh -c from the allowed directory. Returns the "
        "exit code and the captured stdout and stderr, each cut to its first "
        f"{_OUTPUT_CAP_BYTES} bytes and marked truncated when longer. "
        "The command runs confined with no network access: it writes only the "
        "directories it is granted and can run these host programs: "
        f"{', '.join(programs)}; any other host program fails with Permission "
        "denied. Commands that change file metadata fail (touch, chmod, cp -p, "
        "cp -a, tar x, install); sed -i and cp -r print a warning about "
        "preserving permissions. Job control and multiprocessing fail, and "
        f"{timeout_command}. date prints UTC and ls -l shows numeric owners. A "
        "call's timeout, at least 1 second, ends the command and everything it "
        "started and returns the partial output marked timed out. Background "
        "processes end when the command exits, and what they print after that "
        "is lost."
    )


def _declared_programs(executables: object) -> Tuple[str, ...]:
    """The programs a ShellTool declares: sh and the interpreter, then the rest.

    executables is a tuple of bare program names, never paths. A name given
    twice is declared once, where it first appears.
    """
    refusal = program_names_refusal(executables)
    if refusal is not None:
        raise ConfigurationError(f"ShellTool executables {refusal}")
    given: Tuple[str, ...] = tuple(executables)  # type: ignore[arg-type]
    always = tuple(name for name in _ALWAYS_DECLARED if name not in given)
    return tuple(dict.fromkeys(always + given))


def _effective_timeout(requested: Optional[int], tool_name: str) -> Optional[int]:
    """The timeout a call runs under, from the call and limits.shell.

    A call without one takes limits.shell.default_timeout_seconds (0 means
    none). A limits.shell.max_timeout_seconds ceiling refuses a call over it
    and a call left with no timeout at all.
    """
    timeout = requested
    if timeout is None:
        timeout = limit("limits", "shell", "default_timeout_seconds") or None
    ceiling = limit("limits", "shell", "max_timeout_seconds")
    if ceiling:
        if timeout is None:
            raise ToolInvocationError(
                "No timeout was requested, but limits.shell.max_timeout_seconds "
                f"({ceiling}) requires one; pass a timeout at or below it.",
                tool_name=tool_name,
            )
        if timeout > ceiling:
            raise ToolInvocationError(
                f"Timeout {timeout} exceeds limits.shell.max_timeout_seconds "
                f"({ceiling}).",
                tool_name=tool_name,
            )
    return timeout


class ShellTool(_RootedTool):
    """Run a shell command through the call's workspace, from the tool's root."""

    name = "shell"
    description = _describe(DEFAULT_SHELL_EXECUTABLES)
    input_schema = ShellInput
    output_schema = ShellResult
    # Runs an arbitrary command, so it is MUTATING, the most restrictive class.
    side_effect = SideEffect.MUTATING
    required_capability = "shell.exec"
    exec_isolation = IsolationLevel.ISOLATED
    executables: Tuple[str, ...] = DEFAULT_SHELL_EXECUTABLES

    def __init__(
        self,
        root: "str | Path | None",
        *,
        executables: Tuple[str, ...] = DEFAULT_SHELL_EXECUTABLES,
    ) -> None:
        """Run commands from root with the named host programs.

        Args:
            root: the directory a command runs in (its working directory),
                and the tool's path grant: the command writes it and nothing
                else of the host. When the executor's security manager
                carries a capability bag, the bag's path prefixes must cover
                the root, or every call is refused naming the fix.
            executables: the host programs a command may run, a tuple of bare
                program names; sh and python3 are always added. It replaces
                DEFAULT_SHELL_EXECUTABLES.

        Raises:
            ConfigurationError: if root is missing or not a directory, names
                a home directory that cannot be determined, or executables
                is not a tuple of bare program names.
        """
        super().__init__(root)
        self.executables = _declared_programs(executables)
        self.description = _describe(self.executables)

    async def acall(
        self, tool_input: ShellInput, context: ToolCallContext
    ) -> ToolOutput:
        """Run the command through context.workspace and render what it kept.

        Raises:
            ToolInvocationError: the timeout breaks limits.shell, or the
                capability bag leaves the root ungranted.
            SandboxUnavailableError: the workspace has no backend, or none
                that reaches the isolated level.
        """
        timeout = _effective_timeout(tool_input.timeout, self.name)
        bounds = ComputeBounds(
            wall_seconds=0 if timeout is None else timeout,
            output_bytes=_OUTPUT_CAP_BYTES,
        )
        try:
            result = await context.workspace.exec(
                ["sh", "-c", tool_input.command], cwd=str(self._root), limits=bounds
            )
        except CapabilityDeniedError as exc:
            raise ToolInvocationError(
                f"The shell's root {self._root} is not granted: the capability "
                "bag's path prefixes do not cover it. To run commands there, "
                "grant the root in a CapabilityBag path prefix: "
                "CapabilityBag.from_grants(tools=['shell.exec'], "
                f"path_prefixes=['{self._root}'], models=[<the agent's model>]) "
                "on the executor's security manager (an agent's run also needs "
                "its model granted, since the agent binds that manager for the "
                "whole run).",
                tool_name=self.name,
                retryable=False,
            ) from exc
        return self._rendered(tool_input.command, result)

    def _rendered(self, command: str, result: ExecResult) -> ShellResult:
        """The result the model reads, with a note on a program it may not run."""
        stderr = _text(result.stderr, "stderr" in result.truncated)
        if result.exit_code == _NOT_RUNNABLE:
            # The note is built from the declaration, never read from the
            # command's own output, so the model learns which programs it has.
            note = (
                f"[exit {_NOT_RUNNABLE}: a program the command ran is not "
                f"runnable here; runnable programs: {', '.join(self.executables)}]"
            )
            stderr = stderr.rstrip("\n")
            stderr = f"{stderr}\n{note}" if stderr else note
        return ShellResult(
            command=command,
            exit_code=-1 if result.exit_code is None else result.exit_code,
            stdout=_text(result.stdout, "stdout" in result.truncated),
            stderr=stderr,
            timed_out=result.timed_out,
        )
