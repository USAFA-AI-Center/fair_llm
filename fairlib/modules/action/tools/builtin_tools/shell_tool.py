# <NOT_REVIEWED>
# action/tools/builtin_tools/shell_tool.py

"""
The shell tool: run a shell command in an isolated child.

ShellTool declares IsolationLevel.ISOLATED, so every dispatch runs acall in
an isolated child process through a ToolExecutor whose security manager
reaches that level; acall itself refuses anywhere else. The child writes
only the paths its capability bag grants and its own scratch directory,
reads only those plus the interpreter, the system libraries, fairlib's code
and the declared programs, and opens no network or listening socket. It can
still read any path's metadata and see which processes exist. The tool's
root is its working directory and must be one of the granted paths.

The command runs as sh -c on the child's main loop thread. A timeout ends
it from inside the child: SIGTERM is ignored in the child's own process,
the whole process group is sent SIGTERM, the output is collected for a
fixed grace, and the partial output returns marked timed out. Whatever
still runs when acall returns (a background process, a command that
ignores SIGTERM) is killed with the child's group by the parent as the
child exits, so the timeout is hard with no settings bound.
"""

import asyncio
import os
import shutil
import signal
from pathlib import Path
from typing import (
    Any,
    Callable,
    List,
    Mapping,
    Optional,
    Sequence,
    Tuple,
    Union,
    cast,
)

from pydantic import BaseModel, Field, field_validator, model_validator
from pydantic_core import PydanticCustomError

from fairlib.core.bounded_request import program_names_refusal
from fairlib.core.errors import (
    ConfigurationError,
    SandboxUnavailableError,
    ToolInvocationError,
)
from fairlib.core.limits import (
    exception_text,
    exception_type_name,
    limit,
    optional_float,
)
from fairlib.core.sandbox import IsolationLevel, JsonValue
from fairlib.core.security_context import current_isolation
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

# The shell's status for a command it found but could not execute; in the
# isolated child, a program the tool does not declare.
_NOT_RUNNABLE = 126

# Bytes kept of each of stdout and stderr; the rest is read and dropped. Far
# below the ceiling on a child's reply, so a noisy command still returns.
_OUTPUT_CAP_BYTES = 1024 * 1024

# How long the output is collected after the command exits or is sent
# SIGTERM. A background process holding a pipe keeps it open; collection
# stops here and the parent ends that process with the child's group.
_COLLECTION_GRACE_SECONDS = 1.0


class _CappedBuffer:
    """The head of one output stream, up to limit bytes, and how much there was.

    failure names a read error that ended the stream early; it is shown
    after the output, so a lost pipe never reads as a clean end.
    """

    def __init__(self, limit: int) -> None:
        self._limit = limit
        self._kept = bytearray()
        self._total = 0
        self.failure = ""

    def add(self, chunk: bytes) -> None:
        self._total += len(chunk)
        room = self._limit - len(self._kept)
        if room > 0:
            self._kept.extend(chunk[:room])

    def text(self) -> str:
        # Invalid UTF-8 is replaced, never raised.
        text = self._kept.decode("utf-8", errors="replace")
        if self._total > len(self._kept):
            text += (
                f"\n[output truncated: the first {len(self._kept)} of "
                f"{self._total} bytes are kept]"
            )
        if self.failure:
            text += f"\n[reading this output failed: {self.failure}]"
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
    the agent should read the result. timed_out is true only when the command
    was ended at the timeout, in which case exit_code is -1 and stdout and
    stderr hold the output read by then.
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
            "kill 0 ends the whole tool call, and the timeout command ends the "
            "whole tool call too when it fires; use this tool's timeout field "
            "instead"
        )
    else:
        timeout_command = (
            "kill 0 ends the whole tool call; the timeout command is not "
            "available, so use this tool's timeout field instead"
        )
    return (
        "Run a shell command with sh -c from the allowed directory. Returns the "
        "exit code and the captured stdout and stderr. The command runs in a "
        "confined child process with no network access: it writes only the "
        "directories it is granted and can run these host programs: "
        f"{', '.join(programs)}; any other host program fails with Permission "
        "denied. Commands that change file metadata fail (touch, chmod, cp -p, "
        "cp -a, tar x, install); sed -i and cp -r print a warning about "
        "preserving permissions. Job control and multiprocessing fail, and "
        f"{timeout_command}. date prints UTC and ls -l shows numeric owners. A "
        "call's timeout, at least 1 second, ends the command and everything it "
        "started and returns the partial output marked timed out; background "
        "processes end when the call returns."
    )


def _declared_programs(executables: object) -> Tuple[str, ...]:
    """The programs a ShellTool declares: sh and the interpreter, then the rest.

    The constructor takes a tuple, or the list bounded_construction carries
    to the child; each entry is a bare program name, never a path. A name
    given twice is declared once, where it first appears.
    """
    refusal = program_names_refusal(executables, (tuple, list))
    if refusal is not None:
        raise ConfigurationError(f"ShellTool executables {refusal}")
    given: Tuple[str, ...] = tuple(executables)  # type: ignore[arg-type]
    always = tuple(name for name in _ALWAYS_DECLARED if name not in given)
    return tuple(dict.fromkeys(always + given))


def _require_isolated_child(tool_name: str) -> None:
    """Refuse unless the running code is confined at IsolationLevel.ISOLATED."""
    level = current_isolation()
    if level is IsolationLevel.ISOLATED:
        return
    shown = "none" if level is None else level.value
    raise SandboxUnavailableError(
        f"Tool {tool_name!r} runs a command only inside an isolated child, and "
        f"this call runs under isolation {shown}. Dispatch it through a "
        "ToolExecutor whose security manager reaches IsolationLevel.ISOLATED, "
        "for example ToolExecutor(registry, "
        "SecurityManager(LocalWorkspace()).with_capability_bag(bag)).",
        required=IsolationLevel.ISOLATED,
    )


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


def _check_root_reachable(root: Path, tool_name: str) -> None:
    """Open the root directory, the way the confinement answers a real access.

    access() is not governed by Landlock, so it would report a root the child
    cannot use as reachable; opening the directory is.
    """
    try:
        descriptor = os.open(root, os.O_RDONLY | os.O_DIRECTORY)
    except PermissionError as exc:
        raise ToolInvocationError(
            f"The shell's root {root} is not readable in its isolated child: "
            "the capability bag's path prefixes do not cover it, or it is not "
            "readable by this user. If the bag does not cover it, grant the root "
            "in a CapabilityBag path prefix: "
            "CapabilityBag.from_grants(tools=['shell.exec'], "
            f"path_prefixes=['{root}'], models=[<the agent's model>]) on the "
            "executor's security manager (an agent's run also needs its model "
            "granted, since the agent binds that manager for the whole run).",
            tool_name=tool_name,
            retryable=False,
        ) from exc
    except OSError as exc:
        raise ToolInvocationError(
            f"The shell's root {root} could not be opened: {exception_text(exc)}",
            tool_name=tool_name,
            raw_output=exception_type_name(exc),
        ) from exc
    os.close(descriptor)


class _Capture(asyncio.SubprocessProtocol):
    """What the command writes and when it exits, fed by the event loop.

    Each stream keeps its capped head. exited resolves when the command's
    exit status arrives, whether or not its pipes are closed; drained
    resolves when both pipes reach their end, which a background process
    holding one can delay for as long as it runs.
    """

    def __init__(self, loop: asyncio.AbstractEventLoop) -> None:
        self.stdout = _CappedBuffer(_OUTPUT_CAP_BYTES)
        self.stderr = _CappedBuffer(_OUTPUT_CAP_BYTES)
        self.exited: "asyncio.Future[None]" = loop.create_future()
        self.drained: "asyncio.Future[None]" = loop.create_future()
        self._open = {1, 2}

    def pipe_data_received(self, fd: int, data: bytes) -> None:
        (self.stdout if fd == 1 else self.stderr).add(data)

    def pipe_connection_lost(self, fd: int, exc: Optional[Exception]) -> None:
        if exc is not None:
            (
                self.stdout if fd == 1 else self.stderr
            ).failure = f"{exception_type_name(exc)}: {exception_text(exc)}"
        self._open.discard(fd)
        if not self._open and not self.drained.done():
            self.drained.set_result(None)

    def process_exited(self) -> None:
        if not self.exited.done():
            self.exited.set_result(None)


async def _collect(drained: "asyncio.Future[Any]", grace: float) -> bool:
    """Wait at most grace seconds for the output to reach its end.

    Returns True when the output ended in time, False when the wait stopped
    with a pipe still open.
    """
    done, _ = await asyncio.wait({drained}, timeout=grace)
    if not done:
        drained.cancel()
        await asyncio.wait({drained})
        return False
    return True


async def _end_own_group(
    drained: "asyncio.Future[Any]",
    *,
    grace: float,
    kill_group: Optional[Callable[[int, int], None]] = None,
    set_handler: Optional[Callable[[int, Any], Any]] = None,
    tool_name: str = "shell",
) -> str:
    """Send SIGTERM to this process's group, surviving it, then collect the output.

    SIGTERM is ignored here first, so the signal ends the command's tree and
    not this process; it is set only after the command started, so the
    command does not inherit the ignore. The output gets grace seconds to
    reach its end (drained) and the previous handler is restored.
    kill_group and set_handler default to os.killpg and signal.signal, looked
    up at call time; they are parameters so the order can be checked without
    signalling anything. Returns a note for the result when the signal could
    not be sent, else an empty string.
    """
    if kill_group is None:
        kill_group = os.killpg
    if set_handler is None:
        set_handler = signal.signal
    note = ""
    try:
        previous = set_handler(signal.SIGTERM, signal.SIG_IGN)
    except ValueError as exc:
        drained.cancel()
        await asyncio.wait({drained})
        raise ToolInvocationError(
            "The shell's timeout ends the command from the isolated child's main "
            "thread, and this call is not on that thread.",
            tool_name=tool_name,
        ) from exc
    try:
        try:
            kill_group(os.getpgrp(), signal.SIGTERM)
        except OSError as exc:
            # The command keeps running only until the call returns: the
            # parent kills the child's whole group as the child exits.
            note = (
                "[the timeout signal could not be sent: "
                f"{exception_type_name(exc)}; the command and what it started "
                "end when the call returns]"
            )
        await _collect(drained, grace)
    finally:
        # A handler Python did not install reads as None; it was the default.
        set_handler(signal.SIGTERM, signal.SIG_DFL if previous is None else previous)
    return note


async def _run_command(
    shell: str,
    command: str,
    cwd: Path,
    timeout: Optional[float],
    *,
    tool_name: str,
    grace: float = _COLLECTION_GRACE_SECONDS,
    kill_group: Optional[Callable[[int, int], None]] = None,
    set_handler: Optional[Callable[[int, Any], Any]] = None,
) -> ShellResult:
    """Run command with shell -c in cwd, waiting on its exit status, not its pipes.

    A background process can hold a pipe open for as long as it runs, so the
    wait is on the exit status. With a timeout that expires, the command's
    group is ended by _end_own_group and the result is timed out with
    exit_code -1. After a normal exit the output gets the same grace, and a
    wait that stopped with a pipe still open is noted in stderr.
    """
    loop = asyncio.get_running_loop()
    try:
        transport, capture = await loop.subprocess_exec(
            lambda: _Capture(loop),
            shell,
            "-c",
            command,
            cwd=str(cwd),
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
    except OSError as exc:
        raise ToolInvocationError(
            f"The command could not start: {exception_text(exc)}",
            tool_name=tool_name,
            raw_output=exception_type_name(exc),
        ) from exc
    timed_out = False
    note = ""
    try:
        try:
            await asyncio.wait_for(asyncio.shield(capture.exited), timeout)
        except asyncio.TimeoutError:
            timed_out = True
        if timed_out:
            note = await _end_own_group(
                capture.drained,
                grace=grace,
                kill_group=kill_group,
                set_handler=set_handler,
                tool_name=tool_name,
            )
        elif not await _collect(capture.drained, grace):
            note = (
                f"[output collection stopped {grace:g} s after the command "
                "exited: a background process still held its output]"
            )
        # Without a timeout, exited has resolved, and the transport records
        # the return code before it calls process_exited, so it holds one.
        exit_code = -1 if timed_out else cast(int, transport.get_returncode())
    finally:
        _release(transport)
    stderr = capture.stderr.text()
    if note:
        stderr = f"{stderr}\n{note}" if stderr else note
    return ShellResult(
        command=command,
        exit_code=exit_code,
        stdout=capture.stdout.text(),
        stderr=stderr,
        timed_out=timed_out,
    )


def _release(transport: asyncio.SubprocessTransport) -> None:
    """Close this process's ends of the command's pipes while the loop runs.

    A background process may still hold the other ends. The transport itself
    is closed only once the exit status is in: closing it before would try
    to kill the command, which the child's confinement may refuse.
    """
    for fd in (1, 2):
        pipe = transport.get_pipe_transport(fd)
        if pipe is not None:
            pipe.close()
    if transport.get_returncode() is not None:
        transport.close()


class ShellTool(_RootedTool):
    """Run a shell command in an isolated child, from the tool's root."""

    name = "shell"
    description = _describe(DEFAULT_SHELL_EXECUTABLES)
    input_schema = ShellInput
    output_schema = ShellResult
    # Runs an arbitrary command, so it is MUTATING, the most restrictive class.
    side_effect = SideEffect.MUTATING
    required_capability = "shell.exec"
    isolation = IsolationLevel.ISOLATED
    executables: Tuple[str, ...] = DEFAULT_SHELL_EXECUTABLES

    def __init__(
        self,
        root: "str | Path | None",
        *,
        executables: Union[Tuple[str, ...], List[str]] = DEFAULT_SHELL_EXECUTABLES,
    ) -> None:
        """Run commands from root with the named host programs.

        Args:
            root: the directory a command runs in (its working directory),
                and the tool's path grant: the isolated child writes it and
                nothing else of the host. When the executor's security manager
                carries a capability bag, the bag's path prefixes must cover
                the root, or every call is refused naming the fix.
            executables: the host programs the child may run, each a bare
                program name; sh and python3 are always added. It replaces
                DEFAULT_SHELL_EXECUTABLES.

        Raises:
            ConfigurationError: if root is missing or not a directory, names
                a home directory that cannot be determined, or executables
                is not a tuple (or list) of bare program names.
        """
        super().__init__(root)
        self.executables = _declared_programs(executables)
        self.description = _describe(self.executables)

    def bounded_construction(self) -> Mapping[str, JsonValue]:
        """Return the root and the programs that rebuild this tool in its child."""
        return {
            **super().bounded_construction(),
            "executables": list(self.executables),
        }

    async def acall(
        self, tool_input: ShellInput, context: ToolCallContext
    ) -> ToolOutput:
        """Run the command in this isolated child, or refuse outside one.

        Raises:
            SandboxUnavailableError: the call does not run in an isolated child.
            ToolInvocationError: the timeout breaks limits.shell, the root is
                not granted, or the command could not start.
        """
        _require_isolated_child(self.name)
        timeout = _effective_timeout(tool_input.timeout, self.name)
        _check_root_reachable(self._root, self.name)
        shell = shutil.which("sh")
        if shell is None:
            raise ToolInvocationError(
                "The host's sh could not be found on the isolated child's PATH, "
                "so no command can run.",
                tool_name=self.name,
            )
        result = await _run_command(
            shell, tool_input.command, self._root, timeout, tool_name=self.name
        )
        if result.exit_code != _NOT_RUNNABLE:
            return result
        # The note is built from the declaration, never read from the
        # command's own output, so the model learns which programs it has.
        note = (
            f"[exit {_NOT_RUNNABLE}: a program the command ran is not runnable "
            f"here; runnable programs: {', '.join(self.executables)}]"
        )
        stderr = result.stderr.rstrip("\n")
        return result.model_copy(
            update={"stderr": f"{stderr}\n{note}" if stderr else note}
        )
