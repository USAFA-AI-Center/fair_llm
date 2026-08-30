# action/tools/builtin_tools/shell_tool.py

"""
The shell tool: run a shell command, confined and security-screened.

The command is screened by the injected security manager before it runs, and
it executes with the granted root as its working directory under a wall-clock
timeout with output captured. Containment is command screening plus a working
directory and a timeout, not kernel-level isolation: a command can still reach
paths outside the root by absolute path.
"""

import asyncio
import subprocess
from pathlib import Path
from typing import Optional

from pydantic import BaseModel, Field

from fairlib.core.errors import ConfigurationError, ToolInvocationError
from fairlib.core.interfaces.security import AbstractSecurityManager
from fairlib.core.interfaces.tools import SideEffect, ToolOutput
from fairlib.core.limits import limit
from fairlib.modules.action.tools.builtin_tools._rooted_file_tool import _RootedTool


def _to_text(value: "str | bytes | None") -> str:
    """Decode captured subprocess output to text.

    A TimeoutExpired carries the partial output as raw bytes even when the call
    passed text=True, so this handles bytes, str, and the no-output None case.
    """
    if value is None:
        return ""
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return value


class ShellInput(BaseModel):
    """A shell command and an optional wall-clock timeout."""

    command: str = Field(
        description="The shell command line to run from the tool's root directory."
    )
    timeout: Optional[int] = Field(
        default=None,
        ge=1,
        description=(
            "Seconds to allow the command before it is killed. Defaults to "
            "limits.shell.default_timeout_seconds; unset means no timeout."
        ),
    )


class ShellResult(ToolOutput):
    """The outcome of a shell command: exit code, captured output, timeout flag.

    A non-zero exit_code is still a successful tool call - the command ran and
    the agent should read the result. timed_out is true only when the command
    was killed at the timeout, in which case exit_code is -1.
    """

    command: str
    exit_code: int
    stdout: str
    stderr: str
    timed_out: bool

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


class ShellTool(_RootedTool[ShellInput]):
    """Run a shell command confined to the tool's root, screened by security."""

    name = "shell"
    description = (
        "Run a shell command from the allowed directory. Returns the exit code "
        "and the captured stdout and stderr. Commands run with the allowed "
        "directory as their working directory."
    )
    input_schema = ShellInput
    output_schema = ShellResult
    # Runs an arbitrary command, so it is MUTATING, the most restrictive class.
    side_effect = SideEffect.MUTATING
    required_capability = "shell.exec"

    def __init__(
        self, root: "str | Path | None", security: AbstractSecurityManager
    ) -> None:
        """Confine the tool to root and screen each command through security.

        Args:
            root: the directory a command runs in (its working directory).
            security: the security manager that screens each command before it runs.

        Raises:
            ConfigurationError: if root is missing or not a directory, or if no
                security manager is given.
        """
        super().__init__(root)
        if security is None:
            raise ConfigurationError(
                "ShellTool requires a security manager to screen commands."
            )
        self._security = security

    def _run(
        self, command: str, timeout: "int | None"
    ) -> "subprocess.CompletedProcess[str]":
        """Run the screened command in the root; the blocking call the thread carries."""
        return subprocess.run(  # nosec B602 - a shell tool runs shell commands by design; commands are screened by the injected security manager and run with the granted root as cwd
            command,
            shell=True,
            cwd=str(self._root),
            capture_output=True,
            text=True,
            timeout=timeout,
        )

    async def acall(self, tool_input: ShellInput) -> ToolOutput:
        command = tool_input.command
        if not self._security.validate_input(command):
            raise ToolInvocationError(
                "Command was rejected by the security manager.",
                tool_name=self.name,
                raw_output=command,
            )
        timeout = tool_input.timeout
        if timeout is None:
            timeout = limit("limits", "shell", "default_timeout_seconds") or None
        ceiling = limit("limits", "shell", "max_timeout_seconds")
        if ceiling:
            if timeout is None:
                raise ToolInvocationError(
                    "No timeout was requested, but limits.shell.max_timeout_seconds "
                    f"({ceiling}) requires one; pass a timeout at or below it.",
                    tool_name=self.name,
                )
            if timeout > ceiling:
                raise ToolInvocationError(
                    f"Timeout {timeout} exceeds limits.shell.max_timeout_seconds "
                    f"({ceiling}).",
                    tool_name=self.name,
                )
        try:
            # The command blocks until it exits; a thread keeps the event
            # loop free for everything else on it meanwhile.
            completed = await asyncio.to_thread(self._run, command, timeout)
        except subprocess.TimeoutExpired as exc:
            return ShellResult(
                command=command,
                exit_code=-1,
                stdout=_to_text(exc.stdout),
                stderr=_to_text(exc.stderr),
                timed_out=True,
            )
        except OSError as exc:
            raise ToolInvocationError(
                f"Could not run command: {exc}",
                tool_name=self.name,
                raw_output=str(exc),
            ) from exc
        return ShellResult(
            command=command,
            exit_code=completed.returncode,
            stdout=completed.stdout,
            stderr=completed.stderr,
            timed_out=False,
        )
