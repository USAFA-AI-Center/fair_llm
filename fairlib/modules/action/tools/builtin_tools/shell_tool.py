# action/tools/builtin_tools/shell_tool.py

"""
The shell tool: run an argv command, confined and security-screened.

Commands are screened by the injected security manager, then executed with
``shell=False`` (argv only) under an allowlist and a mandatory wall-clock
timeout. argv[0] must be a bare allowlisted basename (no path separators).
Every non-flag operand is resolved under the granted root (symlink-safe).
"""

import asyncio
import os
import shlex
import subprocess
from pathlib import Path
from typing import Optional, Sequence

from pydantic import BaseModel, Field

from fairlib.core.errors import ConfigurationError, ToolInvocationError
from fairlib.core.interfaces.security import AbstractSecurityManager
from fairlib.core.interfaces.tools import SideEffect, ToolOutput
from fairlib.core.limits import limit
from fairlib.modules.action.tools.builtin_tools._rooted_file_tool import (
    _RootedTool,
    resolve_within_root,
)

# Basename allowlist for the default argv path. Operators that need more
# expand via the constructor; shell metacharacters never get a shell.
_DEFAULT_ALLOWED_COMMANDS = frozenset(
    {
        "cat",
        "date",
        "echo",
        "false",
        "head",
        "ls",
        "pwd",
        "sleep",
        "tail",
        "true",
        "wc",
        "which",
    }
)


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


def _parse_argv(command: str) -> list[str]:
    """Split a command line into argv; refuse empty / unbalanced quotes."""
    try:
        argv = shlex.split(command)
    except ValueError as exc:
        raise ToolInvocationError(
            f"Could not parse command as argv: {exc}",
            tool_name="shell",
            raw_output=command,
        ) from exc
    if not argv:
        raise ToolInvocationError(
            "Command is empty after argv parsing.",
            tool_name="shell",
            raw_output=command,
        )
    return argv


class ShellInput(BaseModel):
    """A shell command and an optional wall-clock timeout."""

    command: str = Field(
        description="The command line to run as argv from the tool's root directory."
    )
    timeout: Optional[int] = Field(
        default=None,
        ge=1,
        description=(
            "Seconds to allow the command before it is killed. Defaults to "
            "limits.shell.default_timeout_seconds; a timeout is always required."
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


class ShellTool(_RootedTool):
    """Run an allowlisted argv command confined to the tool's root."""

    name = "shell"
    description = (
        "Run an allowlisted command from the allowed directory as argv (no "
        "shell). Returns the exit code and the captured stdout and stderr."
    )
    input_schema = ShellInput
    output_schema = ShellResult
    side_effect = SideEffect.MUTATING
    required_capability = "shell.exec"

    def __init__(
        self,
        root: "str | Path | None",
        security: AbstractSecurityManager,
        *,
        allowed_commands: Optional[Sequence[str]] = None,
    ) -> None:
        """Confine the tool to root and screen each command through security.

        Args:
            root: the directory a command runs in (its working directory).
            security: the security manager that screens each command before it runs.
            allowed_commands: basenames permitted as argv[0]; defaults to a
                small read-mostly set.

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
        if allowed_commands is None:
            self._allowed = _DEFAULT_ALLOWED_COMMANDS
        else:
            self._allowed = frozenset(str(name) for name in allowed_commands)
            if not self._allowed:
                raise ConfigurationError(
                    "ShellTool allowed_commands must be a non-empty sequence."
                )

    def _require_allowed(self, argv: Sequence[str], command: str) -> None:
        # Bare basename only: path-qualified argv[0] (./tools/true, /bin/echo)
        # would still execute under shell=False while bypassing the allowlist.
        cmd = argv[0]
        if (
            os.path.isabs(cmd)
            or os.path.sep in cmd
            or (os.path.altsep is not None and os.path.altsep in cmd)
            or cmd in (".", "..")
        ):
            raise ToolInvocationError(
                (
                    f"Command '{cmd}' must be a bare allowlisted basename "
                    f"(no path separators); got a path-qualified argv[0]."
                ),
                tool_name=self.name,
                raw_output=command,
            )
        if cmd not in self._allowed:
            raise ToolInvocationError(
                (
                    f"Command '{cmd}' is not on the shell argv allowlist "
                    f"({sorted(self._allowed)})."
                ),
                tool_name=self.name,
                raw_output=command,
            )

    def _require_paths_within_root(self, argv: Sequence[str], command: str) -> None:
        """Resolve every non-flag operand under the granted root (symlink-safe)."""
        for arg in argv[1:]:
            if not arg or arg.startswith("-"):
                continue
            resolve_within_root(self._root, arg, self.name)

    def _resolve_timeout(self, requested: "int | None") -> int:
        timeout = requested
        if timeout is None:
            timeout = limit("limits", "shell", "default_timeout_seconds") or None
        if timeout is None or int(timeout) <= 0:
            raise ToolInvocationError(
                "ShellTool requires a positive timeout; pass timeout= or set "
                "limits.shell.default_timeout_seconds > 0.",
                tool_name=self.name,
            )
        timeout = int(timeout)
        ceiling = limit("limits", "shell", "max_timeout_seconds")
        if ceiling and timeout > int(ceiling):
            raise ToolInvocationError(
                f"Timeout {timeout} exceeds limits.shell.max_timeout_seconds "
                f"({ceiling}).",
                tool_name=self.name,
            )
        return timeout

    def _run(
        self, argv: Sequence[str], timeout: int
    ) -> "subprocess.CompletedProcess[str]":
        """Run the screened argv in the root; the blocking call the thread carries."""
        return subprocess.run(
            list(argv),
            shell=False,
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
        argv = _parse_argv(command)
        self._require_allowed(argv, command)
        self._require_paths_within_root(argv, command)
        timeout = self._resolve_timeout(tool_input.timeout)
        try:
            completed = await asyncio.to_thread(self._run, argv, timeout)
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
