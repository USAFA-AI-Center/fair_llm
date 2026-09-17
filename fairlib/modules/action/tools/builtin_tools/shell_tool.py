# action/tools/builtin_tools/shell_tool.py

"""
The shell tool: run a shell command, confined and security-screened.

The command is screened by the injected security manager before it runs, and
it executes with the granted root as its working directory under a wall-clock
timeout with output captured. Absolute path tokens must resolve under the
root (and under any active capability-bag path grants). Cancellation and
timeout kill the subprocess process group.
"""

from __future__ import annotations

import asyncio
import os
import re
import signal
from pathlib import Path
from typing import Optional

from pydantic import BaseModel, Field

from fairlib.core.errors import (
    CapabilityDeniedError,
    ConfigurationError,
    ToolInvocationError,
)
from fairlib.core.interfaces.security import AbstractSecurityManager
from fairlib.core.interfaces.tools import SideEffect, ToolOutput
from fairlib.core.limits import limit
from fairlib.modules.action.tools.builtin_tools._rooted_file_tool import _RootedTool

# Absolute, home-relative, or parent-traversal path tokens that bypass cwd.
_PATH_ESCAPE_TOKEN = re.compile(
    r"(?<![\w./-])(~/?(?:[^\s;|&<>()'\"`]+)?|/(?:[^\s;|&<>()'\"`]+)|(?:\.\./)+(?:[^\s;|&<>()'\"`]*)?)"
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


def _path_escape_tokens(command: str) -> list[str]:
    """Filesystem path tokens that can escape a cwd-only sandbox."""
    return [m.group(1) for m in _PATH_ESCAPE_TOKEN.finditer(command)]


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


class ShellTool(_RootedTool):
    """Run a shell command confined to the tool's root, screened by security."""

    name = "shell"
    description = (
        "Run a shell command from the allowed directory. Returns the exit code "
        "and the captured stdout and stderr. Commands run with the allowed "
        "directory as their working directory; absolute paths outside that "
        "directory are refused."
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

    def _assert_command_confined(self, command: str) -> None:
        """Refuse absolute/escaping path tokens outside root or path grants."""
        try:
            self._security.check_path_capability(str(self._root))
        except CapabilityDeniedError as exc:
            raise ToolInvocationError(
                str(exc),
                tool_name=self.name,
                kind=ToolInvocationError.Kind.CAPABILITY_DENIED,
                retryable=False,
                raw_output=command,
            ) from exc

        for token in _path_escape_tokens(command):
            if token in {"~", "/"}:
                # Bare home/root references are outside any project root.
                raise ToolInvocationError(
                    f"Command path '{token}' resolves outside the tool's permitted root.",
                    tool_name=self.name,
                    raw_output=command,
                )
            expanded = Path(token).expanduser()
            if expanded.is_absolute():
                resolved = expanded.resolve()
            else:
                resolved = (self._root / token).resolve()
            if resolved != self._root and not resolved.is_relative_to(self._root):
                raise ToolInvocationError(
                    f"Command path '{token}' resolves outside the tool's permitted root.",
                    tool_name=self.name,
                    raw_output=command,
                )
            try:
                self._security.check_path_capability(str(resolved))
            except CapabilityDeniedError as exc:
                raise ToolInvocationError(
                    str(exc),
                    tool_name=self.name,
                    kind=ToolInvocationError.Kind.CAPABILITY_DENIED,
                    retryable=False,
                    raw_output=command,
                ) from exc

    @staticmethod
    async def _terminate_process_group(proc: asyncio.subprocess.Process) -> None:
        """SIGTERM the session, then SIGKILL if it does not exit promptly."""
        if proc.returncode is not None or proc.pid is None:
            return

        def _signal(sig: signal.Signals) -> None:
            try:
                os.killpg(proc.pid, sig)
            except (ProcessLookupError, PermissionError, OSError):
                try:
                    proc.send_signal(sig)
                except (ProcessLookupError, OSError):
                    pass

        _signal(signal.SIGTERM)
        try:
            await asyncio.wait_for(proc.wait(), timeout=0.5)
            return
        except (asyncio.TimeoutError, ProcessLookupError):
            pass
        _signal(signal.SIGKILL)
        try:
            await asyncio.wait_for(proc.wait(), timeout=0.5)
        except (asyncio.TimeoutError, ProcessLookupError):
            pass

    async def acall(self, tool_input: ShellInput) -> ToolOutput:
        command = tool_input.command
        if not self._security.validate_input(command):
            raise ToolInvocationError(
                "Command was rejected by the security manager.",
                tool_name=self.name,
                raw_output=command,
            )
        self._assert_command_confined(command)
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
            proc = await asyncio.create_subprocess_shell(
                command,
                cwd=str(self._root),
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                start_new_session=True,
            )
        except OSError as exc:
            raise ToolInvocationError(
                f"Could not run command: {exc}",
                tool_name=self.name,
                raw_output=str(exc),
            ) from exc

        timed_out = False
        try:
            try:
                if timeout is not None:
                    stdout_b, stderr_b = await asyncio.wait_for(
                        proc.communicate(), timeout=float(timeout)
                    )
                else:
                    stdout_b, stderr_b = await proc.communicate()
            except asyncio.TimeoutError:
                timed_out = True
                await self._terminate_process_group(proc)
                try:
                    stdout_b, stderr_b = await asyncio.wait_for(
                        proc.communicate(), timeout=1.0
                    )
                except (asyncio.TimeoutError, Exception):
                    stdout_b, stderr_b = b"", b""
            except asyncio.CancelledError:
                await self._terminate_process_group(proc)
                raise
        except ToolInvocationError:
            raise
        except OSError as exc:
            raise ToolInvocationError(
                f"Could not run command: {exc}",
                tool_name=self.name,
                raw_output=str(exc),
            ) from exc

        if timed_out:
            return ShellResult(
                command=command,
                exit_code=-1,
                stdout=_to_text(stdout_b),
                stderr=_to_text(stderr_b),
                timed_out=True,
            )
        return ShellResult(
            command=command,
            exit_code=proc.returncode if proc.returncode is not None else -1,
            stdout=_to_text(stdout_b),
            stderr=_to_text(stderr_b),
            timed_out=False,
        )
