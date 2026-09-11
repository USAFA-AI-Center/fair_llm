# action/tools/builtin_tools/shell_tool.py

"""
The shell tool: run an argv command, confined and security-screened.

Commands are screened by the injected security manager, then executed with
``shell=False`` (argv only) under an allowlist and a mandatory wall-clock
timeout. argv[0] must be a bare allowlisted basename (no path separators),
resolved to an absolute path via a scrubbed PATH (never the process PATH).
Every non-flag operand and ``--opt=value`` path is resolved under the granted
root (symlink-safe), and path-list options like ``--files0-from`` are refused.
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

# Resolve allowlisted basenames only from these directories (never ambient PATH).
_SCRUBBED_PATH = ("/usr/bin", "/bin")

# Child env is a minimal allowlist: never inherit API keys or the parent PATH.
_MINIMAL_ENV_KEYS = (
    "HOME",
    "LANG",
    "LC_ALL",
    "LC_CTYPE",
    "LC_MESSAGES",
    "TZ",
    "TMPDIR",
    "TMP",
    "TEMP",
)

# Options that take a *list of paths* in a file; resolving the list file is not
# enough because its contents can name paths outside the root.
_PATH_LIST_OPTION_NAMES = frozenset({"files0-from", "files-from"})


def _long_option_name(arg: str) -> Optional[str]:
    """Return the long-option name for ``--name`` / ``--name=value``, else None."""
    if not arg.startswith("--") or arg == "--":
        return None
    body = arg[2:]
    if "=" in body:
        body = body.split("=", 1)[0]
    return body.lower() or None


def _resolve_scrubbed_binary(basename: str) -> str:
    """Map an allowlisted basename to an absolute executable under scrubbed PATH."""
    for directory in _SCRUBBED_PATH:
        candidate = Path(directory) / basename
        try:
            if candidate.is_file() and os.access(candidate, os.X_OK):
                return str(candidate.resolve())
        except OSError:
            continue
    raise ToolInvocationError(
        (
            f"Allowlisted command '{basename}' was not found under "
            f"{':'.join(_SCRUBBED_PATH)}."
        ),
        tool_name="shell",
        raw_output=basename,
    )


def _scrubbed_child_env() -> dict[str, str]:
    """Build a minimal child env: scrubbed PATH plus a few locale/tmp keys."""
    env = {"PATH": ":".join(_SCRUBBED_PATH)}
    for key in _MINIMAL_ENV_KEYS:
        value = os.environ.get(key)
        if value is not None:
            env[key] = value
    return env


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

    def _require_paths_within_root(
        self, argv: Sequence[str], command: str
    ) -> list[str]:
        """Confine path operands under the granted root; return abs-path argv.

        Path-list options (``--files0-from`` / ``--files-from``) are refused:
        validating the list file alone cannot stop absolute paths inside it.
        Absolute in-root paths are a first step; ``_run`` then pins file
        operands with ``O_NOFOLLOW`` so a post-check symlink swap cannot
        disclose outside bytes.
        """
        confined: list[str] = [argv[0]]
        for arg in argv[1:]:
            if not arg:
                confined.append(arg)
                continue
            opt = _long_option_name(arg)
            if opt in _PATH_LIST_OPTION_NAMES:
                raise ToolInvocationError(
                    (
                        f"Option '--{opt}' is not permitted: path-list files can "
                        "name locations outside the tool's permitted root."
                    ),
                    tool_name=self.name,
                    raw_output=command,
                )
            if arg.startswith("-") and "=" in arg:
                option, value = arg.split("=", 1)
                if value:
                    resolved = resolve_within_root(self._root, value, self.name)
                    if resolved.exists():
                        confined.append(f"{option}={resolved}")
                    else:
                        confined.append(arg)
                else:
                    confined.append(arg)
                continue
            if arg.startswith("-"):
                confined.append(arg)
                continue
            resolved = resolve_within_root(self._root, arg, self.name)
            # Only rewrite existing filesystem operands; keep plain tokens
            # (echo args, sleep duration) as the caller wrote them.
            if resolved.exists():
                confined.append(str(resolved))
            else:
                confined.append(arg)
        return confined

    def _pin_nofollow_argv(
        self, confined: Sequence[str], command: str
    ) -> tuple[list[str], list[int]]:
        """Replace existing file path operands with /dev/fd/N opened O_NOFOLLOW."""
        nofollow = getattr(os, "O_NOFOLLOW", 0)
        if nofollow == 0:
            # Platform without O_NOFOLLOW: abs paths only (best effort).
            return list(confined), []
        pinned: list[str] = [confined[0]]
        held: list[int] = []
        try:
            for arg in confined[1:]:
                if not arg or (arg.startswith("-") and "=" not in arg):
                    pinned.append(arg)
                    continue
                if arg.startswith("-") and "=" in arg:
                    option, value = arg.split("=", 1)
                    if not value:
                        pinned.append(arg)
                        continue
                    path = Path(value)
                    if not path.is_absolute() or not path.is_file():
                        pinned.append(arg)
                        continue
                    fd = self._open_nofollow(path, command, nofollow)
                    held.append(fd)
                    pinned.append(f"{option}=/dev/fd/{fd}")
                    continue
                path = Path(arg)
                if not path.is_absolute() or not path.is_file():
                    pinned.append(arg)
                    continue
                fd = self._open_nofollow(path, command, nofollow)
                held.append(fd)
                pinned.append(f"/dev/fd/{fd}")
            return pinned, held
        except Exception:
            for fd in held:
                os.close(fd)
            raise

    def _open_nofollow(self, path: Path, command: str, nofollow: int) -> int:
        """Open path without following a final-component symlink."""
        try:
            fd = os.open(str(path), os.O_RDONLY | nofollow)
        except OSError as exc:
            raise ToolInvocationError(
                f"Path '{path}' could not be opened without following a symlink: {exc}",
                tool_name=self.name,
                raw_output=command,
            ) from exc
        try:
            # Confirm the opened inode still resolves under the granted root.
            opened = Path(f"/proc/self/fd/{fd}").resolve()
            if opened != self._root and not opened.is_relative_to(self._root):
                os.close(fd)
                raise ToolInvocationError(
                    f"Path '{path}' resolves outside the tool's permitted root.",
                    tool_name=self.name,
                    raw_output=command,
                )
        except ToolInvocationError:
            raise
        except OSError:
            # Non-Linux: trust O_NOFOLLOW + prior resolve.
            pass
        return fd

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
        self, argv: Sequence[str], timeout: int, command: str
    ) -> "subprocess.CompletedProcess[str]":
        """Re-check paths, pin files with O_NOFOLLOW, then run in the root."""
        confined = self._require_paths_within_root(argv, command)
        pinned, held = self._pin_nofollow_argv(confined, command)
        try:
            return subprocess.run(
                pinned,
                shell=False,
                cwd=str(self._root),
                capture_output=True,
                text=True,
                timeout=timeout,
                env=_scrubbed_child_env(),
                pass_fds=tuple(held),
            )
        finally:
            for fd in held:
                os.close(fd)

    async def acall(self, tool_input: ShellInput) -> ToolOutput:
        command = tool_input.command
        if not self._security.validate_input(command):
            raise ToolInvocationError(
                "Command was rejected by the security manager.",
                tool_name=self.name,
                raw_output=command,
            )
        try:
            argv = _parse_argv(command)
            self._require_allowed(argv, command)
            # Absolute scrubbed-PATH binary; never ambient PATH / planted basename.
            argv = [_resolve_scrubbed_binary(argv[0]), *argv[1:]]
            self._require_paths_within_root(argv, command)
            timeout = self._resolve_timeout(tool_input.timeout)
            completed = await asyncio.to_thread(self._run, argv, timeout, command)
        except subprocess.TimeoutExpired as exc:
            return ShellResult(
                command=command,
                exit_code=-1,
                stdout=_to_text(exc.stdout),
                stderr=_to_text(exc.stderr),
                timed_out=True,
            )
        except ToolInvocationError:
            raise
        except ValueError as exc:
            if "null" in str(exc).lower():
                raise ToolInvocationError(
                    f"Command contains an embedded NUL: {exc}",
                    tool_name=self.name,
                    raw_output=command,
                ) from exc
            raise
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
