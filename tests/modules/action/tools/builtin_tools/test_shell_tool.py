"""Tests for the shell tool: confinement, security screening, and outcomes.

The shell tool is the one standard tool that takes an injected security manager.
These tests prove the command is screened before it runs, that a rejected
command never executes, that the command runs with the granted root as its
working directory, and that a non-zero exit and a timeout are reported on the
typed output rather than raised.
"""

from __future__ import annotations

import asyncio
import os
from pathlib import Path
from typing import Any, Optional

import pytest

from fairlib.core.errors import ConfigurationError, ToolInvocationError
from fairlib.core.interfaces.security import AbstractSecurityManager
from fairlib.core.interfaces.tools import SideEffect
from fairlib.modules.action.tools.builtin_tools.shell_tool import (
    ShellInput,
    ShellTool,
    _to_text,
)


class AllowAllSecurity(AbstractSecurityManager):
    """A security manager that screens nothing - the allow path under test."""

    def validate_input(self, input_data: Any, schema: Optional[dict] = None) -> bool:
        return True

    def sandbox_code_execution(self, code: str, language: str = "python") -> Any:
        return None

    async def asandbox_code_execution(self, code: str, language: str = "python") -> Any:
        return None


class RejectAllSecurity(AllowAllSecurity):
    """A security manager that rejects every command - the deny path under test."""

    def validate_input(self, input_data: Any, schema: Optional[dict] = None) -> bool:
        return False


@pytest.fixture()
def root(tmp_path: Path) -> Path:
    (tmp_path / "hello.txt").write_text("file contents here\n")
    return tmp_path


def test_requires_security_manager(root):
    with pytest.raises(ConfigurationError):
        ShellTool(root, None)


def test_declares_mutating_contract(root):
    tool = ShellTool(root, AllowAllSecurity())
    assert tool.side_effect is SideEffect.MUTATING
    assert tool.required_capability == "shell.exec"


@pytest.mark.asyncio
async def test_runs_command_and_captures_stdout(root):
    out = await ShellTool(root, AllowAllSecurity()).acall(ShellInput(command="echo hi"))
    assert out.exit_code == 0
    assert out.timed_out is False
    assert "hi" in out.stdout


@pytest.mark.asyncio
async def test_runs_in_the_root_as_cwd(root):
    # Reading a root-relative file only works if the command's cwd is the root.
    out = await ShellTool(root, AllowAllSecurity()).acall(
        ShellInput(command="cat hello.txt")
    )
    assert out.exit_code == 0
    assert "file contents here" in out.stdout


@pytest.mark.asyncio
async def test_nonzero_exit_is_reported_not_raised(root):
    out = await ShellTool(root, AllowAllSecurity()).acall(ShellInput(command="exit 3"))
    assert out.exit_code == 3
    assert out.timed_out is False


@pytest.mark.asyncio
async def test_stderr_is_captured(root):
    out = await ShellTool(root, AllowAllSecurity()).acall(
        ShellInput(command="ls __no_such_path_here__ 1>&2")
    )
    assert out.exit_code != 0
    assert out.stderr.strip()


@pytest.mark.asyncio
async def test_rejected_command_never_runs(root):
    marker = root / "should_not_exist.txt"
    with pytest.raises(ToolInvocationError, match="rejected"):
        await ShellTool(root, RejectAllSecurity()).acall(
            ShellInput(command=f"touch {marker.name}")
        )
    assert not marker.exists()


@pytest.mark.asyncio
async def test_timeout_is_reported_on_output(root):
    out = await ShellTool(root, AllowAllSecurity()).acall(
        ShellInput(command="sleep 2", timeout=1)
    )
    assert out.timed_out is True
    assert out.exit_code == -1


def test_to_text_handles_bytes_str_and_none():
    # TimeoutExpired carries partial output as raw bytes even under text=True;
    # the decode helper must accept bytes, str, and None without raising.
    assert _to_text(None) == ""
    assert _to_text("plain") == "plain"
    assert _to_text(b"bytes here") == "bytes here"
    # invalid UTF-8 is replaced, not raised (U+FFFD per replaced byte)
    assert _to_text(b"\xff\xfe") == "\ufffd\ufffd"


@pytest.mark.asyncio
async def test_timeout_ceiling_reads_settings(root, restore_settings_singleton):
    import fairlib.core.config as config_mod

    config_mod.settings.limits.shell.max_timeout_seconds = 2
    tool = ShellTool(root, AllowAllSecurity())
    with pytest.raises(ToolInvocationError, match="exceeds limits.shell.max_timeout"):
        await tool.acall(ShellInput(command="echo hi", timeout=5))
    with pytest.raises(ToolInvocationError, match="No timeout was requested"):
        await tool.acall(ShellInput(command="echo hi"))
    out = await tool.acall(ShellInput(command="echo hi", timeout=1))
    assert "hi" in out.render()


@pytest.mark.asyncio
async def test_rejects_absolute_path_outside_root(root, tmp_path):
    outside = tmp_path.parent / "shell_outside_leak.txt"
    outside.write_text("LEAK\n")
    tool = ShellTool(root, AllowAllSecurity())
    with pytest.raises(ToolInvocationError, match="outside the tool's permitted root"):
        await tool.acall(ShellInput(command=f"cat {outside}"))


@pytest.mark.asyncio
async def test_rejects_parent_traversal_outside_root(root):
    tool = ShellTool(root, AllowAllSecurity())
    with pytest.raises(ToolInvocationError, match="outside the tool's permitted root"):
        await tool.acall(ShellInput(command="cat ../hello.txt"))


@pytest.mark.asyncio
async def test_cancellation_terminates_subprocess(root):
    tool = ShellTool(root, AllowAllSecurity())
    pid_file = root / "sleep.pid"
    task = asyncio.create_task(
        tool.acall(ShellInput(command="sh -c 'echo $$ > sleep.pid; exec sleep 30'"))
    )
    for _ in range(50):
        if pid_file.exists() and pid_file.read_text().strip().isdigit():
            break
        if task.done():
            break
        await asyncio.sleep(0.05)
    assert pid_file.exists(), f"subprocess did not start; task={task}"
    child_pid = int(pid_file.read_text().strip())
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    await asyncio.sleep(0.5)
    try:
        os.kill(child_pid, 0)
        still_alive = True
    except ProcessLookupError:
        still_alive = False
    assert still_alive is False
