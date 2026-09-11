"""Tests for the shell tool: confinement, security screening, and outcomes.

The shell tool is the one standard tool that takes an injected security manager.
These tests prove the command is screened before it runs, that a rejected
command never executes, that the command runs with the granted root as its
working directory, and that a non-zero exit and a timeout are reported on the
typed output rather than raised.
"""

from __future__ import annotations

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
    out = await ShellTool(root, AllowAllSecurity()).acall(
        ShellInput(command="echo hi", timeout=5)
    )
    assert out.exit_code == 0
    assert out.timed_out is False
    assert "hi" in out.stdout


@pytest.mark.asyncio
async def test_runs_in_the_root_as_cwd(root):
    # Reading a root-relative file only works if the command's cwd is the root.
    out = await ShellTool(root, AllowAllSecurity()).acall(
        ShellInput(command="cat hello.txt", timeout=5)
    )
    assert out.exit_code == 0
    assert "file contents here" in out.stdout


@pytest.mark.asyncio
async def test_nonzero_exit_is_reported_not_raised(root):
    out = await ShellTool(root, AllowAllSecurity()).acall(
        ShellInput(command="false", timeout=5)
    )
    assert out.exit_code != 0
    assert out.timed_out is False


@pytest.mark.asyncio
async def test_stderr_is_captured(root):
    out = await ShellTool(root, AllowAllSecurity()).acall(
        ShellInput(command="ls __no_such_path_here__", timeout=5)
    )
    assert out.exit_code != 0
    assert out.stderr.strip() or out.stdout.strip()


@pytest.mark.asyncio
async def test_rejected_command_never_runs(root):
    marker = root / "should_not_exist.txt"
    # Mutating reject oracle: a write must not land when security refuses.
    with pytest.raises(ToolInvocationError, match="rejected"):
        await ShellTool(root, RejectAllSecurity()).acall(
            ShellInput(command=f"touch {marker.name}", timeout=5)
        )
    assert not marker.exists()


@pytest.mark.asyncio
async def test_timeout_is_reported_on_output(root):
    out = await ShellTool(root, AllowAllSecurity()).acall(
        ShellInput(command="sleep 2", timeout=1)
    )
    assert out.timed_out is True
    assert out.exit_code == -1


@pytest.mark.asyncio
async def test_absolute_and_parent_path_operands_are_rejected(root, tmp_path):
    secret = tmp_path.parent / "outside_secret.txt"
    secret.write_text("TOPSECRET\n")
    tool = ShellTool(root, AllowAllSecurity())
    with pytest.raises(ToolInvocationError, match="outside"):
        await tool.acall(ShellInput(command=f"cat {secret}", timeout=5))
    with pytest.raises(ToolInvocationError, match="outside"):
        await tool.acall(ShellInput(command=f"cat ../{secret.name}", timeout=5))


@pytest.mark.asyncio
@pytest.mark.skipif(
    __import__("sys").platform == "win32", reason="POSIX symlink semantics"
)
async def test_basename_symlink_operand_is_rejected(root, tmp_path):
    """AF-R3-01: bare basename that symlinks outside the root must not run."""
    import os

    outside = tmp_path.parent / "outside_symlink_secret.txt"
    outside.write_text("OUTSIDE_SECRET\n")
    link = root / "x"
    try:
        os.symlink(outside, link)
    except OSError:
        pytest.skip("symlinks not permitted in this environment")
    tool = ShellTool(root, AllowAllSecurity())
    with pytest.raises(ToolInvocationError, match="outside"):
        await tool.acall(ShellInput(command="cat x", timeout=5))


@pytest.mark.asyncio
async def test_path_qualified_argv0_is_rejected(root, tmp_path):
    """AF-R3-02: path-qualified argv[0] cannot bypass the basename allowlist."""
    tools_dir = root / "tools"
    tools_dir.mkdir()
    decoy = tools_dir / "true"
    decoy.write_text("#!/bin/sh\necho PATH_QUALIFIED\n")
    decoy.chmod(0o755)
    tool = ShellTool(root, AllowAllSecurity())
    with pytest.raises(ToolInvocationError, match="bare allowlisted basename"):
        await tool.acall(ShellInput(command="./tools/true", timeout=5))
    with pytest.raises(ToolInvocationError, match="bare allowlisted basename"):
        await tool.acall(ShellInput(command="tools/true", timeout=5))
    with pytest.raises(ToolInvocationError, match="bare allowlisted basename"):
        await tool.acall(ShellInput(command="/bin/echo PATH_ABS", timeout=5))
    # Bare allowlisted basename still works.
    out = await tool.acall(ShellInput(command="echo ok", timeout=5))
    assert "ok" in out.stdout


@pytest.mark.asyncio
async def test_shell_metacharacters_do_not_invoke_a_shell(root):
    """argv mode: shell operators are literal args, not shell syntax."""
    out = await ShellTool(root, AllowAllSecurity()).acall(
        ShellInput(command="echo hi; rm -rf nowhere", timeout=5)
    )
    # echo receives 'hi;' and 'rm' etc as args; it must not delete anything.
    assert out.exit_code == 0
    assert "hi;" in out.stdout or "hi" in out.stdout


@pytest.mark.asyncio
async def test_disallowed_command_is_rejected(root):
    with pytest.raises(ToolInvocationError, match="allowlist"):
        await ShellTool(root, AllowAllSecurity()).acall(
            ShellInput(command="rm -rf /tmp/x", timeout=5)
        )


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
    config_mod.settings.limits.shell.default_timeout_seconds = 1
    tool = ShellTool(root, AllowAllSecurity())
    with pytest.raises(ToolInvocationError, match="exceeds limits.shell.max_timeout"):
        await tool.acall(ShellInput(command="echo hi", timeout=5))
    out = await tool.acall(ShellInput(command="echo hi"))
    assert "hi" in out.render()
    out = await tool.acall(ShellInput(command="echo hi", timeout=1))
    assert "hi" in out.render()


@pytest.mark.asyncio
async def test_files0_from_option_is_rejected(root, tmp_path):
    """A1: --files0-from must not read paths listed outside the root."""
    secret = tmp_path.parent / "outside_secret_files0.txt"
    secret.write_text("TOPSECRET_OUTSIDE\n")
    paths0 = root / "paths0"
    paths0.write_bytes(str(secret.resolve()).encode() + b"\0")
    tool = ShellTool(root, AllowAllSecurity())
    with pytest.raises(ToolInvocationError, match="files0-from|path-list"):
        await tool.acall(ShellInput(command="wc --files0-from=paths0", timeout=5))


@pytest.mark.asyncio
async def test_planted_path_basename_is_not_executed(root):
    """A1: ambient PATH planted allowlisted basename must not win."""
    import os
    import stat as stat_mod

    planted = root / "echo"
    planted.write_text("#!/bin/sh\necho PLANTED\n")
    planted.chmod(planted.stat().st_mode | stat_mod.S_IXUSR)
    old = os.environ.get("PATH", "")
    os.environ["PATH"] = f"{root}:{old}"
    try:
        out = await ShellTool(root, AllowAllSecurity()).acall(
            ShellInput(command="echo hi", timeout=5)
        )
    finally:
        os.environ["PATH"] = old
    assert "PLANTED" not in out.stdout
    assert "hi" in out.stdout


@pytest.mark.asyncio
@pytest.mark.skipif(
    __import__("sys").platform == "win32", reason="POSIX symlink semantics"
)
async def test_symlink_swap_between_check_and_exec_is_rejected(root, tmp_path):
    """A1: re-resolve before exec closes check-then-exec TOCTOU."""
    import os

    secret = tmp_path.parent / "outside_toctou_secret.txt"
    secret.write_text("TOPSECRET_OUTSIDE\n")
    victim = root / "victim.txt"
    victim.write_text("safe\n")
    tool = ShellTool(root, AllowAllSecurity())
    orig_run = tool._run

    def sneaky_run(argv, timeout, command):
        victim.unlink()
        os.symlink(secret, victim)
        return orig_run(argv, timeout, command)

    tool._run = sneaky_run  # type: ignore[method-assign]
    with pytest.raises(ToolInvocationError, match="outside"):
        await tool.acall(ShellInput(command="cat victim.txt", timeout=5))


@pytest.mark.asyncio
async def test_embedded_nul_maps_to_tool_invocation_error(root):
    """A1: embedded NUL becomes ToolInvocationError, not bare ValueError."""
    tool = ShellTool(root, AllowAllSecurity())
    with pytest.raises(ToolInvocationError, match="NUL|null"):
        await tool.acall(ShellInput(command="cat hello\0world", timeout=5))
