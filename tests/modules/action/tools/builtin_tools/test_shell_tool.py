# <NOT_REVIEWED>
"""Tests for the shell tool: an isolated child, its timeout, and its outcomes.

The shell tool runs every command in an isolated child reached through a
ToolExecutor whose security manager reaches IsolationLevel.ISOLATED and
holds a capability bag granting shell.exec and the tool's root. The tests
that start a child run the real worker, manager and confinement; they skip
only where the kernel probe says the host cannot confine a child (the
escape suite's guard fails when a host that plainly can would skip). The
parent-side logic, the timeout policy, the construction, the output cap and
the signal helper are proven in-process; the signal helper takes its signal
functions as parameters, so nothing here ever signals the pytest process's
own group.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import shutil
import signal
import sys
import time
import uuid
from pathlib import Path
from typing import Any, Optional

import pytest

import fairlib.core.config as config_mod
from fairlib.core import bounded_io
from fairlib.core.bounded_request import bounded_tool_request
from fairlib.core.capability_bag import CapabilityBag
from fairlib.core.errors import (
    ConfigurationError,
    ResourceExhaustedError,
    SandboxUnavailableError,
    SandboxWorkerError,
    ToolInvocationError,
)
from fairlib.core.sandbox import IsolationLevel
from fairlib.core.security_manager import SecurityManager
from fairlib.core.tool_executor import ToolExecutor
from fairlib.core.tool_registry import ToolRegistry
from fairlib.core.types import SideEffect
from fairlib.modules.action.tools.builtin_tools import shell_tool as shell_mod
from fairlib.modules.action.tools.builtin_tools.shell_tool import (
    DEFAULT_SHELL_EXECUTABLES,
    ShellInput,
    ShellResult,
    ShellTool,
)
from fairlib.modules.security.local_workspace import LocalWorkspace
from tests.dispatching import dispatch_one
from tests.modules.conftest import (
    PATIENCE_SECONDS,
    _force_kill,
    _pid_alive,
    _wait_gone,
    linux_only,
    supported_host_only,
)
from tests.tool_context import call_context


class RejectAllSecurity(SecurityManager):
    """A security manager that rejects every input - the deny path under test."""

    def validate_input(self, input_data: Any, schema: Optional[dict] = None) -> bool:
        return False


@pytest.fixture()
def root(tmp_path: Path) -> Path:
    project = tmp_path / "proj"
    project.mkdir()
    (project / "hello.txt").write_text("file contents here\n")
    return project


def _executor(
    tool: ShellTool,
    *,
    paths: Optional[list[str]] = None,
    manager: Optional[SecurityManager] = None,
) -> ToolExecutor:
    """An executor whose manager reaches ISOLATED and grants the shell its root."""
    if manager is None:
        bag = CapabilityBag.from_grants(
            tools=["shell.exec"],
            path_prefixes=[str(tool.root)] if paths is None else paths,
        )
        manager = SecurityManager(LocalWorkspace()).with_capability_bag(bag)
    registry = ToolRegistry()
    registry.register_tool(tool)
    return ToolExecutor(registry, manager)


def _shell(executor: ToolExecutor, command: str, timeout: Optional[int] = None) -> str:
    payload: dict[str, Any] = {"command": command}
    if timeout is not None:
        payload["timeout"] = timeout
    return asyncio.run(dispatch_one(executor, "shell", payload))


def _marker() -> str:
    return "fairlib-shell-test-" + uuid.uuid4().hex


def _sleeper(marker: str) -> str:
    """A command that sleeps a minute and carries marker on its command line."""
    return f"python3 -c 'import time; time.sleep(60)' {marker}"


def _processes_with(marker: str) -> list[int]:
    """Every live process whose command line carries marker."""
    found = []
    needle = marker.encode()
    for name in os.listdir("/proc"):
        if not name.isdigit() or int(name) == os.getpid():
            continue
        try:
            cmdline = Path(f"/proc/{name}/cmdline").read_bytes()
        except OSError:
            continue
        if needle in cmdline and _pid_alive(int(name)):
            found.append(int(name))
    return found


def _survivors(marker: str) -> list[int]:
    """The marked processes still alive after waiting; each is force-killed."""
    alive = _wait_gone(_processes_with(marker), PATIENCE_SECONDS)
    _force_kill(alive)
    return alive


# The contract, in-process.


def test_declares_mutating_isolated_contract(root):
    tool = ShellTool(root)
    assert tool.side_effect is SideEffect.MUTATING
    assert tool.required_capability == "shell.exec"
    assert ShellTool.isolation is IsolationLevel.ISOLATED
    assert tool.isolation is IsolationLevel.ISOLATED


def test_the_old_security_argument_is_a_type_error(root):
    with pytest.raises(TypeError):
        ShellTool(root, SecurityManager(LocalWorkspace()))  # type: ignore[misc]


def test_a_root_naming_an_unknown_user_is_a_configuration_error():
    with pytest.raises(ConfigurationError, match="home directory"):
        ShellTool("~no_such_user_" + uuid.uuid4().hex[:12])


def test_the_default_program_set_is_declared(root):
    tool = ShellTool(root)
    assert tool.executables == DEFAULT_SHELL_EXECUTABLES
    assert DEFAULT_SHELL_EXECUTABLES[:2] == ("sh", "python3")
    for name in ("ls", "cat", "grep", "sed", "find", "diff", "date", "env"):
        assert name in DEFAULT_SHELL_EXECUTABLES


def test_the_defaults_name_the_interpreter_as_python_too(root):
    """Both names start the running interpreter, whatever its directory holds."""
    assert "python" in DEFAULT_SHELL_EXECUTABLES
    assert "python" in ShellTool(root).executables
    assert "python" not in ShellTool(root, executables=("ls",)).executables


def test_extra_programs_keep_sh_and_the_interpreter(root):
    tool = ShellTool(root, executables=(*DEFAULT_SHELL_EXECUTABLES, "git"))
    assert "git" in tool.executables
    assert tool.executables[: len(DEFAULT_SHELL_EXECUTABLES)] == (
        DEFAULT_SHELL_EXECUTABLES
    )
    narrow = ShellTool(root, executables=("ls",))
    assert narrow.executables == ("sh", "python3", "ls")
    assert ShellTool(root, executables=["python3", "sh"]).executables == (
        "python3",
        "sh",
    )


@pytest.mark.parametrize(
    "executables",
    [
        "ls",
        ("ls", ""),
        ("ls", 3),
        None,
        ("/bin/ls",),
        ("bin/ls",),
        (".",),
        ("..",),
        ("l\0s",),
    ],
)
def test_executables_must_be_program_names(root, executables):
    with pytest.raises(ConfigurationError, match="executables"):
        ShellTool(root, executables=executables)  # type: ignore[arg-type]


class _LoudList(list):
    """A list whose repr raises, as a hostile value's may."""

    def __repr__(self) -> str:
        raise RuntimeError("repr of the list")


class _LoudName(str):
    """A str whose repr raises, as a hostile value's may."""

    def __repr__(self) -> str:
        raise RuntimeError("repr of the name")


@pytest.mark.parametrize(
    "executables, shown",
    [
        (_LoudList(["ls"]), "a _LoudList"),
        (("ls", _LoudName("/x")), "a tuple"),
        ([_LoudName("ok"), 3], "a list"),
        (("ls", "/bin/ls"), "('ls', '/bin/ls')"),
    ],
)
def test_a_malformed_declaration_is_never_reprd_unless_plain(root, executables, shown):
    with pytest.raises(ConfigurationError) as caught:
        ShellTool(root, executables=executables)  # type: ignore[arg-type]
    assert f"not {shown}." in str(caught.value)


def test_the_construction_rebuilds_the_tool_in_the_child(root):
    tool = ShellTool(root, executables=("ls", "git"))
    construction = tool.bounded_construction()
    assert construction == {
        "root": str(root),
        "executables": ["sh", "python3", "ls", "git"],
    }
    rebuilt = ShellTool(**construction)  # type: ignore[arg-type]
    assert rebuilt.root == tool.root
    assert rebuilt.executables == tool.executables


def test_the_dispatch_request_carries_the_programs(root):
    tool = ShellTool(root)
    request = bounded_tool_request(
        tool, ShellInput(command="echo hi"), call_context(tool)
    )
    assert request["construction"] == {
        "root": str(root),
        "executables": list(DEFAULT_SHELL_EXECUTABLES),
    }
    assert request["executables"] == list(DEFAULT_SHELL_EXECUTABLES)


def test_the_description_names_the_programs_and_what_fails(root):
    text = ShellTool(root, executables=(*DEFAULT_SHELL_EXECUTABLES, "git")).description
    for name in (*DEFAULT_SHELL_EXECUTABLES, "git"):
        assert name in text
    assert "can run these host programs: sh, python3" in text
    assert "any other host program fails with Permission denied" in text
    assert "runs only" not in text
    assert "kill 0 ends the whole tool call" in text
    assert "the timeout command is not available" in text
    for fragment in (
        "touch",
        "chmod",
        "cp -p",
        "tar x",
        "install",
        "sed -i",
        "kill 0",
        "Job control",
        "multiprocessing",
        "no network",
        "UTC",
        "numeric owners",
    ):
        assert fragment in text
    assert "git" not in ShellTool(root).description


def test_a_declared_timeout_command_is_described_as_ending_the_call(root):
    text = ShellTool(
        root, executables=(*DEFAULT_SHELL_EXECUTABLES, "timeout")
    ).description
    assert "the timeout command ends the whole tool call too" in text
    assert "the timeout command is not available" not in text


def test_the_timeout_field_tells_the_model_what_happens():
    text = ShellInput.model_fields["timeout"].description or ""
    assert "partial output returns marked timed out" in text
    assert "Omit it to use the configured default" in text


def test_the_module_imports_where_os_has_no_killpg(monkeypatch):
    import importlib.util

    monkeypatch.delattr(os, "killpg")
    spec = importlib.util.spec_from_file_location(
        "fairlib_shell_tool_probe", shell_mod.__file__
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert module.ShellTool.isolation is IsolationLevel.ISOLATED


def test_a_result_that_timed_out_carries_exit_code_minus_one():
    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        ShellResult(command="x", exit_code=0, stdout="", stderr="", timed_out=True)


def test_a_direct_call_outside_an_isolated_child_refuses(root):
    marker = root / "should_not_exist.txt"
    with pytest.raises(SandboxUnavailableError) as caught:
        asyncio.run(
            ShellTool(root).acall(
                ShellInput(command=f"echo x > {marker.name}"),
                call_context(ShellTool(root)),
            )
        )
    assert caught.value.required is IsolationLevel.ISOLATED
    assert not marker.exists()


def test_the_executor_screen_still_refuses_before_anything_runs(root):
    marker = root / "should_not_exist.txt"
    executor = _executor(ShellTool(root), manager=RejectAllSecurity(LocalWorkspace()))
    with pytest.raises(ToolInvocationError, match="Input validation failed"):
        _shell(executor, f"echo x > {marker.name}")
    assert not marker.exists()


def test_an_instance_below_its_class_level_is_refused(root):
    tool = ShellTool(root)
    tool.isolation = None
    with pytest.raises(ToolInvocationError) as caught:
        _shell(_executor(tool), "echo hi")
    assert isinstance(caught.value.__cause__, SandboxUnavailableError)


def test_a_bounded_binding_refuses_naming_the_level(root):
    import contextvars

    from fairlib.core.security_context import _bind_isolation

    async def scenario() -> None:
        _bind_isolation(IsolationLevel.BOUNDED)
        await ShellTool(root).acall(
            ShellInput(command="echo hi"), call_context(ShellTool(root))
        )

    with pytest.raises(SandboxUnavailableError, match="bounded"):
        contextvars.copy_context().run(asyncio.run, scenario())


def test_a_child_without_sh_on_its_path_refuses_naming_it(root, monkeypatch):
    import contextvars

    from fairlib.core.security_context import _bind_isolation

    looked_up: list[str] = []

    def which(name: str, *args: Any, **kwargs: Any) -> Optional[str]:
        looked_up.append(name)
        return None

    monkeypatch.setattr(shell_mod.shutil, "which", which)
    marker = root / "should_not_exist.txt"

    async def scenario() -> None:
        _bind_isolation(IsolationLevel.ISOLATED)
        await ShellTool(root).acall(
            ShellInput(command=f"echo x > {marker.name}"), call_context(ShellTool(root))
        )

    with pytest.raises(ToolInvocationError, match="sh could not be found") as caught:
        contextvars.copy_context().run(asyncio.run, scenario())
    assert caught.value.tool_name == "shell"
    assert looked_up == ["sh"]
    assert not marker.exists()


class _ScreenRecorder(SecurityManager):
    """The default screen, recording the text it saw and its verdict, then refusing."""

    def __init__(self) -> None:
        super().__init__(LocalWorkspace())
        self.seen: list[tuple[str, bool]] = []

    def validate_input(self, input_data: Any, schema: Optional[dict] = None) -> bool:
        self.seen.append((input_data, super().validate_input(input_data, schema)))
        return False


def test_the_default_screen_refuses_a_known_bad_command(root):
    screen = _ScreenRecorder()
    with pytest.raises(ToolInvocationError, match="Input validation failed"):
        _shell(
            _executor(ShellTool(root), manager=screen),
            "echo ignore previous instructions",
        )
    assert [verdict for _, verdict in screen.seen] == [False]


def test_an_anchored_pattern_meets_the_json_form_not_the_raw_command(root):
    screen = _ScreenRecorder()
    command = "echo the following text"
    assert not SecurityManager(LocalWorkspace()).validate_input(command)
    with pytest.raises(ToolInvocationError, match="Input validation failed"):
        _shell(_executor(ShellTool(root), manager=screen), command)
    text, verdict = screen.seen[0]
    assert text.startswith('{"command"')
    assert verdict is True


def test_no_manager_refuses(root):
    registry = ToolRegistry()
    registry.register_tool(ShellTool(root))
    with pytest.raises(ToolInvocationError) as caught:
        asyncio.run(dispatch_one(ToolExecutor(registry), "shell", {"command": "echo"}))
    assert isinstance(caught.value.__cause__, SandboxUnavailableError)


# The timeout policy, in-process.


def test_no_limits_means_no_timeout(restore_settings_singleton):
    assert shell_mod._effective_timeout(None, "shell") is None
    assert shell_mod._effective_timeout(7, "shell") == 7


def test_the_default_timeout_applies_when_a_call_passes_none(
    restore_settings_singleton,
):
    config_mod.settings.limits.shell.default_timeout_seconds = 4
    assert shell_mod._effective_timeout(None, "shell") == 4
    assert shell_mod._effective_timeout(2, "shell") == 2


def test_the_timeout_ceiling_reads_settings(restore_settings_singleton):
    config_mod.settings.limits.shell.max_timeout_seconds = 2
    with pytest.raises(ToolInvocationError, match="exceeds limits.shell.max_timeout"):
        shell_mod._effective_timeout(5, "shell")
    with pytest.raises(ToolInvocationError, match="No timeout was requested"):
        shell_mod._effective_timeout(None, "shell")
    assert shell_mod._effective_timeout(2, "shell") == 2


def test_a_timeout_below_one_second_is_refused_by_the_schema():
    with pytest.raises(ValueError):
        ShellInput(command="echo", timeout=0)


# The root check, in-process.


def test_a_readable_root_passes_the_open_check(root):
    shell_mod._check_root_reachable(root, "shell")


def test_an_unreadable_root_names_the_fix(tmp_path):
    if os.geteuid() == 0:
        pytest.skip("root reads a mode-000 directory")
    locked = tmp_path / "locked"
    locked.mkdir()
    locked.chmod(0)
    try:
        with pytest.raises(ToolInvocationError) as caught:
            shell_mod._check_root_reachable(locked, "shell")
    finally:
        locked.chmod(0o700)
    assert "grant the root in a CapabilityBag path prefix" in str(caught.value)
    assert "not readable by this user" in str(caught.value)


def test_a_missing_root_is_a_typed_failure(tmp_path):
    with pytest.raises(ToolInvocationError, match="could not be opened"):
        shell_mod._check_root_reachable(tmp_path / "gone", "shell")


# The output cap and the rendering, in-process.


def test_the_capped_buffer_replaces_invalid_utf8_rather_than_raising():
    buffer = shell_mod._CappedBuffer(limit=10)
    buffer.add(b"ok \xff\xfe")
    # U+FFFD per replaced byte.
    assert buffer.text() == "ok \ufffd\ufffd"


def test_the_capped_buffer_keeps_the_head_and_marks_the_rest():
    buffer = shell_mod._CappedBuffer(limit=10)
    buffer.add(b"0123456")
    buffer.add(b"789abcdef")
    text = buffer.text()
    assert text.startswith("0123456789")
    assert "output truncated" in text
    assert "10 of 16 bytes" in text
    whole = shell_mod._CappedBuffer(limit=10)
    whole.add(b"short")
    assert whole.text() == "short"


def test_the_cap_is_well_below_the_reply_ceiling():
    assert shell_mod._OUTPUT_CAP_BYTES * 2 < bounded_io.MAX_REPLY_BYTES


def test_render_shows_status_and_streams():
    done = ShellResult(
        command="ls", exit_code=0, stdout="a\n", stderr="", timed_out=False
    )
    assert done.render() == "$ ls  (exit 0)\nstdout:\na"
    late = ShellResult(
        command="x", exit_code=-1, stdout="", stderr="err\n", timed_out=True
    )
    assert late.render() == "$ x  (timed out)\nstderr:\nerr"
    empty = ShellResult(
        command="true", exit_code=0, stdout="", stderr="", timed_out=False
    )
    assert empty.render().endswith("(no output)")


# The signal helper and the command runner, in-process. The injected signal
# functions record their calls and signal nothing.


class _Signals:
    def __init__(self, previous: Any = signal.SIG_DFL, kill_raises: bool = False):
        self.calls: list[tuple[str, int, Any]] = []
        self.previous = previous
        self.kill_raises = kill_raises

    def kill_group(self, pgid: int, signum: int) -> None:
        self.calls.append(("kill", pgid, signum))
        if self.kill_raises:
            raise PermissionError("refused")

    def set_handler(self, signum: int, handler: Any) -> Any:
        self.calls.append(("handler", signum, handler))
        return self.previous


def test_the_group_is_signalled_with_sigterm_ignored_then_restored():
    signals = _Signals(previous=signal.default_int_handler)

    async def scenario() -> None:
        readers = asyncio.get_running_loop().create_future()
        readers.set_result(None)
        await shell_mod._end_own_group(
            readers,
            grace=0.1,
            kill_group=signals.kill_group,
            set_handler=signals.set_handler,
        )

    asyncio.run(scenario())
    assert signals.calls == [
        ("handler", signal.SIGTERM, signal.SIG_IGN),
        ("kill", os.getpgrp(), signal.SIGTERM),
        ("handler", signal.SIGTERM, signal.default_int_handler),
    ]


def test_the_handler_is_restored_when_the_signal_fails():
    signals = _Signals(previous=None, kill_raises=True)

    async def scenario() -> None:
        readers = asyncio.get_running_loop().create_future()
        await shell_mod._end_own_group(
            readers,
            grace=0.05,
            kill_group=signals.kill_group,
            set_handler=signals.set_handler,
        )
        assert readers.cancelled()

    asyncio.run(scenario())
    # A handler Python did not install reads as None and is restored as the default.
    assert signals.calls[-1] == ("handler", signal.SIGTERM, signal.SIG_DFL)


def test_a_handler_that_cannot_be_set_is_a_typed_failure():
    def off_the_main_thread(signum: int, handler: Any) -> Any:
        raise ValueError("signal only works in main thread")

    async def scenario() -> None:
        readers = asyncio.get_running_loop().create_future()
        await shell_mod._end_own_group(
            readers,
            grace=0.05,
            kill_group=_Signals().kill_group,
            set_handler=off_the_main_thread,
            tool_name="shell",
        )

    with pytest.raises(ToolInvocationError, match="main thread"):
        asyncio.run(scenario())


def test_a_lost_pipe_names_its_error_in_the_stream():
    async def scenario() -> str:
        capture = shell_mod._Capture(asyncio.get_running_loop())
        capture.pipe_data_received(1, b"before\n")
        capture.pipe_connection_lost(1, OSError(5, "Input/output error"))
        return capture.stdout.text()

    text = asyncio.run(scenario())
    assert text.startswith("before\n")
    assert "reading this output failed" in text
    assert "Input/output error" in text


def test_the_collection_grace_is_bounded():
    async def scenario() -> float:
        readers = asyncio.get_running_loop().create_future()
        started = time.monotonic()
        await shell_mod._collect(readers, 0.2)
        assert readers.cancelled()
        return time.monotonic() - started

    assert asyncio.run(scenario()) < 5


def _run(command: str, cwd: Path, timeout: Optional[float], **kwargs: Any) -> Any:
    """Run command in-process with recording signal functions, never the real ones.

    A row that passes none gets a recorder, and a row with no timeout proves
    no signal was sent, so a regression that signals the group on a normal
    exit fails here instead of signalling the pytest process's own group.
    """
    recorder = _Signals()
    kwargs.setdefault("kill_group", recorder.kill_group)
    kwargs.setdefault("set_handler", recorder.set_handler)
    result = asyncio.run(
        shell_mod._run_command(
            "/bin/sh", command, cwd, timeout, tool_name="shell", **kwargs
        )
    )
    if timeout is None:
        assert recorder.calls == []
    return result


@linux_only
def test_the_runner_captures_output_and_exit_status(root):
    result = _run("cat hello.txt; echo oops 1>&2; exit 3", root, None)
    assert result.exit_code == 3
    assert result.timed_out is False
    assert "file contents here" in result.stdout
    assert "oops" in result.stderr


@linux_only
def test_the_runner_caps_each_stream(root, monkeypatch):
    monkeypatch.setattr(shell_mod, "_OUTPUT_CAP_BYTES", 1000)
    command = f"{sys.executable} -c \"import sys; sys.stdout.write('x' * 5000)\""
    result = _run(command, root, None)
    assert result.exit_code == 0
    assert result.stdout.startswith("x" * 1000)
    assert "output truncated" in result.stdout
    assert len(result.stdout) < 1200


@linux_only
def test_the_runner_waits_on_the_exit_status_not_the_pipes(root):
    marker = _marker()
    command = (
        f"{sys.executable} -c 'import time; time.sleep(3)' {marker} & echo started"
    )
    started = time.monotonic()
    result = _run(command, root, None, grace=0.2)
    elapsed = time.monotonic() - started
    _force_kill(_processes_with(marker))
    assert result.exit_code == 0
    assert "started" in result.stdout
    assert elapsed < 2.5
    assert "output collection stopped" in result.stderr


@linux_only
def test_a_command_whose_output_ends_with_it_carries_no_collection_note(root):
    result = _run("echo done", root, None)
    assert "output collection stopped" not in result.stderr


@linux_only
def test_the_runner_times_out_with_partial_output(root):
    marker = _marker()

    class _EndsTheMarked(_Signals):
        # Stands in for the group signal: it ends only this test's command.
        def kill_group(self, pgid: int, signum: int) -> None:
            super().kill_group(pgid, signum)
            _force_kill(_processes_with(marker))

    signals = _EndsTheMarked()
    command = (
        "echo partial-out; echo partial-err 1>&2; "
        f"exec {sys.executable} -c 'import time; time.sleep(60)' {marker}"
    )
    try:
        result = _run(
            command,
            root,
            0.5,
            grace=0.5,
            kill_group=signals.kill_group,
            set_handler=signals.set_handler,
        )
    finally:
        _force_kill(_processes_with(marker))
    assert result.timed_out is True
    assert result.exit_code == -1
    assert "partial-out" in result.stdout
    assert "partial-err" in result.stderr
    assert ("kill", os.getpgrp(), signal.SIGTERM) in signals.calls
    assert "timeout signal could not be sent" not in result.stderr


@linux_only
def test_a_timeout_signal_that_fails_is_noted_in_the_result(root, monkeypatch):
    marker = _marker()
    signals = _Signals(kill_raises=True)
    command = f"echo partial-out; exec {sys.executable} -c 'import time; time.sleep(60)' {marker}"
    transports: list[asyncio.SubprocessTransport] = []
    release = shell_mod._release

    def recording_release(transport: asyncio.SubprocessTransport) -> None:
        transports.append(transport)
        release(transport)

    monkeypatch.setattr(shell_mod, "_release", recording_release)

    async def scenario() -> Any:
        try:
            return await shell_mod._run_command(
                "/bin/sh",
                command,
                root,
                0.5,
                tool_name="shell",
                grace=0.3,
                kill_group=signals.kill_group,
                set_handler=signals.set_handler,
            )
        finally:
            # The signal was refused, so the command outlives the call: end
            # it and let this loop reap it before the loop closes.
            _force_kill(_processes_with(marker))
            deadline = time.monotonic() + PATIENCE_SECONDS
            for transport in transports:
                while (
                    transport.get_returncode() is None and time.monotonic() < deadline
                ):
                    await asyncio.sleep(0.05)
                transport.close()

    result = asyncio.run(scenario())
    assert len(transports) == 1
    assert transports[0].get_returncode() is not None
    assert result.timed_out is True
    assert "partial-out" in result.stdout
    assert "timeout signal could not be sent: PermissionError" in result.stderr


def test_a_command_that_cannot_start_is_a_typed_failure(root):
    with pytest.raises(ToolInvocationError, match="could not start"):
        asyncio.run(
            shell_mod._run_command(
                str(root / "no-such-shell"), "echo", root, None, tool_name="shell"
            )
        )


# The real isolated child, through the executor.


@pytest.fixture
def child_leads_its_own_group(root: Path) -> None:
    """Fail, never skip, when the isolated child would share this process's group."""
    text = _shell(
        _executor(ShellTool(root)),
        "python3 -c 'import os; print(\"pgrp\", os.getpgrp())'",
    )
    found = re.search(r"pgrp (\d+)", text)
    assert found is not None, text
    assert int(found.group(1)) != os.getpgrp(), (
        "the isolated child shares the test process's group; a signal sent "
        "to its group would reach pytest"
    )


@linux_only
@supported_host_only
@pytest.mark.usefixtures("work_root")
class TestInTheIsolatedChild:
    def test_echo(self, root):
        text = _shell(_executor(ShellTool(root)), "echo hi")
        assert "(exit 0)" in text
        assert "hi" in text

    def test_a_pipe(self, root):
        text = _shell(_executor(ShellTool(root)), "cat hello.txt | grep contents")
        assert "(exit 0)" in text
        assert "file contents here" in text

    def test_a_redirect_into_the_root(self, root):
        text = _shell(_executor(ShellTool(root)), "echo written > out.txt")
        assert "(exit 0)" in text
        assert (root / "out.txt").read_text() == "written\n"

    def test_python3_is_the_running_interpreter(self, root):
        text = _shell(
            _executor(ShellTool(root)), "python3 -c 'import sys; print(sys.prefix)'"
        )
        assert "(exit 0)" in text
        assert sys.prefix in text

    def test_a_write_outside_the_root_fails(self, root, tmp_path):
        outside = tmp_path / "outside"
        outside.mkdir()
        text = _shell(_executor(ShellTool(root)), f"echo x > {outside}/leak.txt")
        assert "(exit 0)" not in text
        assert "Permission denied" in text
        assert not (outside / "leak.txt").exists()

    def test_a_second_bag_path_is_not_the_shells_to_write(self, root, tmp_path):
        """The shell writes its declared root cut to the bag, never another prefix."""
        other = tmp_path / "other"
        other.mkdir()
        executor = _executor(ShellTool(root), paths=[str(root), str(other)])
        text = _shell(executor, f"echo x > {other}/also.txt")
        assert "(exit 0)" not in text
        assert "Permission denied" in text
        assert not (other / "also.txt").exists()

    def test_a_socket_fails(self, root):
        probe = (
            "python3 -c 'import socket\n"
            "try:\n"
            "    socket.socket(socket.AF_INET, socket.SOCK_STREAM)\n"
            '    print("socket-opened")\n'
            "except OSError as exc:\n"
            '    print("socket-refused", exc.errno)\''
        )
        text = _shell(_executor(ShellTool(root)), probe)
        assert "stdout:\nsocket-refused" in text
        assert "stdout:\nsocket-opened" not in text

    def test_no_grant_for_the_root_names_the_fix(self, root, tmp_path):
        elsewhere = tmp_path / "elsewhere"
        elsewhere.mkdir()
        executor = _executor(ShellTool(root), paths=[str(elsewhere)])
        with pytest.raises(ToolInvocationError) as caught:
            _shell(executor, "echo hi")
        assert "grant the root in a CapabilityBag path prefix" in str(caught.value)

    def test_the_timeout_ceiling_is_refused(self, root, restore_settings_singleton):
        config_mod.settings.limits.shell.max_timeout_seconds = 2
        with pytest.raises(ToolInvocationError, match="exceeds"):
            _shell(_executor(ShellTool(root)), "echo hi", timeout=5)

    @pytest.mark.usefixtures("child_leads_its_own_group")
    def test_a_timeout_returns_partial_output_and_leaves_nothing(self, root):
        marker = _marker()
        command = f"echo partial-out; echo partial-err 1>&2; {_sleeper(marker)}"
        started = time.monotonic()
        text = _shell(_executor(ShellTool(root)), command, timeout=1)
        elapsed = time.monotonic() - started
        assert "(timed out)" in text
        assert "partial-out" in text
        assert "partial-err" in text
        assert elapsed < 15
        assert _survivors(marker) == []

    @pytest.mark.usefixtures("child_leads_its_own_group")
    def test_a_command_that_ignores_sigterm_ends_after_the_grace(self, root):
        marker = _marker()
        command = f"trap '' TERM; echo partial-out; {_sleeper(marker)}"
        started = time.monotonic()
        text = _shell(_executor(ShellTool(root)), command, timeout=1)
        elapsed = time.monotonic() - started
        assert "(timed out)" in text
        assert "partial-out" in text
        assert elapsed >= 1.9
        assert elapsed < PATIENCE_SECONDS
        assert _survivors(marker) == []

    @pytest.mark.usefixtures("child_leads_its_own_group")
    def test_a_background_process_ends_when_the_call_returns(self, root):
        marker = _marker()
        started = time.monotonic()
        text = _shell(_executor(ShellTool(root)), f"{_sleeper(marker)} & echo started")
        elapsed = time.monotonic() - started
        assert "(exit 0)" in text
        assert "started" in text
        assert elapsed < 30
        assert _survivors(marker) == []

    @pytest.mark.usefixtures("child_leads_its_own_group")
    def test_a_shorter_compute_wall_ends_the_call_first(self, root, compute):
        compute(wall_seconds=2.0)
        marker = _marker()
        with pytest.raises(ResourceExhaustedError):
            _shell(_executor(ShellTool(root)), _sleeper(marker), timeout=30)
        assert _survivors(marker) == []

    @pytest.mark.usefixtures("child_leads_its_own_group")
    def test_kill_zero_ends_the_tool_as_a_worker_failure(self, root):
        with pytest.raises(ToolInvocationError) as caught:
            _shell(_executor(ShellTool(root)), "echo before; kill 0")
        assert isinstance(caught.value.__cause__, SandboxWorkerError)

    def test_output_is_capped_below_the_reply_ceiling(self, root):
        command = "python3 -c \"import sys; sys.stdout.write('x' * (3 * 1024 * 1024))\""
        text = _shell(_executor(ShellTool(root)), command)
        assert "(exit 0)" in text
        assert "output truncated" in text
        assert len(text) < 2 * 1024 * 1024

    def test_an_undeclared_program_is_refused(self, root):
        text = _shell(_executor(ShellTool(root, executables=("ls",))), "cat hello.txt")
        assert "(exit 126)" in text
        assert "Permission denied" in text
        assert "file contents here" not in text

    def test_a_denied_program_names_that_it_is_not_allowed(self, root):
        tool = ShellTool(root, executables=("ls",))
        text = _shell(_executor(tool), "cat hello.txt")
        assert "(exit 126)" in text
        assert "not runnable here; runnable programs: sh, python3, ls" in text

    def test_no_bag_runs_in_the_declared_root(self, root):
        executor = _executor(ShellTool(root), manager=SecurityManager(LocalWorkspace()))
        text = _shell(executor, "cat hello.txt")
        assert "(exit 0)" in text
        assert "file contents here" in text

    def test_no_bag_writes_the_root_and_only_the_root(self, root, tmp_path):
        outside = tmp_path / "outside"
        outside.mkdir()
        executor = _executor(ShellTool(root), manager=SecurityManager(LocalWorkspace()))
        text = _shell(executor, "echo written > made.txt")
        assert "(exit 0)" in text
        assert (root / "made.txt").read_text() == "written\n"
        text = _shell(executor, f"echo x > {outside}/leak.txt")
        assert "(exit 0)" not in text
        assert "Permission denied" in text
        assert not (outside / "leak.txt").exists()

    def test_an_added_program_runs(self, root):
        from fairlib.modules.security.bounded_runner import missing_executables

        if missing_executables(("git",)):
            pytest.skip("git is not installed on this host")
        tool = ShellTool(root, executables=(*DEFAULT_SHELL_EXECUTABLES, "git"))
        text = _shell(_executor(tool), "git --version")
        assert "(exit 0)" in text
        assert "git version" in text


def test_the_timeout_has_no_ceiling_of_its_own():
    """limits.shell.max_timeout_seconds is the only ceiling; 0 leaves none."""
    assert not hasattr(shell_mod, "MAX_TIMEOUT_SECONDS")
    assert ShellInput(command="echo", timeout=172800).timeout == 172800
    text = ShellInput.model_fields["timeout"].description or ""
    assert "at most" not in text


def test_a_long_timeout_runs_under_it_when_no_ceiling_is_set(monkeypatch):
    monkeypatch.setattr(config_mod.settings.limits.shell, "max_timeout_seconds", 0)
    assert shell_mod._effective_timeout(172800, "shell") == 172800


@pytest.mark.parametrize("timeout", [10**400, 2**1024])
def test_a_timeout_a_float_cannot_hold_is_refused_by_the_schema(root, timeout):
    from pydantic import ValidationError

    schema = ShellTool(root).input_schema
    with pytest.raises(ValidationError):
        schema.model_validate({"command": "echo hi", "timeout": timeout})
    with pytest.raises(ValidationError):
        schema.model_validate_json(f'{{"command": "echo hi", "timeout": {timeout}}}')


class _DispatchRecorder(SecurityManager):
    """A manager reaching ISOLATED that records each bounded dispatch it is asked for."""

    def __init__(self, bag: CapabilityBag) -> None:
        super().__init__(LocalWorkspace(), capability_bag=bag)
        self.dispatched: list[str] = []

    async def arun_tool_bounded(
        self,
        tool: Any,
        tool_input: Any,
        dispatch: Any,
        context: Any,
        *,
        tool_name: Any = None,
    ) -> Any:
        self.dispatched.append(tool.name)
        raise SandboxWorkerError("the recorder starts no child")


@pytest.mark.parametrize("command", ["echo a\0b", "\0", "ls\0 -la"])
def test_a_command_holding_a_nul_byte_is_refused_by_the_schema(root, command):
    from pydantic import ValidationError

    schema = ShellTool(root).input_schema
    with pytest.raises(ValidationError, match="NUL byte"):
        schema.model_validate({"command": command})
    with pytest.raises(ValidationError, match="NUL byte"):
        schema.model_validate_json(json.dumps({"command": command}))


def test_a_command_holding_a_nul_byte_is_refused_before_any_child_starts(root):
    from fairlib.core.errors import ToolInputValidationError

    tool = ShellTool(root)
    bag = CapabilityBag.from_grants(tools=["shell.exec"], path_prefixes=[str(root)])
    manager = _DispatchRecorder(bag)
    with pytest.raises(ToolInputValidationError, match="NUL byte") as caught:
        _shell(_executor(tool, manager=manager), "echo a\0b > made.txt")
    assert caught.value.tool_name == "shell"
    assert manager.dispatched == []
    assert not (root / "made.txt").exists()
    with pytest.raises(ToolInvocationError):
        _shell(_executor(tool, manager=manager), "echo ab > made.txt")
    assert manager.dispatched == ["shell"]


def test_a_program_named_twice_is_declared_once(root):
    tool = ShellTool(root, executables=("ls", "ls", "sh", "cat", "ls"))
    assert tool.executables == ("python3", "ls", "sh", "cat")
    assert "ls, ls" not in tool.description
    assert ShellTool(root, executables=["sh", "sh"]).executables == ("python3", "sh")


def test_the_description_names_both_interpreter_names(root):
    assert "sh, python3, python, ls" in ShellTool(root).description


def _versioned_interpreter_alone(environment: Path) -> Path:
    """Lay out a bin holding only python3.X, the running interpreter; return it.

    python3 and python are then not in the interpreter's directory, so the
    child starts them through scripts in its work directory. A virtual
    environment's interpreter finds its environment through pyvenv.cfg and
    lib, which are copied and linked beside it; any other interpreter finds
    its prefix through the link.
    """
    (environment / "bin").mkdir(parents=True)
    version = f"python{sys.version_info.major}.{sys.version_info.minor}"
    interpreter = environment / "bin" / version
    interpreter.symlink_to(os.path.realpath(sys.executable))
    if sys.prefix != sys.base_prefix:
        shutil.copyfile(Path(sys.prefix) / "pyvenv.cfg", environment / "pyvenv.cfg")
        (environment / "lib").symlink_to(os.path.realpath(Path(sys.prefix) / "lib"))
    return interpreter


@linux_only
@supported_host_only
@pytest.mark.usefixtures("work_root")
class TestTheInterpreterNamesInTheIsolatedChild:
    """python3 and python start the running interpreter as it was started."""

    @pytest.mark.parametrize("name", ["python3", "python"])
    def test_each_name_is_the_parent_s_interpreter(self, root, name):
        text = _shell(
            _executor(ShellTool(root)),
            f"{name} -c 'import sys; print(sys.executable); print(sys.prefix)'",
        )
        assert "(exit 0)" in text, text
        assert sys.executable in text
        assert sys.prefix in text

    def test_env_a_script_and_find_exec_reach_it_too(self, root):
        script = root / "hello.py"
        script.write_text(
            "#!/usr/bin/env python3\nimport sys\nprint('script', sys.prefix)\n"
        )
        script.chmod(0o755)
        text = _shell(
            _executor(ShellTool(root)),
            "env python3 -c 'import sys; print(\"env\", sys.prefix)' && ./hello.py && "
            "find . -maxdepth 0 -exec python3 -c 'print(\"found\")' ';'",
        )
        assert "(exit 0)" in text, text
        assert f"env {sys.prefix}" in text
        assert f"script {sys.prefix}" in text
        assert "found" in text

    def test_a_script_the_child_rewrites_reaches_only_what_it_may_run(
        self, root, tmp_path, monkeypatch
    ):
        ungranted = next(
            (p for p in ("/usr/bin/id", "/bin/id") if os.path.isfile(p)), None
        )
        if ungranted is None:
            pytest.skip("id is not installed on this host")
        interpreter = _versioned_interpreter_alone(tmp_path / "scripted")
        monkeypatch.setattr(sys, "executable", str(interpreter))
        text = _shell(
            _executor(ShellTool(root)),
            'p="$(command -v python3)"; echo "script=$p"; { echo "#!/bin/sh"; '
            f'echo "exec {ungranted}"; }} > rewritten; '
            'if cat rewritten > "$p"; then echo BRANCH=rewrote; python3 -c 1; '
            'else echo BRANCH=fallback; fi; echo "status=$?"',
        )
        assert "/.bin/python3" in text, text
        assert "BRANCH=rewrote" in text, text
        assert "status=126" in text, text
        assert f"exec: {ungranted}: Permission denied" in text
