# <NOT_REVIEWED>
"""The child's two transport modes, spoken to directly: a command, and a reply on the stream.

The helper here plays the part of a backend's parent: it starts the launcher or
the worker in a session of its own, holds the pipes, waits on the leader and
kills the group. Every wait is bounded, and every group is killed at the end
of its test; nothing here signals the pytest process.
"""

from __future__ import annotations

import json
import os
import signal
import stat
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Iterator, Optional

import pytest

from fairlib.core import sandbox_worker as protocol
from fairlib.core.sandbox_worker import build_request, encode_frame
from fairlib.modules.security import confinement
from fairlib.modules.security.bounded_runner import (
    _origin_rules,
    resolve_executables,
)
from tests.modules.conftest import PATIENCE_SECONDS, expected_core_limit, linux_only
from tests.modules.security.sandbox_helpers import (
    SELFTEST_MODULE,
    SHORT_WAIT,
    WORKER,
    decoded,
    group_members,
    isolation_supported,
    named_fields,
    request_fields,
    result_of,
    wait_for,
)

pytestmark = linux_only

LAUNCHER = Path(confinement.__file__).with_name("sandbox_launcher.py").resolve()
CODE_RUN = "fairlib.modules.security.code_run:run_code"
PATH = "/usr/local/bin:/usr/bin:/bin"


class _Child:
    """A child in its own session and the pipes its parent holds to it."""

    def __init__(
        self,
        home: Path,
        argv: list[str],
        *,
        env: Optional[dict[str, str]] = None,
        result: bool = False,
        stdin_bytes: Optional[bytes] = None,
    ) -> None:
        self.home = os.path.realpath(home)
        self.result_fd = -1
        self.stdin_fd = -1
        self._result = bytearray()
        self.stdout_bytes = bytearray()
        self.stderr_bytes = bytearray()
        self.exit_code: Optional[int] = None
        result_read = -1
        stdin_write = -1
        pass_fds: list[int] = []
        if result:
            result_read, self.result_fd = os.pipe()
            pass_fds.append(self.result_fd)
        if stdin_bytes is not None:
            self.stdin_fd, stdin_write = os.pipe()
            pass_fds.append(self.stdin_fd)
        scratch = {"HOME": self.home, "TMPDIR": self.home, "PATH": PATH}
        scratch.update(env or {})
        try:
            self.proc = subprocess.Popen(
                argv,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                pass_fds=tuple(pass_fds),
                close_fds=True,
                start_new_session=True,
                cwd=self.home,
                env=scratch,
            )
        finally:
            for fd in pass_fds:
                os.close(fd)
        self.pid = self.proc.pid
        assert self.proc.stdout is not None and self.proc.stderr is not None
        self._threads = [
            self._reader(self.proc.stdout.fileno(), self.stdout_bytes),
            self._reader(self.proc.stderr.fileno(), self.stderr_bytes),
        ]
        self._result_read = result_read
        if result:
            self._threads.append(self._reader(result_read, self._result))
        if stdin_bytes is not None:
            self._threads.append(self._writer(stdin_write, stdin_bytes))

    def _reader(self, fd: int, into: bytearray) -> threading.Thread:
        def read() -> None:
            while True:
                try:
                    chunk = os.read(fd, 65536)
                except OSError:
                    return
                if not chunk:
                    return
                into.extend(chunk)

        thread = threading.Thread(target=read, daemon=True)
        thread.start()
        return thread

    def _writer(self, fd: int, data: bytes) -> threading.Thread:
        def write() -> None:
            view = memoryview(data)
            try:
                while view:
                    view = view[os.write(fd, view) :]
            except OSError:
                pass
            finally:
                os.close(fd)

        thread = threading.Thread(target=write, daemon=True)
        thread.start()
        return thread

    def send(self, frame: "bytes | None") -> None:
        assert frame is not None
        stream = self.proc.stdin
        assert stream is not None
        try:
            stream.write(frame)
            stream.flush()
        except BrokenPipeError:
            pass

    def close_request(self) -> None:
        stream = self.proc.stdin
        assert stream is not None
        stream.close()

    def wait_exit(self, seconds: float = PATIENCE_SECONDS) -> None:
        """Wait for the leader to exit, never for its pipes, leaving it to be reaped."""
        seen = wait_for(
            lambda: (
                os.waitid(os.P_PID, self.pid, os.WEXITED | os.WNOWAIT | os.WNOHANG)
                is not None
            ),
            seconds,
        )
        assert seen, f"the leader did not exit within {seconds} s: {self.stderr!r}"

    def stopped(self) -> bool:
        seen = os.waitid(os.P_PID, self.pid, os.WSTOPPED | os.WNOWAIT | os.WNOHANG)
        return seen is not None and seen.si_code == os.CLD_STOPPED

    def end(self) -> int:
        """Kill the group, reap the leader and read what is left."""
        if self.exit_code is None:
            try:
                os.killpg(self.pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                pass
            self.exit_code = self.proc.wait(PATIENCE_SECONDS)
            for thread in self._threads:
                thread.join(PATIENCE_SECONDS)
                assert not thread.is_alive()
            for stream in (self.proc.stdin, self.proc.stdout, self.proc.stderr):
                if stream is not None:
                    try:
                        stream.close()
                    except OSError:
                        pass
            if self._result_read >= 0:
                os.close(self._result_read)
        return self.exit_code

    @property
    def frames(self) -> list[dict[str, Any]]:
        return decoded(bytes(self._result))[0]

    @property
    def stream_frames(self) -> list[dict[str, Any]]:
        frames, error = decoded(bytes(self.stdout_bytes))
        assert error is None, bytes(self.stdout_bytes)[:200]
        return frames

    @property
    def stdout(self) -> bytes:
        return bytes(self.stdout_bytes)

    @property
    def stderr(self) -> bytes:
        return bytes(self.stderr_bytes)

    def wait_frames(self, count: int, seconds: float = PATIENCE_SECONDS) -> None:
        assert wait_for(lambda: len(self.frames) >= count, seconds), self.stderr


@pytest.fixture
def children() -> Iterator[list[_Child]]:
    started: list[_Child] = []
    try:
        yield started
    finally:
        for child in started:
            child.end()


def _start_command(
    children: list[_Child],
    home: Path,
    argv: list[str],
    *,
    cwd: Optional[str] = None,
    stdin: Optional[bytes] = None,
    env: Optional[dict[str, str]] = None,
    start: Optional[list[str]] = None,
    **fields: Any,
) -> _Child:
    """Start the launcher and hand it a command, the request pipe left open."""
    child = _Child(
        home,
        start or [sys.executable, "-I", str(LAUNCHER)],
        env=env,
        result=True,
        stdin_bytes=stdin,
    )
    children.append(child)
    command = {
        protocol.FIELD_ARGV: argv,
        protocol.FIELD_CWD: child.home if cwd is None else cwd,
        protocol.FIELD_STDIN_FD: None if stdin is None else child.stdin_fd,
    }
    child.send(
        encode_frame(
            build_request(
                **request_fields(
                    **{
                        "command": command,
                        "result_fd": child.result_fd,
                        "work_dir": child.home,
                        **fields,
                    }
                )
            )
        )
    )
    return child


def _run_command(
    children: list[_Child], home: Path, argv: list[str], **options: Any
) -> _Child:
    """A command run to the leader's exit, its group killed and gone."""
    child = _start_command(children, home, argv, **options)
    child.wait_exit()
    child.end()
    assert wait_for(lambda: not group_members(child.pid), SHORT_WAIT)
    return child


def _shell(script: str) -> list[str]:
    return ["sh", "-c", script]


def _start_stream(
    children: list[_Child],
    home: Path,
    function: str,
    arguments: Optional[dict[str, Any]] = None,
    *,
    env: Optional[dict[str, str]] = None,
    argv: Optional[list[str]] = None,
    **fields: Any,
) -> _Child:
    """Start the worker with its reply on the stream, as a backend with no launcher does."""
    child = _Child(
        home,
        argv or [sys.executable, "-I", str(WORKER), protocol.REPLY_STREAM_ARGUMENT],
        env=env,
    )
    children.append(child)
    child.send(
        encode_frame(build_request(**named_fields(function, arguments, **fields)))
    )
    return child


def _run_stream(
    children: list[_Child], home: Path, function: str, *args: Any, **kw: Any
) -> _Child:
    child = _start_stream(children, home, function, *args, **kw)
    child.wait_exit()
    child.end()
    return child


def _isolated(
    home: Path,
    programs: tuple[str, ...] = ("sh",),
    read: tuple[str, ...] = (),
    write: tuple[str, ...] = (),
    modules: tuple[str, ...] = (),
) -> dict[str, Any]:
    """The request fields and PATH of a command the isolated level confines."""
    resolved = resolve_executables(list(programs), "the test")
    assert not resolved.script_names
    origins = _origin_rules(list(modules), "the test")
    return {
        "required": "isolated",
        "env": {"PATH": resolved.search_path},
        "origins": {name: list(origins[name]) for name in protocol.ORIGIN_FIELDS},
        "grants": {
            protocol.FIELD_READ_DIRS: [*resolved.library_dirs, *read],
            protocol.FIELD_READ_FILES: list(resolved.files),
            protocol.FIELD_WRITE_DIRS: list(write),
            protocol.FIELD_WRITE_FILES: [],
        },
    }


class TestACommand:
    """What the launcher hands the command at the bounded level."""

    def test_the_command_keeps_the_leaders_pid(self, children, tmp_path):
        child = _run_command(children, tmp_path, _shell("echo $$"))
        assert child.stdout == b"%d\n" % child.pid
        assert child.frames[0][protocol.FIELD_PID] == child.pid
        assert child.frames[0][protocol.FIELD_GROUP_LEADER] is True

    def test_a_program_that_does_not_exist_is_not_runnable(self, children, tmp_path):
        child = _run_command(children, tmp_path, ["no-such-program-here"])
        result = result_of(child.frames)
        assert result[protocol.FIELD_STATUS] == protocol.STATUS_NOT_RUNNABLE
        assert "no-such-program-here" in result[protocol.FIELD_TEXT]
        assert child.exit_code == protocol.EXIT_CODES[protocol.STATUS_NOT_RUNNABLE]

    def test_a_file_with_no_execute_bit_is_not_runnable(self, children, tmp_path):
        plain = tmp_path / "plain"
        plain.write_text("#!/bin/sh\n")
        child = _run_command(children, tmp_path, [str(plain)])
        assert (
            result_of(child.frames)[protocol.FIELD_STATUS]
            == protocol.STATUS_NOT_RUNNABLE
        )

    def test_a_missing_working_directory_is_not_runnable(self, children, tmp_path):
        child = _run_command(
            children, tmp_path, _shell("echo ran"), cwd=str(tmp_path / "gone")
        )
        assert (
            result_of(child.frames)[protocol.FIELD_STATUS]
            == protocol.STATUS_NOT_RUNNABLE
        )
        assert child.stdout == b""

    def test_the_working_directory_is_the_one_named(self, children, tmp_path):
        inner = tmp_path / "inner"
        inner.mkdir()
        child = _run_command(children, tmp_path, ["pwd"], cwd=os.path.realpath(inner))
        assert child.stdout.decode().strip() == os.path.realpath(inner)

    def test_the_stdin_descriptor_is_not_inherited_under_its_number(
        self, children, tmp_path
    ):
        child = _run_command(children, tmp_path, ["ls", "/proc/self/fd"], stdin=b"")
        assert len(child.stdout.split()) == 4

    def test_the_environment_is_what_the_parent_gave_with_threads_pinned(
        self, children, tmp_path
    ):
        os.environ["FAIRLIB_MODES_MARKER"] = "agent-secret"
        try:
            child = _run_command(
                children,
                tmp_path,
                ["env"],
                env={"XDG_RUNTIME_DIR": str(tmp_path)},
            )
        finally:
            del os.environ["FAIRLIB_MODES_MARKER"]
        names = {line.partition(b"=")[0].decode() for line in child.stdout.splitlines()}
        # The interpreter sets LC_CTYPE itself when the parent gave no locale.
        assert names - {"LC_CTYPE"} == {
            "HOME",
            "TMPDIR",
            "PATH",
            *protocol.PINNED_THREAD_VARIABLES,
        }

    def test_the_command_starts_with_a_clear_mask_and_none_of_the_interpreters_ignores(
        self, children, tmp_path
    ):
        child = _run_command(children, tmp_path, ["cat", "/proc/self/status"])
        fields = dict(
            line.split(":\t", 1) for line in child.stdout.decode().splitlines()
        )
        assert int(fields["SigIgn"], 16) == 0
        assert int(fields["SigBlk"], 16) == 0

    def test_a_program_writing_to_a_closed_pipe_dies_of_it(self, children, tmp_path):
        child = _run_command(children, tmp_path, _shell("yes | head -c 1 > /dev/null"))
        assert child.exit_code == 0
        assert child.stderr == b""

    def test_the_wall_backstop_outlives_the_exec(self, children, tmp_path):
        child = _run_command(children, tmp_path, ["sleep", "300"], wall_seconds=0.5)
        assert child.exit_code == -signal.SIGALRM
        assert child.frames[0][protocol.FIELD_WALL_BACKSTOP_SECONDS] == 0.5

    def test_with_no_wall_a_command_runs_until_its_parent_ends_it(
        self, children, tmp_path
    ):
        child = _start_command(children, tmp_path, ["sleep", "300"])
        child.wait_frames(1)
        assert wait_for(lambda: len(group_members(child.pid)) == 2, SHORT_WAIT)
        time.sleep(0.3)
        assert (
            os.waitid(os.P_PID, child.pid, os.WEXITED | os.WNOWAIT | os.WNOHANG) is None
        )
        child.end()
        assert child.exit_code == -signal.SIGKILL
        assert wait_for(lambda: not group_members(child.pid), SHORT_WAIT)

    def test_a_worker_with_no_launcher_starts_no_command(self, children, tmp_path):
        child = _Child(tmp_path, [sys.executable, "-I", str(WORKER)], result=True)
        children.append(child)
        child.send(
            encode_frame(
                build_request(
                    **request_fields(
                        command={
                            protocol.FIELD_ARGV: ["true"],
                            protocol.FIELD_CWD: child.home,
                            protocol.FIELD_STDIN_FD: None,
                        },
                        result_fd=child.result_fd,
                        work_dir=child.home,
                    )
                )
            )
        )
        child.wait_exit()
        child.end()
        assert (
            result_of(child.frames)[protocol.FIELD_STATUS]
            == protocol.STATUS_NOT_RUNNABLE
        )

    def test_a_request_of_another_version_is_refused_and_runs_nothing(
        self, children, tmp_path
    ):
        child = _Child(tmp_path, [sys.executable, "-I", str(LAUNCHER)], result=True)
        children.append(child)
        request = build_request(
            **request_fields(
                command={
                    protocol.FIELD_ARGV: _shell("echo ran > ran.txt"),
                    protocol.FIELD_CWD: child.home,
                    protocol.FIELD_STDIN_FD: None,
                },
                result_fd=child.result_fd,
                work_dir=child.home,
            )
        )
        request[protocol.FIELD_PROTOCOL] = protocol.PROTOCOL_VERSION - 1
        child.send(encode_frame(request))
        child.wait_exit()
        child.end()
        assert child.exit_code == protocol.EXIT_CODES[protocol.STATUS_BAD_REQUEST]
        assert child.frames[0][protocol.FIELD_STATUS] == protocol.STATUS_BAD_REQUEST
        assert not (tmp_path / "ran.txt").exists()

    def test_the_entry_point_mode_of_the_launcher_still_serves(
        self, children, tmp_path
    ):
        child = _Child(tmp_path, [sys.executable, "-I", str(LAUNCHER)], result=True)
        children.append(child)
        child.send(
            encode_frame(
                build_request(
                    **named_fields(
                        "print_then_return",
                        {"text": "old"},
                        result_fd=child.result_fd,
                        work_dir=child.home,
                    )
                )
            )
        )
        child.wait_exit()
        child.end()
        assert child.exit_code == 0
        assert result_of(child.frames)[protocol.FIELD_VALUE] == "old"
        assert child.stdout == b"old\n"


_LAUNCHER_WITH_A_WATCHER_THAT_DIES = """
import importlib.util, os, signal, sys
spec = importlib.util.spec_from_file_location("launcher_under_test", sys.argv[1])
launcher = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = launcher
spec.loader.exec_module(launcher)
# No process may ignore this signal, so the watcher's startup raises in the
# watcher's own process, and only there.
launcher._WATCHER_IGNORES = (signal.SIGKILL,)
os._exit(launcher.main())
"""

_LAUNCHER_WITH_A_WATCHER_THAT_STOPS = """
import importlib.util, os, signal, sys
spec = importlib.util.spec_from_file_location("launcher_under_test", sys.argv[1])
launcher = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = launcher
spec.loader.exec_module(launcher)
def stops(self, command, ready_read, ready_write):
    os.kill(os.getpid(), signal.SIGSTOP)
    os._exit(1)
launcher._Launcher._watch_as_a_process = stops
os._exit(launcher.main())
"""

_WATCHER_START_THAT_FAILS = """
import errno, importlib.util, json, os, sys
spec = importlib.util.spec_from_file_location("launcher_under_test", sys.argv[1])
launcher = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = launcher
spec.loader.exec_module(launcher)
def says_ready(self, command, ready_read, ready_write):
    os.write(ready_write, b"0")
    os._exit(0)
launcher._Launcher._watch_as_a_process = says_ready
def fails(*args):
    raise OSError(errno.EAGAIN, "refused by the test")
step = sys.argv[2]
if step == "select":
    launcher.select.select = lambda *args: ([], [], [])
elif step != "none":
    setattr(os, step, fails)
before = sorted(os.listdir("/proc/self/fd"))
reason = launcher._Launcher()._start_watcher(None)
print(json.dumps({"reason": reason, "before": before, "after": sorted(os.listdir("/proc/self/fd"))}))
sys.stdout.flush()
os._exit(0)
"""


class TestTheWatcher:
    """The forked watcher: what ends the group when the parent is gone."""

    def test_one_that_stops_before_its_byte_is_refused_and_nothing_runs(
        self, children, tmp_path
    ):
        """A stuck watcher never holds the launcher, even with no wall to end it."""
        shim = tmp_path / "shim.py"
        shim.write_text(_LAUNCHER_WITH_A_WATCHER_THAT_STOPS)
        child = _run_command(
            children,
            tmp_path,
            _shell("echo ran > ran.txt"),
            start=[sys.executable, "-I", str(shim), str(LAUNCHER)],
        )
        assert not (tmp_path / "ran.txt").exists()
        assert (
            child.exit_code == protocol.EXIT_CODES[protocol.STATUS_CONFINEMENT_FAILED]
        )
        reply = result_of(child.frames)
        assert reply[protocol.FIELD_STATUS] == protocol.STATUS_CONFINEMENT_FAILED
        assert "watcher" in reply[protocol.FIELD_TEXT]

    @pytest.mark.parametrize(
        ("step", "refused"),
        [
            ("none", False),
            ("fork", True),
            ("waitpid", True),
            ("read", True),
            ("select", True),
        ],
    )
    def test_its_start_leaves_no_pipe_end_open(self, tmp_path, step, refused):
        shim = tmp_path / "shim.py"
        shim.write_text(_WATCHER_START_THAT_FAILS)
        ran = subprocess.run(
            [sys.executable, "-I", str(shim), str(LAUNCHER), step],
            capture_output=True,
            start_new_session=True,
            timeout=PATIENCE_SECONDS,
        )
        assert ran.returncode == 0, ran.stderr
        outcome = json.loads(ran.stdout)
        assert (outcome["reason"] is not None) == refused, outcome
        assert outcome["after"] == outcome["before"]

    def test_one_that_dies_at_startup_is_refused_and_nothing_runs(
        self, children, tmp_path
    ):
        shim = tmp_path / "shim.py"
        shim.write_text(_LAUNCHER_WITH_A_WATCHER_THAT_DIES)
        child = _run_command(
            children,
            tmp_path,
            _shell("echo ran > ran.txt"),
            start=[sys.executable, "-I", str(shim), str(LAUNCHER)],
        )
        assert not (tmp_path / "ran.txt").exists()
        assert (
            child.exit_code == protocol.EXIT_CODES[protocol.STATUS_CONFINEMENT_FAILED]
        )
        reply = result_of(child.frames)
        assert reply[protocol.FIELD_STATUS] == protocol.STATUS_CONFINEMENT_FAILED
        assert "watcher" in reply[protocol.FIELD_TEXT]

    def test_closing_the_request_pipe_ends_the_whole_group(self, children, tmp_path):
        child = _start_command(
            children, tmp_path, _shell("sleep 300 & echo $! > bg.pid; wait")
        )
        assert wait_for((tmp_path / "bg.pid").exists, SHORT_WAIT), child.stderr
        assert wait_for(lambda: len(group_members(child.pid)) == 3, SHORT_WAIT)
        child.close_request()
        assert wait_for(lambda: not group_members(child.pid), SHORT_WAIT)
        assert child.end() == -signal.SIGKILL

    def test_it_survives_a_group_sigterm_a_command_ignores(self, children, tmp_path):
        child = _start_command(
            children,
            tmp_path,
            _shell("trap '' TERM; kill 0; echo survived > survived.txt; sleep 300"),
        )
        assert wait_for((tmp_path / "survived.txt").exists, SHORT_WAIT), child.stderr
        assert len(group_members(child.pid)) >= 2
        child.close_request()
        assert wait_for(lambda: not group_members(child.pid), SHORT_WAIT)

    def test_it_holds_no_output_pipe_and_leaves_with_the_group(
        self, children, tmp_path
    ):
        child = _run_command(children, tmp_path, ["true"])
        assert child.exit_code == 0
        assert group_members(child.pid) == []

    def test_it_outlives_a_killed_leader_and_holds_no_pipe_of_the_run(
        self, children, tmp_path
    ):
        child = _start_command(children, tmp_path, ["sleep", "300"])
        child.wait_frames(1)
        assert wait_for(lambda: len(group_members(child.pid)) == 2, SHORT_WAIT)
        os.kill(child.pid, signal.SIGKILL)
        for thread in child._threads:
            thread.join(SHORT_WAIT)
            assert not thread.is_alive()
        assert len(group_members(child.pid)) == 1
        child.close_request()
        assert wait_for(lambda: not group_members(child.pid), SHORT_WAIT)

    def test_it_stays_not_dumpable_while_the_command_exec_made_dumpable(
        self, children, tmp_path
    ):
        child = _start_command(children, tmp_path, ["sleep", "300"])
        child.wait_frames(1)
        assert wait_for(lambda: len(group_members(child.pid)) == 2, SHORT_WAIT)
        watcher = next(pid for pid in group_members(child.pid) if pid != child.pid)
        assert os.stat(f"/proc/{watcher}/environ").st_uid != os.getuid()
        assert wait_for(
            lambda: os.stat(f"/proc/{child.pid}/environ").st_uid == os.getuid(),
            SHORT_WAIT,
        )


_AGENT_SCRIPT = """
import os, subprocess, sys
launcher, frame_path, pid_path = sys.argv[1:4]
read, write = os.pipe()
os.dup2(write, 9)
child = subprocess.Popen(
    [sys.executable, "-I", launcher],
    stdin=subprocess.PIPE,
    stdout=subprocess.DEVNULL,
    stderr=subprocess.DEVNULL,
    pass_fds=(9,),
    start_new_session=True,
    env={"PATH": %r},
)
child.stdin.write(open(frame_path, "rb").read())
child.stdin.flush()
with open(pid_path + ".tmp", "w") as file:
    file.write(str(child.pid))
os.rename(pid_path + ".tmp", pid_path)
os.read(read, 1)
import time
time.sleep(600)
""" % (PATH,)


class TestAnAgentThatDies:
    def _agent(self, tmp_path: Path, fields: dict[str, Any]) -> tuple[Any, int]:
        frame = encode_frame(build_request(**fields))
        assert frame is not None
        frame_path = tmp_path / "frame"
        frame_path.write_bytes(frame)
        script = tmp_path / "agent.py"
        script.write_text(_AGENT_SCRIPT)
        pid_path = tmp_path / "leader.pid"
        agent = subprocess.Popen(
            [
                sys.executable,
                "-I",
                str(script),
                str(LAUNCHER),
                str(frame_path),
                str(pid_path),
            ],
            cwd=str(tmp_path),
            start_new_session=True,
        )
        assert wait_for(pid_path.exists, SHORT_WAIT)
        return agent, int(pid_path.read_text())

    def test_the_group_of_a_command_dies_with_its_agent(self, tmp_path):
        home = os.path.realpath(tmp_path)
        marker = tmp_path / "bg.pid"
        agent, leader = self._agent(
            tmp_path,
            request_fields(
                command={
                    protocol.FIELD_ARGV: _shell(
                        f"sleep 300 & echo $! > {marker}; wait"
                    ),
                    protocol.FIELD_CWD: home,
                    protocol.FIELD_STDIN_FD: None,
                },
                result_fd=9,
                work_dir=home,
            ),
        )
        try:
            assert wait_for(marker.exists, SHORT_WAIT)
            assert wait_for(lambda: len(group_members(leader)) == 3, SHORT_WAIT)
            agent.kill()
            agent.wait(PATIENCE_SECONDS)
            assert wait_for(lambda: not group_members(leader), SHORT_WAIT)
        finally:
            agent.kill()
            agent.wait(PATIENCE_SECONDS)
            try:
                os.killpg(leader, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                pass


@isolation_supported
class TestAnIsolatedCommand:
    def test_an_ungranted_working_directory_is_not_runnable(self, children, tmp_path):
        outside = tmp_path.parent / f"{tmp_path.name}-outside"
        outside.mkdir()
        fields = _isolated(tmp_path, ("sh",))
        child = _run_command(
            children,
            tmp_path,
            _shell("echo ran"),
            cwd=os.path.realpath(outside),
            **fields,
        )
        result = result_of(child.frames)
        assert result[protocol.FIELD_STATUS] == protocol.STATUS_NOT_RUNNABLE
        assert "working directory" in result[protocol.FIELD_TEXT]
        assert child.stdout == b""

    def test_a_link_out_of_a_grant_as_the_working_directory_is_not_runnable(
        self, children, tmp_path
    ):
        outside = tmp_path.parent / f"{tmp_path.name}-outside"
        outside.mkdir()
        granted = tmp_path / "granted"
        granted.mkdir()
        (granted / "out").symlink_to(outside)
        real = os.path.realpath(granted)
        fields = _isolated(tmp_path, ("sh",), write=(real,))
        child = _run_command(
            children, tmp_path, _shell("echo ran"), cwd=f"{real}/out", **fields
        )
        assert (
            result_of(child.frames)[protocol.FIELD_STATUS]
            == protocol.STATUS_NOT_RUNNABLE
        )

    def test_the_work_directory_is_a_granted_working_directory(
        self, children, tmp_path
    ):
        fields = _isolated(tmp_path, ("sh",))
        child = _run_command(children, tmp_path, _shell("echo ran"), **fields)
        assert child.exit_code == 0, child.stderr
        assert child.stdout == b"ran\n"

    def test_the_group_dies_when_the_request_pipe_closes(self, children, tmp_path):
        fields = _isolated(tmp_path, ("sh", "sleep"))
        child = _start_command(children, tmp_path, _shell("sleep 300 & wait"), **fields)
        child.wait_frames(1)
        assert wait_for(lambda: len(group_members(child.pid)) == 3, SHORT_WAIT)
        child.close_request()
        assert wait_for(lambda: not group_members(child.pid), SHORT_WAIT)

    def test_the_core_limit_holds_for_a_command_exec_made_dumpable(
        self, children, tmp_path
    ):
        fields = _isolated(tmp_path, ("python3",))
        child = _run_command(
            children,
            tmp_path,
            [
                "python3",
                "-I",
                "-c",
                "import ctypes, json, resource\n"
                "libc = ctypes.CDLL(None, use_errno=True)\n"
                "soft, hard = resource.getrlimit(resource.RLIMIT_CORE)\n"
                "try:\n"
                "    resource.setrlimit(resource.RLIMIT_CORE, (0, hard))\n"
                "    lowered = True\n"
                "except (OSError, ValueError):\n"
                "    lowered = False\n"
                "print(json.dumps({'flag': libc.prctl(3, 0, 0, 0, 0), 'soft': soft,"
                " 'lowered': lowered}))\n",
            ],
            **fields,
        )
        seen = json.loads(child.stdout)
        assert seen == {
            "flag": 1,
            "soft": expected_core_limit(),
            "lowered": False,
        }
        assert child.frames[0][protocol.FIELD_CORE_BYTES] == expected_core_limit()
        assert child.frames[0][protocol.FIELD_DUMPABLE] == 0


class TestTheStreamReply:
    """A named run replying in frames on standard output, with no result pipe."""

    def test_a_run_replies_in_two_frames_and_nothing_else_on_the_stream(
        self, children, tmp_path
    ):
        child = _run_stream(children, tmp_path, "echo", {"value": 7})
        assert child.exit_code == 0, child.stderr
        result = result_of(child.stream_frames)
        assert result[protocol.FIELD_STATUS] == protocol.STATUS_OK
        assert result[protocol.FIELD_VALUE] == 7
        assert child.stream_frames[0][protocol.FIELD_PROTOCOL] == (
            protocol.PROTOCOL_VERSION
        )

    def test_what_the_entry_point_writes_to_stdout_lands_on_stderr(
        self, children, tmp_path
    ):
        child = _run_stream(
            children, tmp_path, "write_both", {"out_text": "OUT", "err_text": "ERR"}
        )
        assert result_of(child.stream_frames)[protocol.FIELD_STATUS] == "ok"
        assert child.stderr == b"OUTERR"

    def test_a_grandchilds_stdout_lands_on_stderr_too(self, children, tmp_path):
        probe = _probe_module(tmp_path)
        child = _run_stream(
            children,
            tmp_path,
            "probe:grandchild_prints",
            argv=_probe_worker_command(tmp_path, probe),
        )
        assert result_of(child.stream_frames)[protocol.FIELD_STATUS] == "ok"
        assert b"from a grandchild" in child.stderr

    def test_closing_stdin_after_the_request_ends_nothing(self, children, tmp_path):
        child = _start_stream(children, tmp_path, "sleep", {"seconds": 0.3})
        child.close_request()
        child.wait_exit()
        child.end()
        assert child.exit_code == 0, child.stderr
        assert result_of(child.stream_frames)[protocol.FIELD_STATUS] == "ok"

    def test_no_watchdog_thread_runs_in_a_stream_run(self, children, tmp_path):
        probe = _probe_module(tmp_path)
        child = _run_stream(
            children,
            tmp_path,
            "probe:thread_count",
            argv=_probe_worker_command(tmp_path, probe),
        )
        assert result_of(child.stream_frames)[protocol.FIELD_VALUE] == 1

    def test_the_entry_point_reads_an_empty_stdin(self, children, tmp_path):
        probe = _probe_module(tmp_path)
        child = _run_stream(
            children,
            tmp_path,
            "probe:read_stdin",
            argv=_probe_worker_command(tmp_path, probe),
        )
        assert result_of(child.stream_frames)[protocol.FIELD_VALUE] == ""

    def test_a_malformed_request_is_answered_on_the_stream(self, children, tmp_path):
        child = _Child(
            tmp_path,
            [sys.executable, "-I", str(WORKER), protocol.REPLY_STREAM_ARGUMENT],
        )
        children.append(child)
        child.send(b"zzzzzzzz{}")
        child.wait_exit()
        child.end()
        assert child.exit_code == protocol.EXIT_CODES[protocol.STATUS_BAD_REQUEST]
        assert (
            child.stream_frames[0][protocol.FIELD_STATUS] == protocol.STATUS_BAD_REQUEST
        )

    def test_a_request_of_another_version_is_refused(self, children, tmp_path):
        child = _Child(
            tmp_path,
            [sys.executable, "-I", str(WORKER), protocol.REPLY_STREAM_ARGUMENT],
        )
        children.append(child)
        request = build_request(**named_fields("echo", {"value": 1}))
        request[protocol.FIELD_PROTOCOL] = protocol.PROTOCOL_VERSION + 1
        child.send(encode_frame(request))
        child.wait_exit()
        child.end()
        assert child.exit_code == protocol.EXIT_CODES[protocol.STATUS_BAD_REQUEST]
        assert (
            child.stream_frames[0][protocol.FIELD_STATUS] == protocol.STATUS_BAD_REQUEST
        )

    def test_a_result_descriptor_in_a_stream_request_is_refused(
        self, children, tmp_path
    ):
        child = _run_stream(children, tmp_path, "echo", {"value": 1}, result_fd=5)
        assert (
            child.stream_frames[0][protocol.FIELD_STATUS] == protocol.STATUS_BAD_REQUEST
        )

    def test_a_memory_bound_keeps_its_partial_output_and_the_frames_say_memory(
        self, children, tmp_path
    ):
        probe = _probe_module(tmp_path)
        child = _run_stream(
            children,
            tmp_path,
            "probe:partial_then_memory",
            argv=_probe_worker_command(tmp_path, probe),
            memory_bytes=1 << 30,
        )
        result = result_of(child.stream_frames)
        assert result[protocol.FIELD_STATUS] == protocol.STATUS_MEMORY
        assert b"part1" in child.stderr and b"part2" in child.stderr

    def test_partial_output_holds_no_frame_when_the_run_is_killed(
        self, children, tmp_path
    ):
        probe = _probe_module(tmp_path)
        child = _start_stream(
            children,
            tmp_path,
            "probe:partial_then_sleep",
            argv=_probe_worker_command(tmp_path, probe),
        )
        assert wait_for(lambda: b"partial" in child.stderr, SHORT_WAIT), child.stderr
        child.end()
        assert b"frame" not in child.stderr
        frames = child.stream_frames
        assert [frame["frame"] for frame in frames] == [protocol.FRAME_HANDSHAKE]
        assert b"partial" not in child.stdout

    def test_with_no_filter_a_change_of_the_flag_can_be_seen(self, children, tmp_path):
        """The control of the isolated row: nothing but the filter holds the flag down."""
        probe = _probe_module(tmp_path)
        child = _run_stream(
            children,
            tmp_path,
            "probe:raise_the_flag",
            argv=_probe_worker_command(tmp_path, probe),
        )
        assert result_of(child.stream_frames)[protocol.FIELD_VALUE] == [0, 0, 1]

    def test_stray_bytes_on_the_stream_refuse_the_reply_at_its_end(
        self, children, tmp_path
    ):
        probe = _probe_module(tmp_path)
        child = _run_stream(
            children,
            tmp_path,
            "probe:stray_on_the_stream",
            argv=_probe_worker_command(tmp_path, probe),
        )
        # The worker cannot see the bytes it did not write: the run ends as ok.
        assert child.exit_code == 0, child.stderr
        frames, error = decoded(child.stdout)
        assert error == protocol.FRAME_ERROR_BAD_PREFIX
        assert [frame["frame"] for frame in frames] == [protocol.FRAME_HANDSHAKE]

    def test_a_noisy_interpreter_start_refuses_the_reply(self, children, tmp_path):
        probe = _probe_module(tmp_path)
        child = _run_stream(
            children,
            tmp_path,
            "echo",
            {"value": 1},
            argv=_probe_worker_command(tmp_path, probe, noise=b"a noisy .pth\n"),
        )
        assert child.exit_code == 0, child.stderr
        assert child.stdout.startswith(b"a noisy .pth\n")
        frames, error = decoded(child.stdout)
        assert frames == []
        assert error == protocol.FRAME_ERROR_BAD_PREFIX

    def test_the_settings_text_is_where_fairlib_reads_it_before_any_limit(
        self, children, tmp_path
    ):
        text = json.dumps({"api_keys": {}, "models": {}, "default_model": ""})
        child = _run_stream(
            children,
            tmp_path,
            "settings_view",
            settings_text=text,
            file_bytes=16,
        )
        assert child.exit_code == 0, child.stderr
        assert result_of(child.stream_frames)[protocol.FIELD_STATUS] == "ok"
        written = tmp_path / protocol.SETTINGS_DIRECTORY / protocol.SETTINGS_FILE
        assert written.read_text() == text
        assert stat.S_IMODE(written.stat().st_mode) == 0o600

    def test_fairlib_in_the_child_reads_the_settings_text(self, children, tmp_path):
        text = json.dumps({"api_keys": {}, "models": {}, "default_model": "unnamed"})
        child = _run_stream(children, tmp_path, "settings_view", settings_text=text)
        result = result_of(child.stream_frames)
        assert result[protocol.FIELD_STATUS] == protocol.STATUS_INTERNAL
        assert "unnamed" in result[protocol.FIELD_TEXT]

    def test_a_settings_file_that_cannot_be_written_is_the_internal_status(
        self, children, tmp_path
    ):
        (tmp_path / protocol.SETTINGS_DIRECTORY).write_text("in the way")
        child = _run_stream(
            children, tmp_path, "echo", {"value": 1}, settings_text="{}"
        )
        frames = child.stream_frames
        assert [frame["frame"] for frame in frames] == [protocol.FRAME_RESULT]
        assert frames[0][protocol.FIELD_STATUS] == protocol.STATUS_INTERNAL

    def test_the_descriptor_mode_keeps_stdout_on_its_own_pipe(self, children, tmp_path):
        child = _Child(tmp_path, [sys.executable, "-I", str(WORKER)], result=True)
        children.append(child)
        child.send(
            encode_frame(
                build_request(
                    **named_fields(
                        "write_both",
                        {"out_text": "OUT", "err_text": "ERR"},
                        result_fd=child.result_fd,
                        work_dir=child.home,
                    )
                )
            )
        )
        child.wait_exit()
        child.end()
        assert child.stdout == b"OUT"
        assert child.stderr == b"ERR"


def _start_composite(
    children: list[_Child],
    home: Path,
    function: str,
    arguments: Optional[dict[str, Any]] = None,
    *,
    required: str = "bounded",
    modules: tuple[str, ...] = (SELFTEST_MODULE,),
    **fields: Any,
) -> _Child:
    """A named run the way a backend carries it: a command that is the stream worker."""
    worker = [sys.executable, "-I", str(WORKER), protocol.REPLY_STREAM_ARGUMENT]
    options: dict[str, Any] = {}
    env: dict[str, str] = {}
    text = None
    if required == "isolated":
        options = _isolated(home, ("python3",), modules=modules)
        env = options.pop("env")
        text = json.dumps({"api_keys": {}, "models": {}, "default_model": ""})
    frame = encode_frame(
        build_request(
            **named_fields(
                function, arguments, required=required, settings_text=text, **fields
            )
        )
    )
    assert frame is not None
    return _start_command(children, home, worker, stdin=frame, env=env, **options)


class TestAStreamRunOverACommand:
    """The launcher's command mode carrying the worker's stream mode."""

    def test_the_group_of_a_named_run_dies_when_the_request_pipe_closes(
        self, children, tmp_path
    ):
        child = _start_composite(children, tmp_path, "sleep", {"seconds": 300.0})
        assert wait_for(lambda: len(decoded(child.stdout)[0]) >= 1, SHORT_WAIT)
        child.close_request()
        assert wait_for(lambda: not group_members(child.pid), SHORT_WAIT)


_PROBE_SOURCE = """
import os, subprocess, sys, threading, time
from fairlib.core.sandbox import bounded_entry_point

@bounded_entry_point
def grandchild_prints():
    subprocess.run(["echo", "from a grandchild"], check=True)
    return "ok"

@bounded_entry_point
def thread_count():
    return threading.active_count()

@bounded_entry_point
def read_stdin():
    return sys.stdin.read()

@bounded_entry_point
def partial_then_memory():
    print("part1", flush=True)
    os.write(2, b"part2")
    held = bytearray(1 << 40)
    return len(held)

@bounded_entry_point
def partial_then_sleep():
    print("partial", flush=True)
    time.sleep(300)

@bounded_entry_point
def raise_the_flag():
    import ctypes

    libc = ctypes.CDLL(None)
    before = libc.prctl(3, 0, 0, 0, 0)
    answer = libc.prctl(4, 1, 0, 0, 0)
    return [before, answer, libc.prctl(3, 0, 0, 0, 0)]

@bounded_entry_point
def stray_on_the_stream():
    for number in range(3, 64):
        try:
            if os.fstat(number).st_mode & 0o170000 == 0o010000:
                os.write(number, b"stray")
        except OSError:
            pass
    return "ok"
"""

_PROBE_WORKER = """
import importlib.util, os, sys
worker_path, probe_dir, noise = sys.argv[1], sys.argv[2], sys.argv[3]
os.write(1, noise.encode("ascii"))
sys.path.insert(0, probe_dir)
spec = importlib.util.spec_from_file_location("worker_under_test", worker_path)
worker = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = worker
spec.loader.exec_module(worker)
os._exit(worker._Worker(stream=True).run())
"""


def _probe_module(home: Path) -> Path:
    directory = home / "probe_code"
    directory.mkdir(exist_ok=True)
    (directory / "probe.py").write_text(_PROBE_SOURCE)
    return directory


def _probe_worker_command(home: Path, probe: Path, noise: bytes = b"") -> list[str]:
    script = home / "probe_code" / "start.py"
    script.write_text(_PROBE_WORKER)
    return [
        sys.executable,
        "-I",
        str(script),
        str(WORKER),
        str(probe),
        noise.decode("ascii"),
    ]
