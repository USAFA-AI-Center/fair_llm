# <NOT_REVIEWED>
# tests/modules/security/test_launcher.py
"""Tests of what the launcher does before it becomes a command, private to LocalWorkspace.

Every run here is a real child. Most go through LocalWorkspace.exec, as a named run
does, on the shipped launcher or on a shim that loads it and changes one thing before
it serves. What the shim saw reaches the test on the run's standard error, since a
confined process can write nowhere else. The launcher is started by hand only for a
request no backend would write.
"""

from __future__ import annotations

import asyncio
import errno
import os
import select
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Optional, Sequence

import pytest

from fairlib.core import sandbox_worker as protocol
from fairlib.core.errors import SandboxUnavailableError
from fairlib.core.interfaces.workspace import AbstractWorkspace
from fairlib.core.sandbox import (
    ComputeBounds,
    ExecConfinement,
    ExecResult,
    IsolationLevel,
)
from fairlib.core.sandbox_worker import FrameDecoder, encode_frame
from fairlib.core.stream_run import worker_command
from fairlib.modules.security import sandbox_launcher as launcher
from fairlib.modules.security.bounded_runner import BoundedRunner
from fairlib.modules.security.local_workspace import LocalWorkspace
from tests.modules.conftest import (
    PATIENCE_SECONDS,
    RunnerWorkspace,
    linux_only,
    refused_loader_shim_source,
    without_the_libffi_file,
)
from tests.modules.security.sandbox_helpers import (
    SELFTEST_MODULE,
    command_field,
    decoded,
    isolation_supported,
    launcher_request,
    named_request,
    named_run_frame,
    result_of,
)

pytestmark = [linux_only, pytest.mark.usefixtures("work_root")]

BOUNDED = IsolationLevel.BOUNDED
ISOLATED = IsolationLevel.ISOLATED
WALL = ComputeBounds(wall_seconds=PATIENCE_SECONDS)
LAUNCHER_PATH = Path(launcher.__file__).resolve()
CONFINING = ["set_no_new_privs", "apply_landlock", "apply_seccomp"]

_LAUNCHER_SHIM_SOURCE = """
import ctypes, errno, importlib.util, os, sys, threading
LAUNCHER, MODES, BYTECODE = {launcher!r}, {modes!r}, {bytecode!r}
modes = set(MODES.split(","))
if "fresh_bytecode" in modes:
    # A cache of this child's own, so what it writes reaches no other process.
    sys.pycache_prefix = BYTECODE
spec = importlib.util.spec_from_file_location("launcher_under_test", LAUNCHER)
under_test = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = under_test
spec.loader.exec_module(under_test)
wire = under_test._worker

def record(name):
    os.write(2, ("event:" + name + chr(10)).encode("ascii"))

def spied(name, function):
    def wrapper(*args, **kwargs):
        record(name)
        return function(*args, **kwargs)
    return wrapper

if "spy" in modes:
    threading.Thread.start = spied("thread_start", threading.Thread.start)
    os.fork = spied("fork", os.fork)
    real_load = under_test._load_confinement
    def load():
        if any(name.split(".")[0] == "fairlib" for name in sys.modules):
            record("fairlib_imported_before_confinement")
        record("confinement_load")
        module = real_load()
        if not isinstance(module, str):
            for name in ("set_no_new_privs", "apply_landlock", "apply_seccomp"):
                setattr(module, name, spied(name, getattr(module, name)))
        return module
    under_test._load_confinement = load
if "spy_limits" in modes:
    import resource
    resource.setrlimit = spied("setrlimit", resource.setrlimit)
if "python_thread" in modes:
    threading.Thread(target=threading.Event().wait, daemon=True).start()
if "native_thread" in modes:
    libc = ctypes.CDLL(None)
    thread_id = ctypes.c_ulong()
    start = ctypes.cast(libc.sleep, ctypes.c_void_p)
    if libc.pthread_create(ctypes.byref(thread_id), None, start, ctypes.c_void_p(60)):
        os._exit(99)
if "library_held" in modes:
    # What a library may do as it loads: a file of its own held open, inheritable.
    held = os.open(LAUNCHER, os.O_RDONLY)
    os.set_inheritable(held, True)
for refused, code in (("close_range_enosys", errno.ENOSYS), ("close_range_eperm", errno.EPERM)):
    if refused in modes:
        def refusing_call(name, *arguments, call=wire._libc_call, code=code):
            if name == "syscall" and arguments[0] == wire._CLOSE_RANGE_SYSCALLS[os.uname().machine]:
                record("close_range_refused")
                return -1, code
            return call(name, *arguments)
        wire._libc_call = refusing_call
if "no_c_library" in modes:
    wire._libc_call = lambda name, *arguments: (-1, errno.ENOSYS)
if "unknown_machine" in modes:
    wire._CLOSE_RANGE_SYSCALLS = {{}}
if "no_confinement" in modes:
    under_test._load_confinement = lambda: "The confinement module did not load here."
if "no_proc_walk" in modes:
    wire._PROC_FDS = "/proc/self/no-such-listing"
os._exit(under_test.main())
"""


def _on_a_shim(home: Path, modes: str) -> RunnerWorkspace:
    """A LocalWorkspace whose child starts on the shim, in the launcher's place."""
    script = home / "launcher_shim.py"
    script.write_text(
        _LAUNCHER_SHIM_SOURCE.format(
            launcher=str(LAUNCHER_PATH), modes=modes, bytecode=str(home / "bytecode")
        ),
        encoding="ascii",
    )
    return RunnerWorkspace(BoundedRunner(str(script)))


def _exec(
    workspace: AbstractWorkspace,
    command: Sequence[str],
    *,
    stdin: Optional[bytes] = None,
    level: IsolationLevel,
    limits: ComputeBounds = WALL,
) -> ExecResult:
    return asyncio.run(
        asyncio.wait_for(
            workspace.exec(
                command,
                cwd=None,
                stdin=stdin,
                limits=limits,
                required=level,
                confinement=ExecConfinement(code_modules=(SELFTEST_MODULE,)),
                label="the run under test",
            ),
            PATIENCE_SECONDS,
        )
    )


def _named(
    workspace: AbstractWorkspace,
    function: str,
    arguments: Optional[dict[str, Any]] = None,
    *,
    level: IsolationLevel,
    **fields: Any,
) -> tuple[ExecResult, list[dict[str, Any]]]:
    """A named run on workspace: the worker's command, its frame, the frames it wrote."""
    result = _exec(
        workspace,
        worker_command(),
        stdin=named_run_frame(function, arguments, required=level, **fields),
        level=level,
    )
    frames, error = decoded(result.stdout)
    assert error is None, result.stderr
    return result, frames


def _events(result: ExecResult) -> list[str]:
    """What the shim recorded, in order, out of the run's standard error."""
    lines = result.stderr.decode("ascii", "replace").splitlines()
    return [line[6:] for line in lines if line.startswith("event:")]


def _name_of(path: Path) -> str:
    """How a child's descriptor report names the regular file at path."""
    status = os.stat(path)
    return f"file:[{status.st_dev}:{status.st_ino}]"


@isolation_supported
class TestTheIsolatedChild:
    """The launcher confines the child when the request requires the isolated level."""

    def test_confinement_is_applied_before_the_watcher_is_forked(self, tmp_path):
        result, frames = _named(
            _on_a_shim(tmp_path, "spy"), "echo", {"value": 7}, level=ISOLATED
        )
        events = _events(result)
        assert [e for e in events if e in CONFINING] == CONFINING, events
        assert "fork" in events, events
        assert all(events.index(step) < events.index("fork") for step in CONFINING)
        assert "fairlib_imported_before_confinement" not in events
        assert "thread_start" not in events
        assert result.exit_code == 0, result.stderr
        assert frames[0]["isolation"] == protocol.ISOLATION_ISOLATED
        assert result_of(frames)["value"] == 7

    def test_the_confinement_module_loads_before_any_limit_is_set(self, tmp_path):
        result, _ = _named(
            _on_a_shim(tmp_path, "spy,spy_limits"), "echo", {"value": 7}, level=ISOLATED
        )
        events = _events(result)
        assert result.exit_code == 0, result.stderr
        assert events.index("confinement_load") < events.index("setrlimit"), events

    def test_a_file_bound_truncates_no_bytecode_file_of_the_confinement_module(
        self, tmp_path
    ):
        """A short bytecode file would break every later import of the module.

        The load is held to before the limits, since a write past a file size
        limit is cut short and the import system takes the short file for whole.
        """
        result = _exec(
            _on_a_shim(tmp_path, "fresh_bytecode"),
            [sys.executable, "-I", "-B", "-c", "print('ran')"],
            level=ISOLATED,
            limits=ComputeBounds(wall_seconds=PATIENCE_SECONDS, file_bytes=16),
        )
        assert result.exit_code == 0, result.stderr
        written = list((tmp_path / "bytecode").rglob("confinement.*.pyc"))
        assert len(written) == 1
        assert written[0].stat().st_size > 16

    @pytest.mark.parametrize("thread", ["python_thread", "native_thread"])
    def test_a_thread_started_before_confinement_is_refused(self, tmp_path, thread):
        with pytest.raises(SandboxUnavailableError, match="thread") as caught:
            _named(_on_a_shim(tmp_path, thread), "echo", {"value": 1}, level=ISOLATED)
        assert caught.value.required is ISOLATED

    def test_an_isolated_request_completes_and_is_attested_isolated(self):
        result, frames = _named(
            LocalWorkspace(), "echo", {"value": {"a": [1, 2]}}, level=ISOLATED
        )
        assert result.exit_code == 0, result.stderr
        assert frames[0]["isolation"] == protocol.ISOLATION_ISOLATED
        assert frames[1] == {
            "frame": protocol.FRAME_RESULT,
            "status": protocol.STATUS_OK,
            "value": {"a": [1, 2]},
        }

    def test_the_isolated_child_sees_its_descriptors_without_proc(self):
        result, frames = _named(LocalWorkspace(), "report_environment", level=ISOLATED)
        assert result.exit_code == 0, result.stderr
        seen = result_of(frames)["value"]
        targets = {int(fd): target for fd, target in seen["open_fds"].items()}
        assert targets[0] == "/dev/null"
        assert targets[1].startswith("pipe:") and targets[2].startswith("pipe:")
        private = {fd: t for fd, t in targets.items() if fd > 2}
        assert all(seen["cloexec_fds"][str(fd)] is True for fd in private)
        assert len(without_the_libffi_file(seen)) == 1, targets
        # The isolated child cannot read its own /proc entry.
        assert seen["proc_readable"] is False

    def test_a_grandchild_of_the_isolated_child_inherits_only_the_standard_three(self):
        result, frames = _named(
            LocalWorkspace(), "grandchild_descriptors", level=ISOLATED
        )
        assert result.exit_code == 0, result.stderr
        assert result_of(frames)["status"] == protocol.STATUS_OK, result.stderr
        assert sorted(int(fd) for fd in frames[1]["value"]) == [0, 1, 2]

    def test_an_isolated_child_still_never_calls_an_unregistered_function(
        self, tmp_path
    ):
        marker = tmp_path / "called.marker"
        result, frames = _named(
            LocalWorkspace(),
            "unregistered_function",
            {"marker_path": str(marker)},
            level=ISOLATED,
        )
        assert result.exit_code == protocol.EXIT_CODES[protocol.STATUS_NOT_REGISTERED]
        assert frames[0]["isolation"] == protocol.ISOLATION_ISOLATED
        assert frames[1]["status"] == protocol.STATUS_NOT_REGISTERED
        assert not marker.exists()

    def test_an_isolated_child_under_a_memory_bound_holds_no_record(self):
        result, frames = _named(
            LocalWorkspace(),
            "report_environment",
            level=ISOLATED,
            memory_bytes=1 << 31,
            wall_seconds=PATIENCE_SECONDS,
        )
        assert result.exit_code == 0, result.stderr
        seen = result_of(frames)["value"]
        targets = {int(fd): target for fd, target in seen["open_fds"].items()}
        assert len(without_the_libffi_file(seen)) == 1, targets
        assert seen["proc_readable"] is False


def _held(target: str, access: int, links: int, mode: int, close_on_exec=True) -> dict:
    """A child's report that holds the reply pipe and one regular file at descriptor 4."""
    return {
        "open_fds": {"0": "/dev/null", "3": "pipe:[1]", "4": target},
        "cloexec_fds": {"0": False, "3": True, "4": close_on_exec},
        "regular_files": {"4": {"access": access, "links": links, "mode": mode}},
    }


def _interpreter_name() -> str:
    status = os.stat(os.path.realpath(sys.executable))
    return f"file:[{status.st_dev}:{status.st_ino}]"


class TestTheFileARowTakesForLibffis:
    """Only the two files libffi holds leave a row's count of a child's descriptors."""

    def test_the_interpreter_read_only_leaves_the_count(self):
        seen = _held(_interpreter_name(), os.O_RDONLY, 1, 0o755)
        assert without_the_libffi_file(seen) == {3: "pipe:[1]"}

    def test_an_unnamed_owner_only_file_read_write_leaves_the_count(self):
        seen = _held("file:[1:2]", os.O_RDWR, 0, 0o700)
        assert without_the_libffi_file(seen) == {3: "pipe:[1]"}

    @pytest.mark.parametrize(
        ("access", "links", "mode"),
        [
            (os.O_RDWR, 1, 0o700),
            (os.O_RDWR, 0, 0o600),
            (os.O_RDONLY, 0, 0o700),
            (os.O_WRONLY, 0, 0o700),
        ],
    )
    def test_any_other_file_stays_in_the_count(self, access, links, mode):
        seen = _held("file:[1:2]", access, links, mode)
        assert 4 in without_the_libffi_file(seen)

    @pytest.mark.parametrize("access", [os.O_RDWR, os.O_WRONLY])
    def test_the_interpreter_open_for_writing_stays_in_the_count(self, access):
        seen = _held(_interpreter_name(), access, 1, 0o755)
        assert 4 in without_the_libffi_file(seen)

    def test_a_second_such_file_fails_the_row(self):
        seen = _held("file:[1:2]", os.O_RDWR, 0, 0o700)
        seen["open_fds"]["5"] = _interpreter_name()
        seen["cloexec_fds"]["5"] = True
        seen["regular_files"]["5"] = {"access": os.O_RDONLY, "links": 1, "mode": 0o755}
        with pytest.raises(AssertionError):
            without_the_libffi_file(seen)

    def test_such_a_file_a_program_could_inherit_fails_the_row(self):
        seen = _held("file:[1:2]", os.O_RDWR, 0, 0o700, close_on_exec=False)
        with pytest.raises(AssertionError):
            without_the_libffi_file(seen)


class TestABoundedCommand:
    def test_it_applies_no_kernel_confinement(self, tmp_path):
        result, frames = _named(
            _on_a_shim(tmp_path, "spy"), "echo", {"value": 3}, level=BOUNDED
        )
        assert result.exit_code == 0, result.stderr
        assert frames[0]["isolation"] == protocol.ISOLATION_BOUNDED
        events = _events(result)
        assert [e for e in events if e in (*CONFINING, "confinement_load")] == []
        assert "thread_start" not in events


def _launcher_by_hand(
    home: Path,
    work_dir: str,
    *,
    required: str = protocol.ISOLATION_ISOLATED,
    argv: Sequence[str] = ("true",),
    in_group: Optional[int] = None,
) -> tuple[int, list[dict[str, Any]]]:
    """Start the launcher in home on a request naming work_dir, and end it.

    A backend names the directory it starts the child in and starts it leading a group
    of its own, so only a launcher started by hand can name another directory or join
    the group in_group leads. The command is never reached in any test that uses this.
    """
    result_read, result_write = os.pipe()
    frame = encode_frame(
        launcher_request(
            command_field(argv, str(home), result_write, work_dir=work_dir),
            required=required,
        )
    )
    assert frame is not None
    child = subprocess.Popen(
        [sys.executable, "-I", str(LAUNCHER_PATH)],
        stdin=subprocess.PIPE,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=in_group is None,
        process_group=-1 if in_group is None else in_group,
        close_fds=True,
        pass_fds=(result_write,),
        cwd=str(home),
        env={"HOME": str(home), "TMPDIR": str(home)},
    )
    os.close(result_write)
    try:
        child.communicate(frame, timeout=PATIENCE_SECONDS)
        decoder = FrameDecoder()
        frames: list[dict[str, Any]] = []
        deadline = time.monotonic() + PATIENCE_SECONDS
        while True:
            left = max(deadline - time.monotonic(), 0)
            if not select.select([result_read], [], [], left)[0]:
                pytest.fail("A process still holds the write end of the attest pipe.")
            chunk = os.read(result_read, 65536)
            if not chunk:
                return child.returncode, frames
            frames.extend(decoder.feed(chunk))
    finally:
        os.close(result_read)
        try:
            os.killpg(child.pid if in_group is None else in_group, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass
        child.wait(PATIENCE_SECONDS)


class TestAChildThatLeadsNoGroup:
    """A launcher in another's group cannot end its command's group, so it runs nothing."""

    @pytest.mark.parametrize(
        "required, status, words",
        [
            (protocol.ISOLATION_BOUNDED, protocol.STATUS_CONFINEMENT_FAILED, "watcher"),
            (protocol.ISOLATION_ISOLATED, protocol.STATUS_ISOLATION_FAILED, "scope"),
        ],
    )
    def test_the_launcher_refuses_and_its_starters_group_lives(
        self, tmp_path, required, status, words
    ):
        home = Path(os.path.realpath(tmp_path))
        marker = home / "ran"
        starter = subprocess.Popen(
            [
                sys.executable,
                "-I",
                "-c",
                f"import time; time.sleep({PATIENCE_SECONDS})",
            ],
            process_group=0,
        )
        try:
            code, frames = _launcher_by_hand(
                home,
                str(home),
                required=required,
                argv=["/bin/touch", str(marker)],
                in_group=starter.pid,
            )
            assert starter.poll() is None
        finally:
            starter.kill()
            starter.wait(PATIENCE_SECONDS)
        assert code == protocol.EXIT_CODES[status]
        assert frames[-1]["status"] == status
        assert "process group" in frames[-1]["text"] and words in frames[-1]["text"]
        assert not marker.exists()


class TestAnAttestPipeThatCannotBeUsed:
    """A launcher handed no usable pipe says why on its standard error, and runs nothing."""

    @pytest.mark.parametrize("attest_fd", [None, True, 0, 1, 2, -1, "3", 3.0, 1000])
    def test_it_writes_no_frame_and_exits_at_the_bad_request_status(
        self, tmp_path, attest_fd
    ):
        home = Path(os.path.realpath(tmp_path))
        marker = home / "ran"
        frame = encode_frame(
            launcher_request(
                {
                    **command_field(["/bin/touch", str(marker)], str(home), 3),
                    protocol.FIELD_ATTEST_FD: attest_fd,
                }
            )
        )
        assert frame is not None
        done = subprocess.run(
            [sys.executable, "-I", str(LAUNCHER_PATH)],
            input=frame,
            capture_output=True,
            start_new_session=True,
            close_fds=True,
            cwd=str(home),
            env={"HOME": str(home), "TMPDIR": str(home)},
            timeout=PATIENCE_SECONDS,
        )
        assert done.returncode == protocol.EXIT_CODES[protocol.STATUS_BAD_REQUEST]
        assert b"attest_fd" in done.stderr
        assert done.stdout == b""
        assert not marker.exists()

    def test_a_frame_with_no_command_has_no_pipe_either(self, tmp_path):
        frame = encode_frame(named_request("echo", {"value": 1}))
        assert frame is not None
        done = subprocess.run(
            [sys.executable, "-I", str(LAUNCHER_PATH)],
            input=frame,
            capture_output=True,
            start_new_session=True,
            close_fds=True,
            cwd=str(tmp_path),
            env={"HOME": str(tmp_path), "TMPDIR": str(tmp_path)},
            timeout=PATIENCE_SECONDS,
        )
        assert done.returncode == protocol.EXIT_CODES[protocol.STATUS_BAD_REQUEST]
        assert b"attest_fd" in done.stderr
        assert done.stdout == b""


class TestAFailureBeforeThePipe:
    """A launcher's own failure with no pipe to report on exits at its own status."""

    def test_a_defect_exits_at_the_internal_code_and_not_as_a_bad_request(
        self, tmp_path
    ):
        """A working directory that is gone fails the launcher's first read of it."""
        gone = Path(os.path.realpath(tmp_path)) / "gone"
        gone.mkdir()
        done = subprocess.run(
            [
                "/bin/sh",
                "-c",
                'cd "$1" && rmdir "$1" && shift && exec "$@"',
                "sh",
                str(gone),
                sys.executable,
                "-I",
                str(LAUNCHER_PATH),
            ],
            input=b"",
            capture_output=True,
            start_new_session=True,
            close_fds=True,
            cwd=str(tmp_path),
            timeout=PATIENCE_SECONDS,
        )
        assert b"FileNotFoundError" in done.stderr
        assert done.returncode == protocol.EXIT_CODES[protocol.STATUS_INTERNAL]
        assert done.returncode != protocol.EXIT_CODES[protocol.STATUS_BAD_REQUEST]
        assert done.stdout == b""


class TestWhatTheLauncherServes:
    """It runs the command a request names, and never an entry point."""

    def test_a_request_on_its_attest_pipe_that_names_an_entry_point_is_refused(
        self, tmp_path
    ):
        home = Path(os.path.realpath(tmp_path))
        marker = home / "ran"
        read_end, write_end = os.pipe()
        frame = encode_frame(
            {
                **launcher_request(
                    command_field(["/bin/touch", str(marker)], str(home), write_end)
                ),
                protocol.FIELD_ENTRY_POINT: f"{SELFTEST_MODULE}:echo",
            }
        )
        assert frame is not None
        try:
            done = subprocess.run(
                [sys.executable, "-I", str(LAUNCHER_PATH)],
                input=frame,
                capture_output=True,
                start_new_session=True,
                close_fds=True,
                pass_fds=(write_end,),
                cwd=str(home),
                env={"HOME": str(home), "TMPDIR": str(home)},
                timeout=PATIENCE_SECONDS,
            )
        finally:
            os.close(write_end)
        with os.fdopen(read_end, "rb") as pipe:
            frames, problem = decoded(pipe.read())
        assert problem is None
        assert done.returncode == protocol.EXIT_CODES[protocol.STATUS_BAD_REQUEST]
        assert frames[0][protocol.FIELD_STATUS] == protocol.STATUS_BAD_REQUEST
        assert protocol.FIELD_ENTRY_POINT in frames[0][protocol.FIELD_TEXT]
        assert not marker.exists()


@isolation_supported
class TestTheIsolatedChildsWorkRoot:
    """The child confines itself to the work directory the request names, and only
    when that is the directory it runs in."""

    def test_a_work_dir_that_is_not_the_working_directory_is_refused(self, tmp_path):
        home = Path(os.path.realpath(tmp_path))
        other = home / "other"
        other.mkdir()
        code, frames = _launcher_by_hand(home, str(other))
        assert code == protocol.EXIT_CODES[protocol.STATUS_ISOLATION_FAILED]
        assert frames[0]["status"] == protocol.STATUS_ISOLATION_FAILED
        assert "working directory" in frames[0]["text"]

    def test_a_work_dir_named_through_a_link_is_refused(self, tmp_path):
        home = Path(os.path.realpath(tmp_path))
        link = home.parent / f"{home.name}-link"
        link.symlink_to(home)
        try:
            code, frames = _launcher_by_hand(home, str(link))
        finally:
            link.unlink()
        assert code == protocol.EXIT_CODES[protocol.STATUS_ISOLATION_FAILED]
        assert "link" in frames[0]["text"]

    def test_the_directory_it_runs_in_confines_and_completes(self):
        result, frames = _named(LocalWorkspace(), "echo", {"value": 3}, level=ISOLATED)
        assert result.exit_code == 0, result.stderr
        assert frames[1]["value"] == 3


def _on_a_refused_loader(home: Path, reason: str) -> RunnerWorkspace:
    """A LocalWorkspace whose launcher reads its loader grant as refused for reason."""
    script = home / "refused_loader_launcher.py"
    script.write_text(
        refused_loader_shim_source(str(LAUNCHER_PATH), reason), encoding="ascii"
    )
    return RunnerWorkspace(BoundedRunner(str(script)))


@isolation_supported
class TestTheLibraryRefusalInTheHandshake:
    def test_an_isolated_child_whose_loader_is_granted_attests_none(self):
        result, frames = _named(LocalWorkspace(), "echo", {"value": 2}, level=ISOLATED)
        assert result.exit_code == 0, result.stderr
        assert frames[0][protocol.FIELD_LIBRARY_REFUSAL] is None
        assert frames[1]["value"] == 2

    def test_a_refused_loader_grant_is_attested_and_a_run_still_completes(
        self, tmp_path
    ):
        result, frames = _named(
            _on_a_refused_loader(tmp_path, "which is refused in this test"),
            "echo",
            {"value": 4},
            level=ISOLATED,
        )
        assert result.exit_code == 0, result.stderr
        reason = frames[0][protocol.FIELD_LIBRARY_REFUSAL]
        assert isinstance(reason, str)
        assert "which is refused in this test" in reason
        assert frames[1] == {
            "frame": protocol.FRAME_RESULT,
            "status": protocol.STATUS_OK,
            "value": 4,
        }

    def test_a_refused_loader_grant_comes_before_an_import_failure(self, tmp_path):
        result, frames = _named(
            _on_a_refused_loader(tmp_path, "which is refused in this test"),
            "no_such_package_anywhere.module:run",
            level=ISOLATED,
        )
        assert result.exit_code == protocol.EXIT_CODES[protocol.STATUS_NOT_IMPORTABLE]
        handshake, reply = frames
        assert (
            "which is refused in this test" in handshake[protocol.FIELD_LIBRARY_REFUSAL]
        )
        assert reply["status"] == protocol.STATUS_NOT_IMPORTABLE


class TestTheDescriptorSeal:
    """The launcher seals its descriptors, so what a library held stops at its exec."""

    @pytest.mark.parametrize(
        ("modes", "event"),
        [
            ("no_proc_walk", None),
            ("close_range_enosys", "close_range_refused"),
            ("close_range_eperm", "close_range_refused"),
            ("no_c_library", None),
            ("unknown_machine", None),
        ],
    )
    def test_what_a_library_held_does_not_reach_the_command(
        self, tmp_path, modes, event
    ):
        result, frames = _named(
            _on_a_shim(tmp_path, f"library_held,spy,{modes}"),
            "report_environment",
            level=BOUNDED,
        )
        assert result.exit_code == 0, result.stderr
        assert (
            _name_of(LAUNCHER_PATH)
            not in result_of(frames)["value"]["open_fds"].values()
        )
        if event is not None:
            assert event in _events(result)

    def test_a_confinement_module_that_did_not_load_leaves_a_bounded_run_sealed(
        self, tmp_path
    ):
        result, frames = _named(
            _on_a_shim(tmp_path, "library_held,no_confinement,no_proc_walk"),
            "report_environment",
            level=BOUNDED,
        )
        assert result.exit_code == 0, result.stderr
        assert (
            _name_of(LAUNCHER_PATH)
            not in result_of(frames)["value"]["open_fds"].values()
        )

    @isolation_supported
    def test_a_confinement_module_that_did_not_load_refuses_an_isolated_run(
        self, tmp_path
    ):
        with pytest.raises(
            SandboxUnavailableError, match="The confinement module did not load here."
        ):
            _named(
                _on_a_shim(tmp_path, "library_held,no_confinement,no_proc_walk"),
                "report_environment",
                level=ISOLATED,
            )

    @pytest.mark.parametrize(
        ("unreached", "reason"),
        [
            ("no_c_library", "close_range failed"),
            ("close_range_enosys", os.strerror(errno.ENOSYS)),
            ("close_range_eperm", os.strerror(errno.EPERM)),
            ("unknown_machine", "no syscall table"),
        ],
    )
    def test_a_launcher_that_cannot_seal_refuses_and_runs_nothing(
        self, tmp_path, unreached, reason
    ):
        marker = tmp_path / "ran"
        with pytest.raises(SandboxUnavailableError) as caught:
            _exec(
                _on_a_shim(tmp_path, f"library_held,{unreached},no_proc_walk"),
                [sys.executable, "-I", "-c", f"open({str(marker)!r}, 'w').close()"],
                level=BOUNDED,
            )
        assert caught.value.available == frozenset()
        assert "close-on-exec" in str(caught.value)
        assert reason in str(caught.value)
        assert not marker.exists()
