# <NOT_REVIEWED>
"""Tests that drive the real bounded child over its wire protocol.

The helper here is test code that speaks the protocol by hand. Every child
is started in its own session, and every session is force-killed when the
test ends; nothing here limits or signals the pytest process.
"""

from __future__ import annotations

import ast
import builtins
import errno
import importlib
import json
import math
import os
import selectors
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Iterator, Optional

import pytest

from fairlib.core import sandbox_worker as protocol
from fairlib.core.sandbox_worker import (
    FrameDecoder,
    build_request,
    encode_frame,
)
from fairlib.modules.security import confinement, sandbox_selftest
from fairlib.modules.security import sandbox_launcher as launcher
from tests.modules.conftest import (
    PATIENCE_SECONDS,
    _pid_alive,
    expected_core_limit,
    linux_only,
    refused_loader_shim_source,
    without_the_interpreter_file,
)

WORKER_PATH = Path(launcher.__file__).resolve()
"""What the runner starts: the launcher, which serves the worker's run."""
CORE_WORKER_PATH = Path(protocol.__file__).resolve()
SELFTEST = "fairlib.modules.security.sandbox_selftest"


_CHILD_HOME = "/the-child-s-own-home"
"""A request's work_dir that _Child.send replaces with the directory the child runs in."""


def _request(function: str, arguments: Optional[dict[str, Any]] = None, **fields: Any):
    values: dict[str, Any] = {
        "entry_point": function if ":" in function else f"{SELFTEST}:{function}",
        "arguments": {} if arguments is None else arguments,
        "cpu_seconds": 0.0,
        "memory_bytes": 0,
        "wall_seconds": 0.0,
        "output_bytes": 0,
        "file_bytes": 0,
        "max_tasks": 0,
        "kill_grace_seconds": 0.0,
        "int_max_str_digits": 4300,
        "text_chars": 0,
        "origins": {"read_dirs": [], "read_files": [], "list_dirs": []},
        "grants": {
            "read_dirs": [],
            "read_files": [],
            "write_dirs": [],
            "write_files": [],
        },
        "required": "bounded",
        "collect_artifacts": True,
        "result_fd": 3,
        "work_dir": _CHILD_HOME,
    }
    values.update(fields)
    return build_request(**values)


class _Child:
    """One worker process and the four pipes a parent holds to it.

    The result pipe is made here and its write end is handed over by number;
    this side closes its own copy of that end once the child exists, so the
    end of the result stream is observable.
    """

    def __init__(
        self,
        home: Path,
        command: Optional[list[str]] = None,
        extra_env: Optional[dict[str, str]] = None,
    ) -> None:
        self.started = time.monotonic()
        self.home = os.path.realpath(home)
        self.result_read, self.result_fd = os.pipe()
        env = {"HOME": str(home), "TMPDIR": str(home), "OMP_NUM_THREADS": "8"}
        env.update(extra_env or {})
        try:
            self.proc = subprocess.Popen(
                command or [sys.executable, "-I", str(WORKER_PATH)],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                start_new_session=True,
                close_fds=True,
                pass_fds=(self.result_fd,),
                cwd=str(home),
                env=env,
            )
        finally:
            os.close(self.result_fd)
        self.decoder = FrameDecoder()
        self.frames: list[dict[str, Any]] = []
        self.result_at_end = False
        self.extra_pids: list[int] = []
        self._captured = {"stdout": bytearray(), "stderr": bytearray()}
        self._drains = [
            threading.Thread(target=self._drain, args=(name,), daemon=True)
            for name in self._captured
        ]
        for thread in self._drains:
            thread.start()

    def _drain(self, name: str) -> None:
        stream = getattr(self.proc, name)
        assert stream is not None
        while True:
            chunk = os.read(stream.fileno(), 65536)
            if not chunk:
                return
            self._captured[name].extend(chunk)

    def send(
        self, payload: "bytes | dict[str, Any]", own_result_fd: bool = False
    ) -> None:
        if isinstance(payload, dict):
            if not own_result_fd:
                payload["result_fd"] = self.result_fd
            if payload.get("work_dir") == _CHILD_HOME:
                payload["work_dir"] = self.home
            encoded = encode_frame(payload)
            assert encoded is not None
            payload = encoded
        stream = self.proc.stdin
        assert stream is not None
        try:
            stream.write(payload)
            stream.flush()
        except BrokenPipeError:
            pass

    def read_frames(self, count: int, timeout: float = PATIENCE_SECONDS) -> None:
        """Read the result pipe until count frames arrived, EOF, or the deadline."""
        deadline = time.monotonic() + timeout
        with selectors.DefaultSelector() as selector:
            selector.register(self.result_read, selectors.EVENT_READ)
            while len(self.frames) < count and self.decoder.error is None:
                remaining = deadline - time.monotonic()
                assert remaining > 0, f"no frame within {timeout} s: {self.stderr!r}"
                if not selector.select(remaining):
                    continue
                chunk = os.read(self.result_read, 65536)
                if not chunk:
                    self.result_at_end = True
                    return
                self.frames.extend(self.decoder.feed(chunk))

    def finish(self, timeout: float = PATIENCE_SECONDS) -> int:
        """Read the result pipe to its end and wait for the leader to exit."""
        self.read_frames(sys.maxsize, timeout)
        code = self.proc.wait(timeout)
        for thread in self._drains:
            thread.join(timeout)
        return code

    def close_request_pipe(self) -> None:
        stream = self.proc.stdin
        assert stream is not None
        stream.close()

    @property
    def stdout(self) -> str:
        return bytes(self._captured["stdout"]).decode("utf-8", "replace")

    @property
    def stderr(self) -> str:
        return bytes(self._captured["stderr"]).decode("utf-8", "replace")

    def destroy(self) -> None:
        for pid in self.extra_pids:
            try:
                os.kill(pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                pass
        try:
            os.killpg(self.proc.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass
        self.proc.wait(PATIENCE_SECONDS)
        os.close(self.result_read)
        for stream in (self.proc.stdin, self.proc.stdout, self.proc.stderr):
            if stream is not None:
                try:
                    stream.close()
                except OSError:
                    pass


@pytest.fixture
def spawn(tmp_path: Path) -> Iterator[Any]:
    children: list[_Child] = []

    def start(
        command: Optional[list[str]] = None,
        extra_env: Optional[dict[str, str]] = None,
    ) -> _Child:
        child = _Child(tmp_path, command, extra_env)
        children.append(child)
        return child

    try:
        yield start
    finally:
        for child in children:
            child.destroy()


def _run(spawn: Any, payload: "bytes | dict[str, Any]") -> tuple[_Child, int]:
    child = spawn()
    child.send(payload)
    return child, child.finish()


def _snapshot() -> dict[str, Any]:
    import resource

    names = [n for n in dir(resource) if n.startswith("RLIMIT_")]
    handlers = {}
    for number in (signal.SIGALRM, signal.SIGXCPU, signal.SIGTERM, signal.SIGPIPE):
        handlers[int(number)] = signal.getsignal(number)
    return {
        "rlimits": {n: resource.getrlimit(getattr(resource, n)) for n in names},
        "fds": {
            fd: os.readlink(f"/proc/self/fd/{fd}")
            for fd in range(256)
            if os.path.exists(f"/proc/self/fd/{fd}")
        },
        "env": dict(os.environ),
        "digits": sys.get_int_max_str_digits(),
        "handlers": handlers,
        "timer": signal.getitimer(signal.ITIMER_REAL),
        "threads": threading.active_count(),
        "dumpable": Path("/proc/self/status").read_text().count("\n") > 0,
    }


class TestImportIsInert:
    @linux_only
    @pytest.mark.parametrize("dotted", [protocol.__name__, sandbox_selftest.__name__])
    def test_importing_changes_nothing_about_the_process(self, dotted):
        package, name = dotted.rsplit(".", 1)
        original = sys.modules.get(dotted)
        before = _snapshot()
        sys.modules.pop(dotted, None)
        try:
            module = importlib.import_module(dotted)
            importlib.reload(module)
        finally:
            # Re-executing the module made new class objects; every other
            # test holds the originals, and a bounded tool's class path must
            # resolve back to the class the registered tool is. Put the
            # original module back, in sys.modules and on its package, so
            # identity holds for the rest of the run.
            if original is not None:
                sys.modules[dotted] = original
                setattr(sys.modules[package], name, original)
        assert _snapshot() == before

    @pytest.mark.parametrize("dotted", [protocol.__name__, sandbox_selftest.__name__])
    def test_importable_where_the_posix_only_modules_do_not_exist(self, dotted):
        code = (
            "import sys\n"
            "for gone in ('resource', 'fcntl', 'pwd', 'grp', 'termios'):\n"
            "    sys.modules[gone] = None\n"
            f"import {dotted} as module\n"
            "sys.stdout.write('imported ' + module.__name__)\n"
        )
        done = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            timeout=PATIENCE_SECONDS * 2,
        )
        assert done.returncode == 0, done.stderr
        assert done.stdout == f"imported {dotted}"

    @pytest.mark.parametrize("path", [CORE_WORKER_PATH, WORKER_PATH])
    def test_the_worker_file_imports_the_standard_library_only(self, path):
        code = (
            "import importlib.util, sys\n"
            f"spec = importlib.util.spec_from_file_location('w', {str(path)!r})\n"
            "module = importlib.util.module_from_spec(spec)\n"
            "sys.modules['w'] = module\n"
            "spec.loader.exec_module(module)\n"
            "stdlib = sys.stdlib_module_names\n"
            "foreign = sorted(m for m in sys.modules if m.split('.')[0] not in stdlib"
            " and m != 'w' and not m.startswith('_'))\n"
            "sys.stdout.write(repr(foreign))\n"
        )
        done = subprocess.run(
            [sys.executable, "-I", "-S", "-c", code],
            capture_output=True,
            text=True,
            timeout=PATIENCE_SECONDS,
        )
        assert done.returncode == 0, done.stderr
        assert done.stdout == "[]"

    @pytest.mark.parametrize("module", [protocol, launcher, sandbox_selftest])
    def test_no_object_serializer_is_named_in_the_source(self, module):
        source = Path(module.__file__).read_text()
        for word in ("pickle", "marshal", "shelve", "eval(", "exec("):
            assert word not in source


@linux_only
class TestHandshakeAndResult:
    def test_a_registered_target_answers_with_a_handshake_then_its_value(self, spawn):
        child, code = _run(spawn, _request("echo", {"value": {"k": [1, None, "x"]}}))
        assert code == 0 and child.decoder.finish() is None, child.stderr
        handshake, result = child.frames
        assert handshake["frame"] == protocol.FRAME_HANDSHAKE
        assert handshake["protocol"] == protocol.PROTOCOL_VERSION
        assert handshake["isolation"] == protocol.ISOLATION_BOUNDED
        assert handshake["pid"] == child.proc.pid
        assert handshake["group_leader"] is True
        assert handshake["core_bytes"] == expected_core_limit()
        assert handshake["dumpable"] == 0
        assert handshake["address_space_bytes"] is None
        assert handshake["wall_backstop_seconds"] == 0
        assert handshake["int_max_str_digits"] == 4300
        assert set(handshake["threads_pinned"]) == set(protocol.PINNED_THREAD_VARIABLES)
        assert result == {
            "frame": protocol.FRAME_RESULT,
            "status": protocol.STATUS_OK,
            "value": {"k": [1, None, "x"]},
        }

    def test_the_handshake_is_written_before_the_target_is_imported(self, spawn):
        child = spawn()
        child.send(_request("sleep", {"seconds": PATIENCE_SECONDS}))
        child.read_frames(1)
        assert [f["frame"] for f in child.frames] == [protocol.FRAME_HANDSHAKE]

    def test_text_written_to_stdout_arrives_on_stdout_and_the_frames_stay_clean(
        self, spawn
    ):
        child, code = _run(spawn, _request("print_then_return", {"text": "chatter"}))
        assert code == 0 and child.decoder.finish() is None
        assert len(child.frames) == 2
        assert child.frames[1]["value"] == "chatter"
        assert child.stdout == "chatter\n"
        assert child.stderr == ""

    def test_stdout_and_stderr_each_arrive_on_their_own_pipe(self, spawn):
        child, code = _run(
            spawn, _request("write_both", {"out_text": "to out", "err_text": "to err"})
        )
        assert code == 0 and len(child.frames) == 2
        assert child.stdout == "to out"
        assert child.stderr == "to err"

    def test_a_json_null_return_is_a_value(self, spawn):
        child, code = _run(spawn, _request("echo", {"value": None}))
        assert code == 0
        assert child.frames[1] == {"frame": "result", "status": "ok", "value": None}

    def test_the_memory_limit_is_attested_and_the_backstop_is_armed(self, spawn):
        child, code = _run(
            spawn,
            _request(
                "report_environment",
                memory_bytes=1 << 31,
                wall_seconds=PATIENCE_SECONDS,
                kill_grace_seconds=2.5,
            ),
        )
        assert code == 0, child.stderr
        handshake, result = child.frames
        assert handshake["address_space_bytes"] == 1 << 31
        assert handshake["wall_backstop_seconds"] == PATIENCE_SECONDS + 2.5
        seen = result["value"]
        assert seen["rlimits"]["as"] == [1 << 31, 1 << 31]
        assert 0 < seen["itimer_remaining"] <= PATIENCE_SECONDS + 2.5
        assert seen["sigalrm_default"] is True

    def test_the_file_size_limit_is_attested_and_its_signal_kills(self, spawn):
        child, code = _run(spawn, _request("report_environment", file_bytes=4096))
        assert code == 0, child.stderr
        handshake, result = child.frames
        assert handshake["file_size_bytes"] == 4096
        seen = result["value"]
        assert seen["rlimits"]["fsize"] == [4096, 4096]
        assert seen["sigxfsz_default"] is True

    def test_no_file_size_bound_attests_no_limit(self, spawn):
        child, code = _run(spawn, _request("report_environment"))
        assert code == 0, child.stderr
        handshake, _ = child.frames
        assert handshake["file_size_bytes"] is None

    def test_no_task_bound_attests_no_task_limit(self, spawn):
        child, code = _run(spawn, _request("echo", {"value": 1}))
        assert code == 0, child.stderr
        handshake, _ = child.frames
        assert handshake["tasks_max"] is None

    def test_a_task_bound_attests_the_limit_of_the_cgroup_it_runs_in(self, spawn):
        # Spawned here, the worker shares this process's cgroup, so it reads
        # the same limit; the parent refuses the run when that is not within
        # the bound, which only a task scope makes it.
        child, code = _run(spawn, _request("echo", {"value": 1}, max_tasks=8))
        assert code == 0, child.stderr
        handshake, _ = child.frames
        assert handshake["tasks_max"] == protocol._tasks_limit()


@linux_only
class TestRefusals:
    def _single_failure(self, child: _Child, code: int, status: str) -> dict[str, Any]:
        assert code == protocol.EXIT_CODES[status], child.stderr
        assert child.decoder.finish() is None
        assert [f["frame"] for f in child.frames][-1] == protocol.FRAME_RESULT
        failure = child.frames[-1]
        assert failure["status"] == status
        assert set(failure) == {"frame", "status", "text"}
        assert failure["text"]
        return failure

    def _no_channel_failure(self, child: _Child, code: int) -> None:
        """No frame at all: the exit code and one line on stderr carry the refusal."""
        assert code == protocol.EXIT_CODES[protocol.STATUS_BAD_REQUEST], child.stderr
        assert child.frames == [] and child.result_at_end
        assert child.decoder.finish() is None
        assert child.stderr.endswith("\n") and child.stderr.count("\n") == 1
        assert "Traceback" not in child.stderr

    def test_an_unregistered_stdlib_function_is_never_called(self, spawn):
        child, code = _run(spawn, _request("os:getcwd"))
        failure = self._single_failure(child, code, protocol.STATUS_NOT_REGISTERED)
        assert len(child.frames) == 2
        assert "os:getcwd" in failure["text"]

    def test_an_undecorated_function_is_never_called(self, spawn, tmp_path):
        marker = tmp_path / "called.marker"
        child, code = _run(
            spawn, _request("unregistered_function", {"marker_path": str(marker)})
        )
        self._single_failure(child, code, protocol.STATUS_NOT_REGISTERED)
        assert not marker.exists()

    def test_the_marker_proves_a_call_when_the_function_does_run(self, tmp_path):
        from fairlib.modules.security import sandbox_selftest

        marker = tmp_path / "called.marker"
        sandbox_selftest.unregistered_function(str(marker))
        assert marker.exists()

    def test_a_missing_function_is_a_status(self, spawn):
        child, code = _run(spawn, _request("no_such_function"))
        self._single_failure(child, code, protocol.STATUS_NOT_REGISTERED)

    def test_a_name_that_is_not_a_function_is_a_status(self, spawn):
        child, code = _run(spawn, _request("os:sep"))
        self._single_failure(child, code, protocol.STATUS_NOT_REGISTERED)

    def test_a_module_that_does_not_exist(self, spawn):
        child, code = _run(spawn, _request("no_such_package_anywhere.module:run"))
        failure = self._single_failure(child, code, protocol.STATUS_NOT_IMPORTABLE)
        assert len(child.frames) == 2
        assert "ModuleNotFoundError" in failure["text"]

    def test_a_module_the_isolated_child_cannot_reach(self, spawn, tmp_path):
        (tmp_path / "only_in_cwd.py").write_text("def run():\n    return 1\n")
        child, code = _run(spawn, _request("only_in_cwd:run"))
        self._single_failure(child, code, protocol.STATUS_NOT_IMPORTABLE)

    @pytest.mark.parametrize(
        "mutate",
        [
            lambda r: r.update(extra_field=1),
            lambda r: r.pop("bounds"),
            lambda r: r.update(protocol=99),
            lambda r: r.update(entry_point="not an entry point"),
            lambda r: r.update(arguments=[1, 2]),
            lambda r: r["bounds"].update(memory_bytes="many"),
            lambda r: r.update(int_max_str_digits=5),
        ],
    )
    def test_a_malformed_request_is_one_error_frame(self, spawn, mutate):
        request = _request("echo", {"value": 1})
        mutate(request)
        child, code = _run(spawn, request)
        self._single_failure(child, code, protocol.STATUS_BAD_REQUEST)
        assert len(child.frames) == 1

    @pytest.mark.parametrize(
        "payload",
        [
            b"%08x" % (protocol.MAX_REQUEST_BYTES + 1),
            b"ffffffff",
            b"GARBAGE!",
            b"00000002[]",
            b"00000005{NaN}",
            b'0000000c{"a": "\xff\xfe\xfd"}',
        ],
    )
    def test_a_frame_the_decoder_refuses_has_no_reply_channel(self, spawn, payload):
        child, code = _run(spawn, payload)
        self._no_channel_failure(child, code)

    def test_a_request_pipe_closed_mid_frame_is_a_bad_request(self, spawn):
        child = spawn()
        child.send(b"00000040{")
        child.close_request_pipe()
        self._no_channel_failure(child, child.finish())

    @pytest.mark.parametrize("result_fd", [None, True, 0, 1, 2, -1, "3", 3.0, 1000])
    def test_a_result_descriptor_that_cannot_be_used_has_no_reply_channel(
        self, spawn, result_fd
    ):
        request = _request("echo", {"value": 1})
        if result_fd is None:
            del request["result_fd"]
        else:
            request["result_fd"] = result_fd
        child = spawn()
        child.send(request, own_result_fd=True)
        self._no_channel_failure(child, child.finish())

    def test_the_handed_over_descriptor_number_is_closed_in_the_child(self, spawn):
        child, code = _run(spawn, _request("report_environment"))
        assert code == 0, child.stderr
        seen = child.frames[1]["value"]
        inherited = str(child.result_fd)
        assert seen["cloexec_fds"].get(inherited, True) is True

    def test_bytes_after_the_request_frame_are_refused(self, spawn):
        child = spawn()
        encoded = encode_frame(
            _request("echo", {"value": 1}, result_fd=child.result_fd)
        )
        assert encoded is not None
        child.send(encoded + encoded)
        code = child.finish()
        self._single_failure(child, code, protocol.STATUS_BAD_REQUEST)


@linux_only
class TestTargetOutcomes:
    def test_an_exception_is_a_type_name_and_a_message_and_no_traceback(self, spawn):
        child, code = _run(spawn, _request("raise_error", {"message": "boom"}))
        assert code == 0, child.stderr
        assert child.frames[1] == {
            "frame": protocol.FRAME_RESULT,
            "status": protocol.STATUS_RAISED,
            "raised": {"type_name": "ConfigurationError", "text": "boom"},
        }
        wire = json.dumps(child.frames)
        for leak in ("Traceback", "sandbox_selftest.py", "line "):
            assert leak not in wire

    def test_the_message_is_cut_at_the_cap_the_request_names(self, spawn):
        child, _ = _run(
            spawn, _request("raise_error", {"message": "x" * 50_000}, text_chars=120)
        )
        text = child.frames[1]["raised"]["text"]
        assert len(text) == 120 and text.endswith("...")

    def test_wrong_keyword_arguments_are_a_raise_of_the_call(self, spawn):
        child, code = _run(spawn, _request("echo", {"no_such_parameter": 1}))
        assert code == 0
        assert child.frames[1]["raised"]["type_name"] == "TypeError"

    def test_a_target_that_exits_the_interpreter_is_reported_as_a_raise(self, spawn):
        child, code = _run(spawn, _request("exit_interpreter", {"code": 7}))
        assert code == 0
        assert child.frames[1]["raised"]["type_name"] == "SystemExit"

    @pytest.mark.parametrize("function", ["return_object", "return_nan"])
    def test_a_return_value_that_is_not_json(self, spawn, function):
        child, code = _run(spawn, _request(function))
        assert code == protocol.EXIT_CODES[protocol.STATUS_NOT_SERIALIZABLE]
        assert child.frames[1]["status"] == protocol.STATUS_NOT_SERIALIZABLE
        assert "value" not in child.frames[1]

    def test_an_allocation_past_the_memory_bound_is_the_memory_status(self, spawn):
        child, code = _run(
            spawn,
            _request(
                "allocate",
                {"megabytes": 1024},
                memory_bytes=1 << 28,
                wall_seconds=PATIENCE_SECONDS,
            ),
        )
        assert child.frames[1]["status"] == protocol.STATUS_MEMORY, child.stderr
        assert code == protocol.EXIT_CODES[protocol.STATUS_MEMORY]

    def test_a_memory_error_with_no_memory_bound_is_an_ordinary_raise(self, spawn):
        child, code = _run(spawn, _request("raise_memory_error"))
        assert code == 0
        assert child.frames[1]["raised"]["type_name"] == "MemoryError"

    def test_a_memory_error_from_the_import_is_the_memory_status(self, monkeypatch):
        def exhausted(name: str) -> None:
            raise MemoryError

        monkeypatch.setattr(protocol.importlib, "import_module", exhausted)
        bounded = protocol.resolve_entry_point("os", "getcwd", "os:getcwd", True, 0)
        unbounded = protocol.resolve_entry_point("os", "getcwd", "os:getcwd", False, 0)
        assert isinstance(bounded, protocol.Reply)
        assert bounded.status == protocol.STATUS_MEMORY
        assert isinstance(unbounded, protocol.Reply)
        assert unbounded.status == protocol.STATUS_NOT_IMPORTABLE

    def test_a_target_that_does_not_import_is_still_the_not_importable_status(self):
        reply = protocol.resolve_entry_point(
            "no_such_module_anywhere_here",
            "f",
            "no_such_module_anywhere_here:f",
            False,
            0,
        )
        assert isinstance(reply, protocol.Reply)
        assert reply.status == protocol.STATUS_NOT_IMPORTABLE
        assert "no_such_module_anywhere_here:f" in reply.text
        assert "ModuleNotFoundError" in reply.text

    def test_a_registered_function_resolves_and_an_unregistered_one_does_not(self):
        from fairlib.modules.security import sandbox_selftest

        found = protocol.resolve_entry_point(
            SELFTEST, "echo", f"{SELFTEST}:echo", False, 0
        )
        assert found is sandbox_selftest.echo
        refused = protocol.resolve_entry_point("os", "getcwd", "os:getcwd", False, 0)
        assert isinstance(refused, protocol.Reply)
        assert refused.status == protocol.STATUS_NOT_REGISTERED

    def test_a_flood_of_output_does_not_reach_the_result_pipe(self, spawn):
        child, code = _run(
            spawn, _request("flood", {"megabytes": 2, "stream": "stdout"})
        )
        assert code == 0 and len(child.frames) == 2
        assert child.frames[1]["value"] == 2 * 1024 * 1024
        assert len(child.stdout) == 2 * 1024 * 1024
        assert child.stderr == ""


class TestAFairlibThatDoesNotImportInTheChild:
    """The registry import fails on its own, before the target is tried.

    The importer is replaced in the pytest process for one call, so the
    pure helper reports the failure the way the child would.
    """

    def _break_fairlib(self, monkeypatch: pytest.MonkeyPatch, error: BaseException):
        real = builtins.__import__

        def broken(name: str, *args: Any, **kwargs: Any) -> Any:
            if name == "fairlib.core.sandbox":
                raise error
            return real(name, *args, **kwargs)

        monkeypatch.setattr(builtins, "__import__", broken)

    def test_the_status_is_internal_and_names_fairlib_not_the_target(self, monkeypatch):
        self._break_fairlib(monkeypatch, ImportError("a broken install"))
        reply = protocol.resolve_entry_point("os", "getcwd", "os:getcwd", False, 0)
        assert isinstance(reply, protocol.Reply)
        assert reply.status == protocol.STATUS_INTERNAL
        assert "fairlib" in reply.text
        assert "ImportError" in reply.text and "a broken install" in reply.text
        assert "os:getcwd" not in reply.text and "os" not in reply.text.split()
        assert not reply.text.startswith("The module of")

    def test_the_status_text_is_cut_at_the_cap(self, monkeypatch):
        self._break_fairlib(monkeypatch, ImportError("x" * 5000))
        reply = protocol.resolve_entry_point("os", "getcwd", "os:getcwd", False, 60)
        assert isinstance(reply, protocol.Reply)
        assert reply.status == protocol.STATUS_INTERNAL
        assert len(reply.text) == 60 and reply.text.endswith("...")

    def test_running_out_of_memory_on_it_is_the_memory_status_under_a_bound(
        self, monkeypatch
    ):
        self._break_fairlib(monkeypatch, MemoryError())
        bounded = protocol.resolve_entry_point("os", "getcwd", "os:getcwd", True, 0)
        assert isinstance(bounded, protocol.Reply)
        assert bounded.status == protocol.STATUS_MEMORY
        unbounded = protocol.resolve_entry_point("os", "getcwd", "os:getcwd", False, 0)
        assert isinstance(unbounded, protocol.Reply)
        assert unbounded.status == protocol.STATUS_INTERNAL
        assert "memory" in unbounded.text and "os:getcwd" not in unbounded.text


class _ResultChannel:
    """A pipe standing in for the result pipe of a worker driven in-process."""

    def __init__(self) -> None:
        self.read_fd, self.write_fd = os.pipe()
        self._open = {self.read_fd, self.write_fd}

    def close(self, fd: int) -> None:
        if fd in self._open:
            self._open.discard(fd)
            os.close(fd)

    def frames(self) -> list[dict[str, Any]]:
        """Close the write end and decode everything that was written."""
        self.close(self.write_fd)
        decoder = FrameDecoder()
        frames: list[dict[str, Any]] = []
        while True:
            chunk = os.read(self.read_fd, 65536)
            if not chunk:
                break
            frames.extend(decoder.feed(chunk))
        assert decoder.finish() is None
        return frames

    def destroy(self) -> None:
        for fd in list(self._open):
            self.close(fd)


@pytest.fixture
def channel() -> Iterator[_ResultChannel]:
    pipe = _ResultChannel()
    try:
        yield pipe
    finally:
        pipe.destroy()


def _memory_frame() -> bytes:
    frame = encode_frame(
        protocol.Reply(protocol.STATUS_MEMORY, protocol._MEMORY_TEXT).message()
    )
    assert frame is not None
    return frame


@linux_only
class TestTheWorkerObjectInProcess:
    """The worker's own failure replies, driven on a pipe with no child.

    Nothing here reads the pytest process's standard input or confines it:
    the one method that would set a limit is driven with the call that
    sets it refusing, before anything is applied.
    """

    def test_out_of_memory_sends_the_frame_encoded_while_memory_was_free(self, channel):
        worker = protocol._Worker()
        worker._result_fd = channel.write_fd
        worker._memory_frame = _memory_frame()
        code = worker._send_out_of_memory()
        assert code == protocol.EXIT_CODES[protocol.STATUS_MEMORY]
        assert channel.frames() == [
            {
                "frame": protocol.FRAME_RESULT,
                "status": protocol.STATUS_MEMORY,
                "text": protocol._MEMORY_TEXT,
            }
        ]

    def test_out_of_memory_before_the_frame_exists_is_the_internal_status(
        self, channel
    ):
        worker = protocol._Worker()
        worker._result_fd = channel.write_fd
        code = worker._send_out_of_memory()
        assert code == protocol.EXIT_CODES[protocol.STATUS_INTERNAL]
        (frame,) = channel.frames()
        assert frame["status"] == protocol.STATUS_INTERNAL
        assert "out of memory" in frame["text"]

    def test_out_of_memory_on_a_pipe_nobody_reads_is_the_internal_exit_code(
        self, channel
    ):
        channel.close(channel.read_fd)
        worker = protocol._Worker()
        worker._result_fd = channel.write_fd
        worker._memory_frame = _memory_frame()
        assert (
            worker._send_out_of_memory()
            == protocol.EXIT_CODES[protocol.STATUS_INTERNAL]
        )

    def test_a_defect_of_the_worker_itself_is_the_internal_status(self, channel):
        worker = protocol._Worker()
        worker._result_fd = channel.write_fd

        def defect() -> Any:
            raise RuntimeError("a defect of this file")

        worker._read_request = defect  # type: ignore[method-assign]
        code = worker.run()
        assert code == protocol.EXIT_CODES[protocol.STATUS_INTERNAL]
        (frame,) = channel.frames()
        assert frame == {
            "frame": protocol.FRAME_RESULT,
            "status": protocol.STATUS_INTERNAL,
            "text": "The child failed: RuntimeError.",
        }

    @pytest.mark.parametrize("armed", [False, True])
    def test_running_out_of_memory_anywhere_in_the_run_is_reported(
        self, channel, armed
    ):
        worker = protocol._Worker()
        worker._result_fd = channel.write_fd
        if armed:
            worker._memory_frame = _memory_frame()

        def exhausted() -> Any:
            raise MemoryError

        worker._read_request = exhausted  # type: ignore[method-assign]
        code = worker.run()
        (frame,) = channel.frames()
        if armed:
            assert code == protocol.EXIT_CODES[protocol.STATUS_MEMORY]
            assert frame["status"] == protocol.STATUS_MEMORY
        else:
            assert code == protocol.EXIT_CODES[protocol.STATUS_INTERNAL]
            assert frame["status"] == protocol.STATUS_INTERNAL

    def test_a_reply_that_does_not_encode_is_the_not_serializable_status(self, channel):
        worker = protocol._Worker()
        worker._result_fd = channel.write_fd
        code = worker._send(protocol.Reply(protocol.STATUS_OK, value=object()))
        assert code == protocol.EXIT_CODES[protocol.STATUS_NOT_SERIALIZABLE]
        (frame,) = channel.frames()
        assert frame["status"] == protocol.STATUS_NOT_SERIALIZABLE
        assert "value" not in frame

    def test_a_resource_limit_the_kernel_refuses_is_the_confinement_status(
        self, monkeypatch
    ):
        import resource

        before = resource.getrlimit(resource.RLIMIT_CORE)

        def refuse(which: int, limits: tuple[int, int]) -> None:
            raise ValueError("not permitted here")

        monkeypatch.setattr(resource, "setrlimit", refuse)
        reply = protocol._Worker()._apply_limits(1 << 30, 1 << 20)
        assert isinstance(reply, protocol.Reply)
        assert reply.status == protocol.STATUS_CONFINEMENT_FAILED
        assert "A resource limit could not be set" in reply.text
        assert "ValueError" in reply.text and "not permitted here" in reply.text
        assert resource.getrlimit(resource.RLIMIT_CORE) == before

    def test_a_cpu_bound_the_kernel_refuses_is_the_confinement_status(
        self, monkeypatch
    ):
        import resource

        handler = signal.getsignal(signal.SIGXCPU)
        monkeypatch.setattr(signal, "signal", lambda number, action: None)
        monkeypatch.setattr(signal, "pthread_sigmask", lambda how, mask: set())

        def refuse(which: int, limits: tuple[int, int]) -> None:
            raise OSError(errno.EPERM, "not permitted here")

        monkeypatch.setattr(resource, "setrlimit", refuse)
        worker = protocol._Worker()
        assert worker._limit_cpu(0.0) is None
        reply = worker._limit_cpu(2.0)
        assert isinstance(reply, protocol.Reply)
        assert reply.status == protocol.STATUS_CONFINEMENT_FAILED
        assert "The CPU bound could not be applied" in reply.text
        assert "PermissionError" in reply.text and "not permitted here" in reply.text
        assert signal.getsignal(signal.SIGXCPU) is handler


@linux_only
class TestWhatTheTargetSees:
    def test_the_confinement_is_visible_from_inside(self, spawn):
        child, code = _run(
            spawn,
            _request("report_environment", cpu_seconds=5.0, int_max_str_digits=1234),
        )
        assert code == 0, child.stderr
        seen = child.frames[1]["value"]
        assert seen["rlimits"]["core"] == [expected_core_limit()] * 2
        assert seen["dumpable"] == 0
        assert seen["int_max_str_digits"] == 1234
        assert seen["stdin_at_eof"] is True
        assert seen["isolated_flag"] is True
        for name in protocol.PINNED_THREAD_VARIABLES:
            assert seen["thread_variables"][name] == "1"
        # The interpreter itself adds LC_CTYPE when it coerces the C locale.
        assert set(seen["environ_keys"]) - {"LC_CTYPE"} == {
            "HOME",
            "TMPDIR",
            *protocol.PINNED_THREAD_VARIABLES,
        }
        assert seen["pid"] == seen["pgid"] == seen["sid"] == child.proc.pid

    def test_the_cpu_limit_counts_from_the_cpu_already_used(self, spawn):
        child, _ = _run(spawn, _request("report_environment", cpu_seconds=5.0))
        seen = child.frames[1]["value"]
        soft, hard = seen["rlimits"]["cpu"]
        assert hard == soft + 1
        # Some CPU was used before the limit was set, so its ceiling is at
        # least one whole second; the target read the clock later still.
        assert 5 + 1 <= soft <= math.ceil(seen["process_time"]) + 5

    def test_no_cpu_limit_is_set_when_none_is_asked_for(self, spawn):
        import resource

        child, _ = _run(spawn, _request("report_environment"))
        seen = child.frames[1]["value"]
        assert seen["rlimits"]["cpu"] == list(resource.getrlimit(resource.RLIMIT_CPU))
        assert seen["itimer_remaining"] == 0

    def test_the_target_holds_no_descriptor_of_the_parent_but_the_channels(self, spawn):
        child, _ = _run(spawn, _request("report_environment"))
        seen = child.frames[1]["value"]
        targets = {int(fd): target for fd, target in seen["open_fds"].items()}
        assert targets[0] == "/dev/null"
        assert targets[1].startswith("pipe:") and targets[2].startswith("pipe:")
        assert len({targets[1], targets[2]}) == 2
        private = {fd: t for fd, t in targets.items() if fd > 2}
        assert all(seen["cloexec_fds"][str(fd)] is True for fd in private)
        channels = without_the_interpreter_file(private)
        assert len(channels) == 2, targets
        assert all(t.startswith("pipe:") for t in channels.values())

    def test_a_grandchild_inherits_only_the_standard_three(self, spawn):
        child, code = _run(spawn, _request("grandchild_descriptors"))
        assert code == 0, child.stderr
        assert sorted(int(fd) for fd in child.frames[1]["value"]) == [0, 1, 2]

    def test_a_library_held_descriptor_is_close_on_exec_at_hand_off(
        self, spawn, tmp_path
    ):
        """A descriptor a library opened inheritable is close-on-exec when the entry point starts."""
        child = spawn(_shim("library_held", tmp_path))
        child.send(_request("report_environment"))
        assert child.finish() == 0, child.stderr
        seen = child.frames[1]["value"]
        private = [fd for fd in seen["open_fds"] if int(fd) > 2]
        assert any(seen["open_fds"][fd].startswith("file:") for fd in private), seen
        assert all(seen["cloexec_fds"][fd] is True for fd in private), seen

    def test_a_grandchild_started_without_closing_descriptors_inherits_only_three(
        self, spawn, tmp_path
    ):
        """A program the entry point starts with close_fds=False gets no library's descriptor."""
        child = spawn(_shim("library_held", tmp_path))
        child.send(_request("grandchild_descriptors", {"inherit": True}))
        assert child.finish() == 0, child.stderr
        assert child.frames[1]["status"] == protocol.STATUS_OK, child.stderr
        assert sorted(int(fd) for fd in child.frames[1]["value"]) == [0, 1, 2]


def _sealed(child: _Child) -> dict[str, Any]:
    """The report of a child that served report_environment, every private descriptor checked."""
    assert child.finish() == 0, child.stderr
    assert [f["frame"] for f in child.frames] == [
        protocol.FRAME_HANDSHAKE,
        protocol.FRAME_RESULT,
    ]
    seen = child.frames[1]["value"]
    private = [fd for fd in seen["open_fds"] if int(fd) > 2]
    assert any(seen["open_fds"][fd].startswith("file:") for fd in private), seen
    assert all(seen["cloexec_fds"][fd] is True for fd in private), seen
    return seen


@linux_only
class TestTheDescriptorSeal:
    """Every descriptor above 2 is close-on-exec before the kernel confinement.

    close_range marks them in one call; a kernel or a C library that refuses
    it leaves the walk of /proc/self/fd; a child that can do neither refuses
    the run before its handshake. The seal is the worker's own, so it holds
    with no launcher and whatever became of the confinement module.
    """

    def test_close_range_seals_without_the_walk(self, spawn, tmp_path):
        child = spawn(_shim("library_held,no_proc_walk", tmp_path))
        child.send(_request("report_environment"))
        _sealed(child)

    @pytest.mark.parametrize("refused", ["close_range_enosys", "close_range_eperm"])
    def test_a_refused_close_range_leaves_the_walk_to_seal(
        self, spawn, tmp_path, refused
    ):
        child = spawn(_shim(f"library_held,{refused}", tmp_path))
        child.send(_request("report_environment"))
        _sealed(child)
        assert "close_range_refused" in _shim_events(tmp_path)

    def test_a_c_library_out_of_reach_leaves_the_walk_to_seal(self, spawn, tmp_path):
        child = spawn(_shim("library_held,no_c_library", tmp_path))
        child.send(_request("report_environment"))
        _sealed(child)

    def test_a_machine_with_no_close_range_number_leaves_the_walk_to_seal(
        self, spawn, tmp_path
    ):
        """An unknown machine makes no call at all, since a number may mean another call there."""
        child = spawn(_shim("library_held,unknown_machine,spy_syscall", tmp_path))
        child.send(_request("report_environment"))
        _sealed(child)
        assert "syscall_made" not in _shim_events(tmp_path)

    def test_the_worker_with_no_launcher_seals_with_close_range(self, spawn, tmp_path):
        child = spawn(_shim("library_held,no_proc_walk", tmp_path, CORE_WORKER_PATH))
        child.send(_request("report_environment"))
        _sealed(child)

    def test_the_worker_with_no_launcher_takes_the_walk_when_close_range_is_refused(
        self, spawn, tmp_path
    ):
        child = spawn(
            _shim("library_held,close_range_enosys", tmp_path, CORE_WORKER_PATH)
        )
        child.send(_request("report_environment"))
        _sealed(child)
        assert "close_range_refused" in _shim_events(tmp_path)

    def test_a_confinement_module_that_did_not_load_leaves_a_bounded_run_sealed(
        self, spawn, tmp_path
    ):
        child = spawn(_shim("library_held,no_confinement,no_proc_walk", tmp_path))
        child.send(_request("report_environment"))
        _sealed(child)

    def test_a_confinement_module_that_did_not_load_refuses_an_isolated_run(
        self, spawn, tmp_path
    ):
        child = spawn(
            _shim("library_held,no_confinement,no_proc_walk", tmp_path),
            _key_free_settings(tmp_path),
        )
        child.send(_request("report_environment", required="isolated"))
        code = child.finish()
        assert code == protocol.EXIT_CODES[protocol.STATUS_ISOLATION_FAILED]
        assert [f["frame"] for f in child.frames] == [protocol.FRAME_RESULT]
        assert "The confinement module did not load here." in child.frames[0]["text"]

    @pytest.mark.parametrize(
        "unreached, reason",
        [
            ("no_c_library", "close_range failed"),
            ("close_range_enosys", os.strerror(errno.ENOSYS)),
            ("close_range_eperm", os.strerror(errno.EPERM)),
            ("unknown_machine", "no syscall table"),
        ],
    )
    @pytest.mark.parametrize("required", ["bounded", "isolated"])
    def test_a_child_that_cannot_seal_refuses_before_its_handshake(
        self, spawn, tmp_path, required, unreached, reason
    ):
        child = spawn(
            _shim(f"library_held,{unreached},no_proc_walk", tmp_path),
            _key_free_settings(tmp_path),
        )
        child.send(_request("report_environment", required=required))
        code = child.finish()
        assert code == protocol.EXIT_CODES[protocol.STATUS_SEAL_FAILED], child.stderr
        assert [f["frame"] for f in child.frames] == [protocol.FRAME_RESULT]
        frame = child.frames[0]
        assert frame["status"] == protocol.STATUS_SEAL_FAILED
        assert "close-on-exec" in frame["text"]
        assert reason in frame["text"]
        assert "close-on-exec" in child.stderr


@linux_only
class TestLiveness:
    def test_closing_the_request_pipe_kills_the_whole_group(self, spawn, tmp_path):
        pid_file = tmp_path / "pids.json"
        child = spawn()
        child.send(
            _request(
                "spawn_children",
                {
                    "count": 2,
                    "ignore_sigterm": True,
                    "hold_stdout": True,
                    "seconds": PATIENCE_SECONDS * 4,
                    "linger": True,
                    "pid_file": str(pid_file),
                },
            )
        )
        deadline = time.monotonic() + PATIENCE_SECONDS
        pids = None
        while pids is None and time.monotonic() < deadline:
            try:
                pids = json.loads(pid_file.read_text())
            except (OSError, ValueError):
                time.sleep(0.05)
        assert pids is not None, f"{pid_file} never held a list of pids"
        child.extra_pids.extend(pids)
        assert len(pids) == 2 and all(_pid_alive(pid) for pid in pids)

        closed = time.monotonic()
        child.close_request_pipe()
        assert child.proc.wait(PATIENCE_SECONDS) == -signal.SIGKILL
        while any(_pid_alive(pid) for pid in pids):
            assert time.monotonic() - closed < PATIENCE_SECONDS
            time.sleep(0.05)
        assert time.monotonic() - closed < PATIENCE_SECONDS
        assert [f["frame"] for f in child.frames] == []

    def test_the_alarm_backstop_ends_a_child_nobody_is_watching(self, spawn):
        child = spawn()
        child.send(
            _request(
                "sleep",
                {"seconds": PATIENCE_SECONDS * 4},
                wall_seconds=1.0,
                kill_grace_seconds=0.5,
            )
        )
        assert child.proc.wait(PATIENCE_SECONDS) == -signal.SIGALRM
        elapsed = time.monotonic() - child.started
        assert 1.5 <= elapsed < PATIENCE_SECONDS

    def test_a_cpu_overrun_dies_by_the_kernel_signal(self, spawn):
        child = spawn()
        child.send(_request("spin", {"seconds": PATIENCE_SECONDS * 4}, cpu_seconds=1.0))
        assert child.proc.wait(PATIENCE_SECONDS) == -signal.SIGXCPU

    def test_a_setsid_grandchild_reports_its_pid_and_ends_itself(self, spawn):
        child, code = _run(spawn, _request("setsid_escapee", {"seconds": 3.0}))
        assert code == 0, child.stderr
        pid = child.frames[1]["value"]
        child.extra_pids.append(pid)
        assert os.getsid(pid) == pid != child.proc.pid
        deadline = time.monotonic() + PATIENCE_SECONDS
        while _pid_alive(pid):
            assert time.monotonic() < deadline
            time.sleep(0.05)

    def test_a_normal_reply_does_not_wait_for_a_lingering_pipe_holder(self, spawn):
        child = spawn()
        child.send(
            _request(
                "spawn_children",
                {
                    "count": 1,
                    "ignore_sigterm": True,
                    "hold_stdout": True,
                    "seconds": PATIENCE_SECONDS * 4,
                    "linger": False,
                    "pid_file": "",
                },
            )
        )
        child.read_frames(2)
        assert child.proc.wait(PATIENCE_SECONDS) == 0
        (pid,) = child.frames[1]["value"]
        child.extra_pids.append(pid)
        assert _pid_alive(pid)
        # The grandchild still holds the output pipes, yet the result pipe is
        # at its end: only the worker ever held it.
        child.read_frames(sys.maxsize)
        assert child.result_at_end
        assert child.decoder.finish() is None and len(child.frames) == 2


_SHIM_SOURCE = """
import json, os, subprocess, sys
worker, request = sys.argv[1], json.loads(sys.argv[2])
result_read, result_write = os.pipe()
child = subprocess.Popen(
    [sys.executable, "-I", worker],
    stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    pass_fds=(result_write,),
)
os.close(result_write)
request["result_fd"] = result_write
payload = json.dumps(request).encode("ascii")
child.stdin.write(b"%08x" % len(payload) + payload)
child.stdin.flush()
with os.fdopen(result_read, "rb") as results:
    size = int(results.read(8), 16)
    handshake = json.loads(results.read(size))
child.stdin.close()
code = child.wait(60)
sys.stdout.write(json.dumps({"leader": handshake["group_leader"], "code": code}))
"""


@linux_only
class TestAChildThatLeadsNoGroup:
    def test_the_watchdog_ends_only_itself_and_never_its_starters_group(self):
        """The shim shares its process group with the worker and must outlive it."""
        request = json.dumps(_request("sleep", {"seconds": PATIENCE_SECONDS * 4}))
        shim = subprocess.Popen(
            [
                sys.executable,
                "-I",
                "-c",
                _SHIM_SOURCE,
                str(WORKER_PATH),
                request,
            ],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            start_new_session=True,
        )
        try:
            out, err = shim.communicate(timeout=PATIENCE_SECONDS * 2)
        finally:
            try:
                os.killpg(shim.pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                pass
            shim.wait(PATIENCE_SECONDS)
        assert shim.returncode == 0, err
        assert json.loads(out) == {"leader": False, "code": -signal.SIGKILL}


@linux_only
class TestTheRequiredLevelInTheChild:
    def test_a_bounded_request_is_attested_bounded(self, spawn):
        child, code = _run(spawn, _request("echo", {"value": 1}, required="bounded"))
        assert code == 0, child.stderr
        assert child.frames[0]["isolation"] == protocol.ISOLATION_BOUNDED

    def test_an_isolated_child_still_never_calls_an_unregistered_function(
        self, spawn, tmp_path
    ):
        if not _SUPPORT.verified:
            pytest.skip(f"this host cannot run the isolated level: {_SUPPORT.reason}")
        marker = tmp_path / "called.marker"
        child = spawn(extra_env=_key_free_settings(tmp_path))
        child.send(
            _request(
                "unregistered_function",
                {"marker_path": str(marker)},
                required="isolated",
            )
        )
        code = child.finish()
        assert code == protocol.EXIT_CODES[protocol.STATUS_NOT_REGISTERED], child.stderr
        assert child.frames[0]["isolation"] == protocol.ISOLATION_ISOLATED
        assert child.frames[1]["status"] == protocol.STATUS_NOT_REGISTERED
        assert not marker.exists()


_SUPPORT = confinement.probe_support()

isolation_supported = pytest.mark.skipif(
    not _SUPPORT.verified,
    reason=f"this host cannot run the isolated level: {_SUPPORT.reason}",
)


def _key_free_settings(home: Path) -> dict[str, str]:
    """Write the settings an isolated child reads, holding no key; return its env.

    The file sits in a directory of its own, as the runner keeps it, so the
    files a run leaves at the top of its working directory stay its own.
    """
    directory = home / ".fairlib"
    directory.mkdir(exist_ok=True)
    path = directory / "child_settings.yml"
    path.write_text(
        json.dumps({"api_keys": {}, "models": {}, "default_model": ""}),
        encoding="ascii",
    )
    return {"FAIR_LLM_SETTINGS": str(path)}


# Runs as the child process in place of the script the runner starts: it
# loads that script by path, does what its mode names, then serves the request
# with the script's own main. A launcher holds its private load of the worker
# as _worker, and that load, not the fairlib package's, is what a child reads,
# so the wire's names are replaced there. Nothing here runs in the pytest
# process.
_WORKER_SHIM_SOURCE = """
import ctypes, errno, importlib.util, json, os, sys, threading
worker_path, mode, log_path = sys.argv[1], sys.argv[2], sys.argv[3]
modes = set(mode.split(","))
if "fresh_bytecode" in modes:
    # A cache of this child's own, so what it writes reaches no other process.
    sys.pycache_prefix = os.path.join(os.path.dirname(log_path), "bytecode")
spec = importlib.util.spec_from_file_location("bounded_worker_under_test", worker_path)
worker = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = worker
spec.loader.exec_module(worker)
wire = getattr(worker, "_worker", worker)
events = []

def record(name):
    events.append(name)
    with open(log_path, "w", encoding="ascii") as handle:
        json.dump(events, handle)

def spied(name, function):
    def wrapper(*args, **kwargs):
        record(name)
        return function(*args, **kwargs)
    return wrapper

if "spy" in modes:
    real_start = threading.Thread.start
    threading.Thread.start = spied("thread_start", real_start)
    real_load = getattr(worker, "_load_confinement", None)
    if real_load is not None:
        def load():
            if any(name.split(".")[0] == "fairlib" for name in sys.modules):
                record("fairlib_imported_before_confinement")
            record("confinement_load")
            module = real_load()
            if not isinstance(module, str):
                for name in ("set_no_new_privs", "apply_landlock", "apply_seccomp"):
                    setattr(module, name, spied(name, getattr(module, name)))
            return module
        worker._load_confinement = load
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
    # What libffi before 3.5.2 does when Python 3.14 imports ctypes: the
    # interpreter file held open, inheritable.
    held = os.open(sys.executable, os.O_RDONLY)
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
    wire._CLOSE_RANGE_SYSCALLS = {}
if "spy_syscall" in modes:
    def spying_call(name, *arguments, call=wire._libc_call):
        if name == "syscall":
            record("syscall_made")
        return call(name, *arguments)
    wire._libc_call = spying_call
if "no_confinement" in modes:
    worker._load_confinement = lambda: "The confinement module did not load here."
if "no_proc_walk" in modes:
    wire._PROC_FDS = "/proc/self/no-such-listing"
record("serve")
os._exit(worker.main())
"""


def _shim(mode: str, home: Path, script: Path = WORKER_PATH) -> list[str]:
    return [
        sys.executable,
        "-I",
        "-c",
        _WORKER_SHIM_SOURCE,
        str(script),
        mode,
        str(home / "shim_events.json"),
    ]


def _shim_events(home: Path) -> list[str]:
    path = home / "shim_events.json"
    return json.loads(path.read_text(encoding="ascii")) if path.exists() else []


@linux_only
@isolation_supported
class TestTheIsolatedChild:
    """The launcher confines the child when the request requires the isolated level.

    Each child here is a worker process of its own; the pytest process is
    never confined.
    """

    def test_confinement_is_applied_before_the_watchdog_thread_starts(
        self, spawn, tmp_path
    ):
        child = spawn(_shim("spy", tmp_path), _key_free_settings(tmp_path))
        child.send(_request("echo", {"value": 7}, required="isolated"))
        code = child.finish()
        events = _shim_events(tmp_path)
        confined = ["set_no_new_privs", "apply_landlock", "apply_seccomp"]
        assert [e for e in events if e in confined] == confined, events
        assert "thread_start" in events, events
        first_thread = events.index("thread_start")
        assert all(events.index(step) < first_thread for step in confined), events
        assert "fairlib_imported_before_confinement" not in events
        assert code == 0, child.stderr
        assert child.frames[0]["isolation"] == protocol.ISOLATION_ISOLATED
        assert child.frames[1]["value"] == 7

    def test_the_confinement_module_loads_before_any_limit_is_set(
        self, spawn, tmp_path
    ):
        child = spawn(_shim("spy,spy_limits", tmp_path), _key_free_settings(tmp_path))
        child.send(_request("echo", {"value": 7}, required="isolated"))
        assert child.finish() == 0, child.stderr
        events = _shim_events(tmp_path)
        assert events.index("confinement_load") < events.index("setrlimit"), events

    def test_a_file_bound_truncates_no_bytecode_file_of_the_confinement_module(
        self, spawn, tmp_path
    ):
        """A short bytecode file would break every later import of the module.

        The load is held to before the limits, since a write past a file size
        limit is cut short and the import system takes the short file for whole.
        """
        child = spawn(_shim("fresh_bytecode", tmp_path), _key_free_settings(tmp_path))
        child.send(_request("echo", {"value": 7}, required="isolated", file_bytes=16))
        assert child.finish() == 0, child.stderr
        written = list((tmp_path / "bytecode").rglob("confinement.*.pyc"))
        assert len(written) == 1
        assert written[0].stat().st_size > 16

    def test_a_file_bound_truncates_no_bytecode_file_of_a_module_the_run_imports(
        self, spawn, tmp_path
    ):
        """A child under a small file bound writes no bytecode a later run would trip on."""
        child = spawn(_shim("fresh_bytecode", tmp_path))
        child.send(_request("echo", {"value": 3}, file_bytes=16))
        assert child.finish() == 0, child.stderr
        cache = tmp_path / "bytecode"
        assert [p for p in cache.rglob("*.pyc") if p.stat().st_size <= 16] == []
        assert list(cache.rglob("sandbox_selftest.*.pyc")) == []

    def test_a_run_after_one_under_a_file_bound_imports_what_that_run_imported(
        self, spawn, tmp_path
    ):
        first = spawn(_shim("fresh_bytecode", tmp_path))
        first.send(_request("echo", {"value": 3}, file_bytes=16))
        assert first.finish() == 0, first.stderr
        second = spawn(_shim("fresh_bytecode", tmp_path))
        second.send(_request("echo", {"value": 4}))
        assert second.finish() == 0, second.stderr
        assert second.frames[1]["value"] == 4

    def test_a_python_thread_started_before_confinement_is_refused(
        self, spawn, tmp_path
    ):
        child = spawn(_shim("python_thread", tmp_path), _key_free_settings(tmp_path))
        child.send(_request("echo", {"value": 1}, required="isolated"))
        code = child.finish()
        assert code == protocol.EXIT_CODES[protocol.STATUS_ISOLATION_FAILED]
        assert [f["frame"] for f in child.frames] == [protocol.FRAME_RESULT]
        assert child.frames[0]["status"] == protocol.STATUS_ISOLATION_FAILED
        assert "thread" in child.frames[0]["text"]
        assert "thread" in child.stderr

    def test_a_native_thread_started_before_confinement_is_refused(
        self, spawn, tmp_path
    ):
        child = spawn(_shim("native_thread", tmp_path), _key_free_settings(tmp_path))
        child.send(_request("echo", {"value": 1}, required="isolated"))
        code = child.finish()
        assert code == protocol.EXIT_CODES[protocol.STATUS_ISOLATION_FAILED], (
            child.stderr
        )
        assert child.frames[0]["status"] == protocol.STATUS_ISOLATION_FAILED
        assert "thread" in child.frames[0]["text"]

    def test_an_isolated_request_completes_and_is_attested_isolated(
        self, spawn, tmp_path
    ):
        child = spawn(extra_env=_key_free_settings(tmp_path))
        child.send(_request("echo", {"value": {"a": [1, 2]}}, required="isolated"))
        code = child.finish()
        assert code == 0, child.stderr
        assert child.frames[0]["isolation"] == protocol.ISOLATION_ISOLATED
        assert child.frames[1] == {
            "frame": protocol.FRAME_RESULT,
            "status": protocol.STATUS_OK,
            "value": {"a": [1, 2]},
        }

    def test_the_isolated_child_sees_its_descriptors_without_proc(
        self, spawn, tmp_path
    ):
        child = spawn(extra_env=_key_free_settings(tmp_path))
        child.send(_request("report_environment", required="isolated"))
        code = child.finish()
        assert code == 0, child.stderr
        seen = child.frames[1]["value"]
        targets = {int(fd): target for fd, target in seen["open_fds"].items()}
        assert targets[0] == "/dev/null"
        assert targets[1].startswith("pipe:") and targets[2].startswith("pipe:")
        private = {fd: t for fd, t in targets.items() if fd > 2}
        assert all(seen["cloexec_fds"][str(fd)] is True for fd in private)
        assert len(without_the_interpreter_file(private)) == 2, targets
        # The isolated child cannot read its own /proc entry.
        assert seen["proc_readable"] is False

    def test_the_watchdog_still_kills_the_group_under_the_signal_scope(
        self, spawn, tmp_path
    ):
        child = spawn(extra_env=_key_free_settings(tmp_path))
        child.send(
            _request("sleep", {"seconds": PATIENCE_SECONDS * 4}, required="isolated")
        )
        child.read_frames(1)
        assert child.frames[0]["isolation"] == protocol.ISOLATION_ISOLATED
        started = time.monotonic()
        child.close_request_pipe()
        code = child.proc.wait(PATIENCE_SECONDS)
        assert code == -signal.SIGKILL
        assert time.monotonic() - started < PATIENCE_SECONDS

    def test_a_grandchild_of_the_isolated_child_inherits_only_the_standard_three(
        self, spawn, tmp_path
    ):
        child = spawn(extra_env=_key_free_settings(tmp_path))
        child.send(_request("grandchild_descriptors", required="isolated"))
        code = child.finish()
        assert code == 0, child.stderr
        assert child.frames[1]["status"] == protocol.STATUS_OK, child.stderr
        assert sorted(int(fd) for fd in child.frames[1]["value"]) == [0, 1, 2]


@linux_only
class TestTheIsolationRefusalsInProcess:
    """Refusals that return before anything is applied, so the pytest
    process is never touched."""

    def test_a_child_that_leads_no_group_is_refused(self):
        worker = launcher._Launcher()
        worker._owns_group = False
        request = protocol.parse_request(
            _request("echo", {"value": 1}, required="isolated")
        )
        assert isinstance(request, protocol.WorkerRequest)
        failure = worker._isolate(request)
        assert failure is not None and "process group" in failure

    def test_the_confinement_module_loads_by_path_under_a_private_name(self):
        module = launcher._load_confinement()
        try:
            assert not isinstance(module, str)
            assert module.__name__ == launcher._CONFINEMENT_MODULE
            assert module.__file__ == str(Path(confinement.__file__).resolve())
            assert module is not confinement
        finally:
            sys.modules.pop(launcher._CONFINEMENT_MODULE, None)

    def test_the_worker_loads_by_path_under_a_private_name(self):
        assert launcher._worker.__name__ == launcher._WORKER_MODULE
        assert launcher._worker.__file__ == str(CORE_WORKER_PATH)
        assert launcher._worker is not protocol
        assert sys.modules[launcher._WORKER_MODULE] is launcher._worker
        assert issubclass(launcher._Launcher, launcher._worker._Worker)

    def test_the_worker_alone_refuses_the_isolated_level(self):
        request = protocol.parse_request(
            _request("echo", {"value": 1}, required="isolated")
        )
        assert isinstance(request, protocol.WorkerRequest)
        worker = protocol._Worker()
        worker._owns_group = True
        failure = worker._isolate(request)
        assert failure is not None and "confines nothing" in failure

    def test_the_worker_run_directly_refuses_an_isolated_run_at_its_status(
        self, spawn, tmp_path
    ):
        child = spawn(
            [sys.executable, "-I", str(CORE_WORKER_PATH)],
            _key_free_settings(tmp_path),
        )
        child.send(_request("echo", {"value": 1}, required="isolated"))
        code = child.finish()
        assert code == protocol.EXIT_CODES[protocol.STATUS_ISOLATION_FAILED]
        assert [f["frame"] for f in child.frames] == [protocol.FRAME_RESULT]
        assert "confines nothing" in child.frames[0]["text"]

    def test_a_c_call_off_linux_answers_enosys_without_a_call(self, monkeypatch):
        monkeypatch.setattr(sys, "platform", "darwin")
        assert protocol._libc_call("prctl", 3, 0, 0, 0, 0) == (-1, errno.ENOSYS)

    def test_a_c_call_with_no_such_function_answers_enosys(self):
        assert protocol._libc_call("no_such_c_function") == (-1, errno.ENOSYS)

    def test_a_c_call_with_no_ctypes_answers_enosys(self, monkeypatch):
        monkeypatch.setitem(sys.modules, "ctypes", None)
        assert protocol._libc_call("prctl", 3, 0, 0, 0, 0) == (-1, errno.ENOSYS)

    def test_a_c_call_reads_this_process_state_and_changes_nothing(self):
        get_no_new_privs = 39
        assert protocol._libc_call("prctl", get_no_new_privs, 0, 0, 0, 0) == (0, 0)

    def test_a_c_call_that_fails_returns_its_errno(self):
        assert protocol._libc_call("prctl", 0x7FFF_FFFF, 0, 0, 0, 0) == (
            -1,
            errno.EINVAL,
        )

    def test_a_machine_with_no_number_makes_no_call_and_says_why(self, monkeypatch):
        def no_call(*arguments: Any) -> Any:
            raise AssertionError("a call was made")

        monkeypatch.setattr(protocol, "_libc_call", no_call)
        monkeypatch.setattr(protocol, "_CLOSE_RANGE_SYSCALLS", {})
        assert "no syscall table" in (protocol._close_range_from_three() or "")

    def test_a_c_library_out_of_reach_attests_no_dumpable_flag(self, monkeypatch):
        monkeypatch.setattr(protocol, "_libc_call", lambda *a: (-1, errno.ENOSYS))
        assert protocol._Worker()._clear_dumpable() is None

    def test_the_worker_holds_no_load_by_path_and_never_names_the_launcher(self):
        source = CORE_WORKER_PATH.read_text(encoding="utf-8")
        for word in ("spec_from_file_location", "sandbox_launcher", "confinement.py"):
            assert word not in source
        assert not hasattr(protocol, "_confinement_path")
        assert not hasattr(protocol, "_CONFINEMENT_FILE")

    def test_a_thread_left_running_holds_no_finished_child_open(self, spawn):
        """The launcher's own guard ends the process, whatever thread still runs."""
        script = (
            "import runpy, threading, time\n"
            f"threading.Thread(target=time.sleep, args=({PATIENCE_SECONDS * 4},)).start()\n"
            f"runpy.run_path({str(WORKER_PATH)!r}, run_name='__main__')\n"
        )
        child = spawn([sys.executable, "-I", "-c", script])
        child.send(_request("echo", {"value": 7}))
        started = time.monotonic()
        assert child.finish() == 0, child.stderr
        assert time.monotonic() - started < PATIENCE_SECONDS
        assert child.frames[1]["value"] == 7

    def test_the_launcher_leaves_through_os_exit(self):
        """A thread the entry point left running holds no finished run open at shutdown."""
        guard = next(
            node
            for node in ast.parse(WORKER_PATH.read_text(encoding="utf-8")).body
            if isinstance(node, ast.If)
        )
        assert ast.unparse(guard.test) == "__name__ == '__main__'"
        assert [ast.unparse(node) for node in guard.body] == ["os._exit(main())"]

    def test_the_guard_names_the_threads_it_counts(self):
        # The pytest process runs helper threads, so the guard refuses it.
        stop = threading.Event()
        helper = threading.Thread(target=stop.wait, daemon=True)
        helper.start()
        try:
            failure = protocol.single_threaded()
        finally:
            stop.set()
            helper.join(PATIENCE_SECONDS)
        assert failure is not None and "thread" in failure


@linux_only
class TestTheBoundedChildKeepsItsOrder:
    def test_a_bounded_request_applies_no_kernel_confinement(self, spawn, tmp_path):
        child = spawn(_shim("spy", tmp_path))
        child.send(_request("echo", {"value": 3}, required="bounded"))
        code = child.finish()
        assert code == 0, child.stderr
        assert child.frames[0]["isolation"] == protocol.ISOLATION_BOUNDED
        events = _shim_events(tmp_path)
        assert events == ["serve", "thread_start"], events

    def test_the_runtime_directory_is_dropped_from_the_environment(
        self, spawn, tmp_path
    ):
        child = spawn(extra_env={"XDG_RUNTIME_DIR": str(tmp_path)})
        child.send(_request("report_environment"))
        code = child.finish()
        assert code == 0, child.stderr
        assert "XDG_RUNTIME_DIR" not in child.frames[1]["value"]["environ_keys"]


@linux_only
class TestTheDescriptorScan:
    """The selftest names descriptors from fstat, so it needs no /proc."""

    def test_a_pipe_is_named_the_way_proc_names_it(self):
        read_fd, write_fd = os.pipe()
        try:
            targets, close_on_exec = sandbox_selftest._open_descriptors()
            assert targets[str(read_fd)] == os.readlink(f"/proc/self/fd/{read_fd}")
            assert targets[str(write_fd)] == os.readlink(f"/proc/self/fd/{write_fd}")
            assert close_on_exec[str(read_fd)] is True
        finally:
            os.close(read_fd)
            os.close(write_fd)

    def test_the_null_device_is_named_by_its_path(self):
        fd = os.open(os.devnull, os.O_RDONLY)
        try:
            targets, _ = sandbox_selftest._open_descriptors()
            assert targets[str(fd)] == "/dev/null"
        finally:
            os.close(fd)

    def test_a_closed_descriptor_is_not_listed(self):
        read_fd, write_fd = os.pipe()
        os.close(read_fd)
        os.close(write_fd)
        targets, _ = sandbox_selftest._open_descriptors()
        assert str(read_fd) not in targets and str(write_fd) not in targets

    def test_the_selftest_source_reads_no_proc_descriptor_table(self):
        source = Path(sandbox_selftest.__file__).read_text(encoding="utf-8")
        assert "/proc/self/fd" not in source


class TestTheTaskLimitReadBack:
    """The worker reads its task limit from the cgroup v2 file it runs under."""

    def _hierarchy(
        self, tmp_path: Path, own: str, pids_max: Optional[str]
    ) -> tuple[str, str]:
        cgroup = tmp_path / "cgroup"
        cgroup.write_text(own, encoding="ascii")
        root = tmp_path / "fs"
        leaf = root / "user.slice" / "run-x.scope"
        leaf.mkdir(parents=True)
        if pids_max is not None:
            (leaf / "pids.max").write_text(pids_max, encoding="ascii")
        return str(cgroup), str(root)

    def test_a_number_is_the_limit(self, tmp_path: Path) -> None:
        own, root = self._hierarchy(tmp_path, "0::/user.slice/run-x.scope\n", "7\n")
        assert protocol._tasks_limit(own, root) == 7

    @pytest.mark.parametrize(
        ("own", "pids_max"),
        [
            ("0::/user.slice/run-x.scope\n", "max\n"),
            ("0::/user.slice/run-x.scope\n", None),
            ("0::/user.slice/run-x.scope\n", "seven\n"),
            ("0::/user.slice/run-x.scope\n", "-1\n"),
            ("4:pids:/user.slice/run-x.scope\n", "7\n"),
            ("0::/user.slice/../../run-x.scope\n", "7\n"),
            ("", "7\n"),
        ],
    )
    def test_anything_else_is_no_limit(
        self, tmp_path: Path, own: str, pids_max: Optional[str]
    ) -> None:
        cgroup, root = self._hierarchy(tmp_path, own, pids_max)
        assert protocol._tasks_limit(cgroup, root) is None

    def test_an_unreadable_cgroup_file_is_no_limit(self, tmp_path: Path) -> None:
        assert protocol._tasks_limit(str(tmp_path / "absent"), str(tmp_path)) is None


def _parsed(function: str, **fields: Any) -> Any:
    parsed = protocol.parse_request(_request(function, **fields))
    assert isinstance(parsed, protocol.WorkerRequest), parsed
    return parsed


class TestFailuresBeforeTheHandshake:
    """Only a step of the confinement itself says the isolated level is out of reach."""

    @pytest.mark.parametrize("memory_bytes", [0, 1 << 25])
    def test_a_watchdog_that_cannot_start_is_a_failed_child_not_a_refusal(
        self, monkeypatch, memory_bytes
    ):
        def refuse(self: threading.Thread) -> None:
            raise RuntimeError("can't start new thread")

        monkeypatch.setattr(threading.Thread, "start", refuse)
        request = _parsed("echo", memory_bytes=memory_bytes, wall_seconds=5.0)
        reply = protocol._Worker()._arm_liveness(request, 0)
        assert isinstance(reply, protocol.Reply)
        assert reply.status == protocol.STATUS_CONFINEMENT_FAILED

    def test_running_out_of_memory_while_loading_confinement_is_not_a_refusal(
        self, monkeypatch
    ):
        import importlib.machinery

        def exhausted(self: Any, module: Any) -> None:
            raise MemoryError

        monkeypatch.setattr(
            importlib.machinery.SourceFileLoader, "exec_module", exhausted
        )
        with pytest.raises(MemoryError):
            launcher._load_confinement()
        assert launcher._CONFINEMENT_MODULE not in sys.modules

    def test_a_confinement_module_that_fails_to_load_says_why_and_leaves_no_entry(
        self, monkeypatch
    ):
        import importlib.machinery

        def broken(self: Any, module: Any) -> None:
            raise ValueError("broken here")

        monkeypatch.setattr(importlib.machinery.SourceFileLoader, "exec_module", broken)
        text = launcher._load_confinement()
        assert isinstance(text, str)
        assert "did not load: ValueError: broken here" in text
        assert launcher._CONFINEMENT_MODULE not in sys.modules


def _raising_target(error: BaseException, name: str = "left.txt") -> Any:
    def target(**arguments: Any) -> None:
        with open(name, "w", encoding="ascii") as handle:
            handle.write("left behind")
        raise error

    return target


class TestTheArtifactsOfARaisedRun:
    def _worker(self, tmp_path: Path) -> Any:
        worker = protocol._Worker()
        worker._work_dir = str(tmp_path)
        return worker

    def test_files_over_the_ceiling_keep_the_raise_and_drop_the_files(
        self, tmp_path, monkeypatch
    ):
        monkeypatch.setattr(protocol, "ARTIFACT_BYTES_CEILING", 4)
        (tmp_path / "big.bin").write_bytes(b"x" * 64)
        reply = self._worker(tmp_path)._with_artifacts(
            protocol.Reply(
                protocol.STATUS_RAISED,
                "the real error",
                type_name="ValueError",
                kind="capability_denied",
                denied=("path", "/srv/secret"),
            )
        )
        assert reply.status == protocol.STATUS_RAISED
        assert reply.text.startswith("the real error")
        assert "not returned" in reply.text
        assert reply.type_name == "ValueError"
        assert reply.kind == "capability_denied"
        assert reply.denied == ("path", "/srv/secret")
        assert not reply.artifacts

    def test_files_over_the_ceiling_still_refuse_a_value(self, tmp_path, monkeypatch):
        monkeypatch.setattr(protocol, "ARTIFACT_BYTES_CEILING", 4)
        (tmp_path / "big.bin").write_bytes(b"x" * 64)
        reply = self._worker(tmp_path)._with_artifacts(
            protocol.Reply(protocol.STATUS_OK, value=1)
        )
        assert reply.status == protocol.STATUS_NOT_SERIALIZABLE

    def test_a_skipped_file_is_named_on_standard_error(self, tmp_path, capfd):
        os.mkfifo(tmp_path / "plot.png")
        reply = self._worker(tmp_path)._with_artifacts(
            protocol.Reply(protocol.STATUS_OK, value=1)
        )
        assert reply.status == protocol.STATUS_OK
        assert "plot.png" in capfd.readouterr().err

    def test_nothing_is_collected_when_the_request_asks_for_none(
        self, tmp_path, monkeypatch
    ):
        monkeypatch.chdir(tmp_path)
        monkeypatch.setattr(
            protocol,
            "resolve_entry_point",
            lambda *args: lambda **arguments: open("x.txt", "w").close(),
        )
        worker = self._worker(tmp_path)
        reply = worker._serve(_parsed("echo", collect_artifacts=False))
        assert reply.status == protocol.STATUS_OK
        assert not reply.artifacts

    def test_an_unbounded_memory_error_is_described_like_any_raise(
        self, tmp_path, monkeypatch
    ):
        monkeypatch.chdir(tmp_path)
        monkeypatch.setattr(
            protocol,
            "resolve_entry_point",
            lambda *args: _raising_target(MemoryError("no room")),
        )
        reply = self._worker(tmp_path)._serve(_parsed("echo"))
        assert reply.status == protocol.STATUS_RAISED
        assert reply.type_name == "MemoryError"
        assert reply.text == "no room"
        assert reply.artifacts and "left.txt" in reply.artifacts


@linux_only
class TestTheCollectFlagOnTheWire:
    def test_a_request_that_asks_for_no_files_gets_none(self, spawn):
        child, code = _run(
            spawn, _request("write_file", {"size": 10}, collect_artifacts=False)
        )
        assert code == 0, child.stderr
        assert child.frames[1]["status"] == protocol.STATUS_OK
        assert "artifacts" not in child.frames[1]

    def test_a_request_that_asks_for_files_gets_them(self, spawn):
        child, code = _run(spawn, _request("write_file", {"size": 10}))
        assert code == 0, child.stderr
        assert sorted(child.frames[1]["artifacts"]) == ["written_0.bin"]


class TestABrokenInstallWhileDescribingARaise:
    """A failed fairlib import reports no kind; an interrupt is never swallowed."""

    def _import_raising(
        self, monkeypatch: pytest.MonkeyPatch, error: BaseException
    ) -> None:
        real_import = builtins.__import__

        def importing(name: str, *args: Any, **kwargs: Any) -> Any:
            if name == "fairlib.core.errors":
                raise error
            return real_import(name, *args, **kwargs)

        monkeypatch.setattr(builtins, "__import__", importing)

    def test_an_import_error_reports_no_kind_and_no_denial(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        self._import_raising(monkeypatch, ImportError("broken"))
        assert protocol.describe_tool_failure(ValueError("x")) == ""
        assert protocol.describe_denial(ValueError("x"), 100) is None

    @pytest.mark.parametrize("error", [KeyboardInterrupt(), SystemExit(3)])
    def test_an_interrupt_or_exit_passes_through(
        self, monkeypatch: pytest.MonkeyPatch, error: BaseException
    ) -> None:
        self._import_raising(monkeypatch, error)
        with pytest.raises(type(error)):
            protocol.describe_tool_failure(ValueError("x"))
        with pytest.raises(type(error)):
            protocol.describe_denial(ValueError("x"), 100)


class TestTheLevelIsBoundForTheEntryPoint:
    @pytest.mark.parametrize("required", ["bounded", "isolated"])
    def test_the_entry_point_reads_the_level_and_this_process_does_not(
        self, tmp_path, monkeypatch, required
    ):
        from fairlib.core.security_context import current_isolation

        def read_level(**arguments: Any) -> object:
            level = current_isolation()
            return None if level is None else level.value

        monkeypatch.chdir(tmp_path)
        monkeypatch.setattr(protocol, "resolve_entry_point", lambda *args: read_level)
        worker = protocol._Worker()
        reply = worker._serve(
            _parsed("echo", required=required, collect_artifacts=False)
        )
        assert reply.status == protocol.STATUS_OK
        assert reply.value == required
        assert current_isolation() is None

    @pytest.mark.parametrize(
        ("error", "memory_bytes", "status"),
        [
            (RuntimeError("broken"), 0, protocol.STATUS_INTERNAL),
            (MemoryError(), 0, protocol.STATUS_INTERNAL),
            (MemoryError(), 1 << 30, protocol.STATUS_MEMORY),
        ],
    )
    def test_a_binding_that_fails_is_reported_and_the_entry_point_never_runs(
        self, tmp_path, monkeypatch, error, memory_bytes, status
    ):
        from fairlib.core import security_context

        called: list[bool] = []

        def refuse(level: object) -> None:
            raise error

        monkeypatch.chdir(tmp_path)
        monkeypatch.setattr(security_context, "_bind_isolation", refuse)
        monkeypatch.setattr(
            protocol,
            "resolve_entry_point",
            lambda *args: lambda **arguments: called.append(True),
        )
        worker = protocol._Worker()
        monkeypatch.setattr(worker, "_limit_cpu", lambda seconds: None)
        reply = worker._serve(
            _parsed("echo", memory_bytes=memory_bytes, collect_artifacts=False)
        )
        assert reply.status == status
        assert called == []


@linux_only
@isolation_supported
class TestTheIsolatedChildsWorkRoot:
    """The child confines itself to the work directory the request names, and only
    when that is the directory it runs in."""

    def test_a_work_dir_that_is_not_the_working_directory_is_refused(
        self, spawn, tmp_path
    ):
        other = tmp_path / "other"
        other.mkdir()
        child = spawn(extra_env=_key_free_settings(tmp_path))
        child.send(
            _request(
                "echo",
                {"value": 1},
                required="isolated",
                work_dir=os.path.realpath(other),
            )
        )
        code = child.finish()
        assert code == protocol.EXIT_CODES[protocol.STATUS_ISOLATION_FAILED]
        assert child.frames[0]["status"] == protocol.STATUS_ISOLATION_FAILED
        assert "working directory" in child.frames[0]["text"]

    def test_a_work_dir_named_through_a_link_is_refused(self, spawn, tmp_path):
        link = tmp_path.parent / f"{tmp_path.name}-link"
        link.symlink_to(tmp_path)
        try:
            child = spawn(extra_env=_key_free_settings(tmp_path))
            child.send(
                _request("echo", {"value": 1}, required="isolated", work_dir=str(link))
            )
            code = child.finish()
        finally:
            link.unlink()
        assert code == protocol.EXIT_CODES[protocol.STATUS_ISOLATION_FAILED]
        assert "link" in child.frames[0]["text"]

    def test_the_directory_it_runs_in_confines_and_completes(self, spawn, tmp_path):
        child = spawn(extra_env=_key_free_settings(tmp_path))
        child.send(_request("echo", {"value": 3}, required="isolated"))
        code = child.finish()
        assert code == 0, child.stderr
        assert child.frames[1]["value"] == 3


def _refused_loader_shim() -> list[str]:
    """The worker run as a child whose loader grant reads as refused."""
    source = refused_loader_shim_source(
        str(WORKER_PATH), "which is refused in this test"
    )
    return [sys.executable, "-I", "-c", source]


@linux_only
class TestTheLibraryRefusalInTheHandshake:
    def test_a_bounded_child_attests_no_reason(self, spawn):
        child, code = _run(spawn, _request("echo", {"value": 1}))
        assert code == 0, child.stderr
        assert child.frames[0][protocol.FIELD_LIBRARY_REFUSAL] is None

    @isolation_supported
    def test_an_isolated_child_whose_loader_is_granted_attests_none(
        self, spawn, tmp_path
    ):
        child = spawn(extra_env=_key_free_settings(tmp_path))
        child.send(_request("echo", {"value": 2}, required="isolated"))
        code = child.finish()
        assert code == 0, child.stderr
        assert child.frames[0][protocol.FIELD_LIBRARY_REFUSAL] is None
        assert child.frames[1]["value"] == 2

    @isolation_supported
    def test_a_refused_loader_grant_is_attested_and_a_run_still_completes(
        self, spawn, tmp_path
    ):
        child = spawn(_refused_loader_shim(), _key_free_settings(tmp_path))
        child.send(_request("echo", {"value": 4}, required="isolated"))
        code = child.finish()
        assert code == 0, child.stderr
        reason = child.frames[0][protocol.FIELD_LIBRARY_REFUSAL]
        assert isinstance(reason, str)
        assert "which is refused in this test" in reason
        assert child.frames[1] == {
            "frame": protocol.FRAME_RESULT,
            "status": protocol.STATUS_OK,
            "value": 4,
        }

    @isolation_supported
    def test_a_refused_loader_grant_comes_before_an_import_failure(
        self, spawn, tmp_path
    ):
        child = spawn(_refused_loader_shim(), _key_free_settings(tmp_path))
        child.send(_request("no_such_package_anywhere.module:run", required="isolated"))
        code = child.finish()
        assert code == protocol.EXIT_CODES[protocol.STATUS_NOT_IMPORTABLE]
        handshake, result = child.frames
        assert (
            "which is refused in this test" in handshake[protocol.FIELD_LIBRARY_REFUSAL]
        )
        assert result["status"] == protocol.STATUS_NOT_IMPORTABLE


def _no_memory(*args: Any, **kwargs: Any) -> Any:
    raise OSError(errno.ENOMEM, "Cannot allocate memory")


class TestMemoryExhaustionWhileCollectingArtifacts:
    """A collection that ran out of memory under the memory bound is the memory bound."""

    def _collect(self, tmp_path: Path, memory_bound: bool) -> Any:
        worker = protocol._Worker()
        worker._work_dir = str(tmp_path)
        return worker._with_artifacts(
            protocol.Reply(protocol.STATUS_OK, value=1), memory_bound=memory_bound
        )

    def test_enomem_at_the_directory_under_a_memory_bound_is_the_memory_status(
        self, tmp_path, monkeypatch
    ):
        (tmp_path / "left.txt").write_text("left")
        with monkeypatch.context() as patch:
            patch.setattr(protocol.os, "open", _no_memory)
            reply = self._collect(tmp_path, memory_bound=True)
        assert reply.status == protocol.STATUS_MEMORY
        with monkeypatch.context() as patch:
            patch.setattr(protocol.os, "listdir", _no_memory)
            reply = self._collect(tmp_path, memory_bound=True)
        assert reply.status == protocol.STATUS_MEMORY

    def test_other_failures_while_collecting_stay_not_serializable(
        self, tmp_path, monkeypatch
    ):
        def denied(*args: Any, **kwargs: Any) -> Any:
            raise OSError(errno.EACCES, "Permission denied")

        with monkeypatch.context() as patch:
            patch.setattr(protocol.os, "open", denied)
            reply = self._collect(tmp_path, memory_bound=True)
        assert reply.status == protocol.STATUS_NOT_SERIALIZABLE
        with monkeypatch.context() as patch:
            patch.setattr(protocol.os, "open", _no_memory)
            reply = self._collect(tmp_path, memory_bound=False)
        assert reply.status == protocol.STATUS_NOT_SERIALIZABLE

    def test_a_file_that_runs_out_of_memory_ends_collection_as_memory(
        self, tmp_path, monkeypatch, capfd
    ):
        (tmp_path / "a.txt").write_text("first")
        (tmp_path / "b.txt").write_text("second")
        real_read = os.read

        def read(fd: int, size: int) -> bytes:
            if os.path.basename(os.readlink(f"/proc/self/fd/{fd}")) == "a.txt":
                raise OSError(errno.ENOMEM, "Cannot allocate memory")
            return real_read(fd, size)

        with monkeypatch.context() as patch:
            patch.setattr(protocol.os, "read", read)
            reply = self._collect(tmp_path, memory_bound=True)
        assert reply.status == protocol.STATUS_MEMORY
        assert not reply.artifacts
        assert "file not returned: a.txt: ENOMEM" in capfd.readouterr().err

    def test_an_exhausted_collection_says_so_by_name(self, tmp_path, monkeypatch):
        import typing

        with monkeypatch.context() as patch:
            patch.setattr(protocol.os, "open", _no_memory)
            collected = protocol.collect_artifacts(str(tmp_path), memory_bound=True)
        assert collected == protocol.CollectedArtifacts.ran_out_of_memory()
        assert collected.refusal is None
        hints = typing.get_type_hints(protocol.collect_artifacts)
        assert hints["return"] is protocol.CollectedArtifacts


def test_a_collection_holds_exactly_one_of_its_three_outcomes():
    """No collection carries files beside a refusal or beside running out of memory."""
    found = protocol.CollectedArtifacts.found({"a.txt": "YQ=="})
    refused = protocol.CollectedArtifacts.refused("too large")
    exhausted = protocol.CollectedArtifacts.ran_out_of_memory()
    outcomes = [
        (c.files, c.refusal, c.out_of_memory) for c in (found, refused, exhausted)
    ]
    assert outcomes == [
        ({"a.txt": "YQ=="}, None, False),
        ({}, "too large", False),
        ({}, None, True),
    ]
    assert protocol.CollectedArtifacts.found({}).files == {}


def test_the_liveness_watch_kills_its_group_by_the_group_id(monkeypatch):
    """The group signal names the worker's own group id, never pid 0."""
    read_end, write_end = os.pipe()
    os.close(write_end)
    sent: list[tuple[str, int, int]] = []
    monkeypatch.setattr(
        protocol.os, "killpg", lambda pgid, signum: sent.append(("group", pgid, signum))
    )
    monkeypatch.setattr(
        protocol.os, "kill", lambda pid, signum: sent.append(("process", pid, signum))
    )
    worker = protocol._Worker()
    worker._owns_group = True
    try:
        worker._watch(read_end)
    finally:
        os.close(read_end)
    assert sent[0] == ("group", os.getpgrp(), signal.SIGKILL)
    assert 0 not in [pgid for kind, pgid, _ in sent if kind == "group"]


def test_the_pids_file_is_written_whole(tmp_path, monkeypatch):
    """A pids write that fails part way leaves the earlier file whole and nothing else."""
    pid_file = tmp_path / "pids.json"
    pid_file.write_text("[7]", encoding="ascii")

    def torn(self, value, _one_shot=False):
        yield "[1, "
        raise OSError(errno.ENOSPC, "No space left on device")

    with monkeypatch.context() as patch:
        patch.setattr(json.JSONEncoder, "iterencode", torn)
        with pytest.raises(OSError):
            sandbox_selftest._write_pids(str(pid_file), [1, 2])
    assert pid_file.read_text(encoding="ascii") == "[7]"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["pids.json"]

    sandbox_selftest._write_pids(str(pid_file), [1, 2])
    assert json.loads(pid_file.read_text(encoding="ascii")) == [1, 2]
    assert sorted(p.name for p in tmp_path.iterdir()) == ["pids.json"]


@linux_only
class TestAnOverflowingBound:
    """A bound too large for the kernel call that applies it is refused naming that bound."""

    def test_an_overflow_at_setrlimit_is_a_typed_refusal_naming_the_bound(
        self, spawn, monkeypatch
    ):
        child, code = _run(spawn, _request("echo", {"value": 1}, cpu_seconds=1e20))
        assert code == protocol.EXIT_CODES[protocol.STATUS_CONFINEMENT_FAILED], (
            child.stderr
        )
        failure = child.frames[-1]
        assert failure["status"] == protocol.STATUS_CONFINEMENT_FAILED
        assert "cpu_seconds" in failure["text"]
        assert "OverflowError" not in failure["text"]

        import resource

        before = resource.getrlimit(resource.RLIMIT_AS)

        def overflow(which: int, limits: tuple[int, int]) -> None:
            if which != resource.RLIMIT_AS:
                return
            raise OverflowError("Python int too large to convert to C long")

        monkeypatch.setattr(resource, "setrlimit", overflow)
        reply = protocol._Worker()._apply_limits(1 << 30, 0)
        assert isinstance(reply, protocol.Reply)
        assert reply.status == protocol.STATUS_CONFINEMENT_FAILED
        assert "memory_bytes" in reply.text
        assert resource.getrlimit(resource.RLIMIT_AS) == before

    def test_an_overflow_at_setitimer_is_a_typed_refusal_naming_the_bound(self, spawn):
        child, code = _run(spawn, _request("echo", {"value": 1}, wall_seconds=1e10))
        assert code == protocol.EXIT_CODES[protocol.STATUS_CONFINEMENT_FAILED], (
            child.stderr
        )
        failure = child.frames[-1]
        assert failure["status"] == protocol.STATUS_CONFINEMENT_FAILED
        assert "wall_seconds" in failure["text"]
        assert "OverflowError" not in failure["text"]


_FRAME_FAILURE = "error return without exception set"
"""What Python 3.11 raises when it cannot map the memory for a new frame."""


@pytest.fixture
def record_at(tmp_path: Path) -> Iterator[Any]:
    """Build address-space records over a status file of a given peak; close them after."""
    held: list[Any] = []

    def build(peak_bytes: int, bound_bytes: int, contents: Optional[str] = None) -> Any:
        path = tmp_path / f"status{len(held)}"
        if contents is None:
            contents = (
                "Name:\tpython3\n"
                f"VmPeak:\t{peak_bytes // 1024:>8} kB\n"
                "VmSize:\t    1024 kB\n"
            )
        path.write_text(contents, encoding="ascii")
        record = protocol._AddressSpaceRecord()
        record.hold(bound_bytes, str(path))
        held.append(record)
        return record

    try:
        yield build
    finally:
        for record in held:
            if record._fd >= 0:
                os.close(record._fd)


class TestTheAddressSpaceRecord:
    """The kernel's record of the peak address space, read against the bound."""

    def test_a_peak_at_the_bound_has_reached_it(self, record_at):
        assert record_at(1 << 27, 1 << 27).reached() is True

    def test_a_peak_within_the_slack_has_reached_it_and_one_below_has_not(
        self, record_at
    ):
        bound = 1 << 30
        slack = protocol._PEAK_SLACK_BYTES
        assert record_at(bound - slack, bound).reached() is True
        assert record_at(bound - slack - 1024, bound).reached() is False

    def test_a_record_never_held_has_not_reached_it(self):
        assert protocol._AddressSpaceRecord().reached() is False

    @pytest.mark.parametrize(
        "contents",
        [
            "Name:\tpython3\nVmSize:\t  147456 kB\n",
            "VmPeak:\t    lots kB\n",
            "VmPeak:\t  147456 MB\n",
            "VmPeak:\n",
            "",
        ],
    )
    def test_a_record_without_a_readable_peak_has_not_reached_it(
        self, record_at, contents
    ):
        assert record_at(0, 1 << 27, contents).reached() is False

    def test_a_record_that_cannot_be_opened_has_not_reached_it(self, tmp_path):
        record = protocol._AddressSpaceRecord()
        record.hold(1 << 27, str(tmp_path / "absent"))
        assert record.reached() is False

    def test_running_out_of_memory_while_reading_it_has_reached_the_bound(
        self, record_at, monkeypatch
    ):
        record = record_at(0, 1 << 40)

        def exhausted(*args: Any) -> bytes:
            raise MemoryError

        monkeypatch.setattr(protocol.os, "pread", exhausted)
        assert record.reached() is True

    @linux_only
    def test_it_reads_this_process_s_own_peak(self):
        far = protocol._AddressSpaceRecord()
        near = protocol._AddressSpaceRecord()
        far.hold(1 << 62)
        near.hold(1)
        try:
            assert far.reached() is False
            assert near.reached() is True
        finally:
            os.close(far._fd)
            os.close(near._fd)


class TestASystemErrorAtTheMemoryBound:
    """A call the interpreter failed without an exception, at the bound, is the bound.

    Python 3.11 reports a frame it cannot map under the address-space bound
    as a SystemError that names no exception. It is the memory status only
    when the record shows the address space reached the bound; anywhere
    below it, or with no memory bound, it is reported as what it is.
    """

    def _serve(
        self, monkeypatch: pytest.MonkeyPatch, error: BaseException, memory_bytes: int
    ) -> Any:
        monkeypatch.setattr(
            protocol, "resolve_entry_point", lambda *args: _raising_target(error)
        )
        worker = protocol._Worker()
        monkeypatch.setattr(worker, "_limit_cpu", lambda seconds: None)
        return worker._serve(
            _parsed("echo", memory_bytes=memory_bytes, collect_artifacts=False)
        )

    def test_raised_by_the_entry_point_at_the_bound_it_is_the_memory_status(
        self, tmp_path, monkeypatch, record_at
    ):
        monkeypatch.chdir(tmp_path)
        monkeypatch.setattr(protocol, "_ADDRESS_SPACE", record_at(1 << 27, 1 << 27))
        reply = self._serve(monkeypatch, SystemError(_FRAME_FAILURE), 1 << 27)
        assert reply.status == protocol.STATUS_MEMORY
        assert reply.text == protocol._MEMORY_TEXT

    def test_below_the_bound_it_is_the_raise_it_is(
        self, tmp_path, monkeypatch, record_at
    ):
        monkeypatch.chdir(tmp_path)
        monkeypatch.setattr(protocol, "_ADDRESS_SPACE", record_at(1 << 20, 1 << 30))
        reply = self._serve(monkeypatch, SystemError(_FRAME_FAILURE), 1 << 30)
        assert reply.status == protocol.STATUS_RAISED
        assert reply.type_name == "SystemError"
        assert reply.text == _FRAME_FAILURE

    def test_without_a_record_it_is_the_raise_it_is(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        monkeypatch.setattr(protocol, "_ADDRESS_SPACE", protocol._AddressSpaceRecord())
        reply = self._serve(monkeypatch, SystemError(_FRAME_FAILURE), 1 << 27)
        assert reply.status == protocol.STATUS_RAISED
        assert reply.type_name == "SystemError"

    def test_without_a_memory_bound_it_is_the_raise_it_is(
        self, tmp_path, monkeypatch, record_at
    ):
        monkeypatch.chdir(tmp_path)
        monkeypatch.setattr(protocol, "_ADDRESS_SPACE", record_at(1 << 27, 1 << 27))
        reply = self._serve(monkeypatch, SystemError(_FRAME_FAILURE), 0)
        assert reply.status == protocol.STATUS_RAISED
        assert reply.type_name == "SystemError"

    def test_a_subclass_or_another_type_at_the_bound_is_the_raise_it_is(
        self, tmp_path, monkeypatch, record_at
    ):
        class _Posing(SystemError):
            pass

        monkeypatch.chdir(tmp_path)
        monkeypatch.setattr(protocol, "_ADDRESS_SPACE", record_at(1 << 27, 1 << 27))
        posing = self._serve(monkeypatch, _Posing(_FRAME_FAILURE), 1 << 27)
        assert posing.status == protocol.STATUS_RAISED
        assert posing.type_name == "_Posing"
        other = self._serve(monkeypatch, ValueError(_FRAME_FAILURE), 1 << 27)
        assert other.status == protocol.STATUS_RAISED
        assert other.type_name == "ValueError"

    def test_raised_while_importing_the_entry_point_it_is_the_memory_status(
        self, monkeypatch, record_at
    ):
        def failed(name: str) -> None:
            raise SystemError(_FRAME_FAILURE)

        monkeypatch.setattr(protocol.importlib, "import_module", failed)
        monkeypatch.setattr(protocol, "_ADDRESS_SPACE", record_at(1 << 27, 1 << 27))
        bounded = protocol.resolve_entry_point("os", "getcwd", "os:getcwd", True, 0)
        assert isinstance(bounded, protocol.Reply)
        assert bounded.status == protocol.STATUS_MEMORY
        unbounded = protocol.resolve_entry_point("os", "getcwd", "os:getcwd", False, 0)
        assert isinstance(unbounded, protocol.Reply)
        assert unbounded.status == protocol.STATUS_NOT_IMPORTABLE
        assert "SystemError" in unbounded.text

    def test_raised_while_importing_fairlib_it_is_the_memory_status(
        self, monkeypatch, record_at
    ):
        real = builtins.__import__

        def broken(name: str, *args: Any, **kwargs: Any) -> Any:
            if name == "fairlib.core.sandbox":
                raise SystemError(_FRAME_FAILURE)
            return real(name, *args, **kwargs)

        monkeypatch.setattr(protocol, "_ADDRESS_SPACE", record_at(1 << 27, 1 << 27))
        monkeypatch.setattr(builtins, "__import__", broken)
        bounded = protocol.resolve_entry_point("os", "getcwd", "os:getcwd", True, 0)
        unbounded = protocol.resolve_entry_point("os", "getcwd", "os:getcwd", False, 0)
        monkeypatch.setattr(builtins, "__import__", real)
        assert isinstance(bounded, protocol.Reply)
        assert bounded.status == protocol.STATUS_MEMORY
        assert isinstance(unbounded, protocol.Reply)
        assert unbounded.status == protocol.STATUS_INTERNAL

    def test_raised_while_binding_the_level_it_is_the_memory_status(
        self, tmp_path, monkeypatch, record_at
    ):
        from fairlib.core import security_context

        called: list[bool] = []

        def refuse(level: object) -> None:
            raise SystemError(_FRAME_FAILURE)

        monkeypatch.chdir(tmp_path)
        monkeypatch.setattr(protocol, "_ADDRESS_SPACE", record_at(1 << 27, 1 << 27))
        monkeypatch.setattr(security_context, "_bind_isolation", refuse)
        monkeypatch.setattr(
            protocol,
            "resolve_entry_point",
            lambda *args: lambda **arguments: called.append(True),
        )
        worker = protocol._Worker()
        monkeypatch.setattr(worker, "_limit_cpu", lambda seconds: None)
        reply = worker._serve(
            _parsed("echo", memory_bytes=1 << 27, collect_artifacts=False)
        )
        assert reply.status == protocol.STATUS_MEMORY
        assert called == []

    @pytest.mark.parametrize("reached", [False, True])
    def test_raised_anywhere_else_in_the_run_it_follows_the_record(
        self, channel, monkeypatch, record_at, reached
    ):
        peak = 1 << 27 if reached else 1 << 20
        monkeypatch.setattr(protocol, "_ADDRESS_SPACE", record_at(peak, 1 << 27))
        worker = protocol._Worker()
        worker._result_fd = channel.write_fd
        worker._memory_frame = _memory_frame()

        def failed() -> Any:
            raise SystemError(_FRAME_FAILURE)

        worker._read_request = failed  # type: ignore[method-assign]
        code = worker.run()
        (frame,) = channel.frames()
        if reached:
            assert code == protocol.EXIT_CODES[protocol.STATUS_MEMORY]
            assert frame["status"] == protocol.STATUS_MEMORY
        else:
            assert code == protocol.EXIT_CODES[protocol.STATUS_INTERNAL]
            assert frame["text"] == "The child failed: SystemError."

    def test_raised_anywhere_else_with_no_memory_bound_it_is_the_internal_status(
        self, channel, monkeypatch, record_at
    ):
        monkeypatch.setattr(protocol, "_ADDRESS_SPACE", record_at(1 << 27, 1 << 27))
        worker = protocol._Worker()
        worker._result_fd = channel.write_fd

        def failed() -> Any:
            raise SystemError(_FRAME_FAILURE)

        worker._read_request = failed  # type: ignore[method-assign]
        assert worker.run() == protocol.EXIT_CODES[protocol.STATUS_INTERNAL]
        (frame,) = channel.frames()
        assert frame["status"] == protocol.STATUS_INTERNAL


@linux_only
class TestTheChildThatHoldsTheRecord:
    """A bounded child under a memory bound holds its status record; an isolated one holds none."""

    def test_a_memory_bounded_child_holds_one_more_private_descriptor(self, spawn):
        child, code = _run(
            spawn,
            _request(
                "report_environment",
                memory_bytes=1 << 31,
                wall_seconds=PATIENCE_SECONDS,
            ),
        )
        assert code == 0, child.stderr
        seen = child.frames[1]["value"]
        targets = {int(fd): target for fd, target in seen["open_fds"].items()}
        private = without_the_interpreter_file(
            {fd: t for fd, t in targets.items() if fd > 2}
        )
        assert len(private) == 3, targets
        assert sorted(t.split(":")[0] for t in private.values()) == [
            "file",
            "pipe",
            "pipe",
        ]
        assert all(seen["cloexec_fds"][str(fd)] is True for fd in private)

    @isolation_supported
    def test_an_isolated_child_under_a_memory_bound_holds_none(self, spawn, tmp_path):
        child = spawn(extra_env=_key_free_settings(tmp_path))
        child.send(
            _request(
                "report_environment",
                required="isolated",
                memory_bytes=1 << 31,
                wall_seconds=PATIENCE_SECONDS,
            )
        )
        assert child.finish() == 0, child.stderr
        seen = child.frames[1]["value"]
        targets = {int(fd): target for fd, target in seen["open_fds"].items()}
        private = {fd: t for fd, t in targets.items() if fd > 2}
        assert len(without_the_interpreter_file(private)) == 2, targets
        assert seen["proc_readable"] is False
