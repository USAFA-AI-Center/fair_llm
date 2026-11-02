# <NOT_REVIEWED>
"""Tests of the parent side of a bounded run.

Every case goes through the real child and the shipped diagnostic entry
points unless it needs a child that misbehaves, in which case a small fake
worker script is written under the test's own directory and its path is
injected. Every process a test starts leads its own group, and every group
is force-killed when the test ends; nothing here limits, signals or confines
the pytest process. Work directories are made under the test's directory, so
one left behind fails the test that left it.
"""

from __future__ import annotations

import dataclasses
import errno
import importlib
import json
import logging
import os
import selectors
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import tracemalloc
from pathlib import Path
from typing import Any, Optional

import pytest

import fairlib.core.config as config_mod
from fairlib.core import bounded_io
from fairlib.core import sandbox_worker as protocol
from fairlib.core.bounded_io import OutputPump, ReplyPump, RequestPump
from fairlib.core.errors import (
    ConfigurationError,
    ResourceBoundExceededError,
    SandboxUnavailableError,
    SandboxWorkerError,
)
from fairlib.core.sandbox import (
    BOUNDED_TOOL_ENTRY_POINT,
    Bound,
    BoundedResult,
    ComputeBounds,
    IsolationLevel,
    RaisedInChild,
)
from fairlib.modules.security import (
    bounded_runner,
    confinement,
    local_workspace,
    sandbox_selftest,
)
from fairlib.modules.security import sandbox_launcher as launcher
from fairlib.modules.security.bounded_runner import BoundedRunner
from tests.modules.conftest import (
    OUTLIVES_THE_TEST,
    PATIENCE_SECONDS,
    _force_kill,
    _pid_alive,
    _stat_fields,
    _wait_gone,
    _wait_group_gone,
    host_loader,
    linux_only,
    supported_host_only,
    task_scope_only,
)
from tests.tool_context import call_context

# Every test here may start a child, so every work directory goes under the
# test's own directory and one left behind fails the test that left it.
pytestmark = pytest.mark.usefixtures("work_root")

SELFTEST = "fairlib.modules.security.sandbox_selftest"

# The class itself, for the tests that replace subprocess.Popen with a spy.
_REAL_POPEN = subprocess.Popen


def _entry(name: str) -> str:
    return f"{SELFTEST}:{name}"


def _read_pids(pid_file: Path, timeout: float = PATIENCE_SECONDS) -> list[int]:
    """The pids a diagnostic entry point wrote, once the file holds whole JSON."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            pids = json.loads(pid_file.read_text())
        except (OSError, ValueError):
            time.sleep(0.05)
            continue
        return [int(pid) for pid in pids]
    raise AssertionError(f"{pid_file} never held a list of pids")


def _run(
    name: str,
    arguments: Optional[dict[str, Any]] = None,
    bounds: Optional[ComputeBounds] = None,
    **options: Any,
) -> BoundedResult:
    return BoundedRunner().run(
        _entry(name),
        {} if arguments is None else arguments,
        ComputeBounds() if bounds is None else bounds,
        **options,
    )


_FAKE_PRELUDE = """
import json, os, signal, sys, time

def read_request():
    head = b""
    while len(head) < 8:
        head += os.read(0, 8 - len(head))
    size = int(head, 16)
    body = b""
    while len(body) < size:
        body += os.read(0, size - len(body))
    return json.loads(body)

def frame(message):
    payload = json.dumps(message).encode("ascii")
    return b"%08x" % len(payload) + payload

def handshake(**changes):
    message = {
        "frame": "handshake", "protocol": PROTOCOL, "isolation": "bounded",
        "pid": os.getpid(), "group_leader": True, "address_space_bytes": None,
        "core_bytes": 0, "dumpable": 0, "threads_pinned": [],
        "wall_backstop_seconds": 0.0, "int_max_str_digits": 4300,
    }
    message.update(changes)
    return frame(message)

def result(status="ok", **fields):
    message = {"frame": "result", "status": status}
    message.update(fields)
    return frame(message)

def send(fd, data):
    view = memoryview(data)
    while view:
        view = view[os.write(fd, view):]
"""

_READ_REQUEST = "fd = read_request()['result_fd']\n"


def _fake_worker(tmp_path: Path, body: str, read_request: bool = True) -> BoundedRunner:
    """A runner whose child is a script that speaks the protocol as body says."""
    script = tmp_path / "fake_worker.py"
    source = (
        f"PROTOCOL = {protocol.PROTOCOL_VERSION}\n"
        + _FAKE_PRELUDE
        + (_READ_REQUEST if read_request else "")
        + body
    )
    script.write_text(source, encoding="ascii")
    return BoundedRunner(worker_path=str(script))


def _run_fake(
    tmp_path: Path,
    body: str,
    bounds: Optional[ComputeBounds] = None,
    arguments: Optional[dict[str, Any]] = None,
    read_request: bool = True,
) -> BoundedResult:
    runner = _fake_worker(tmp_path, body, read_request)
    return runner.run(
        _entry("echo"),
        {"value": 1} if arguments is None else arguments,
        ComputeBounds(wall_seconds=PATIENCE_SECONDS) if bounds is None else bounds,
    )


@linux_only
class TestRoundTrip:
    @pytest.mark.parametrize(
        "value",
        [None, 0, "text", 2.5, True, [], {"a": [1, 2.5, "x", True, None, {"b": []}]}],
    )
    def test_a_value_comes_back_unchanged(self, spawned, value):
        result = _run("echo", {"value": value})
        assert type(result) is BoundedResult
        assert result.value == value and type(result.value) is type(value)
        assert result.completed and result.raised is None
        assert result.isolation is IsolationLevel.BOUNDED
        assert result.exit_status == 0
        assert result.truncated == frozenset()
        assert 0 < result.duration_seconds < PATIENCE_SECONDS
        assert len(spawned) == 1
        assert _wait_group_gone(spawned[0].pid) == []

    def test_what_the_entry_point_raises_is_the_raised_field(self):
        result = _run("raise_error", {"message": "boom"})
        assert result.raised == RaisedInChild("ConfigurationError", "boom")
        assert result.value is None and not result.completed
        assert result.exit_status == 0

    def test_an_interpreter_exit_inside_the_entry_point_is_a_raise(self):
        result = _run("exit_interpreter", {"code": 3})
        assert result.raised is not None
        assert result.raised.type_name == "SystemExit"

    def test_the_two_output_streams_are_captured_apart(self):
        result = _run("write_both", {"out_text": "to out", "err_text": "to err"})
        assert result.stdout == "to out"
        assert result.stderr == "to err"
        assert result.value is None and result.completed

    def test_output_that_is_not_utf8_is_replaced_not_refused(self, tmp_path):
        body = "os.write(1, b'\\xff\\xfeok')\nsend(fd, handshake() + result(value=1))\n"
        result = _run_fake(tmp_path, body)
        assert result.stdout == "\ufffd\ufffdok"

    def test_a_request_larger_than_a_pipe_buffer_round_trips(self):
        text = "x" * (1 << 20)
        assert _run("echo", {"value": text}).value == text

    def test_a_reply_larger_than_a_pipe_buffer_round_trips(self):
        value = _run("large_value", {"megabytes": 4}).value
        assert type(value) is str and len(value) == 4 << 20

    def test_a_raised_text_is_cut_at_the_configured_characters(self, monkeypatch):
        monkeypatch.setattr(
            config_mod.settings.limits.observation, "max_result_chars", 10
        )
        result = _run("raise_error", {"message": "m" * 100})
        assert result.raised == RaisedInChild("Configu...", "mmmmmmm...")

    def test_runs_from_several_threads_at_once_keep_to_themselves(self):
        results: dict[int, Any] = {}

        def call(number: int) -> None:
            results[number] = _run("echo", {"value": number}).value

        threads = [threading.Thread(target=call, args=(n,)) for n in range(6)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(PATIENCE_SECONDS)
        assert results == {n: n for n in range(6)}

    def test_the_parents_integer_digit_limit_crosses(self):
        before = sys.get_int_max_str_digits()
        sys.set_int_max_str_digits(5000)
        try:
            report = _run("report_environment").value
        finally:
            sys.set_int_max_str_digits(before)
        assert isinstance(report, dict)
        assert report["int_max_str_digits"] == 5000


@linux_only
class TestWhatTheChildInherits:
    def test_the_environment_is_scratch_and_nothing_is_inherited(
        self, monkeypatch, work_root
    ):
        monkeypatch.setenv("FAIR_BOUNDED_MARKER", "inherited")
        monkeypatch.setenv("FAIR_LLM_SETTINGS", "/nonexistent/settings.yml")
        report = _run("report_environment").value
        assert isinstance(report, dict)
        keys = set(report["environ_keys"])
        assert {"HOME", "TMPDIR", "MPLCONFIGDIR"} <= keys
        # LC_CTYPE is the interpreter's own locale coercion; the thread
        # variables are the child's own pinning.
        allowed = {"HOME", "TMPDIR", "MPLCONFIGDIR", "LC_CTYPE"}
        allowed |= set(protocol.PINNED_THREAD_VARIABLES)
        assert keys <= allowed
        assert report["isolated_flag"] is True
        cwd = Path(report["cwd"])
        assert cwd.parent == work_root.path
        assert not cwd.exists()

    def test_the_child_holds_no_descriptor_of_the_parent(self):
        ours_read, ours_write = os.pipe()
        try:
            os.set_inheritable(ours_read, True)
            os.set_inheritable(ours_write, True)
            ours = {
                os.readlink(f"/proc/self/fd/{fd}") for fd in (ours_read, ours_write)
            }
            report = _run("report_environment").value
        finally:
            os.close(ours_read)
            os.close(ours_write)
        assert isinstance(report, dict)
        held = report["open_fds"]
        assert {"0", "1", "2"} <= set(held)
        assert ours.isdisjoint(held.values())
        assert held["0"] == "/dev/null"
        assert report["stdin_at_eof"] is True
        # Whatever else is open is the child's own private channel: it is
        # close-on-exec, so nothing the entry point starts holds it.
        private = set(held) - {"0", "1", "2"}
        assert all(report["cloexec_fds"][name] for name in private)

    def test_a_process_the_entry_point_starts_holds_only_the_standard_three(self):
        assert _run("grandchild_descriptors").value == [0, 1, 2]


@linux_only
class TestResourceBounds:
    def test_a_cpu_overrun_is_the_cpu_bound(self):
        started = time.monotonic()
        with pytest.raises(ResourceBoundExceededError) as caught:
            _run(
                "spin",
                {"seconds": OUTLIVES_THE_TEST},
                ComputeBounds(cpu_seconds=2.0, wall_seconds=PATIENCE_SECONDS),
            )
        assert caught.value.bound is Bound.CPU
        assert caught.value.limit == 2.0
        assert time.monotonic() - started < PATIENCE_SECONDS

    def test_a_memory_overrun_is_the_memory_bound(self):
        with pytest.raises(ResourceBoundExceededError) as caught:
            _run(
                "allocate",
                {"megabytes": 1024},
                ComputeBounds(memory_bytes=1 << 28, wall_seconds=PATIENCE_SECONDS),
            )
        assert caught.value.bound is Bound.MEMORY
        assert caught.value.limit == 1 << 28

    def test_a_wall_overrun_is_the_wall_bound(self, spawned):
        started = time.monotonic()
        with pytest.raises(ResourceBoundExceededError) as caught:
            _run(
                "sleep",
                {"seconds": OUTLIVES_THE_TEST},
                ComputeBounds(wall_seconds=1.0),
            )
        elapsed = time.monotonic() - started
        assert caught.value.bound is Bound.WALL
        assert caught.value.limit == 1.0
        assert 1.0 <= elapsed < PATIENCE_SECONDS
        assert _wait_group_gone(spawned[0].pid) == []

    def test_a_child_that_kills_itself_is_not_a_wall_overrun(self):
        with pytest.raises(SandboxWorkerError, match="SIGKILL"):
            _run(
                "kill_self",
                {"signal_number": int(signal.SIGKILL)},
                ComputeBounds(wall_seconds=PATIENCE_SECONDS),
            )

    def test_a_leader_ended_by_its_own_wall_backstop_is_the_wall_bound(
        self, compute, monkeypatch
    ):
        """With the parent's deadline gone, the child's own timer ends it past the wall."""
        compute(kill_grace_seconds=0.5)
        monkeypatch.setattr(bounded_runner._Run, "_deadline", lambda self: None)
        started = time.monotonic()
        with pytest.raises(ResourceBoundExceededError) as caught:
            _run(
                "sleep",
                {"seconds": OUTLIVES_THE_TEST},
                ComputeBounds(wall_seconds=1.0),
            )
        assert caught.value.bound is Bound.WALL
        assert time.monotonic() - started < PATIENCE_SECONDS / 2

    def test_a_sigalrm_before_the_wall_is_a_failed_child_not_the_wall_bound(self):
        started = time.monotonic()
        with pytest.raises(SandboxWorkerError, match="SIGALRM"):
            _run(
                "kill_self",
                {"signal_number": int(signal.SIGALRM)},
                ComputeBounds(wall_seconds=PATIENCE_SECONDS),
            )
        assert time.monotonic() - started < PATIENCE_SECONDS / 2

    def test_a_file_written_past_the_file_size_bound_is_the_file_size_bound(self):
        started = time.monotonic()
        with pytest.raises(ResourceBoundExceededError) as caught:
            _run(
                "write_file",
                {"size": 1 << 20},
                ComputeBounds(file_bytes=1 << 16, wall_seconds=PATIENCE_SECONDS),
            )
        assert caught.value.bound is Bound.FILE_SIZE
        assert caught.value.limit == 1 << 16
        assert "file_size bound of 65536 bytes" in str(caught.value)
        assert time.monotonic() - started < PATIENCE_SECONDS

    def test_a_file_within_the_file_size_bound_completes(self):
        result = _run(
            "write_file",
            {"size": 1 << 12},
            ComputeBounds(file_bytes=1 << 16, wall_seconds=PATIENCE_SECONDS),
        )
        assert result.completed and result.value == 1 << 12

    def test_the_file_size_bound_holds_each_file_not_the_total(self):
        result = _run(
            "write_file",
            {"size": 1 << 12, "count": 4},
            ComputeBounds(file_bytes=1 << 13, wall_seconds=PATIENCE_SECONDS),
        )
        assert result.completed and result.value == 1 << 14

    def test_a_target_that_catches_the_limit_itself_is_its_own_raise(self):
        result = _run(
            "write_file",
            {"size": 1 << 20, "ignore_limit_signal": True},
            ComputeBounds(file_bytes=1 << 16, wall_seconds=PATIENCE_SECONDS),
        )
        assert not result.completed
        assert result.raised is not None
        assert result.raised.type_name == "OSError"
        assert "EFBIG" in result.raised.text or "too large" in result.raised.text

    @supported_host_only
    def test_the_file_size_bound_holds_at_the_isolated_level(self):
        with pytest.raises(ResourceBoundExceededError) as caught:
            _run(
                "write_file",
                {"size": 1 << 20},
                ComputeBounds(file_bytes=1 << 16, wall_seconds=PATIENCE_SECONDS),
                required=IsolationLevel.ISOLATED,
            )
        assert caught.value.bound is Bound.FILE_SIZE

    @pytest.mark.parametrize("number", [signal.SIGALRM, signal.SIGXCPU])
    def test_a_bound_signal_with_no_such_bound_set_is_a_worker_error(self, number):
        with pytest.raises(SandboxWorkerError, match=number.name):
            _run("kill_self", {"signal_number": int(number)})

    def test_the_grace_is_waited_out_by_a_leader_that_ignores_sigterm(self, compute):
        compute(kill_grace_seconds=1.0)
        started = time.monotonic()
        with pytest.raises(ResourceBoundExceededError) as caught:
            _run(
                "sleep",
                {"seconds": OUTLIVES_THE_TEST, "ignore_sigterm": True},
                ComputeBounds(wall_seconds=1.0),
            )
        elapsed = time.monotonic() - started
        assert caught.value.bound is Bound.WALL
        assert 2.0 <= elapsed < PATIENCE_SECONDS

    def test_the_grace_ends_as_soon_as_the_leader_exits(self, compute):
        compute(kill_grace_seconds=PATIENCE_SECONDS)
        started = time.monotonic()
        with pytest.raises(ResourceBoundExceededError):
            _run(
                "sleep",
                {"seconds": OUTLIVES_THE_TEST},
                ComputeBounds(wall_seconds=1.0),
            )
        assert time.monotonic() - started < PATIENCE_SECONDS / 2

    def test_a_completed_call_never_waits_the_grace(self, compute):
        compute(kill_grace_seconds=PATIENCE_SECONDS)
        started = time.monotonic()
        assert _run("echo", {"value": 1}).value == 1
        assert time.monotonic() - started < PATIENCE_SECONDS / 2


@linux_only
class TestTheWholeGroupDies:
    def test_sigterm_ignoring_grandchildren_holding_stdout_die_with_the_wall(
        self, tmp_path, compute
    ):
        """The acceptance line: the call returns near wall plus grace and nothing survives."""
        compute(kill_grace_seconds=0.5)
        pid_file = tmp_path / "pids.json"
        pids: list[int] = []
        started = time.monotonic()
        try:
            with pytest.raises(ResourceBoundExceededError) as caught:
                _run(
                    "spawn_children",
                    {
                        "count": 3,
                        "ignore_sigterm": True,
                        "hold_stdout": True,
                        "seconds": OUTLIVES_THE_TEST,
                        "linger": True,
                        "pid_file": str(pid_file),
                    },
                    ComputeBounds(wall_seconds=3.0),
                )
            elapsed = time.monotonic() - started
            pids = _read_pids(pid_file)
            assert caught.value.bound is Bound.WALL
            assert elapsed < 3.0 + 0.5 + 10.0
            assert len(pids) == 3
            assert _wait_gone(pids) == []
        finally:
            _force_kill(pids or _read_pids(pid_file, 1.0))

    def test_a_normal_reply_does_not_wait_for_a_lingering_pipe_holder(
        self, tmp_path, spawned
    ):
        pid_file = tmp_path / "pids.json"
        pids: list[int] = []
        started = time.monotonic()
        try:
            result = _run(
                "spawn_children",
                {
                    "count": 1,
                    "ignore_sigterm": True,
                    "hold_stdout": True,
                    "seconds": OUTLIVES_THE_TEST,
                    "linger": False,
                    "pid_file": str(pid_file),
                },
            )
            elapsed = time.monotonic() - started
            pids = _read_pids(pid_file)
            assert result.value == pids and len(pids) == 1
            assert elapsed < PATIENCE_SECONDS / 2
            assert _wait_gone(pids) == []
            assert _wait_group_gone(spawned[0].pid) == []
        finally:
            _force_kill(pids)

    def test_a_process_in_its_own_session_survives_the_group_kill(self, tmp_path):
        """The residual of a resource bound with no isolation, recorded.

        The call returns on time, and the process that left the group is
        still running afterwards. An isolated child cannot leave its
        group, so the same case run at the isolated level asserts the
        process is gone.
        """
        pid_file = tmp_path / "pids.json"
        pids: list[int] = []
        started = time.monotonic()
        try:
            result = _run(
                "setsid_escapee",
                {"seconds": PATIENCE_SECONDS, "pid_file": str(pid_file)},
                ComputeBounds(wall_seconds=PATIENCE_SECONDS),
            )
            elapsed = time.monotonic() - started
            pids = _read_pids(pid_file)
            assert result.value == pids[0]
            assert elapsed < PATIENCE_SECONDS / 2
            assert _pid_alive(pids[0])
        finally:
            _force_kill(pids)


@linux_only
class TestOutputBudget:
    @pytest.mark.parametrize("stream", ["stdout", "stderr"])
    def test_a_flood_is_the_output_bound_and_the_kept_bytes_are_the_cap(
        self, stream, caplog, spawned
    ):
        caplog.set_level(logging.INFO, logger=bounded_runner.__name__)
        started = time.monotonic()
        with pytest.raises(ResourceBoundExceededError) as caught:
            _run(
                "flood",
                {"megabytes": 256, "stream": stream, "seconds": PATIENCE_SECONDS},
                ComputeBounds(output_bytes=4096, wall_seconds=PATIENCE_SECONDS),
            )
        assert caught.value.bound is Bound.OUTPUT
        assert caught.value.limit == 4096
        assert time.monotonic() - started < PATIENCE_SECONDS / 2
        assert f"{stream}_bytes=4096" in caplog.text
        assert _wait_group_gone(spawned[0].pid) == []

    def test_output_within_the_cap_is_returned_whole(self):
        result = _run(
            "print_then_return",
            {"text": "hello"},
            ComputeBounds(output_bytes=6),
        )
        assert result.stdout == "hello\n"
        assert result.truncated == frozenset()

    def test_a_pump_keeps_exactly_the_cap_and_marks_the_cut(self):
        read_end, write_end = os.pipe()
        try:
            os.set_blocking(read_end, False)
            os.write(write_end, b"a" * 5000)
            pump = OutputPump(read_end, "stdout", 4096)
            while not pump.finished:
                pump.pump()
            assert pump.kept_bytes == 4096
            assert pump.over_budget and pump.cut
            assert pump.text() == "a" * 4096
        finally:
            os.close(read_end)
            os.close(write_end)

    def test_a_pump_with_no_cap_reads_to_the_end(self):
        read_end, write_end = os.pipe()
        try:
            os.set_blocking(read_end, False)
            os.write(write_end, b"abc")
            pump = OutputPump(read_end, "stdout", 0)
            pump.pump()
            assert not pump.finished
            os.close(write_end)
            write_end = -1
            pump.drain()
            assert pump.finished and not pump.cut
            assert pump.text() == "abc"
        finally:
            os.close(read_end)
            if write_end >= 0:
                os.close(write_end)

    def test_a_drain_stops_at_its_own_limit_when_a_writer_outlives_the_group(
        self, monkeypatch
    ):
        monkeypatch.setattr(bounded_io, "DRAIN_BYTES", 1000)
        read_end, write_end = os.pipe()
        try:
            os.set_blocking(read_end, False)
            os.write(write_end, b"b" * 3000)
            pump = OutputPump(read_end, "stderr", 0)
            pump.drain()
            assert pump.kept_bytes == 1000
            assert pump.cut and not pump.over_budget
        finally:
            os.close(read_end)
            os.close(write_end)

    def test_a_pump_hands_over_what_it_kept_without_a_second_copy(self, tmp_path):
        """The peak over a whole stream stays near one copy of what was kept."""
        size = 8 << 20
        stream = tmp_path / "stream"
        stream.write_bytes(b"x" * size)
        read_end = os.open(stream, os.O_RDONLY)
        tracemalloc.start()
        try:
            pump = OutputPump(read_end, "stdout", 0, head=size // 2)
            while not pump.finished:
                pump.pump()
            data = pump.data()
            _, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
            os.close(read_end)
        assert data == b"x" * (size // 2)
        assert pump.cut
        assert peak < size


class TestPumps:
    def test_a_request_pump_never_blocks_on_a_reader_that_does_not_read(self):
        read_end, write_end = os.pipe()
        try:
            os.set_blocking(write_end, False)
            pump = RequestPump(write_end, b"r" * (1 << 20))
            for _ in range(8):
                pump.pump()
            assert not pump.done
            received = 0
            while not pump.done:
                received += len(os.read(read_end, 1 << 16))
                pump.pump()
            os.set_blocking(read_end, False)
            try:
                while True:
                    chunk = os.read(read_end, 1 << 16)
                    if not chunk:
                        break
                    received += len(chunk)
            except BlockingIOError:
                pass
            assert received == 1 << 20
        finally:
            os.close(read_end)
            os.close(write_end)

    def test_a_request_pump_treats_a_closed_reader_as_done_not_as_an_error(self):
        read_end, write_end = os.pipe()
        os.close(read_end)
        try:
            os.set_blocking(write_end, False)
            pump = RequestPump(write_end, b"request")
            pump.pump()
            assert pump.done
        finally:
            os.close(write_end)

    def test_a_reply_pump_refuses_a_third_frame_and_a_reply_over_its_cap(self):
        frame = protocol.encode_frame({"frame": "result"})
        assert frame is not None
        for data, cap, word in (
            (frame * 3, 0, "more than"),
            (frame * 2, len(frame) + 3, "cap"),
            (b"zzzzzzzz", 0, "bad_prefix"),
            (frame[:-2], 0, "truncated"),
        ):
            read_end, write_end = os.pipe()
            try:
                os.set_blocking(read_end, False)
                os.write(write_end, data)
                os.close(write_end)
                pump = ReplyPump(read_end, cap)
                pump.drain()
                pump.finish()
                assert pump.problem is not None and word in pump.problem
            finally:
                os.close(read_end)


@linux_only
class TestCancel:
    def test_a_cancel_set_before_the_run_starts_nothing(self, spawned):
        cancel = threading.Event()
        cancel.set()
        with pytest.raises(SandboxWorkerError, match="cancel"):
            _run("echo", {"value": 1}, cancel=cancel)
        assert spawned == []

    def test_a_cancel_during_the_run_kills_the_group_promptly(self, spawned):
        cancel = threading.Event()
        timer = threading.Timer(1.0, cancel.set)
        started = time.monotonic()
        timer.start()
        try:
            with pytest.raises(SandboxWorkerError, match="cancel"):
                _run("sleep", {"seconds": OUTLIVES_THE_TEST}, cancel=cancel)
        finally:
            timer.cancel()
        assert 1.0 <= time.monotonic() - started < PATIENCE_SECONDS / 2
        assert len(spawned) == 1
        assert _wait_group_gone(spawned[0].pid) == []

    def test_an_interrupt_in_the_parent_still_kills_the_group(self, spawned):
        class Interrupting(threading.Event):
            calls = 0

            def is_set(self) -> bool:
                self.calls += 1
                if self.calls > 5:
                    raise KeyboardInterrupt
                return False

        with pytest.raises(KeyboardInterrupt):
            _run("sleep", {"seconds": OUTLIVES_THE_TEST}, cancel=Interrupting())
        assert len(spawned) == 1
        assert _wait_group_gone(spawned[0].pid) == []


def _stopped_run(
    runner_run: Any, safety_seconds: float = PATIENCE_SECONDS / 4
) -> tuple[SandboxWorkerError, float]:
    """Run runner_run(cancel) and return the worker error it raised and how long it took.

    A cancel set after safety_seconds ends a run the parent never ends on its
    own, so a missed stop fails the test instead of hanging it.
    """
    cancel = threading.Event()
    timer = threading.Timer(safety_seconds, cancel.set)
    started = time.monotonic()
    timer.start()
    try:
        with pytest.raises(SandboxWorkerError) as caught:
            runner_run(cancel)
    finally:
        timer.cancel()
    return caught.value, time.monotonic() - started


@linux_only
class TestAStoppedLeader:
    """A leader stopped by a signal cannot end itself; the parent ends the call."""

    @pytest.fixture(autouse=True)
    def _the_leader_never_shares_the_test_process_group(self) -> None:
        """Fail, never skip, before a row runs when the leader would share this group.

        A stop sent to group 0 by a leader in this process's group would
        stop pytest itself.
        """
        seen = _run("report_environment").value
        assert isinstance(seen, dict)
        assert seen["pgid"] == seen["pid"]
        assert seen["pgid"] != os.getpgrp()

    @pytest.mark.parametrize(
        "bounds",
        [ComputeBounds(), ComputeBounds(wall_seconds=PATIENCE_SECONDS)],
        ids=["no_wall", "a_wall"],
    )
    def test_a_leader_that_stops_itself_ends_as_a_worker_failure(self, spawned, bounds):
        error, elapsed = _stopped_run(
            lambda cancel: _run(
                "kill_self",
                {"signal_number": int(signal.SIGSTOP)},
                bounds,
                cancel=cancel,
            )
        )
        assert not isinstance(error, ResourceBoundExceededError)
        assert "stopped" in str(error)
        assert "cancel" not in str(error)
        assert elapsed < PATIENCE_SECONDS / 4
        assert _wait_group_gone(spawned[0].pid) == []

    def test_a_leader_whose_whole_group_is_stopped_ends_as_a_worker_failure(
        self, tmp_path, spawned
    ):
        runner = _fake_worker(tmp_path, "os.kill(0, signal.SIGSTOP)\n")
        error, elapsed = _stopped_run(
            lambda cancel: runner.run(
                _entry("echo"), {"value": 1}, ComputeBounds(), cancel=cancel
            )
        )
        assert "stopped" in str(error)
        assert elapsed < PATIENCE_SECONDS / 4
        assert _wait_group_gone(spawned[0].pid) == []

    def test_a_stop_during_the_grace_ends_the_grace_early(
        self, tmp_path, spawned, compute
    ):
        compute(kill_grace_seconds=PATIENCE_SECONDS)
        body = (
            "def stop(number, frame):\n"
            "    os.kill(os.getpid(), signal.SIGSTOP)\n"
            "signal.signal(signal.SIGTERM, stop)\n"
            f"time.sleep({OUTLIVES_THE_TEST})\n"
        )
        runner = _fake_worker(tmp_path, body)
        started = time.monotonic()
        with pytest.raises(ResourceBoundExceededError) as caught:
            runner.run(_entry("echo"), {"value": 1}, ComputeBounds(wall_seconds=1.0))
        assert caught.value.bound is Bound.WALL
        assert time.monotonic() - started < PATIENCE_SECONDS / 2
        assert _wait_group_gone(spawned[0].pid) == []

    @task_scope_only
    def test_a_leader_in_a_task_scope_that_stops_itself_ends_the_same_way(
        self, spawned
    ):
        error, elapsed = _stopped_run(
            lambda cancel: _run(
                "kill_self",
                {"signal_number": int(signal.SIGSTOP)},
                ComputeBounds(max_tasks=16),
                cancel=cancel,
            )
        )
        assert "stopped" in str(error)
        assert elapsed < PATIENCE_SECONDS / 4
        assert _wait_group_gone(spawned[0].pid) == []

    @supported_host_only
    def test_an_isolated_leader_that_stops_itself_ends_the_same_way(self, spawned):
        error, elapsed = _stopped_run(
            lambda cancel: _run(
                "kill_self",
                {"signal_number": int(signal.SIGSTOP)},
                ComputeBounds(),
                required=IsolationLevel.ISOLATED,
                cancel=cancel,
            )
        )
        assert "stopped" in str(error)
        assert elapsed < PATIENCE_SECONDS / 4
        assert _wait_group_gone(spawned[0].pid) == []


_SUPERVISOR_SOURCE = """
import sys
from fairlib.core.sandbox import ComputeBounds
from fairlib.modules.security.bounded_runner import BoundedRunner

BoundedRunner().run(
    "fairlib.modules.security.sandbox_selftest:spawn_children",
    {
        "count": 2, "ignore_sigterm": True, "hold_stdout": True,
        "seconds": float(sys.argv[2]), "linger": True, "pid_file": sys.argv[1],
    },
    ComputeBounds(),
)
"""


@linux_only
class TestParentDeath:
    def test_the_childs_group_ends_when_its_parent_is_killed(self, tmp_path):
        """The parent dies with no chance to clean up; the child's own watch ends the group."""
        script = tmp_path / "supervisor.py"
        script.write_text(_SUPERVISOR_SOURCE, encoding="ascii")
        scratch = tmp_path / "supervisor_tmp"
        scratch.mkdir()
        pid_file = tmp_path / "pids.json"
        supervisor = subprocess.Popen(
            [sys.executable, str(script), str(pid_file), repr(OUTLIVES_THE_TEST)],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            start_new_session=True,
            env={**os.environ, "TMPDIR": str(scratch)},
        )
        pids: list[int] = []
        group = 0
        try:
            pids = _read_pids(pid_file)
            fields = _stat_fields(pids[0])
            assert fields is not None
            worker, group = int(fields[1]), int(fields[2])
            assert worker == group != supervisor.pid
            worker_fields = _stat_fields(worker)
            assert worker_fields is not None
            assert int(worker_fields[1]) == supervisor.pid
            assert supervisor.poll() is None
            os.kill(supervisor.pid, signal.SIGKILL)
            assert _wait_group_gone(group) == []
            assert _wait_gone(pids + [worker]) == []
        finally:
            for target in (group, supervisor.pid):
                if target > 0:
                    try:
                        os.killpg(target, signal.SIGKILL)
                    except (ProcessLookupError, PermissionError):
                        pass
            _force_kill(pids)
            supervisor.wait(PATIENCE_SECONDS)
            assert supervisor.stderr is not None
            supervisor.stderr.close()


@linux_only
class TestRefusalsBeforeAnythingIsStarted:
    @pytest.mark.parametrize(
        "entry_point",
        [
            "",
            "no_colon",
            "pkg.mod:",
            ":function",
            "pkg..mod:function",
            "pkg.mod:function:again",
            "pkg.mod:1function",
            "pkg mod:function",
            "pkg.mod:function\n",
            "pkg/mod:function",
        ],
    )
    def test_a_malformed_entry_point(self, spawned, entry_point):
        with pytest.raises(SandboxWorkerError, match="package.module:function"):
            BoundedRunner().run(entry_point, {}, ComputeBounds())
        assert spawned == []

    def test_an_entry_point_that_is_not_text(self, spawned):
        not_text: Any = b"os:getcwd"
        with pytest.raises(SandboxWorkerError, match="package.module:function"):
            BoundedRunner().run(not_text, {}, ComputeBounds())
        assert spawned == []

    @pytest.mark.parametrize("entry_point", ["__main__:f", "__main__.sub:f"])
    def test_the_main_module(self, spawned, entry_point):
        with pytest.raises(SandboxWorkerError, match="__main__"):
            BoundedRunner().run(entry_point, {}, ComputeBounds())
        assert spawned == []

    @pytest.mark.parametrize(
        "entry_point",
        ["no_such_package_here.module:f", "fairlib.no_such_module_here:f"],
    )
    def test_a_module_that_cannot_be_found(self, spawned, entry_point):
        with pytest.raises(SandboxWorkerError, match="cannot be found"):
            BoundedRunner().run(entry_point, {}, ComputeBounds())
        assert spawned == []

    def test_a_parent_package_that_fails_to_import(
        self, spawned, tmp_path, monkeypatch
    ):
        package = tmp_path / "breaks_on_import"
        package.mkdir()
        (package / "__init__.py").write_text("raise RuntimeError('broken')\n")
        monkeypatch.syspath_prepend(str(tmp_path))
        with pytest.raises(SandboxWorkerError, match="RuntimeError"):
            BoundedRunner().run("breaks_on_import.module:f", {}, ComputeBounds())
        assert spawned == []

    def test_a_package_missing_a_module_of_its_own_is_not_called_missing(
        self, spawned, tmp_path, monkeypatch
    ):
        package = tmp_path / "needs_something"
        package.mkdir()
        (package / "__init__.py").write_text("import no_such_dependency_here\n")
        monkeypatch.syspath_prepend(str(tmp_path))
        with pytest.raises(SandboxWorkerError, match="no_such_dependency_here"):
            BoundedRunner().run("needs_something.module:f", {}, ComputeBounds())
        assert spawned == []

    @pytest.mark.parametrize(
        "arguments",
        [{"value": object()}, {"value": float("nan")}, {1: "key is not text"}],
    )
    def test_arguments_that_are_not_plain_json(self, spawned, arguments):
        with pytest.raises(SandboxWorkerError, match="JSON"):
            BoundedRunner().run(_entry("echo"), arguments, ComputeBounds())
        assert spawned == []

    def test_a_request_over_the_configured_cap(self, spawned, compute):
        compute(request_bytes=1000)
        with pytest.raises(SandboxWorkerError, match="request_bytes"):
            _run("echo", {"value": "x" * 2000})
        assert spawned == []
        assert _run("echo", {"value": "x"}).value == "x"

    def test_a_request_longer_than_the_child_reads(self, spawned, monkeypatch):
        monkeypatch.setattr(protocol, "MAX_REQUEST_BYTES", 500)
        with pytest.raises(SandboxWorkerError, match="500"):
            _run("echo", {"value": "x" * 2000})
        assert spawned == []

    def test_the_isolated_level_is_refused_where_the_probe_says_unsupported(
        self, spawned, isolation_unsupported
    ):
        with pytest.raises(SandboxUnavailableError) as caught:
            isolation_unsupported.runner().run(
                _entry("echo"),
                {"value": 1},
                ComputeBounds(),
                required=IsolationLevel.ISOLATED,
            )
        assert caught.value.required is IsolationLevel.ISOLATED
        assert caught.value.available == frozenset({IsolationLevel.BOUNDED})
        assert isolation_unsupported.support.reason in str(caught.value)
        assert isolation_unsupported.calls == 1
        assert spawned == []

    @supported_host_only
    def test_the_isolated_level_runs_on_a_host_that_confines(self, spawned):
        result = _run("echo", {"value": 1}, required=IsolationLevel.ISOLATED)
        assert result.completed
        assert result.value == 1
        assert result.isolation is IsolationLevel.ISOLATED
        assert len(spawned) == 1

    def test_a_level_or_bounds_of_the_wrong_type(self, spawned):
        no_bounds: Any = None
        with pytest.raises(ConfigurationError):
            _run("echo", {"value": 1}, required="bounded")
        with pytest.raises(ConfigurationError):
            BoundedRunner().run(_entry("echo"), {"value": 1}, no_bounds)
        assert spawned == []

    def test_a_worker_path_that_is_not_a_file(self, spawned, tmp_path):
        runner = BoundedRunner(worker_path=str(tmp_path / "missing_worker.py"))
        with pytest.raises(SandboxWorkerError, match="missing_worker.py"):
            runner.run(_entry("echo"), {"value": 1}, ComputeBounds())
        assert spawned == []

    def test_a_refusal_is_logged_once(self, caplog):
        caplog.set_level(logging.INFO, logger=bounded_runner.__name__)
        with pytest.raises(SandboxWorkerError):
            BoundedRunner().run("x" * 5000, {}, ComputeBounds())
        records = [r for r in caplog.records if r.name == bounded_runner.__name__]
        assert len(records) == 1
        assert "SandboxWorkerError" in records[0].getMessage()
        assert len(records[0].getMessage()) < 1000


@linux_only
class TestTheWorkersRefusals:
    def test_a_module_only_the_parent_can_import(self, spawned, tmp_path, monkeypatch):
        (tmp_path / "parent_only_entry.py").write_text(
            "from fairlib.core.sandbox import bounded_entry_point\n"
            "@bounded_entry_point\n"
            "def f():\n"
            "    return 1\n"
        )
        monkeypatch.syspath_prepend(str(tmp_path))
        with pytest.raises(SandboxWorkerError, match="did not import"):
            BoundedRunner().run("parent_only_entry:f", {}, ComputeBounds())
        assert len(spawned) == 1

    def test_a_function_that_is_not_registered_is_never_called(self, tmp_path):
        marker = tmp_path / "called"
        with pytest.raises(SandboxWorkerError, match="not_registered"):
            _run("unregistered_function", {"marker_path": str(marker)})
        assert not marker.exists()

    @pytest.mark.parametrize("name", ["return_object", "return_nan"])
    def test_a_return_value_that_is_not_json(self, name):
        with pytest.raises(SandboxWorkerError, match="not_serializable"):
            _run(name)

    def test_a_memory_error_with_no_memory_bound_is_an_ordinary_raise(self):
        result = _run("raise_memory_error")
        assert result.raised is not None
        assert result.raised.type_name == "MemoryError"

    def test_a_run_is_logged_once_with_its_outcome(self, caplog):
        caplog.set_level(logging.INFO, logger=bounded_runner.__name__)
        _run("print_then_return", {"text": "hello"}, ComputeBounds(wall_seconds=30.0))
        records = [r for r in caplog.records if r.name == bounded_runner.__name__]
        assert len(records) == 1
        line = records[0].getMessage()
        assert _entry("print_then_return") in line
        assert "outcome=completed" in line and "wall=30.0" in line
        assert "stdout_bytes=6" in line and "hello" not in line

    def test_a_confinement_the_child_cannot_apply_is_the_confinement_status(
        self, tmp_path, spawned
    ):
        """The real worker, started by a wrapper that first confines itself.

        The process limit is counted per user, so a ceiling of one is
        already exceeded when the worker starts its liveness watchdog, the
        first thread it makes; that is the one confinement step the
        wrapper can make fail from outside. The limit binds the child alone.
        """
        if os.geteuid() == 0:
            pytest.skip("the process limit does not bind root")
        worker = os.path.abspath(protocol.__file__)
        script = tmp_path / "wrapper_worker.py"
        script.write_text(
            "import resource, runpy, sys\n"
            "resource.setrlimit(resource.RLIMIT_NPROC, (1, 1))\n"
            f"sys.argv = [{worker!r}]\n"
            f"runpy.run_path({worker!r}, run_name='__main__')\n",
            encoding="ascii",
        )
        runner = BoundedRunner(worker_path=str(script))
        started = time.monotonic()
        with pytest.raises(SandboxWorkerError) as caught:
            runner.run(
                _entry("echo"),
                {"value": 1},
                ComputeBounds(memory_bytes=4 << 30, wall_seconds=PATIENCE_SECONDS),
            )
        text = str(caught.value)
        assert protocol.STATUS_CONFINEMENT_FAILED in text
        assert "liveness watch could not be armed" in text
        assert time.monotonic() - started < PATIENCE_SECONDS / 2
        assert len(spawned) == 1
        assert _wait_group_gone(spawned[0].pid) == []


_SLEEP_FOREVER = f"time.sleep({OUTLIVES_THE_TEST})\n"

_HOSTILE_REPLIES = {
    "garbage_bytes": "send(fd, b'this is not a frame at all')\n",
    "garbage_then_silence": "send(fd, b'this is not a frame')\n" + _SLEEP_FOREVER,
    "a_third_frame": "send(fd, handshake() + result(value=1) + result(value=2))\n",
    "a_third_frame_then_silence": (
        "send(fd, handshake() + result(value=1) + result(value=2))\n" + _SLEEP_FOREVER
    ),
    "a_repeated_handshake": "send(fd, handshake() + handshake())\n",
    "a_result_before_the_handshake": "send(fd, result(value=1) + handshake())\n",
    "an_ok_result_with_no_handshake": "send(fd, result(value=1))\n",
    "a_handshake_and_no_result": "send(fd, handshake())\n",
    "a_nan_token": (
        'payload = b\'{"frame": "result", "status": "ok", "value": NaN}\'\n'
        "send(fd, handshake() + b'%08x' % len(payload) + payload)\n"
    ),
    "invalid_utf8": (
        'payload = b\'{"frame": "result", "status": "ok", "value": "\\xff"}\'\n'
        "send(fd, handshake() + b'%08x' % len(payload) + payload)\n"
    ),
    "a_frame_cut_short": "send(fd, handshake() + result(value=1)[:-3])\n",
    "a_frame_that_is_a_list": "send(fd, handshake() + b'00000002[]')\n",
    "a_nesting_bomb": (
        "payload = b'[' * 200000\n"
        "send(fd, handshake() + b'%08x' % len(payload) + payload)\n"
    ),
    "group_leader_false": "send(fd, handshake(group_leader=False) + result(value=1))\n",
    "group_leader_not_a_bool": "send(fd, handshake(group_leader=1) + result(value=1))\n",
    "a_wrong_protocol_version": (
        "send(fd, handshake(protocol=PROTOCOL + 1) + result(value=1))\n"
    ),
    "a_protocol_version_that_is_a_bool": (
        "send(fd, handshake(protocol=True) + result(value=1))\n"
    ),
    "another_process_id": "send(fd, handshake(pid=1) + result(value=1))\n",
    "an_unknown_isolation": "send(fd, handshake(isolation='total') + result(value=1))\n",
    "an_unknown_status": "send(fd, handshake() + result(status='fine', value=1))\n",
    "a_status_that_is_not_text": "send(fd, handshake() + result(status=7, value=1))\n",
    "an_unknown_frame_kind": (
        "send(fd, handshake() + frame({'frame': 'extra', 'status': 'ok'}))\n"
    ),
    "ok_with_no_value": "send(fd, handshake() + result())\n",
    "raised_that_is_not_an_object": (
        "send(fd, handshake() + result(status='raised', raised='text'))\n"
    ),
    "raised_with_fields_that_are_not_text": (
        "send(fd, handshake() + result(status='raised', "
        "raised={'type_name': 1, 'text': None}))\n"
    ),
    "ok_from_a_child_that_exits_nonzero": (
        "send(fd, handshake() + result(value=1))\nos._exit(9)\n"
    ),
    "memory_with_no_memory_bound": (
        "send(fd, handshake() + result(status='memory', text='out'))\nos._exit(68)\n"
    ),
    "no_frames_and_an_exit_code": "os._exit(3)\n",
}


@linux_only
class TestHostileReplies:
    @pytest.mark.parametrize("case", sorted(_HOSTILE_REPLIES))
    def test_a_reply_that_breaks_the_protocol_is_a_worker_error(
        self, case, tmp_path, spawned
    ):
        started = time.monotonic()
        with pytest.raises(SandboxWorkerError):
            _run_fake(tmp_path, _HOSTILE_REPLIES[case], ComputeBounds())
        assert time.monotonic() - started < PATIENCE_SECONDS / 2
        assert len(spawned) == 1
        assert _wait_group_gone(spawned[0].pid) == []

    def test_the_fake_worker_is_a_faithful_stand_in_when_it_behaves(self, tmp_path):
        result = _run_fake(
            tmp_path, "send(fd, handshake() + result(value=[1, None]))\n"
        )
        assert result.value == [1, None]
        assert result.isolation is IsolationLevel.BOUNDED

    def test_an_exit_with_no_frames_names_the_code_and_quotes_stderr(self, tmp_path):
        body = "os.write(2, b'the reason line')\nos._exit(3)\n"
        with pytest.raises(SandboxWorkerError) as caught:
            _run_fake(tmp_path, body)
        assert "code 3" in str(caught.value)
        assert "the reason line" in str(caught.value)

    def test_child_supplied_text_in_an_error_is_bounded(self, tmp_path):
        body = "os.write(2, b'e' * 60000)\nos._exit(3)\n"
        with pytest.raises(SandboxWorkerError) as caught:
            _run_fake(tmp_path, body)
        assert len(str(caught.value)) < 2000

    def test_a_status_text_is_rendered_as_plain_bounded_text(
        self, tmp_path, monkeypatch
    ):
        monkeypatch.setattr(
            config_mod.settings.limits.observation, "max_result_chars", 20
        )
        body = (
            "send(fd, handshake() + result(status='internal', text='t' * 5000))\n"
            "os._exit(70)\n"
        )
        with pytest.raises(SandboxWorkerError) as caught:
            _run_fake(tmp_path, body)
        assert "t" * 17 + "..." in str(caught.value)
        assert "t" * 18 not in str(caught.value)

    def test_a_reply_over_the_reply_cap(self, tmp_path, compute, spawned):
        compute(reply_bytes=2048)
        body = "send(fd, handshake() + result(value='v' * 100000))\n" + _SLEEP_FOREVER
        started = time.monotonic()
        with pytest.raises(SandboxWorkerError, match="reply_bytes"):
            _run_fake(tmp_path, body, ComputeBounds())
        assert time.monotonic() - started < PATIENCE_SECONDS / 2
        assert _wait_group_gone(spawned[0].pid) == []

    def test_a_reply_under_the_reply_cap_is_accepted(self, compute):
        compute(reply_bytes=1 << 16)
        assert _run("echo", {"value": "small"}).value == "small"

    def test_a_memory_bound_the_handshake_does_not_attest(self, tmp_path):
        body = "send(fd, handshake() + result(value=1))\n"
        bounds = ComputeBounds(memory_bytes=1 << 30, wall_seconds=PATIENCE_SECONDS)
        with pytest.raises(SandboxWorkerError, match="address"):
            _run_fake(tmp_path, body, bounds)

    def test_a_file_size_signal_with_no_file_size_bound_is_a_worker_error(
        self, tmp_path
    ):
        body = (
            "send(fd, handshake())\n"
            "signal.signal(signal.SIGXFSZ, signal.SIG_DFL)\n"
            "os.kill(os.getpid(), signal.SIGXFSZ)\n"
            "time.sleep(5)\n"
        )
        with pytest.raises(SandboxWorkerError, match="SIGXFSZ"):
            _run_fake(tmp_path, body)

    def test_a_file_size_bound_the_handshake_does_not_attest(self, tmp_path):
        body = "send(fd, handshake() + result(value=1))\n"
        with pytest.raises(SandboxWorkerError, match="file-size"):
            _run_fake(tmp_path, body, ComputeBounds(file_bytes=4096))

    def test_a_file_size_limit_wider_than_the_bound_is_refused(self, tmp_path):
        body = "send(fd, handshake(file_size_bytes=8192) + result(value=1))\n"
        with pytest.raises(SandboxWorkerError, match="file-size"):
            _run_fake(tmp_path, body, ComputeBounds(file_bytes=4096))

    def test_a_child_that_never_reads_its_request_is_the_wall_bound(self, tmp_path):
        started = time.monotonic()
        with pytest.raises(ResourceBoundExceededError) as caught:
            _run_fake(
                tmp_path,
                _SLEEP_FOREVER,
                ComputeBounds(wall_seconds=1.0),
                {"value": "x" * (1 << 20)},
                read_request=False,
            )
        assert caught.value.bound is Bound.WALL
        assert time.monotonic() - started < PATIENCE_SECONDS / 2

    def test_a_child_that_closes_its_request_pipe_early_is_judged_by_its_exit(
        self, tmp_path
    ):
        body = "os.close(0)\ntime.sleep(0.5)\nos._exit(5)\n"
        with pytest.raises(SandboxWorkerError, match="code 5"):
            _run_fake(
                tmp_path,
                body,
                ComputeBounds(wall_seconds=PATIENCE_SECONDS),
                {"value": "x" * (1 << 20)},
                read_request=False,
            )

    def test_ok_said_after_the_wall_killed_the_run_is_ignored(self, tmp_path, compute):
        compute(kill_grace_seconds=PATIENCE_SECONDS)
        body = (
            "def late(number, stack):\n"
            "    send(fd, handshake() + result(value='too late'))\n"
            "    os._exit(0)\n"
            "signal.signal(signal.SIGTERM, late)\n" + _SLEEP_FOREVER
        )
        started = time.monotonic()
        with pytest.raises(ResourceBoundExceededError) as caught:
            _run_fake(tmp_path, body, ComputeBounds(wall_seconds=1.0))
        assert caught.value.bound is Bound.WALL
        assert time.monotonic() - started < PATIENCE_SECONDS / 2

    def test_a_work_directory_the_child_locked_is_still_removed(self, tmp_path):
        body = (
            "os.makedirs('locked/inner/deeper')\n"
            "open('locked/inner/file', 'w').close()\n"
            "os.chmod('locked/inner/deeper', 0)\n"
            "os.chmod('locked/inner', 0)\n"
            "os.chmod('locked', 0)\n"
            "send(fd, handshake() + result(value=1))\n"
        )
        assert _run_fake(tmp_path, body).value == 1


def _os_error(number: int) -> OSError:
    return OSError(number, os.strerror(number))


@linux_only
class TestEveryOsFailureIsTyped:
    def test_the_result_pipe_cannot_be_made(self, monkeypatch, spawned):
        def refuse() -> tuple[int, int]:
            raise _os_error(errno.EMFILE)

        monkeypatch.setattr(os, "pipe", refuse)
        with pytest.raises(SandboxWorkerError, match="result pipe"):
            _run("echo", {"value": 1})
        assert spawned == []

    def test_the_work_directory_cannot_be_made(self, monkeypatch, spawned):
        def refuse(*args: Any, **kwargs: Any) -> str:
            raise _os_error(errno.ENOSPC)

        monkeypatch.setattr(tempfile, "mkdtemp", refuse)
        with pytest.raises(SandboxWorkerError, match="work directory"):
            _run("echo", {"value": 1})
        assert spawned == []

    @pytest.mark.parametrize("number", [errno.EAGAIN, errno.ENOMEM, errno.ENOENT])
    def test_the_child_cannot_be_started(self, monkeypatch, number):
        def refuse(*args: Any, **kwargs: Any) -> subprocess.Popen:
            raise _os_error(number)

        monkeypatch.setattr(subprocess, "Popen", refuse)
        with pytest.raises(SandboxWorkerError, match="could not be started"):
            _run("echo", {"value": 1})

    def test_the_selector_cannot_be_made(self, monkeypatch, spawned):
        def refuse() -> selectors.BaseSelector:
            raise _os_error(errno.EMFILE)

        monkeypatch.setattr(selectors, "DefaultSelector", refuse)
        with pytest.raises(SandboxWorkerError, match="could not be watched"):
            _run("sleep", {"seconds": OUTLIVES_THE_TEST})
        assert _wait_group_gone(spawned[0].pid) == []

    def test_a_read_fails(self, monkeypatch, spawned):
        real = os.read

        def refuse(fd: int, size: int) -> bytes:
            # Starting a process reads a pipe of its own; fail only the
            # reads that come after the child exists.
            if spawned:
                raise _os_error(errno.EIO)
            return real(fd, size)

        monkeypatch.setattr(os, "read", refuse)
        with pytest.raises(SandboxWorkerError, match="Reading"):
            _run("print_then_return", {"text": "hello"})
        monkeypatch.undo()
        assert _wait_group_gone(spawned[0].pid) == []

    def test_the_request_write_fails(self, monkeypatch, spawned):
        def refuse(fd: int, data: bytes) -> int:
            raise _os_error(errno.EIO)

        monkeypatch.setattr(os, "write", refuse)
        with pytest.raises(SandboxWorkerError, match="Writing the request"):
            _run("echo", {"value": 1})
        monkeypatch.undo()
        assert _wait_group_gone(spawned[0].pid) == []

    def test_the_work_directory_cannot_be_removed(self, monkeypatch, work_root):
        def refuse(path: str, *args: Any, **kwargs: Any) -> None:
            raise _os_error(errno.EBUSY)

        work_root.expect_leak = True
        monkeypatch.setattr(bounded_runner, "_remove_tree", refuse)
        with pytest.raises(SandboxWorkerError, match="could not be removed"):
            _run("echo", {"value": 1})
        monkeypatch.undo()

    def test_a_cleanup_failure_behind_a_tripped_bound_is_still_logged(
        self, monkeypatch, work_root, caplog
    ):
        def refuse(path: str, *args: Any, **kwargs: Any) -> None:
            raise _os_error(errno.EBUSY)

        work_root.expect_leak = True
        caplog.set_level(logging.WARNING, logger=bounded_runner.__name__)
        monkeypatch.setattr(bounded_runner, "_remove_tree", refuse)
        with pytest.raises(ResourceBoundExceededError):
            _run(
                "sleep",
                {"seconds": OUTLIVES_THE_TEST},
                ComputeBounds(wall_seconds=1.0),
            )
        monkeypatch.undo()
        assert "could not be removed" in caplog.text

    def test_another_part_of_the_process_reaped_the_child(self, monkeypatch):
        def reaped(*args: Any) -> None:
            raise ChildProcessError(errno.ECHILD, os.strerror(errno.ECHILD))

        monkeypatch.setattr(os, "waitid", reaped)
        with pytest.raises(SandboxWorkerError, match="reaped"):
            _run("echo", {"value": 1})

    def test_the_child_cannot_be_reaped_in_time(self, monkeypatch, spawned):
        def stuck(self: subprocess.Popen, timeout: Optional[float] = None) -> int:
            raise subprocess.TimeoutExpired(self.args, 0.0)

        monkeypatch.setattr(_REAL_POPEN, "wait", stuck)
        with pytest.raises(SandboxWorkerError, match="could not be reaped"):
            _run("echo", {"value": 1})
        monkeypatch.undo()
        assert spawned[0].wait(PATIENCE_SECONDS) == 0

    @pytest.mark.parametrize("error", [ProcessLookupError, PermissionError])
    def test_a_group_that_is_already_gone_is_not_an_error(self, monkeypatch, error):
        def gone(pgid: int, number: int) -> None:
            raise error()

        monkeypatch.setattr(os, "killpg", gone)
        assert _run("echo", {"value": 1}).value == 1

    def test_a_group_kill_that_fails_otherwise_is_a_problem_the_run_reports(
        self, monkeypatch, spawned, caplog
    ):
        caplog.set_level(logging.WARNING, logger=bounded_runner.__name__)

        def refuse(pgid: int, number: int) -> None:
            raise _os_error(errno.EIO)

        monkeypatch.setattr(os, "killpg", refuse)
        with pytest.raises(SandboxWorkerError) as caught:
            _run("echo", {"value": 1})
        monkeypatch.undo()
        text = str(caught.value)
        assert "could not be verified" in text
        assert "process group could not be signalled" in text
        assert "OSError" in text
        assert "process group could not be signalled" in caplog.text
        assert _wait_group_gone(spawned[0].pid) == []

    def test_a_tripped_bound_outranks_a_group_kill_that_failed(
        self, monkeypatch, spawned, caplog
    ):
        caplog.set_level(logging.WARNING, logger=bounded_runner.__name__)
        real = os.killpg

        def kill_then_refuse(pgid: int, number: int) -> None:
            # The group really is killed, so nothing outlives the test; the
            # call still fails, so the branch that records it runs.
            real(pgid, number)
            raise _os_error(errno.EIO)

        monkeypatch.setattr(os, "killpg", kill_then_refuse)
        with pytest.raises(ResourceBoundExceededError) as caught:
            _run(
                "sleep",
                {"seconds": OUTLIVES_THE_TEST},
                ComputeBounds(wall_seconds=1.0),
            )
        monkeypatch.undo()
        assert caught.value.bound is Bound.WALL
        assert "process group could not be signalled" in caplog.text
        assert _wait_group_gone(spawned[0].pid) == []

    def test_a_leader_that_cannot_be_reaped_is_a_problem_the_run_reports(
        self, monkeypatch, spawned, caplog
    ):
        caplog.set_level(logging.WARNING, logger=bounded_runner.__name__)

        def broken(self: subprocess.Popen, timeout: Optional[float] = None) -> int:
            raise _os_error(errno.EIO)

        monkeypatch.setattr(_REAL_POPEN, "wait", broken)
        with pytest.raises(SandboxWorkerError) as caught:
            _run("echo", {"value": 1})
        monkeypatch.undo()
        text = str(caught.value)
        assert "could not be verified" in text
        assert "leader could not be reaped" in text
        assert "OSError" in text
        assert "leader could not be reaped" in caplog.text
        assert spawned[0].wait(PATIENCE_SECONDS) == 0

    def test_with_no_process_descriptor_the_exit_is_polled(self, monkeypatch):
        def refuse(pid: int, flags: int = 0) -> int:
            raise _os_error(errno.EMFILE)

        monkeypatch.setattr(os, "pidfd_open", refuse)
        assert _run("echo", {"value": 1}).value == 1
        monkeypatch.delattr(os, "pidfd_open")
        assert _run("echo", {"value": 2}).value == 2
        with pytest.raises(ResourceBoundExceededError):
            _run(
                "sleep",
                {"seconds": OUTLIVES_THE_TEST},
                ComputeBounds(wall_seconds=1.0),
            )


_NO_POSIX_SOURCE = """
import os, signal, sys
sys.modules["resource"] = None
for module, name in ((os, "killpg"), (os, "waitid"), (signal, "SIGKILL")):
    delattr(module, name)
from fairlib.core.errors import SandboxUnavailableError
from fairlib.core.sandbox import ComputeBounds, IsolationLevel
from fairlib.modules.security.bounded_runner import BoundedRunner

runner = BoundedRunner()
assert runner.available_levels() == frozenset()
try:
    runner.run("fairlib.modules.security.sandbox_selftest:echo", {"value": 1}, ComputeBounds())
except SandboxUnavailableError as exc:
    assert exc.required is IsolationLevel.BOUNDED and exc.available == frozenset()
    sys.stdout.write("refused")
"""


class TestAvailability:
    @linux_only
    def test_this_platform_reaches_the_levels_its_probe_allows(self):
        levels = BoundedRunner().available_levels()
        if confinement.probe_support().verified:
            assert levels == frozenset(
                {IsolationLevel.BOUNDED, IsolationLevel.ISOLATED}
            )
        else:
            assert levels == frozenset({IsolationLevel.BOUNDED})

    def test_the_module_imports_and_refuses_where_the_posix_pieces_are_absent(self):
        done = subprocess.run(
            [sys.executable, "-c", _NO_POSIX_SOURCE],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=PATIENCE_SECONDS * 2,
            check=False,
        )
        assert done.returncode == 0, done.stderr
        assert done.stdout == "refused"

    @linux_only
    def test_a_platform_off_the_verified_list_refuses_though_the_probe_passes(
        self, monkeypatch, spawned
    ):
        monkeypatch.setattr(bounded_runner, "VERIFIED_PLATFORMS", ("plan9",))
        runner = BoundedRunner()
        assert runner.available_levels() == frozenset()
        with pytest.raises(SandboxUnavailableError) as caught:
            runner.run(_entry("echo"), {"value": 1}, ComputeBounds())
        assert caught.value.required is IsolationLevel.BOUNDED
        assert caught.value.available == frozenset()
        assert spawned == []


class _CountingProbe:
    def __init__(self, answer: object) -> None:
        self.answer = answer
        self.calls = 0

    def __call__(self) -> object:
        self.calls += 1
        return self.answer


class TestTheIsolationProbe:
    def test_the_default_probe_is_the_confinement_probe(self, monkeypatch):
        probe = _CountingProbe(confinement.assess_support("x86_64", 0, False))
        monkeypatch.setattr(confinement, "probe_support", probe)
        runner = BoundedRunner()
        runner.available_levels()
        assert probe.calls == (1 if bounded_runner._platform_supports_bounds() else 0)

    @linux_only
    def test_a_runner_asks_the_probe_once(self, spawned):
        probe = _CountingProbe(confinement.assess_support("x86_64", 0, False))
        runner = BoundedRunner(isolation_probe=probe)
        runner.available_levels()
        runner.available_levels()
        for _attempt in range(2):
            with pytest.raises(SandboxUnavailableError):
                runner.run(
                    _entry("echo"),
                    {"value": 1},
                    ComputeBounds(),
                    required=IsolationLevel.ISOLATED,
                )
        assert runner.run(_entry("echo"), {"value": 1}, ComputeBounds()).value == 1
        assert probe.calls == 1

    @linux_only
    def test_a_supported_answer_offers_the_isolated_level(self):
        probe = _CountingProbe(confinement.assess_support("x86_64", 4, True))
        assert probe.answer.verified
        runner = BoundedRunner(isolation_probe=probe)
        assert runner.available_levels() == frozenset(
            {IsolationLevel.BOUNDED, IsolationLevel.ISOLATED}
        )
        assert probe.calls == 1

    @pytest.mark.parametrize("probe", ["probe_support", 0, object()])
    def test_a_probe_that_is_not_callable_is_refused(self, probe):
        with pytest.raises(ConfigurationError, match="isolation_probe"):
            BoundedRunner(isolation_probe=probe)

    @linux_only
    def test_an_answer_that_is_not_a_support_record_is_refused(self, spawned):
        runner = BoundedRunner(isolation_probe=_CountingProbe({"reason": ""}))
        with pytest.raises(ConfigurationError, match="ConfinementSupport"):
            runner.available_levels()
        with pytest.raises(ConfigurationError, match="ConfinementSupport"):
            runner.run(_entry("echo"), {"value": 1}, ComputeBounds())
        assert spawned == []


class TestTheSourcesStayClean:
    _EVERYWHERE = ("pickle", "marshal", "preexec_fn", "multiprocessing")
    # Descriptor numbers pass 1023 only in a long-lived parent, so the call
    # that cannot take them is kept out of the parent's modules.
    _IN_THE_PARENT = ("select.select",)

    @pytest.mark.parametrize(
        "module, parent_side",
        [
            (bounded_runner, True),
            (bounded_io, True),
            (local_workspace, True),
            (protocol, False),
            (launcher, False),
            (sandbox_selftest, False),
        ],
    )
    def test_no_forbidden_symbol_appears(self, module, parent_side):
        source = Path(module.__file__).read_text(encoding="utf-8")
        forbidden = self._EVERYWHERE + (self._IN_THE_PARENT if parent_side else ())
        assert [word for word in forbidden if word in source] == []


class TestWhatTheChildReadsAsItStarts:
    """The launcher starts the child, and loads the worker and the confinement module."""

    def test_the_startup_dependencies_name_what_the_launcher_loads(self):
        layout = confinement.InterpreterLayout.current()
        started = os.path.abspath(launcher.__file__)
        named = {
            dependency.label: dependency.path
            for dependency in bounded_runner._startup_dependencies(started, layout)
        }
        assert named["the sandbox launcher"] == started
        assert named["the worker"] == launcher._worker.__file__
        assert named["the confinement module"] == launcher._CONFINEMENT_PATH
        assert os.path.isfile(started)
        assert os.path.isfile(named["the worker"])
        assert os.path.isfile(named["the confinement module"])

    def test_the_runner_starts_the_launcher_it_ships(self):
        assert BoundedRunner()._worker_path == os.path.abspath(launcher.__file__)

    def test_a_forged_script_still_names_what_the_shipped_launcher_loads(
        self, tmp_path
    ):
        """A script given to the runner is what starts; its sibling files are nothing to it."""
        forged = tmp_path / "forged.py"
        named = {
            dependency.label: dependency.path
            for dependency in bounded_runner._startup_dependencies(
                str(forged), confinement.InterpreterLayout.current()
            )
        }
        assert named["the sandbox launcher"] == str(forged)
        assert named["the worker"] == os.path.realpath(protocol.__file__)
        assert named["the confinement module"] == os.path.realpath(confinement.__file__)

    @linux_only
    def test_the_child_starts_with_core_off_its_path(self, spawned):
        """Without -I the modules of core, types and trace among them, shadow the standard library's."""
        BoundedRunner().run(_entry("echo"), {"value": 1}, ComputeBounds())
        assert spawned[0].args == [
            sys.executable,
            "-I",
            os.path.abspath(launcher.__file__),
        ]


@linux_only
class TestTheReplyCeiling:
    """The protocol caps a reply whatever limits.compute.reply_bytes says."""

    def test_the_ceiling_is_a_private_protocol_constant(self):
        import fairlib

        assert bounded_io.MAX_REPLY_BYTES == 64 << 20
        assert "MAX_REPLY_BYTES" not in fairlib.__all__

    def test_an_unlimited_setting_still_stops_at_the_ceiling(
        self, compute, monkeypatch, spawned
    ):
        compute(reply_bytes=0)
        monkeypatch.setattr(bounded_io, "MAX_REPLY_BYTES", 4096)
        started = time.monotonic()
        with pytest.raises(SandboxWorkerError, match="ceiling of 4096"):
            _run("echo", {"value": "v" * 100000}, ComputeBounds(wall_seconds=30))
        assert time.monotonic() - started < PATIENCE_SECONDS / 2
        assert _wait_group_gone(spawned[0].pid) == []

    def test_a_setting_above_the_ceiling_is_held_to_it(self, compute, monkeypatch):
        compute(reply_bytes=1 << 20)
        monkeypatch.setattr(bounded_io, "MAX_REPLY_BYTES", 4096)
        with pytest.raises(SandboxWorkerError, match="ceiling of 4096"):
            _run("echo", {"value": "v" * 100000}, ComputeBounds(wall_seconds=30))

    def test_a_setting_below_the_ceiling_is_the_cap(self, compute, monkeypatch):
        compute(reply_bytes=2048)
        monkeypatch.setattr(bounded_io, "MAX_REPLY_BYTES", 1 << 20)
        with pytest.raises(SandboxWorkerError, match="reply_bytes"):
            _run("echo", {"value": "v" * 100000}, ComputeBounds(wall_seconds=30))

    def test_a_reply_under_the_ceiling_is_accepted(self, compute):
        compute(reply_bytes=0)
        assert _run("echo", {"value": "v" * 100000}).value == "v" * 100000

    def test_a_pump_given_no_cap_takes_the_ceiling(self, monkeypatch):
        monkeypatch.setattr(bounded_io, "MAX_REPLY_BYTES", 16)
        frame = protocol.encode_frame({"frame": "result", "value": "x" * 64})
        assert frame is not None
        read_end, write_end = os.pipe()
        try:
            os.set_blocking(read_end, False)
            os.write(write_end, frame)
            os.close(write_end)
            pump = ReplyPump(read_end, 0)
            pump.drain()
            pump.finish()
            assert pump.problem is not None and "ceiling" in pump.problem
        finally:
            os.close(read_end)


@linux_only
class TestTheRequestNamesTheRequiredLevel:
    def test_the_child_receives_the_required_level(self, tmp_path):
        body = (
            "request = read_request()\n"
            "send(request['result_fd'], handshake() + "
            "result(value=request['required']))\n"
        )
        result = _run_fake(tmp_path, body, read_request=False)
        assert result.value == IsolationLevel.BOUNDED.value


def _supported() -> confinement.ConfinementSupport:
    return confinement.assess_support("x86_64", 4, True)


@linux_only
class TestAnIsolatedChildThatCannotConfineItself:
    def test_its_refusal_is_sandbox_unavailable_with_its_reason(
        self, tmp_path, spawned
    ):
        body = (
            "send(fd, result('isolation_failed', "
            "text='Landlock ABI 2 is below the required 4.'))\n"
            "sys.exit(71)\n"
        )
        script = tmp_path / "refusing_worker.py"
        script.write_text(
            f"PROTOCOL = {protocol.PROTOCOL_VERSION}\n"
            + _FAKE_PRELUDE
            + _READ_REQUEST
            + body,
            encoding="ascii",
        )
        runner = BoundedRunner(str(script), isolation_probe=_supported)
        with pytest.raises(SandboxUnavailableError) as caught:
            runner.run(
                _entry("echo"),
                {"value": 1},
                ComputeBounds(wall_seconds=PATIENCE_SECONDS),
                required=IsolationLevel.ISOLATED,
            )
        assert not isinstance(caught.value, SandboxWorkerError)
        assert caught.value.required is IsolationLevel.ISOLATED
        assert caught.value.available == frozenset({IsolationLevel.BOUNDED})
        assert "Landlock ABI 2 is below the required 4." in str(caught.value)
        assert len(spawned) == 1
        assert _wait_group_gone(spawned[0].pid) == []

    def test_the_same_status_after_the_handshake_stays_a_failed_child(self, tmp_path):
        body = (
            "send(fd, handshake(isolation='isolated') + "
            "result('isolation_failed', text='forged'))\n"
            "sys.exit(71)\n"
        )
        script = tmp_path / "late_worker.py"
        script.write_text(
            f"PROTOCOL = {protocol.PROTOCOL_VERSION}\n"
            + _FAKE_PRELUDE
            + _READ_REQUEST
            + body,
            encoding="ascii",
        )
        runner = BoundedRunner(str(script), isolation_probe=_supported)
        with pytest.raises(SandboxWorkerError, match="isolation_failed"):
            runner.run(
                _entry("echo"),
                {"value": 1},
                ComputeBounds(wall_seconds=PATIENCE_SECONDS),
                required=IsolationLevel.ISOLATED,
            )


@linux_only
class TestAChildThatCannotSealItsDescriptors:
    """seal_failed before the handshake is the host's answer at every level."""

    def _script(self, tmp_path: Path, body: str) -> str:
        script = tmp_path / "unsealed_worker.py"
        script.write_text(
            f"PROTOCOL = {protocol.PROTOCOL_VERSION}\n"
            + _FAKE_PRELUDE
            + _READ_REQUEST
            + body,
            encoding="ascii",
        )
        return str(script)

    @pytest.mark.parametrize("required", list(IsolationLevel))
    def test_its_refusal_is_sandbox_unavailable_with_no_level_available(
        self, tmp_path, spawned, required
    ):
        code = protocol.EXIT_CODES[protocol.STATUS_SEAL_FAILED]
        body = (
            "send(fd, result('seal_failed', "
            "text='No descriptor above 2 could be marked close-on-exec.'))\n"
            f"sys.exit({code})\n"
        )
        runner = BoundedRunner(self._script(tmp_path, body), isolation_probe=_supported)
        with pytest.raises(SandboxUnavailableError) as caught:
            runner.run(
                _entry("echo"),
                {"value": 1},
                ComputeBounds(wall_seconds=PATIENCE_SECONDS),
                required=required,
            )
        assert not isinstance(caught.value, SandboxWorkerError)
        assert caught.value.required is required
        assert caught.value.available == frozenset()
        assert "close-on-exec" in str(caught.value)
        assert "No descriptor above 2 could be marked" in str(caught.value)
        assert len(spawned) == 1
        assert _wait_group_gone(spawned[0].pid) == []

    def test_the_same_status_after_the_handshake_stays_a_failed_child(self, tmp_path):
        code = protocol.EXIT_CODES[protocol.STATUS_SEAL_FAILED]
        body = (
            "send(fd, handshake() + result('seal_failed', text='forged'))\n"
            f"sys.exit({code})\n"
        )
        runner = BoundedRunner(self._script(tmp_path, body), isolation_probe=_supported)
        with pytest.raises(SandboxWorkerError, match="seal_failed"):
            runner.run(
                _entry("echo"),
                {"value": 1},
                ComputeBounds(wall_seconds=PATIENCE_SECONDS),
            )


_REPORT_REQUEST_AND_SETTINGS = """
request = read_request()
path = os.environ.get("FAIR_LLM_SETTINGS", "")
text = open(path).read() if path else ""
send(request["result_fd"], handshake(isolation=request["required"]) + result(value={
    "origins": request["origins"],
    "grants": request["grants"],
    "environ": sorted(os.environ),
    "settings_path": path,
    "settings": text,
    "cwd": os.getcwd(),
}))
"""


def _report(
    tmp_path: Path,
    entry_point: str,
    arguments: dict[str, Any],
    required: IsolationLevel,
) -> dict[str, Any]:
    script = tmp_path / "reporting_worker.py"
    script.write_text(
        f"PROTOCOL = {protocol.PROTOCOL_VERSION}\n"
        + _FAKE_PRELUDE
        + _REPORT_REQUEST_AND_SETTINGS,
        encoding="ascii",
    )
    runner = BoundedRunner(str(script), isolation_probe=_supported)
    result = runner.run(
        entry_point,
        arguments,
        ComputeBounds(wall_seconds=PATIENCE_SECONDS),
        required=required,
    )
    assert isinstance(result.value, dict)
    return result.value


@linux_only
class TestWhatAnIsolatedRequestCarries:
    def test_a_bounded_request_carries_no_origins_and_no_settings(self, tmp_path):
        seen = _report(tmp_path, _entry("echo"), {"value": 1}, IsolationLevel.BOUNDED)
        assert seen["origins"] == {"read_dirs": [], "read_files": [], "list_dirs": []}
        assert "FAIR_LLM_SETTINGS" not in seen["environ"]

    def test_an_isolated_request_names_a_key_free_settings_file_in_the_work_dir(
        self, tmp_path, monkeypatch
    ):
        monkeypatch.setattr(
            config_mod.settings.api_keys, "openai_api_key", "sk-runner-sentinel"
        )
        seen = _report(tmp_path, _entry("echo"), {"value": 1}, IsolationLevel.ISOLATED)
        settings_path = Path(seen["settings_path"])
        assert settings_path.parent.parent == Path(seen["cwd"])
        document = json.loads(seen["settings"])
        assert document == json.loads(bounded_runner._child_settings_text())
        assert "sk-runner-sentinel" not in seen["settings"]
        assert "FAIR_LLM_SETTINGS" in seen["environ"]

    def test_fairlibs_own_entry_point_names_its_package_and_the_enclosing_names(
        self, tmp_path
    ):
        seen = _report(tmp_path, _entry("echo"), {"value": 1}, IsolationLevel.ISOLATED)
        package = Path(confinement.FAIRLIB_ROOT)
        origins = seen["origins"]
        assert origins["read_dirs"] == [str(package / "modules" / "security")]
        # fairlib.modules is a namespace package: it has no __init__ file.
        assert origins["read_files"] == [str(package / "__init__.py")]
        assert origins["list_dirs"] == [
            str(package),
            str(package / "modules"),
            str(package.parent),
        ]

    def test_a_tool_dispatch_names_the_tool_class_module_as_well(
        self, tmp_path, monkeypatch
    ):
        project = tmp_path / "project"
        project.mkdir()
        (project / "runner_origin_tool.py").write_text("VALUE = 1\n")
        monkeypatch.syspath_prepend(str(project))
        importlib.invalidate_caches()
        seen = _report(
            tmp_path,
            BOUNDED_TOOL_ENTRY_POINT,
            {
                "tool": "runner_origin_tool:SomeTool",
                "construction": {},
                "tool_input": {},
            },
            IsolationLevel.ISOLATED,
        )
        origins = seen["origins"]
        assert str(project / "runner_origin_tool.py") in origins["read_files"]
        assert str(project) in origins["list_dirs"]
        assert str(project) not in origins["read_dirs"]
        sys.modules.pop("runner_origin_tool", None)

    def test_a_tool_dispatch_without_a_class_path_is_refused_before_any_spawn(
        self, spawned
    ):
        runner = BoundedRunner(isolation_probe=_supported)
        with pytest.raises(SandboxWorkerError, match="ClassName"):
            runner.run(
                BOUNDED_TOOL_ENTRY_POINT,
                {"tool": 7, "construction": {}, "tool_input": {}},
                ComputeBounds(),
                required=IsolationLevel.ISOLATED,
            )
        assert spawned == []


class TestOriginRules:
    """What the parent lets an isolated child read of the modules it runs."""

    @pytest.fixture
    def project(self, tmp_path, monkeypatch) -> Path:
        root = tmp_path / "project"
        root.mkdir()
        monkeypatch.syspath_prepend(str(root))
        yield root
        for name in list(sys.modules):
            if name.split(".")[0] in {"origin_plain", "origin_pkg"}:
                sys.modules.pop(name, None)

    def test_a_plain_top_level_module_is_its_file_and_its_directory_names(
        self, project
    ):
        (project / "origin_plain.py").write_text("")
        importlib.invalidate_caches()
        rules = bounded_runner._origin_rules(["origin_plain"], "test")
        assert rules == {
            "read_dirs": (),
            "read_files": (str(project / "origin_plain.py"),),
            "list_dirs": (str(project),),
        }

    def test_a_module_two_packages_down_is_its_package_and_the_enclosing_names(
        self, project
    ):
        sub = project / "origin_pkg" / "sub"
        sub.mkdir(parents=True)
        (project / "origin_pkg" / "__init__.py").write_text("")
        (sub / "__init__.py").write_text("")
        (sub / "mod.py").write_text("")
        importlib.invalidate_caches()
        rules = bounded_runner._origin_rules(["origin_pkg.sub.mod"], "test")
        assert rules == {
            "read_dirs": (str(sub),),
            "read_files": (str(project / "origin_pkg" / "__init__.py"),),
            "list_dirs": (str(project / "origin_pkg"), str(project)),
        }

    def test_a_package_itself_is_its_directory(self, project):
        (project / "origin_pkg").mkdir()
        (project / "origin_pkg" / "__init__.py").write_text("")
        importlib.invalidate_caches()
        rules = bounded_runner._origin_rules(["origin_pkg"], "test")
        assert rules == {
            "read_dirs": (str(project / "origin_pkg"),),
            "read_files": (),
            "list_dirs": (str(project),),
        }

    def test_a_module_that_cannot_be_found_is_refused(self):
        with pytest.raises(SandboxWorkerError, match="cannot be found"):
            bounded_runner._origin_rules(["origin_nowhere_to_be_found"], "test")


_WRITER = "fairlib.modules.action.tools.builtin_tools.write_file:WriteFileTool"
_READER = "fairlib.modules.security.sandbox_selftest:SelftestTool"


@pytest.fixture
def writer_imported() -> None:
    """Import the writer tool's module, as the parent has when it builds a request.

    The runner reads a dispatch's side effect from the tool class already
    imported, so a writer dispatch whose module is not imported reads as a
    reading one.
    """
    importlib.import_module(_WRITER.partition(":")[0])


def _carrying(tool: str, *prefixes: str) -> dict[str, Any]:
    return {
        "tool": tool,
        "construction": {},
        "tool_input": {},
        "capability_bag": {
            "tools": [],
            "path_prefixes": sorted(prefixes),
            "hosts": [],
            "models": [],
        },
    }


@pytest.fixture
def grant_tree(tmp_path: Path) -> Path:
    root = (tmp_path / "grants").resolve()
    (root / "dir").mkdir(parents=True)
    (root / "file.txt").write_text("x")
    return root


@linux_only
class TestTheBagsPathGrantsAtTheIsolatedLevel:
    def test_a_read_only_tool_gets_read_rules_on_its_grants(self, tmp_path, grant_tree):
        seen = _report(
            tmp_path,
            BOUNDED_TOOL_ENTRY_POINT,
            _carrying(_READER, str(grant_tree / "dir"), str(grant_tree / "file.txt")),
            IsolationLevel.ISOLATED,
        )
        assert seen["grants"] == {
            "read_dirs": [str(grant_tree / "dir")],
            "read_files": [str(grant_tree / "file.txt")],
            "write_dirs": [],
            "write_files": [],
        }

    @pytest.mark.usefixtures("writer_imported")
    def test_a_mutating_tool_gets_write_rules_on_its_grants(self, tmp_path, grant_tree):
        # The runner reads the side effect from the class the parent already
        # imported to dispatch it, so this test imports it the same way.
        seen = _report(
            tmp_path,
            BOUNDED_TOOL_ENTRY_POINT,
            _carrying(_WRITER, str(grant_tree / "dir"), str(grant_tree / "file.txt")),
            IsolationLevel.ISOLATED,
        )
        assert seen["grants"] == {
            "read_dirs": [],
            "read_files": [],
            "write_dirs": [str(grant_tree / "dir")],
            "write_files": [str(grant_tree / "file.txt")],
        }

    def test_a_bounded_run_carries_no_path_rules(self, tmp_path, grant_tree):
        seen = _report(
            tmp_path,
            BOUNDED_TOOL_ENTRY_POINT,
            _carrying(_READER, str(grant_tree / "dir")),
            IsolationLevel.BOUNDED,
        )
        assert seen["grants"] == {
            "read_dirs": [],
            "read_files": [],
            "write_dirs": [],
            "write_files": [],
        }

    def test_a_grant_that_does_not_exist_is_refused_before_any_spawn(
        self, tmp_path, grant_tree, spawned, work_root
    ):
        missing = grant_tree / "not-yet" / "made"
        runner = BoundedRunner(isolation_probe=_supported)
        with pytest.raises(ConfigurationError) as info:
            runner.run(
                BOUNDED_TOOL_ENTRY_POINT,
                _carrying(_READER, str(missing)),
                ComputeBounds(wall_seconds=PATIENCE_SECONDS),
                required=IsolationLevel.ISOLATED,
            )
        assert str(missing) in str(info.value)
        assert not isinstance(info.value, SandboxUnavailableError)
        assert spawned == []
        assert not missing.exists() and not missing.parent.exists()
        assert list(work_root.path.iterdir()) == []

    @pytest.mark.parametrize(
        "carried",
        [
            "not a bag",
            {"tools": [], "hosts": [], "models": []},
            {"tools": [], "path_prefixes": ["relative"], "hosts": [], "models": []},
            {"tools": [], "path_prefixes": [7], "hosts": [], "models": []},
        ],
    )
    def test_a_carried_bag_of_the_wrong_shape_is_refused_before_any_spawn(
        self, carried, spawned
    ):
        arguments = _carrying(_READER)
        arguments["capability_bag"] = carried
        runner = BoundedRunner(isolation_probe=_supported)
        with pytest.raises(SandboxWorkerError, match="capability bag"):
            runner.run(
                BOUNDED_TOOL_ENTRY_POINT,
                arguments,
                ComputeBounds(wall_seconds=PATIENCE_SECONDS),
                required=IsolationLevel.ISOLATED,
            )
        assert spawned == []


def _spawn_many(count: int) -> dict[str, Any]:
    return {
        "count": count,
        "ignore_sigterm": False,
        "hold_stdout": False,
        "seconds": 2.0,
        "linger": False,
        "pid_file": "",
    }


@linux_only
class TestTheTaskBoundIsRefusedWithoutAScope:
    """No user systemd session, no task bound: refused before anything starts."""

    def test_no_runtime_directory_is_a_refusal_naming_the_bound(
        self, spawned, monkeypatch
    ):
        monkeypatch.delenv("XDG_RUNTIME_DIR", raising=False)
        with pytest.raises(SandboxUnavailableError, match="max_tasks") as caught:
            _run("echo", {"value": 1}, ComputeBounds(max_tasks=8))
        assert "XDG_RUNTIME_DIR" in str(caught.value)
        assert caught.value.required is IsolationLevel.BOUNDED
        assert caught.value.available == frozenset()
        assert spawned == []

    def test_a_runtime_directory_with_no_bus_is_a_refusal(
        self, spawned, monkeypatch, tmp_path
    ):
        monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path))
        with pytest.raises(SandboxUnavailableError, match="bus"):
            _run("echo", {"value": 1}, ComputeBounds(max_tasks=8))
        assert spawned == []

    def test_no_systemd_run_on_the_fixed_path_is_a_refusal(
        self, spawned, monkeypatch, tmp_path
    ):
        monkeypatch.setattr(bounded_runner, "_LAUNCHER_DIRECTORIES", (str(tmp_path),))
        with pytest.raises(SandboxUnavailableError, match="systemd-run"):
            _run("echo", {"value": 1}, ComputeBounds(max_tasks=8))
        assert spawned == []

    def test_a_relative_runtime_directory_is_a_refusal(self, spawned, monkeypatch):
        monkeypatch.setenv("XDG_RUNTIME_DIR", "run/user")
        with pytest.raises(SandboxUnavailableError, match="XDG_RUNTIME_DIR"):
            _run("echo", {"value": 1}, ComputeBounds(max_tasks=8))
        assert spawned == []

    def test_without_a_task_bound_no_scope_is_asked_for(self, spawned, monkeypatch):
        monkeypatch.delenv("XDG_RUNTIME_DIR", raising=False)
        assert _run("echo", {"value": 1}).value == 1
        assert spawned[0].args[0] == sys.executable
        assert "XDG_RUNTIME_DIR" not in str(spawned[0].args)


@linux_only
@task_scope_only
class TestTheTaskBound:
    def test_the_child_starts_under_an_absolute_systemd_run_scope(self, spawned):
        result = _run("echo", {"value": 7}, ComputeBounds(max_tasks=16))
        assert result.value == 7
        argv = list(spawned[0].args)
        assert os.path.isabs(argv[0]) and os.path.basename(argv[0]) == "systemd-run"
        assert argv[1:4] == ["--user", "--scope", "--collect"]
        assert "TasksMax=16" in argv
        assert not any(item.startswith("RuntimeMaxSec=") for item in argv)
        assert argv[argv.index("--") + 1 :][:2] == [sys.executable, "-I"]

    def test_a_wall_bound_gives_the_scope_a_runtime_past_the_parents_deadline(
        self, spawned, compute
    ):
        compute(kill_grace_seconds=0.5)
        _run("echo", {"value": 1}, ComputeBounds(max_tasks=16, wall_seconds=30.0))
        argv = list(spawned[0].args)
        assert "RuntimeMaxSec=30500000us" in argv
        assert "TimeoutStopSec=500000us" in argv

    def test_the_leader_keeps_its_own_session_and_group(self):
        result = _run("report_environment", bounds=ComputeBounds(max_tasks=16))
        seen = result.value
        assert isinstance(seen, dict)
        assert seen["pid"] == seen["pgid"] == seen["sid"]
        assert "XDG_RUNTIME_DIR" not in seen["environ_keys"]

    def test_some_fork_past_the_cap_fails_in_the_child(self):
        # The cap counts threads as well as processes, so where exactly the
        # first fork fails is not pinned; that one does, and the run ends.
        result = _run(
            "spawn_children",
            _spawn_many(16),
            ComputeBounds(max_tasks=4, wall_seconds=PATIENCE_SECONDS),
        )
        assert not result.completed
        assert result.raised is not None
        assert result.raised.type_name == "BlockingIOError"

    def test_forks_within_the_cap_complete(self):
        result = _run(
            "spawn_children",
            _spawn_many(2),
            ComputeBounds(max_tasks=64, wall_seconds=PATIENCE_SECONDS),
        )
        assert result.completed

    @supported_host_only
    def test_the_cap_holds_at_the_isolated_level(self):
        result = _run(
            "spawn_children",
            _spawn_many(16),
            ComputeBounds(max_tasks=4, wall_seconds=PATIENCE_SECONDS),
            required=IsolationLevel.ISOLATED,
        )
        assert result.raised is not None
        assert result.raised.type_name == "BlockingIOError"
        assert result.isolation is IsolationLevel.ISOLATED

    def test_the_scopes_runtime_stop_is_the_wall_bound(self, monkeypatch):
        """With the parent's deadline and the child's timer both gone, the scope ends it."""
        monkeypatch.setattr(bounded_runner._Run, "_deadline", lambda self: None)
        started = time.monotonic()
        with pytest.raises(ResourceBoundExceededError) as caught:
            _run(
                "sleep",
                {"seconds": PATIENCE_SECONDS, "disarm_backstop": True},
                ComputeBounds(max_tasks=16, wall_seconds=1.0),
            )
        assert caught.value.bound is Bound.WALL
        assert time.monotonic() - started < PATIENCE_SECONDS / 2

    def test_a_sigterm_before_the_wall_is_not_the_wall_bound(self):
        with pytest.raises(SandboxWorkerError, match="SIGTERM"):
            _run(
                "kill_self",
                {"signal_number": int(signal.SIGTERM)},
                ComputeBounds(max_tasks=16, wall_seconds=PATIENCE_SECONDS),
            )

    def test_a_handshake_that_does_not_attest_the_task_limit_is_refused(self, tmp_path):
        body = "send(fd, handshake() + result(value=1))\n"
        with pytest.raises(SandboxWorkerError, match="task limit"):
            _run_fake(tmp_path, body, ComputeBounds(max_tasks=16))

    def test_a_task_limit_wider_than_the_bound_is_refused(self, tmp_path):
        body = "send(fd, handshake(tasks_max=64) + result(value=1))\n"
        with pytest.raises(SandboxWorkerError, match="task limit"):
            _run_fake(tmp_path, body, ComputeBounds(max_tasks=16))

    def test_the_audit_line_names_the_task_bound(self, caplog):
        caplog.set_level(logging.INFO, logger=bounded_runner.__name__)
        _run("echo", {"value": 1}, ComputeBounds(max_tasks=16))
        (record,) = [r for r in caplog.records if r.name == bounded_runner.__name__]
        assert "tasks=16" in record.getMessage()


def _fake_launcher(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, stderr: str, status: int
) -> None:
    """Start every scoped run through a script that writes stderr and exits, as a
    launcher that could not reach the user's service manager does."""
    launcher = tmp_path / "systemd-run"
    launcher.write_text(
        f"#!/bin/sh\nprintf '%s\\n' {stderr!r} >&2\nexit {status}\n",
        encoding="ascii",
    )
    launcher.chmod(0o700)
    monkeypatch.setattr(
        bounded_runner,
        "_task_scope",
        lambda: bounded_runner._TaskScope(str(launcher), str(tmp_path)),
    )


@linux_only
class TestAScopeThatDidNotStart:
    """The service manager can go away between the probe and the spawn."""

    def test_the_launchers_own_failure_is_a_refusal_naming_the_bound(
        self, monkeypatch, tmp_path
    ):
        _fake_launcher(
            monkeypatch,
            tmp_path,
            "Failed to connect to bus: No such file or directory",
            1,
        )
        with pytest.raises(SandboxUnavailableError, match="max_tasks") as caught:
            _run("echo", {"value": 1}, ComputeBounds(max_tasks=8))
        assert "Failed to connect to bus" in str(caught.value)
        assert caught.value.required is IsolationLevel.BOUNDED
        assert caught.value.available == frozenset()

    def test_a_no_frame_exit_1_with_any_stderr_is_the_launcher_refusal_quoting_stderr(
        self, monkeypatch, tmp_path
    ):
        """Exit 1 before the handshake is never a controlled child result."""
        _fake_launcher(
            monkeypatch,
            tmp_path,
            "Traceback (most recent call last):\nImportError: no module named x",
            1,
        )
        with pytest.raises(SandboxUnavailableError, match="systemd-run") as caught:
            _run("echo", {"value": 1}, ComputeBounds(max_tasks=8))
        assert "Traceback (most recent call last):" in str(caught.value)
        assert "ImportError: no module named x" in str(caught.value)
        assert caught.value.required is IsolationLevel.BOUNDED

    def test_a_launcher_refusal_quotes_a_long_stderr_bounded(
        self, monkeypatch, tmp_path
    ):
        stderr = "Failed to start: " + "x" * 5000 + " the last words"
        _fake_launcher(monkeypatch, tmp_path, stderr, 1)
        with pytest.raises(SandboxUnavailableError) as caught:
            _run("echo", {"value": 1}, ComputeBounds(max_tasks=8))
        message = str(caught.value)
        assert "the last words" in message
        assert "x" * 1000 not in message
        assert len(message) < 2000

    def test_the_launchers_text_with_another_status_is_a_failed_child(
        self, monkeypatch, tmp_path
    ):
        _fake_launcher(monkeypatch, tmp_path, "Failed to do something", 3)
        with pytest.raises(SandboxWorkerError, match="wrote no reply"):
            _run("echo", {"value": 1}, ComputeBounds(max_tasks=8))


class TestTheTaskScopeSkipGuard:
    def test_a_host_that_can_start_a_scope_never_skips_the_task_bound_tests(self):
        """Fails when this host plainly starts a user scope but the probe says no."""
        launcher = shutil.which("systemd-run")
        if launcher is None or not sys.platform.startswith("linux"):
            return
        try:
            started = subprocess.run(
                [
                    launcher,
                    "--user",
                    "--scope",
                    "--collect",
                    "--quiet",
                    "-p",
                    "TasksMax=8",
                    "--",
                    "true",
                ],
                capture_output=True,
                timeout=PATIENCE_SECONDS,
                check=False,
            )
        except (OSError, subprocess.TimeoutExpired):
            return
        pids = Path("/sys/fs/cgroup/user.slice") / f"user-{os.getuid()}.slice"
        controllers = pids / f"user@{os.getuid()}.service" / "cgroup.controllers"
        try:
            delegated = "pids" in controllers.read_text().split()
        except OSError:
            delegated = False
        if started.returncode == 0 and delegated:
            assert not isinstance(bounded_runner._task_scope(), str), (
                "this host starts a user scope with a task bound, yet the task "
                f"bound tests would skip: {bounded_runner._task_scope()}"
            )


def _isolated_fake(tmp_path: Path, body: str) -> BoundedRunner:
    script = tmp_path / "isolated_fake_worker.py"
    script.write_text(
        f"PROTOCOL = {protocol.PROTOCOL_VERSION}\n"
        + _FAKE_PRELUDE
        + _READ_REQUEST
        + body,
        encoding="ascii",
    )
    return BoundedRunner(str(script), isolation_probe=_supported)


@linux_only
class TestAFailureThatIsNotTheConfinement:
    def test_a_bound_the_child_could_not_apply_is_a_failed_child(
        self, tmp_path, spawned
    ):
        """Only the confinement steps say the host cannot isolate; this is not one."""
        runner = _isolated_fake(
            tmp_path,
            "send(fd, result('confinement_failed', "
            "text='The liveness watch could not be armed.'))\n"
            "sys.exit(69)\n",
        )
        with pytest.raises(SandboxWorkerError) as caught:
            runner.run(
                _entry("echo"),
                {"value": 1},
                ComputeBounds(wall_seconds=PATIENCE_SECONDS),
                required=IsolationLevel.ISOLATED,
            )
        assert not isinstance(caught.value, SandboxUnavailableError)
        assert "liveness watch" in str(caught.value)
        assert _wait_group_gone(spawned[0].pid) == []

    def test_memory_exhausted_before_the_handshake_is_the_memory_bound(self, tmp_path):
        runner = _isolated_fake(
            tmp_path,
            "send(fd, result('memory', text='out of memory'))\nsys.exit(68)\n",
        )
        with pytest.raises(ResourceBoundExceededError) as caught:
            runner.run(
                _entry("echo"),
                {"value": 1},
                ComputeBounds(memory_bytes=1 << 24, wall_seconds=PATIENCE_SECONDS),
                required=IsolationLevel.ISOLATED,
            )
        assert caught.value.bound is Bound.MEMORY


@linux_only
@supported_host_only
class TestAnIsolatedRunUnderASmallMemoryBound:
    """Exhaustion before the handshake is never taken for a host that cannot isolate."""

    @pytest.mark.parametrize("mebibytes", [2, 8, 16, 28])
    def test_exhaustion_before_the_handshake_is_the_bound_or_a_failed_child(
        self, spawned, mebibytes
    ):
        # The memory bound is headroom above what the child already maps, so
        # where it runs out depends on the allocator: loading the confinement
        # (the memory bound) or mapping the watchdog thread's stack (a failed
        # child that names the watchdog). Neither is ever a refusal of the
        # isolated level.
        with pytest.raises((SandboxWorkerError, ResourceBoundExceededError)) as caught:
            _run(
                "echo",
                {"value": 1},
                ComputeBounds(
                    memory_bytes=mebibytes << 20, wall_seconds=PATIENCE_SECONDS
                ),
                required=IsolationLevel.ISOLATED,
            )
        assert not isinstance(caught.value, SandboxUnavailableError)
        if isinstance(caught.value, ResourceBoundExceededError):
            assert caught.value.bound is Bound.MEMORY
        else:
            assert "liveness watch" in str(caught.value)


@linux_only
class TestAHandshakeBelowTheRequiredLevel:
    @pytest.mark.parametrize("claimed", ["bounded", "none", None])
    def test_an_isolated_run_refuses_a_weaker_handshake(
        self, tmp_path, spawned, claimed
    ):
        runner = _isolated_fake(
            tmp_path,
            f"send(fd, handshake(isolation={claimed!r}) + result(value=1))\n"
            "sys.exit(0)\n",
        )
        with pytest.raises(SandboxWorkerError, match="satisfies isolated"):
            runner.run(
                _entry("echo"),
                {"value": 1},
                ComputeBounds(wall_seconds=PATIENCE_SECONDS),
                required=IsolationLevel.ISOLATED,
            )
        assert len(spawned) == 1
        assert _wait_group_gone(spawned[0].pid) == []

    @pytest.mark.parametrize("claimed", ["bounded", "none", None, 3])
    def test_the_reader_refuses_a_weaker_level(self, claimed):
        reader = bounded_io.ReplyReader(
            "m:f", ComputeBounds(), IsolationLevel.ISOLATED, 200, 42
        )
        frame = {
            "frame": "handshake",
            "protocol": protocol.PROTOCOL_VERSION,
            "isolation": claimed,
            "pid": 42,
            "group_leader": True,
        }
        with pytest.raises(SandboxWorkerError, match="satisfies isolated"):
            reader.handshake(frame)
        frame["isolation"] = "isolated"
        assert reader.handshake(frame) is IsolationLevel.ISOLATED


def _attesting(**fields: Any) -> dict[str, Any]:
    frame: dict[str, Any] = {
        "frame": "handshake",
        "protocol": protocol.PROTOCOL_VERSION,
        "isolation": "bounded",
        "pid": 42,
        "group_leader": True,
    }
    frame.update(fields)
    return frame


class TestTheLimitsAHandshakeAttests:
    """The parent believes a bound only when the handshake attests one within it."""

    def _reader(self, bounds: ComputeBounds) -> bounded_io.ReplyReader:
        return bounded_io.ReplyReader("m:f", bounds, IsolationLevel.BOUNDED, 200, 42)

    @pytest.mark.parametrize("tasks_max", [0, -1, 17, None, "8"])
    def test_a_task_limit_of_none_or_zero_or_past_the_bound_is_refused(self, tasks_max):
        reader = self._reader(ComputeBounds(max_tasks=16))
        with pytest.raises(SandboxWorkerError, match="task limit"):
            reader.handshake(_attesting(tasks_max=tasks_max))

    @pytest.mark.parametrize("tasks_max", [1, 16])
    def test_a_task_limit_within_the_bound_is_believed(self, tasks_max):
        reader = self._reader(ComputeBounds(max_tasks=16))
        assert reader.handshake(_attesting(tasks_max=tasks_max)) is (
            IsolationLevel.BOUNDED
        )

    @pytest.mark.parametrize("address_space", [(64 << 20) + 1, 1 << 40, None, -1])
    def test_an_address_space_wider_than_the_memory_bound_is_refused(
        self, address_space
    ):
        reader = self._reader(
            ComputeBounds(memory_bytes=64 << 20, wall_seconds=PATIENCE_SECONDS)
        )
        with pytest.raises(SandboxWorkerError, match="address-space limit"):
            reader.handshake(_attesting(address_space_bytes=address_space))

    def test_an_address_space_at_the_memory_bound_is_believed(self):
        reader = self._reader(
            ComputeBounds(memory_bytes=64 << 20, wall_seconds=PATIENCE_SECONDS)
        )
        frame = _attesting(address_space_bytes=64 << 20)
        assert reader.handshake(frame) is IsolationLevel.BOUNDED


@linux_only
class TestTheScratchDirectory:
    def test_home_tmpdir_and_the_plot_cache_are_a_subdirectory_of_the_work_dir(self):
        report = _run("report_environment").value
        assert isinstance(report, dict)
        scratch = os.path.join(report["cwd"], ".cache")
        assert report["scratch"] == {
            "HOME": scratch,
            "TMPDIR": scratch,
            "MPLCONFIGDIR": scratch,
        }


class TestWhichRunsCollectFiles:
    def test_a_tool_dispatch_collects_none_and_every_other_run_does(self):
        assert bounded_runner._collects_artifacts(BOUNDED_TOOL_ENTRY_POINT) is False
        assert bounded_runner._collects_artifacts(_entry("echo")) is True
        assert bounded_runner._collects_artifacts(
            "fairlib.modules.security.code_run:run_code"
        )


@linux_only
class TestAToolDispatchLeavesFilesBehind:
    def _dispatch(self, command: str) -> BoundedResult:
        from fairlib.core.interfaces.security import bounded_tool_request
        from fairlib.core.types import StringInput
        from fairlib.modules.security.sandbox_selftest import SelftestTool

        return BoundedRunner().run(
            BOUNDED_TOOL_ENTRY_POINT,
            bounded_tool_request(
                SelftestTool(), StringInput(input=command), call_context(SelftestTool())
            ),
            ComputeBounds(wall_seconds=PATIENCE_SECONDS),
        )

    def test_the_files_a_tool_writes_do_not_come_back(self):
        result = self._dispatch("write:100")
        assert result.completed, result.raised
        assert dict(result.artifacts) == {}

    def test_more_than_the_artifact_ceiling_does_not_fail_the_dispatch(self):
        size = protocol.ARTIFACT_BYTES_CEILING + (1 << 20)
        result = self._dispatch(f"write:{size}")
        assert result.completed, result.raised
        assert result.value == {"result": f"wrote {size}"}


@linux_only
class TestTheArtifactCeilingThroughARealChild:
    def test_a_run_that_returns_over_the_ceiling_is_refused_not_cut(self):
        size = protocol.ARTIFACT_BYTES_CEILING + (1 << 20)
        with pytest.raises(SandboxWorkerError, match="not_serializable"):
            _run(
                "write_file",
                {"size": size},
                ComputeBounds(wall_seconds=PATIENCE_SECONDS),
            )


class TestTheNodeCeilingOfAReply:
    def test_a_reply_that_would_expand_past_the_node_ceiling_is_refused(
        self, monkeypatch
    ):
        monkeypatch.setattr(bounded_io, "MAX_REPLY_NODES", 64)
        frame = protocol.encode_frame(
            {"frame": "result", "value": [[] for _ in range(200)]}
        )
        assert frame is not None
        read_end, write_end = os.pipe()
        try:
            os.set_blocking(read_end, False)
            os.write(write_end, frame)
            os.close(write_end)
            pump = ReplyPump(read_end, 0)
            pump.drain()
            pump.finish()
            assert pump.problem is not None and "too_complex" in pump.problem
        finally:
            os.close(read_end)

    def test_the_ceiling_leaves_room_for_every_shipped_reply(self):
        assert bounded_io.MAX_REPLY_NODES >= 1 << 20


def _deep_tree(root: Path, depth: int, name: str = "d") -> None:
    """Nest depth directories under root, each opened by descriptor, never by path."""
    fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY)
    try:
        for level in range(depth):
            os.mkdir(name, dir_fd=fd)
            if level % 100 == 0:
                os.close(os.open("file", os.O_WRONLY | os.O_CREAT, dir_fd=fd))
            inner = os.open(name, os.O_RDONLY | os.O_DIRECTORY, dir_fd=fd)
            os.close(fd)
            fd = inner
        os.symlink(str(root.parent), "up", dir_fd=fd)
    finally:
        os.close(fd)


def _scrub(path: Path) -> None:
    """Remove a tree of any depth without the remover under test and without recursion.

    It walks down by relative chdir, one short name at a time, keeping the
    names it took on a list, so pytest never meets a tree its own recursive
    removal cannot take apart.
    """
    if not os.path.lexists(path):
        return
    saved = os.open(".", os.O_RDONLY | os.O_DIRECTORY)
    names: list[str] = []
    try:
        os.chmod(path, 0o700)
        os.chdir(path)
        while True:
            with os.scandir(".") as listing:
                entries = [(e.name, e.is_dir(follow_symlinks=False)) for e in listing]
            for name, is_directory in entries:
                if not is_directory:
                    os.unlink(name)
            directories = [name for name, is_directory in entries if is_directory]
            if directories:
                os.chmod(directories[0], 0o700)
                os.chdir(directories[0])
                names.append(directories[0])
                continue
            if not names:
                break
            os.chdir("..")
            os.rmdir(names.pop())
    finally:
        os.fchdir(saved)
        os.close(saved)
    os.rmdir(path)


@pytest.fixture
def scrubbed() -> Any:
    """Paths the test registers are scrubbed at teardown, whatever the test did."""
    paths: list[Path] = []
    yield paths
    for path in paths:
        if path.is_dir() and not path.is_symlink():
            for item in list(path.iterdir()) if path.name == "work" else [path]:
                _scrub(item)


@linux_only
class TestADeepWorkTreeIsRemoved:
    def test_a_tree_deeper_than_the_recursion_limit_is_removed(
        self, tmp_path, scrubbed
    ):
        top = tmp_path / "top"
        top.mkdir()
        scrubbed.append(top)
        _deep_tree(top, sys.getrecursionlimit() + 200)
        bounded_runner._remove_tree(str(top))
        assert not top.exists()
        assert tmp_path.exists()

    def test_a_tree_deeper_than_path_max_is_removed(self, tmp_path, scrubbed):
        top = tmp_path / "top"
        top.mkdir()
        scrubbed.append(top)
        _deep_tree(top, 2200, name="ab")
        bounded_runner._remove_tree(str(top))
        assert not top.exists()

    def test_locked_directories_are_opened_and_symlinks_never_followed(
        self, tmp_path, scrubbed
    ):
        outside = tmp_path / "outside"
        outside.mkdir()
        (outside / "kept").write_text("x")
        os.chmod(outside, 0o500)
        top = tmp_path / "top"
        scrubbed.append(top)
        (top / "a" / "b").mkdir(parents=True)
        (top / "a" / "b" / "file").write_text("x")
        os.symlink(str(outside), top / "a" / "link")
        os.chmod(top / "a" / "b", 0)
        os.chmod(top / "a", 0)
        try:
            bounded_runner._remove_tree(str(top))
            assert not top.exists()
            assert (outside / "kept").exists()
            assert os.stat(outside).st_mode & 0o777 == 0o500
        finally:
            os.chmod(outside, 0o700)

    @pytest.mark.parametrize("refusal", [NotImplementedError, ValueError])
    def test_a_c_library_without_a_no_follow_chmod_still_removes_the_tree(
        self, tmp_path, scrubbed, monkeypatch, refusal
    ):
        real_chmod = os.chmod
        plain = []

        def older_libc(path, mode, *, dir_fd=None, follow_symlinks=True):
            if not follow_symlinks:
                raise refusal("chmod: follow_symlinks unavailable on this platform")
            plain.append(path)
            real_chmod(path, mode, dir_fd=dir_fd)

        top = tmp_path / "top"
        scrubbed.append(top)
        (top / "a" / "b").mkdir(parents=True)
        (top / "a" / "b" / "file").write_text("x")
        (top / "open").mkdir()
        os.chmod(top / "a" / "b", 0)
        os.chmod(top / "a", 0)
        monkeypatch.setattr(bounded_runner.os, "chmod", older_libc)
        bounded_runner._remove_tree(str(top))
        assert not top.exists()
        assert "open" not in plain
        assert {"a", "b"} <= set(plain)

    def test_a_child_that_nests_past_the_recursion_limit_leaves_no_work_dir(
        self, tmp_path, work_root, scrubbed
    ):
        scrubbed.append(work_root.path)
        body = (
            f"for _ in range({sys.getrecursionlimit() + 200}):\n"
            "    os.mkdir('a')\n"
            "    os.chdir('a')\n"
            "send(fd, handshake() + result(value=1))\n"
        )
        assert _run_fake(tmp_path, body).value == 1
        assert list(work_root.path.iterdir()) == []

    def test_a_removal_that_raises_anything_is_a_problem_not_an_escape(
        self, monkeypatch, work_root
    ):
        def overflow(path: str) -> None:
            raise RecursionError("maximum recursion depth exceeded")

        work_root.expect_leak = True
        monkeypatch.setattr(bounded_runner, "_remove_tree", overflow)
        with pytest.raises(SandboxWorkerError, match="could not be removed"):
            _run("echo", {"value": 1})
        monkeypatch.undo()


_HARD_CORE_ZERO_SOURCE = """
import json, resource, sys
resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
from fairlib.core.sandbox import ComputeBounds, IsolationLevel
from fairlib.modules.security.bounded_runner import BoundedRunner
level = IsolationLevel(sys.argv[1])
result = BoundedRunner().run(
    "fairlib.modules.security.sandbox_selftest:report_environment",
    {},
    ComputeBounds(wall_seconds=30.0),
    required=level,
)
print(json.dumps({"isolation": result.isolation.value, "completed": result.completed,
                  "core": result.value["rlimits"]["core"]}))
"""


@linux_only
class TestAHostWithAHardCoreLimitOfZero:
    """A host that forbids core dumps outright still runs bounded children."""

    def _run_under_hard_zero(self, level: IsolationLevel) -> dict[str, Any]:
        completed = subprocess.run(
            [sys.executable, "-c", _HARD_CORE_ZERO_SOURCE, level.value],
            capture_output=True,
            text=True,
            timeout=PATIENCE_SECONDS * 2,
            check=False,
        )
        assert completed.returncode == 0, completed.stderr[-2000:]
        return json.loads(completed.stdout.strip().splitlines()[-1])

    def test_a_bounded_run_keeps_the_hosts_zero(self):
        seen = self._run_under_hard_zero(IsolationLevel.BOUNDED)
        assert seen == {"isolation": "bounded", "completed": True, "core": [0, 0]}

    @supported_host_only
    def test_an_isolated_run_keeps_the_hosts_zero(self):
        seen = self._run_under_hard_zero(IsolationLevel.ISOLATED)
        assert seen == {"isolation": "isolated", "completed": True, "core": [0, 0]}


# The host programs an isolated tool declares: looked up on a fixed search
# path, checked in this process, granted read and execute in the child.

_REPORT_ARGUMENTS_AND_PATH = """
request = read_request()
send(request["result_fd"], handshake(isolation=request["required"]) + result(value={
    "arguments": sorted(request["arguments"]),
    "grants": request["grants"],
    "path": os.environ.get("PATH"),
}))
"""


def _report_programs(
    tmp_path: Path,
    arguments: dict[str, Any],
    required: IsolationLevel,
    entry_point: str = BOUNDED_TOOL_ENTRY_POINT,
) -> dict[str, Any]:
    script = tmp_path / "program_reporting_worker.py"
    script.write_text(
        f"PROTOCOL = {protocol.PROTOCOL_VERSION}\n"
        + _FAKE_PRELUDE
        + _REPORT_ARGUMENTS_AND_PATH,
        encoding="ascii",
    )
    runner = BoundedRunner(str(script), isolation_probe=_supported)
    result = runner.run(
        entry_point,
        arguments,
        ComputeBounds(wall_seconds=PATIENCE_SECONDS),
        required=required,
    )
    assert isinstance(result.value, dict)
    return result.value


def _declaring(*names: Any) -> dict[str, Any]:
    return {
        "tool": _READER,
        "construction": {},
        "tool_input": {},
        "executables": list(names),
    }


_INTERPRETER = os.path.realpath(sys.executable)
_INTERPRETER_DIR = os.path.dirname(sys.executable)


def _script(path: Path, interpreter: str, mode: int = 0o755) -> Path:
    path.write_text(f"#!{interpreter}\nprint('hi')\n", encoding="ascii")
    path.chmod(mode)
    return path


def _elf(path: Path, loader: Optional[str], mode: int = 0o755) -> Path:
    """A minimal 64-bit little-endian ELF image, with a PT_INTERP naming loader or none."""
    import struct

    header_size, entry_size = 64, 56
    loader_bytes = b"" if loader is None else loader.encode() + b"\0"
    count = 0 if loader is None else 1
    ident = b"\x7fELF" + bytes([2, 1, 1]) + bytes(9)
    header = ident + struct.pack(
        "<HHIQQQIHHHHHH",
        2,
        62,
        1,
        0,
        header_size,
        0,
        0,
        header_size,
        entry_size,
        count,
        0,
        0,
        0,
    )
    body = b""
    if loader is not None:
        offset = header_size + entry_size
        body = struct.pack(
            "<IIQQQQQQ", 3, 4, offset, 0, 0, len(loader_bytes), len(loader_bytes), 1
        )
        body += loader_bytes
    path.write_bytes(header + body)
    path.chmod(mode)
    return path


@pytest.fixture
def search_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A search directory standing in for the fixed system ones."""
    found = (tmp_path / "search").resolve()
    found.mkdir()
    monkeypatch.setattr(bounded_runner, "_SEARCH_DIRECTORIES", (str(found),))
    return found


def _with_sh(directory: Path) -> str:
    """Link this host's sh into directory; return the file it resolves to."""
    host = shutil.which("sh", path="/usr/local/bin:/usr/bin:/bin")
    if host is None:
        pytest.skip("sh is not on the fixed search path of this host")
    (directory / "sh").symlink_to(os.path.realpath(host))
    return os.path.realpath(host)


def _loader() -> str:
    """The loader this host's own programs name, resolved, read apart from confinement."""
    return host_loader()


class _LoudList(list):
    """A list whose repr raises, as a hostile value's may."""

    def __repr__(self) -> str:
        raise RuntimeError("repr of the list")


class _LoudName(str):
    """A str whose repr raises, as a hostile value's may."""

    def __repr__(self) -> str:
        raise RuntimeError("repr of the name")


class TestTheProgramsAToolDeclares:
    def test_a_name_is_looked_up_on_the_fixed_path_never_the_agents(
        self, tmp_path, search_dir, monkeypatch
    ):
        granted = _script(search_dir / "fairlib-probe-tool", _INTERPRETER)
        elsewhere = tmp_path / "elsewhere"
        elsewhere.mkdir()
        _script(elsewhere / "fairlib-probe-tool", _INTERPRETER)
        monkeypatch.setenv("PATH", str(elsewhere))
        programs = bounded_runner.resolve_executables(["fairlib-probe-tool"], "test")
        assert str(granted) in programs.files
        assert str(elsewhere / "fairlib-probe-tool") not in programs.files

    def test_the_fixed_path_is_the_interpreters_directory_then_the_system_ones(self):
        assert bounded_runner._search_path() == (
            _INTERPRETER_DIR,
            "/usr/local/bin",
            "/usr/bin",
            "/bin",
        )

    @pytest.mark.parametrize("name", ["python3", "python"])
    def test_the_interpreter_names_mean_the_running_interpreter(
        self, name, search_dir, tmp_path, monkeypatch
    ):
        started = _linked_interpreter(_made(tmp_path / "interp"), "python3.12")
        monkeypatch.setattr(sys, "executable", str(started))
        shell = _with_sh(search_dir)
        programs = bounded_runner.resolve_executables([name], "test")
        assert programs.files == tuple(sorted({_INTERPRETER, shell}))
        assert programs.script_names == (name,)
        assert programs.search_path == ""

    def test_the_childs_path_lists_the_found_directories_in_search_order(
        self, tmp_path, search_dir, monkeypatch
    ):
        """The child looks a name up in the order the parent resolved it."""
        second = (tmp_path / "second").resolve()
        second.mkdir()
        monkeypatch.setattr(
            bounded_runner, "_SEARCH_DIRECTORIES", (str(search_dir), str(second))
        )
        started = _linked_interpreter(_made(tmp_path / "interp"), "python3.12")
        monkeypatch.setattr(sys, "executable", str(started))
        _script(second / "fairlib-probe-b", _INTERPRETER)
        _script(search_dir / "fairlib-probe-a", _INTERPRETER)
        _with_sh(second)
        programs = bounded_runner.resolve_executables(
            ["fairlib-probe-b", "fairlib-probe-a", "python3", "fairlib-probe-b"],
            "test",
        )
        assert programs.search_path == os.pathsep.join([str(search_dir), str(second)])

    def test_a_name_in_two_search_directories_is_found_first_by_the_child_too(
        self, tmp_path, search_dir, monkeypatch
    ):
        second = (tmp_path / "second").resolve()
        second.mkdir()
        monkeypatch.setattr(
            bounded_runner, "_SEARCH_DIRECTORIES", (str(search_dir), str(second))
        )
        _script(second / "fairlib-probe-a", _INTERPRETER)
        granted = _script(search_dir / "fairlib-probe-b", _INTERPRETER)
        _script(second / "fairlib-probe-b", _INTERPRETER)
        programs = bounded_runner.resolve_executables(
            ["fairlib-probe-a", "fairlib-probe-b"], "test"
        )
        assert str(granted) in programs.files
        path = programs.search_path.split(os.pathsep)
        assert path.index(str(search_dir)) < path.index(str(second))

    def test_a_program_that_is_not_found_is_refused_naming_it(self, search_dir):
        with pytest.raises(ConfigurationError) as info:
            bounded_runner.resolve_executables(["fairlib-no-such-program"], "test")
        assert "fairlib-no-such-program" in str(info.value)
        assert str(search_dir) in str(info.value)

    def test_a_directory_is_refused_naming_it(self, search_dir):
        (search_dir / "fairlib-probe-dir").mkdir()
        with pytest.raises(ConfigurationError, match="fairlib-probe-dir.*regular"):
            bounded_runner.resolve_executables(["fairlib-probe-dir"], "test")

    def test_a_dangling_link_is_refused_naming_it(self, tmp_path, search_dir):
        (search_dir / "fairlib-probe-link").symlink_to(tmp_path / "gone")
        with pytest.raises(ConfigurationError, match="fairlib-probe-link"):
            bounded_runner.resolve_executables(["fairlib-probe-link"], "test")

    def test_a_file_without_an_execute_bit_is_refused_naming_it(self, search_dir):
        _script(search_dir / "fairlib-probe-data", _INTERPRETER, mode=0o644)
        with pytest.raises(ConfigurationError, match="fairlib-probe-data.*execut"):
            bounded_runner.resolve_executables(["fairlib-probe-data"], "test")

    def test_a_link_into_a_tree_never_granted_is_refused_naming_it(self, search_dir):
        settings = Path(confinement.FAIRLIB_ROOT) / "config" / "settings.yml"
        (search_dir / "fairlib-probe-leak").symlink_to(settings)
        with pytest.raises(ConfigurationError) as info:
            bounded_runner.resolve_executables(["fairlib-probe-leak"], "test")
        assert "fairlib-probe-leak" in str(info.value)
        assert "never granted" in str(info.value)

    @pytest.mark.parametrize("name", ["", ".", "..", "bin/cat", "/usr/bin/cat"])
    def test_a_name_that_is_not_a_bare_program_name_is_refused(self, name):
        with pytest.raises(ConfigurationError, match="program name"):
            bounded_runner.resolve_executables([name], "test")

    @pytest.mark.parametrize("carried", ["cat", [7], {"cat": 1}, None])
    def test_a_carried_list_of_the_wrong_shape_is_refused(self, carried):
        with pytest.raises(ConfigurationError, match="executables"):
            bounded_runner.resolve_executables(carried, "test")

    @pytest.mark.parametrize(
        "carried, shown",
        [
            ([_LoudName("sh")], "a list"),
            (_LoudList(["sh"]), "a _LoudList"),
            (["sh", "/bin/ls"], "['sh', '/bin/ls']"),
        ],
    )
    def test_a_carried_value_is_shown_by_its_repr_only_when_plain(self, carried, shown):
        with pytest.raises(ConfigurationError) as info:
            bounded_runner.resolve_executables(carried, "test")
        assert f"not {shown}." in str(info.value)

    def test_a_script_whose_interpreter_is_not_declared_is_refused_naming_both(
        self, tmp_path, search_dir
    ):
        other = tmp_path / "other-interpreter"
        _elf(other, None)
        _script(search_dir / "fairlib-probe-script", str(other))
        with pytest.raises(ConfigurationError) as info:
            bounded_runner.resolve_executables(["fairlib-probe-script"], "test")
        assert "fairlib-probe-script" in str(info.value)
        assert str(other) in str(info.value)

    @pytest.mark.parametrize("first_line", ["#!python3\n", "#!\n", "#! \n"])
    def test_a_script_naming_no_absolute_interpreter_is_refused(
        self, search_dir, first_line
    ):
        script = search_dir / "fairlib-probe-script"
        script.write_text(first_line + "print('hi')\n")
        script.chmod(0o755)
        with pytest.raises(ConfigurationError) as info:
            bounded_runner.resolve_executables(["fairlib-probe-script"], "test")
        assert "fairlib-probe-script" in str(info.value)
        assert "no absolute interpreter" in str(info.value)

    @pytest.mark.skipif(
        hasattr(os, "geteuid") and os.geteuid() == 0,
        reason="root reads a file whatever its mode",
    )
    def test_a_program_whose_file_cannot_be_read_is_refused(self, search_dir):
        program = _script(search_dir / "fairlib-probe-sealed", _INTERPRETER, 0o111)
        with pytest.raises(ConfigurationError) as info:
            bounded_runner.resolve_executables(["fairlib-probe-sealed"], "test")
        assert "fairlib-probe-sealed" in str(info.value)
        assert f"its file {program} could not be read" in str(info.value)

    def test_a_script_whose_interpreter_is_declared_is_accepted(self, search_dir):
        interpreter = _elf(search_dir / "fairlib-probe-interp", None)
        script = _script(search_dir / "fairlib-probe-script", str(interpreter))
        programs = bounded_runner.resolve_executables(
            ["fairlib-probe-script", "fairlib-probe-interp"], "test"
        )
        assert set(programs.files) == {str(script), str(interpreter)}

    def test_a_script_run_by_the_interpreter_needs_no_other_declaration(
        self, search_dir
    ):
        script = _script(search_dir / "fairlib-probe-py", sys.executable)
        programs = bounded_runner.resolve_executables(["fairlib-probe-py"], "test")
        assert programs.files == (str(script),)

    def test_only_the_first_interpreter_is_checked(self, search_dir):
        env = _elf(search_dir / "fairlib-probe-env", None)
        script = search_dir / "fairlib-probe-via-env"
        script.write_text(f"#!{env} fairlib-undeclared-interpreter\n")
        script.chmod(0o755)
        programs = bounded_runner.resolve_executables(
            ["fairlib-probe-via-env", "fairlib-probe-env"], "test"
        )
        assert str(script) in programs.files

    def test_a_program_whose_loader_lies_outside_the_granted_roots_is_refused(
        self, tmp_path, search_dir
    ):
        loader = tmp_path / "private-loader.so"
        loader.write_bytes(b"\0")
        _elf(search_dir / "fairlib-probe-elf", str(loader))
        with pytest.raises(ConfigurationError) as info:
            bounded_runner.resolve_executables(["fairlib-probe-elf"], "test")
        assert "fairlib-probe-elf" in str(info.value)
        assert str(loader) in str(info.value)

    def test_a_program_whose_loader_is_the_systems_is_accepted(self, search_dir):
        program = _elf(search_dir / "fairlib-probe-elf", _loader())
        programs = bounded_runner.resolve_executables(["fairlib-probe-elf"], "test")
        assert programs.files == (str(program),)

    def test_a_static_program_is_accepted(self, search_dir):
        program = _elf(search_dir / "fairlib-probe-static", None)
        programs = bounded_runner.resolve_executables(["fairlib-probe-static"], "test")
        assert programs.files == (str(program),)

    def test_a_file_that_is_neither_a_program_nor_a_script_is_refused(self, search_dir):
        text = search_dir / "fairlib-probe-text"
        text.write_text("echo hi\n")
        text.chmod(0o755)
        with pytest.raises(ConfigurationError, match="fairlib-probe-text"):
            bounded_runner.resolve_executables(["fairlib-probe-text"], "test")

    def test_missing_names_the_programs_absent_from_the_fixed_path(self, search_dir):
        _script(search_dir / "fairlib-probe-here", _INTERPRETER)
        assert bounded_runner.missing_executables(
            ("fairlib-probe-here", "python3", "fairlib-probe-absent")
        ) == ("fairlib-probe-absent",)


@linux_only
class TestTheProgramsInTheRequest:
    def test_an_isolated_dispatch_grants_each_program_and_sets_the_path(
        self, tmp_path, search_dir
    ):
        program = _script(search_dir / "fairlib-probe-tool", _INTERPRETER)
        seen = _report_programs(
            tmp_path, _declaring("fairlib-probe-tool"), IsolationLevel.ISOLATED
        )
        assert str(program) in seen["grants"]["read_files"]
        assert seen["path"] == str(search_dir)

    def test_the_entry_point_never_receives_the_field(self, tmp_path, search_dir):
        _script(search_dir / "fairlib-probe-tool", _INTERPRETER)
        for level in (IsolationLevel.ISOLATED, IsolationLevel.BOUNDED):
            seen = _report_programs(tmp_path, _declaring("fairlib-probe-tool"), level)
            assert seen["arguments"] == ["construction", "tool", "tool_input"]

    def test_a_bounded_dispatch_grants_nothing_and_resolves_nothing(self, tmp_path):
        seen = _report_programs(
            tmp_path, _declaring("fairlib-no-such-program"), IsolationLevel.BOUNDED
        )
        assert seen["grants"]["read_files"] == []
        assert seen["path"] is None

    def test_an_isolated_dispatch_declaring_nothing_has_no_path(self, tmp_path):
        arguments = {"tool": _READER, "construction": {}, "tool_input": {}}
        seen = _report_programs(tmp_path, arguments, IsolationLevel.ISOLATED)
        assert seen["path"] is None
        assert seen["grants"]["read_files"] == []

    def test_an_isolated_dispatch_declaring_an_empty_list_has_no_path(self, tmp_path):
        arguments = {
            "tool": _READER,
            "construction": {},
            "tool_input": {},
            "executables": [],
        }
        seen = _report_programs(tmp_path, arguments, IsolationLevel.ISOLATED)
        assert seen["path"] is None
        assert seen["grants"]["read_files"] == []

    @pytest.mark.usefixtures("writer_imported")
    def test_a_mutating_tool_still_gets_its_programs_as_read_rules(
        self, tmp_path, search_dir
    ):
        program = _script(search_dir / "fairlib-probe-tool", _INTERPRETER)
        arguments = _declaring("fairlib-probe-tool")
        arguments["tool"] = _WRITER
        seen = _report_programs(tmp_path, arguments, IsolationLevel.ISOLATED)
        assert seen["grants"]["read_files"] == [str(program)]
        assert seen["grants"]["write_files"] == []

    def test_a_program_that_does_not_resolve_is_refused_before_any_spawn(
        self, spawned, search_dir, work_root
    ):
        runner = BoundedRunner(isolation_probe=_supported)
        with pytest.raises(ConfigurationError) as info:
            runner.run(
                BOUNDED_TOOL_ENTRY_POINT,
                _declaring("fairlib-no-such-program"),
                ComputeBounds(wall_seconds=PATIENCE_SECONDS),
                required=IsolationLevel.ISOLATED,
            )
        assert "fairlib-no-such-program" in str(info.value)
        assert not isinstance(info.value, SandboxUnavailableError)
        assert spawned == []
        assert list(work_root.path.iterdir()) == []

    @pytest.mark.parametrize(
        "carried", [[_LoudName("sh")], _LoudList(["sh"])], ids=["name", "list"]
    )
    def test_a_carried_value_whose_repr_raises_is_refused_typed_before_any_spawn(
        self, spawned, work_root, carried
    ):
        runner = BoundedRunner(isolation_probe=_supported)
        arguments = {"tool": _READER, "construction": {}, "tool_input": {}}
        arguments["executables"] = carried
        with pytest.raises(ConfigurationError, match="bare program names"):
            runner.run(
                BOUNDED_TOOL_ENTRY_POINT,
                arguments,
                ComputeBounds(wall_seconds=PATIENCE_SECONDS),
                required=IsolationLevel.ISOLATED,
            )
        assert spawned == []
        assert list(work_root.path.iterdir()) == []

    def test_another_entry_point_keeps_an_argument_of_that_name(self, tmp_path):
        seen = _report_programs(
            tmp_path,
            {"executables": ["fairlib-no-such-program"]},
            IsolationLevel.ISOLATED,
            entry_point=_entry("echo"),
        )
        assert seen["arguments"] == ["executables"]
        assert seen["grants"]["read_files"] == []
        assert seen["path"] is None


def _resolved_under(names: list[str], write_grants: tuple[str, ...]) -> Any:
    """Resolve names, then refuse them as a dispatch that may write write_grants does."""
    programs = bounded_runner.resolve_executables(names, "test")
    reason = bounded_runner._dependency_refusal(programs.dependencies, write_grants)
    if reason is not None:
        raise bounded_runner._write_refusal("test", reason)
    return programs


def _planted_link(directory: Path, name: str, target: Path) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    link = directory / name
    link.symlink_to(target)
    return link


class TestAProgramUnderAWriteGrant:
    """A program the child could have planted or replaced is never granted."""

    def test_a_link_planted_in_a_writable_interpreter_directory_is_refused(
        self, tmp_path, search_dir, monkeypatch
    ):
        project = (tmp_path / "project").resolve()
        venv_bin = project / ".venv" / "bin"
        secret = _script(
            _made(tmp_path / "secret") / "fairlib-probe-secret.py", _INTERPRETER
        )
        _planted_link(venv_bin, "fairlib-probe-ls", secret)
        monkeypatch.setattr(
            bounded_runner, "_interpreter_directory", lambda: str(venv_bin)
        )
        unwritable = bounded_runner.resolve_executables(["fairlib-probe-ls"], "test")
        assert str(secret) in unwritable.files
        with pytest.raises(ConfigurationError) as info:
            _resolved_under(["fairlib-probe-ls"], (str(project),))
        text = str(info.value)
        assert "fairlib-probe-ls" in text
        assert str(project) in text
        assert "writ" in text

    def test_a_target_inside_a_write_grant_is_refused(self, tmp_path, search_dir):
        writable = _made(tmp_path / "writable").resolve()
        target = _script(writable / "fairlib-probe-target", _INTERPRETER)
        _planted_link(search_dir, "fairlib-probe-tool", target)
        with pytest.raises(ConfigurationError, match="fairlib-probe-tool"):
            _resolved_under(["fairlib-probe-tool"], (str(writable),))

    def test_a_program_found_inside_a_write_grant_is_refused_whatever_its_target(
        self, tmp_path, search_dir
    ):
        elsewhere = _script(
            _made(tmp_path / "elsewhere") / "fairlib-probe-real", _INTERPRETER
        )
        _planted_link(search_dir, "fairlib-probe-tool", elsewhere)
        with pytest.raises(ConfigurationError, match="fairlib-probe-tool"):
            _resolved_under(["fairlib-probe-tool"], (str(search_dir),))

    def test_a_link_in_the_chain_inside_a_write_grant_is_refused_naming_it(
        self, tmp_path, search_dir
    ):
        """Neither the entry nor the target is writable; a hop between them is."""
        writable = _made(tmp_path / "writable").resolve()
        target = _script(_made(tmp_path / "opt") / "fairlib-probe-tool", _INTERPRETER)
        hop = _planted_link(writable, "link", target)
        _planted_link(search_dir, "fairlib-probe-tool", hop)
        accepted = bounded_runner.resolve_executables(["fairlib-probe-tool"], "test")
        assert accepted.files == (str(target),)
        with pytest.raises(ConfigurationError) as info:
            _resolved_under(["fairlib-probe-tool"], (str(writable),))
        text = str(info.value)
        assert "fairlib-probe-tool" in text
        assert str(hop) in text
        assert str(writable) in text

    def test_a_relative_hop_inside_a_write_grant_is_refused(self, tmp_path, search_dir):
        writable = _made(tmp_path / "writable").resolve()
        _script(_made(tmp_path / "opt") / "fairlib-probe-tool", _INTERPRETER)
        (writable / "link").symlink_to(Path("..") / "opt" / "fairlib-probe-tool")
        (search_dir / "fairlib-probe-tool").symlink_to(Path("..") / "writable" / "link")
        with pytest.raises(ConfigurationError, match="writable/link"):
            _resolved_under(["fairlib-probe-tool"], (str(writable),))

    def test_a_dependency_whose_lookup_cannot_finish_is_refused(self, tmp_path):
        base = tmp_path.resolve()
        loop = base / "loop"
        loop.symlink_to(loop)
        reason = bounded_runner._dependency_refusal(
            (bounded_runner._Dependency("the program 'fairlib-probe'", str(loop)),),
            [str(_made(base / "w"))],
        )
        assert reason is not None
        assert "the program 'fairlib-probe'" in reason
        assert str(loop) in reason
        assert "cannot be checked" in reason

    def test_a_chain_outside_every_write_grant_is_accepted(self, tmp_path, search_dir):
        writable = _made(tmp_path / "writable").resolve()
        target = _script(_made(tmp_path / "opt") / "fairlib-probe-tool", _INTERPRETER)
        hop = _planted_link(tmp_path / "hops", "link", target)
        _planted_link(search_dir, "fairlib-probe-tool", hop)
        programs = _resolved_under(["fairlib-probe-tool"], (str(writable),))
        assert programs.files == (str(target),)

    def test_a_script_whose_interpreter_link_lies_in_a_write_grant_is_refused(
        self, tmp_path, search_dir
    ):
        """The script and the interpreter are fixed; the link it names is writable."""
        writable = _made(tmp_path / "writable").resolve()
        link = _planted_link(writable, "python-link", Path(_INTERPRETER))
        script = _script(search_dir / "fairlib-probe-tool", str(link))
        accepted = bounded_runner.resolve_executables(["fairlib-probe-tool"], "test")
        assert accepted.files == (str(script),)
        with pytest.raises(ConfigurationError) as info:
            _resolved_under(["fairlib-probe-tool"], (str(writable),))
        text = str(info.value)
        assert "the interpreter of the program 'fairlib-probe-tool'" in text
        assert str(link) in text

    def test_a_script_whose_interpreter_link_lies_outside_every_grant_is_accepted(
        self, tmp_path, search_dir
    ):
        writable = _made(tmp_path / "writable").resolve()
        link = _planted_link(tmp_path / "hops", "python-link", Path(_INTERPRETER))
        script = _script(search_dir / "fairlib-probe-tool", str(link))
        programs = _resolved_under(["fairlib-probe-tool"], (str(writable),))
        assert programs.files == (str(script),)

    def test_a_single_written_file_is_a_write_grant_too(self, search_dir):
        program = _script(search_dir / "fairlib-probe-tool", _INTERPRETER)
        with pytest.raises(ConfigurationError, match="fairlib-probe-tool"):
            _resolved_under(["fairlib-probe-tool"], (str(program),))

    def test_a_program_outside_every_write_grant_is_accepted(
        self, tmp_path, search_dir
    ):
        program = _script(search_dir / "fairlib-probe-tool", _INTERPRETER)
        writable = _made(tmp_path / "writable").resolve()
        programs = _resolved_under(["fairlib-probe-tool"], (str(writable),))
        assert programs.files == (str(program),)

    def test_the_interpreter_names_are_refused_under_a_grant_on_the_interpreter(
        self, search_dir
    ):
        """A call could replace what the next child starts as python3."""
        _with_sh(search_dir)
        with pytest.raises(ConfigurationError) as info:
            _resolved_under(["python3"], (_INTERPRETER_DIR,))
        text = str(info.value)
        assert "python3" in text
        assert os.path.realpath(_INTERPRETER_DIR) in text
        assert "scratch copy" in text

    @pytest.mark.usefixtures("writer_imported")
    def test_a_mutating_dispatch_refuses_a_program_under_its_bag_before_any_spawn(
        self, tmp_path, search_dir, spawned
    ):
        _script(search_dir / "fairlib-probe-tool", _INTERPRETER)
        arguments = _carrying(_WRITER, str(search_dir.parent))
        arguments["executables"] = ["fairlib-probe-tool"]
        runner = BoundedRunner(isolation_probe=_supported)
        with pytest.raises(ConfigurationError, match="fairlib-probe-tool"):
            runner.run(
                BOUNDED_TOOL_ENTRY_POINT,
                arguments,
                ComputeBounds(wall_seconds=PATIENCE_SECONDS),
                required=IsolationLevel.ISOLATED,
            )
        assert spawned == []

    def test_a_read_only_dispatch_over_the_same_bag_is_accepted(
        self, tmp_path, search_dir
    ):
        program = _script(search_dir / "fairlib-probe-tool", _INTERPRETER)
        arguments = _carrying(_READER, str(search_dir.parent))
        arguments["executables"] = ["fairlib-probe-tool"]
        seen = _report_programs(tmp_path, arguments, IsolationLevel.ISOLATED)
        assert str(program) in seen["grants"]["read_files"]


def _made(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


@pytest.fixture
def foreign_roots(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Library roots of an interpreter that keeps its own libraries, as uv's does."""
    own = _made(tmp_path / "interpreter-lib").resolve()
    monkeypatch.setattr(confinement, "library_roots", lambda layout, refuse: [str(own)])
    return own


def _loader_directory() -> str:
    return os.path.dirname(os.path.realpath(_loader()))


class TestALoaderOutsideTheInterpretersLibraries:
    def test_a_system_loader_grants_its_directory(self, search_dir, foreign_roots):
        program = _elf(search_dir / "fairlib-probe-elf", _loader())
        programs = bounded_runner.resolve_executables(["fairlib-probe-elf"], "test")
        assert programs.files == (str(program),)
        assert _loader_directory() in programs.library_dirs

    def test_a_real_system_program_resolves_for_such_an_interpreter(
        self, foreign_roots
    ):
        if bounded_runner.missing_executables(("sh",)):
            pytest.skip("sh is not on the fixed search path of this host")
        programs = bounded_runner.resolve_executables(["sh"], "test")
        assert programs.library_dirs

    def test_a_loader_under_the_interpreters_libraries_adds_no_directory(
        self, search_dir, monkeypatch
    ):
        within = _loader_directory()
        monkeypatch.setattr(
            confinement, "library_roots", lambda layout, refuse: [within]
        )
        _elf(search_dir / "fairlib-probe-elf", _loader())
        programs = bounded_runner.resolve_executables(["fairlib-probe-elf"], "test")
        assert programs.library_dirs == ()

    def test_a_loader_outside_the_system_library_trees_is_refused_naming_why(
        self, tmp_path, search_dir, foreign_roots
    ):
        loader = tmp_path / "private" / "ld-private.so"
        _made(loader.parent)
        loader.write_bytes(b"\0")
        _elf(search_dir / "fairlib-probe-elf", str(loader))
        with pytest.raises(ConfigurationError) as info:
            bounded_runner.resolve_executables(["fairlib-probe-elf"], "test")
        text = str(info.value)
        assert "fairlib-probe-elf" in text
        assert str(loader) in text
        assert "system library" in text

    @pytest.mark.parametrize("named", ["directory", "missing", "relative"])
    def test_a_loader_that_is_not_an_absolute_file_is_refused_naming_why(
        self, search_dir, foreign_roots, named
    ):
        loader = {
            "directory": _loader_directory(),
            "missing": os.path.join(_loader_directory(), "fairlib-no-such-ld.so"),
            "relative": os.path.basename(_loader()),
        }[named]
        _elf(search_dir / "fairlib-probe-elf", loader)
        with pytest.raises(ConfigurationError) as info:
            bounded_runner.resolve_executables(["fairlib-probe-elf"], "test")
        text = str(info.value)
        assert "fairlib-probe-elf" in text
        assert loader in text
        reason = "not an absolute path" if named == "relative" else "not a file"
        assert reason in text

    def test_a_loader_directory_no_read_root_may_be_is_refused_naming_the_cause(
        self, search_dir, foreign_roots, monkeypatch
    ):
        monkeypatch.setattr(
            protocol,
            "rule_refusal",
            lambda path, directory, **facts: (
                f"The read root {path} is never granted." if directory else None
            ),
        )
        _elf(search_dir / "fairlib-probe-elf", _loader())
        with pytest.raises(ConfigurationError) as info:
            bounded_runner.resolve_executables(["fairlib-probe-elf"], "test")
        text = str(info.value)
        assert "fairlib-probe-elf" in text
        assert "never granted" in text
        assert "/usr is not merged" in text

    def test_the_directory_refusal_is_the_read_roots(self):
        base_prefix = os.path.realpath(
            confinement.InterpreterLayout.current().base_prefix
        )

        def refusal(path):
            return protocol.rule_refusal(
                path,
                directory=True,
                writes=False,
                base_prefix=base_prefix,
                package=confinement.FAIRLIB_ROOT,
            )

        assert refusal("/") is not None
        assert refusal("/usr") is not None
        assert refusal("/proc/self") is not None
        assert refusal(os.path.join(confinement.FAIRLIB_ROOT, "config")) is not None
        assert refusal(_loader_directory()) is None
        assert refusal(os.path.dirname(confinement.FAIRLIB_ROOT)) is None

    def test_a_loader_directory_under_a_write_grant_is_refused(
        self, search_dir, foreign_roots
    ):
        _elf(search_dir / "fairlib-probe-elf", _loader())
        with pytest.raises(ConfigurationError, match="fairlib-probe-elf"):
            _resolved_under(["fairlib-probe-elf"], (_loader_directory(),))

    def test_an_isolated_dispatch_grants_the_loader_directory_as_a_read_root(
        self, tmp_path, search_dir, foreign_roots
    ):
        _elf(search_dir / "fairlib-probe-elf", _loader())
        seen = _report_programs(
            tmp_path, _declaring("fairlib-probe-elf"), IsolationLevel.ISOLATED
        )
        assert _loader_directory() in seen["grants"]["read_dirs"]


def _crafted_elf(
    path: Path,
    *,
    klass: int = 2,
    table: int = 64,
    count: int = 1,
    loader_offset: Optional[int] = None,
    order: int = 1,
) -> Path:
    """A 64-bit little-endian ELF image with one PT_INTERP, its fields as given.

    order is the byte-order byte of the identification; the fields are
    written little-endian whatever it says.
    """
    import struct

    header_size, entry_size = 64, 56
    loader_bytes = _loader().encode() + b"\0"
    offset = header_size + entry_size if loader_offset is None else loader_offset
    ident = b"\x7fELF" + bytes([klass, order, 1]) + bytes(9)
    header = ident + struct.pack(
        "<HHIQQQIHHHHHH", 2, 62, 1, 0, table, 0, 0, 64, entry_size, count, 0, 0, 0
    )
    entry = struct.pack(
        "<IIQQQQQQ", 3, 4, offset, 0, 0, len(loader_bytes), len(loader_bytes), 1
    )
    path.write_bytes(header + entry + loader_bytes)
    path.chmod(0o755)
    return path


class TestAMalformedProgramHeader:
    """Header fields no loader would accept are refused typed, never raised raw."""

    @pytest.mark.parametrize(
        "fields",
        [
            {"table": 1 << 63},
            {"table": (1 << 64) - 1},
            {"table": 1 << 40},
            {"loader_offset": 1 << 63},
            {"loader_offset": 1 << 20},
            {"count": 0xFFFF},
            {"klass": 3},
            {"klass": 0},
            {"order": 3},
            {"order": 0},
        ],
        ids=[
            "table_at_2_63",
            "table_at_2_64_less_1",
            "table_past_the_file",
            "loader_at_2_63",
            "loader_past_the_file",
            "extended_header_count",
            "class_3",
            "class_0",
            "byte_order_3",
            "byte_order_0",
        ],
    )
    def test_it_is_a_configuration_error_naming_the_program(self, search_dir, fields):
        _crafted_elf(search_dir / "fairlib-probe-elf", **fields)
        with pytest.raises(ConfigurationError) as info:
            bounded_runner.resolve_executables(["fairlib-probe-elf"], "test")
        assert "fairlib-probe-elf" in str(info.value)
        assert "program headers" in str(info.value)

    def test_the_same_image_well_formed_is_accepted(self, search_dir):
        program = _crafted_elf(search_dir / "fairlib-probe-elf")
        programs = bounded_runner.resolve_executables(["fairlib-probe-elf"], "test")
        assert programs.files == (str(program),)

    @pytest.mark.parametrize(
        "image",
        [
            b"\x7fELF" + bytes([2, 1, 1]) + bytes(3),
            b"\x7fELF" + bytes([2, 1, 1]) + bytes(13),
            b"\x7fELF" + bytes([1, 1, 1]) + bytes(17),
        ],
        ids=["truncated_ident", "truncated_64_bit_header", "truncated_32_bit_header"],
    )
    def test_a_truncated_image_is_a_configuration_error_naming_the_program(
        self, search_dir, image
    ):
        program = search_dir / "fairlib-probe-elf"
        program.write_bytes(image)
        program.chmod(0o755)
        with pytest.raises(ConfigurationError) as info:
            bounded_runner.resolve_executables(["fairlib-probe-elf"], "test")
        assert "fairlib-probe-elf" in str(info.value)
        assert "program headers" in str(info.value)

    def test_a_32_bit_image_names_its_loader(self, search_dir, foreign_roots):
        program = _crafted_elf32(search_dir / "fairlib-probe-elf")
        programs = bounded_runner.resolve_executables(["fairlib-probe-elf"], "test")
        assert programs.files == (str(program),)
        assert _loader_directory() in programs.library_dirs

    def test_a_32_bit_loader_past_the_file_is_refused(self, search_dir):
        _crafted_elf32(search_dir / "fairlib-probe-elf", loader_offset=1 << 20)
        with pytest.raises(ConfigurationError) as info:
            bounded_runner.resolve_executables(["fairlib-probe-elf"], "test")
        assert "fairlib-probe-elf" in str(info.value)
        assert "program headers" in str(info.value)


def _crafted_elf32(path: Path, *, loader_offset: Optional[int] = None) -> Path:
    """A 32-bit little-endian ELF image with one PT_INTERP naming this host's loader."""
    import struct

    header_size, entry_size = 52, 32
    loader_bytes = _loader().encode() + b"\0"
    offset = header_size + entry_size if loader_offset is None else loader_offset
    ident = b"\x7fELF" + bytes([1, 1, 1]) + bytes(9)
    header = ident + struct.pack(
        "<HHIIIIIHHHHHH", 2, 3, 1, 0, header_size, 0, 0, 52, entry_size, 1, 0, 0, 0
    )
    entry = struct.pack(
        "<IIIIIIII", 3, offset, 0, 0, len(loader_bytes), len(loader_bytes), 4, 1
    )
    path.write_bytes(header + entry + loader_bytes)
    path.chmod(0o755)
    return path


# The interpreter names start the running interpreter through a script of
# the run's own, whatever the interpreter's directory holds; and an isolated
# dispatch never writes a path a later child's start or a declared
# program's lookup reads.


def _linked_interpreter(directory: Path, name: str = "python3") -> Path:
    """A link named name in directory to the running interpreter's file."""
    directory.mkdir(parents=True, exist_ok=True)
    link = directory / name
    link.symlink_to(_INTERPRETER)
    return link


_REPORT_THE_SHIMS = """
import stat, subprocess
request = read_request()
first = os.environ["PATH"].split(os.pathsep)[0]
shims = {}
for name in sorted(os.listdir(first)):
    path = os.path.join(first, name)
    with open(path) as handle:
        text = handle.read()
    shims[name] = [stat.S_IMODE(os.lstat(path).st_mode), text, os.path.islink(path)]
ran = {}
for name in shims:
    done = subprocess.run(
        [name, "-c", "import sys; print(sys.executable); print(sys.argv[1:])",
         "a b", "$x"],
        capture_output=True, text=True,
    )
    ran[name] = [done.returncode, done.stdout, done.stderr]
send(request["result_fd"], handshake(isolation=request["required"]) + result(value={
    "path": os.environ["PATH"], "work_dir": os.getcwd(), "shims": shims,
    "ran": ran,
}))
"""


def _report_shims(tmp_path: Path, arguments: dict[str, Any]) -> dict[str, Any]:
    script = tmp_path / "shim_reporting_worker.py"
    script.write_text(
        f"PROTOCOL = {protocol.PROTOCOL_VERSION}\n" + _FAKE_PRELUDE + _REPORT_THE_SHIMS,
        encoding="ascii",
    )
    runner = BoundedRunner(str(script), isolation_probe=_supported)
    result = runner.run(
        BOUNDED_TOOL_ENTRY_POINT,
        arguments,
        ComputeBounds(wall_seconds=PATIENCE_SECONDS),
        required=IsolationLevel.ISOLATED,
    )
    assert isinstance(result.value, dict)
    return result.value


class TestTheInterpreterNamesStartTheRunningInterpreter:
    def test_a_versioned_start_beside_another_python3_is_not_looked_up(
        self, tmp_path, monkeypatch
    ):
        """The directory's own python3 is neither granted nor on the child's PATH."""
        layout = _made(tmp_path / "interp").resolve()
        started = _linked_interpreter(layout, "python3.12")
        other = _script(layout / "python3", "/bin/false")
        monkeypatch.setattr(sys, "executable", str(started))
        programs = bounded_runner.resolve_executables(["python3"], "test")
        assert programs.script_names == ("python3",)
        assert _INTERPRETER in programs.files
        assert str(other) not in programs.files
        assert str(layout) not in programs.search_path.split(os.pathsep)

    def test_declaring_an_interpreter_name_grants_the_sh_its_script_names(
        self, tmp_path, monkeypatch
    ):
        host = shutil.which("sh", path="/usr/local/bin:/usr/bin:/bin")
        if host is None:
            pytest.skip("sh is not on the fixed search path of this host")
        started = _linked_interpreter(_made(tmp_path / "interp"), "python3.12")
        monkeypatch.setattr(sys, "executable", str(started))
        programs = bounded_runner.resolve_executables(["python3", "python"], "test")
        assert programs.script_shell == os.path.realpath(host)
        assert os.path.realpath(host) in programs.files
        assert programs.script_names == ("python3", "python")
        assert programs.search_path == ""

    @pytest.mark.parametrize("executable", ["", "python3", "bin/python3"])
    def test_an_interpreter_without_an_absolute_path_refuses_the_names(
        self, executable, monkeypatch
    ):
        monkeypatch.setattr(sys, "executable", executable)
        with pytest.raises(ConfigurationError) as info:
            bounded_runner.resolve_executables(["python"], "test")
        assert "'python'" in str(info.value)
        assert "absolute" in str(info.value)

    def test_the_interpreter_directory_is_on_the_path_only_for_a_program_found_there(
        self, tmp_path, search_dir, monkeypatch
    ):
        interp = _made(tmp_path / "interp").resolve()
        monkeypatch.setattr(
            sys, "executable", str(_linked_interpreter(interp, "python3.12"))
        )
        _with_sh(search_dir)
        _script(interp / "fairlib-probe-beside", _INTERPRETER)
        _script(search_dir / "fairlib-probe-tool", _INTERPRETER)
        alone = bounded_runner.resolve_executables(
            ["python3", "fairlib-probe-tool"], "test"
        )
        assert alone.search_path == str(search_dir)
        beside = bounded_runner.resolve_executables(
            ["fairlib-probe-tool", "fairlib-probe-beside"], "test"
        )
        assert beside.search_path == os.pathsep.join([str(interp), str(search_dir)])

    def test_the_script_execs_the_interpreter_as_started_with_every_argument(self):
        executable = "/opt/we ird'$x\"`/bin/python"
        text = bounded_runner._interpreter_script("/usr/bin/dash", executable)
        assert text == (f'#!/usr/bin/dash\nexec {shlex.quote(executable)} "$@"\n')

    def test_a_shell_whose_path_a_first_line_cannot_carry_is_refused(
        self, tmp_path, monkeypatch
    ):
        spaced = _made(tmp_path / "sp ace").resolve()
        host = shutil.which("sh", path="/usr/local/bin:/usr/bin:/bin")
        if host is None:
            pytest.skip("sh is not on the fixed search path of this host")
        shutil.copy(os.path.realpath(host), spaced / "sh")
        started = _linked_interpreter(_made(tmp_path / "interp"), "python3.12")
        monkeypatch.setattr(sys, "executable", str(started))
        monkeypatch.setattr(bounded_runner, "_SEARCH_DIRECTORIES", (str(spaced),))
        with pytest.raises(ConfigurationError, match="sh"):
            bounded_runner.resolve_executables(["python3"], "test")

    @linux_only
    def test_the_child_path_starts_with_the_run_s_own_scripts(
        self, tmp_path, search_dir, monkeypatch
    ):
        started = _linked_interpreter(_made(tmp_path / "interp"), "python3.12")
        monkeypatch.setattr(sys, "executable", str(started))
        _with_sh(search_dir)
        _script(search_dir / "fairlib-probe-tool", _INTERPRETER)
        seen = _report_shims(
            tmp_path, _declaring("python3", "python", "fairlib-probe-tool")
        )
        own = os.path.join(seen["work_dir"], ".bin")
        assert seen["path"] == os.pathsep.join([own, str(search_dir)])
        shell = os.path.realpath(str(search_dir / "sh"))
        for name in ("python3", "python"):
            mode, text, is_link = seen["shims"][name]
            assert mode == 0o755
            assert not is_link
            assert text == bounded_runner._interpreter_script(shell, sys.executable)
        assert sorted(seen["shims"]) == ["python", "python3"]

    @linux_only
    def test_each_name_starts_the_interpreter_as_it_was_started(
        self, tmp_path, search_dir, monkeypatch
    ):
        odd = _made(tmp_path / "we ird'$x\"`dir").resolve()
        started = _linked_interpreter(odd, "python3.12")
        monkeypatch.setattr(sys, "executable", str(started))
        _with_sh(search_dir)
        seen = _report_shims(tmp_path, _declaring("python3", "python"))
        for name in ("python3", "python"):
            status, out, err = seen["ran"][name]
            assert status == 0, err
            assert out.splitlines() == [str(started), repr(["a b", "$x"])]

    @linux_only
    def test_a_dispatch_without_an_interpreter_name_has_no_scripts(
        self, tmp_path, search_dir
    ):
        _script(search_dir / "fairlib-probe-tool", _INTERPRETER)
        seen = _report_programs(
            tmp_path, _declaring("fairlib-probe-tool"), IsolationLevel.ISOLATED
        )
        assert seen["path"] == str(search_dir)


class TestTheLookupWalk:
    """Every entry the kernel looks up on the way to a path, as the kernel does."""

    def test_a_plain_path_is_each_of_its_components(self, tmp_path):
        base = tmp_path.resolve()
        target = _made(base / "a") / "b"
        target.write_text("x")
        entries, real, _ = protocol.lookup_entries(str(target))
        assert entries[-2:] == (str(base / "a"), str(target))
        assert real == str(target)

    def test_an_absolute_link_is_an_entry_and_its_target_is_walked(self, tmp_path):
        base = tmp_path.resolve()
        target = _made(base / "opt") / "tool"
        target.write_text("x")
        link = _planted_link(base / "bin", "tool", target)
        entries, real, _ = protocol.lookup_entries(str(link))
        assert str(link) in entries
        assert str(target) in entries
        assert real == str(target)

    def test_a_relative_link_is_walked_from_its_own_directory(self, tmp_path):
        base = tmp_path.resolve()
        target = _made(base / "opt") / "tool"
        target.write_text("x")
        _made(base / "bin")
        (base / "bin" / "tool").symlink_to(Path("..") / "opt" / "tool")
        entries, real, _ = protocol.lookup_entries(str(base / "bin" / "tool"))
        assert str(base / "bin" / "tool") in entries
        assert real == str(target)

    def test_a_directory_link_on_the_way_is_an_entry(self, tmp_path):
        base = tmp_path.resolve()
        tool = _made(base / "opt" / "v1") / "tool"
        tool.write_text("x")
        _planted_link(base / "p", "current", base / "opt" / "v1")
        entries, real, _ = protocol.lookup_entries(str(base / "p" / "current" / "tool"))
        assert str(base / "p" / "current") in entries
        assert str(tool) in entries
        assert str(base / "p" / "current" / "tool") not in entries
        assert real == str(tool)

    def test_dotdot_after_a_link_leaves_the_link_s_target(self, tmp_path):
        base = tmp_path.resolve()
        _made(base / "x" / "y")
        (base / "x" / "z").write_text("x")
        (base / "l").symlink_to(base / "x" / "y")
        entries, real, _ = protocol.lookup_entries(str(base / "l" / ".." / "z"))
        assert real == str(base / "x" / "z")
        assert str(base / "x" / "z") in entries
        assert str(base / "z") not in entries

    def test_more_than_forty_links_is_a_reason(self, tmp_path):
        base = tmp_path.resolve()
        (base / "end").write_text("x")
        previous = base / "end"
        for index in range(41):
            link = base / f"hop{index}"
            link.symlink_to(previous)
            previous = link
        found = protocol.lookup_entries(str(previous))
        assert isinstance(found, str)
        assert "40" in found

    def test_forty_links_are_walked(self, tmp_path):
        base = tmp_path.resolve()
        (base / "end").write_text("x")
        previous = base / "end"
        for index in range(40):
            link = base / f"hop{index}"
            link.symlink_to(previous)
            previous = link
        found = protocol.lookup_entries(str(previous))
        assert not isinstance(found, str)
        assert found[1] == str(base / "end")

    def test_a_missing_tail_is_still_looked_up(self, tmp_path):
        base = tmp_path.resolve()
        entries, real, _ = protocol.lookup_entries(str(base / "nope" / "f"))
        assert entries[-2:] == (str(base / "nope"), str(base / "nope" / "f"))
        assert real == str(base / "nope" / "f")

    def test_a_relative_path_is_a_reason(self):
        assert isinstance(protocol.lookup_entries("bin/python"), str)


def _writing_dispatch(runner: BoundedRunner, *prefixes: str) -> BoundedResult:
    importlib.import_module(_WRITER.partition(":")[0])
    return runner.run(
        BOUNDED_TOOL_ENTRY_POINT,
        _carrying(_WRITER, *prefixes),
        ComputeBounds(wall_seconds=PATIENCE_SECONDS),
        required=IsolationLevel.ISOLATED,
    )


def _refused_before_the_spawn(
    spawned: list[Any], grant: str, named: str, runner: Optional[BoundedRunner] = None
) -> str:
    runner = BoundedRunner(isolation_probe=_supported) if runner is None else runner
    with pytest.raises(ConfigurationError) as info:
        _writing_dispatch(runner, grant)
    text = str(info.value)
    assert named in text
    assert os.path.realpath(grant) in text
    assert "scratch copy" in text
    assert not isinstance(info.value, SandboxUnavailableError)
    assert spawned == []
    return text


@linux_only
class TestAWriteGrantOnWhatAChildStartsFrom:
    """A dispatch that could write what a later child's start reads never starts."""

    def test_the_interpreter_s_directory(self, spawned):
        entry = os.path.join(
            os.path.realpath(_INTERPRETER_DIR), os.path.basename(sys.executable)
        )
        _refused_before_the_spawn(spawned, _INTERPRETER_DIR, entry)

    def test_the_directory_holding_the_interpreter_s_prefix(
        self, tmp_path, spawned, monkeypatch
    ):
        """A prefix other than the base prefix (a virtual environment's) is a start dependency."""
        # The base prefix is never granted, and that refusal comes first, so
        # the prefix is held apart from it here on every host: a hosted
        # interpreter outside a virtual environment has the two equal.
        monkeypatch.setattr(sys, "base_prefix", str(tmp_path / "base"))
        _refused_before_the_spawn(spawned, sys.prefix, os.path.realpath(sys.prefix))

    def test_the_base_prefix_is_refused_as_never_granted_before_the_write_check(
        self, spawned
    ):
        """Both rules refuse a write grant on the base prefix; the never-granted one answers, on every host."""
        with pytest.raises(ConfigurationError) as info:
            _writing_dispatch(
                BoundedRunner(isolation_probe=_supported), sys.base_prefix
            )
        text = str(info.value)
        assert os.path.realpath(sys.base_prefix) in text
        assert "would grant the whole of it" in text
        assert "scratch copy" not in text
        assert spawned == []

    def test_the_interpreter_s_site_packages(self, spawned):
        purelib = os.path.realpath(confinement.InterpreterLayout.current().purelib)
        _refused_before_the_spawn(spawned, purelib, purelib)

    def test_a_library_root_where_a_pth_file_would_run(
        self, tmp_path, spawned, monkeypatch
    ):
        roots = _made(tmp_path / "site-packages").resolve()
        monkeypatch.setattr(
            confinement, "library_roots", lambda layout, refuse: [str(roots)]
        )
        _refused_before_the_spawn(spawned, str(roots), str(roots))

    def test_a_directory_that_holds_a_library_root(
        self, tmp_path, spawned, monkeypatch
    ):
        roots = _made(tmp_path / "lib" / "site-packages").resolve()
        monkeypatch.setattr(
            confinement, "library_roots", lambda layout, refuse: [str(roots)]
        )
        _refused_before_the_spawn(spawned, str(tmp_path / "lib"), str(roots))

    @pytest.mark.parametrize("where", ["prefix", "bin"])
    def test_a_pyvenv_cfg_the_interpreter_would_read(
        self, where, tmp_path, spawned, monkeypatch
    ):
        venv = _made(tmp_path / "venv").resolve()
        started = _linked_interpreter(venv / "bin", "python")
        monkeypatch.setattr(sys, "executable", str(started))
        config = (venv if where == "prefix" else venv / "bin") / "pyvenv.cfg"
        config.write_text("home = /usr/bin\n")
        _refused_before_the_spawn(spawned, str(config), str(config))

    def test_a_fairlib_sub_package(self, spawned):
        package = os.path.join(confinement.FAIRLIB_ROOT, "utils")
        _refused_before_the_spawn(spawned, package, confinement.FAIRLIB_ROOT)

    def test_the_worker_s_directory(self, tmp_path, spawned):
        worker = _made(tmp_path / "w").resolve() / "worker.py"
        worker.write_text("raise SystemExit(0)\n")
        runner = BoundedRunner(str(worker), isolation_probe=_supported)
        _refused_before_the_spawn(spawned, str(worker.parent), str(worker), runner)

    def test_the_confinement_module_the_launcher_loads(
        self, tmp_path, spawned, monkeypatch
    ):
        module = _made(tmp_path.resolve() / "w") / "confinement.py"
        module.write_text("\n")
        monkeypatch.setattr(confinement, "__file__", str(module))
        _refused_before_the_spawn(spawned, str(module), str(module))

    def test_the_worker_the_launcher_loads(self, tmp_path, spawned, monkeypatch):
        module = _made(tmp_path.resolve() / "w") / "sandbox_worker.py"
        module.write_text("\n")
        monkeypatch.setattr(protocol, "__file__", str(module))
        _refused_before_the_spawn(spawned, str(module), str(module))

    def test_a_directory_link_on_the_interpreter_s_way(
        self, tmp_path, spawned, monkeypatch
    ):
        base = tmp_path.resolve()
        _linked_interpreter(base / "real", "python")
        _planted_link(base / "g", "current", base / "real")
        monkeypatch.setattr(sys, "executable", str(base / "g" / "current" / "python"))
        _refused_before_the_spawn(spawned, str(base / "g"), str(base / "g" / "current"))

    @pytest.mark.usefixtures("writer_imported")
    def test_a_directory_link_on_a_declared_program_s_way(
        self, tmp_path, spawned, search_dir
    ):
        base = tmp_path.resolve()
        _script(_made(base / "opt" / "v1") / "tool", _INTERPRETER)
        _planted_link(base / "p", "current", base / "opt" / "v1")
        (search_dir / "fairlib-probe-tool").symlink_to(base / "p" / "current" / "tool")
        accepted = bounded_runner.resolve_executables(["fairlib-probe-tool"], "test")
        assert accepted.files == (str(base / "opt" / "v1" / "tool"),)
        with pytest.raises(ConfigurationError) as info:
            _resolved_under(["fairlib-probe-tool"], (str(base / "p"),))
        assert str(base / "p" / "current") in str(info.value)
        arguments = _carrying(_WRITER, str(base / "p"))
        arguments["executables"] = ["fairlib-probe-tool"]
        with pytest.raises(ConfigurationError, match="fairlib-probe-tool"):
            BoundedRunner(isolation_probe=_supported).run(
                BOUNDED_TOOL_ENTRY_POINT,
                arguments,
                ComputeBounds(wall_seconds=PATIENCE_SECONDS),
                required=IsolationLevel.ISOLATED,
            )
        assert spawned == []

    @pytest.mark.usefixtures("writer_imported")
    def test_a_scratch_directory_is_accepted(self, tmp_path):
        scratch = _made(tmp_path / "scratch").resolve()
        seen = _report_programs(
            tmp_path, _carrying(_WRITER, str(scratch)), IsolationLevel.ISOLATED
        )
        assert seen["grants"]["write_dirs"] == [str(scratch)]

    def test_a_read_only_dispatch_over_the_interpreter_s_directory_is_accepted(
        self, tmp_path
    ):
        seen = _report_programs(
            tmp_path, _carrying(_READER, _INTERPRETER_DIR), IsolationLevel.ISOLATED
        )
        assert seen["grants"]["write_dirs"] == []

    @pytest.mark.usefixtures("writer_imported")
    def test_a_bounded_dispatch_is_not_checked(self, tmp_path):
        seen = _report_programs(
            tmp_path, _carrying(_WRITER, _INTERPRETER_DIR), IsolationLevel.BOUNDED
        )
        assert seen["grants"]["write_dirs"] == []


# The interpreter names run from the interpreter's own directory when that
# directory's entry of the name is the running interpreter, and through a
# script of the run's own only when it is not.


def _venv_layout(base: Path, *names: str) -> Path:
    """A bin directory whose entries of names link to the running interpreter."""
    directory = _made(base / "venv" / "bin").resolve()
    for name in names:
        (directory / name).symlink_to(_INTERPRETER)
    return directory


_REPORT_THE_NAMES = """
import subprocess
request = read_request()
ran = {}
for name in ("python3", "python"):
    done = subprocess.run(
        [name, "-c", "import sys; print(sys.executable)"],
        capture_output=True, text=True,
    )
    ran[name] = [done.returncode, done.stdout, done.stderr]
send(request["result_fd"], handshake(isolation=request["required"]) + result(value={
    "path": os.environ["PATH"], "listed": sorted(os.listdir(os.getcwd())),
    "ran": ran,
}))
"""


def _report_names(tmp_path: Path, arguments: dict[str, Any]) -> dict[str, Any]:
    script = tmp_path / "name_reporting_worker.py"
    script.write_text(
        f"PROTOCOL = {protocol.PROTOCOL_VERSION}\n" + _FAKE_PRELUDE + _REPORT_THE_NAMES,
        encoding="ascii",
    )
    runner = BoundedRunner(str(script), isolation_probe=_supported)
    result = runner.run(
        BOUNDED_TOOL_ENTRY_POINT,
        arguments,
        ComputeBounds(wall_seconds=PATIENCE_SECONDS),
        required=IsolationLevel.ISOLATED,
    )
    assert isinstance(result.value, dict)
    return result.value


class _NoExecMount:
    f_flag = getattr(os, "ST_NOEXEC", 8)


class TestTheInterpreterNamesFromTheInterpretersDirectory:
    def test_a_venv_layout_writes_no_script_and_lists_the_directory(
        self, tmp_path, search_dir, monkeypatch
    ):
        venv_bin = _venv_layout(tmp_path, "python")
        (venv_bin / "python3").symlink_to("python")
        monkeypatch.setattr(sys, "executable", str(venv_bin / "python"))
        programs = bounded_runner.resolve_executables(["python3", "python"], "test")
        assert programs.script_names == ()
        assert programs.script_shell == ""
        assert programs.search_path == str(venv_bin)
        assert programs.files == (_INTERPRETER,)
        paths = {dependency.path for dependency in programs.dependencies}
        assert {str(venv_bin / "python3"), str(venv_bin / "python")} <= paths

    def test_a_name_the_directory_lacks_gets_a_script(
        self, tmp_path, search_dir, monkeypatch
    ):
        venv_bin = _venv_layout(tmp_path, "python3")
        monkeypatch.setattr(sys, "executable", str(venv_bin / "python3"))
        shell = _with_sh(search_dir)
        programs = bounded_runner.resolve_executables(["python3", "python"], "test")
        assert programs.script_names == ("python",)
        assert programs.script_shell == shell
        assert programs.search_path == str(venv_bin)

    def test_a_versioned_start_beside_another_python3_gets_a_script(
        self, tmp_path, search_dir, monkeypatch
    ):
        layout = _made(tmp_path / "interp").resolve()
        started = _linked_interpreter(layout, "python3.12")
        _script(layout / "python3", "/bin/false")
        monkeypatch.setattr(sys, "executable", str(started))
        _with_sh(search_dir)
        programs = bounded_runner.resolve_executables(["python3"], "test")
        assert programs.script_names == ("python3",)
        assert str(layout) not in programs.search_path.split(os.pathsep)

    def test_a_direct_name_s_link_chain_is_a_dependency(
        self, tmp_path, search_dir, monkeypatch
    ):
        base = tmp_path.resolve()
        hop = _linked_interpreter(_made(base / "w"), "python3.12")
        venv_bin = _venv_layout(base, "python")
        (venv_bin / "python3").symlink_to(hop)
        monkeypatch.setattr(sys, "executable", str(venv_bin / "python"))
        assert (
            bounded_runner.resolve_executables(["python3"], "test").script_names == ()
        )
        with pytest.raises(ConfigurationError) as info:
            _resolved_under(["python3"], (str(base / "w"),))
        text = str(info.value)
        assert "'python3'" in text
        assert str(hop) in text

    @linux_only
    def test_a_needed_script_on_a_noexec_mount_is_refused_before_the_spawn(
        self, tmp_path, search_dir, spawned, monkeypatch
    ):
        started = _linked_interpreter(_made(tmp_path / "interp"), "python3.12")
        monkeypatch.setattr(sys, "executable", str(started))
        _with_sh(search_dir)
        monkeypatch.setattr(os, "statvfs", lambda path: _NoExecMount())
        with pytest.raises(ConfigurationError) as info:
            BoundedRunner(isolation_probe=_supported).run(
                BOUNDED_TOOL_ENTRY_POINT,
                _declaring("python3"),
                ComputeBounds(wall_seconds=PATIENCE_SECONDS),
                required=IsolationLevel.ISOLATED,
            )
        text = str(info.value)
        assert "'python3'" in text
        assert "noexec" in text
        assert "TMPDIR" in text
        assert spawned == []

    @linux_only
    def test_the_venv_names_run_in_the_child_with_no_script_even_on_noexec(
        self, tmp_path, search_dir, monkeypatch
    ):
        venv_bin = _venv_layout(tmp_path, "python")
        (venv_bin / "python3").symlink_to("python")
        monkeypatch.setattr(sys, "executable", str(venv_bin / "python"))
        monkeypatch.setattr(os, "statvfs", lambda path: _NoExecMount())
        seen = _report_names(tmp_path, _declaring("python3", "python"))
        assert seen["path"] == str(venv_bin)
        assert ".bin" not in seen["listed"]
        for name in ("python3", "python"):
            status, out, err = seen["ran"][name]
            assert status == 0, err
            assert out.strip() == str(venv_bin / name)


def test_resolve_executables_takes_no_write_grants():
    import inspect

    parameters = inspect.signature(bounded_runner.resolve_executables).parameters
    assert "write_grants" not in parameters


def test_the_startup_set_reads_the_names_its_owners_keep(tmp_path, monkeypatch):
    """The script started, what it loads and the environment file, as their owners name them.

    The worker and the confinement module are named by the modules themselves,
    so neither path is written twice; the launcher's own paths are checked
    against them, so a move of either file reddens here.
    """
    moved_worker = tmp_path / "moved" / "wire.py"
    moved_module = tmp_path / "moved" / "kernel.py"
    monkeypatch.setattr(protocol, "__file__", str(moved_worker))
    monkeypatch.setattr(confinement, "__file__", str(moved_module))
    monkeypatch.setattr(confinement, "_VENV_CONFIG", "renamed.cfg")
    script = tmp_path / "w" / "script.py"
    found = {
        dependency.path
        for dependency in bounded_runner._startup_dependencies(
            str(script), confinement.InterpreterLayout.current()
        )
    }
    assert str(script) in found
    assert os.path.realpath(moved_worker) in found
    assert os.path.realpath(moved_module) in found
    assert os.path.join(os.path.dirname(sys.executable), "renamed.cfg") in found


def test_the_launcher_loads_the_files_the_startup_set_names():
    """The launcher finds its two files by path, and the runner reads the modules' own paths."""
    assert launcher._worker.__file__ == os.path.realpath(protocol.__file__)
    assert launcher._CONFINEMENT_PATH == os.path.realpath(confinement.__file__)


class TestTheTaskScopeLauncher:
    """The launcher runs before any confinement, so it is never the agent's PATH's pick."""

    def test_it_is_looked_up_on_the_fixed_system_path_never_the_agent_s(
        self, tmp_path, monkeypatch
    ):
        planted = _script(_made(tmp_path / "planted") / "systemd-run", "/bin/sh")
        system = _made(tmp_path / "system")
        real = _script(system / "systemd-run", "/bin/sh")
        monkeypatch.setenv("PATH", str(planted.parent))
        monkeypatch.setattr(bounded_runner, "_LAUNCHER_DIRECTORIES", (str(system),))
        assert bounded_runner._task_launcher() == os.path.realpath(real)
        empty = _made(tmp_path / "empty")
        monkeypatch.setattr(bounded_runner, "_LAUNCHER_DIRECTORIES", (str(empty),))
        assert bounded_runner._task_launcher() is None

    @linux_only
    @task_scope_only
    def test_a_launcher_planted_first_on_the_agent_s_path_is_not_the_scope_s(
        self, tmp_path, monkeypatch
    ):
        planted = _script(_made(tmp_path / "planted") / "systemd-run", "/bin/sh")
        monkeypatch.setenv(
            "PATH", os.pathsep.join([str(planted.parent), os.environ.get("PATH", "")])
        )
        scope = bounded_runner._task_scope()
        assert not isinstance(scope, str), scope
        assert os.path.realpath(scope.launcher) != os.path.realpath(planted)
        assert not scope.launcher.startswith(str(tmp_path))

    @pytest.mark.usefixtures("writer_imported")
    @linux_only
    def test_a_write_grant_holding_the_launcher_is_refused_before_the_spawn(
        self, tmp_path, spawned, monkeypatch
    ):
        grant = _made(tmp_path / "grant").resolve()
        launcher = _script(grant / "systemd-run", "/bin/sh")
        monkeypatch.setattr(
            bounded_runner,
            "_task_scope",
            lambda: bounded_runner._TaskScope(str(launcher), str(tmp_path)),
        )
        with pytest.raises(ConfigurationError) as info:
            BoundedRunner(isolation_probe=_supported).run(
                BOUNDED_TOOL_ENTRY_POINT,
                _carrying(_WRITER, str(grant)),
                ComputeBounds(max_tasks=8, wall_seconds=PATIENCE_SECONDS),
                required=IsolationLevel.ISOLATED,
            )
        text = str(info.value)
        assert "launcher" in text
        assert str(launcher) in text
        assert spawned == []


_REPORT_THE_WORK_DIR = """
request = read_request()
send(request["result_fd"], handshake(isolation=request["required"]) + result(value={
    "work_dir": request["work_dir"],
    "cwd": os.getcwd(),
    "grants": request["grants"],
}))
"""


def _report_work_dir(tmp_path: Path, arguments: dict[str, Any]) -> dict[str, Any]:
    script = tmp_path / "work_dir_reporting_worker.py"
    script.write_text(
        f"PROTOCOL = {protocol.PROTOCOL_VERSION}\n"
        + _FAKE_PRELUDE
        + _REPORT_THE_WORK_DIR,
        encoding="ascii",
    )
    runner = BoundedRunner(str(script), isolation_probe=_supported)
    result = runner.run(
        BOUNDED_TOOL_ENTRY_POINT,
        arguments,
        ComputeBounds(wall_seconds=PATIENCE_SECONDS),
        required=IsolationLevel.ISOLATED,
    )
    assert isinstance(result.value, dict)
    return result.value


@pytest.fixture
def linked_grants(tmp_path: Path) -> dict[str, Path]:
    """A granted root /w, and a directory outside every grant a link can name."""
    base = tmp_path.resolve()
    root = _made(base / "w")
    outside = _made(base / "outside")
    (outside / "file.txt").write_text("outside\n")
    return {"base": base, "w": root, "outside": outside}


@linux_only
class TestALinkOnAGrantsPath:
    """A link on the way to a grant that the same dispatch may write is refused."""

    def test_a_directory_link_that_is_itself_a_nested_grant(
        self, linked_grants, spawned
    ):
        root, outside = linked_grants["w"], linked_grants["outside"]
        link = root / "out"
        link.symlink_to(outside)
        runner = BoundedRunner(isolation_probe=_supported)
        with pytest.raises(ConfigurationError) as info:
            _writing_dispatch(runner, str(root), str(link))
        assert str(link) in str(info.value)
        assert str(root) in str(info.value)
        assert not isinstance(info.value, SandboxUnavailableError)
        assert spawned == []
        assert list(outside.iterdir()) == [outside / "file.txt"]

    def test_a_reading_dispatch_under_the_same_bag_is_refused_too(
        self, linked_grants, spawned
    ):
        root, outside = linked_grants["w"], linked_grants["outside"]
        link = root / "out"
        link.symlink_to(outside)
        importlib.import_module(_READER.partition(":")[0])
        runner = BoundedRunner(isolation_probe=_supported)
        with pytest.raises(ConfigurationError) as info:
            runner.run(
                BOUNDED_TOOL_ENTRY_POINT,
                _carrying(_READER, str(root), str(link)),
                ComputeBounds(wall_seconds=PATIENCE_SECONDS),
                required=IsolationLevel.ISOLATED,
            )
        assert str(link) in str(info.value)
        assert str(root) in str(info.value)
        assert spawned == []

    def test_a_file_link_that_is_a_nested_grant(self, linked_grants, spawned):
        root, outside = linked_grants["w"], linked_grants["outside"]
        link = root / "file.txt"
        link.symlink_to(outside / "file.txt")
        runner = BoundedRunner(isolation_probe=_supported)
        with pytest.raises(ConfigurationError) as info:
            _writing_dispatch(runner, str(root), str(link))
        assert str(link) in str(info.value)
        assert spawned == []

    def test_a_directory_link_in_the_middle_of_a_nested_grant(
        self, linked_grants, spawned
    ):
        root, outside = linked_grants["w"], linked_grants["outside"]
        _made(outside / "inner")
        link = root / "via"
        link.symlink_to(outside)
        runner = BoundedRunner(isolation_probe=_supported)
        with pytest.raises(ConfigurationError) as info:
            _writing_dispatch(runner, str(root), str(link / "inner"))
        assert str(link) in str(info.value)
        assert spawned == []

    @pytest.mark.usefixtures("writer_imported")
    def test_a_nested_grant_that_is_a_real_directory_is_accepted(
        self, linked_grants, tmp_path
    ):
        root = linked_grants["w"]
        nested = _made(root / "out")
        seen = _report_work_dir(tmp_path, _carrying(_WRITER, str(root), str(nested)))
        assert seen["grants"]["write_dirs"] == [str(root), str(nested)]

    @pytest.mark.usefixtures("writer_imported")
    def test_a_host_link_the_dispatch_cannot_write_is_resolved_once(
        self, linked_grants, tmp_path
    ):
        """A link outside every write grant is followed by the parent, and the real path sent."""
        base, root = linked_grants["base"], linked_grants["w"]
        alias = base / "alias"
        alias.symlink_to(root)
        seen = _report_work_dir(tmp_path, _carrying(_WRITER, str(alias)))
        assert seen["grants"]["write_dirs"] == [str(root)]

    def test_a_read_grant_is_sent_as_its_real_path(self, linked_grants, tmp_path):
        base, outside = linked_grants["base"], linked_grants["outside"]
        alias = base / "alias"
        alias.symlink_to(outside)
        seen = _report_work_dir(tmp_path, _carrying(_READER, str(alias)))
        assert seen["grants"]["read_dirs"] == [str(outside)]


def _granted_link_refusal(path: str, roots: list[str]) -> Optional[str]:
    """The refusal the parent gives a granted path, from its one checked walk."""
    return bounded_runner._walk_refusal(
        "the granted path", protocol.link_walk(path, ()).against(roots)
    )


@linux_only
class TestALinkOutsideTheWritablePathsIsNoReason:
    def test_a_link_outside_every_write_grant_is_no_reason(self, linked_grants):
        base, root, outside = (
            linked_grants["base"],
            linked_grants["w"],
            linked_grants["outside"],
        )
        alias = base / "alias"
        alias.symlink_to(outside)
        assert _granted_link_refusal(str(alias), [str(root)]) is None


@linux_only
class TestOriginRulesAreSentAsRealPaths:
    def test_a_tool_module_reached_through_a_link_is_sent_as_its_real_path(
        self, tmp_path, monkeypatch
    ):
        real = _made(tmp_path.resolve() / "real-project")
        alias = tmp_path.resolve() / "project-alias"
        alias.symlink_to(real)
        (real / "canon_origin_tool.py").write_text("VALUE = 1\n")
        monkeypatch.syspath_prepend(str(alias))
        importlib.invalidate_caches()
        try:
            seen = _report(
                tmp_path,
                BOUNDED_TOOL_ENTRY_POINT,
                {
                    "tool": "canon_origin_tool:SomeTool",
                    "construction": {},
                    "tool_input": {},
                },
                IsolationLevel.ISOLATED,
            )
        finally:
            sys.modules.pop("canon_origin_tool", None)
        origins = seen["origins"]
        assert str(real / "canon_origin_tool.py") in origins["read_files"]
        assert str(real) in origins["list_dirs"]
        for paths in origins.values():
            for path in paths:
                assert not path.startswith(str(alias)), path
                assert os.path.realpath(path) == path, path


@linux_only
class TestTheTempDirectoryUnderAWriteGrant:
    """The work directory is made where no write grant of the dispatch reaches."""

    def test_a_grant_of_the_temp_directory_itself_is_refused(self, work_root, spawned):
        runner = BoundedRunner(isolation_probe=_supported)
        with pytest.raises(ConfigurationError) as info:
            _writing_dispatch(runner, str(work_root.path))
        text = str(info.value)
        assert os.path.realpath(work_root.path) in text
        assert "inside it" in text
        assert not isinstance(info.value, SandboxUnavailableError)
        assert spawned == []

    def test_a_grant_that_holds_the_temp_directory_is_refused(self, work_root, spawned):
        runner = BoundedRunner(isolation_probe=_supported)
        with pytest.raises(ConfigurationError) as info:
            _writing_dispatch(runner, str(work_root.path.parent))
        assert "inside it" in str(info.value)
        assert spawned == []

    def test_a_read_grant_of_the_temp_directory_is_not_refused(
        self, work_root, tmp_path
    ):
        seen = _report_work_dir(tmp_path, _carrying(_READER, str(work_root.path)))
        assert seen["grants"]["read_dirs"] == [os.path.realpath(work_root.path)]

    @pytest.mark.usefixtures("writer_imported")
    def test_a_grant_inside_the_temp_directory_is_accepted(self, tmp_path, monkeypatch):
        temp = _made(tmp_path.resolve() / "own-temp")
        inside = _made(temp / "project")
        monkeypatch.setattr(tempfile, "tempdir", str(temp))
        seen = _report_work_dir(tmp_path, _carrying(_WRITER, str(inside)))
        assert seen["grants"]["write_dirs"] == [str(inside)]
        assert sorted(p.name for p in temp.iterdir()) == ["project"]


@linux_only
class TestTheWorkDirectoryTheRequestNames:
    def test_the_request_names_the_real_path_the_child_runs_in(
        self, tmp_path, monkeypatch
    ):
        real = _made(tmp_path.resolve() / "real-temp")
        alias = tmp_path.resolve() / "temp-alias"
        alias.symlink_to(real)
        monkeypatch.setattr(tempfile, "tempdir", str(alias))
        seen = _report_work_dir(tmp_path, _carrying(_READER))
        assert seen["work_dir"] == seen["cwd"]
        assert seen["work_dir"] == os.path.realpath(seen["work_dir"])
        assert os.path.dirname(seen["work_dir"]) == str(real)


@linux_only
class TestTheUnresolvedLibraryPathsAreStartupDependencies:
    """The interpreter looks its libraries up by the paths it reports, links and all."""

    @pytest.fixture
    def aliased(self, tmp_path: Path) -> dict[str, Path]:
        base = tmp_path.resolve()
        real = _made(base / "srv" / "py")
        _made(real / "lib" / "site-packages")
        _made(real / "bin")
        aliases = _made(base / "aliases")
        (aliases / "py").symlink_to(real)
        return {"base": base, "aliases": aliases, "alias": aliases / "py"}

    def test_a_library_path_through_a_written_link_is_refused(self, aliased):
        site = str(aliased["alias"] / "lib" / "site-packages")
        layout = dataclasses.replace(
            confinement.InterpreterLayout.current(), purelib=site, platlib=site
        )
        reason = bounded_runner._dependency_refusal(
            bounded_runner._startup_dependencies(
                str(aliased["base"] / "w" / "worker.py"), layout
            ),
            [str(aliased["aliases"])],
        )
        assert reason is not None
        assert str(aliased["alias"]) in reason and str(aliased["aliases"]) in reason

    @pytest.mark.parametrize("key", ["home", "Home", "HOME", " home "])
    def test_the_environment_file_s_home_through_a_written_link_is_refused(
        self, key, aliased, monkeypatch
    ):
        venv = _made(aliased["base"] / "venv")
        started = _linked_interpreter(venv / "bin", "python")
        (venv / "pyvenv.cfg").write_text(
            f"include-system-site-packages = false\n{key}= {aliased['alias'] / 'bin'}\n"
        )
        monkeypatch.setattr(sys, "executable", str(started))
        reason = bounded_runner._dependency_refusal(
            bounded_runner._startup_dependencies(
                str(aliased["base"] / "w" / "worker.py"),
                confinement.InterpreterLayout.current(),
            ),
            [str(aliased["aliases"])],
        )
        assert reason is not None
        assert "home" in reason and str(aliased["alias"]) in reason

    def test_a_home_no_write_grant_holds_is_no_reason(self, aliased, monkeypatch):
        venv = _made(aliased["base"] / "venv")
        started = _linked_interpreter(venv / "bin", "python")
        (venv / "pyvenv.cfg").write_text(f"home = {aliased['alias'] / 'bin'}\n")
        monkeypatch.setattr(sys, "executable", str(started))
        reason = bounded_runner._dependency_refusal(
            bounded_runner._startup_dependencies(
                str(aliased["base"] / "w" / "worker.py"),
                confinement.InterpreterLayout.current(),
            ),
            [str(_made(aliased["base"] / "elsewhere"))],
        )
        assert reason is None


@linux_only
class TestAToolModuleThroughALinkIsNamedAsTheModule:
    """The link refusal of an origin names the tool's module, not a grant."""

    def test_the_refusal_names_the_module_path_and_its_remedy(
        self, tmp_path, monkeypatch, spawned
    ):
        base = tmp_path.resolve()
        shared = _made(base / "shared")
        project = _made(base / "project")
        (project / "lib").symlink_to(shared)
        (shared / "linked_origin_tool.py").write_text(
            "from fairlib.modules.security.sandbox_selftest import SelftestTool\n"
        )
        monkeypatch.syspath_prepend(str(project / "lib"))
        importlib.invalidate_caches()
        importlib.import_module("linked_origin_tool")
        runner = BoundedRunner(isolation_probe=_supported)
        try:
            with pytest.raises(ConfigurationError) as info:
                runner.run(
                    BOUNDED_TOOL_ENTRY_POINT,
                    _carrying("linked_origin_tool:SelftestTool", str(project)),
                    ComputeBounds(wall_seconds=PATIENCE_SECONDS),
                    required=IsolationLevel.ISOLATED,
                )
        finally:
            sys.modules.pop("linked_origin_tool", None)
        text = str(info.value)
        assert "the tool's module path" in text
        assert "the granted path" not in text
        assert "import the tool from its real path" in text
        assert str(project / "lib") in text
        assert spawned == []


@linux_only
class TestTheParentAndTheChildShareTheWrittenLinkTest:
    """The link check of a granted path is the worker's link_beneath."""

    @pytest.fixture
    def spied(self, monkeypatch) -> list[tuple[str, ...]]:
        real = protocol.link_beneath
        seen: list[tuple[str, ...]] = []

        def spy(entries, roots):
            seen.append(tuple(entries))
            return real(entries, roots)

        monkeypatch.setattr(protocol, "link_beneath", spy)
        return seen

    def test_a_granted_link_keeps_its_wording(self, tmp_path, spied):
        base = tmp_path.resolve()
        root = _made(base / "w")
        (root / "out").symlink_to(_made(base / "outside"))
        reason = _granted_link_refusal(str(root / "out"), [str(root)])
        assert reason == (
            f"the granted path {root / 'out'} is a link, which lies under "
            f"the writable path {root}"
        )
        assert spied

    def test_a_path_reached_through_a_granted_link_keeps_its_wording(
        self, tmp_path, spied
    ):
        base = tmp_path.resolve()
        root = _made(base / "w")
        _made(base / "outside" / "sub")
        (root / "out").symlink_to(base / "outside")
        granted = str(root / "out" / "sub")
        reason = _granted_link_refusal(granted, [str(root)])
        assert reason == (
            f"the granted path {granted} is reached through the link "
            f"{root / 'out'}, which lies under the writable path {root}"
        )
        assert spied

    def test_a_granted_path_beneath_a_grant_with_no_link_is_no_reason(
        self, tmp_path, spied
    ):
        base = tmp_path.resolve()
        root = _made(base / "w")
        _made(root / "out")
        reason = _granted_link_refusal(str(root / "out"), [str(root)])
        assert reason is None
        assert spied


def _swap_after_lookup(
    monkeypatch: pytest.MonkeyPatch, swapped: Path, target: Path
) -> list[str]:
    """Replace swapped with a link to target right after the parent's first lookup of it."""
    real_lookup = protocol.lookup_entries
    done: list[str] = []

    def lookup_then_swap(path: str) -> object:
        answer = real_lookup(path)
        if path == str(swapped) and not done:
            os.rename(swapped, swapped.with_name(swapped.name + ".moved"))
            os.symlink(target, swapped)
            done.append(path)
        return answer

    monkeypatch.setattr(protocol, "lookup_entries", lookup_then_swap)
    return done


def _sent_paths(seen: dict[str, Any]) -> list[str]:
    return [path for paths in seen["grants"].values() for path in paths]


@linux_only
class TestTheParentSendsThePathItsCheckedWalkReached:
    """No path the parent sends comes from a lookup after the one it checked."""

    @pytest.mark.usefixtures("writer_imported")
    def test_a_write_grant_swapped_for_a_link_after_its_walk_sends_the_reached_path(
        self, linked_grants, tmp_path, monkeypatch
    ):
        root, outside = linked_grants["w"], linked_grants["outside"]
        nested = _made(root / "out")
        done = _swap_after_lookup(monkeypatch, nested, outside)
        seen = _report_work_dir(tmp_path, _carrying(_WRITER, str(root), str(nested)))
        assert done, "the swap never ran"
        for path in _sent_paths(seen):
            assert not (path == str(outside) or path.startswith(str(outside) + "/"))
        assert seen["grants"]["write_dirs"] == [str(root), str(nested)]

    def test_a_tool_module_swapped_for_a_link_after_its_walk_sends_the_reached_path(
        self, tmp_path, monkeypatch
    ):
        base = tmp_path.resolve()
        real = _made(base / "real-project")
        outside = _made(base / "outside")
        module = real / "swapped_origin_tool.py"
        module.write_text("VALUE = 1\n")
        (outside / "swapped_origin_tool.py").write_text("VALUE = 2\n")
        monkeypatch.syspath_prepend(str(real))
        importlib.invalidate_caches()
        real_lookup = protocol.lookup_entries
        done: list[str] = []

        def lookup_then_swap(path: str) -> object:
            answer = real_lookup(path)
            if path == str(module) and not done:
                module.unlink()
                module.symlink_to(outside / "swapped_origin_tool.py")
                done.append(path)
            return answer

        monkeypatch.setattr(protocol, "lookup_entries", lookup_then_swap)
        try:
            seen = _report(
                tmp_path,
                BOUNDED_TOOL_ENTRY_POINT,
                {
                    "tool": "swapped_origin_tool:SomeTool",
                    "construction": {},
                    "tool_input": {},
                },
                IsolationLevel.ISOLATED,
            )
        finally:
            sys.modules.pop("swapped_origin_tool", None)
        assert done, "the swap never ran"
        origins = seen["origins"]
        assert str(module) in origins["read_files"]
        for paths in origins.values():
            for path in paths:
                assert not path.startswith(str(outside)), path

    @pytest.mark.usefixtures("writer_imported")
    def test_the_startup_and_temp_checks_read_the_reached_write_grants(
        self, linked_grants, tmp_path, monkeypatch
    ):
        base, root = linked_grants["base"], linked_grants["w"]
        alias = base / "alias"
        alias.symlink_to(root)
        checked: list[tuple[str, ...]] = []
        real_refusal = bounded_runner._dependency_refusal

        def spy(dependencies, write_grants):
            checked.append(tuple(write_grants))
            return real_refusal(dependencies, write_grants)

        monkeypatch.setattr(bounded_runner, "_dependency_refusal", spy)
        seen = _report_work_dir(tmp_path, _carrying(_WRITER, str(alias)))
        assert seen["grants"]["write_dirs"] == [str(root)]
        assert checked, "no dependency check ran"
        for grants in checked:
            assert grants == (str(root),), checked

    def test_a_host_link_no_bag_path_holds_is_walked_once_and_its_reached_path_sent(
        self, linked_grants, tmp_path, monkeypatch
    ):
        base, outside = linked_grants["base"], linked_grants["outside"]
        alias = base / "alias"
        alias.symlink_to(outside)
        real_lookup = protocol.lookup_entries
        walked: list[str] = []

        def counting(path: str) -> object:
            if path == str(alias):
                walked.append(path)
            return real_lookup(path)

        monkeypatch.setattr(protocol, "lookup_entries", counting)
        real_realpath = os.path.realpath
        resolved: list[str] = []

        def realpath_spy(path: Any, *args: Any, **kwargs: Any) -> Any:
            resolved.append(os.fspath(path))
            return real_realpath(path, *args, **kwargs)

        monkeypatch.setattr(bounded_runner.os.path, "realpath", realpath_spy)
        seen = _report_work_dir(tmp_path, _carrying(_READER, str(alias)))
        assert seen["grants"]["read_dirs"] == [str(outside)]
        assert walked == [str(alias)]
        assert str(alias) not in resolved

    def test_a_path_whose_walk_cannot_finish_is_refused_with_nothing_writable(
        self, spawned, monkeypatch
    ):
        module = importlib.import_module(_READER.partition(":")[0])
        origin = os.path.dirname(os.path.realpath(module.__file__ or ""))
        real_lookup = protocol.lookup_entries

        def unfinished_for_the_origin(path: str) -> object:
            if path == origin:
                return f"{path} passes through more than 40 links"
            return real_lookup(path)

        monkeypatch.setattr(protocol, "lookup_entries", unfinished_for_the_origin)
        runner = BoundedRunner(isolation_probe=_supported)
        with pytest.raises(ConfigurationError) as info:
            runner.run(
                BOUNDED_TOOL_ENTRY_POINT,
                _carrying(_READER),
                ComputeBounds(wall_seconds=PATIENCE_SECONDS),
                required=IsolationLevel.ISOLATED,
            )
        assert "the tool's module path" in str(info.value)
        assert "cannot be checked" in str(info.value)
        assert "more than 40 links" in str(info.value)
        assert spawned == []


@linux_only
class TestALinkInsideALibraryRoot:
    """A link at the top of a library directory is a startup dependency."""

    @pytest.fixture
    def site(self, tmp_path: Path) -> dict[str, Any]:
        base = tmp_path.resolve()
        site = _made(base / "site")
        layout = dataclasses.replace(
            confinement.InterpreterLayout.current(),
            purelib=str(site),
            platlib=str(site),
        )
        return {
            "base": base,
            "site": site,
            "w": _made(base / "w"),
            "layout": layout,
            "worker": str(base / "worker" / "worker.py"),
        }

    def test_a_linked_pth_file_into_a_write_grant_is_refused(self, site):
        (site["w"] / "x.pth").write_text("import os\n")
        (site["site"] / "x.pth").symlink_to(site["w"] / "x.pth")
        reason = bounded_runner._dependency_refusal(
            bounded_runner._startup_dependencies(site["worker"], site["layout"]),
            [str(site["w"])],
        )
        assert reason is not None
        assert str(site["site"] / "x.pth") in reason and str(site["w"]) in reason

    def test_a_linked_package_that_holds_a_write_grant_is_refused(self, site):
        package = _made(site["base"] / "store" / "pkg")
        (site["site"] / "pkg").symlink_to(package)
        grant = _made(package / "out")
        reason = bounded_runner._dependency_refusal(
            bounded_runner._startup_dependencies(site["worker"], site["layout"]),
            [str(grant)],
        )
        assert reason is not None
        assert str(package) in reason and str(grant) in reason

    def test_a_linked_entry_into_a_place_no_grant_holds_is_no_reason(self, site):
        elsewhere = _made(site["base"] / "store")
        (elsewhere / "x.pth").write_text("import os\n")
        (site["site"] / "x.pth").symlink_to(elsewhere / "x.pth")
        reason = bounded_runner._dependency_refusal(
            bounded_runner._startup_dependencies(site["worker"], site["layout"]),
            [str(site["w"])],
        )
        assert reason is None


@supported_host_only
class TestAnIsolatedRunIsNamedForItsTool:
    """An isolated run's errors after the spawn name the run, never a grant's label."""

    def test_a_tripped_wall_bound_names_the_tool(self):
        with pytest.raises(ResourceBoundExceededError) as info:
            BoundedRunner().run(
                _entry("spin"),
                {"seconds": 5.0},
                ComputeBounds(wall_seconds=1.0),
                required=IsolationLevel.ISOLATED,
                label="my_tool",
            )
        text = str(info.value)
        assert "tool 'my_tool'" in text
        assert "module path" not in text and "granted path" not in text

    def test_a_tripped_wall_bound_with_no_label_names_the_entry_point(self):
        with pytest.raises(ResourceBoundExceededError) as info:
            BoundedRunner().run(
                _entry("spin"),
                {"seconds": 5.0},
                ComputeBounds(wall_seconds=1.0),
                required=IsolationLevel.ISOLATED,
            )
        text = str(info.value)
        assert _entry("spin") in text
        assert "module path" not in text and "granted path" not in text


_REFUSED_LOADER = "it is loaded by /nix/store/x/ld-linux.so.2, which lies elsewhere"


@linux_only
class TestTheLoaderRefusalReachesTheCaller:
    """A refused loader grant the handshake attests is named on a load failure only."""

    def _handshake(self) -> str:
        return f"handshake(library_refusal={_REFUSED_LOADER!r})"

    def test_a_raised_import_error_names_it(self, tmp_path):
        raised = "{'type_name': 'ImportError', 'text': 'libgcc_s.so.1: cannot open'}"
        body = f"send(fd, {self._handshake()} + result('raised', raised={raised}))\n"
        result = _run_fake(tmp_path, body)
        assert result.raised is not None
        assert result.raised.type_name == "ImportError"
        assert result.raised.text.startswith("libgcc_s.so.1: cannot open")
        assert _REFUSED_LOADER in result.raised.text

    def test_a_module_that_did_not_import_names_it(self, tmp_path):
        body = (
            f"send(fd, {self._handshake()} + result('not_importable', "
            "text='ImportError: libz.so.1'))\nos._exit(65)\n"
        )
        with pytest.raises(SandboxWorkerError) as caught:
            _run_fake(tmp_path, body)
        assert "ImportError: libz.so.1" in str(caught.value)
        assert _REFUSED_LOADER in str(caught.value)

    def test_a_run_that_returned_is_unchanged(self, tmp_path):
        body = f"send(fd, {self._handshake()} + result(value=[1, None]))\n"
        result = _run_fake(tmp_path, body)
        assert result.value == [1, None] and result.raised is None

    def test_another_raise_is_unchanged(self, tmp_path):
        raised = "{'type_name': 'ValueError', 'text': 'bad'}"
        body = f"send(fd, {self._handshake()} + result('raised', raised={raised}))\n"
        result = _run_fake(tmp_path, body)
        assert result.raised == RaisedInChild("ValueError", "bad")

    def test_a_raised_import_error_without_a_reason_is_unchanged(self, tmp_path):
        raised = "{'type_name': 'ImportError', 'text': 'no libz'}"
        body = f"send(fd, handshake() + result('raised', raised={raised}))\n"
        result = _run_fake(tmp_path, body)
        assert result.raised == RaisedInChild("ImportError", "no libz")


def _refused_before_any_spawn(tool: str, prefix: str) -> ConfigurationError:
    runner = BoundedRunner(isolation_probe=_supported)
    with pytest.raises(ConfigurationError) as info:
        runner.run(
            BOUNDED_TOOL_ENTRY_POINT,
            _carrying(tool, prefix),
            ComputeBounds(wall_seconds=PATIENCE_SECONDS),
            required=IsolationLevel.ISOLATED,
        )
    assert not isinstance(info.value, SandboxUnavailableError)
    return info.value


@linux_only
class TestAnOverWideGrantIsRefusedBeforeAnySpawn:
    def test_a_bag_granting_root_is_refused_before_any_process_starts(
        self, spawned, work_root
    ):
        refusal = _refused_before_any_spawn(_READER, "/")
        assert "would grant the whole of it" in str(refusal)
        assert spawned == []
        assert list(work_root.path.iterdir()) == []

    def test_a_bag_granting_the_fairlib_package_is_refused(self, spawned, work_root):
        package = os.path.realpath(os.path.dirname(bounded_runner.__file__) + "/../..")
        refusal = _refused_before_any_spawn(_READER, package)
        assert "never granted" in str(refusal)
        assert spawned == []

    @pytest.mark.usefixtures("writer_imported")
    def test_a_write_grant_holding_the_fairlib_configuration_is_refused(
        self, spawned, work_root
    ):
        config = os.path.realpath(
            os.path.join(os.path.dirname(bounded_runner.__file__), "../../config")
        )
        refusal = _refused_before_any_spawn(_WRITER, config)
        assert "never granted" in str(refusal)
        assert spawned == []


def _kind_of(call: Any) -> SandboxWorkerError.Kind:
    with pytest.raises(SandboxWorkerError) as caught:
        call()
    assert type(caught.value) is SandboxWorkerError
    return caught.value.kind


def _start_fails(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    def refuse(*args: Any, **kwargs: Any) -> Any:
        raise OSError(errno.EAGAIN, "Resource temporarily unavailable")

    monkeypatch.setattr(bounded_runner.subprocess, "Popen", refuse)
    _run("echo", {"value": 1})


def _cancelled(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    cancel = threading.Event()
    cancel.set()
    BoundedRunner().run(_entry("echo"), {}, ComputeBounds(), cancel=cancel)


_KIND_SITES = {
    "entry_point": lambda mp, tp: BoundedRunner().run(
        "fairlib_no_such_package.module:function", {}, ComputeBounds()
    ),
    "request": lambda mp, tp: _run("echo", {"value": float("nan")}),
    "start": _start_fails,
    "internal": lambda mp, tp: BoundedRunner(worker_path=str(tp / "gone.py")).run(
        _entry("echo"), {}, ComputeBounds()
    ),
    "cancelled": _cancelled,
    "died": lambda mp, tp: _run_fake(tp, "os._exit(3)\n"),
    "bad_reply": lambda mp, tp: _run_fake(
        tp, "send(fd, result() + result())\nos._exit(0)\n"
    ),
    "child_status": lambda mp, tp: _run_fake(
        tp,
        "send(fd, handshake() + result('not_serializable', text='x'))\nos._exit(67)\n",
    ),
}


@linux_only
class TestTheKindOfAWorkerError:
    @pytest.mark.parametrize("kind", sorted(_KIND_SITES))
    def test_each_raise_site_group_carries_its_kind(self, kind, monkeypatch, tmp_path):
        site = _KIND_SITES[kind]
        assert _kind_of(lambda: site(monkeypatch, tmp_path)) is (
            SandboxWorkerError.Kind(kind)
        )

    def test_the_child_status_maps_to_its_kind(self):
        from fairlib.core.bounded_io import ReplyReader

        Kind = SandboxWorkerError.Kind
        expected = {
            protocol.STATUS_BAD_REQUEST: Kind.REQUEST,
            protocol.STATUS_NOT_IMPORTABLE: Kind.ENTRY_POINT,
            protocol.STATUS_NOT_REGISTERED: Kind.ENTRY_POINT,
            protocol.STATUS_INTERNAL: Kind.INTERNAL,
            protocol.STATUS_NOT_RUNNABLE: Kind.START,
            protocol.STATUS_NOT_SERIALIZABLE: Kind.CHILD_STATUS,
            protocol.STATUS_CONFINEMENT_FAILED: Kind.CHILD_STATUS,
            protocol.STATUS_ISOLATION_FAILED: Kind.CHILD_STATUS,
            protocol.STATUS_SEAL_FAILED: Kind.CHILD_STATUS,
            protocol.STATUS_MEMORY: Kind.CHILD_STATUS,
        }
        assert set(expected) == protocol.STATUSES - {
            protocol.STATUS_OK,
            protocol.STATUS_RAISED,
        }
        reader = ReplyReader(
            "the entry point", ComputeBounds(), IsolationLevel.BOUNDED, 1000, 1
        )
        for status, kind in expected.items():
            failure = reader.failure(status, {"text": "x"})
            assert type(failure) is SandboxWorkerError
            assert failure.kind is kind, status

    def test_no_shipped_raise_site_leaves_the_kind_unknown(self):
        """Every SandboxWorkerError fairlib builds names a kind other than UNKNOWN."""
        import ast

        import fairlib

        package = Path(fairlib.__file__).parent
        unnamed: list[str] = []
        for source in sorted(package.rglob("*.py")):
            tree = ast.parse(source.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if not (
                    isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Name)
                    and node.func.id == "SandboxWorkerError"
                ):
                    continue
                kinds = [k.value for k in node.keywords if k.arg == "kind"]
                if not kinds or (
                    isinstance(kinds[0], ast.Attribute) and kinds[0].attr == "UNKNOWN"
                ):
                    unnamed.append(f"{source.relative_to(package)}:{node.lineno}")
        assert unnamed == []


@linux_only
class TestTheTripCarriesThePartialOutput:
    """A bound trip carries what the child wrote before it, bounded."""

    @staticmethod
    def _wall_trip(tmp_path: Path, body: str) -> ResourceBoundExceededError:
        with pytest.raises(ResourceBoundExceededError) as caught:
            _run_fake(
                tmp_path,
                body + "time.sleep(60)\n",
                ComputeBounds(wall_seconds=1.0),
            )
        assert caught.value.bound is Bound.WALL
        return caught.value

    def test_a_wall_trip_carries_the_partial_stdout(self, tmp_path):
        tripped = self._wall_trip(tmp_path, "os.write(1, b'partial-out')\n")
        assert tripped.stdout == "partial-out"
        assert tripped.stderr == ""
        assert "partial-out" not in str(tripped)

    def test_a_wall_trip_carries_the_partial_stderr(self, tmp_path):
        tripped = self._wall_trip(tmp_path, "os.write(2, b'partial-err')\n")
        assert tripped.stderr == "partial-err"
        assert tripped.stdout == ""

    @pytest.mark.parametrize(
        ("body", "bounds", "bound"),
        [
            (
                "os.kill(os.getpid(), signal.SIGXCPU)\ntime.sleep(60)\n",
                ComputeBounds(cpu_seconds=30.0, wall_seconds=PATIENCE_SECONDS),
                Bound.CPU,
            ),
            (
                "signal.signal(signal.SIGXFSZ, signal.SIG_DFL)\n"
                "os.kill(os.getpid(), signal.SIGXFSZ)\ntime.sleep(60)\n",
                ComputeBounds(file_bytes=1 << 16, wall_seconds=PATIENCE_SECONDS),
                Bound.FILE_SIZE,
            ),
            (
                "send(fd, handshake(address_space_bytes=1 << 28)"
                " + result('memory', text='out of memory'))\n"
                "os._exit(68)\n",
                ComputeBounds(memory_bytes=1 << 28, wall_seconds=PATIENCE_SECONDS),
                Bound.MEMORY,
            ),
        ],
        ids=["cpu", "file_size", "memory"],
    )
    def test_a_cpu_file_size_or_memory_trip_carries_the_partial_output(
        self, tmp_path, body, bounds, bound
    ):
        with pytest.raises(ResourceBoundExceededError) as caught:
            _run_fake(
                tmp_path,
                "os.write(1, b'partial-out')\nos.write(2, b'partial-err')\n" + body,
                bounds,
            )
        assert caught.value.bound is bound
        assert caught.value.stdout == "partial-out"
        assert caught.value.stderr == "partial-err"
        assert "partial-out" not in str(caught.value)

    def test_the_partial_output_is_bounded_by_output_bytes(self):
        with pytest.raises(ResourceBoundExceededError) as caught:
            _run(
                "flood",
                {"megabytes": 8, "stream": "stdout", "seconds": PATIENCE_SECONDS},
                ComputeBounds(output_bytes=4096, wall_seconds=PATIENCE_SECONDS),
            )
        assert caught.value.bound is Bound.OUTPUT
        assert caught.value.stdout is not None
        assert 0 < len(caught.value.stdout) <= 4096

    def test_the_partial_output_is_bounded_by_the_text_ceiling_without_output_bytes(
        self, tmp_path
    ):
        tripped = self._wall_trip(tmp_path, "os.write(1, b'x' * 40000)\n")
        assert tripped.stdout is not None
        assert len(tripped.stdout) == 16 * 1024
        assert tripped.stdout.endswith("...")
