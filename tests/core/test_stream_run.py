# tests/core/test_stream_run.py
"""A named Python run carried by nothing but exec: its frame, its reply and its verdict.

A backend scripted with replies stands for any backend, a misbehaving one included, and
a real LocalWorkspace run stands where only a real child can prove the clause. Every wait
carries a bound.
"""

from __future__ import annotations

import asyncio
import json
import os
import signal
import sys
from typing import Any, Coroutine, Mapping, Optional, Sequence

import pytest

from fairlib.core import config as config_mod
from fairlib.core import sandbox_worker as protocol
from fairlib.core.bounded_io import MAX_REPLY_BYTES, ReplyPump
from fairlib.core.errors import (
    ConfigurationError,
    ResourceBoundExceededError,
    SandboxUnavailableError,
    SandboxWorkerError,
)
from fairlib.core.interfaces.workspace import AbstractWorkspace
from fairlib.core.managed_workspace import ManagedWorkspace
from fairlib.core.sandbox import (
    BOUNDED_TOOL_ENTRY_POINT,
    Bound,
    BoundedResult,
    ComputeBounds,
    ExecConfinement,
    ExecResult,
    Isolation,
    IsolationLevel,
)
from fairlib.core.stream_run import child_settings_text, worker_command
from tests.modules.conftest import supported_host_only
from tests.modules.security.sandbox_helpers import (
    RUN_SCRIPT,
    SELFTEST_MODULE,
    isolation_supported,
    script_arguments,
)

BOUNDED = IsolationLevel.BOUNDED
ISOLATED = IsolationLevel.ISOLATED
ECHO = f"{SELFTEST_MODULE}:echo"
Kind = SandboxWorkerError.Kind

_PATIENCE = 60.0


def _frame(**fields: Any) -> bytes:
    frame = protocol.encode_frame(fields)
    assert frame is not None
    return frame


def _handshake(level: str = "bounded", /, **fields: Any) -> bytes:
    values: dict[str, Any] = {
        protocol.FIELD_FRAME: protocol.FRAME_HANDSHAKE,
        protocol.FIELD_PROTOCOL: protocol.PROTOCOL_VERSION,
        protocol.FIELD_ISOLATION: level,
        protocol.FIELD_PID: 12345,
        protocol.FIELD_GROUP_LEADER: True,
        protocol.FIELD_DUMPABLE: 0,
    }
    values.update(fields)
    return _frame(**values)


def _result(status: str = protocol.STATUS_OK, /, **fields: Any) -> bytes:
    values: dict[str, Any] = {
        protocol.FIELD_FRAME: protocol.FRAME_RESULT,
        protocol.FIELD_STATUS: status,
    }
    if status == protocol.STATUS_OK:
        values[protocol.FIELD_VALUE] = 3
    values.update(fields)
    return _frame(**values)


def _answer(
    stdout: bytes,
    *,
    exit_code: Optional[int] = 0,
    stderr: bytes = b"",
    level: IsolationLevel = BOUNDED,
    truncated: frozenset[str] = frozenset(),
    seconds: float = 0.25,
) -> ExecResult:
    return ExecResult(
        exit_code=exit_code,
        stdout=stdout,
        stderr=stderr,
        timed_out=exit_code is None,
        level=level,
        truncated=truncated,
        duration_seconds=seconds,
    )


class _Scripted(AbstractWorkspace):
    """A backend that runs nothing and answers what the test scripted."""

    def __init__(self, answer: Any = None, raises: Optional[BaseException] = None):
        self.answer = answer
        self.raises = raises
        self.calls: list[dict[str, Any]] = []

    @property
    def isolation(self) -> Isolation:
        return Isolation(levels=frozenset({BOUNDED, ISOLATED}), fairlib_inside=True)

    async def exec(
        self,
        command: Sequence[str],
        *,
        cwd: Optional[str],
        stdin: Optional[bytes],
        limits: ComputeBounds,
        required: IsolationLevel,
        confinement: ExecConfinement,
        label: str,
    ) -> ExecResult:
        self.calls.append(
            {
                "command": list(command),
                "cwd": cwd,
                "stdin": stdin,
                "limits": limits,
                "required": required,
                "confinement": confinement,
                "label": label,
            }
        )
        if self.raises is not None:
            raise self.raises
        return self.answer


def _await(call: Coroutine[Any, Any, Any]) -> Any:
    async def bounded_call() -> Any:
        return await asyncio.wait_for(call, _PATIENCE)

    return asyncio.run(bounded_call())


def _driver(
    backend: AbstractWorkspace,
    required: IsolationLevel = BOUNDED,
    tool_name: Optional[str] = None,
) -> ManagedWorkspace:
    return ManagedWorkspace(backend, None, required=required, tool_name=tool_name)


def _run(
    backend: AbstractWorkspace,
    *,
    entry: str = ECHO,
    payload: Optional[Mapping[str, Any]] = None,
    limits: Optional[ComputeBounds] = None,
    required: IsolationLevel = BOUNDED,
    tool_name: Optional[str] = None,
) -> BoundedResult:
    return _await(
        _driver(backend, required, tool_name).run_entry_point(
            entry, {"value": 3} if payload is None else payload, limits=limits
        )
    )


def _replying(stdout: bytes, **fields: Any) -> BoundedResult:
    return _run(_Scripted(_answer(stdout, **fields)))


def _sent_frame(backend: _Scripted) -> dict[str, Any]:
    frames = protocol.FrameDecoder().feed(backend.calls[0]["stdin"])
    assert len(frames) == 1
    return frames[0]


@pytest.fixture
def settings(monkeypatch: pytest.MonkeyPatch) -> Any:
    """The live settings, each write undone when the test ends."""
    real = config_mod.settings
    copied = real.model_copy(deep=True)
    monkeypatch.setattr(config_mod, "settings", copied)
    return copied


class TestTheCommand:
    def test_it_starts_the_worker_on_its_stream_with_no_bytecode(self) -> None:
        assert worker_command() == [
            sys.executable,
            "-I",
            "-B",
            os.path.realpath(protocol.__file__),
            protocol.BACKEND_HOLDS_LEVEL_ARGUMENT,
        ]

    def test_an_interpreter_that_does_not_know_itself_is_a_start_failure(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(sys, "executable", "")
        backend = _Scripted(_answer(b""))
        with pytest.raises(SandboxWorkerError) as caught:
            _run(backend)
        assert caught.value.kind is Kind.START
        assert backend.calls == []


class TestTheFrame:
    def test_it_is_the_request_the_stream_worker_parses(self) -> None:
        backend = _Scripted(_answer(_handshake() + _result()))
        _run(backend)
        parsed = protocol.parse_request(_sent_frame(backend))
        assert type(parsed) is protocol.WorkerRequest
        assert parsed.entry_point == ECHO
        assert parsed.arguments == {"value": 3}
        assert parsed.terms.required == "bounded"
        assert protocol.FIELD_COMMAND not in _sent_frame(backend)

    def test_the_kill_grace_comes_from_its_key(self, settings: Any) -> None:
        settings.limits.compute.kill_grace_seconds = 1.5
        backend = _Scripted(_answer(_handshake() + _result()))
        _run(backend)
        assert _sent_frame(backend)[protocol.FIELD_KILL_GRACE_SECONDS] == 1.5

    def test_the_text_cap_comes_from_its_key_and_cuts_a_raise(
        self, settings: Any
    ) -> None:
        settings.limits.observation.max_result_chars = 40
        raised = {
            protocol.FIELD_TYPE_NAME: "ValueError",
            protocol.FIELD_TEXT: "x" * 500,
        }
        backend = _Scripted(
            _answer(
                _handshake()
                + _result(protocol.STATUS_RAISED, **{protocol.FIELD_RAISED: raised}),
                exit_code=protocol.EXIT_CODES[protocol.STATUS_RAISED],
            )
        )
        result = _run(backend)
        assert _sent_frame(backend)[protocol.FIELD_TEXT_CHARS] == 40
        assert result.raised is not None
        assert len(result.raised.text) <= 43

    def test_the_reply_cap_comes_from_its_key_and_is_the_stdout_cap(
        self, settings: Any
    ) -> None:
        settings.limits.compute.reply_bytes = 4096
        backend = _Scripted(_answer(_handshake() + _result()))
        _run(backend)
        assert backend.calls[0]["confinement"].stdout_cap == 4096

    def test_with_no_reply_cap_the_stdout_cap_is_the_protocol_s_ceiling(
        self, settings: Any
    ) -> None:
        settings.limits.compute.reply_bytes = 0
        backend = _Scripted(_answer(_handshake() + _result()))
        _run(backend)
        assert backend.calls[0]["confinement"].stdout_cap == MAX_REPLY_BYTES

    def test_a_reply_cap_above_the_ceiling_is_the_ceiling(self, settings: Any) -> None:
        settings.limits.compute.reply_bytes = MAX_REPLY_BYTES * 2
        backend = _Scripted(_answer(_handshake() + _result()))
        _run(backend)
        assert backend.calls[0]["confinement"].stdout_cap == MAX_REPLY_BYTES

    def test_the_request_cap_comes_from_its_key_and_nothing_runs(
        self, settings: Any
    ) -> None:
        settings.limits.compute.request_bytes = 64
        backend = _Scripted(_answer(_handshake() + _result()))
        with pytest.raises(
            SandboxWorkerError, match="over the cap of 64 bytes"
        ) as caught:
            _run(backend)
        assert caught.value.kind is Kind.REQUEST
        assert "limits" not in str(caught.value)
        assert backend.calls == []

    def test_a_request_at_its_cap_runs(self, settings: Any) -> None:
        backend = _Scripted(_answer(_handshake() + _result()))
        _run(backend)
        size = len(backend.calls[0]["stdin"])
        settings.limits.compute.request_bytes = size
        backend = _Scripted(_answer(_handshake() + _result()))
        assert _run(backend).value == 3
        settings.limits.compute.request_bytes = size - 1
        backend = _Scripted(_answer(_handshake() + _result()))
        with pytest.raises(SandboxWorkerError, match="over the cap of"):
            _run(backend)

    def test_the_request_cap_counts_the_settings_of_an_isolated_run(
        self, settings: Any
    ) -> None:
        reply = _handshake("isolated") + _result()
        low = _Scripted(_answer(reply, level=ISOLATED))
        _run(low, required=ISOLATED)
        assert _sent_frame(low)[protocol.FIELD_SETTINGS_TEXT] == child_settings_text()
        settings.limits.compute.request_bytes = len(low.calls[0]["stdin"]) - 1
        with pytest.raises(SandboxWorkerError, match="over the cap of"):
            _run(_Scripted(_answer(reply, level=ISOLATED)), required=ISOLATED)

    def test_a_request_past_what_the_child_reads_is_refused(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(protocol, "MAX_REQUEST_BYTES", 16)
        backend = _Scripted(_answer(_handshake() + _result()))
        with pytest.raises(SandboxWorkerError, match="reads") as caught:
            _run(backend)
        assert caught.value.kind is Kind.REQUEST
        assert backend.calls == []

    def test_settings_cross_only_at_the_isolated_level(self) -> None:
        backend = _Scripted(_answer(_handshake() + _result()))
        _run(backend)
        assert _sent_frame(backend)[protocol.FIELD_SETTINGS_TEXT] is None

    def test_the_settings_hold_no_key(self) -> None:
        document = json.loads(child_settings_text())
        assert document["api_keys"] == {}
        assert document["models"] == {}
        assert document["limits"] == config_mod.settings.limits.model_dump(mode="json")

    @pytest.mark.parametrize(
        "payload",
        [
            pytest.param({"value": object()}, id="an object"),
            pytest.param({"value": float("nan")}, id="nan"),
            pytest.param({1: "key"}, id="a key that is not text"),
            pytest.param(["not", "a", "mapping"], id="not a mapping"),
        ],
    )
    def test_a_payload_that_is_not_plain_json_is_refused(self, payload: Any) -> None:
        backend = _Scripted(_answer(_handshake() + _result()))
        with pytest.raises(SandboxWorkerError) as caught:
            _run(backend, payload=payload)
        assert caught.value.kind is Kind.REQUEST
        assert backend.calls == []

    def test_a_named_run_collects_the_files_it_leaves(self) -> None:
        backend = _Scripted(_answer(_handshake() + _result()))
        _run(backend)
        assert _sent_frame(backend)[protocol.FIELD_COLLECT_ARTIFACTS] is True

    def test_a_tool_dispatch_collects_no_files(self) -> None:
        backend = _Scripted(_answer(_handshake() + _result()))
        _run(
            backend,
            entry=BOUNDED_TOOL_ENTRY_POINT,
            payload={
                "tool": f"{SELFTEST_MODULE}:SelftestTool",
                "construction": {},
                "tool_input": {},
            },
        )
        assert _sent_frame(backend)[protocol.FIELD_COLLECT_ARTIFACTS] is False

    def test_the_memory_cpu_and_file_bounds_cross_in_the_frame_alone(self) -> None:
        attested = _handshake(
            **{
                protocol.FIELD_ADDRESS_SPACE_BYTES: 1 << 30,
                protocol.FIELD_FILE_SIZE_BYTES: 1 << 20,
            }
        )
        backend = _Scripted(_answer(attested + _result()))
        _run(
            backend,
            limits=ComputeBounds(
                cpu_seconds=7,
                memory_bytes=1 << 30,
                file_bytes=1 << 20,
                wall_seconds=30,
                output_bytes=1 << 16,
            ),
        )
        sent = _sent_frame(backend)[protocol.FIELD_BOUNDS]
        assert "output_bytes" not in sent
        assert sent[protocol.FIELD_CPU_SECONDS] == 7
        assert sent[protocol.FIELD_MEMORY_BYTES] == 1 << 30
        assert sent[protocol.FIELD_FILE_BYTES] == 1 << 20
        assert sent[protocol.FIELD_WALL_SECONDS] == 30
        given = backend.calls[0]["limits"]
        assert given.cpu_seconds == 0
        assert given.memory_bytes == 0
        assert given.file_bytes == 0
        assert given.wall_seconds == 30
        assert given.output_bytes == 1 << 16

    def test_the_task_bound_stays_with_the_backend(self) -> None:
        backend = _Scripted(_answer(_handshake() + _result()))
        _run(backend, limits=ComputeBounds(max_tasks=4, wall_seconds=30))
        assert backend.calls[0]["limits"].max_tasks == 4
        assert (
            _sent_frame(backend)[protocol.FIELD_BOUNDS][protocol.FIELD_MAX_TASKS] == 0
        )


class TestTheEntryPoint:
    @pytest.mark.parametrize(
        "entry",
        ["no colon", "a b:c", "", "pkg.mod:fn:more"],
    )
    def test_a_malformed_one_is_refused_and_nothing_runs(self, entry: str) -> None:
        backend = _Scripted(_answer(b""))
        with pytest.raises(SandboxWorkerError) as caught:
            _run(backend, entry=entry)
        assert caught.value.kind is Kind.ENTRY_POINT
        assert backend.calls == []

    def test_one_that_is_not_text_is_refused(self) -> None:
        backend = _Scripted(_answer(b""))
        with pytest.raises(SandboxWorkerError) as caught:
            _await(_driver(backend).run_entry_point(3, {}))  # pyright: ignore[reportArgumentType]
        assert caught.value.kind is Kind.ENTRY_POINT

    def test_one_in_the_main_module_is_refused(self) -> None:
        backend = _Scripted(_answer(b""))
        with pytest.raises(SandboxWorkerError, match="__main__") as caught:
            _run(backend, entry="__main__:function")
        assert caught.value.kind is Kind.ENTRY_POINT

    def test_one_whose_module_cannot_be_found_is_refused(self) -> None:
        backend = _Scripted(_answer(b""))
        with pytest.raises(SandboxWorkerError, match="cannot be found") as caught:
            _run(backend, entry="no_such_package_here.module:function")
        assert caught.value.kind is Kind.ENTRY_POINT
        assert backend.calls == []


class TestAReplyTheChildBroke:
    def test_a_malformed_frame_is_refused(self) -> None:
        payload = b"{not json"
        stream = _handshake() + b"%08x" % len(payload) + payload
        with pytest.raises(SandboxWorkerError, match="malformed") as caught:
            _replying(stream)
        assert caught.value.kind is Kind.BAD_REPLY

    def test_a_truncated_frame_from_a_killed_child_is_a_death(self) -> None:
        stream = _handshake() + _result()[:-3]
        with pytest.raises(SandboxWorkerError, match="killed by signal") as caught:
            _replying(stream, exit_code=-9)
        assert caught.value.kind is Kind.DIED

    def test_a_frame_cut_with_a_clean_exit_is_a_death_too(self) -> None:
        stream = _handshake() + _result()[:-3]
        with pytest.raises(SandboxWorkerError, match="truncated") as caught:
            _replying(stream)
        assert caught.value.kind is Kind.DIED

    def test_an_oversized_frame_is_refused_when_its_prefix_arrives(
        self, settings: Any
    ) -> None:
        settings.limits.compute.reply_bytes = 256
        stream = b"%08x" % (1 << 20)
        with pytest.raises(
            SandboxWorkerError, match="over the cap of 256 bytes"
        ) as caught:
            _replying(stream)
        assert caught.value.kind is Kind.BAD_REPLY
        assert "limits" not in str(caught.value)

    def test_a_reply_over_its_cap_in_frames_that_fit_is_refused(
        self, settings: Any
    ) -> None:
        settings.limits.compute.reply_bytes = 512
        huge = _handshake() + _result(**{protocol.FIELD_VALUE: "x" * 400})
        filler = _handshake(**{protocol.FIELD_TEXT: "y" * 400})
        with pytest.raises(SandboxWorkerError, match="over the cap of") as caught:
            _replying(huge + filler)
        assert caught.value.kind is Kind.BAD_REPLY

    def test_a_duplicated_handshake_is_refused(self) -> None:
        with pytest.raises(SandboxWorkerError, match="not one") as caught:
            _replying(_handshake() + _handshake())
        assert caught.value.kind is Kind.BAD_REPLY

    def test_a_duplicated_result_is_refused(self) -> None:
        with pytest.raises(SandboxWorkerError, match="more than") as caught:
            _replying(_handshake() + _result() + _result())
        assert caught.value.kind is Kind.BAD_REPLY

    def test_a_handshake_that_comes_second_is_refused(self) -> None:
        with pytest.raises(SandboxWorkerError, match="not the handshake") as caught:
            _replying(_result() + _handshake())
        assert caught.value.kind is Kind.BAD_REPLY

    def test_a_handshake_of_another_protocol_is_refused(self) -> None:
        stale = _handshake(**{protocol.FIELD_PROTOCOL: protocol.PROTOCOL_VERSION - 1})
        with pytest.raises(SandboxWorkerError, match="protocol") as caught:
            _replying(stale + _result())
        assert caught.value.kind is Kind.BAD_REPLY

    def test_stray_bytes_before_the_frames_are_refused_at_run_end(self) -> None:
        with pytest.raises(SandboxWorkerError, match="malformed") as caught:
            _replying(b"hello from a .pth\n" + _handshake() + _result())
        assert caught.value.kind is Kind.BAD_REPLY

    def test_few_stray_bytes_before_the_frames_are_refused(self) -> None:
        with pytest.raises(SandboxWorkerError, match="malformed") as caught:
            _replying(b"hi\n" + _handshake() + _result())
        assert caught.value.kind is Kind.BAD_REPLY

    def test_stray_bytes_after_the_frames_are_refused_at_run_end(self) -> None:
        with pytest.raises(SandboxWorkerError, match="malformed") as caught:
            _replying(_handshake() + _result() + b"goodbye from a library\n")
        assert caught.value.kind is Kind.BAD_REPLY

    def test_few_stray_bytes_after_the_frames_are_refused_not_a_death(self) -> None:
        with pytest.raises(SandboxWorkerError, match="malformed") as caught:
            _replying(_handshake() + _result() + b"bye\n")
        assert caught.value.kind is Kind.BAD_REPLY

    def test_a_reply_with_no_frame_is_a_death(self) -> None:
        with pytest.raises(SandboxWorkerError, match="wrote no reply") as caught:
            _replying(b"", exit_code=1, stderr=b"Traceback: boom")
        assert caught.value.kind is Kind.DIED
        assert "Traceback: boom" in str(caught.value)

    def test_a_reply_with_no_result_is_a_death(self) -> None:
        with pytest.raises(SandboxWorkerError, match="wrote no result") as caught:
            _replying(_handshake(), exit_code=1)
        assert caught.value.kind is Kind.DIED

    def test_a_result_with_no_handshake_is_a_death(self) -> None:
        with pytest.raises(SandboxWorkerError, match="no handshake") as caught:
            _replying(_result())
        assert caught.value.kind is Kind.DIED

    def test_a_lone_failure_before_the_handshake_is_that_failure(self) -> None:
        stream = _result(
            protocol.STATUS_BAD_REQUEST, **{protocol.FIELD_TEXT: "no field"}
        )
        with pytest.raises(SandboxWorkerError, match="no field") as caught:
            _replying(
                stream, exit_code=protocol.EXIT_CODES[protocol.STATUS_BAD_REQUEST]
            )
        assert caught.value.kind is Kind.REQUEST

    def test_a_failed_seal_is_a_host_that_reaches_no_level(self) -> None:
        stream = _result(protocol.STATUS_SEAL_FAILED, **{protocol.FIELD_TEXT: "why"})
        with pytest.raises(SandboxUnavailableError, match="close-on-exec"):
            _replying(
                stream, exit_code=protocol.EXIT_CODES[protocol.STATUS_SEAL_FAILED]
            )

    def test_a_failure_after_the_handshake_is_that_failure(self) -> None:
        stream = _handshake() + _result(
            protocol.STATUS_NOT_IMPORTABLE, **{protocol.FIELD_TEXT: "gone"}
        )
        with pytest.raises(SandboxWorkerError, match="gone") as caught:
            _replying(
                stream, exit_code=protocol.EXIT_CODES[protocol.STATUS_NOT_IMPORTABLE]
            )
        assert caught.value.kind is Kind.ENTRY_POINT

    def test_a_result_whose_exit_code_disagrees_is_not_believed(self) -> None:
        with pytest.raises(SandboxWorkerError, match="not believed") as caught:
            _replying(_handshake() + _result(), exit_code=3)
        assert caught.value.kind is Kind.DIED

    def test_a_signal_with_a_result_on_the_stream_is_a_death(self) -> None:
        with pytest.raises(SandboxWorkerError, match="killed by signal") as caught:
            _replying(_handshake() + _result(), exit_code=-signal.SIGSEGV)
        assert caught.value.kind is Kind.DIED

    def test_a_reply_a_backend_cut_is_refused(self) -> None:
        with pytest.raises(SandboxWorkerError, match="cut") as caught:
            _replying(_handshake() + _result(), truncated=frozenset({"stdout"}))
        assert caught.value.kind is Kind.BAD_REPLY

    def test_no_refusal_quotes_a_raw_frame(self) -> None:
        secret = _handshake(**{protocol.FIELD_TEXT: "frame-bytes-of-the-child"})
        with pytest.raises(SandboxWorkerError) as caught:
            _replying(secret + b"junk after it")
        assert "frame-bytes-of-the-child" not in str(caught.value)

    def test_the_pump_takes_bytes_that_already_arrived(self) -> None:
        pump = ReplyPump(-1, 0)
        pump.absorb(_handshake())
        pump.absorb(_result())
        pump.finish()
        assert pump.problem is None
        assert [frame[protocol.FIELD_FRAME] for frame in pump.frames] == [
            protocol.FRAME_HANDSHAKE,
            protocol.FRAME_RESULT,
        ]


class TestAGoodReply:
    def test_a_returned_value_comes_back_with_the_backend_s_level(self) -> None:
        result = _replying(_handshake() + _result(), stderr=b"said so", seconds=1.5)
        assert result.completed
        assert result.value == 3
        assert result.isolation is BOUNDED
        assert result.exit_status == 0
        assert result.duration_seconds == 1.5
        assert result.stderr == "said so"

    def test_standard_output_is_merged_so_the_frames_are_never_output(self) -> None:
        result = _replying(_handshake() + _result(), stderr=b"printed")
        assert result.stderr == "printed"

    def test_a_raise_comes_back_as_what_it_raised(self) -> None:
        raised = {protocol.FIELD_TYPE_NAME: "ValueError", protocol.FIELD_TEXT: "no"}
        result = _replying(
            _handshake()
            + _result(protocol.STATUS_RAISED, **{protocol.FIELD_RAISED: raised}),
            exit_code=protocol.EXIT_CODES[protocol.STATUS_RAISED],
        )
        assert not result.completed
        assert result.raised is not None
        assert result.raised.type_name == "ValueError"
        assert result.raised.text == "no"

    def test_a_cut_of_the_merged_output_is_named(self) -> None:
        result = _replying(
            _handshake() + _result(), stderr=b"h", truncated=frozenset({"stderr"})
        )
        assert result.truncated == frozenset({"stderr"})

    def test_the_files_a_run_leaves_come_back(self) -> None:
        files = {"out.txt": "aGk="}
        result = _replying(
            _handshake() + _result(**{protocol.FIELD_ARTIFACTS: files}),
        )
        assert result.artifacts == {"out.txt": b"hi"}

    def test_the_group_and_the_pid_are_the_backend_s_word(self) -> None:
        stream = _handshake(
            **{protocol.FIELD_GROUP_LEADER: False, protocol.FIELD_PID: 1}
        )
        assert _replying(stream + _result()).value == 3

    def test_a_stream_of_exactly_the_cap_is_taken(self, settings: Any) -> None:
        stream = _handshake() + _result()
        settings.limits.compute.reply_bytes = len(stream)
        assert _replying(stream).value == 3


class TestABoundThatTripped:
    def _bound(
        self, stdout: bytes = b"", *, limits: ComputeBounds, **fields: Any
    ) -> ResourceBoundExceededError:
        with pytest.raises(ResourceBoundExceededError) as caught:
            _run(_Scripted(_answer(stdout, **fields)), limits=limits)
        return caught.value

    def test_the_wall_clock_keeps_its_partial_output_and_no_frame(self) -> None:
        error = self._bound(
            _handshake(),
            exit_code=None,
            stderr=b"so far",
            limits=ComputeBounds(wall_seconds=2),
        )
        assert error.bound is Bound.WALL
        assert error.limit == 2
        assert error.stderr == "so far"
        assert error.stdout == ""

    def test_the_child_s_backstop_past_the_wall_clock_is_the_wall_clock(self) -> None:
        error = self._bound(
            _handshake(),
            exit_code=-signal.SIGALRM,
            stderr=b"so far",
            seconds=3.0,
            limits=ComputeBounds(wall_seconds=2),
        )
        assert error.bound is Bound.WALL
        assert error.stdout == ""
        assert error.stderr == "so far"

    def test_a_sigalrm_before_the_wall_clock_is_a_death(self) -> None:
        with pytest.raises(SandboxWorkerError, match="SIGALRM") as caught:
            _run(
                _Scripted(_answer(b"", exit_code=-signal.SIGALRM, seconds=0.5)),
                limits=ComputeBounds(wall_seconds=2),
            )
        assert caught.value.kind is Kind.DIED

    def test_the_cpu_bound_keeps_its_partial_output_and_no_frame(self) -> None:
        error = self._bound(
            _handshake(),
            exit_code=-signal.SIGXCPU,
            stderr=b"so far",
            limits=ComputeBounds(cpu_seconds=1),
        )
        assert error.bound is Bound.CPU
        assert error.limit == 1
        assert error.stderr == "so far"
        assert error.stdout == ""

    def test_the_file_bound_keeps_its_partial_output_and_no_frame(self) -> None:
        error = self._bound(
            _handshake(),
            exit_code=-signal.SIGXFSZ,
            stderr=b"so far",
            limits=ComputeBounds(file_bytes=16),
        )
        assert error.bound is Bound.FILE_SIZE
        assert error.limit == 16
        assert error.stderr == "so far"
        assert error.stdout == ""

    def test_those_signals_with_no_such_bound_are_a_death(self) -> None:
        with pytest.raises(SandboxWorkerError, match="SIGXCPU") as caught:
            _run(_Scripted(_answer(b"", exit_code=-signal.SIGXCPU)))
        assert caught.value.kind is Kind.DIED

    def test_a_memory_bound_keeps_its_partial_output_and_no_frame(self) -> None:
        stream = _handshake(**{protocol.FIELD_ADDRESS_SPACE_BYTES: 1 << 30}) + _result(
            protocol.STATUS_MEMORY, **{protocol.FIELD_TEXT: "out"}
        )
        error = self._bound(
            stream,
            exit_code=protocol.EXIT_CODES[protocol.STATUS_MEMORY],
            stderr=b"so far",
            limits=ComputeBounds(memory_bytes=1 << 30, wall_seconds=30),
        )
        assert error.bound is Bound.MEMORY
        assert error.limit == 1 << 30
        assert error.stderr == "so far"
        assert error.stdout == ""

    def test_a_memory_status_with_no_such_bound_is_a_child_status(self) -> None:
        stream = _handshake() + _result(
            protocol.STATUS_MEMORY, **{protocol.FIELD_TEXT: "out"}
        )
        with pytest.raises(SandboxWorkerError) as caught:
            _replying(stream, exit_code=protocol.EXIT_CODES[protocol.STATUS_MEMORY])
        assert caught.value.kind is Kind.CHILD_STATUS

    def test_a_memory_bound_the_handshake_does_not_attest_is_refused(self) -> None:
        with pytest.raises(SandboxWorkerError, match="address-space") as caught:
            _run(
                _Scripted(_answer(_handshake() + _result())),
                limits=ComputeBounds(memory_bytes=1 << 30, wall_seconds=30),
            )
        assert caught.value.kind is Kind.BAD_REPLY

    def test_the_output_bound_stays_the_bound_and_loses_the_frames(self) -> None:
        raw = _handshake().decode("ascii")
        backend = _Scripted(
            raises=ResourceBoundExceededError(
                "The bounded run of it reached its output bound",
                bound=Bound.OUTPUT,
                limit=1024,
                stdout=raw,
                stderr="so far",
                output_bytes=1024,
            )
        )
        with pytest.raises(ResourceBoundExceededError) as caught:
            _run(backend, limits=ComputeBounds(output_bytes=1024))
        assert caught.value.bound is Bound.OUTPUT
        assert caught.value.limit == 1024
        assert caught.value.stdout == ""
        assert caught.value.stderr == "so far"
        assert "handshake" not in str(caught.value)

    def test_the_error_keeps_no_way_back_to_the_frames(self) -> None:
        """The backend's own error holds the raw stream, so it is neither cause nor context."""
        backend = _Scripted(
            raises=ResourceBoundExceededError(
                "tripped",
                bound=Bound.OUTPUT,
                limit=1024,
                stdout=_handshake().decode("ascii"),
            )
        )
        with pytest.raises(ResourceBoundExceededError) as caught:
            _run(backend, limits=ComputeBounds(output_bytes=1024))
        assert caught.value.__cause__ is None
        assert caught.value.__context__ is None

    def test_a_reply_past_the_stdout_cap_is_a_refused_reply_not_the_bound(
        self, settings: Any
    ) -> None:
        settings.limits.compute.reply_bytes = 4096
        backend = _Scripted(
            raises=ResourceBoundExceededError(
                "tripped", bound=Bound.OUTPUT, limit=4096, stdout="0" * 4096
            )
        )
        with pytest.raises(SandboxWorkerError, match="over the cap of") as caught:
            _run(backend, limits=ComputeBounds(output_bytes=1024))
        assert caught.value.kind is Kind.BAD_REPLY

    def test_an_output_bound_equal_to_the_reply_cap_is_told_from_it(
        self, settings: Any
    ) -> None:
        settings.limits.compute.reply_bytes = 4096
        backend = _Scripted(_answer(_handshake() + _result()))
        _run(backend, limits=ComputeBounds(output_bytes=4096))
        cap = backend.calls[0]["confinement"].stdout_cap
        assert cap != 4096
        stderr_trip = _Scripted(
            raises=ResourceBoundExceededError(
                "tripped", bound=Bound.OUTPUT, limit=4096, stderr="e"
            )
        )
        with pytest.raises(ResourceBoundExceededError) as caught:
            _run(stderr_trip, limits=ComputeBounds(output_bytes=4096))
        assert caught.value.bound is Bound.OUTPUT
        stdout_trip = _Scripted(
            raises=ResourceBoundExceededError(
                "tripped", bound=Bound.OUTPUT, limit=cap, stdout="0"
            )
        )
        with pytest.raises(SandboxWorkerError, match="over the cap of"):
            _run(stdout_trip, limits=ComputeBounds(output_bytes=4096))

    def test_a_stream_one_past_a_cap_widened_that_way_is_still_refused(
        self, settings: Any
    ) -> None:
        stream = _handshake() + _result()
        settings.limits.compute.reply_bytes = len(stream) - 1
        with pytest.raises(SandboxWorkerError, match="over the cap of") as caught:
            _run(
                _Scripted(_answer(stream)),
                limits=ComputeBounds(output_bytes=len(stream) - 1),
            )
        assert caught.value.kind is Kind.BAD_REPLY


class TestTheDumpableFlag:
    def _isolated(self, **fields: Any) -> BoundedResult:
        stream = _handshake("isolated", **fields) + _result()
        return _run(_Scripted(_answer(stream, level=ISOLATED)), required=ISOLATED)

    def test_zero_at_the_isolated_level_runs(self) -> None:
        assert self._isolated(**{protocol.FIELD_DUMPABLE: 0}).value == 3

    @pytest.mark.parametrize(
        "flag",
        [
            pytest.param(1, id="one"),
            pytest.param(2, id="two"),
            pytest.param(None, id="none"),
            pytest.param(False, id="a bool"),
            pytest.param("0", id="text"),
        ],
    )
    def test_anything_else_at_the_isolated_level_is_refused(self, flag: Any) -> None:
        with pytest.raises(SandboxUnavailableError, match="dumpable"):
            self._isolated(**{protocol.FIELD_DUMPABLE: flag})

    def test_a_missing_flag_at_the_isolated_level_is_refused(self) -> None:
        stream = _frame(
            **{
                protocol.FIELD_FRAME: protocol.FRAME_HANDSHAKE,
                protocol.FIELD_PROTOCOL: protocol.PROTOCOL_VERSION,
                protocol.FIELD_ISOLATION: "isolated",
                protocol.FIELD_PID: 1,
                protocol.FIELD_GROUP_LEADER: True,
            }
        )
        with pytest.raises(SandboxUnavailableError, match="dumpable"):
            _run(
                _Scripted(_answer(stream + _result(), level=ISOLATED)),
                required=ISOLATED,
            )

    @pytest.mark.parametrize("flag", [1, None])
    def test_below_the_isolated_level_it_is_not_read(self, flag: Any) -> None:
        stream = _handshake(**{protocol.FIELD_DUMPABLE: flag}) + _result()
        assert _replying(stream).value == 3


class TestALevelTheChildAttests:
    def test_a_child_attesting_less_than_required_is_refused(self) -> None:
        stream = _handshake("bounded") + _result()
        with pytest.raises(SandboxWorkerError, match="isolation level") as caught:
            _run(_Scripted(_answer(stream, level=ISOLATED)), required=ISOLATED)
        assert caught.value.kind is Kind.BAD_REPLY


@supported_host_only
class TestOnARealWorkspace:
    @pytest.fixture(scope="class")
    def workspace(self) -> AbstractWorkspace:
        from fairlib.modules.security.local_workspace import LocalWorkspace

        return LocalWorkspace()

    @pytest.fixture(
        params=[
            pytest.param(BOUNDED, id="bounded"),
            pytest.param(ISOLATED, id="isolated", marks=isolation_supported),
        ]
    )
    def level(self, request: pytest.FixtureRequest) -> IsolationLevel:
        return request.param

    def _entry(
        self,
        workspace: AbstractWorkspace,
        level: IsolationLevel,
        function: str,
        payload: Optional[Mapping[str, Any]] = None,
        limits: Optional[ComputeBounds] = None,
    ) -> BoundedResult:
        return _run(
            workspace,
            entry=f"{SELFTEST_MODULE}:{function}",
            payload={} if payload is None else payload,
            limits=limits,
            required=level,
        )

    def test_a_value_comes_back_at_the_level(self, workspace, level) -> None:
        result = self._entry(workspace, level, "echo", {"value": {"a": [1, 2]}})
        assert result.value == {"a": [1, 2]}
        assert result.isolation is level
        assert result.exit_status == 0

    def test_what_it_prints_lands_on_stderr_and_no_frame_does(
        self, workspace, level
    ) -> None:
        result = self._entry(workspace, level, "print_then_return", {"text": "said"})
        assert result.value == "said"
        assert result.stderr == "said\n"

    def test_a_raise_comes_back(self, workspace, level) -> None:
        result = self._entry(workspace, level, "raise_error", {"message": "no"})
        assert not result.completed
        assert result.raised is not None
        assert "no" in result.raised.text

    def test_the_wall_bound_trips_and_its_partial_output_holds_no_frame(
        self, workspace, level
    ) -> None:
        with pytest.raises(ResourceBoundExceededError) as caught:
            self._entry(
                workspace,
                level,
                "sleep",
                {"seconds": 300.0},
                ComputeBounds(wall_seconds=2),
            )
        assert caught.value.bound is Bound.WALL
        assert caught.value.stdout == ""
        assert protocol.FRAME_HANDSHAKE not in str(caught.value.stderr)

    def test_the_cpu_bound_trips(self, workspace, level) -> None:
        with pytest.raises(ResourceBoundExceededError) as caught:
            self._entry(
                workspace,
                level,
                "spin",
                {"seconds": 30.0},
                ComputeBounds(cpu_seconds=1, wall_seconds=_PATIENCE),
            )
        assert caught.value.bound is Bound.CPU
        assert caught.value.stdout == ""

    def test_the_file_bound_trips_and_the_settings_are_not_cut(
        self, workspace, level
    ) -> None:
        with pytest.raises(ResourceBoundExceededError) as caught:
            self._entry(
                workspace,
                level,
                "write_file",
                {"size": 1 << 16},
                ComputeBounds(file_bytes=4096, wall_seconds=_PATIENCE),
            )
        assert caught.value.bound is Bound.FILE_SIZE
        assert caught.value.stdout == ""

    def test_a_small_file_bound_still_starts_the_worker(self, workspace, level) -> None:
        result = self._entry(
            workspace,
            level,
            "echo",
            {"value": 1},
            ComputeBounds(file_bytes=16, wall_seconds=_PATIENCE),
        )
        assert result.value == 1

    def test_the_output_bound_trips_on_what_it_prints(self, workspace, level) -> None:
        with pytest.raises(ResourceBoundExceededError) as caught:
            self._entry(
                workspace,
                level,
                "flood",
                {"megabytes": 8, "stream": "stdout"},
                ComputeBounds(output_bytes=1 << 16, wall_seconds=_PATIENCE),
            )
        assert caught.value.bound is Bound.OUTPUT
        assert caught.value.limit == 1 << 16
        assert caught.value.stdout == ""
        assert caught.value.stderr
        assert set(caught.value.stderr.rstrip(".")) <= {"x"}

    def test_a_memory_bound_trips_at_its_bound_and_not_at_startup(
        self, workspace, level
    ) -> None:
        with pytest.raises(ResourceBoundExceededError) as caught:
            self._entry(
                workspace,
                level,
                "raise_memory_error",
                limits=ComputeBounds(memory_bytes=1 << 30, wall_seconds=_PATIENCE),
            )
        assert caught.value.bound is Bound.MEMORY
        assert caught.value.stdout == ""

    @isolation_supported
    def test_a_memory_bound_keeps_what_the_run_printed(self, workspace) -> None:
        code = "import os\nos.write(1, b'so far\\n')\nheld = bytearray(1 << 40)\n"
        with pytest.raises(ResourceBoundExceededError) as caught:
            _run(
                workspace,
                entry=RUN_SCRIPT,
                payload=script_arguments(code),
                limits=ComputeBounds(memory_bytes=1 << 30, wall_seconds=_PATIENCE),
                required=ISOLATED,
            )
        assert caught.value.bound is Bound.MEMORY
        assert caught.value.stderr == "so far\n"
        assert caught.value.stdout == ""

    def test_the_reply_cap_refuses_a_value_past_it(
        self, workspace, level, settings: Any
    ) -> None:
        settings.limits.compute.reply_bytes = 1 << 16
        with pytest.raises(SandboxWorkerError, match="over the cap of") as caught:
            self._entry(
                workspace,
                level,
                "large_value",
                {"megabytes": 2},
                ComputeBounds(wall_seconds=_PATIENCE),
            )
        assert caught.value.kind is Kind.BAD_REPLY

    def test_the_request_cap_refuses_before_a_process_starts(
        self, workspace, level, settings: Any
    ) -> None:
        settings.limits.compute.request_bytes = 256
        with pytest.raises(SandboxWorkerError, match="over the cap of") as caught:
            self._entry(workspace, level, "echo", {"value": "x" * (1 << 14)})
        assert caught.value.kind is Kind.REQUEST

    def test_a_kill_grace_of_zero_is_a_run_the_frame_can_say(
        self, workspace, level, settings: Any
    ) -> None:
        settings.limits.compute.kill_grace_seconds = 0.0
        assert self._entry(workspace, level, "echo", {"value": 1}).value == 1

    def test_a_process_killed_by_a_signal_is_a_death(self, workspace, level) -> None:
        with pytest.raises(SandboxWorkerError, match="killed by signal") as caught:
            self._entry(
                workspace, level, "kill_self", {"signal_number": signal.SIGKILL}
            )
        assert caught.value.kind is Kind.DIED

    def test_a_process_that_asks_to_exit_is_what_it_raised(
        self, workspace, level
    ) -> None:
        result = self._entry(workspace, level, "exit_interpreter", {"code": 0})
        assert result.raised is not None
        assert result.raised.type_name == "SystemExit"

    def test_an_entry_the_child_does_not_know_is_its_status(
        self, workspace, level
    ) -> None:
        with pytest.raises(SandboxWorkerError) as caught:
            self._entry(workspace, level, "no_such_function_here")
        assert caught.value.kind is Kind.ENTRY_POINT

    def test_a_small_memory_bound_is_the_bound_or_the_child_s_own_failure(
        self, workspace, level
    ) -> None:
        with pytest.raises((ResourceBoundExceededError, SandboxWorkerError)) as caught:
            self._entry(
                workspace,
                level,
                "echo",
                {"value": 1},
                ComputeBounds(memory_bytes=8 << 20, wall_seconds=_PATIENCE),
            )
        assert type(caught.value) is ResourceBoundExceededError
        assert caught.value.bound is Bound.MEMORY

    @isolation_supported
    def test_a_real_isolated_child_attests_a_cleared_flag(self, workspace) -> None:
        result = self._entry(workspace, ISOLATED, "report_environment")
        assert result.isolation is ISOLATED
        assert isinstance(result.value, dict)
        assert result.value["dumpable"] == 0

    def test_a_file_it_leaves_comes_back(self, workspace, level) -> None:
        result = self._entry(workspace, level, "write_file", {"size": 8})
        assert result.value == 8
        assert result.artifacts == {"written_0.bin": b"x" * 8}


class TestAMisbehavingBackend:
    def test_a_raw_error_from_exec_is_typed(self) -> None:
        backend = _Scripted(raises=ValueError("boom"))
        with pytest.raises(SandboxWorkerError, match="ValueError") as caught:
            _run(backend)
        assert caught.value.kind is Kind.INTERNAL

    def test_a_typed_refusal_from_exec_stands(self) -> None:
        backend = _Scripted(
            raises=SandboxUnavailableError(
                "unreachable", required=ISOLATED, available=frozenset({BOUNDED})
            )
        )
        with pytest.raises(SandboxUnavailableError, match="unreachable"):
            _run(backend, required=ISOLATED)

    def test_a_refusal_of_configuration_from_exec_stands(self) -> None:
        backend = _Scripted(raises=ConfigurationError("no"))
        with pytest.raises(ConfigurationError, match="no"):
            _run(backend)
