# <NOT_REVIEWED>
"""asandbox_code_execution: model-written code runs only in an isolated child.

The unit cases pin the contract with doubles and spawn nothing. The
process cases run real children through a real SecurityManager and
the shipped code-run entry point; every process a test starts leads its
own group and is force-killed when the test ends, and nothing here
confines, limits or signals the pytest process.
"""

from __future__ import annotations

import asyncio
import contextvars
import inspect
from dataclasses import replace
from pathlib import Path
from typing import Any, Mapping, Optional

import pytest

from fairlib.core import sandbox_worker as protocol
from fairlib.core.errors import (
    ConfigurationError,
    ResourceBoundExceededError,
    SandboxUnavailableError,
    SandboxWorkerError,
)
from fairlib.core.event_bus import AgentEventBus
from fairlib.core.events import BoundedRunEvent
from fairlib.core.sandbox import (
    CODE_RUN_ENTRY_POINT,
    CODE_RUN_STDOUT,
    CODE_RUN_VALUE,
    Bound,
    BoundedResult,
    ComputeBounds,
    ExecConfinement,
    IsolationLevel,
    JsonValue,
    RaisedInChild,
)
from fairlib.core.security_context import _bind_isolation
from fairlib.core.security_manager import SecurityManager
from fairlib.core.stream_run import worker_command
from fairlib.modules.security.code_run import run_code
from fairlib.modules.security.local_workspace import LocalWorkspace
from tests.modules.conftest import PATIENCE_SECONDS, linux_only, supported_host_only
from tests.modules.security.sandbox_helpers import (
    decoded,
    named_run_frame,
    result_of,
)

ISOLATED = IsolationLevel.ISOLATED
BOUNDS = ComputeBounds(wall_seconds=PATIENCE_SECONDS)


class _MinimalManager(SecurityManager):
    """A subclass that overrides one screen."""

    def validate_input(self, input_data: Any, schema: Optional[dict] = None) -> bool:
        return True


class _RecordingManager(_MinimalManager):
    """Records every bounded run it is asked for and answers with a fixed result."""

    def __init__(self) -> None:
        super().__init__(LocalWorkspace())
        self.runs: list[dict[str, Any]] = []

    def _record(self, entry_point: str, arguments: Any, **options: Any) -> None:
        self.runs.append(
            {"entry_point": entry_point, "arguments": arguments, **options}
        )

    async def arun_bounded(
        self,
        entry_point: str,
        arguments: Mapping[str, JsonValue],
        *,
        bounds: Optional[ComputeBounds] = None,
        required: IsolationLevel = IsolationLevel.BOUNDED,
        tool_name: Optional[str] = None,
    ) -> BoundedResult:
        self._record(entry_point, arguments, bounds=bounds, required=required)
        return _answer()


def _answer() -> BoundedResult:
    return BoundedResult(
        value={CODE_RUN_VALUE: 7, CODE_RUN_STDOUT: "printed"},
        raised=None,
        stdout="",
        stderr="",
        truncated=frozenset(),
        isolation=ISOLATED,
        exit_status=0,
        duration_seconds=0.1,
    )


class TestTheContract:
    def test_the_signature_takes_bindings_and_bounds_and_answers_a_result(
        self,
    ) -> None:
        signature = inspect.signature(SecurityManager.asandbox_code_execution)
        names = list(signature.parameters)
        assert names == ["self", "code", "language", "bindings", "bounds"]
        for name in ("language", "bindings", "bounds"):
            assert signature.parameters[name].kind is inspect.Parameter.KEYWORD_ONLY
        assert signature.parameters["language"].default == "python"
        assert signature.parameters["bindings"].default is None
        assert signature.parameters["bounds"].default is None
        assert "BoundedResult" in str(signature.return_annotation)

    def test_no_required_level_is_offered_to_the_caller(self) -> None:
        signature = inspect.signature(SecurityManager.asandbox_code_execution)
        assert "required" not in signature.parameters

    def test_the_run_is_the_code_run_entry_point_at_the_isolated_level(self) -> None:
        manager = _RecordingManager()
        result = asyncio.run(
            manager.asandbox_code_execution(
                "result = rows", bindings={"rows": [1, 2]}, bounds=BOUNDS
            )
        )
        assert result.value == 7
        assert manager.runs == [
            {
                "entry_point": CODE_RUN_ENTRY_POINT,
                "arguments": {"code": "result = rows", "bindings": {"rows": [1, 2]}},
                "bounds": BOUNDS,
                "required": ISOLATED,
            }
        ]

    def test_no_bindings_and_no_bounds_reach_the_run_as_empty_and_none(self) -> None:
        manager = _RecordingManager()
        asyncio.run(manager.asandbox_code_execution("result = 1"))
        assert manager.runs == [
            {
                "entry_point": CODE_RUN_ENTRY_POINT,
                "arguments": {"code": "result = 1", "bindings": {}},
                "bounds": None,
                "required": ISOLATED,
            }
        ]

    @pytest.mark.parametrize("language", ["r", "javascript", "Python", "", 3, None])
    def test_a_language_other_than_python_is_refused_before_any_run(
        self, language: Any
    ) -> None:
        manager = _RecordingManager()
        with pytest.raises(ConfigurationError):
            asyncio.run(manager.asandbox_code_execution("x", language=language))
        with pytest.raises(ConfigurationError):
            asyncio.run(manager.asandbox_code_execution("x", language=language))
        assert manager.runs == []

    @pytest.mark.parametrize(
        "bindings",
        [
            {"x": object()},
            {"x": float("nan")},
            {"x": (1, 2)},
            {1: 2},
            {"not an identifier": 1},
            {"__builtins__": {}},
            ["x"],
        ],
    )
    def test_bindings_that_are_not_named_json_values_are_refused(
        self, bindings: Any
    ) -> None:
        manager = _RecordingManager()
        with pytest.raises(ConfigurationError):
            asyncio.run(manager.asandbox_code_execution("x", bindings=bindings))
        assert manager.runs == []

    @pytest.mark.parametrize("code", [b"result = 1", None, 3])
    def test_code_that_is_not_a_str_is_refused(self, code: Any) -> None:
        manager = _RecordingManager()
        with pytest.raises(ConfigurationError):
            asyncio.run(manager.asandbox_code_execution(code))
        assert manager.runs == []


@pytest.fixture
def manager() -> SecurityManager:
    return SecurityManager(LocalWorkspace())


@linux_only
@supported_host_only
@pytest.mark.usefixtures("work_root", "spawned")
class TestIsolatedRuns:
    def test_the_value_is_the_result_global(self, manager: SecurityManager) -> None:
        result = asyncio.run(
            manager.asandbox_code_execution("result = 2 + 3", bounds=BOUNDS)
        )
        assert result.completed
        assert result.value == 5
        assert result.isolation is ISOLATED

    def test_no_result_global_is_none(self, manager: SecurityManager) -> None:
        result = asyncio.run(manager.asandbox_code_execution("x = 10", bounds=BOUNDS))
        assert result.completed
        assert result.value is None

    def test_bindings_are_globals(self, manager: SecurityManager) -> None:
        result = asyncio.run(
            manager.asandbox_code_execution(
                "result = {'total': sum(rows) * factor, 'name': label}",
                bindings={"rows": [1, 2, 3], "factor": 2, "label": 'it\'s "x"\n'},
                bounds=BOUNDS,
            )
        )
        assert result.value == {"total": 12, "name": 'it\'s "x"\n'}

    def test_the_codes_exception_comes_back_as_raised(
        self, manager: SecurityManager
    ) -> None:
        result = asyncio.run(
            manager.asandbox_code_execution(
                "print('before')\nraise ValueError('boom')", bounds=BOUNDS
            )
        )
        assert not result.completed
        assert result.raised is not None
        assert result.raised.type_name == "ValueError"
        assert result.raised.text == "boom"
        assert result.stderr == "before\n"

    def test_what_the_code_prints_comes_back_on_stdout_with_its_value(
        self, manager: SecurityManager
    ) -> None:
        result = asyncio.run(
            manager.asandbox_code_execution(
                "import sys\nprint('printed')\nprint('warned', file=sys.stderr)\nresult = 7",
                bounds=BOUNDS,
            )
        )
        assert result.value == 7
        assert result.stdout == "printed\n"
        assert result.stderr == "warned\n"

    def test_what_reaches_the_descriptor_itself_is_the_merged_stream(
        self, manager: SecurityManager
    ) -> None:
        result = asyncio.run(
            manager.asandbox_code_execution(
                "import os\nprint('printed')\nos.write(1, b'written')\nresult = 7",
                bounds=BOUNDS,
            )
        )
        assert result.stdout == "printed\n"
        assert result.stderr == "written"

    def test_a_print_flood_past_the_output_bound_is_held_in_the_child(
        self, manager: SecurityManager
    ) -> None:
        """A named run's print is not the output bound's: it comes back with the value."""
        bounds = ComputeBounds(wall_seconds=PATIENCE_SECONDS, output_bytes=1024)
        result = asyncio.run(
            manager.asandbox_code_execution(
                "print('x' * 4096)\nresult = 7", bounds=bounds
            )
        )
        assert result.value == 7
        assert result.stdout == "x" * 4096 + "\n"
        assert result.truncated == frozenset()

    def test_a_print_flood_meets_the_memory_bound(
        self, manager: SecurityManager
    ) -> None:
        bounds = ComputeBounds(
            wall_seconds=PATIENCE_SECONDS, memory_bytes=1 << 30, output_bytes=1024
        )
        with pytest.raises(ResourceBoundExceededError) as info:
            asyncio.run(
                manager.asandbox_code_execution(
                    "while True:\n    print('x' * (1 << 20))", bounds=bounds
                )
            )
        assert info.value.bound is Bound.MEMORY

    def test_a_memory_error_is_the_memory_bound_whatever_the_code_printed(
        self, manager: SecurityManager
    ) -> None:
        bounds = ComputeBounds(
            wall_seconds=PATIENCE_SECONDS, memory_bytes=1 << 30, output_bytes=1024
        )
        with pytest.raises(ResourceBoundExceededError) as info:
            asyncio.run(
                manager.asandbox_code_execution(
                    "print('x' * 4096)\nraise MemoryError()", bounds=bounds
                )
            )
        assert info.value.bound is Bound.MEMORY

    def test_what_a_raise_printed_past_the_output_bound_is_the_output_bound(
        self, manager: SecurityManager
    ) -> None:
        bounds = ComputeBounds(wall_seconds=PATIENCE_SECONDS, output_bytes=1024)
        with pytest.raises(ResourceBoundExceededError) as info:
            asyncio.run(
                manager.asandbox_code_execution(
                    "print('x' * 4096)\nraise ValueError('boom')", bounds=bounds
                )
            )
        assert info.value.bound is Bound.OUTPUT

    def test_a_hostile_exception_still_comes_back(
        self, manager: SecurityManager
    ) -> None:
        code = (
            "class Boom(Exception):\n"
            "    def __str__(self):\n"
            "        raise RuntimeError('gotcha')\n"
            "raise Boom('x')\n"
        )
        result = asyncio.run(manager.asandbox_code_execution(code, bounds=BOUNDS))
        assert result.raised is not None
        assert result.raised.type_name == "Boom"
        assert result.raised.text == "<unrenderable Boom>"

    def test_a_result_that_is_not_json_is_the_codes_own_failure(
        self, manager: SecurityManager
    ) -> None:
        result = asyncio.run(
            manager.asandbox_code_execution("result = {1, 2}", bounds=BOUNDS)
        )
        assert result.raised is not None
        assert result.raised.type_name == "ConfigurationError"
        assert "set" in result.raised.text

    def test_files_it_writes_return_as_artifacts(
        self, manager: SecurityManager
    ) -> None:
        code = (
            "import os\n"
            "open('out.txt', 'w').write('hello')\n"
            "open('data.bin', 'wb').write(bytes(range(256)))\n"
            "os.mkdir('sub')\n"
            "open('sub/inner.txt', 'w').write('deep')\n"
        )
        result = asyncio.run(manager.asandbox_code_execution(code, bounds=BOUNDS))
        assert result.completed, result.raised
        assert dict(result.artifacts) == {
            "data.bin": bytes(range(256)),
            "out.txt": b"hello",
        }

    def test_a_symbolic_link_artifact_is_not_followed(
        self, manager: SecurityManager
    ) -> None:
        code = (
            "import os, sys\n"
            "os.symlink(sys.executable, 'plot.png')\n"
            "open('real.txt', 'w').write('mine')\n"
        )
        result = asyncio.run(manager.asandbox_code_execution(code, bounds=BOUNDS))
        assert result.completed, result.raised
        assert dict(result.artifacts) == {"real.txt": b"mine"}

    def test_the_code_cannot_read_outside_or_open_a_socket(
        self, manager: SecurityManager, tmp_path: Path
    ) -> None:
        secret = tmp_path / "secret.txt"
        secret.write_text("private")
        code = (
            "import socket\n"
            "outcome = {}\n"
            "try:\n"
            "    open(path).read()\n"
            "    outcome['read'] = 'ok'\n"
            "except OSError as exc:\n"
            "    outcome['read'] = type(exc).__name__\n"
            "try:\n"
            "    socket.socket(socket.AF_INET, socket.SOCK_STREAM)\n"
            "    outcome['socket'] = 'ok'\n"
            "except OSError as exc:\n"
            "    outcome['socket'] = type(exc).__name__\n"
            "result = outcome\n"
        )
        result = asyncio.run(
            manager.asandbox_code_execution(
                code, bindings={"path": str(secret)}, bounds=BOUNDS
            )
        )
        assert result.value == {"read": "PermissionError", "socket": "PermissionError"}

    def test_a_computed_value_comes_back_at_the_isolated_level(
        self, manager: SecurityManager
    ) -> None:
        result = asyncio.run(
            manager.asandbox_code_execution(
                "result = [n * n for n in values]",
                bindings={"values": [1, 2, 3]},
                bounds=BOUNDS,
            )
        )
        assert result.value == [1, 4, 9]
        assert result.isolation is ISOLATED

    def test_every_run_is_an_isolated_event(self) -> None:
        bus = AgentEventBus()
        seen: list[BoundedRunEvent] = []
        bus.subscribe(BoundedRunEvent, seen.append)
        manager = SecurityManager(LocalWorkspace(), events=bus)
        asyncio.run(manager.asandbox_code_execution("result = 1", bounds=BOUNDS))
        assert len(seen) == 1
        event = seen[0]
        assert event.entry_point == CODE_RUN_ENTRY_POINT
        assert event.required is ISOLATED
        assert event.achieved is ISOLATED
        assert event.outcome is BoundedRunEvent.Outcome.COMPLETED


@linux_only
@pytest.mark.usefixtures("work_root", "spawned")
class TestModelCodeNeverRunsUnconfined:
    def test_a_host_without_isolation_refuses_before_any_spawn(
        self, isolation_unsupported: Any, spawned: list
    ) -> None:
        manager = SecurityManager(isolation_unsupported.workspace())
        with pytest.raises(SandboxUnavailableError) as info:
            asyncio.run(manager.asandbox_code_execution("result = 1"))
        assert info.value.required is ISOLATED
        assert spawned == []

    def test_the_entry_point_refuses_in_a_bounded_child(self) -> None:
        # The backend is driven directly: the driver refuses this request before
        # any spawn, so only the worker's own frame reaches the in-child check.
        answer = asyncio.run(
            asyncio.wait_for(
                LocalWorkspace().exec(
                    worker_command(),
                    cwd=None,
                    stdin=named_run_frame(
                        CODE_RUN_ENTRY_POINT,
                        {
                            "code": "open('ran.txt', 'w').write('ran')\nresult = 1",
                            "bindings": {},
                        },
                        required=IsolationLevel.BOUNDED,
                        collect_artifacts=True,
                    ),
                    limits=BOUNDS,
                    required=IsolationLevel.BOUNDED,
                    confinement=ExecConfinement(),
                    label="the code run",
                ),
                PATIENCE_SECONDS,
            )
        )
        assert answer.level is IsolationLevel.BOUNDED
        reply = result_of(decoded(answer.stdout)[0])
        assert reply[protocol.FIELD_STATUS] == protocol.STATUS_RAISED
        raised = reply[protocol.FIELD_RAISED]
        assert raised[protocol.FIELD_TYPE_NAME] == "SandboxUnavailableError"
        assert "isolated level" in raised[protocol.FIELD_TEXT]
        assert reply.get(protocol.FIELD_ARTIFACTS, {}) == {}

    def test_the_entry_point_reads_its_level_and_nothing_of_the_kernel(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """In an unconfined process, the level bound is all the entry point asks."""
        monkeypatch.chdir(tmp_path)

        def at(level: Optional[IsolationLevel]) -> Any:
            if level is not None:
                _bind_isolation(level)
            return run_code("open('ran.txt', 'w').close()\nresult = 1", {})

        for level in (IsolationLevel.BOUNDED, None):
            with pytest.raises(SandboxUnavailableError, match="isolated level"):
                contextvars.copy_context().run(at, level)
            assert not (tmp_path / "ran.txt").exists()
        ran = contextvars.copy_context().run(at, IsolationLevel.ISOLATED)
        assert ran[CODE_RUN_VALUE] == 1
        assert (tmp_path / "ran.txt").exists()


class _LyingManager(_RecordingManager):
    """Answers every run at the bounded level, whatever the run required."""

    async def arun_bounded(self, entry_point: str, arguments: Any, **options: Any):
        await super().arun_bounded(entry_point, arguments, **options)
        return _weaker()

    def available_levels(self) -> frozenset[IsolationLevel]:
        return frozenset({IsolationLevel.BOUNDED})


def _weaker() -> BoundedResult:
    return BoundedResult(
        value=7,
        raised=None,
        stdout="",
        stderr="",
        truncated=frozenset(),
        isolation=IsolationLevel.BOUNDED,
        exit_status=0,
        duration_seconds=0.1,
    )


class TestTheLevelTheRunReached:
    def test_a_result_below_isolated_is_refused(self) -> None:
        manager = _LyingManager()
        with pytest.raises(SandboxUnavailableError) as info:
            asyncio.run(manager.asandbox_code_execution("result = 7"))
        assert info.value.required is ISOLATED
        assert info.value.available == frozenset({IsolationLevel.BOUNDED})

    def test_a_result_at_isolated_is_returned(self) -> None:
        result = asyncio.run(_RecordingManager().asandbox_code_execution("result = 7"))
        assert result.value == 7
        assert result.stdout == "printed"

    @pytest.mark.parametrize(
        "value",
        [
            None,
            7,
            [],
            {CODE_RUN_VALUE: 7},
            {CODE_RUN_VALUE: 7, CODE_RUN_STDOUT: "x", "other": 1},
            {CODE_RUN_VALUE: 7, CODE_RUN_STDOUT: 3},
        ],
    )
    def test_a_reply_that_is_not_the_entry_points_is_refused(self, value: Any) -> None:
        class Other(_RecordingManager):
            async def arun_bounded(self, *args: Any, **kwargs: Any) -> BoundedResult:
                return replace(_answer(), value=value)

        with pytest.raises(SandboxWorkerError) as info:
            asyncio.run(Other().asandbox_code_execution("result = 7"))
        assert info.value.kind is SandboxWorkerError.Kind.BAD_REPLY

    def test_a_raise_passes_through_as_it_came(self) -> None:
        raised = RaisedInChild(type_name="ValueError", text="boom")

        class Raising(_RecordingManager):
            async def arun_bounded(self, *args: Any, **kwargs: Any) -> BoundedResult:
                return replace(_answer(), value=None, raised=raised, stdout="before")

        result = asyncio.run(
            Raising().asandbox_code_execution("raise ValueError('boom')")
        )
        assert result.raised == raised
        assert result.stdout == "before"


@linux_only
@pytest.mark.usefixtures("work_root")
class TestTheManagerRefusesCodeBelowIsolated:
    def test_a_code_run_asked_at_bounded_is_refused_before_any_spawn(
        self, spawned: list
    ) -> None:
        bus = AgentEventBus()
        seen: list[BoundedRunEvent] = []
        bus.subscribe(BoundedRunEvent, seen.append)
        manager = SecurityManager(LocalWorkspace(), events=bus)
        with pytest.raises(ConfigurationError) as info:
            asyncio.run(
                manager.arun_bounded(
                    CODE_RUN_ENTRY_POINT,
                    {"code": "result = 1", "bindings": {}},
                    bounds=BOUNDS,
                    required=IsolationLevel.BOUNDED,
                )
            )
        assert not isinstance(info.value, SandboxUnavailableError)
        assert "asandbox_code_execution" in str(info.value)
        assert spawned == []
        (event,) = seen
        assert event.outcome is BoundedRunEvent.Outcome.REFUSED
        assert event.achieved is None
        assert event.duration_seconds == 0.0


@linux_only
@supported_host_only
@pytest.mark.usefixtures("work_root", "spawned")
class TestWhatComesBackFromTheWorkDirectory:
    def test_library_caches_and_temporary_files_are_not_artifacts(
        self, manager: SecurityManager
    ) -> None:
        code = (
            "import tempfile\n"
            "import matplotlib\n"
            "matplotlib.use('Agg')\n"
            "import matplotlib.pyplot as plt\n"
            "plt.figure()\n"
            "plt.text(0.5, 0.5, 'drawn')\n"
            "tempfile.mkstemp()\n"
            "open('out.txt', 'w').write('mine')\n"
        )
        result = asyncio.run(manager.asandbox_code_execution(code, bounds=BOUNDS))
        assert result.completed, result.raised
        assert dict(result.artifacts) == {"out.txt": b"mine"}

    def test_a_raise_over_the_artifact_ceiling_keeps_its_own_text(
        self, manager: SecurityManager
    ) -> None:
        size = protocol.ARTIFACT_BYTES_CEILING + (1 << 20)
        code = (
            f"open('big.bin', 'wb').write(b'x' * {size})\n"
            "raise ValueError('the real error')\n"
        )
        result = asyncio.run(manager.asandbox_code_execution(code, bounds=BOUNDS))
        assert result.raised is not None
        assert result.raised.type_name == "ValueError"
        assert result.raised.text.startswith("the real error")
        assert "not returned" in result.raised.text
        assert dict(result.artifacts) == {}

    def test_a_fifo_the_code_leaves_is_skipped_and_named(
        self, manager: SecurityManager
    ) -> None:
        code = (
            "import os\n"
            "os.mkfifo('plot.png')\n"
            "open('real.txt', 'w').write('mine')\n"
            "result = 1\n"
        )
        result = asyncio.run(manager.asandbox_code_execution(code, bounds=BOUNDS))
        assert result.completed, result.raised
        assert dict(result.artifacts) == {"real.txt": b"mine"}
        assert "plot.png" in result.stderr

    def test_a_value_that_would_expand_past_the_node_ceiling_is_refused(
        self, manager: SecurityManager
    ) -> None:
        from fairlib.core import bounded_io
        from fairlib.core.errors import SandboxWorkerError

        count = bounded_io.MAX_REPLY_NODES + 1
        with pytest.raises(SandboxWorkerError, match="too_complex"):
            asyncio.run(
                manager.asandbox_code_execution(
                    f"result = [[] for _ in range({count})]", bounds=BOUNDS
                )
            )
