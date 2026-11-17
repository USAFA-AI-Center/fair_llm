# tests/modules/security/test_bounded_tool.py
"""A tool runs inside the bounded child by declaration: the child entry point, the
manager-side helper that dispatches through it, and the kind a tool failure keeps on
the way back."""

import asyncio
import inspect
import os
import subprocess
import sys
from abc import ABCMeta
from typing import Any, Optional

import pytest
from pydantic import BaseModel

from fairlib.core import sandbox_worker as protocol
from fairlib.core.bounded_dispatch import bounded_tool_output
from fairlib.core.bounded_io import ReplyReader
from fairlib.core.bounded_request import bounded_tool_request
from fairlib.core.capability_bag import CapabilityBag
from fairlib.core.errors import (
    ConfigurationError,
    InputRequired,
    ResourceBoundExceededError,
    SandboxUnavailableError,
    SandboxWorkerError,
    ToolInputValidationError,
    ToolInvocationError,
)
from fairlib.core.interfaces.tools import AbstractTool
from fairlib.core.managed_workspace import ManagedWorkspace
from fairlib.core.sandbox import (
    BOUNDED_TOOL_ENTRY_POINT,
    Bound,
    BoundedDispatch,
    BoundedResult,
    ComputeBounds,
    IsolationLevel,
    RaisedInChild,
)
from fairlib.core.security_manager import SecurityManager
from fairlib.core.session_records import InputRequest
from fairlib.core.types import (
    SideEffect,
    StringInput,
    TextResult,
    ToolCallContext,
    ToolOutput,
)
from fairlib.modules.security import sandbox_launcher as launcher
from fairlib.modules.security.bounded_tool import run_tool
from fairlib.modules.security.local_workspace import LocalWorkspace
from fairlib.modules.security.sandbox_selftest import SelftestTool
from tests.dispatching import dispatch_one
from tests.modules.conftest import RunnerWorkspace, linux_only, supported_host_only
from tests.modules.security.sandbox_helpers import named_request
from tests.test_no_inprocess_exec import (
    IMPORT_FUNCTIONS,
    _file_loads,
    _imported_roots,
)
from tests.tool_context import call_context

_WALL = ComputeBounds(wall_seconds=10)


def _bounded(bounds: ComputeBounds = _WALL) -> BoundedDispatch:
    return BoundedDispatch(bounds=bounds, required=IsolationLevel.BOUNDED)


def _run(tool: AbstractTool, text: str, bounds: ComputeBounds = _WALL) -> ToolOutput:
    manager = SecurityManager(LocalWorkspace())
    return asyncio.run(
        manager.arun_tool_bounded(
            tool, StringInput(input=text), _bounded(bounds), call_context(tool)
        )
    )


class TestThroughTheRealChild:
    def test_the_tool_runs_in_the_child_and_its_output_comes_back(
        self, work_root
    ) -> None:
        output = _run(SelftestTool(), "echo:hello")
        assert type(output) is TextResult
        assert output.render() == "hello"

    def test_construction_arguments_reach_the_child(self, work_root) -> None:
        assert _run(SelftestTool(prefix="p:"), "echo:hello").render() == "p:hello"

    def test_a_tool_failure_keeps_its_kind(self, work_root) -> None:
        with pytest.raises(ToolInvocationError) as info:
            _run(SelftestTool(), "raise_tool:bad input")
        assert info.value.kind is ToolInvocationError.Kind.VALIDATION
        assert info.value.retryable is False
        assert info.value.tool_name == "sandbox_selftest_tool"
        assert "bad input" in str(info.value)

    def test_any_other_raise_is_an_unknown_tool_failure(self, work_root) -> None:
        with pytest.raises(ToolInvocationError) as info:
            _run(SelftestTool(), "raise:broken")
        assert info.value.kind is ToolInvocationError.Kind.UNKNOWN
        assert info.value.raw_output == "ConfigurationError"
        assert "broken" in str(info.value)

    def test_a_wall_bound_stops_the_tool(self, work_root) -> None:
        with pytest.raises(ResourceBoundExceededError) as info:
            _run(SelftestTool(), "sleep:30", ComputeBounds(wall_seconds=1))
        assert info.value.bound is Bound.WALL

    def test_a_return_that_is_not_a_tool_output_is_a_typed_failure(
        self, work_root
    ) -> None:
        with pytest.raises(ToolInvocationError, match="not a ToolOutput"):
            _run(SelftestTool(), "wrong_type:text")

    def test_the_child_holds_no_security_manager(self, work_root) -> None:
        assert _run(SelftestTool(), "manager").render() == "manager bound: False"

    def test_the_child_validates_the_input_again(self, work_root) -> None:
        manager = SecurityManager(LocalWorkspace())
        result = asyncio.run(
            manager.arun_bounded(
                BOUNDED_TOOL_ENTRY_POINT,
                {
                    "tool": "fairlib.modules.security.sandbox_selftest:SelftestTool",
                    "construction": {},
                    "tool_input": {"no_such_field": 1},
                    "run_id": "t",
                    "call_id": "c",
                },
                bounds=_WALL,
            )
        )
        assert result.raised is not None
        assert result.raised.type_name == "ToolInputValidationError"
        assert result.raised.kind == "validation"

    def test_a_class_that_is_not_a_tool_is_refused_by_the_child(
        self, work_root
    ) -> None:
        manager = SecurityManager(LocalWorkspace())
        result = asyncio.run(
            manager.arun_bounded(
                BOUNDED_TOOL_ENTRY_POINT,
                {
                    "tool": "fairlib.modules.security.sandbox_selftest:echo",
                    "construction": {},
                    "tool_input": {"input": "x"},
                    "run_id": "t",
                    "call_id": "c",
                },
                bounds=_WALL,
            )
        )
        assert result.raised is not None
        assert result.raised.type_name == "ConfigurationError"
        assert "not an AbstractTool class" in result.raised.text

    def test_the_event_reports_the_generic_entry_point(self, work_root) -> None:
        from fairlib.core.event_bus import AgentEventBus
        from fairlib.core.events import BoundedRunEvent

        bus = AgentEventBus()
        seen: list[BoundedRunEvent] = []
        bus.subscribe(BoundedRunEvent, seen.append)
        manager = SecurityManager(LocalWorkspace(), events=bus)
        asyncio.run(
            manager.arun_tool_bounded(
                SelftestTool(),
                StringInput(input="echo:e"),
                _bounded(),
                call_context(SelftestTool()),
            )
        )
        assert [e.entry_point for e in seen] == [BOUNDED_TOOL_ENTRY_POINT]
        assert seen[0].outcome is BoundedRunEvent.Outcome.COMPLETED


class TestRunToolInProcess:
    @pytest.mark.parametrize(
        ("path", "fragment"),
        [
            ("no-colon", "package.module:ClassName"),
            (":Only", "package.module:ClassName"),
            ("fairlib.modules.security.sandbox_selftest:echo", "not an AbstractTool"),
            (
                "fairlib.modules.security.sandbox_selftest:Missing",
                "not an AbstractTool",
            ),
        ],
    )
    def test_a_bad_class_path_is_refused(self, path: str, fragment: str) -> None:
        with pytest.raises(ConfigurationError, match=fragment):
            run_tool(path, {}, {"input": "x"}, "t", "c")

    def test_a_construction_that_is_not_a_mapping_is_refused(self) -> None:
        with pytest.raises(ConfigurationError, match="mapping"):
            run_tool(
                "fairlib.modules.security.sandbox_selftest:SelftestTool",
                ["prefix"],  # pyright: ignore[reportArgumentType]
                {"input": "x"},
                "t",
                "c",
            )

    def test_it_returns_the_output_schema_as_json(self) -> None:
        value = run_tool(
            "fairlib.modules.security.sandbox_selftest:SelftestTool",
            {"prefix": "a-"},
            {"input": "echo:b"},
            "t",
            "c",
        )
        assert value == {"result": "a-b"}


class _RecordingManager(SecurityManager):
    """Records the bounded request and answers with a canned result."""

    def __init__(self, result: Optional[BoundedResult] = None) -> None:
        super().__init__(LocalWorkspace())
        self.result = result
        self.requests: list[tuple[str, dict[str, Any], Optional[ComputeBounds]]] = []
        self.tool_names: list[Optional[str]] = []
        self.required: list[Optional[IsolationLevel]] = []

    async def arun_bounded(
        self,
        entry_point,
        arguments,
        *,
        bounds=None,
        required=None,
        tool_name=None,
        events=None,
    ):
        self.tool_names.append(tool_name)
        self.required.append(required)
        self.requests.append((entry_point, dict(arguments), bounds))
        if self.result is None:
            raise SandboxWorkerError("no child here")
        return self.result


def _result(**overrides: Any) -> BoundedResult:
    fields: dict[str, Any] = dict(
        value={"result": "ok"},
        raised=None,
        stderr="",
        truncated=frozenset(),
        isolation=IsolationLevel.BOUNDED,
        exit_status=0,
        duration_seconds=0.01,
    )
    fields.update(overrides)
    return BoundedResult(**fields)


class _Echo(AbstractTool):
    name = "echo_tool"
    description = "echo"
    input_schema = StringInput
    output_schema = TextResult
    side_effect = SideEffect.READ_ONLY
    isolation = IsolationLevel.BOUNDED

    async def acall(
        self, tool_input: StringInput, context: ToolCallContext
    ) -> ToolOutput:
        return TextResult(result=tool_input.input)


class _Rooted(_Echo):
    name = "rooted_tool"

    def __init__(self, root: str, depth: int = 1) -> None:
        self.root = root
        self.depth = depth


class _RootedWithConstruction(_Rooted):
    name = "rooted_with_construction"

    def bounded_construction(self) -> dict[str, Any]:
        return {"root": self.root, "depth": self.depth}


class _NotJsonConstruction(_Echo):
    name = "not_json"

    def bounded_construction(self) -> dict[str, Any]:
        return {"when": object()}


class _NotAMappingConstruction(_Echo):
    name = "not_a_mapping"

    def bounded_construction(self):  # pyright: ignore[reportIncompatibleMethodOverride]
        return ["root"]


class TestTheRequest:
    def test_it_names_the_class_and_carries_construction_and_input(self) -> None:
        request = bounded_tool_request(
            _RootedWithConstruction("/srv", depth=2),
            StringInput(input="x"),
            call_context(_RootedWithConstruction("/srv", depth=2)),
        )
        assert request == {
            "tool": f"{__name__}:_RootedWithConstruction",
            "construction": {"root": "/srv", "depth": 2},
            "tool_input": {"input": "x"},
            "run_id": "t",
            "call_id": "c",
        }

    def test_the_manager_sends_it_to_the_generic_entry_point(self) -> None:
        manager = _RecordingManager(_result())
        output = asyncio.run(
            manager.arun_tool_bounded(
                _Echo(), StringInput(input="x"), _bounded(), call_context(_Echo())
            )
        )
        assert output == TextResult(result="ok")
        assert manager.requests == [
            (
                BOUNDED_TOOL_ENTRY_POINT,
                {
                    "tool": f"{__name__}:_Echo",
                    "construction": {},
                    "tool_input": {"input": "x"},
                    "run_id": "t",
                    "call_id": "c",
                },
                _WALL,
            )
        ]

    def test_a_main_module_class_is_refused_before_any_spawn(self) -> None:
        tool = _Echo()
        cls = type("MainTool", (_Echo,), {"__module__": "__main__"})
        manager = _RecordingManager(_result())
        with pytest.raises(ConfigurationError, match="__main__"):
            asyncio.run(
                manager.arun_tool_bounded(
                    cls(), StringInput(input="x"), _bounded(), call_context(cls())
                )
            )
        assert manager.requests == []
        del tool

    def test_a_nested_class_is_refused(self) -> None:
        class Nested(_Echo):
            pass

        with pytest.raises(ConfigurationError, match="inside another definition"):
            bounded_tool_request(
                Nested(), StringInput(input="x"), call_context(Nested())
            )

    def test_an_unresolvable_module_is_refused(self) -> None:
        cls = type("Lost", (_Echo,), {"__module__": "no_such_package.no_such_module"})
        with pytest.raises(ConfigurationError, match="cannot be found"):
            bounded_tool_request(cls(), StringInput(input="x"), call_context(cls()))

    def test_a_required_constructor_parameter_without_construction_is_refused(
        self,
    ) -> None:
        with pytest.raises(ConfigurationError, match="'root'"):
            bounded_tool_request(
                _Rooted("/srv"), StringInput(input="x"), call_context(_Rooted("/srv"))
            )

    def test_a_construction_value_that_is_not_json_is_refused(self) -> None:
        with pytest.raises(ConfigurationError, match="mapping of str to JSON"):
            bounded_tool_request(
                _NotJsonConstruction(),
                StringInput(input="x"),
                call_context(_NotJsonConstruction()),
            )

    def test_a_construction_that_is_not_a_mapping_is_refused(self) -> None:
        with pytest.raises(ConfigurationError, match="mapping of str to JSON"):
            bounded_tool_request(
                _NotAMappingConstruction(),
                StringInput(input="x"),
                call_context(_NotAMappingConstruction()),
            )


class TestTheOutput:
    def test_a_value_the_output_schema_refuses_is_a_typed_failure(self) -> None:
        with pytest.raises(ToolInvocationError, match="output_schema refuses") as info:
            bounded_tool_output(_Echo(), _result(value={"nope": 1}))
        assert info.value.tool_name == "echo_tool"
        assert info.value.raw_output == "{'nope': 1}"

    @pytest.mark.parametrize(
        ("kind", "expected"),
        [
            ("validation", ToolInvocationError.Kind.VALIDATION),
            ("timeout", ToolInvocationError.Kind.TIMEOUT),
            ("no_such_kind", ToolInvocationError.Kind.UNKNOWN),
            (None, ToolInvocationError.Kind.UNKNOWN),
        ],
    )
    def test_a_raise_becomes_a_tool_failure_of_the_carried_kind(
        self, kind: Optional[str], expected: ToolInvocationError.Kind
    ) -> None:
        raised = RaisedInChild(type_name="SomeError", text="what happened", kind=kind)
        with pytest.raises(ToolInvocationError) as info:
            bounded_tool_output(_Echo(), _result(value=None, raised=raised))
        assert info.value.kind is expected
        assert info.value.raw_output == "SomeError"
        assert str(info.value) == "what happened"

    def test_an_output_schema_that_is_not_a_tool_output_is_a_declaration_defect(
        self,
    ) -> None:
        class _Plain(BaseModel):
            result: str

        class _Odd(_Echo):
            output_schema = _Plain

        tool = _Odd()
        with pytest.raises(ConfigurationError, match="must be a ToolOutput subclass"):
            bounded_tool_request(tool, StringInput(input="x"), call_context(tool))


class TestTheKindOnTheWire:
    def test_the_worker_adds_the_kind_only_when_it_has_one(self) -> None:
        plain = protocol.Reply(protocol.STATUS_RAISED, "t", type_name="E").message()
        assert plain["raised"] == {"type_name": "E", "text": "t"}
        kinded = protocol.Reply(
            protocol.STATUS_RAISED, "t", type_name="E", kind="validation"
        ).message()
        assert kinded["raised"] == {"type_name": "E", "text": "t", "kind": "validation"}

    def test_describe_tool_failure_reads_the_real_type(self) -> None:
        from fairlib.core.errors import ToolInputValidationError

        assert protocol.describe_tool_failure(ValueError("x")) == ""
        assert protocol.describe_tool_failure(ConfigurationError("x")) == ""
        assert (
            protocol.describe_tool_failure(ToolInputValidationError("x", tool_name="t"))
            == "validation"
        )

        class _Liar(Exception):
            __class__ = ToolInvocationError  # pyright: ignore[reportAssignmentType, reportIncompatibleMethodOverride]

        assert protocol.describe_tool_failure(_Liar("x")) == ""

    def _reader(self) -> ReplyReader:
        return ReplyReader(
            BOUNDED_TOOL_ENTRY_POINT, _WALL, IsolationLevel.BOUNDED, 1000, 1
        )

    def test_the_reader_keeps_an_absent_kind_as_none(self) -> None:
        raised = self._reader().raised({"raised": {"type_name": "E", "text": "t"}})
        assert raised == RaisedInChild("E", "t", None)

    def test_the_reader_reads_a_kind(self) -> None:
        raised = self._reader().raised(
            {"raised": {"type_name": "E", "text": "t", "kind": "validation"}}
        )
        assert raised.kind == "validation"

    def test_the_reader_refuses_a_kind_that_is_not_text(self) -> None:
        with pytest.raises(SandboxWorkerError, match="kind is not text"):
            self._reader().raised(
                {"raised": {"type_name": "E", "text": "t", "kind": 3}}
            )

    def test_raised_in_child_refuses_a_kind_that_is_not_text(self) -> None:
        with pytest.raises(ConfigurationError, match="kind"):
            RaisedInChild("E", "t", kind=3)  # pyright: ignore[reportArgumentType]


class TestAThreadThatCannotStart:
    def test_the_check_reads_the_real_type_and_the_exact_message(self) -> None:
        assert protocol.is_thread_start_failure(RuntimeError("can't start new thread"))
        assert not protocol.is_thread_start_failure(RuntimeError("something else"))
        assert not protocol.is_thread_start_failure(
            MemoryError("can't start new thread")
        )

        class _Posing(RuntimeError):
            pass

        assert not protocol.is_thread_start_failure(_Posing("can't start new thread"))

    def test_under_a_memory_bound_it_is_the_memory_status(self, monkeypatch) -> None:
        worker = protocol.Worker()

        def failing(*args: Any, **kwargs: Any) -> object:
            raise RuntimeError("can't start new thread")

        monkeypatch.setattr(protocol, "resolve_entry_point", lambda *a: failing)
        monkeypatch.setattr(worker, "limit_cpu", lambda seconds: None)
        assert worker.serve(_echo_request(1)).status == protocol.STATUS_MEMORY
        reply = worker.serve(_echo_request(0))
        assert reply.status == protocol.STATUS_RAISED
        assert reply.type_name == "RuntimeError"

    def test_the_tool_runs_on_a_private_loop_not_asyncio_run(self, monkeypatch) -> None:
        # asyncio.run's shutdown starts a helper thread, which cannot start
        # once a memory bound is exhausted; the child never calls it.
        def refuse(*args: Any, **kwargs: Any) -> None:
            raise AssertionError("asyncio.run was called")

        monkeypatch.setattr(asyncio, "run", refuse)
        value = run_tool(
            "fairlib.modules.security.sandbox_selftest:SelftestTool",
            {},
            {"input": "echo:loop"},
            "t",
            "c",
        )
        assert value == {"result": "loop"}


def _echo_request(memory_bytes: int) -> protocol.WorkerRequest:
    """A worker's request as parsed, under this memory bound."""
    parsed = protocol.parse_request(named_request("echo", memory_bytes=memory_bytes))
    assert type(parsed) is protocol.WorkerRequest, parsed
    return parsed


class _ForgedPath(_Echo):
    """Its class path names a sibling class in this module; it is not that class."""

    name = "forged_tool"
    __qualname__ = "_Echo"


class _NanConstruction(_Echo):
    name = "nan_construction"

    def bounded_construction(self) -> dict[str, Any]:
        return {"ratio": float("nan")}


class _TupleConstruction(_Echo):
    name = "tuple_construction"

    def bounded_construction(self) -> dict[str, Any]:
        return {"roots": ("/a", "/b")}


class _ExtraKeyConstruction(_Echo):
    name = "extra_key"

    def bounded_construction(self) -> dict[str, Any]:
        return {"surprise": 1}


class _RaisingMeta(ABCMeta):
    def __getattribute__(cls, name: str) -> Any:
        if name == "__qualname__":
            raise ValueError("no name for you")
        return super().__getattribute__(name)


class TestTheRequestRefusals:
    def test_a_path_that_names_another_class_is_refused(self) -> None:
        with pytest.raises(ConfigurationError, match="does not name its class"):
            bounded_tool_request(
                _ForgedPath(), StringInput(input="x"), call_context(_ForgedPath())
            )

    @pytest.mark.parametrize("tool", [_NanConstruction(), _TupleConstruction()])
    def test_a_construction_value_the_json_predicate_refuses_is_refused(
        self, tool: AbstractTool
    ) -> None:
        with pytest.raises(ConfigurationError, match="mapping of str to JSON"):
            bounded_tool_request(tool, StringInput(input="x"), call_context(tool))

    def test_a_construction_key_the_constructor_does_not_take_is_refused(self) -> None:
        with pytest.raises(ConfigurationError, match="does not take"):
            bounded_tool_request(
                _ExtraKeyConstruction(),
                StringInput(input="x"),
                call_context(_ExtraKeyConstruction()),
            )

    def test_a_class_attribute_that_raises_is_a_typed_refusal(self) -> None:
        class Odd(_Echo, metaclass=_RaisingMeta):
            name = "odd_tool"

        with pytest.raises(ConfigurationError, match="reading its class path raised"):
            bounded_tool_request(Odd(), StringInput(input="x"), call_context(Odd()))

    def test_the_conformance_and_dispatch_predicates_are_one(self) -> None:
        from fairlib.conformance import ToolCase, check_conformance
        from fairlib.core import bounded_io
        from fairlib.core.sandbox import is_json_value

        assert bounded_io.is_json_value is is_json_value
        report = asyncio.run(
            asyncio.wait_for(
                check_conformance(
                    ToolCase(
                        make=_NanConstruction,
                        example_input=StringInput(input="x"),
                        expected_fragment="x",
                    )
                ),
                120,
            )
        )
        finding = next(f for f in report.findings if f.check == "isolation_declaration")
        assert finding.status.value == "failed"


class TestTheToolNameOnTheRun:
    def test_the_event_and_the_texts_name_the_tool(self, work_root) -> None:
        from fairlib.core.event_bus import AgentEventBus
        from fairlib.core.events import BoundedRunEvent

        bus = AgentEventBus()
        seen: list[BoundedRunEvent] = []
        bus.subscribe(BoundedRunEvent, seen.append)
        manager = SecurityManager(LocalWorkspace(), events=bus)
        with pytest.raises(ResourceBoundExceededError) as info:
            asyncio.run(
                manager.arun_tool_bounded(
                    SelftestTool(),
                    StringInput(input="sleep:30"),
                    _bounded(ComputeBounds(wall_seconds=1)),
                    call_context(SelftestTool()),
                )
            )
        assert "tool 'sandbox_selftest_tool'" in str(info.value)
        assert "bounded_tool:run_tool" not in str(info.value)
        assert [e.tool_name for e in seen] == ["sandbox_selftest_tool"]
        assert seen[0].entry_point == BOUNDED_TOOL_ENTRY_POINT

    def test_a_run_that_is_not_a_tool_is_named_by_its_entry_point(
        self, work_root
    ) -> None:
        manager = SecurityManager(LocalWorkspace())
        with pytest.raises(ResourceBoundExceededError) as info:
            asyncio.run(
                manager.arun_bounded(
                    "fairlib.modules.security.sandbox_selftest:sleep",
                    {"seconds": 30},
                    bounds=ComputeBounds(wall_seconds=1),
                )
            )
        assert "sandbox_selftest:sleep" in str(info.value)

    @pytest.mark.parametrize("bad", [7, b"x", ["t"]])
    def test_a_tool_name_that_is_not_text_is_refused(self, bad: object) -> None:
        with pytest.raises(ConfigurationError, match="tool_name"):
            asyncio.run(
                SecurityManager(LocalWorkspace()).arun_bounded(
                    BOUNDED_TOOL_ENTRY_POINT,
                    {},
                    bounds=_WALL,
                    tool_name=bad,  # pyright: ignore[reportArgumentType]
                )
            )


class TestSelftestToolArguments:
    @pytest.mark.parametrize("text", ["spin:abc", "sleep:", "spin:1.5.2"])
    def test_a_seconds_argument_that_is_not_a_number_is_a_typed_refusal(
        self, text: str
    ) -> None:
        from fairlib.core.errors import ToolInputValidationError

        with pytest.raises(ToolInputValidationError, match="needs a number of seconds"):
            asyncio.run(
                SelftestTool().acall(
                    StringInput(input=text), call_context(SelftestTool())
                )
            )

    def test_a_tool_without_an_output_schema_is_refused_before_any_child(
        self,
    ) -> None:
        class _NoSchema(_Echo):
            output_schema = None

        tool = _NoSchema()
        with pytest.raises(ConfigurationError, match="output_schema must be a ToolOut"):
            bounded_tool_request(tool, StringInput(input="x"), call_context(tool))


class _AnyKeywords(_Echo):
    name = "any_keywords"

    def __init__(self, **options: Any) -> None:
        self.options = options

    def bounded_construction(self) -> dict[str, Any]:
        return {"anything": 1, "else": "two"}


class TestRequestEdges:
    def test_a_constructor_taking_any_keyword_accepts_every_construction_key(
        self,
    ) -> None:
        request = bounded_tool_request(
            _AnyKeywords(), StringInput(input="x"), call_context(_AnyKeywords())
        )
        assert request["construction"] == {"anything": 1, "else": "two"}

    def test_a_class_without_a_str_path_is_refused(self) -> None:
        cls = type("Pathless", (_Echo,), {"name": "pathless"})
        cls.__module__ = 7  # pyright: ignore[reportAttributeAccessIssue]
        with pytest.raises(ConfigurationError, match="no importable class path"):
            bounded_tool_request(cls(), StringInput(input="x"), call_context(cls()))


class TestTheDispatchReachesTheRun:
    @pytest.mark.parametrize("level", list(IsolationLevel))
    def test_the_bounds_and_the_required_level_travel_together(self, level) -> None:
        manager = _RecordingManager(_result(isolation=level))
        dispatch = BoundedDispatch(bounds=ComputeBounds(cpu_seconds=2), required=level)
        asyncio.run(
            manager.arun_tool_bounded(
                _Echo(), StringInput(input="x"), dispatch, call_context(_Echo())
            )
        )
        assert manager.required == [level]
        assert manager.requests[0][2] == ComputeBounds(cpu_seconds=2)

    @pytest.mark.parametrize("bad", [ComputeBounds(wall_seconds=1), None, "bounded"])
    def test_an_answer_that_is_not_a_dispatch_is_refused_before_any_run(
        self, bad: object
    ) -> None:
        manager = _RecordingManager(_result())
        with pytest.raises(ConfigurationError, match="BoundedDispatch"):
            asyncio.run(
                manager.arun_tool_bounded(
                    _Echo(),
                    StringInput(input="x"),
                    bad,  # pyright: ignore[reportArgumentType]
                    call_context(_Echo()),
                )
            )
        assert manager.requests == []


_SELFTEST = "fairlib.modules.security.sandbox_selftest:SelftestTool"


def _bag(**grants: Any) -> CapabilityBag:
    return CapabilityBag.from_grants(**grants)


class _BagManager(_RecordingManager):
    """A recording manager that holds a capability bag, as a manager with grants does."""

    def __init__(self, bag: CapabilityBag, result: Optional[BoundedResult] = None):
        super().__init__(result)
        self.bag = bag

    def get_capability_bag(self) -> CapabilityBag:
        return self.bag


class TestTheBagInTheRequest:
    def test_the_request_carries_the_bag_as_four_sorted_lists(self, tmp_path) -> None:
        bag = _bag(
            tools=["b_tool", "a_tool"],
            path_prefixes=[str(tmp_path / "z"), str(tmp_path / "a")],
            hosts=["example.org:443"],
            models=["m"],
        )
        request = bounded_tool_request(
            _Echo(), StringInput(input="x"), call_context(_Echo()), capability_bag=bag
        )
        assert request["capability_bag"] == {
            "tools": ["a_tool", "b_tool"],
            "path_prefixes": [str(tmp_path / "a"), str(tmp_path / "z")],
            "hosts": ["example.org:443"],
            "models": ["m"],
        }

    def test_without_a_bag_the_request_carries_none(self) -> None:
        request = bounded_tool_request(
            _Echo(), StringInput(input="x"), call_context(_Echo())
        )
        assert "capability_bag" not in request

    def test_the_manager_sends_the_bag_it_holds(self, tmp_path) -> None:
        bag = _bag(tools=["echo_tool"], path_prefixes=[str(tmp_path)])
        manager = _BagManager(bag, _result())
        asyncio.run(
            manager.arun_tool_bounded(
                _Echo(), StringInput(input="x"), _bounded(), call_context(_Echo())
            )
        )
        (_, arguments, _) = manager.requests[0]
        assert arguments["capability_bag"]["path_prefixes"] == [str(tmp_path)]


class _Unreadable:
    """Stands in for the settings singleton; any read fails the test."""

    def __getattr__(self, name: str) -> Any:
        raise AssertionError(f"the child manager read settings.{name}")


class TestTheChildManager:
    def test_run_tool_binds_a_manager_built_from_the_carried_bag_alone(
        self, tmp_path, monkeypatch
    ) -> None:
        import json

        import fairlib.core.config as config_mod

        carried = {
            "tools": ["sandbox_selftest_tool"],
            "path_prefixes": [str(tmp_path)],
            "hosts": [],
            "models": [],
        }
        monkeypatch.setattr(config_mod, "settings", _Unreadable())
        value = run_tool(
            _SELFTEST, {}, {"input": "bag"}, "t", "c", capability_bag=carried
        )
        assert isinstance(value, dict)
        assert isinstance(value["result"], str)
        seen = json.loads(value["result"])
        assert seen["manager"] == "SecurityManager"
        assert seen["bag"] == carried
        assert seen["external_ceiling"] == 0

    def test_without_a_bag_nothing_is_bound(self) -> None:
        value = run_tool(_SELFTEST, {}, {"input": "manager"}, "t", "c")
        assert value == {"result": "manager bound: False"}

    @pytest.mark.parametrize(
        "carried",
        [
            ["/srv"],
            {"tools": [], "path_prefixes": [], "hosts": []},
            {"tools": [], "path_prefixes": "/srv", "hosts": [], "models": []},
            {"tools": [], "path_prefixes": ["relative"], "hosts": [], "models": []},
            {"tools": [], "path_prefixes": ["~/data"], "hosts": [], "models": []},
        ],
    )
    def test_a_carried_bag_the_child_cannot_rebuild_is_refused(
        self, carried: object
    ) -> None:
        with pytest.raises(ConfigurationError):
            run_tool(_SELFTEST, {}, {"input": "bag"}, "t", "c", capability_bag=carried)  # pyright: ignore[reportArgumentType]


class TestTheDenialOnTheWire:
    def _reader(self) -> ReplyReader:
        return ReplyReader(
            BOUNDED_TOOL_ENTRY_POINT, _WALL, IsolationLevel.BOUNDED, 1000, 1
        )

    def test_the_worker_adds_the_denial_only_when_it_has_one(self) -> None:
        denied = protocol.Reply(
            protocol.STATUS_RAISED,
            "t",
            type_name="CapabilityDeniedError",
            kind="capability_denied",
            denied=("path", "/srv/secret"),
        ).message()
        raised = denied["raised"]
        assert isinstance(raised, dict)
        assert raised["denied"] == {
            "grant_kind": "path",
            "resource": "/srv/secret",
        }
        plain = protocol.Reply(protocol.STATUS_RAISED, "t", type_name="E").message()
        raised = plain["raised"]
        assert isinstance(raised, dict)
        assert "denied" not in raised

    def test_describe_denial_reads_the_error_or_its_cause(self) -> None:
        from fairlib.core.errors import CapabilityDeniedError, GrantKind

        raw = CapabilityDeniedError("no", grant_kind=GrantKind.PATH, resource="/s")
        wrapped = ToolInvocationError(
            "no", tool_name="t", kind=ToolInvocationError.Kind.CAPABILITY_DENIED
        )
        wrapped.__cause__ = raw
        assert protocol.describe_denial(raw, 100) == ("path", "/s")
        assert protocol.describe_denial(wrapped, 100) == ("path", "/s")
        assert protocol.describe_denial(ValueError("x"), 100) is None
        other = ToolInvocationError("x", tool_name="t")
        other.__cause__ = raw
        assert protocol.describe_denial(other, 100) is None

        class _Liar(Exception):
            __class__ = CapabilityDeniedError  # pyright: ignore[reportAssignmentType, reportIncompatibleMethodOverride]

        assert protocol.describe_denial(_Liar("x"), 100) is None

    def test_a_raw_denial_reports_the_capability_denied_kind(self) -> None:
        from fairlib.core.errors import CapabilityDeniedError, GrantKind

        raw = CapabilityDeniedError("no", grant_kind=GrantKind.PATH, resource="/s")
        assert protocol.describe_tool_failure(raw) == "capability_denied"

    def test_the_reader_reads_a_denial(self) -> None:
        from fairlib.core.errors import GrantKind
        from fairlib.core.sandbox import DeniedGrant

        raised = self._reader().raised(
            {
                "raised": {
                    "type_name": "ToolInvocationError",
                    "text": "t",
                    "kind": "capability_denied",
                    "denied": {"grant_kind": "path", "resource": "/srv/secret"},
                }
            }
        )
        assert raised.denied == DeniedGrant(
            grant_kind=GrantKind.PATH, resource="/srv/secret"
        )

    @pytest.mark.parametrize(
        ("kind", "denied"),
        [
            ("validation", {"grant_kind": "path", "resource": "/s"}),
            ("capability_denied", {"grant_kind": "disk", "resource": "/s"}),
            ("capability_denied", {"grant_kind": "path", "resource": 3}),
            ("capability_denied", ["path", "/s"]),
        ],
    )
    def test_the_reader_refuses_a_malformed_denial(
        self, kind: str, denied: object
    ) -> None:
        with pytest.raises(SandboxWorkerError, match="denial"):
            self._reader().raised(
                {
                    "raised": {
                        "type_name": "E",
                        "text": "t",
                        "kind": kind,
                        "denied": denied,
                    }
                }
            )


def _denied_result(grant_kind: str, resource: str) -> BoundedResult:
    from fairlib.core.errors import GrantKind
    from fairlib.core.sandbox import DeniedGrant

    return _result(
        value=None,
        raised=RaisedInChild(
            "ToolInvocationError",
            "denied in the child",
            "capability_denied",
            denied=DeniedGrant(grant_kind=GrantKind(grant_kind), resource=resource),
        ),
    )


class TestTheDenialAtTheParent:
    def test_a_denial_the_parents_bag_confirms_is_a_capability_denial(
        self, tmp_path
    ) -> None:
        from fairlib.core.errors import CapabilityDeniedError

        bag = _bag(path_prefixes=[str(tmp_path / "public")])
        secret = str(tmp_path / "secret" / "key")
        with pytest.raises(CapabilityDeniedError) as info:
            bounded_tool_output(
                _Echo(), _denied_result("path", secret), capability_bag=bag
            )
        assert info.value.grant_kind == "path"
        assert info.value.resource == secret

    def test_a_denial_the_parents_bag_allows_is_a_plain_failure(self, tmp_path) -> None:
        bag = _bag(path_prefixes=[str(tmp_path)])
        with pytest.raises(ToolInvocationError) as info:
            bounded_tool_output(
                _Echo(),
                _denied_result("path", str(tmp_path / "granted")),
                capability_bag=bag,
            )
        assert info.value.kind is ToolInvocationError.Kind.UNKNOWN
        assert info.value.__cause__ is None

    def test_a_denial_without_a_parent_bag_is_a_plain_failure(self) -> None:
        with pytest.raises(ToolInvocationError) as info:
            bounded_tool_output(_Echo(), _denied_result("path", "/srv/secret"))
        assert info.value.kind is ToolInvocationError.Kind.UNKNOWN

    def test_the_denied_kind_without_a_denial_is_a_plain_failure(self) -> None:
        raised = RaisedInChild("ToolInvocationError", "t", "capability_denied")
        with pytest.raises(ToolInvocationError) as info:
            bounded_tool_output(
                _Echo(), _result(value=None, raised=raised), capability_bag=_bag()
            )
        assert info.value.kind is ToolInvocationError.Kind.UNKNOWN

    @pytest.mark.parametrize(
        "resource",
        [
            "evil.com:\u00b2",
            "evil.com:\u0663",
            "evil.com:",
            ":443",
            "evil.com:" + "1" * 4301,
            "evil.com:080808",
        ],
    )
    def test_a_host_denial_without_a_valid_port_is_a_plain_failure(
        self, resource: str
    ) -> None:
        bag = _bag(hosts=["example.org:443"])
        with pytest.raises(ToolInvocationError) as info:
            bounded_tool_output(
                _Echo(), _denied_result("host", resource), capability_bag=bag
            )
        assert info.value.kind is ToolInvocationError.Kind.UNKNOWN

    @pytest.mark.parametrize(
        ("grant_kind", "resource", "granted"),
        [
            ("host", "example.org:443", {"hosts": ["example.org:443"]}),
            ("tool", "read_file", {"tools": ["read_file"]}),
            ("model", "m", {"models": ["m"]}),
        ],
    )
    def test_every_axis_is_held_to_the_parents_bag(
        self, grant_kind: str, resource: str, granted: dict[str, list[str]]
    ) -> None:
        from fairlib.core.errors import CapabilityDeniedError

        with pytest.raises(CapabilityDeniedError) as info:
            bounded_tool_output(
                _Echo(), _denied_result(grant_kind, resource), capability_bag=_bag()
            )
        assert info.value.grant_kind == grant_kind
        with pytest.raises(ToolInvocationError) as plain:
            bounded_tool_output(
                _Echo(),
                _denied_result(grant_kind, resource),
                capability_bag=_bag(**granted),
            )
        assert plain.value.kind is ToolInvocationError.Kind.UNKNOWN


def _denials_and_runs() -> tuple[Any, list[Any], list[Any]]:
    from fairlib.core.event_bus import AgentEventBus
    from fairlib.core.events import BoundedRunEvent, CapabilityDeniedEvent

    bus = AgentEventBus()
    denials: list[CapabilityDeniedEvent] = []
    runs: list[BoundedRunEvent] = []
    bus.subscribe(CapabilityDeniedEvent, denials.append)
    bus.subscribe(BoundedRunEvent, runs.append)
    return bus, denials, runs


def _through_executor(
    tool: AbstractTool, manager: Any, tool_input: Any, bus: Any = None
) -> str:
    """Dispatch one call the way an agent does, with the executor on bus."""
    from fairlib.core.tool_executor import ToolExecutor
    from fairlib.core.tool_registry import ToolRegistry

    registry = ToolRegistry()
    registry.register_tool(tool)
    executor = ToolExecutor(registry, manager, events=bus)
    if isinstance(tool_input, str):
        # A StringInput tool's command is the input field of one JSON object.
        tool_input = {"input": tool_input}
    return asyncio.run(dispatch_one(executor, tool.name, tool_input))


@pytest.fixture
def granted_tree(tmp_path):
    """A root holding a granted public directory and an ungranted secret one."""
    root = tmp_path / "tree"
    (root / "public").mkdir(parents=True)
    (root / "secret").mkdir()
    (root / "public" / "notes.txt").write_text("public notes\n")
    (root / "secret" / "key.txt").write_text("secret key\n")
    return root.resolve()


@linux_only
class TestTheBagInTheBoundedChild:
    def test_a_rooted_tool_reads_what_the_bag_grants_and_is_denied_the_rest(
        self, work_root, granted_tree
    ) -> None:
        from fairlib.modules.action.tools.builtin_tools.read_file import ReadFileTool

        bus, denials, runs = _denials_and_runs()
        manager = SecurityManager(
            LocalWorkspace(),
            events=bus,
            capability_bag=_bag(
                tools=["read_file"], path_prefixes=[str(granted_tree / "public")]
            ),
            bounded_tools={"read_file": _WALL},
        )
        reader = ReadFileTool(root=granted_tree)
        text = _through_executor(reader, manager, {"path": "public/notes.txt"}, bus)
        assert "public notes" in text
        with pytest.raises(ToolInvocationError) as info:
            _through_executor(reader, manager, {"path": "secret/key.txt"}, bus)
        assert info.value.kind is ToolInvocationError.Kind.CAPABILITY_DENIED
        assert "secret key" not in str(info.value)
        assert [(d.grant_kind, d.resource) for d in denials] == [
            ("path", str(granted_tree / "secret" / "key.txt"))
        ]
        assert [r.required for r in runs] == [IsolationLevel.BOUNDED] * 2

    def test_a_denial_the_child_forges_for_a_granted_path_emits_no_audit(
        self, work_root, granted_tree
    ) -> None:
        bus, denials, runs = _denials_and_runs()
        manager = SecurityManager(
            LocalWorkspace(),
            events=bus,
            compute_bounds=_WALL,
            capability_bag=_bag(
                tools=["sandbox_selftest_tool"],
                path_prefixes=[str(granted_tree / "public")],
            ),
        )
        granted = str(granted_tree / "public" / "notes.txt")
        with pytest.raises(ToolInvocationError) as info:
            _through_executor(SelftestTool(), manager, f"deny:{granted}", bus)
        assert info.value.kind is ToolInvocationError.Kind.UNKNOWN
        assert denials == []
        ungranted = str(granted_tree / "secret" / "key.txt")
        with pytest.raises(ToolInvocationError) as real:
            _through_executor(SelftestTool(), manager, f"check_path:{ungranted}", bus)
        assert real.value.kind is ToolInvocationError.Kind.CAPABILITY_DENIED
        assert [(d.grant_kind, d.resource) for d in denials] == [("path", ungranted)]
        assert [r.outcome.value for r in runs] == ["raised", "raised"]

    def test_a_tilde_is_not_expanded_again_in_the_child(
        self, work_root, tmp_path, monkeypatch
    ) -> None:
        import json

        home = tmp_path / "home"
        (home / "data").mkdir(parents=True)
        monkeypatch.setenv("HOME", str(home))
        bag = _bag(tools=["sandbox_selftest_tool"], path_prefixes=["~/data"])
        manager = SecurityManager(LocalWorkspace(), capability_bag=bag)
        output = asyncio.run(
            manager.arun_tool_bounded(
                SelftestTool(),
                StringInput(input="bag"),
                _bounded(),
                call_context(SelftestTool()),
            )
        )
        seen = json.loads(output.render())
        assert seen["bag"]["path_prefixes"] == [str((home / "data").resolve())]
        assert seen["home"] != str(home)


@linux_only
@supported_host_only
class TestTheBagInTheIsolatedChild:
    def test_a_rooted_tool_declared_isolated_reads_its_grant_only(
        self, work_root, granted_tree
    ) -> None:
        from fairlib.modules.action.tools.builtin_tools.read_file import ReadFileTool

        bus, denials, runs = _denials_and_runs()
        manager = SecurityManager(
            LocalWorkspace(),
            events=bus,
            capability_bag=_bag(
                tools=["read_file"], path_prefixes=[str(granted_tree / "public")]
            ),
        )
        reader = ReadFileTool(root=granted_tree)
        reader.isolation = IsolationLevel.ISOLATED
        text = _through_executor(reader, manager, {"path": "public/notes.txt"}, bus)
        assert "public notes" in text
        with pytest.raises(ToolInvocationError) as info:
            _through_executor(reader, manager, {"path": "secret/key.txt"}, bus)
        assert info.value.kind is ToolInvocationError.Kind.CAPABILITY_DENIED
        assert [d.grant_kind for d in denials] == ["path"]
        assert [(r.required, r.achieved) for r in runs] == [
            (IsolationLevel.ISOLATED, IsolationLevel.ISOLATED)
        ] * 2

    def test_the_kernel_denies_what_the_bag_does_not_grant_without_the_manager(
        self, work_root, granted_tree
    ) -> None:
        manager = SecurityManager(
            LocalWorkspace(),
            capability_bag=_bag(
                tools=["sandbox_selftest_tool"],
                path_prefixes=[str(granted_tree / "public")],
            ),
        )
        tool = SelftestTool()
        tool.isolation = IsolationLevel.ISOLATED
        public = granted_tree / "public" / "notes.txt"
        secret = granted_tree / "secret" / "key.txt"
        assert _through_executor(tool, manager, f"read_raw:{public}") == "ok"
        assert _through_executor(tool, manager, f"read_raw:{secret}") == "EACCES"

    def test_a_mutating_tool_writes_inside_its_grant(
        self, work_root, granted_tree
    ) -> None:
        from fairlib.modules.action.tools.builtin_tools.write_file import WriteFileTool

        out = granted_tree / "out"
        out.mkdir()
        manager = SecurityManager(
            LocalWorkspace(),
            capability_bag=_bag(tools=["write_file"], path_prefixes=[str(out)]),
        )
        writer = WriteFileTool(root=granted_tree)
        writer.isolation = IsolationLevel.ISOLATED
        _through_executor(writer, manager, {"path": "out/made.txt", "content": "made"})
        assert (out / "made.txt").read_text() == "made"
        with pytest.raises(ToolInvocationError) as info:
            _through_executor(
                writer, manager, {"path": "public/made.txt", "content": "made"}
            )
        assert info.value.kind is ToolInvocationError.Kind.CAPABILITY_DENIED
        assert not (granted_tree / "public" / "made.txt").exists()

    def test_a_read_only_tool_gets_no_write_rule_on_its_grant(
        self, work_root, granted_tree
    ) -> None:
        manager = SecurityManager(
            LocalWorkspace(),
            capability_bag=_bag(
                tools=["sandbox_selftest_tool"],
                path_prefixes=[str(granted_tree / "public")],
            ),
        )
        tool = SelftestTool()
        tool.isolation = IsolationLevel.ISOLATED
        target = granted_tree / "public" / "notes.txt"
        assert _through_executor(tool, manager, f"write_raw:{target}") == "EACCES"
        assert target.read_text() == "public notes\n"


class TestTheLevelADispatchReached:
    def test_a_result_below_the_required_level_is_refused(self) -> None:
        manager = _RecordingManager(_result(isolation=IsolationLevel.BOUNDED))
        with pytest.raises(SandboxUnavailableError) as info:
            asyncio.run(
                manager.arun_tool_bounded(
                    _Echo(),
                    StringInput(input="x"),
                    BoundedDispatch(
                        bounds=ComputeBounds(), required=IsolationLevel.ISOLATED
                    ),
                    call_context(_Echo()),
                )
            )
        assert info.value.required is IsolationLevel.ISOLATED
        assert info.value.available == manager.available_levels()

    def test_a_result_at_the_required_level_is_the_output(self) -> None:
        manager = _RecordingManager(_result(isolation=IsolationLevel.ISOLATED))
        output = asyncio.run(
            manager.arun_tool_bounded(
                _Echo(),
                StringInput(input="x"),
                BoundedDispatch(
                    bounds=ComputeBounds(), required=IsolationLevel.ISOLATED
                ),
                call_context(_Echo()),
            )
        )
        assert output == TextResult(result="ok")


class TestTheDenialNamesTheLevel:
    @pytest.mark.parametrize("level", list(IsolationLevel))
    def test_the_denial_names_the_level_the_child_ran_at(self, tmp_path, level) -> None:
        from dataclasses import replace

        from fairlib.core.errors import CapabilityDeniedError

        result = replace(
            _denied_result("path", str(tmp_path / "secret")), isolation=level
        )
        with pytest.raises(CapabilityDeniedError) as info:
            bounded_tool_output(_Echo(), result, capability_bag=_bag())
        assert f"in its {level.value} child" in str(info.value)


@linux_only
class TestAGrantThatDoesNotExist:
    def test_it_is_refused_before_any_spawn_and_reported_as_refused(
        self, work_root, granted_tree, spawned
    ) -> None:
        from fairlib.modules.action.tools.builtin_tools.read_file import ReadFileTool
        from fairlib.modules.security import confinement
        from fairlib.modules.security.bounded_runner import BoundedRunner

        missing = granted_tree / "missing"
        bus, denials, runs = _denials_and_runs()
        manager = SecurityManager(
            RunnerWorkspace(
                BoundedRunner(
                    isolation_probe=lambda: confinement.assess_support(
                        "x86_64", 4, True
                    )
                )
            ),
            events=bus,
            capability_bag=_bag(
                tools=["read_file"], path_prefixes=[str(granted_tree), str(missing)]
            ),
        )
        reader = ReadFileTool(root=granted_tree)
        reader.isolation = IsolationLevel.ISOLATED
        with pytest.raises(ToolInvocationError) as info:
            _through_executor(reader, manager, {"path": "public/notes.txt"}, bus)
        cause = info.value.__cause__
        assert isinstance(cause, ConfigurationError)
        assert not isinstance(cause, SandboxUnavailableError)
        assert str(missing) in str(cause)
        assert spawned == []
        (run,) = runs
        assert run.outcome.value == "refused"
        assert run.required is IsolationLevel.ISOLATED
        assert run.achieved is None
        assert run.duration_seconds == 0.0


class _Programs(_Echo):
    name = "programs_tool"
    isolation = IsolationLevel.ISOLATED
    executables = ("cat", "sh")


class _RaisingPrograms(_Echo):
    name = "raising_programs_tool"

    @property
    def executables(self):  # pyright: ignore[reportIncompatibleVariableOverride]
        raise RuntimeError("no")


class TestTheExecutablesInTheRequest:
    def test_the_request_carries_the_declared_names_in_order(self) -> None:
        request = bounded_tool_request(
            _Programs(), StringInput(input="x"), call_context(_Programs())
        )
        assert request["executables"] == ["cat", "sh"]

    def test_a_tool_declaring_none_carries_no_field(self) -> None:
        request = bounded_tool_request(
            _Echo(), StringInput(input="x"), call_context(_Echo())
        )
        assert "executables" not in request

    def test_an_instance_declaration_is_the_one_carried(self) -> None:
        tool = _Echo()
        tool.executables = ("wc",)
        request = bounded_tool_request(tool, StringInput(input="x"), call_context(tool))
        assert request["executables"] == ["wc"]

    @pytest.mark.parametrize(
        "declared",
        [
            "cat",
            ("cat", ""),
            ("cat", 7),
            {"cat": 1},
            None,
            ["cat"],
            ("/bin/cat",),
            ("bin/cat",),
            (".",),
            ("..",),
            ("ca\0t",),
        ],
    )
    def test_a_declaration_of_the_wrong_shape_is_refused(self, declared) -> None:
        tool = _Echo()
        tool.executables = declared
        with pytest.raises(ConfigurationError, match="executables"):
            bounded_tool_request(tool, StringInput(input="x"), call_context(tool))

    def test_a_declaration_that_raises_is_refused_typed(self) -> None:
        with pytest.raises(ConfigurationError, match="executables"):
            bounded_tool_request(
                _RaisingPrograms(),
                StringInput(input="x"),
                call_context(_RaisingPrograms()),
            )


@linux_only
class TestAProgramThatDoesNotResolve:
    def test_it_is_refused_before_any_spawn_and_reported_as_refused(
        self, work_root, spawned
    ) -> None:
        from fairlib.modules.security import confinement
        from fairlib.modules.security.bounded_runner import BoundedRunner

        bus, _denials, runs = _denials_and_runs()
        manager = SecurityManager(
            RunnerWorkspace(
                BoundedRunner(
                    isolation_probe=lambda: confinement.assess_support(
                        "x86_64", 4, True
                    )
                )
            ),
            events=bus,
        )
        tool = SelftestTool()
        tool.isolation = IsolationLevel.ISOLATED
        tool.executables = ("fairlib-no-such-program",)
        with pytest.raises(ToolInvocationError) as info:
            _through_executor(tool, manager, {"input": "echo:x"}, bus)
        cause = info.value.__cause__
        assert isinstance(cause, ConfigurationError)
        assert not isinstance(cause, SandboxUnavailableError)
        assert "fairlib-no-such-program" in str(cause)
        assert spawned == []
        (run,) = runs
        assert run.outcome.value == "refused"
        assert run.achieved is None

    def test_a_bounded_dispatch_ignores_the_declaration(self, work_root) -> None:
        tool = SelftestTool()
        tool.executables = ("fairlib-no-such-program",)
        assert _run(tool, "echo:hello").render() == "hello"


@linux_only
class TestTheLevelTheToolRunsUnder:
    def test_a_bounded_run_reads_bounded_and_the_parent_reads_none(
        self, work_root
    ) -> None:
        from fairlib.core.security_context import current_isolation

        assert _run(SelftestTool(), "isolation").render() == "isolation: bounded"
        assert current_isolation() is None

    @supported_host_only
    def test_an_isolated_run_reads_isolated_and_the_parent_reads_none(
        self, work_root
    ) -> None:
        from fairlib.core.security_context import current_isolation

        tool = SelftestTool()
        tool.isolation = IsolationLevel.ISOLATED
        manager = SecurityManager(LocalWorkspace())
        assert _through_executor(tool, manager, "isolation") == "isolation: isolated"
        assert current_isolation() is None

    def test_the_tool_reads_none_in_process(self) -> None:
        output = asyncio.run(
            SelftestTool().acall(
                StringInput(input="isolation"), call_context(SelftestTool())
            )
        )
        assert output.render() == "isolation: None"


class _LoudList(list):
    """A list whose repr raises: a declaration of the wrong type is shown by name."""

    def __repr__(self) -> str:
        raise RuntimeError("repr of the declaration")


class _LoudName(str):
    """A str subclass whose repr raises, inside a tuple declaration."""

    def __repr__(self) -> str:
        raise RuntimeError("repr of a name")


class TestAWrongDeclarationIsNeverReprd:
    def test_a_list_subclass_with_a_raising_repr_is_refused_typed(self) -> None:
        tool = _Echo()
        tool.executables = _LoudList(["cat"])  # pyright: ignore[reportAttributeAccessIssue]
        with pytest.raises(ConfigurationError, match="_LoudList"):
            bounded_tool_request(tool, StringInput(input="x"), call_context(tool))

    def test_a_tuple_holding_a_str_subclass_is_refused_typed(self) -> None:
        tool = _Echo()
        tool.executables = (_LoudName("cat"),)
        with pytest.raises(ConfigurationError, match="executables"):
            bounded_tool_request(tool, StringInput(input="x"), call_context(tool))

    def test_a_plain_tuple_is_still_shown_by_its_repr(self) -> None:
        tool = _Echo()
        tool.executables = ("/bin/cat",)
        with pytest.raises(ConfigurationError, match=r"\('/bin/cat',\)"):
            bounded_tool_request(tool, StringInput(input="x"), call_context(tool))


# The input's wire form: what a tool dispatched to a bounded child receives.


def _shape_manager() -> SecurityManager:
    return SecurityManager(
        LocalWorkspace(), bounded_tools={"input_selftest_tool": _WALL}
    )


def _child_received(shape: str, tool_input: Any) -> dict:
    """What the child's validation handed _InputSelftestTool, dispatched as an agent dispatches."""
    import json

    from fairlib.modules.security.sandbox_selftest import _InputSelftestTool

    text = _through_executor(_InputSelftestTool(shape), _shape_manager(), tool_input)
    return json.loads(text)


def _nested(total: int) -> dict:
    """An input of exactly total containers: the input dict and the lists under it."""
    outer: list = []
    current = outer
    for _ in range(total - 2):
        inner: list = []
        current.append(inner)
        current = inner
    return {"f": outer}


@linux_only
class TestTheWireFormInTheBoundedChild:
    @pytest.mark.parametrize(
        ("shape", "tool_input", "fields"),
        [
            ("alias_required", {"P": "v"}, {"p": "v"}),
            ("alias_defaulted", {"P": "v"}, {"p": "v"}),
            ("validation_alias", {"q": "v"}, {"p": "v"}),
            ("alias_choice", {"file_path": "v"}, {"p": "v"}),
            ("json_text", {"j": "[1, 2]"}, {"j": [1, 2]}),
            ("excluded", {"b": 2}, {"b": 2}),
            (
                "lossy_serializer",
                {"d": "0.1000000000000000055511151231257827"},
                {"d": {"Decimal": "0.1000000000000000055511151231257827"}},
            ),
            ("text_enum", {"m": "fast"}, {"m": {"enum": "_Mode.FAST"}}),
            ("ipv4_network", {"n": "10.0.0.0/8"}, {"n": {"IPv4Network": "10.0.0.0/8"}}),
            ("ipv6_network", {"n": "::/64"}, {"n": {"IPv6Network": "::/64"}}),
        ],
    )
    def test_the_child_receives_the_callers_value(
        self, work_root, shape, tool_input, fields
    ) -> None:
        assert _child_received(shape, tool_input)["fields"] == fields

    def test_a_validator_runs_in_the_parent_and_again_in_the_child(
        self, work_root
    ) -> None:
        assert _child_received("not_idempotent", {"s": "a"})["fields"] == {"s": "a!!"}

    @pytest.mark.parametrize(
        ("tool_input", "field", "value"),
        [
            ({"token": "hunter2"}, "token", {"secret": "hunter2"}),
            (
                {"nested": {"token": "hunter2"}},
                "nested",
                {"token": {"secret": "hunter2"}},
            ),
            ({"held": {"k": "hunter2"}}, "held", {"k": {"secret": "hunter2"}}),
        ],
        ids=["top_level", "nested", "map_value"],
    )
    def test_a_secret_crosses_as_its_value(
        self, work_root, tool_input, field, value
    ) -> None:
        assert _child_received("secrets", tool_input)["fields"][field] == value

    def test_a_secret_in_an_any_field_reaches_the_child_as_plain_text(
        self, work_root
    ) -> None:
        from pydantic import SecretStr

        received = _child_received("anything", {"f": SecretStr("hunter2")})
        assert received["fields"]["f"] == "hunter2"

    def test_bytes_that_are_not_utf8_are_refused_by_the_scan(self, work_root) -> None:
        from fairlib.core.errors import ToolInputValidationError

        with pytest.raises(ToolInputValidationError) as info:
            _child_received("raw_bytes", {"data": b"\xff\xfe"})
        assert "security scan cannot read as JSON text" in str(info.value)
        assert info.value.tool_name == "input_selftest_tool"

    def test_bytes_that_are_not_utf8_are_refused_by_the_request_builder(
        self, work_root
    ) -> None:
        from fairlib.core.errors import ToolInputValidationError
        from fairlib.modules.security.sandbox_selftest import _InputSelftestTool

        tool = _InputSelftestTool("raw_bytes")
        model = tool.input_schema(data=b"\xff\xfe")
        with pytest.raises(ToolInputValidationError) as info:
            asyncio.run(
                _shape_manager().arun_tool_bounded(
                    tool, model, _bounded(), call_context(tool)
                )
            )
        assert "'data' holds bytes that are not UTF-8 text" in str(info.value)
        assert info.value.tool_name == "input_selftest_tool"

    @pytest.mark.parametrize("value", [float("nan"), float("inf")], ids=["nan", "inf"])
    def test_a_number_that_is_not_finite_is_refused_before_the_child(
        self, work_root, value
    ) -> None:
        from fairlib.core.errors import ToolInputValidationError

        with pytest.raises(ToolInputValidationError) as info:
            _child_received("number", {"x": value})
        assert "'x' holds a number that is not finite" in str(info.value)
        assert info.value.tool_name == "input_selftest_tool"

    def test_an_integer_of_the_digit_limit_is_carried_and_one_longer_is_refused(
        self, work_root
    ) -> None:
        import sys

        from fairlib.core.errors import ToolInputValidationError

        limit = sys.get_int_max_str_digits()
        carried = _child_received("integer", {"n": int("9" * limit)})
        assert carried["fields"]["n"] == {"digits": limit}
        with pytest.raises(ToolInputValidationError) as info:
            _child_received("integer", {"n": 10**limit})
        assert f"longer than {limit} digits" in str(info.value)
        assert info.value.tool_name == "input_selftest_tool"

    @pytest.mark.parametrize("total", [255, 256])
    def test_a_value_up_to_the_depth_bound_reaches_the_child(
        self, work_root, total
    ) -> None:
        received = _child_received("anything", _nested(total))
        assert received["fields"]["f"] == {"nested_lists": total - 1}

    def test_a_value_past_the_depth_bound_is_refused(self, work_root) -> None:
        from fairlib.core.errors import ToolInputValidationError

        with pytest.raises(ToolInputValidationError) as info:
            _child_received("anything", _nested(257))
        assert "nests deeper than 256 levels" in str(info.value)
        assert info.value.tool_name == "input_selftest_tool"

    def test_a_refusal_in_the_child_holds_no_secret_value(self, work_root) -> None:
        manager = SecurityManager(LocalWorkspace())
        result = asyncio.run(
            manager.arun_bounded(
                BOUNDED_TOOL_ENTRY_POINT,
                {
                    "tool": "fairlib.modules.security.sandbox_selftest:_InputSelftestTool",
                    "construction": {"shape": "checked_secret"},
                    "tool_input": {"token": "hunter2-not-open"},
                    "run_id": "t",
                    "call_id": "c",
                },
                bounds=_WALL,
            )
        )
        assert result.raised is not None
        assert result.raised.type_name == "ToolInputValidationError"
        assert "the token is refused" in result.raised.text
        assert "hunter2" not in result.raised.text


class _AnyKeyedInput(BaseModel):
    m: dict[Any, str] = {}


class _AnyKeyed(_Echo):
    input_schema = _AnyKeyedInput


class TestDistinctKeysJsonWritesAlike:
    @pytest.mark.parametrize(
        "pair",
        [
            {1: "int", "1": "text"},
            {None: "none", "null": "text"},
            {True: "b", "true": "t"},
        ],
        ids=["int-and-text", "none-and-null", "bool-and-true"],
    )
    def test_two_keys_that_write_one_text_are_refused_naming_the_field(
        self, pair
    ) -> None:
        from fairlib.core.errors import ToolInputValidationError

        model = _AnyKeyedInput.model_validate({"m": pair})
        assert len(model.m) == 2
        with pytest.raises(ToolInputValidationError) as info:
            bounded_tool_request(_AnyKeyed(), model, call_context(_AnyKeyed()))
        assert info.value.tool_name == _AnyKeyed.name
        assert "'m." in str(info.value)
        assert "two keys of one map" in str(info.value)

    def test_distinct_texts_cross_in_the_order_they_were_given(self) -> None:
        model = _AnyKeyedInput.model_validate({"m": {1: "a", "2": "b", None: "c"}})
        request = bounded_tool_request(_AnyKeyed(), model, call_context(_AnyKeyed()))
        tool_input = request["tool_input"]
        assert isinstance(tool_input, dict)
        assert isinstance(tool_input["m"], dict)
        assert list(tool_input["m"]) == ["1", "2", "null"]


class TestTheChildRendersExceptionsByTheirRealType:
    """The stdlib-only child keeps its own exact-type renderers."""

    def test_describe_exception_bounds_a_huge_message(self) -> None:
        name, text = protocol.describe_exception(ValueError("x" * 10_000), 100)
        assert name == "ValueError"
        assert len(text) == 100

    def test_describe_exception_reads_a_raising_message_as_a_fixed_word(self) -> None:
        class _Raising(Exception):
            def __str__(self) -> str:
                raise RuntimeError("no message")

        assert protocol.describe_exception(_Raising(), 100) == (
            "_Raising",
            "<unrenderable _Raising>",
        )

    def test_describe_exception_reads_a_hostile_type_name_as_a_fixed_word(
        self,
    ) -> None:
        class _Meta(type):
            @property
            def __name__(cls) -> str:  # pyright: ignore[reportIncompatibleVariableOverride]
                raise RuntimeError("no name")

        class _Hostile(Exception, metaclass=_Meta):
            pass

        name, text = protocol.describe_exception(_Hostile("boom"), 100)
        assert name == "exception"
        assert text == "boom"

    def test_describe_exception_flattens_a_str_subclass(self) -> None:
        class _Loud(str):
            def __str__(self) -> str:
                return "changed"

        class _Error(Exception):
            def __str__(self) -> str:
                return _Loud("plain")

        _, text = protocol.describe_exception(_Error(), 100)
        assert type(text) is str
        assert text == "plain"

    def test_a_memory_error_subclass_is_not_the_memory_status(
        self, monkeypatch
    ) -> None:
        class _PosingMemory(MemoryError):
            pass

        worker = protocol.Worker()

        def failing(*args: Any, **kwargs: Any) -> object:
            raise _PosingMemory("posing")

        monkeypatch.setattr(protocol, "resolve_entry_point", lambda *a: failing)
        monkeypatch.setattr(worker, "limit_cpu", lambda seconds: None)
        reply = worker.serve(_echo_request(1))
        assert reply.status == protocol.STATUS_RAISED
        assert reply.type_name == "_PosingMemory"

    def test_sandbox_worker_imports_the_standard_library_only(self) -> None:
        # Importing the module (what the child does before it confines
        # itself) loads the standard library alone; fairlib is imported only
        # inside the functions that run after confinement.
        import ast
        import sys

        tree = ast.parse(inspect.getsource(protocol))
        imported = set()
        for node in tree.body:
            if isinstance(node, ast.Import):
                imported |= {alias.name.split(".")[0] for alias in node.names}
            elif isinstance(node, ast.ImportFrom):
                assert node.level == 0, "the child imports nothing relative"
                imported.add((node.module or "").split(".")[0])
        assert imported
        assert imported <= set(sys.stdlib_module_names) | {"__future__"}

    def test_the_launcher_imports_the_standard_library_only(self) -> None:
        # The launcher runs unconfined, so nothing it imports at any depth may
        # be fairlib's or a third party's. It reaches the worker and the
        # confinement module by their paths.
        import ast
        import sys

        tree = ast.parse(inspect.getsource(launcher))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                assert node.level == 0, "the launcher imports nothing relative"
        imported = {root for _, root in _imported_roots(tree)}
        assert imported
        assert imported <= set(sys.stdlib_module_names) | {"__future__"}

    def test_the_launcher_imports_nothing_by_a_name_it_works_out(self) -> None:
        import ast

        tree = ast.parse(inspect.getsource(launcher))
        spelled = [
            node.func.id
            if isinstance(node.func, ast.Name)
            else node.func.attr
            if isinstance(node.func, ast.Attribute)
            else ""
            for node in ast.walk(tree)
            if isinstance(node, ast.Call)
        ]
        assert [name for name in spelled if name in IMPORT_FUNCTIONS] == []

    def test_the_launcher_loads_only_the_worker_and_the_confinement_module(
        self,
    ) -> None:
        # Each load by path is code running before the child is confined.
        import ast

        tree = ast.parse(inspect.getsource(launcher))
        loads = [
            ast.unparse(node.args[1])
            for node in ast.walk(tree)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "_load_by_path"
        ]
        assert sorted(loads) == ["_CONFINEMENT_PATH", "_WORKER_PATH"]
        assert sorted(name for _, name in _file_loads(tree)) == [
            ".exec_module",
            ".spec_from_file_location",
        ]


def test_a_bounded_run_inside_a_bounded_child_is_refused() -> None:
    """A bounded child does not start a bounded child, on any host."""
    import contextvars

    from fairlib.core.security_context import _bind_isolation

    manager = SecurityManager(LocalWorkspace())

    def in_child() -> None:
        _bind_isolation(IsolationLevel.BOUNDED)
        asyncio.run(
            manager.arun_bounded("fairlib.modules.security.sandbox_selftest:echo", {})
        )

    with pytest.raises(SandboxUnavailableError) as caught:
        contextvars.copy_context().run(in_child)
    assert "inside a bounded child" in str(caught.value)


def _declaring(paths: Any) -> SelftestTool:
    """The selftest tool, isolated, declaring paths as its path grants."""
    from fairlib.core.sandbox import PathGrants

    tool = SelftestTool()
    tool.isolation = IsolationLevel.ISOLATED
    tool.path_grants = paths if type(paths) is PathGrants else PathGrants(**paths)
    return tool


class TestThePathGrantsInTheRequest:
    def test_the_request_carries_the_declaration_and_none_when_empty(
        self, tmp_path
    ) -> None:
        from fairlib.modules.action.tools.builtin_tools.read_file import ReadFileTool
        from fairlib.modules.action.tools.builtin_tools.write_file import (
            WriteFileTool,
        )

        root = str(tmp_path.resolve())
        reader = bounded_tool_request(
            ReadFileTool(root), StringInput(input="x"), call_context(ReadFileTool(root))
        )
        assert reader["path_grants"] == {"read": [root], "write": []}
        writer = bounded_tool_request(
            WriteFileTool(root),
            StringInput(input="x"),
            call_context(WriteFileTool(root)),
        )
        assert writer["path_grants"] == {"read": [], "write": [root]}
        assert "path_grants" not in bounded_tool_request(
            _Echo(), StringInput(input="x"), call_context(_Echo())
        )


class TestTheRuleSetOfADeclaration:
    """The rules a declared tool's child gets: the declaration, cut to the bag by the driver."""

    @staticmethod
    def _rules(tmp_path, declared: dict, prefixes: Optional[list] = None) -> dict:
        from fairlib.core.capability_bag import bag_to_wire
        from fairlib.modules.security import bounded_runner

        arguments: dict[str, Any] = {"tool": "x.y:Z"}
        if prefixes is not None:
            arguments["capability_bag"] = bag_to_wire(_bag(path_prefixes=prefixes))
        paths = ManagedWorkspace(
            None, None, required=IsolationLevel.ISOLATED, tool_name="the tool"
        )._named_grants(
            "the tool",
            arguments,
            (tuple(declared.get("read", ())), tuple(declared.get("write", ()))),
            ("fairlib.modules.security.sandbox_selftest",),
            True,
        )
        return bounded_runner._rules_of(paths.read, paths.write, "the tool")

    @linux_only
    def test_an_isolated_dispatch_rebuilds_the_carried_bag_once(
        self, tmp_path, monkeypatch
    ) -> None:
        from fairlib.core import managed_workspace
        from fairlib.core.capability_bag import bag_to_wire

        ws = tmp_path / "ws"
        ws.mkdir()
        rebuilt: list = []
        real = managed_workspace.bag_from_wire

        def counting(wire: Any) -> CapabilityBag:
            rebuilt.append(wire)
            return real(wire)

        monkeypatch.setattr(managed_workspace, "bag_from_wire", counting)
        arguments = {
            "tool": "fairlib.modules.security.sandbox_selftest:SelftestTool",
            "capability_bag": bag_to_wire(_bag(path_prefixes=[str(ws)])),
        }
        paths = ManagedWorkspace(
            None, None, required=IsolationLevel.ISOLATED, tool_name="the tool"
        )._named_grants(
            "the tool",
            arguments,
            ((str(ws),), ()),
            ("fairlib.modules.security.sandbox_selftest",),
            True,
        )
        assert paths.read == (os.path.realpath(ws),)
        assert len(rebuilt) == 1

    def test_a_declaration_is_attenuated_under_the_bag(self, tmp_path) -> None:
        inside = tmp_path / "ws" / "a"
        outside = tmp_path / "elsewhere"
        inside.mkdir(parents=True)
        outside.mkdir()
        ws = str(tmp_path / "ws")
        rules = self._rules(
            tmp_path, {"read": [str(inside), str(outside)]}, prefixes=[ws]
        )
        assert rules[protocol.FIELD_READ_DIRS] == (str(inside),)
        assert rules[protocol.FIELD_WRITE_DIRS] == ()
        nothing = self._rules(tmp_path, {"write": [str(outside)]}, prefixes=[ws])
        assert all(paths == () for paths in nothing.values())

    def test_a_declaration_wider_than_a_bag_prefix_is_cut_to_it(self, tmp_path) -> None:
        ws = tmp_path / "srv" / "ws"
        ws.mkdir(parents=True)
        rules = self._rules(
            tmp_path, {"write": [str(tmp_path / "srv")]}, prefixes=[str(ws)]
        )
        assert rules[protocol.FIELD_WRITE_DIRS] == (str(ws),)
        assert rules[protocol.FIELD_READ_DIRS] == ()


@linux_only
@supported_host_only
class TestTheDeclaredPathsInTheIsolatedChild:
    def test_an_isolated_rooted_tool_with_no_bag_reads_under_its_root(
        self, work_root, granted_tree
    ) -> None:
        from fairlib.modules.action.tools.builtin_tools.read_file import ReadFileTool

        reader = ReadFileTool(root=granted_tree)
        reader.isolation = IsolationLevel.ISOLATED
        manager = SecurityManager(LocalWorkspace())
        text = _through_executor(reader, manager, {"path": "public/notes.txt"})
        assert "public notes" in text
        text = _through_executor(reader, manager, {"path": "secret/key.txt"})
        assert "secret key" in text

    def test_an_isolated_tool_with_no_bag_reads_nothing_outside_its_declaration(
        self, work_root, granted_tree
    ) -> None:
        tool = _declaring({"read": (str(granted_tree / "public"),)})
        manager = SecurityManager(LocalWorkspace())
        public = granted_tree / "public" / "notes.txt"
        secret = granted_tree / "secret" / "key.txt"
        assert _through_executor(tool, manager, f"read_raw:{public}") == "ok"
        assert _through_executor(tool, manager, f"read_raw:{secret}") == "EACCES"
        assert _through_executor(tool, manager, f"write_raw:{public}") == "EACCES"

    def test_a_tool_writes_only_where_it_declared_under_a_wider_bag(
        self, work_root, granted_tree
    ) -> None:
        public = granted_tree / "public"
        secret = granted_tree / "secret"
        manager = SecurityManager(
            LocalWorkspace(),
            capability_bag=_bag(
                tools=["sandbox_selftest_tool"],
                path_prefixes=[str(public), str(secret)],
            ),
        )
        tool = _declaring({"write": (str(public),)})
        written = public / "notes.txt"
        assert _through_executor(tool, manager, f"write_raw:{written}") == "ok"
        assert _through_executor(tool, manager, f"write_raw:{secret}/key.txt") == (
            "EACCES"
        )
        assert _through_executor(tool, manager, f"read_raw:{secret}/key.txt") == (
            "EACCES"
        )


@linux_only
class TestADeclarationRefusedBeforeAnySpawn:
    def test_a_declared_path_an_isolated_child_is_never_granted(
        self, work_root, spawned
    ) -> None:
        import fairlib

        package = os.path.dirname(os.path.realpath(fairlib.__file__))
        tool = _declaring({"read": (package,)})
        with pytest.raises(ToolInvocationError) as info:
            _through_executor(tool, SecurityManager(LocalWorkspace()), "echo:x")
        cause = info.value.__cause__
        assert type(cause) is ConfigurationError
        assert "declares the path grant" in str(cause)
        assert spawned == []

    def test_a_declared_path_now_reached_through_a_link_is_refused(
        self, work_root, granted_tree, spawned
    ) -> None:
        declared = granted_tree / "public"
        tool = _declaring({"read": (str(declared),)})
        moved = granted_tree / "moved"
        declared.rename(moved)
        declared.symlink_to(granted_tree / "secret")
        with pytest.raises(ToolInvocationError) as info:
            _through_executor(tool, SecurityManager(LocalWorkspace()), "echo:x")
        cause = info.value.__cause__
        assert type(cause) is ConfigurationError
        assert "through a link" in str(cause)
        assert spawned == []


class TestTheBagCommandReadsTheCeiling:
    def test_it_reports_the_bound_managers_ceiling(self) -> None:
        from fairlib.core.security_context import security_manager_scope
        from fairlib.modules.security.sandbox_selftest import _bound_bag_view

        manager = SecurityManager(LocalWorkspace(), external_call_ceiling=3)
        with security_manager_scope(manager):
            view = _bound_bag_view()
        assert view["manager"] == "SecurityManager"
        assert view["external_ceiling"] == 3


class TestTheChildsManager:
    """What run_tool binds in a child holds the bag and stands on no backend."""

    def _manager(self) -> SecurityManager:
        from fairlib.modules.security.bounded_tool import _child_manager

        return _child_manager(CapabilityBag.from_grants(tools=["echo"]))

    def test_it_holds_the_bag_it_was_given(self) -> None:
        bag = self._manager().get_capability_bag()
        assert bag == CapabilityBag.from_grants(tools=["echo"])

    def test_it_reaches_no_level(self) -> None:
        assert self._manager().available_levels() == frozenset()

    def test_a_run_through_it_is_refused_typed_with_nothing_started(self) -> None:
        manager = self._manager()
        with pytest.raises(SandboxUnavailableError) as info:
            asyncio.run(
                asyncio.wait_for(
                    manager.arun_bounded(
                        "fairlib.modules.security.sandbox_selftest:echo",
                        {"value": 1},
                        required=IsolationLevel.ISOLATED,
                    ),
                    30,
                )
            )
        assert info.value.required is IsolationLevel.ISOLATED
        assert info.value.available == frozenset()

    def test_the_workspace_it_stands_on_refuses_exec_typed(self) -> None:
        from fairlib.core.sandbox import ExecConfinement
        from fairlib.modules.security.bounded_tool import _NoRunInAChild

        workspace = _NoRunInAChild()
        assert workspace.isolation.levels == frozenset()
        assert workspace.isolation.fairlib_inside is True
        with pytest.raises(SandboxUnavailableError, match="does not start another"):
            asyncio.run(
                asyncio.wait_for(
                    workspace.exec(
                        ["true"],
                        cwd=None,
                        stdin=None,
                        limits=ComputeBounds(),
                        required=IsolationLevel.BOUNDED,
                        confinement=ExecConfinement(),
                        label="a command",
                    ),
                    30,
                )
            )

    def test_building_it_in_a_clean_interpreter_probes_no_kernel(self) -> None:
        """The runner and the local workspace, which probe the kernel, are not even imported."""
        script = (
            "import sys\n"
            "from fairlib.core.capability_bag import CapabilityBag\n"
            "from fairlib.modules.security.bounded_tool import _child_manager\n"
            "_child_manager(CapabilityBag())\n"
            "held = [m for m in sys.modules if m.endswith(('.bounded_runner', '.local_workspace'))]\n"
            "print(held)\n"
        )
        done = subprocess.run(
            [sys.executable, "-c", script],
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        assert done.returncode == 0, done.stderr
        assert done.stdout.strip() == "[]"


# The child rebuilds the tool, so the instance it holds came through no registry.


class _ChildWrongInputSchema(_Echo):
    input_schema = 7


class _ChildWrongName(_Echo):
    name = 7


class _ChildLoudName(_Echo):
    name = _LoudName("child_loud_tool")


class _ChildRaisingInputSchema(_Echo):
    @property
    def input_schema(self):
        raise RuntimeError("the tool's own read failed")


class TestTheRebuiltToolIsHeldToItsDeclarations:
    @pytest.mark.parametrize(
        ("tool", "fragment"),
        [
            ("_ChildWrongInputSchema", "input_schema must be a BaseModel subclass"),
            ("_ChildWrongName", "name must be a non-empty str"),
            ("_ChildRaisingInputSchema", "input_schema must be a BaseModel subclass"),
        ],
    )
    def test_a_wrong_declaration_is_refused_typed(
        self, tool: str, fragment: str
    ) -> None:
        with pytest.raises(ConfigurationError, match=fragment):
            run_tool(f"{__name__}:{tool}", {}, {"input": "x"}, "t", "c")

    def test_a_name_that_is_a_str_subclass_is_named_by_its_text(self) -> None:
        with pytest.raises(ToolInputValidationError, match="child_loud_tool"):
            run_tool(f"{__name__}:_ChildLoudName", {}, {"wrong": "x"}, "t", "c")


class _ExecutablesRaisingAttributeError(_Echo):
    @property
    def executables(self):  # pyright: ignore[reportIncompatibleVariableOverride]
        raise AttributeError("the tool's own read failed")


def test_executables_whose_read_raises_attribute_error_are_refused() -> None:
    tool = _ExecutablesRaisingAttributeError()
    with pytest.raises(ConfigurationError, match="executables.*reading it raised"):
        bounded_tool_request(tool, StringInput(input="x"), call_context(tool))


class _PathGrantsRaising(_Echo):
    @property
    def path_grants(self):  # pyright: ignore[reportIncompatibleVariableOverride]
        raise RuntimeError("the tool's own read failed")


def test_path_grants_whose_read_raises_are_refused() -> None:
    tool = _PathGrantsRaising()
    with pytest.raises(ConfigurationError, match="path_grants.*reading it raised"):
        bounded_tool_request(tool, StringInput(input="x"), call_context(tool))


class _AsksInTheChild(_Echo):
    """A bounded tool that asks a person for input, which a child cannot do."""

    async def acall(
        self, tool_input: StringInput, context: ToolCallContext
    ) -> ToolOutput:
        raise InputRequired([InputRequest(prompt="SECRET-question")], state=None)


class TestAPauseInTheChild:
    def test_a_bounded_tool_that_asks_for_input_is_refused_typed(self) -> None:
        with pytest.raises(ToolInvocationError) as refused:
            run_tool(
                f"{_AsksInTheChild.__module__}:_AsksInTheChild",
                {},
                {"input": "x"},
                "t",
                "c",
            )
        error = refused.value
        assert type(error) is ToolInvocationError
        assert error.tool_name == "echo_tool"
        assert error.kind is ToolInvocationError.Kind.UNKNOWN
        assert error.retryable is False
        assert type(error.__cause__) is InputRequired
        assert "SECRET-question" not in str(error)
        assert protocol.describe_tool_failure(error) == "unknown"

    @pytest.mark.parametrize("kind", ["paused", "sandbox_failed"])
    def test_a_kind_only_the_parent_gives_reads_as_an_unknown_failure(
        self, kind: str
    ) -> None:
        raised = RaisedInChild(type_name="ToolInvocationError", text="t", kind=kind)
        with pytest.raises(ToolInvocationError) as info:
            bounded_tool_output(_Echo(), _result(value=None, raised=raised))
        assert info.value.kind is ToolInvocationError.Kind.UNKNOWN

    def test_a_forged_pause_on_the_managers_route_is_an_unknown_failure(
        self,
    ) -> None:
        raised = RaisedInChild(type_name="ToolInvocationError", text="t", kind="paused")
        manager = _RecordingManager(_result(value=None, raised=raised))
        dispatch = BoundedDispatch(bounds=_WALL, required=IsolationLevel.BOUNDED)
        with pytest.raises(ToolInvocationError) as info:
            asyncio.run(
                manager.arun_tool_bounded(
                    _Echo(), StringInput(input="x"), dispatch, call_context(_Echo())
                )
            )
        assert info.value.kind is ToolInvocationError.Kind.UNKNOWN
