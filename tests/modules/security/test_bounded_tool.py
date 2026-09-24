"""A tool runs inside the bounded child by declaration: the child entry point, the
manager-side helper that dispatches through it, and the kind a tool failure keeps on
the way back."""

import asyncio
import inspect
from typing import Any, Optional

import pytest
from pydantic import BaseModel

from fairlib.core.errors import (
    ConfigurationError,
    ResourceBoundExceededError,
    SandboxUnavailableError,
    SandboxWorkerError,
    ToolInvocationError,
)
from fairlib.core.interfaces.security import (
    AbstractSecurityManager,
    bounded_tool_output,
    bounded_tool_request,
)
from fairlib.core.interfaces.tools import (
    AbstractTool,
    SideEffect,
    StringInput,
    TextResult,
    ToolOutput,
)
from fairlib.core.sandbox import (
    BOUNDED_TOOL_ENTRY_POINT,
    Bound,
    BoundedDispatch,
    BoundedResult,
    ComputeBounds,
    IsolationLevel,
    RaisedInChild,
)
from fairlib.modules.security import sandbox_worker as protocol
from fairlib.modules.security.basic_security_manager import BasicSecurityManager
from fairlib.modules.security.bounded_io import ReplyReader
from fairlib.modules.security.bounded_tool import run_tool
from fairlib.modules.security.sandbox_selftest import SelftestTool

_WALL = ComputeBounds(wall_seconds=10)


def _bounded(bounds: ComputeBounds = _WALL) -> BoundedDispatch:
    return BoundedDispatch(bounds=bounds, required=IsolationLevel.BOUNDED)


def _run(tool: AbstractTool, text: str, bounds: ComputeBounds = _WALL) -> ToolOutput:
    manager = BasicSecurityManager()
    return asyncio.run(
        manager.arun_tool_bounded(tool, StringInput(input=text), _bounded(bounds))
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
        manager = BasicSecurityManager()
        result = manager.run_bounded(
            BOUNDED_TOOL_ENTRY_POINT,
            {
                "tool": "fairlib.modules.security.sandbox_selftest:SelftestTool",
                "construction": {},
                "tool_input": {"no_such_field": 1},
            },
            bounds=_WALL,
        )
        assert result.raised is not None
        assert result.raised.type_name == "ToolInputValidationError"
        assert result.raised.kind == "validation"

    def test_a_class_that_is_not_a_tool_is_refused_by_the_child(
        self, work_root
    ) -> None:
        manager = BasicSecurityManager()
        result = manager.run_bounded(
            BOUNDED_TOOL_ENTRY_POINT,
            {
                "tool": "fairlib.modules.security.sandbox_selftest:echo",
                "construction": {},
                "tool_input": {"input": "x"},
            },
            bounds=_WALL,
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
        manager = BasicSecurityManager(events=bus)
        asyncio.run(
            manager.arun_tool_bounded(
                SelftestTool(), StringInput(input="echo:e"), _bounded()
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
            run_tool(path, {}, {"input": "x"})

    def test_a_construction_that_is_not_a_mapping_is_refused(self) -> None:
        with pytest.raises(ConfigurationError, match="mapping"):
            run_tool(
                "fairlib.modules.security.sandbox_selftest:SelftestTool",
                ["prefix"],  # type: ignore[arg-type]
                {"input": "x"},
            )

    def test_it_returns_the_output_schema_as_json(self) -> None:
        value = run_tool(
            "fairlib.modules.security.sandbox_selftest:SelftestTool",
            {"prefix": "a-"},
            {"input": "echo:b"},
        )
        assert value == {"result": "a-b"}


class _RecordingManager(AbstractSecurityManager):
    """Records the bounded request and answers with a canned result."""

    def __init__(self, result: Optional[BoundedResult] = None) -> None:
        self.result = result
        self.requests: list[tuple[str, dict[str, Any], Optional[ComputeBounds]]] = []
        self.tool_names: list[Optional[str]] = []
        self.required: list[Optional[IsolationLevel]] = []

    def validate_input(self, text: str) -> bool:
        return True

    def sandbox_code_execution(self, code: str, language: str = "python") -> Any:
        raise NotImplementedError

    async def asandbox_code_execution(self, code: str, language: str = "python") -> Any:
        raise NotImplementedError

    async def arun_bounded(
        self, entry_point, arguments, *, bounds=None, required=None, tool_name=None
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
        stdout="",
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

    async def acall(self, tool_input: StringInput) -> ToolOutput:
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

    def bounded_construction(self):  # type: ignore[override]
        return ["root"]


class TestTheRequest:
    def test_it_names_the_class_and_carries_construction_and_input(self) -> None:
        request = bounded_tool_request(
            _RootedWithConstruction("/srv", depth=2), StringInput(input="x")
        )
        assert request == {
            "tool": f"{__name__}:_RootedWithConstruction",
            "construction": {"root": "/srv", "depth": 2},
            "tool_input": {"input": "x"},
        }

    def test_the_manager_sends_it_to_the_generic_entry_point(self) -> None:
        manager = _RecordingManager(_result())
        output = asyncio.run(
            manager.arun_tool_bounded(_Echo(), StringInput(input="x"), _bounded())
        )
        assert output == TextResult(result="ok")
        assert manager.requests == [
            (
                BOUNDED_TOOL_ENTRY_POINT,
                {
                    "tool": f"{__name__}:_Echo",
                    "construction": {},
                    "tool_input": {"input": "x"},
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
                manager.arun_tool_bounded(cls(), StringInput(input="x"), _bounded())
            )
        assert manager.requests == []
        del tool

    def test_a_nested_class_is_refused(self) -> None:
        class Nested(_Echo):
            pass

        with pytest.raises(ConfigurationError, match="inside another definition"):
            bounded_tool_request(Nested(), StringInput(input="x"))

    def test_an_unresolvable_module_is_refused(self) -> None:
        cls = type("Lost", (_Echo,), {"__module__": "no_such_package.no_such_module"})
        with pytest.raises(ConfigurationError, match="cannot be found"):
            bounded_tool_request(cls(), StringInput(input="x"))

    def test_a_required_constructor_parameter_without_construction_is_refused(
        self,
    ) -> None:
        with pytest.raises(ConfigurationError, match="'root'"):
            bounded_tool_request(_Rooted("/srv"), StringInput(input="x"))

    def test_a_construction_value_that_is_not_json_is_refused(self) -> None:
        with pytest.raises(ConfigurationError, match="mapping of str to JSON"):
            bounded_tool_request(_NotJsonConstruction(), StringInput(input="x"))

    def test_a_construction_that_is_not_a_mapping_is_refused(self) -> None:
        with pytest.raises(ConfigurationError, match="mapping of str to JSON"):
            bounded_tool_request(_NotAMappingConstruction(), StringInput(input="x"))

    def test_the_abstract_default_manager_refuses_typed(self) -> None:
        class _Bare(AbstractSecurityManager):
            def validate_input(self, text: str) -> bool:
                return True

            def sandbox_code_execution(
                self, code: str, language: str = "python"
            ) -> Any:
                raise NotImplementedError

            async def asandbox_code_execution(
                self, code: str, language: str = "python"
            ) -> Any:
                raise NotImplementedError

        with pytest.raises(SandboxUnavailableError):
            asyncio.run(
                _Bare().arun_tool_bounded(_Echo(), StringInput(input="x"), _bounded())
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

    def test_an_output_schema_that_is_not_a_tool_output_is_a_typed_failure(
        self,
    ) -> None:
        class _Plain(BaseModel):
            result: str

        class _Odd(_Echo):
            output_schema = _Plain  # type: ignore[assignment]

        with pytest.raises(ToolInvocationError, match="not a ToolOutput"):
            bounded_tool_output(_Odd(), _result())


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
            __class__ = ToolInvocationError  # type: ignore[assignment]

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
            RaisedInChild("E", "t", kind=3)  # type: ignore[arg-type]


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
        worker = protocol._Worker()

        def failing(*args: Any, **kwargs: Any) -> object:
            raise RuntimeError("can't start new thread")

        monkeypatch.setattr(protocol, "resolve_entry_point", lambda *a: failing)
        monkeypatch.setattr(worker, "_limit_cpu", lambda seconds: None)
        request = protocol.WorkerRequest(
            **{
                **_request_fields(),
                "memory_bytes": 1,
            }
        )
        assert worker._serve(request).status == protocol.STATUS_MEMORY
        unbounded = protocol.WorkerRequest(**{**_request_fields(), "memory_bytes": 0})
        reply = worker._serve(unbounded)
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
        )
        assert value == {"result": "loop"}


def _request_fields() -> dict[str, Any]:
    fields = inspect.signature(protocol.WorkerRequest).parameters
    values: dict[str, Any] = {}
    for name, parameter in fields.items():
        if parameter.default is not parameter.empty:
            values[name] = parameter.default
        elif name in ("module", "function", "entry_point"):
            values[name] = (
                "fairlib.modules.security.sandbox_selftest:echo"
                if name == "entry_point"
                else name
            )
        elif name == "arguments":
            values[name] = {}
        elif name.endswith("_seconds"):
            values[name] = 0.0
        else:
            values[name] = 0
    return values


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


class _RaisingMeta(type(_Echo)):
    def __getattribute__(cls, name: str) -> Any:
        if name == "__qualname__":
            raise ValueError("no name for you")
        return super().__getattribute__(name)


class TestTheRequestRefusals:
    def test_a_path_that_names_another_class_is_refused(self) -> None:
        with pytest.raises(ConfigurationError, match="does not name its class"):
            bounded_tool_request(_ForgedPath(), StringInput(input="x"))

    @pytest.mark.parametrize("tool", [_NanConstruction(), _TupleConstruction()])
    def test_a_construction_value_the_json_predicate_refuses_is_refused(
        self, tool: AbstractTool
    ) -> None:
        with pytest.raises(ConfigurationError, match="mapping of str to JSON"):
            bounded_tool_request(tool, StringInput(input="x"))

    def test_a_construction_key_the_constructor_does_not_take_is_refused(self) -> None:
        with pytest.raises(ConfigurationError, match="does not take"):
            bounded_tool_request(_ExtraKeyConstruction(), StringInput(input="x"))

    def test_a_class_attribute_that_raises_is_a_typed_refusal(self) -> None:
        cls = _RaisingMeta("Odd", (_Echo,), {"name": "odd_tool"})
        with pytest.raises(ConfigurationError, match="reading its class path raised"):
            bounded_tool_request(cls(), StringInput(input="x"))

    def test_the_conformance_and_dispatch_predicates_are_one(self) -> None:
        from fairlib.conformance import check_tool_conformance
        from fairlib.conformance.tools import ToolConformanceCase
        from fairlib.core.sandbox import is_json_value
        from fairlib.modules.security import bounded_io

        assert bounded_io.is_json_value is is_json_value
        report = check_tool_conformance(
            ToolConformanceCase(_NanConstruction(), StringInput(input="x"), "x")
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
        manager = BasicSecurityManager(events=bus)
        with pytest.raises(ResourceBoundExceededError) as info:
            asyncio.run(
                manager.arun_tool_bounded(
                    SelftestTool(),
                    StringInput(input="sleep:30"),
                    _bounded(ComputeBounds(wall_seconds=1)),
                )
            )
        assert "tool 'sandbox_selftest_tool'" in str(info.value)
        assert "bounded_tool:run_tool" not in str(info.value)
        assert [e.tool_name for e in seen] == ["sandbox_selftest_tool"]
        assert seen[0].entry_point == BOUNDED_TOOL_ENTRY_POINT

    def test_a_run_that_is_not_a_tool_is_named_by_its_entry_point(
        self, work_root
    ) -> None:
        manager = BasicSecurityManager()
        with pytest.raises(ResourceBoundExceededError) as info:
            manager.run_bounded(
                "fairlib.modules.security.sandbox_selftest:sleep",
                {"seconds": 30},
                bounds=ComputeBounds(wall_seconds=1),
            )
        assert "sandbox_selftest:sleep" in str(info.value)

    @pytest.mark.parametrize("bad", [7, b"x", ["t"]])
    def test_a_tool_name_that_is_not_text_is_refused(self, bad: object) -> None:
        with pytest.raises(ConfigurationError, match="tool_name"):
            BasicSecurityManager().run_bounded(
                BOUNDED_TOOL_ENTRY_POINT,
                {},
                bounds=_WALL,
                tool_name=bad,  # type: ignore[arg-type]
            )


class TestSelftestToolArguments:
    @pytest.mark.parametrize("text", ["spin:abc", "sleep:", "spin:1.5.2"])
    def test_a_seconds_argument_that_is_not_a_number_is_a_typed_refusal(
        self, text: str
    ) -> None:
        from fairlib.core.errors import ToolInputValidationError

        with pytest.raises(ToolInputValidationError, match="needs a number of seconds"):
            asyncio.run(SelftestTool().acall(StringInput(input=text)))

    def test_a_tool_without_an_output_schema_is_a_typed_refusal(self) -> None:
        class _NoSchema(_Echo):
            output_schema = None  # type: ignore[assignment]

        with pytest.raises(ConfigurationError, match="declares no output_schema"):
            bounded_tool_output(_NoSchema(), _result())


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
        request = bounded_tool_request(_AnyKeywords(), StringInput(input="x"))
        assert request["construction"] == {"anything": 1, "else": "two"}

    def test_a_class_without_a_str_path_is_refused(self) -> None:
        cls = type("Pathless", (_Echo,), {"name": "pathless"})
        cls.__module__ = 7  # type: ignore[assignment]
        with pytest.raises(ConfigurationError, match="no importable class path"):
            bounded_tool_request(cls(), StringInput(input="x"))

    def test_a_queued_run_cancelled_before_it_starts_names_the_tool(
        self, work_root
    ) -> None:
        import threading

        from fairlib.modules.security.bounded_runner import BoundedRunner

        cancel = threading.Event()
        cancel.set()
        with pytest.raises(SandboxWorkerError) as info:
            BoundedRunner().run(
                BOUNDED_TOOL_ENTRY_POINT, {}, _WALL, cancel=cancel, label="my_tool"
            )
        assert "tool 'my_tool'" in str(info.value)
        assert "bounded_tool:run_tool" not in str(info.value)


class TestTheDispatchReachesTheRun:
    @pytest.mark.parametrize("level", list(IsolationLevel))
    def test_the_bounds_and_the_required_level_travel_together(self, level) -> None:
        manager = _RecordingManager(_result())
        dispatch = BoundedDispatch(bounds=ComputeBounds(cpu_seconds=2), required=level)
        asyncio.run(
            manager.arun_tool_bounded(_Echo(), StringInput(input="x"), dispatch)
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
                manager.arun_tool_bounded(_Echo(), StringInput(input="x"), bad)  # type: ignore[arg-type]
            )
        assert manager.requests == []
