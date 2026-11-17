# tests/core/test_tool_call_context.py
"""ToolCallContext: what a tool's call is handed, on every route a dispatch takes."""

import asyncio
import json
from dataclasses import FrozenInstanceError, fields
from typing import Any, Coroutine, List, Optional, TypeVar

import pytest

import fairlib
from fairlib.conformance import ToolCase, check_conformance
from fairlib.core.authorization import Allow, AuthorizationRequest, Decision
from fairlib.core.bounded_request import bounded_tool_request
from fairlib.core.chat_model import ChatModel
from fairlib.core.errors import (
    ConfigurationError,
    SandboxUnavailableError,
    ToolInvocationError,
)
from fairlib.core.event_bus import AgentEventBus
from fairlib.core.events import AuthorizationEvent, BoundedRunEvent
from fairlib.core.interfaces.authorizer import Authorizer
from fairlib.core.interfaces.tools import AbstractTool
from fairlib.core.managed_workspace import ManagedWorkspace
from fairlib.core.message import Action
from fairlib.core.sandbox import ComputeBounds, IsolationLevel
from fairlib.core.security_manager import SecurityManager
from fairlib.core.tool_executor import ToolExecutor
from fairlib.core.tool_registry import ToolRegistry
from fairlib.core.types import (
    ModelDescription,
    SideEffect,
    StringInput,
    Taint,
    TextResult,
    ToolCallContext,
    ToolCallResult,
    ToolOutput,
    ToolRunContext,
)
from fairlib.modules.agent.simple_agent import SimpleAgent
from fairlib.modules.agent.worker_tool import WorkerAgentTool
from fairlib.modules.planning.react_planner import ReActPlanner
from fairlib.modules.security.bounded_tool import run_tool
from fairlib.modules.security.local_workspace import LocalWorkspace
from fairlib.modules.security.sandbox_selftest import (
    SelftestTool,
    _InputSelftestTool,
)
from tests.fake_adapter import FakeAdapter, fake_capabilities
from tests.modules.conftest import linux_only, supported_host_only
from tests.tool_context import call_context

_R = TypeVar("_R")

_WAIT_SECONDS = 5
_CHILD_WAIT_SECONDS = 60
_SELFTEST = "fairlib.modules.security.sandbox_selftest:SelftestTool"
_NO_WORKSPACE = (
    "No bounded run can start here: no workspace is bound to this call; a security "
    "manager supplies one, so bind SecurityManager(LocalWorkspace()) to the agent's "
    "executor."
)


def _run(coroutine: Coroutine[Any, Any, _R]) -> _R:
    """Run a coroutine under a bound, so a test that hangs fails instead."""
    return asyncio.run(asyncio.wait_for(coroutine, _CHILD_WAIT_SECONDS))


class _Holder(AbstractTool):
    """Keeps each context it is handed, so a test reads what a dispatch held."""

    name = "holder"
    description = "Keeps its context."
    input_schema = StringInput
    output_schema = TextResult
    side_effect = SideEffect.READ_ONLY

    def __init__(self) -> None:
        self.held: List[ToolCallContext] = []

    async def acall(
        self, tool_input: StringInput, context: ToolCallContext
    ) -> ToolOutput:
        self.held.append(context)
        return TextResult(result=tool_input.input)


class _Meeting(_Holder):
    """Holds each call until both are in flight, then answers with its own call id."""

    name = "meeting"

    def __init__(self) -> None:
        super().__init__()
        self.barrier = asyncio.Barrier(2)

    async def acall(
        self, tool_input: StringInput, context: ToolCallContext
    ) -> ToolOutput:
        self.held.append(context)
        await asyncio.wait_for(self.barrier.wait(), _WAIT_SECONDS)
        return TextResult(result=str(context.call_id))


class _Execs(AbstractTool):
    """Declares a level and calls exec, or reads isolation when its input says so."""

    name = "execs"
    description = "Calls its workspace."
    input_schema = StringInput
    output_schema = TextResult
    side_effect = SideEffect.READ_ONLY
    exec_isolation = IsolationLevel.BOUNDED

    async def acall(
        self, tool_input: StringInput, context: ToolCallContext
    ) -> ToolOutput:
        if tool_input.input == "isolation":
            return TextResult(result=str(context.workspace.isolation))
        return TextResult(result=str(await context.workspace.exec(["true"])))


class _ExecsWithNoLevel(_Execs):
    name = "execs_with_no_level"
    exec_isolation = None


def _executor(
    tool: AbstractTool, manager: Optional[SecurityManager] = None, **kwargs: Any
) -> ToolExecutor:
    registry = ToolRegistry()
    registry.register_tool(tool)
    return ToolExecutor(registry, manager, **kwargs)


async def _one(
    executor: ToolExecutor, action: Action, run_id: Optional[str] = None
) -> ToolCallResult:
    async with executor.run(run_id=run_id):
        results = await executor.aexecute_batch([action])
    return results[0]


def _in_a_child() -> SecurityManager:
    return SecurityManager(
        LocalWorkspace(), compute_bounds=ComputeBounds(wall_seconds=30)
    )


class TestTheValue:
    def test_it_holds_the_run_the_call_the_driver_the_manager_the_taint_and_a_pause(
        self,
    ) -> None:
        assert [field.name for field in fields(ToolCallContext)] == [
            "run_id",
            "call_id",
            "workspace",
            "security",
            "taint",
            "responses",
            "state",
        ]
        tool = _Holder()
        workspace = ManagedWorkspace(None, tool)
        answer = fairlib.InputResponse("r-1", allowed=True, answer="eu-west")
        context = ToolCallContext(
            "run", "call", workspace, None, Taint.CLEAN, (answer,), {"build": 7}
        )
        assert (
            context.run_id,
            context.call_id,
            context.workspace,
            context.security,
            context.taint,
            context.responses,
            context.state,
        ) == ("run", "call", workspace, None, Taint.CLEAN, (answer,), {"build": 7})

    @pytest.mark.parametrize(
        "field",
        ["run_id", "call_id", "workspace", "security", "taint", "responses", "state"],
    )
    def test_it_is_frozen(self, field: str) -> None:
        with pytest.raises(FrozenInstanceError):
            setattr(call_context(_Holder()), field, "other")

    @pytest.mark.parametrize(
        "field",
        ["run_id", "call_id", "workspace", "security", "taint", "responses", "state"],
    )
    def test_no_field_has_a_default(self, field: str) -> None:
        held = {item.name: item for item in fields(ToolCallContext)}
        with pytest.raises(TypeError):
            ToolCallContext(
                **{name: "x" for name in held if name != field}  # pyright: ignore[reportArgumentType]
            )

    def test_it_is_a_root_name(self) -> None:
        assert fairlib.ToolCallContext is ToolCallContext
        assert "ToolCallContext" in fairlib.__all__

    def test_a_tool_whose_acall_cannot_take_it_is_refused_at_registration(
        self,
    ) -> None:
        class _OldSignature(_Holder):
            async def acall(self, tool_input: StringInput) -> ToolOutput:  # pyright: ignore[reportIncompatibleMethodOverride]
                return TextResult(result=tool_input.input)

        with pytest.raises(ConfigurationError) as refused:
            _executor(_OldSignature())
        assert "_OldSignature acall(tool_input:" in str(refused.value)
        assert "cannot take (tool_input, context)" in str(refused.value)

    def test_building_a_driver_for_a_tool_with_no_level_is_free(self) -> None:
        workspace = ManagedWorkspace(None, _Holder())
        with pytest.raises(ConfigurationError, match="no exec_isolation"):
            _run(workspace.exec(["true"]))


class TestAnExecutorDispatch:
    def test_the_context_holds_the_run_and_the_actions_call_id(self) -> None:
        tool = _Holder()
        result = _run(
            _one(
                _executor(tool),
                Action("holder", {"input": "x"}, call_id="call-1"),
                run_id="run-1",
            )
        )
        assert result.succeeded
        context = tool.held[0]
        assert type(context) is ToolCallContext
        assert (context.run_id, context.call_id) == ("run-1", "call-1")
        assert type(context.workspace) is ManagedWorkspace

    def test_a_single_call_holds_an_id_minted_for_its_dispatch(self) -> None:
        tool = _Holder()

        async def dispatch() -> str:
            executor = _executor(tool)
            async with executor.run(run_id="run-2"):
                return await executor.aexecute("holder", {"input": "x"})

        assert _run(dispatch()) == "x"
        assert tool.held[0].run_id == "run-2"
        call_id = tool.held[0].call_id
        assert type(call_id) is str and len(call_id) == 32
        int(call_id, 16)

    def test_an_id_less_dispatch_holds_one_id_in_its_context_events_and_result(
        self,
    ) -> None:
        tool = _Holder()
        bus = AgentEventBus()
        events: List[AuthorizationEvent] = []
        bus.subscribe(AuthorizationEvent, events.append)
        requests: List[AuthorizationRequest] = []

        class _Records(Authorizer):
            name = "records"

            async def authorize(self, request: AuthorizationRequest) -> Decision:
                requests.append(request)
                return Allow()

        action = Action("holder", {"input": "x"})

        async def dispatch() -> ToolCallResult:
            executor = _executor(tool, events=bus)
            async with executor.run(authorizers=[_Records()]):
                return (await executor.aexecute_batch([action]))[0]

        result = _run(dispatch())
        assert result.succeeded, result.observation
        call_id = tool.held[0].call_id
        assert type(call_id) is str and call_id
        assert result.call_id == call_id
        assert [request.call_id for request in requests] == [call_id]
        assert [event.call_id for event in events] == [call_id]
        assert action.call_id is None

    def test_two_dispatches_of_one_id_less_action_hold_two_ids(self) -> None:
        tool = _Holder()
        action = Action("holder", {"input": "x"})

        async def dispatch() -> None:
            executor = _executor(tool)
            async with executor.run():
                await executor.aexecute_batch([action])
                await executor.aexecute_batch([action, action])
                await executor.aexecute("holder", {"input": "x"})

        _run(dispatch())
        ids = [context.call_id for context in tool.held]
        assert len(ids) == 4 and len(set(ids)) == 4
        assert all(type(call_id) is str for call_id in ids)
        assert action.call_id is None

    def test_an_action_with_an_id_keeps_it_in_its_result_and_events(self) -> None:
        tool = _Holder()
        bus = AgentEventBus()
        events: List[AuthorizationEvent] = []
        bus.subscribe(AuthorizationEvent, events.append)
        result = _run(
            _one(
                _executor(tool, events=bus),
                Action("holder", {"input": "x"}, call_id="call-3"),
            )
        )
        assert tool.held[0].call_id == result.call_id == "call-3"
        assert [event.call_id for event in events] == ["call-3"]

    def test_a_minted_run_id_is_the_one_on_run_start_read(self) -> None:
        started: List[ToolRunContext] = []

        class _Starts(_Holder):
            async def on_run_start(self, context: ToolRunContext) -> None:
                started.append(context)

        tool = _Starts()

        async def dispatch() -> str:
            executor = _executor(tool)
            async with executor.run() as run_id:
                await executor.aexecute("holder", {"input": "x"})
            return run_id

        run_id = _run(dispatch())
        assert tool.held[0].run_id == run_id == started[0].run_id

    def test_a_nested_run_gives_its_own_id(self) -> None:
        tool = _Holder()

        async def dispatch() -> None:
            executor = _executor(tool)
            async with executor.run(run_id="outer"):
                await executor.aexecute("holder", {"input": "a"})
                async with executor.run(run_id="inner"):
                    await executor.aexecute("holder", {"input": "b"})
                await executor.aexecute("holder", {"input": "c"})

        _run(dispatch())
        assert [context.run_id for context in tool.held] == ["outer", "inner", "outer"]

    def test_outside_a_run_nothing_is_built_and_the_dispatch_is_refused(self) -> None:
        tool = _Holder()
        with pytest.raises(ConfigurationError, match="outside a run"):
            _run(_executor(tool).aexecute("holder", {"input": "x"}))
        assert tool.held == []

    def test_two_parallel_calls_hold_two_drivers_and_share_nothing(self) -> None:
        async def dispatch() -> tuple[_Meeting, List[ToolCallResult]]:
            tool = _Meeting()
            executor = _executor(tool, parallel_read_only=True, max_parallel_tools=2)
            before = set(vars(tool))
            async with executor.run(run_id="both"):
                results = await executor.aexecute_batch(
                    [
                        Action("meeting", {"input": "a"}, call_id="first"),
                        Action("meeting", {"input": "b"}, call_id="second"),
                    ]
                )
            assert set(vars(tool)) == before
            return tool, results

        tool, results = _run(dispatch())
        assert [result.observation for result in results] == ["first", "second"]
        one, other = tool.held
        assert one is not other
        assert one.workspace is not other.workspace
        assert (one.run_id, other.run_id) == ("both", "both")
        assert {one.call_id, other.call_id} == {"first", "second"}

    def test_two_calls_of_one_tool_in_turn_hold_two_drivers(self) -> None:
        tool = _Holder()

        async def dispatch() -> None:
            executor = _executor(tool)
            async with executor.run():
                await executor.aexecute("holder", {"input": "a"})
                await executor.aexecute("holder", {"input": "b"})

        _run(dispatch())
        assert tool.held[0] is not tool.held[1]
        assert tool.held[0].workspace is not tool.held[1].workspace


class TestTheRefusals:
    """What a tool's author sees from context.workspace on each route."""

    def _cause(self, result: ToolCallResult) -> BaseException:
        assert result.succeeded is False
        assert type(result.error) is ToolInvocationError
        cause = result.error.__cause__
        assert cause is not None
        return cause

    @pytest.mark.parametrize("member", ["exec", "isolation"])
    def test_in_process_with_no_manager(self, member: str) -> None:
        result = _run(_one(_executor(_Execs()), Action("execs", {"input": member})))
        cause = self._cause(result)
        assert type(cause) is SandboxUnavailableError
        assert str(cause) == _NO_WORKSPACE
        assert "execs" in result.observation

    @supported_host_only
    @pytest.mark.parametrize(
        ("member", "shown"),
        [("exec", "exit_code=0"), ("isolation", "fairlib_inside=True")],
    )
    def test_on_a_dispatch_with_a_manager_the_call_holds_its_workspace(
        self, member: str, shown: str
    ) -> None:
        manager = SecurityManager(LocalWorkspace())
        result = _run(
            _one(_executor(_Execs(), manager), Action("execs", {"input": member}))
        )
        assert result.succeeded is True
        assert shown in result.observation

    def test_a_refused_exec_is_one_event_on_the_executors_bus(self) -> None:
        bus = AgentEventBus()
        seen: List[BoundedRunEvent] = []
        bus.subscribe(BoundedRunEvent, seen.append)
        _run(_one(_executor(_Execs(), events=bus), Action("execs", {"input": "exec"})))
        assert [event.outcome for event in seen] == [BoundedRunEvent.Outcome.REFUSED]
        assert seen[0].tool_name == "execs"

    def test_a_tool_with_no_level_is_told_to_declare_one(self) -> None:
        result = _run(
            _one(
                _executor(_ExecsWithNoLevel()),
                Action("execs_with_no_level", {"input": "exec"}),
            )
        )
        cause = self._cause(result)
        assert type(cause) is ConfigurationError
        assert "declares no exec_isolation" in str(cause)
        assert result.security_refusal is None

    def test_a_refusal_is_not_a_security_refusal_that_ends_the_run(self) -> None:
        result = _run(_one(_executor(_Execs()), Action("execs", {"input": "exec"})))
        assert result.security_refusal is None

    @linux_only
    def test_inside_a_bounded_child(self) -> None:
        tool = SelftestTool()
        result = _run(
            _one(
                _executor(tool, _in_a_child()),
                Action(tool.name, {"input": "workspace_isolation"}),
            )
        )
        assert result.succeeded is False
        assert type(result.error) is ToolInvocationError
        assert result.error.raw_output == "SandboxUnavailableError"
        assert "inside a bounded child" in str(result.error)
        assert "does not start another" in str(result.error)

    @linux_only
    def test_inside_a_bounded_child_a_tool_with_no_level_is_told_to_declare_one(
        self,
    ) -> None:
        tool = SelftestTool()
        result = _run(
            _one(_executor(tool, _in_a_child()), Action(tool.name, {"input": "exec"}))
        )
        assert result.succeeded is False
        assert result.error is not None
        assert result.error.raw_output == "ConfigurationError"
        assert "declares no exec_isolation" in str(result.error)


class TestTheBoundedRoute:
    @linux_only
    def test_a_body_in_a_real_child_reads_both_ids(self) -> None:
        tool = SelftestTool()
        result = _run(
            _one(
                _executor(tool, _in_a_child()),
                Action(tool.name, {"input": "context"}, call_id="call-7"),
                run_id="run-7",
            )
        )
        assert result.succeeded, result.observation
        assert json.loads(result.observation) == {
            "run_id": "run-7",
            "call_id": "call-7",
            "workspace": "ManagedWorkspace",
        }

    @linux_only
    def test_the_id_minted_for_an_id_less_action_crosses_to_the_child(self) -> None:
        tool = SelftestTool()
        bus = AgentEventBus()
        events: List[AuthorizationEvent] = []
        bus.subscribe(AuthorizationEvent, events.append)
        result = _run(
            _one(
                _executor(tool, _in_a_child(), events=bus),
                Action(tool.name, {"input": "context"}),
            )
        )
        assert result.succeeded, result.observation
        call_id = json.loads(result.observation)["call_id"]
        assert type(call_id) is str and call_id
        assert result.call_id == call_id
        assert [event.call_id for event in events] == [call_id]

    @linux_only
    @supported_host_only
    def test_a_body_in_an_isolated_child_reads_both_ids(self) -> None:
        tool = SelftestTool()
        tool.isolation = IsolationLevel.ISOLATED
        result = _run(
            _one(
                _executor(tool, SecurityManager(LocalWorkspace())),
                Action(tool.name, {"input": "context"}, call_id="call-8"),
                run_id="run-8",
            )
        )
        assert result.succeeded, result.observation
        answer = json.loads(result.observation)
        assert (answer["run_id"], answer["call_id"]) == ("run-8", "call-8")

    @linux_only
    def test_an_input_with_fields_named_as_the_frames_stays_the_tools(self) -> None:
        tool = _InputSelftestTool("frame_names")
        fields_sent = {
            "run_id": "field-run",
            "call_id": "field-call",
            "tool": "field-tool",
            "construction": "field-construction",
            "tool_input": "field-input",
            "capability_bag": "field-bag",
        }
        result = _run(
            _one(
                _executor(tool, _in_a_child()),
                Action(tool.name, fields_sent, call_id="the-call"),
                run_id="the-run",
            )
        )
        assert result.succeeded, result.observation
        answer = json.loads(result.observation)
        assert answer["fields"] == fields_sent
        assert (answer["run_id"], answer["call_id"]) == ("the-run", "the-call")

    def test_the_request_holds_both_ids_beside_the_input(self) -> None:
        tool = _InputSelftestTool("frame_names")
        model = tool.input_schema(
            run_id="field-run",
            call_id="field-call",
            tool="field-tool",
            construction="field-construction",
            tool_input="field-input",
            capability_bag="field-bag",
        )
        request = bounded_tool_request(tool, model, call_context(tool, "r", "c"))
        assert (request["run_id"], request["call_id"]) == ("r", "c")
        assert request["tool_input"]["run_id"] == "field-run"  # pyright: ignore[reportArgumentType, reportCallIssue, reportIndexIssue, reportOptionalSubscript]
        assert request["tool_input"]["call_id"] == "field-call"  # pyright: ignore[reportArgumentType, reportCallIssue, reportIndexIssue, reportOptionalSubscript]

    @pytest.mark.parametrize(
        ("run_id", "call_id"),
        [(7, "c"), (None, "c"), ("r", None), ("r", 7), ("r", ["c"])],
    )
    def test_the_parent_refuses_ids_that_are_not_text_before_any_child(
        self, run_id: object, call_id: object
    ) -> None:
        tool = SelftestTool()
        context = ToolCallContext(
            run_id,  # pyright: ignore[reportArgumentType]
            call_id,  # pyright: ignore[reportArgumentType]
            ManagedWorkspace(None, tool),
            None,
            Taint.UNKNOWN,
            (),
            None,
        )
        with pytest.raises(ConfigurationError, match="run id|call id"):
            bounded_tool_request(tool, StringInput(input="x"), context)

    @pytest.mark.parametrize(
        ("run_id", "call_id"),
        [(7, "c"), (None, "c"), ("r", None), ("r", 7), ("r", ["c"])],
    )
    def test_the_child_refuses_ids_that_are_not_text(
        self, run_id: Any, call_id: Any
    ) -> None:
        with pytest.raises(ConfigurationError, match="run id|call id"):
            run_tool(_SELFTEST, {}, {"input": "context"}, run_id, call_id)

    def test_run_tool_hands_the_body_the_ids_and_a_driver_with_no_backend(self) -> None:
        value = run_tool(_SELFTEST, {}, {"input": "context"}, "r", "c")
        assert json.loads(value["result"]) == {  # pyright: ignore[reportArgumentType, reportCallIssue, reportIndexIssue, reportOptionalSubscript]
            "run_id": "r",
            "call_id": "c",
            "workspace": "ManagedWorkspace",
        }


class TestAWorker:
    def _worker(self, tool: AbstractTool, replies: List[str]) -> SimpleAgent:
        remaining = list(replies)
        llm = ChatModel(
            FakeAdapter(
                lambda request: remaining.pop(0),
                capabilities=fake_capabilities(streaming=False),
                description=ModelDescription("_scripted", "scripted", "mal", {}),
            )
        )
        registry = ToolRegistry()
        registry.register_tool(tool)
        return SimpleAgent(
            llm=llm,
            planner=ReActPlanner(llm, registry),
            tool_executor=ToolExecutor(registry),
            max_steps=3,
        )

    def test_its_tools_see_the_run_of_its_own_arun_for_each_delegation(self) -> None:
        def turn(name: str, tool_input: dict[str, str]) -> str:
            return json.dumps(
                {
                    "thought": "go",
                    "action": {"tool_name": name, "tool_input": tool_input},
                }
            )

        inner = _Holder()
        worker = self._worker(
            inner,
            [
                turn("holder", {"input": "first"}),
                turn("final_answer", {"text": "one"}),
                turn("holder", {"input": "second"}),
                turn("final_answer", {"text": "two"}),
            ],
        )
        delegating = WorkerAgentTool(
            worker,
            name="delegate",
            description="Delegates.",
            side_effect=SideEffect.READ_ONLY,
        )

        async def dispatch() -> None:
            executor = _executor(delegating)
            async with executor.run(run_id="the-manager"):
                await executor.aexecute("delegate", {"subtask": "a"})
                await executor.aexecute("delegate", {"subtask": "b"})

        _run(dispatch())
        first, second = (context.run_id for context in inner.held)
        assert first != "the-manager" and second != "the-manager"
        assert first != second


class TestTheConformanceHarness:
    def test_every_call_the_suite_makes_hands_a_context_built_with_public_names(
        self,
    ) -> None:
        held: List[ToolCallContext] = []

        class _Shared(_Holder):
            def __init__(self) -> None:
                self.held = held

        _run(check_conformance(ToolCase(make=_Shared, example_input={"input": "x"})))
        assert held
        for context in held:
            assert type(context) is ToolCallContext
            assert type(context.run_id) is str and context.run_id
            assert type(context.call_id) is str and context.call_id
            assert type(context.workspace) is ManagedWorkspace

    def test_the_suite_passes_a_tool_on_the_contract(self) -> None:
        report = _run(
            check_conformance(
                ToolCase(
                    make=_Holder,
                    example_input=StringInput(input="text long enough to be cut " * 8),
                )
            )
        )
        assert report.failures == ()

    def test_the_child_construction_row_builds_a_request(self) -> None:
        report = _run(
            check_conformance(
                ToolCase(
                    make=SelftestTool,
                    example_input=StringInput(input="echo:x"),
                    security_manager=_in_a_child(),
                )
            )
        )
        rows = {finding.check: finding for finding in report.findings}
        assert rows["child_construction"].status.value == "passed"
