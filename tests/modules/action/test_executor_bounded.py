# <NOT_REVIEWED>
"""The executor runs a tool in the bounded child when the manager's policy says so; the
tool writes no sandbox code."""

import asyncio
import dataclasses
from typing import Any, Optional

import pytest

from fairlib.core.errors import (
    ConfigurationError,
    ResourceBoundExceededError,
    ResourceExhaustedError,
    SandboxUnavailableError,
    SandboxWorkerError,
    ToolInvocationError,
)
from fairlib.core.event_bus import AgentEventBus
from fairlib.core.events import BoundedRunEvent, ToolCallPostEvent
from fairlib.core.interfaces.tools import AbstractTool
from fairlib.core.message import Action, MediaBlock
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
from fairlib.core.tool_declarations import VERIFIED_NO_AGENT_SIDE_EGRESS
from fairlib.core.tool_executor import ToolExecutor
from fairlib.core.tool_registry import ToolRegistry
from fairlib.core.types import (
    SideEffect,
    StringInput,
    TextResult,
    ToolCallContext,
    ToolOutput,
)
from fairlib.modules.security.local_workspace import LocalWorkspace
from fairlib.modules.security.sandbox_selftest import SelftestTool
from tests.dispatching import dispatch_batch, dispatch_one
from tests.media_tool import PNG, Snapshot
from tests.modules.conftest import _HOST_SUPPORT, linux_only, supported_host_only


class _Plain(AbstractTool):
    name = "plain_tool"
    description = "runs in-process"
    input_schema = StringInput
    output_schema = TextResult
    side_effect = SideEffect.READ_ONLY

    def __init__(self) -> None:
        self.calls: list[str] = []

    async def acall(
        self, tool_input: StringInput, context: ToolCallContext
    ) -> ToolOutput:
        self.calls.append(tool_input.input)
        return TextResult(result=f"in-process {tool_input.input}")


class _Declared(_Plain):
    name = "declared_tool"
    isolation = IsolationLevel.BOUNDED


class _AnswersOtherwise(TextResult):
    """An output schema whose own validation answers something that is no ToolOutput."""

    @classmethod
    def model_validate(cls, obj: Any, **kwargs: Any) -> Any:  # type: ignore[override]
        return {"not": "a ToolOutput"}


class _DeclaredAnsweringOtherwise(_Declared):
    name = "declared_answering_otherwise"
    output_schema = _AnswersOtherwise


class _RecordingManager(SecurityManager):
    """Applies the shared policy and answers a bounded run with a canned result."""

    def __init__(
        self,
        result: Optional[BoundedResult] = None,
        raising: Optional[Exception] = None,
    ) -> None:
        super().__init__(LocalWorkspace())
        self.result = result
        self.raising = raising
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
        if self.raising is not None:
            raise self.raising
        if self.result is None:
            raise SandboxWorkerError("no child here")
        # A manager that keeps its word answers at the level it was asked for.
        if type(required) is IsolationLevel:
            return dataclasses.replace(self.result, isolation=required)
        return self.result


class _BagRecordingManager(_RecordingManager):
    """A recording manager that holds a capability bag."""

    def __init__(self, bag: Any, result: Optional[BoundedResult] = None) -> None:
        super().__init__(result)
        self.bag = bag

    def get_capability_bag(self) -> Any:
        return self.bag


def _result(**overrides: Any) -> BoundedResult:
    fields: dict[str, Any] = dict(
        value={"result": "from the child"},
        raised=None,
        stderr="",
        truncated=frozenset(),
        isolation=IsolationLevel.BOUNDED,
        exit_status=0,
        duration_seconds=0.01,
    )
    fields.update(overrides)
    return BoundedResult(**fields)


def _executor(tool: AbstractTool, manager: Optional[SecurityManager]) -> ToolExecutor:
    registry = ToolRegistry()
    registry.register_tool(tool)
    return ToolExecutor(registry, manager)


def _run(executor: ToolExecutor, tool_name: str, text: str) -> str:
    return asyncio.run(dispatch_one(executor, tool_name, {"input": text}))


class TestThePolicyAtDispatch:
    def test_an_undeclared_tool_runs_in_process_even_with_bounds_configured(
        self, compute
    ) -> None:
        compute(wall_seconds=5.0)
        tool = _Plain()
        manager = _RecordingManager(_result())
        assert _run(_executor(tool, manager), "plain_tool", "x") == "in-process x"
        assert tool.calls == ["x"]
        assert manager.requests == []

    def test_a_declared_tool_runs_in_process_while_nothing_is_configured(self) -> None:
        tool = _Declared()
        manager = _RecordingManager(_result())
        assert _run(_executor(tool, manager), "declared_tool", "x") == "in-process x"
        assert manager.requests == []

    def test_a_declared_tool_with_bounds_runs_through_the_manager(
        self, compute
    ) -> None:
        compute(wall_seconds=5.0)
        tool = _Declared()
        manager = _RecordingManager(_result())
        executor = _executor(tool, manager)

        async def dispatch() -> str:
            async with executor.run(run_id="the-run"):
                return await executor.aexecute("declared_tool", {"input": "x"})

        assert asyncio.run(dispatch()) == "from the child"
        assert tool.calls == []
        [(_, frame, _)] = manager.requests
        call_id = frame["call_id"]
        assert type(call_id) is str and call_id
        assert manager.requests == [
            (
                BOUNDED_TOOL_ENTRY_POINT,
                {
                    "tool": f"{__name__}:_Declared",
                    "construction": {},
                    "tool_input": {"input": "x"},
                    "run_id": "the-run",
                    "call_id": call_id,
                },
                ComputeBounds(wall_seconds=5),
            )
        ]

    def test_a_named_undeclared_tool_runs_through_the_manager(self, compute) -> None:
        compute(tools={"plain_tool": {"wall_seconds": 2}})
        manager = _RecordingManager(_result())
        assert _run(_executor(_Plain(), manager), "plain_tool", "x") == "from the child"
        assert manager.requests[0][2] == ComputeBounds(wall_seconds=2)

    def test_bounds_with_no_manager_are_refused_before_the_tool_runs(
        self, compute
    ) -> None:
        compute(wall_seconds=5.0)
        tool = _Declared()
        with pytest.raises(
            ToolInvocationError, match="must run in a separate process"
        ) as info:
            _run(_executor(tool, None), "declared_tool", "x")
        assert "no security manager" in str(info.value.__cause__)
        assert info.value.tool_name == "declared_tool"
        assert info.value.retryable is False
        assert tool.calls == []

    def test_no_manager_and_nothing_configured_runs_in_process(self) -> None:
        assert (
            _run(_executor(_Declared(), None), "declared_tool", "x") == "in-process x"
        )

    def test_a_main_module_class_is_refused_before_any_spawn(self, compute) -> None:
        compute(wall_seconds=5.0)
        cls = type(
            "MainTool", (_Declared,), {"__module__": "__main__", "name": "main_tool"}
        )
        manager = _RecordingManager(_result())
        with pytest.raises(ToolInvocationError, match="__main__"):
            _run(_executor(cls(), manager), "main_tool", "x")
        assert manager.requests == []


class TestWhatComesBack:
    def test_a_raise_in_the_child_is_a_tool_failure_of_its_kind(self, compute) -> None:
        compute(wall_seconds=5.0)
        raised = RaisedInChild("ToolInputValidationError", "bad", kind="validation")
        manager = _RecordingManager(_result(value=None, raised=raised))
        with pytest.raises(ToolInvocationError) as info:
            _run(_executor(_Declared(), manager), "declared_tool", "x")
        assert info.value.kind is ToolInvocationError.Kind.VALIDATION
        assert info.value.tool_name == "declared_tool"
        assert str(info.value) == "bad"

    def test_a_tripped_bound_is_resource_exhausted_at_the_boundary(
        self, compute
    ) -> None:
        compute(wall_seconds=5.0)
        manager = _RecordingManager(
            raising=ResourceBoundExceededError(
                "The bounded run reached its wall bound of 5.0 seconds.",
                bound=Bound.WALL,
                limit=5.0,
            )
        )
        with pytest.raises(ResourceExhaustedError) as info:
            _run(_executor(_Declared(), manager), "declared_tool", "x")
        assert info.value.bound is Bound.WALL
        assert info.value.limit == 5.0
        assert info.value.kind is ToolInvocationError.Kind.RESOURCE_EXHAUSTED
        assert info.value.retryable is False

    def test_a_value_the_output_schema_refuses_is_a_tool_failure(self, compute) -> None:
        compute(wall_seconds=5.0)
        manager = _RecordingManager(_result(value={"nope": 1}))
        with pytest.raises(ToolInvocationError, match="output_schema refuses"):
            _run(_executor(_Declared(), manager), "declared_tool", "x")

    def test_a_schema_that_validates_to_something_else_is_a_tool_failure(
        self, compute
    ) -> None:
        compute(wall_seconds=5.0)
        manager = _RecordingManager(_result())
        tool = _DeclaredAnsweringOtherwise()
        with pytest.raises(ToolInvocationError, match="not a ToolOutput"):
            _run(_executor(tool, manager), tool.name, "x")

    def test_the_output_validated_in_the_parent_reaches_the_result_and_the_event(
        self, compute
    ) -> None:
        compute(wall_seconds=5.0)
        manager = _RecordingManager(_result())
        bus = AgentEventBus()
        posts: list[ToolCallPostEvent] = []
        bus.subscribe(ToolCallPostEvent, posts.append)
        registry = ToolRegistry()
        registry.register_tool(_Declared())
        executor = ToolExecutor(registry, manager, events=bus)
        results = asyncio.run(
            dispatch_batch(
                executor, [Action(tool_name="declared_tool", tool_input={"input": "x"})]
            )
        )
        assert len(manager.requests) == 1
        assert type(results[0].output) is TextResult
        assert results[0].output.result == "from the child"
        assert type(posts[0].output) is TextResult
        assert posts[0].output == results[0].output

    def test_the_batch_path_takes_the_same_branch(self, compute) -> None:
        compute(wall_seconds=5.0)
        raised = RaisedInChild("ToolInputValidationError", "bad", kind="validation")
        manager = _RecordingManager(_result(value=None, raised=raised))
        executor = _executor(_Declared(), manager)
        results = asyncio.run(
            dispatch_batch(
                executor, [Action(tool_name="declared_tool", tool_input={"input": "x"})]
            )
        )
        assert len(results) == 1 and results[0].succeeded is False
        assert results[0].error is not None
        assert results[0].error.kind is ToolInvocationError.Kind.VALIDATION
        assert len(manager.requests) == 1


class TestThroughTheRealChild:
    def test_the_adopters_path(self, work_root) -> None:
        manager = SecurityManager(
            LocalWorkspace(), compute_bounds=ComputeBounds(wall_seconds=10)
        )
        executor = _executor(SelftestTool(), manager)
        assert _run(executor, "sandbox_selftest_tool", "echo:hello") == "hello"

    def test_a_tripped_bound_reaches_the_agent_as_resource_exhausted(
        self, work_root
    ) -> None:
        manager = SecurityManager(
            LocalWorkspace(), compute_bounds=ComputeBounds(wall_seconds=1)
        )
        executor = _executor(SelftestTool(), manager)
        with pytest.raises(ResourceExhaustedError) as info:
            _run(executor, "sandbox_selftest_tool", "sleep:30")
        assert info.value.bound is Bound.WALL
        assert "sandbox_selftest_tool" in info.value.failure_text()

    def test_a_tripped_bound_reaches_the_batch_result_and_the_post_event(
        self, work_root
    ) -> None:
        bus = AgentEventBus()
        posts: list[ToolCallPostEvent] = []
        bus.subscribe(ToolCallPostEvent, posts.append)
        registry = ToolRegistry()
        registry.register_tool(SelftestTool())
        manager = SecurityManager(
            LocalWorkspace(), compute_bounds=ComputeBounds(wall_seconds=1)
        )
        executor = ToolExecutor(registry, manager, events=bus)
        call = Action(
            tool_name="sandbox_selftest_tool", tool_input={"input": "sleep:30"}
        )
        [result] = asyncio.run(dispatch_batch(executor, [call]))
        assert result.succeeded is False
        error = result.error
        assert type(error) is ResourceExhaustedError
        assert error.tool_name == "sandbox_selftest_tool"
        assert error.bound is Bound.WALL
        assert error.limit == 1.0
        assert error.retryable is False
        assert error.kind is ToolInvocationError.Kind.RESOURCE_EXHAUSTED
        assert "'wall' resource bound" in result.observation
        [post] = posts
        assert post.succeeded is False
        assert type(post.error) is ResourceExhaustedError
        assert post.error.bound is Bound.WALL
        assert "'wall' resource bound" in post.observation

    def test_progress_printed_before_a_trip_reaches_the_observation(
        self, work_root
    ) -> None:
        manager = SecurityManager(
            LocalWorkspace(),
            compute_bounds=ComputeBounds(cpu_seconds=2, wall_seconds=10),
        )
        executor = _executor(SelftestTool(), manager)
        with pytest.raises(ResourceExhaustedError) as info:
            _run(executor, "sandbox_selftest_tool", "tick:30")
        assert info.value.bound is Bound.CPU
        assert info.value.stderr is not None
        assert info.value.stderr.startswith("tick 1\n")
        assert "tick 1" in info.value.failure_text()

    def test_a_file_written_past_its_bound_reaches_the_agent_as_resource_exhausted(
        self, work_root
    ) -> None:
        manager = SecurityManager(
            LocalWorkspace(),
            compute_bounds=ComputeBounds(file_bytes=4096, wall_seconds=10),
        )
        executor = _executor(SelftestTool(), manager)
        with pytest.raises(ResourceExhaustedError) as info:
            _run(executor, "sandbox_selftest_tool", "write:65536")
        assert info.value.bound is Bound.FILE_SIZE
        assert _run(executor, "sandbox_selftest_tool", "write:1024") == "wrote 1024"

    def test_a_named_third_party_tool_runs_bounded(self, work_root) -> None:
        class _Undeclared(SelftestTool):
            isolation = None

        manager = SecurityManager(
            LocalWorkspace(),
            bounded_tools={"sandbox_selftest_tool": ComputeBounds(wall_seconds=10)},
        )
        # A nested class cannot be rebuilt in the child; the shipped tool is the one
        # the child runs, named through the map instead of its declaration.
        executor = _executor(SelftestTool(), manager)
        assert (
            _run(executor, "sandbox_selftest_tool", "manager") == "manager bound: False"
        )
        del _Undeclared

    def test_a_results_media_crosses_the_child_byte_exact(self, work_root) -> None:
        manager = SecurityManager(
            LocalWorkspace(),
            bounded_tools={"snapshot": ComputeBounds(wall_seconds=10)},
        )
        bus = AgentEventBus()
        runs: list[BoundedRunEvent] = []
        bus.subscribe(BoundedRunEvent, runs.append)
        registry = ToolRegistry()
        registry.register_tool(Snapshot())
        executor = ToolExecutor(registry, manager, events=bus)
        call = Action(tool_name="snapshot", tool_input={"input": ""})
        (result,) = asyncio.run(dispatch_batch(executor, [call]))
        assert len(runs) == 1 and result.succeeded, result.observation
        assert result.media == (MediaBlock("image/png", PNG),)


class _IsolatedDeclared(_Declared):
    name = "isolated_tool"
    isolation = IsolationLevel.ISOLATED


class _NetworkDeclared(_Declared):
    name = "network_tool"
    reaches_network = True


class _ExternalDeclared(_Declared):
    name = "external_tool"
    side_effect = SideEffect.EXTERNAL_READ


class _TargetsDeclared(_Declared):
    name = "targets_tool"
    network_egress = (("example.org", 443),)


class _Rooted(_Declared):
    """The shape of a rooted file tool, whose path grants are checked inside acall."""

    name = "rooted_tool"

    def __init__(self, root: str = "/srv") -> None:
        super().__init__()
        self.root = root

    def bounded_construction(self) -> dict[str, Any]:
        return {"root": self.root}


class TestEnforcementThatCannotTravel:
    @pytest.mark.parametrize(
        "tool", [_NetworkDeclared(), _ExternalDeclared(), _TargetsDeclared()]
    )
    def test_a_network_tool_declared_bounded_is_refused(self, compute, tool) -> None:
        compute(wall_seconds=5.0)
        manager = _RecordingManager(_result())
        with pytest.raises(ToolInvocationError, match="reaches the network"):
            _run(_executor(tool, manager), tool.name, "x")
        assert manager.requests == []
        assert tool.calls == []

    def test_a_manager_with_a_capability_bag_runs_the_tool_in_the_child_with_it(
        self, compute
    ) -> None:
        from fairlib.core.capability_bag import CapabilityBag

        compute(wall_seconds=5.0)
        bag = CapabilityBag.from_grants(
            tools=["rooted_tool"], path_prefixes=["/srv/public"]
        )
        manager = _BagRecordingManager(bag, _result())
        tool = _Rooted("/srv")
        assert _run(_executor(tool, manager), "rooted_tool", "x") == "from the child"
        assert tool.calls == []
        (_, arguments, _) = manager.requests[0]
        assert arguments["capability_bag"]["path_prefixes"] == ["/srv/public"]
        assert arguments["capability_bag"]["tools"] == ["rooted_tool"]

    def test_an_empty_bag_is_carried_too(self) -> None:
        from fairlib.core.capability_bag import CapabilityBag

        manager = SecurityManager(
            LocalWorkspace(), compute_bounds=ComputeBounds(wall_seconds=5)
        )
        clone = manager.with_capability_bag(
            CapabilityBag.from_grants(tools=["declared_tool"])
        )
        dispatch = clone.compute_bounds_for(_Declared())
        assert dispatch == BoundedDispatch(
            bounds=ComputeBounds(wall_seconds=5), required=IsolationLevel.BOUNDED
        )

    def test_a_bag_does_not_touch_a_tool_that_runs_in_process(self) -> None:
        from fairlib.core.capability_bag import CapabilityBag

        manager = SecurityManager(
            LocalWorkspace(),
            capability_bag=CapabilityBag.from_grants(tools=["plain_tool"]),
        )
        assert _run(_executor(_Plain(), manager), "plain_tool", "x") == "in-process x"


class TestTheRunIsAttributed:
    def test_the_event_and_the_observation_name_the_tool(self, work_root) -> None:
        from fairlib.core.event_bus import AgentEventBus
        from fairlib.core.events import BoundedRunEvent

        bus = AgentEventBus()
        seen: list[BoundedRunEvent] = []
        bus.subscribe(BoundedRunEvent, seen.append)
        manager = SecurityManager(
            LocalWorkspace(), events=bus, compute_bounds=ComputeBounds(wall_seconds=1)
        )
        executor = _executor(SelftestTool(), manager)
        with pytest.raises(ResourceExhaustedError) as info:
            _run(executor, "sandbox_selftest_tool", "sleep:30")
        observation = info.value.failure_text()
        assert "tool 'sandbox_selftest_tool'" in observation
        assert "bounded_tool:run_tool" not in observation
        assert [e.tool_name for e in seen] == ["sandbox_selftest_tool"]


class TestPolicyAndReachEdges:
    @pytest.mark.parametrize(
        "answer", [{"wall_seconds": 1}, ComputeBounds(wall_seconds=1)]
    )
    def test_a_manager_answering_with_something_else_is_refused(
        self, compute, answer
    ) -> None:
        compute(wall_seconds=5.0)

        class _OddManager(_RecordingManager):
            def compute_bounds_for(self, tool, *, tool_name=None):  # type: ignore[override]
                return answer

        manager = _OddManager(_result())
        with pytest.raises(ToolInvocationError, match="BoundedDispatch or None"):
            _run(_executor(_Declared(), manager), "declared_tool", "x")
        assert manager.requests == []

    def test_an_isolated_declaration_reaches_the_manager_as_required(self) -> None:
        manager = _RecordingManager(_result())
        assert (
            _run(_executor(_IsolatedDeclared(), manager), "isolated_tool", "x")
            == "from the child"
        )
        assert manager.required == [IsolationLevel.ISOLATED]
        assert manager.requests[0][2] == ComputeBounds()

    def test_a_parent_package_that_fails_to_import_is_a_typed_refusal(
        self, compute, monkeypatch
    ) -> None:
        import importlib.util

        compute(wall_seconds=5.0)

        def blow_up(name: str, package: Optional[str] = None) -> None:
            raise RuntimeError("side effect at import")

        monkeypatch.setattr(importlib.util, "find_spec", blow_up)
        manager = _RecordingManager(_result())
        with pytest.raises(ToolInvocationError, match="could not be looked up"):
            _run(_executor(_Declared(), manager), "declared_tool", "x")
        assert manager.requests == []


class _VerifiedNoEgressDeclared(_Declared):
    name = "verified_no_egress_tool"
    network_egress = VERIFIED_NO_AGENT_SIDE_EGRESS


def test_the_verified_no_egress_sentinel_is_not_network_reach(compute) -> None:
    from fairlib.core.tool_declarations import declares_network_reach

    assert declares_network_reach(_VerifiedNoEgressDeclared()) is False
    assert declares_network_reach(_NetworkDeclared()) is True
    assert declares_network_reach(_ExternalDeclared()) is True
    compute(wall_seconds=5.0)
    manager = _RecordingManager(_result())
    tool = _VerifiedNoEgressDeclared()
    assert _run(_executor(tool, manager), tool.name, "x") == "from the child"


class TestTheRegistryKeyIsTheName:
    def test_a_name_mutated_after_registration_still_hits_the_settings_entry(
        self, work_root
    ) -> None:
        manager = SecurityManager(
            LocalWorkspace(),
            bounded_tools={"sandbox_selftest_tool": ComputeBounds(wall_seconds=1)},
        )
        tool = SelftestTool()
        executor = _executor(tool, manager)
        tool.name = "something_else"
        with pytest.raises(ResourceExhaustedError):
            _run(executor, "sandbox_selftest_tool", "sleep:30")

    def test_a_name_that_is_not_an_exact_str_is_refused(self) -> None:
        from fairlib.core.bounded_dispatch import dispatch_bounds
        from fairlib.core.errors import ConfigurationError

        class _Odd(str):
            pass

        tool = _Declared()
        tool.name = _Odd("declared_tool")  # type: ignore[assignment]
        with pytest.raises(ConfigurationError, match="must be a str"):
            dispatch_bounds(tool)
        with pytest.raises(ConfigurationError, match="tool_name must be a str"):
            dispatch_bounds(_Declared(), tool_name=_Odd("declared_tool"))


class TestTheDispatchIsForwarded:
    def test_a_bounded_declaration_reaches_the_manager_as_required(
        self, compute
    ) -> None:
        compute(wall_seconds=5.0)
        manager = _RecordingManager(_result())
        assert _run(_executor(_Declared(), manager), "declared_tool", "x") == (
            "from the child"
        )
        assert manager.required == [IsolationLevel.BOUNDED]
        assert manager.requests[0][2] == ComputeBounds(wall_seconds=5)

    def test_an_override_answer_is_forwarded_as_it_stands(self) -> None:

        answer = BoundedDispatch(
            bounds=ComputeBounds(cpu_seconds=3), required=IsolationLevel.BOUNDED
        )

        class _Answering(_RecordingManager):
            def compute_bounds_for(self, tool, *, tool_name=None):  # type: ignore[override]
                return answer

        manager = _Answering(_result())
        _run(_executor(_Plain(), manager), "plain_tool", "x")
        assert manager.required == [IsolationLevel.BOUNDED]
        assert manager.requests[0][2] == ComputeBounds(cpu_seconds=3)

    def test_an_isolated_tool_under_a_manager_is_refused_typed(
        self, spawned, isolation_unsupported
    ) -> None:
        manager = SecurityManager(isolation_unsupported.workspace())
        with pytest.raises(ToolInvocationError, match="isolated") as info:
            _run(
                _executor(_IsolatedDeclared(), manager),
                "isolated_tool",
                "x",
            )
        assert type(info.value.__cause__).__name__ == "SandboxUnavailableError"
        assert spawned == []

    def test_an_isolated_tool_under_a_bare_executor_is_refused_typed(self) -> None:
        with pytest.raises(ToolInvocationError, match="isolated") as info:
            _run(_executor(_IsolatedDeclared(), None), "isolated_tool", "x")
        assert type(info.value.__cause__).__name__ == "SandboxUnavailableError"


class _AnswersNone(_RecordingManager):
    """An override that answers every dispatch with in-process."""

    def compute_bounds_for(self, tool, *, tool_name=None):  # type: ignore[override]
        return None


class _AnswersBounded(_RecordingManager):
    """An override that answers every dispatch with a BOUNDED child."""

    def compute_bounds_for(self, tool, *, tool_name=None):  # type: ignore[override]
        return BoundedDispatch(
            bounds=ComputeBounds(wall_seconds=5), required=IsolationLevel.BOUNDED
        )


class _AnswersIsolated(_RecordingManager):
    """An override that answers every dispatch with an ISOLATED child."""

    def compute_bounds_for(self, tool, *, tool_name=None):  # type: ignore[override]
        return BoundedDispatch(bounds=ComputeBounds(), required=IsolationLevel.ISOLATED)


class _ReachesBounded(_AnswersNone):
    """An in-process override that reports reaching the bounded level only."""

    def available_levels(self) -> frozenset[IsolationLevel]:
        return frozenset({IsolationLevel.BOUNDED})


class TestTheDeclarationIsABackstop:
    def test_an_override_answering_none_for_an_isolated_tool_is_refused(self) -> None:
        tool = _IsolatedDeclared()
        manager = _AnswersNone(_result())
        with pytest.raises(ToolInvocationError, match="isolated") as info:
            _run(_executor(tool, manager), "isolated_tool", "x")
        cause = info.value.__cause__
        assert type(cause) is SandboxUnavailableError
        assert cause.required is IsolationLevel.ISOLATED
        assert tool.calls == []
        assert manager.requests == []

    def test_an_override_downgrading_an_isolated_tool_is_refused(self) -> None:
        tool = _IsolatedDeclared()
        manager = _AnswersBounded(_result())
        with pytest.raises(ToolInvocationError, match="isolated") as info:
            _run(_executor(tool, manager), "isolated_tool", "x")
        cause = info.value.__cause__
        assert type(cause) is SandboxUnavailableError
        assert cause.required is IsolationLevel.ISOLATED
        assert tool.calls == []
        assert manager.requests == []

    def test_the_refusal_carries_what_the_manager_reaches(self) -> None:
        manager = _ReachesBounded(_result())
        with pytest.raises(ToolInvocationError) as info:
            _run(_executor(_IsolatedDeclared(), manager), "isolated_tool", "x")
        cause = info.value.__cause__
        assert type(cause) is SandboxUnavailableError
        assert cause.available == frozenset({IsolationLevel.BOUNDED})

    def test_the_batch_path_refuses_the_same_way(self) -> None:
        tool = _IsolatedDeclared()
        executor = _executor(tool, _AnswersNone(_result()))
        results = asyncio.run(
            dispatch_batch(
                executor, [Action(tool_name="isolated_tool", tool_input={"input": "x"})]
            )
        )
        assert len(results) == 1 and results[0].succeeded is False
        assert type(results[0].error.__cause__) is SandboxUnavailableError
        assert tool.calls == []

    def test_none_for_a_bounded_declaration_runs_in_process(self) -> None:
        tool = _Declared()
        assert _run(_executor(tool, _AnswersNone(_result())), "declared_tool", "x") == (
            "in-process x"
        )
        assert tool.calls == ["x"]

    def test_isolated_for_a_bounded_declaration_is_forwarded(self) -> None:
        manager = _AnswersIsolated(_result())
        assert _run(_executor(_Declared(), manager), "declared_tool", "x") == (
            "from the child"
        )
        assert manager.required == [IsolationLevel.ISOLATED]

    def test_a_declaration_that_is_not_a_level_is_refused_at_registration(
        self,
    ) -> None:
        tool = _Declared()
        tool.isolation = "isolated"  # type: ignore[assignment]
        manager = _AnswersNone(_result())
        with pytest.raises(ConfigurationError, match="must be an IsolationLevel"):
            _executor(tool, manager)
        assert tool.calls == []


class TestAvailableLevels:
    @linux_only
    def test_basic_answers_from_its_runner(self, isolation_unsupported) -> None:
        manager = SecurityManager(isolation_unsupported.workspace())
        assert manager.available_levels() == frozenset({IsolationLevel.BOUNDED})

    @linux_only
    def test_basic_answers_what_this_host_reaches(self) -> None:
        levels = SecurityManager(LocalWorkspace()).available_levels()
        assert IsolationLevel.BOUNDED in levels
        assert (IsolationLevel.ISOLATED in levels) is _HOST_SUPPORT.verified

    @linux_only
    def test_a_refusal_carries_the_same_set(
        self, spawned, isolation_unsupported
    ) -> None:
        manager = SecurityManager(isolation_unsupported.workspace())
        with pytest.raises(ToolInvocationError) as info:
            _run(_executor(_IsolatedDeclared(), manager), "isolated_tool", "x")
        cause = info.value.__cause__
        assert type(cause) is SandboxUnavailableError
        assert cause.available == manager.available_levels()
        assert spawned == []


@linux_only
@supported_host_only
def test_an_isolated_tool_runs_isolated_with_nothing_configured(work_root) -> None:
    from fairlib.core.config import settings
    from fairlib.core.event_bus import AgentEventBus
    from fairlib.core.events import BoundedRunEvent

    bus = AgentEventBus()
    seen: list[BoundedRunEvent] = []
    bus.subscribe(BoundedRunEvent, seen.append)
    manager = SecurityManager.from_settings(settings, LocalWorkspace())
    manager.bind_event_bus(bus)
    tool = SelftestTool(prefix="isolated ")
    tool.isolation = IsolationLevel.ISOLATED
    assert _run(_executor(tool, manager), "sandbox_selftest_tool", "echo:x") == (
        "isolated x"
    )
    assert [(e.required, e.achieved) for e in seen] == [
        (IsolationLevel.ISOLATED, IsolationLevel.ISOLATED)
    ]


class TestAnInstanceWeakerThanItsClass:
    """An instance whose isolation does not satisfy its class declaration is refused."""

    def test_none_on_a_bounded_class_is_refused_under_a_manager(self) -> None:
        tool = _Declared()
        tool.isolation = None
        manager = _ReachesBounded(_result())
        with pytest.raises(ToolInvocationError) as info:
            _run(_executor(tool, manager), "declared_tool", "x")
        cause = info.value.__cause__
        assert type(cause) is SandboxUnavailableError
        assert cause.required is IsolationLevel.BOUNDED
        assert cause.available == frozenset({IsolationLevel.BOUNDED})
        text = str(cause)
        assert "declared_tool" in text
        assert "bounded" in text and "None" in text
        assert tool.calls == []
        assert manager.requests == []

    def test_a_weaker_level_is_refused_where_the_answer_would_satisfy_it(
        self,
    ) -> None:
        tool = _IsolatedDeclared()
        tool.isolation = IsolationLevel.BOUNDED
        manager = _AnswersBounded(_result())
        with pytest.raises(ToolInvocationError) as info:
            _run(_executor(tool, manager), "isolated_tool", "x")
        cause = info.value.__cause__
        assert type(cause) is SandboxUnavailableError
        assert cause.required is IsolationLevel.ISOLATED
        assert "isolated_tool" in str(cause)
        assert tool.calls == []
        assert manager.requests == []

    def test_none_is_refused_under_the_shared_policy(self) -> None:
        tool = _IsolatedDeclared()
        tool.isolation = None
        manager = _RecordingManager(_result())
        with pytest.raises(ToolInvocationError) as info:
            _run(_executor(tool, manager), "isolated_tool", "x")
        assert type(info.value.__cause__) is SandboxUnavailableError
        assert tool.calls == []
        assert manager.requests == []

    def test_none_on_a_bounded_class_is_refused_with_no_manager(self) -> None:
        tool = _Declared()
        tool.isolation = None
        with pytest.raises(ToolInvocationError) as info:
            _run(_executor(tool, None), "declared_tool", "x")
        cause = info.value.__cause__
        assert type(cause) is SandboxUnavailableError
        assert cause.required is IsolationLevel.BOUNDED
        assert cause.available == frozenset()
        assert "declared_tool" in str(cause)
        assert tool.calls == []

    def test_the_batch_path_refuses_the_same_way(self) -> None:
        tool = _Declared()
        tool.isolation = None
        executor = _executor(tool, None)
        results = asyncio.run(
            dispatch_batch(
                executor, [Action(tool_name="declared_tool", tool_input={"input": "x"})]
            )
        )
        assert len(results) == 1 and results[0].succeeded is False
        assert type(results[0].error.__cause__) is SandboxUnavailableError
        assert tool.calls == []

    def test_a_stronger_instance_runs(self) -> None:
        tool = _Declared()
        tool.isolation = IsolationLevel.ISOLATED
        manager = _AnswersIsolated(_result())
        assert _run(_executor(tool, manager), "declared_tool", "x") == (
            "from the child"
        )
        assert manager.required == [IsolationLevel.ISOLATED]

    def test_an_instance_level_on_an_undeclared_class_runs_as_before(self) -> None:
        tool = _Plain()
        tool.isolation = IsolationLevel.BOUNDED
        assert _run(_executor(tool, None), "plain_tool", "x") == "in-process x"
        assert tool.calls == ["x"]

    def test_a_value_that_is_not_a_level_is_refused_at_registration_with_no_manager(
        self,
    ) -> None:
        tool = _Declared()
        tool.isolation = "isolated"  # type: ignore[assignment]
        with pytest.raises(ConfigurationError) as info:
            _executor(tool, None)
        assert type(info.value) is ConfigurationError
        assert "must be an IsolationLevel member or None, got str" in str(info.value)
        assert tool.calls == []
