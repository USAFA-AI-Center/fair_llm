# tests/modules/agent/test_worker_tool.py
"""Tests for WorkerAgentTool - the worker-as-tool adapter.

Covers the adapter contract in isolation: the wrapped worker's final answer
becomes a WorkerSummaryResult, the conservative EXTERNAL default and per-worker
override, construction-time validation (worker type, side-effect type, and
the input-schema invariants the delegation depends on: BaseModel subclass,
subtask required and str, extra fields defaulted), the dropped-fields
warning, the compose_task keyword, same-worker
serialization, delegation-cycle detection, the str return contract, and
the executor boundary: a bare planner string normalizes into
WorkerSubtaskInput, and a raising worker becomes a failed ToolCallResult
instead of aborting dispatch.
"""

import asyncio
import logging
from typing import Optional
from unittest.mock import MagicMock

import pytest
from pydantic import BaseModel, Field

from fairlib.conformance.partners import (
    MinimalCommunicator,
    MinimalPlanner,
    MinimalTool,
    ScriptedAdapter,
)
from fairlib.core.authorization import Deny
from fairlib.core.chat_model import ChatModel
from fairlib.core.errors import (
    ConfigurationError,
    InputRequired,
    ToolInvocationError,
)
from fairlib.core.event_bus import AgentEventBus
from fairlib.core.interfaces.agent import AbstractAgent
from fairlib.core.interfaces.tool_source import ToolSource
from fairlib.core.message import Action
from fairlib.core.security_manager import SecurityManager
from fairlib.core.session_records import InputRequest
from fairlib.core.tool_executor import ToolExecutor
from fairlib.core.tool_registry import ToolRegistry
from fairlib.core.types import (
    FailedCall,
    SideEffect,
    ToolCallContext,
    WorkerSummaryResult,
)
from fairlib.modules.agent.simple_agent import SimpleAgent
from fairlib.modules.agent.worker_tool import WorkerAgentTool, WorkerSubtaskInput
from fairlib.modules.security.local_workspace import LocalWorkspace
from tests.core.recorded_run import _Policy
from tests.dispatching import dispatch_batch
from tests.fake_adapter import FakeAdapter, fake_capabilities
from tests.tool_context import call_context


class _EchoWorker(AbstractAgent):
    """A worker that records what it was asked and echoes it back."""

    def __init__(self):
        self.seen = []

    async def arun(self, user_input, *, resume=False):
        self.seen.append(user_input)
        return f"echo:{user_input}"


class _FailingWorker(AbstractAgent):
    async def arun(self, user_input, *, resume=False):
        raise ToolInvocationError("worker blew up", tool_name="inner")


def _tool(
    worker=None, name="echo_worker", description="Echoes the subtask.", **overrides
):
    return WorkerAgentTool(
        worker if worker is not None else _EchoWorker(),
        name=name,
        description=description,
        **overrides,
    )


def _bag(agent: AbstractAgent):
    """The capability bag held by the security manager of agent's executor."""
    executor = agent.tool_executor
    assert executor is not None and executor.security_manager is not None
    return executor.security_manager.get_capability_bag()


def _child_bag(tool: WorkerAgentTool):
    """The bag tool installs on spawn, which the test expects to be set."""
    bag = tool.effective_child_bag()
    assert bag is not None
    return bag


def _wired(tool, communicator):
    """Wire tool's summary communicator the one way fairlib does, through build_worker_manager."""
    from fairlib.modules.agent.worker_manager import build_worker_manager

    build_worker_manager(
        ChatModel(ScriptedAdapter([])), [tool], communicator=communicator
    )
    return tool


def test_acall_returns_worker_answer_as_summary_result():
    worker = _EchoWorker()
    tool = _tool(worker)

    result = asyncio.run(
        tool.acall(WorkerSubtaskInput(subtask="add 2 and 2"), call_context(tool))
    )

    assert isinstance(result, WorkerSummaryResult)
    assert result.render() == "echo:add 2 and 2"
    assert result.summary == "echo:add 2 and 2"
    assert result.worker_name == "echo_worker"
    assert result.ok is True
    assert result.delegation_id
    assert worker.seen == ["add 2 and 2"]


def test_default_side_effect_is_conservative_external():
    assert _tool().side_effect is SideEffect.EXTERNAL


def test_per_worker_side_effect_override():
    tool = _tool(side_effect=SideEffect.READ_ONLY)
    assert tool.side_effect is SideEffect.READ_ONLY


def test_non_agent_worker_rejected_at_construction():
    with pytest.raises(ConfigurationError):
        WorkerAgentTool(object(), name="w", description="d")  # pyright: ignore[reportArgumentType]


def test_non_side_effect_rejected_at_construction():
    with pytest.raises(
        ConfigurationError,
        match=r"^WorkerAgentTool\.side_effect takes a SideEffect; got str\.$",
    ):
        _tool(side_effect="read_only")


def test_non_basemodel_schema_rejected_with_typed_error():
    class _Plain:
        subtask = "not a pydantic model"

    with pytest.raises(ConfigurationError):
        _tool(input_schema=_Plain)


def test_custom_schema_without_subtask_field_rejected():
    class _NoSubtask(BaseModel):
        task: str

    with pytest.raises(ConfigurationError):
        _tool(input_schema=_NoSubtask)


def test_non_str_subtask_annotation_rejected():
    class _IntSubtask(BaseModel):
        subtask: int

    with pytest.raises(ConfigurationError):
        _tool(input_schema=_IntSubtask)


def test_extra_defaulted_field_accepted_with_dropped_fields_warning(caplog):
    class _WithContext(WorkerSubtaskInput):
        audience: str = Field(default="general")

    with caplog.at_level(logging.WARNING):
        tool = _tool(input_schema=_WithContext)

    # The catalog advertises audience to the model but with no compose_task
    # the delegation drops it - the trap is called out at construction.
    assert any("compose_task=" in record.message for record in caplog.records)
    result = asyncio.run(
        tool.acall(
            _WithContext(subtask="summarize", audience="cadets"), call_context(tool)
        )
    )
    assert result.render() == "echo:summarize"


def test_compose_task_folds_context_fields_without_warning(caplog):
    class _WithContext(WorkerSubtaskInput):
        audience: str = Field(default="general")

    with caplog.at_level(logging.WARNING):
        tool = _tool(
            input_schema=_WithContext,
            compose_task=lambda request: f"{request.subtask} for {request.audience}",
        )

    assert not any("compose_task" in r.message for r in caplog.records)
    result = asyncio.run(
        tool.acall(
            _WithContext(subtask="summarize", audience="cadets"), call_context(tool)
        )
    )
    assert result.render() == "echo:summarize for cadets"


class _ClaimsToBeAnAgent:
    """Says it is an AbstractAgent through __class__, as a mock with a spec does."""

    @property
    def __class__(self):  # pyright: ignore[reportIncompatibleMethodOverride]
        return AbstractAgent


@pytest.mark.parametrize("claimant", [_ClaimsToBeAnAgent(), MagicMock(AbstractAgent)])
def test_an_object_that_only_claims_the_agent_class_is_refused(claimant):
    assert isinstance(claimant, AbstractAgent)
    with pytest.raises(
        ConfigurationError, match="WorkerAgentTool takes an AbstractAgent"
    ) as refused:
        _tool(claimant)
    assert type(claimant).__name__ in str(refused.value)


@pytest.mark.parametrize(
    ("agent_id", "shown"),
    [
        ("the-declared-id", "the-declared-id"),
        (None, "echo_worker"),
        ("", "echo_worker"),
    ],
)
def test_the_summary_names_the_declared_agent_id_or_the_tool(agent_id, shown):
    worker = _EchoWorker()
    worker.agent_id = agent_id
    result = asyncio.run(
        _tool(worker).acall(
            WorkerSubtaskInput(subtask="go"), call_context(_tool(worker))
        )
    )
    assert isinstance(result, WorkerSummaryResult)
    assert result.worker_agent_id == shown


def test_an_agent_id_that_is_not_a_str_is_refused_at_wiring():
    worker = _EchoWorker()
    worker.agent_id = 7  # pyright: ignore[reportAttributeAccessIssue]
    with pytest.raises(ConfigurationError, match="_EchoWorker.agent_id") as refused:
        _tool(worker)
    assert "got int" in str(refused.value)


def test_an_agent_id_set_to_another_type_after_wiring_is_refused_before_the_run():
    worker = _EchoWorker()
    tool = _tool(worker)
    worker.agent_id = 7  # pyright: ignore[reportAttributeAccessIssue]
    with pytest.raises(ConfigurationError, match="_EchoWorker.agent_id"):
        asyncio.run(tool.acall(WorkerSubtaskInput(subtask="go"), call_context(tool)))
    assert worker.seen == []


def test_a_declared_agent_id_that_fails_to_read_is_not_hidden():
    class _BrokenId(_EchoWorker):
        @property
        def agent_id(self):  # pyright: ignore[reportIncompatibleVariableOverride]
            raise AttributeError("not there")

    worker = _BrokenId()
    with pytest.raises(AttributeError, match="not there"):
        asyncio.run(
            _tool(worker).acall(
                WorkerSubtaskInput(subtask="go"), call_context(_tool(worker))
            )
        )
    assert worker.seen == []


def test_same_worker_delegations_serialize():
    # One worker instance means one session log and one loop: concurrent
    # delegations to the same tool must not overlap, even though distinct
    # tools in the same batch do.
    overlap = {"now": 0, "max": 0}

    class _SlowWorker(AbstractAgent):
        async def arun(self, user_input, *, resume=False):
            overlap["now"] += 1
            overlap["max"] = max(overlap["max"], overlap["now"])
            try:
                await asyncio.sleep(0.02)
                return f"done:{user_input}"
            finally:
                overlap["now"] -= 1

    tool = _tool(_SlowWorker(), side_effect=SideEffect.READ_ONLY)

    async def _run():
        return await asyncio.gather(
            tool.acall(WorkerSubtaskInput(subtask="a"), call_context(tool)),
            tool.acall(WorkerSubtaskInput(subtask="b"), call_context(tool)),
        )

    results = asyncio.run(_run())

    assert [r.render() for r in results] == ["done:a", "done:b"]
    assert overlap["max"] == 1, "same-worker delegations must serialize"


def test_a_delegation_while_the_worker_runs_on_another_loop_is_refused():
    """A worker runs on one loop at a time: a second thread's loop is refused, typed."""
    import threading

    entered = threading.Event()
    release = threading.Event()
    holders = {"now": 0, "peak": 0}
    guard = threading.Lock()

    class _HeldWorker(AbstractAgent):
        async def arun(self, user_input, *, resume=False):
            with guard:
                holders["now"] += 1
                holders["peak"] = max(holders["peak"], holders["now"])
            entered.set()
            try:
                for _ in range(500):
                    if release.is_set():
                        break
                    await asyncio.sleep(0.01)
                return f"done:{user_input}"
            finally:
                with guard:
                    holders["now"] -= 1

    worker = _HeldWorker()
    first = _tool(worker, name="first")
    second = _tool(worker, name="second")
    outcome = {}

    def _hold():
        outcome["first"] = asyncio.run(
            first.acall(WorkerSubtaskInput(subtask="a"), call_context(first))
        )

    holder = threading.Thread(target=_hold)
    holder.start()
    try:
        assert entered.wait(5)
        with pytest.raises(ToolInvocationError, match="another event loop") as refused:
            asyncio.run(
                second.acall(WorkerSubtaskInput(subtask="b"), call_context(second))
            )
    finally:
        release.set()
        holder.join(5)
    assert not holder.is_alive()
    assert refused.value.tool_name == "second"
    assert outcome["first"].render() == "done:a"
    assert holders["peak"] == 1
    again = asyncio.run(
        second.acall(WorkerSubtaskInput(subtask="c"), call_context(second))
    )
    assert again.render() == "done:c"


def test_delegation_cycle_raises_typed_error():
    # A worker whose delegation chain reaches its own tool again is a
    # cycle: each level would get a fresh step budget, so no existing
    # ceiling terminates it. The adapter fails it with a typed error.
    holder = {}

    class _CyclingWorker(AbstractAgent):
        async def arun(self, user_input, *, resume=False):
            result = await holder["tool"].acall(
                WorkerSubtaskInput(subtask="again"), call_context(holder["tool"])
            )
            return result.render()

    tool = _tool(_CyclingWorker(), name="ouroboros")
    holder["tool"] = tool

    with pytest.raises(ToolInvocationError, match="cycle"):
        asyncio.run(tool.acall(WorkerSubtaskInput(subtask="start"), call_context(tool)))


def test_sibling_delegations_are_not_flagged_as_cycles():
    # The chain is per delegation path: two sequential delegations to the
    # same tool from the same caller context are ordinary reuse.
    worker = _EchoWorker()
    tool = _tool(worker)

    async def _run():
        first = await tool.acall(WorkerSubtaskInput(subtask="one"), call_context(tool))
        second = await tool.acall(WorkerSubtaskInput(subtask="two"), call_context(tool))
        return first, second

    first, second = asyncio.run(_run())

    assert first.render() == "echo:one"
    assert second.render() == "echo:two"


def test_non_str_worker_return_raises_contract_error():
    class _NoneWorker(AbstractAgent):
        async def arun(self, user_input, *, resume=False):  # pyright: ignore[reportIncompatibleMethodOverride]
            return None

    tool = _tool(_NoneWorker(), name="broken")

    with pytest.raises(ToolInvocationError, match="a str final answer"):
        asyncio.run(tool.acall(WorkerSubtaskInput(subtask="x"), call_context(tool)))


def test_a_non_str_return_whose_repr_raises_is_still_refused_typed():
    class _Hostile:
        def __repr__(self):
            raise RuntimeError("repr refused")

    class _HostileWorker(AbstractAgent):
        async def arun(self, user_input, *, resume=False):  # pyright: ignore[reportIncompatibleMethodOverride]
            return _Hostile()

    tool = _tool(_HostileWorker(), name="hostile")

    with pytest.raises(
        ToolInvocationError, match="returned _Hostile from arun"
    ) as refused:
        asyncio.run(tool.acall(WorkerSubtaskInput(subtask="x"), call_context(tool)))
    assert refused.value.raw_output == "<unrenderable _Hostile>"


def test_non_str_return_surfaces_as_failed_result_through_executor():
    class _NoneWorker(AbstractAgent):
        async def arun(self, user_input, *, resume=False):  # pyright: ignore[reportIncompatibleMethodOverride]
            return None

    registry = ToolRegistry()
    registry.register_tool(_tool(_NoneWorker(), name="broken"))
    executor = ToolExecutor(registry)

    results = asyncio.run(
        dispatch_batch(executor, [Action("broken", {"subtask": "task"})])
    )

    assert not results[0].succeeded
    # The observation names the worker contract, not an output-schema
    # symptom, so the manager model is coached about the real cause.
    assert "a str final answer" in results[0].observation


@pytest.mark.parametrize("answer", ["", "   \n\t "])
def test_empty_worker_answer_raises_contract_error(answer):
    class _EmptyWorker(AbstractAgent):
        async def arun(self, user_input, *, resume=False):
            return answer

    tool = _tool(_EmptyWorker(), name="editor")

    with pytest.raises(ToolInvocationError, match="empty final answer"):
        asyncio.run(tool.acall(WorkerSubtaskInput(subtask="x"), call_context(tool)))


def test_empty_worker_answer_surfaces_as_failed_result_through_executor():
    class _EmptyWorker(AbstractAgent):
        async def arun(self, user_input, *, resume=False):
            return "   "

    registry = ToolRegistry()
    registry.register_tool(_tool(_EmptyWorker(), name="editor"))
    executor = ToolExecutor(registry)

    results = asyncio.run(
        dispatch_batch(executor, [Action("editor", {"subtask": "task"})])
    )

    assert not results[0].succeeded
    # A blank delegation becomes a named failure observation, never an
    # empty one the manager would reason against.
    assert results[0].observation.strip() != ""
    assert "empty final answer" in results[0].observation


def test_a_subtask_object_runs_through_the_real_executor():
    worker = _EchoWorker()
    registry = ToolRegistry()
    registry.register_tool(_tool(worker))
    executor = ToolExecutor(registry)

    results = asyncio.run(
        dispatch_batch(executor, [Action("echo_worker", {"subtask": "hi"})])
    )

    assert results[0].succeeded
    assert results[0].observation == "echo:hi"
    assert results[0].side_effect is SideEffect.EXTERNAL
    assert worker.seen == ["hi"]


def test_raising_worker_becomes_failed_result_not_a_raise():
    registry = ToolRegistry()
    registry.register_tool(_tool(_FailingWorker(), name="fragile"))
    registry.register_tool(_tool(_EchoWorker(), name="sibling"))
    executor = ToolExecutor(registry)

    results = asyncio.run(
        dispatch_batch(
            executor,
            [
                Action("fragile", {"subtask": "task a"}),
                Action("sibling", {"subtask": "task b"}),
            ],
        )
    )

    assert not results[0].succeeded
    assert isinstance(results[0].error, ToolInvocationError)
    # The failing worker never aborts its sibling delegation.
    assert results[1].succeeded
    assert results[1].observation == "echo:task b"


def test_two_adapters_wrapping_one_worker_share_the_delegation_lock():
    # The delegation lock is keyed on the WORKER agent, not the adapter:
    # one agent registered under two tool names is still one session log and
    # one loop, so concurrent delegations through both adapters must
    # serialize.
    class _SlowWorker(AbstractAgent):
        def __init__(self):
            self.in_flight = 0
            self.max_in_flight = 0

        async def arun(self, user_input, *, resume=False):
            self.in_flight += 1
            self.max_in_flight = max(self.max_in_flight, self.in_flight)
            await asyncio.sleep(0.02)
            self.in_flight -= 1
            return f"done:{user_input}"

    worker = _SlowWorker()
    tool_a = _tool(worker, name="alias_a")
    tool_b = _tool(worker, name="alias_b")

    async def scenario():
        await asyncio.gather(
            tool_a.acall(WorkerSubtaskInput(subtask="one"), call_context(tool_a)),
            tool_b.acall(WorkerSubtaskInput(subtask="two"), call_context(tool_b)),
        )

    asyncio.run(scenario())
    assert worker.max_in_flight == 1


def test_distinct_workers_do_not_share_the_lock():
    class _SlowWorker(AbstractAgent):
        started = []

        async def arun(self, user_input, *, resume=False):
            _SlowWorker.started.append(user_input)
            await asyncio.sleep(0.02)
            return "ok"

    tool_a = _tool(_SlowWorker(), name="worker_a")
    tool_b = _tool(_SlowWorker(), name="worker_b")

    async def scenario():
        task_a = asyncio.create_task(
            tool_a.acall(WorkerSubtaskInput(subtask="a"), call_context(tool_a))
        )
        await asyncio.sleep(0.005)
        # While a is mid-run, b must be able to start.
        task_b = asyncio.create_task(
            tool_b.acall(WorkerSubtaskInput(subtask="b"), call_context(tool_b))
        )
        await asyncio.sleep(0.005)
        assert _SlowWorker.started == ["a", "b"]
        await asyncio.gather(task_a, task_b)

    asyncio.run(scenario())


def test_rejected_worker_answer_raw_output_is_bounded_by_setting(
    restore_settings_singleton,
):
    import fairlib.core.config as config_mod

    config_mod.settings.limits.agent.max_worker_raw_output_chars = 16

    class _ListWorker(AbstractAgent):
        async def arun(self, user_input, *, resume=False):  # pyright: ignore[reportIncompatibleMethodOverride]
            return ["item"] * 50

    tool = _tool(_ListWorker(), name="broken")
    with pytest.raises(ToolInvocationError, match="a str final answer") as exc_info:
        asyncio.run(tool.acall(WorkerSubtaskInput(subtask="x"), call_context(tool)))
    raw = exc_info.value.raw_output
    assert raw is not None
    assert len(raw) == 16
    assert raw.endswith("...")


def test_communicator_receives_provenance_tagged_summary():
    from fairlib.core.message import ToolResultBlock
    from fairlib.modules.communication.in_memory_communicator import (
        InMemoryCommunicator,
    )

    comm = InMemoryCommunicator()
    tool = _wired(_tool(), comm)
    result = asyncio.run(
        tool.acall(WorkerSubtaskInput(subtask="report"), call_context(tool))
    )
    assert isinstance(result, WorkerSummaryResult)
    msg = asyncio.run(comm.areceive_message("manager"))
    assert msg is not None
    assert msg.text == result.summary == "echo:report"
    assert msg.content == (ToolResultBlock(None, "echo_worker", "echo:report"),)
    assert msg.metadata.get("delegation_id") == result.delegation_id
    assert msg.metadata.get("worker_name") == "echo_worker"
    assert asyncio.run(comm.areceive_message("manager")) is None


def test_attenuation_rejects_widening_worker_bag():
    from fairlib.core.capability_bag import CapabilityBag
    from fairlib.core.errors import CapabilityAttenuationError

    parent = CapabilityBag.from_grants(tools=["simple_calculator"])
    child = CapabilityBag.from_grants(tools=["simple_calculator", "shell"])
    tool = _tool(parent_bag=parent, worker_bag=child)
    with pytest.raises(CapabilityAttenuationError):
        asyncio.run(tool.acall(WorkerSubtaskInput(subtask="x"), call_context(tool)))


def test_attenuation_installs_child_bag_on_worker_executor():
    from fairlib.core.capability_bag import CapabilityBag
    from fairlib.core.interfaces.tools import AbstractTool
    from fairlib.core.security_manager import SecurityManager
    from fairlib.core.tool_executor import ToolExecutor
    from fairlib.core.tool_registry import ToolRegistry
    from fairlib.core.types import StringInput, TextResult
    from fairlib.modules.security.local_workspace import LocalWorkspace

    class _OkTool(AbstractTool):
        name = "simple_calculator"
        description = "calc"
        input_schema = StringInput
        output_schema = TextResult
        side_effect = SideEffect.READ_ONLY

        async def acall(self, tool_input, context: ToolCallContext):
            return TextResult(result="4")

    class _Calc(AbstractAgent):
        def __init__(self):
            registry = ToolRegistry()
            registry.register_tool(_OkTool())
            self.tool_executor = ToolExecutor(
                registry, SecurityManager(LocalWorkspace(), capability_bag=None)
            )

        async def arun(self, user_input, *, resume=False):
            bag = _bag(self)
            assert bag is not None
            assert bag.allows_tool("simple_calculator")
            assert not bag.allows_tool("shell")
            return "ok"

    parent = CapabilityBag.from_grants(tools=["simple_calculator", "shell"])
    child = CapabilityBag.from_grants(tools=["simple_calculator"])
    worker = _Calc()
    tool = WorkerAgentTool(
        worker,
        name="calc_worker",
        description="calc",
        parent_bag=parent,
        worker_bag=child,
    )
    result = asyncio.run(
        tool.acall(WorkerSubtaskInput(subtask="2+2"), call_context(tool))
    )
    assert isinstance(result, WorkerSummaryResult)
    assert result.summary == "ok"
    assert _bag(worker) is None


def test_attenuation_does_not_mutate_shared_parent_security_manager():
    """Regression: child bag install must not rewrite the parent's grants."""
    from fairlib.core.capability_bag import CapabilityBag
    from fairlib.core.interfaces.tools import AbstractTool
    from fairlib.core.security_manager import SecurityManager
    from fairlib.core.tool_executor import ToolExecutor
    from fairlib.core.tool_registry import ToolRegistry
    from fairlib.core.types import StringInput, TextResult
    from fairlib.modules.agent.worker_manager import _propagate_security_manager
    from fairlib.modules.security.local_workspace import LocalWorkspace

    class _OkTool(AbstractTool):
        name = "echo"
        description = "echo"
        input_schema = StringInput
        output_schema = TextResult
        side_effect = SideEffect.READ_ONLY

        async def acall(self, tool_input, context: ToolCallContext):
            return TextResult(result=tool_input.input)

    class _Worker(AbstractAgent):
        def __init__(self):
            registry = ToolRegistry()
            registry.register_tool(_OkTool())
            self.tool_executor = ToolExecutor(registry, None)
            self.seen_bag = None

        async def arun(self, user_input, *, resume=False):
            self.seen_bag = _bag(self)
            return "ok"

    parent = CapabilityBag.from_grants(tools=["echo", "shell", "researcher"])
    child = CapabilityBag.from_grants(tools=["echo"])
    parent_sm = SecurityManager(LocalWorkspace(), capability_bag=parent)
    worker = _Worker()
    tool = WorkerAgentTool(
        worker,
        name="researcher",
        description="d",
        parent_bag=parent,
        worker_bag=child,
    )
    _propagate_security_manager([tool], parent_sm)
    assert worker.tool_executor is not None
    assert worker.tool_executor.security_manager is not parent_sm
    result = asyncio.run(
        tool.acall(WorkerSubtaskInput(subtask="x"), call_context(tool))
    )
    assert isinstance(result, WorkerSummaryResult)
    assert result.summary == "ok"
    assert worker.seen_bag is not None
    assert worker.seen_bag.tools == frozenset({"echo"})
    parent_bag = parent_sm.get_capability_bag()
    assert parent_bag is not None and parent_bag.tools == parent.tools


def test_default_requested_bag_empty_paths_hosts_and_worker_model():
    from fairlib.core.capability_bag import CapabilityBag
    from fairlib.core.errors import CapabilityAttenuationError
    from fairlib.core.interfaces.tools import AbstractTool
    from fairlib.core.security_manager import SecurityManager
    from fairlib.core.tool_executor import ToolExecutor
    from fairlib.core.tool_registry import ToolRegistry
    from fairlib.core.types import (
        ModelDescription,
        StringInput,
        TextResult,
    )
    from fairlib.modules.security.local_workspace import LocalWorkspace

    class _Echo(AbstractTool):
        name = "echo"
        description = "echo"
        input_schema = StringInput
        output_schema = TextResult
        side_effect = SideEffect.READ_ONLY

        async def acall(self, tool_input, context: ToolCallContext):
            return TextResult(result=tool_input.input)

    def _stub_llm() -> ChatModel:
        return ChatModel(
            FakeAdapter(
                "ok",
                capabilities=fake_capabilities(streaming=False),
                description=ModelDescription("stub", "worker-model", "test", {}),
            )
        )

    class _Worker(AbstractAgent):
        def __init__(self, llm=None):
            registry = ToolRegistry()
            registry.register_tool(_Echo())
            self.tool_executor = ToolExecutor(
                registry, SecurityManager(LocalWorkspace(), capability_bag=None)
            )
            self.llm = llm
            self.child = None

        async def arun(self, user_input, *, resume=False):
            self.child = _bag(self)
            return "ok"

    parent = CapabilityBag.from_grants(
        tools=["echo", "shell"],
        path_prefixes=["/tmp"],
        hosts=["example.com"],
        models=["worker-model"],
    )
    # No LLM: paths/hosts/models stay empty.
    worker = _Worker()
    tool = WorkerAgentTool(
        worker,
        name="w",
        description="d",
        parent_bag=parent,
    )
    asyncio.run(tool.acall(WorkerSubtaskInput(subtask="x"), call_context(tool)))
    assert worker.child is not None
    assert worker.child.path_prefixes == frozenset()
    assert worker.child.hosts == frozenset()
    assert worker.child.models == frozenset()
    assert worker.child.tools == frozenset({"echo"})

    # With LLM: default request includes the worker model id.
    worker2 = _Worker(llm=_stub_llm())
    tool2 = WorkerAgentTool(
        worker2,
        name="w2",
        description="d",
        parent_bag=parent,
    )
    asyncio.run(tool2.acall(WorkerSubtaskInput(subtask="x"), call_context(tool2)))
    assert worker2.child is not None
    assert worker2.child.models == frozenset({"worker-model"})
    assert worker2.child.path_prefixes == frozenset()
    assert worker2.child.hosts == frozenset()

    # Parent missing the worker model: attenuation raises at spawn.
    parent_no_model = CapabilityBag.from_grants(tools=["echo"], models=["other"])
    worker3 = _Worker(llm=_stub_llm())
    tool3 = WorkerAgentTool(
        worker3,
        name="w3",
        description="d",
        parent_bag=parent_no_model,
    )
    with pytest.raises(CapabilityAttenuationError):
        asyncio.run(tool3.acall(WorkerSubtaskInput(subtask="x"), call_context(tool3)))


def test_summary_post_failure_still_returns_result(caplog):
    import logging

    from fairlib.core.interfaces.communicator import AbstractCommunicator

    class _BoomComm(AbstractCommunicator):
        async def aregister_agent(self, agent_id):
            return None

        async def asend_message(self, recipient_agent_id, message):
            raise ConnectionError("down")

        async def areceive_message(self, agent_id):
            return None

        async def abroadcast(self, message, *, sender_id):
            raise ConnectionError("down")

    tool = _wired(_tool(), _BoomComm())
    with caplog.at_level(logging.ERROR):
        result = asyncio.run(
            tool.acall(WorkerSubtaskInput(subtask="x"), call_context(tool))
        )
    assert isinstance(result, WorkerSummaryResult)
    assert result.summary == "echo:x"
    assert "summary post failed" in caplog.text


class _RecordsRegistrations(MinimalCommunicator):
    """The least a communicator is, noting each id it is asked to register."""

    def __init__(self) -> None:
        super().__init__()
        self.registered = []

    async def aregister_agent(self, agent_id):
        self.registered.append(agent_id)
        await super().aregister_agent(agent_id)


def test_a_build_only_wires_and_registers_nobody():
    """Registration runs at the first delegation, since a build cannot await.

    A build reaches a communicator only through its contract, so a sync member
    the contract does not declare goes uncalled.
    """

    class _HasASyncRegister(_RecordsRegistrations):
        def register_agent(self, agent_id):
            self.registered.append(agent_id)

    comm = _HasASyncRegister()
    tool = _wired(_tool(), comm)
    assert tool.communicator is comm
    assert comm.registered == []


def test_a_delegation_registers_the_delegator_and_the_worker_before_the_worker_runs():
    comm = _RecordsRegistrations()
    seen_by_the_worker = []

    class _Sees(AbstractAgent):
        async def arun(self, user_input, *, resume=False):
            seen_by_the_worker.extend(comm.registered)
            return "done"

    tool = _wired(_tool(_Sees()), comm)
    asyncio.run(tool.acall(WorkerSubtaskInput(subtask="x"), call_context(tool)))
    assert seen_by_the_worker == ["manager", "echo_worker"]


def test_every_delegation_registers_again_and_a_waiting_summary_survives_it():
    """Registering is idempotent by contract, so the tool holds no flag."""
    comm = _RecordsRegistrations()
    tool = _wired(_tool(), comm)
    asyncio.run(tool.acall(WorkerSubtaskInput(subtask="one"), call_context(tool)))
    asyncio.run(tool.acall(WorkerSubtaskInput(subtask="two"), call_context(tool)))
    assert comm.registered == ["manager", "echo_worker"] * 2
    first = asyncio.run(comm.areceive_message("manager"))
    second = asyncio.run(comm.areceive_message("manager"))
    assert first is not None and second is not None
    assert (first.text, second.text) == ("echo:one", "echo:two")


def test_a_reply_to_the_summary_sender_reaches_a_worker_with_a_declared_id():
    """The id a summary names as its sender is the id the worker is registered under."""
    from fairlib.core.message import Message

    class _Declares(_EchoWorker):
        agent_id = "analyst-7"

    comm = _RecordsRegistrations()
    tool = _wired(_tool(_Declares()), comm)
    asyncio.run(tool.acall(WorkerSubtaskInput(subtask="x"), call_context(tool)))
    assert comm.registered == ["manager", "analyst-7"]

    summary = asyncio.run(comm.areceive_message("manager"))
    assert summary is not None
    asyncio.run(comm.asend_message(summary.metadata["sender_id"], Message.user("more")))
    reply = asyncio.run(comm.areceive_message("analyst-7"))
    assert reply is not None and reply.text == "more"


def test_a_failed_registration_never_discards_the_delegation(caplog):
    """Registration is observability like the summary post, so the worker still runs."""
    import logging

    class _RegistrationDown(_RecordsRegistrations):
        async def aregister_agent(self, agent_id):
            raise ConnectionError("down")

    tool = _wired(_tool(), _RegistrationDown())
    with caplog.at_level(logging.ERROR):
        result = asyncio.run(
            tool.acall(WorkerSubtaskInput(subtask="x"), call_context(tool))
        )
    assert isinstance(result, WorkerSummaryResult)
    assert result.summary == "echo:x"
    assert "registration failed" in caplog.text


def test_a_tool_with_no_communicator_registers_nothing_and_answers():
    tool = _tool()
    assert tool.communicator is None
    result = asyncio.run(
        tool.acall(WorkerSubtaskInput(subtask="x"), call_context(tool))
    )
    assert isinstance(result, WorkerSummaryResult)
    assert result.summary == "echo:x"


def test_build_worker_manager_does_not_mutate_caller_security_manager():
    from fairlib.core.capability_bag import CapabilityBag
    from fairlib.core.security_manager import SecurityManager
    from fairlib.modules.agent.worker_manager import build_worker_manager
    from fairlib.modules.security.local_workspace import LocalWorkspace

    llm = ChatModel(ScriptedAdapter([]))
    bag = CapabilityBag.from_grants(tools=["echo_worker"])
    security = SecurityManager(LocalWorkspace())
    assert security.get_capability_bag() is None
    manager = build_worker_manager(
        llm,
        [_tool(side_effect=SideEffect.READ_ONLY)],
        security_manager=security,
        capability_bag=bag,
    )
    assert security.get_capability_bag() is None
    assert _bag(manager) == bag
    assert manager.tool_executor.security_manager is not security


def test_bare_baseagent_model_attenuation_binds_ambient_scope():
    """Bare AbstractAgent workers must run under the child model bag."""
    from fairlib.core.capability_bag import CapabilityBag
    from fairlib.core.errors import CapabilityDeniedError
    from fairlib.core.message import Message
    from fairlib.core.security_context import security_manager_scope
    from fairlib.core.security_manager import SecurityManager
    from fairlib.core.types import ModelDescription
    from fairlib.modules.security.local_workspace import LocalWorkspace

    def _stub_llm(model_name: str) -> ChatModel:
        return ChatModel(
            FakeAdapter(
                f"ok from {model_name}",
                capabilities=fake_capabilities(streaming=False),
                description=ModelDescription("stub", model_name, "test", {}),
            )
        )

    class BareWorker(AbstractAgent):
        def __init__(self, llm):
            self.llm = llm

        async def arun(self, user_input, *, resume=False):
            assert self.llm is not None
            msg = await self.llm.ainvoke([Message.user(str(user_input))])
            return msg.text

    parent = CapabilityBag.from_grants(models=["model-A", "model-B"])
    parent_mgr = SecurityManager(LocalWorkspace(), capability_bag=parent)
    worker = BareWorker(_stub_llm("model-B"))
    tool = WorkerAgentTool(
        worker,
        name="bare",
        description="bare",
        parent_bag=parent,
        worker_bag=CapabilityBag.from_grants(models=["model-A"]),
    )
    assert _child_bag(tool).models == frozenset({"model-A"})
    with security_manager_scope(parent_mgr):
        with pytest.raises(CapabilityDeniedError) as exc_info:
            asyncio.run(
                tool.acall(WorkerSubtaskInput(subtask="hi"), call_context(tool))
            )
    assert exc_info.value.grant_kind == "model"
    assert exc_info.value.resource == "model-B"


def test_nested_worker_cannot_recover_tool_absent_from_delegator():
    """Grandchild must not obtain a tool the intermediate worker never held."""
    from fairlib.core.capability_bag import CapabilityBag
    from fairlib.core.errors import CapabilityAttenuationError
    from fairlib.core.interfaces.tools import AbstractTool
    from fairlib.core.security_manager import SecurityManager
    from fairlib.core.tool_executor import ToolExecutor
    from fairlib.core.tool_registry import ToolRegistry
    from fairlib.core.types import StringInput, TextResult
    from fairlib.modules.agent.worker_manager import _wire_isolation, _worker_ceilings
    from fairlib.modules.security.local_workspace import LocalWorkspace

    class _Shell(AbstractTool):
        name = "shell"
        description = "shell"
        input_schema = StringInput
        output_schema = TextResult
        side_effect = SideEffect.EXTERNAL

        async def acall(self, tool_input, context: ToolCallContext):
            return TextResult(result="ran")

    class _InnerWorker(AbstractAgent):
        def __init__(self):
            registry = ToolRegistry()
            registry.register_tool(_Shell())
            self.tool_executor = ToolExecutor(
                registry, SecurityManager(LocalWorkspace(), capability_bag=None)
            )

        async def arun(self, user_input, *, resume=False):
            return "inner"

    class _MidWorker(AbstractAgent):
        def __init__(self, nested_tool: WorkerAgentTool):
            registry = ToolRegistry()
            registry.register_tool(nested_tool)
            self.tool_executor = ToolExecutor(
                registry, SecurityManager(LocalWorkspace(), capability_bag=None)
            )

        async def arun(self, user_input, *, resume=False):
            return "mid"

    parent = CapabilityBag.from_grants(tools=["researcher", "shell", "echo"])
    inner = WorkerAgentTool(
        _InnerWorker(),
        name="file_worker",
        description="has shell in registry",
        side_effect=SideEffect.READ_ONLY,
    )
    mid = WorkerAgentTool(
        _MidWorker(inner),
        name="researcher",
        description="no shell in own registry",
        side_effect=SideEffect.READ_ONLY,
        parent_bag=parent,
    )
    _wire_isolation(_worker_ceilings([mid], parent, "mgr"), communicator=None)
    assert "shell" not in _child_bag(mid).tools
    assert inner.parent_bag is not None
    assert "shell" not in inner.parent_bag.tools
    inner.worker_bag = CapabilityBag.from_grants(tools=["shell"])
    with pytest.raises(CapabilityAttenuationError):
        asyncio.run(inner.acall(WorkerSubtaskInput(subtask="x"), call_context(inner)))


class _NoSubtaskInput(BaseModel):
    note: str = "context only"


@pytest.mark.parametrize(
    "compose_task, tool_input",
    [(None, _NoSubtaskInput()), (lambda request: 7, WorkerSubtaskInput(subtask="x"))],
)
def test_a_task_text_that_is_not_a_str_is_a_typed_failure(compose_task, tool_input):
    """The task is subtask, or what compose_task makes of the input; it must be a str."""
    tool = _tool(compose_task=compose_task)
    with pytest.raises(ToolInvocationError) as raised:
        asyncio.run(tool.acall(tool_input, call_context(tool)))

    assert raised.value.tool_name == "echo_worker"


@pytest.mark.parametrize("compose_task", ["text", 3])
def test_a_compose_task_that_is_not_callable_is_refused(compose_task):
    with pytest.raises(ConfigurationError, match="compose_task"):
        _tool(compose_task=compose_task)


def test_a_run_s_generation_options_reach_a_delegated_worker_of_any_agent_type():
    """The worker is a bare AbstractAgent that names no options; its model still carries them."""
    from fairlib.core.message import FinalAnswer, Message, Thought, ToolCallBatch
    from fairlib.modules.agent.simple_agent import SimpleAgent
    from tests.modules.agent.test_simple_agent_abstract import _FakePlanner

    worker_adapter = FakeAdapter("ready.")
    worker_model = ChatModel(worker_adapter)

    class _ModelWorker(AbstractAgent):
        async def arun(self, user_input, *, resume=False):
            assert isinstance(user_input, str)
            reply = await worker_model.ainvoke([Message.user(user_input)])
            return reply.text

    registry = ToolRegistry()
    registry.register_tool(
        WorkerAgentTool(
            _ModelWorker(), name="model_worker", description="Asks a model."
        )
    )
    manager = SimpleAgent(
        llm=ChatModel(ScriptedAdapter([])),
        planner=_FakePlanner(
            [
                ToolCallBatch(
                    thought=Thought(text="delegate"),
                    actions=(
                        Action(
                            tool_name="model_worker", tool_input={"subtask": "hello"}
                        ),
                    ),
                ),
                FinalAnswer(text="done"),
            ]
        ),
        tool_executor=ToolExecutor(registry),
    )
    assert asyncio.run(manager.arun("go", generation_options={"seed": 11})) == "done"
    assert dict(worker_adapter.requests[-1].options) == {"seed": 11}


def test_a_fresh_child_manager_publishes_on_the_worker_executor_bus(
    monkeypatch, isolation_unsupported
):
    """With no manager to copy, the delegation's child manager emits on the worker's bus."""
    from fairlib.core.capability_bag import CapabilityBag
    from fairlib.core.errors import SandboxUnavailableError
    from fairlib.core.event_bus import AgentEventBus
    from fairlib.core.events import BoundedRunEvent
    from fairlib.core.sandbox import IsolationLevel
    from fairlib.modules.agent import worker_tool

    # The fresh manager stands on the host's workspace; this one reaches no
    # isolated level, so the probe's isolated run is refused before any child.
    monkeypatch.setattr(
        worker_tool, "_HOST_WORKSPACE", isolation_unsupported.workspace()
    )

    bus = AgentEventBus()
    seen = []
    bus.subscribe(BoundedRunEvent, seen.append)

    class _Prober(AbstractAgent):
        def __init__(self):
            self.tool_executor = ToolExecutor(ToolRegistry(), None, events=bus)

        async def arun(self, user_input, *, resume=False):
            assert self.tool_executor is not None
            manager = self.tool_executor.security_manager
            assert manager is not None
            with pytest.raises(SandboxUnavailableError):
                await manager.arun_bounded(
                    "fairlib.modules.security.sandbox_selftest:echo",
                    {"value": 1},
                    required=IsolationLevel.ISOLATED,
                )
            return "probed"

    tool = WorkerAgentTool(
        _Prober(),
        name="prober",
        description="probes",
        parent_bag=CapabilityBag.from_grants(tools=["prober"]),
    )
    result = asyncio.run(
        tool.acall(WorkerSubtaskInput(subtask="probe"), call_context(tool))
    )
    assert isinstance(result, WorkerSummaryResult)
    assert result.summary == "probed"
    assert [event.outcome for event in seen] == [BoundedRunEvent.Outcome.REFUSED]


def test_a_worker_bag_with_no_parent_bag_is_refused_at_the_end_of_wiring():
    """A top-level worker_bag that wiring would leave with no parent bag is refused."""
    from fairlib.core.capability_bag import CapabilityBag
    from fairlib.modules.agent.worker_manager import build_worker_manager

    tool = _tool(worker_bag=CapabilityBag.from_grants(tools=["x"]))
    with pytest.raises(ConfigurationError, match="echo_worker"):
        build_worker_manager(ChatModel(ScriptedAdapter([])), [tool])
    assert tool.parent_bag is None


def test_a_worker_bag_with_no_parent_bag_is_refused_for_a_nested_worker():
    """A nested worker_bag whose delegator installs no bag is refused by name."""
    from fairlib.core.capability_bag import CapabilityBag
    from fairlib.modules.agent.worker_manager import build_worker_manager

    inner = _tool(
        name="inner_worker", worker_bag=CapabilityBag.from_grants(tools=["x"])
    )

    class _Mid(AbstractAgent):
        def __init__(self):
            registry = ToolRegistry()
            registry.register_tool(inner)
            self.tool_executor = ToolExecutor(registry)

        async def arun(self, user_input, *, resume=False):
            return "mid"

    mid = _tool(_Mid(), name="mid_worker")
    with pytest.raises(ConfigurationError, match="inner_worker"):
        build_worker_manager(ChatModel(ScriptedAdapter([])), [mid])
    assert inner.parent_bag is None and mid.parent_bag is None


def test_a_worker_bag_with_no_parent_bag_is_refused_at_delegation():
    """A tool used outside the helper refuses to run its worker unscoped."""
    from fairlib.core.capability_bag import CapabilityBag

    worker = _EchoWorker()
    tool = _tool(worker, worker_bag=CapabilityBag.from_grants(tools=["x"]))
    with pytest.raises(ConfigurationError, match="echo_worker"):
        asyncio.run(tool.acall(WorkerSubtaskInput(subtask="x"), call_context(tool)))
    assert worker.seen == []


def test_a_nested_worker_is_stamped_with_its_delegators_id():
    """A nested tool posts its summary to the tool that delegates to it."""
    from fairlib.modules.agent.worker_manager import build_worker_manager
    from fairlib.modules.communication.in_memory_communicator import (
        InMemoryCommunicator,
    )

    inner = _tool(name="inner_worker")

    class _Mid(AbstractAgent):
        def __init__(self):
            registry = ToolRegistry()
            registry.register_tool(inner)
            self.tool_executor = ToolExecutor(registry)

        async def arun(self, user_input, *, resume=False):
            return "mid"

    mid = _tool(_Mid(), name="mid_worker")
    team = InMemoryCommunicator()
    build_worker_manager(
        ChatModel(ScriptedAdapter([])),
        [mid],
        communicator=team,
        parent_agent_id="chief",
    )
    assert (mid.communicator, mid.parent_agent_id) == (team, "chief")
    assert (inner.communicator, inner.parent_agent_id) == (team, "mid_worker")


def test_a_build_stamps_over_a_hand_set_communicator_and_delegator_id():
    """The build is the one place a tool's summary wiring comes from."""
    from fairlib.modules.agent.worker_manager import build_worker_manager
    from fairlib.modules.communication.in_memory_communicator import (
        InMemoryCommunicator,
    )

    tool = _tool()
    tool.communicator = InMemoryCommunicator()
    tool.parent_agent_id = "elsewhere"
    team = InMemoryCommunicator()
    build_worker_manager(
        ChatModel(ScriptedAdapter([])),
        [tool],
        communicator=team,
        parent_agent_id="boss",
    )
    assert (tool.communicator, tool.parent_agent_id) == (team, "boss")


@pytest.mark.parametrize(
    ("first_wired", "second_wired"),
    [("first", "other"), ("first", None), (None, "other")],
)
def test_a_tool_wired_by_an_earlier_build_is_refused_by_another_communicator(
    first_wired, second_wired
):
    """A second build on another communicator is refused and stamps nothing."""
    from fairlib.modules.agent.worker_manager import build_worker_manager
    from fairlib.modules.communication.in_memory_communicator import (
        InMemoryCommunicator,
    )

    tool = _tool()
    first = InMemoryCommunicator()
    other = InMemoryCommunicator()
    pick = {"first": first, "other": other, None: None}
    build_worker_manager(
        ChatModel(ScriptedAdapter([])), [tool], communicator=pick[first_wired]
    )
    with pytest.raises(ConfigurationError, match="echo_worker") as refused:
        build_worker_manager(
            ChatModel(ScriptedAdapter([])),
            [tool],
            communicator=pick[second_wired],
            parent_agent_id="chief",
        )
    assert "own WorkerAgentTool instance" in str(refused.value)
    assert (tool.communicator, tool.parent_agent_id) == (pick[first_wired], "manager")
    assert asyncio.run(other.areceive_message("chief")) is None


def test_a_later_build_on_the_same_communicator_restamps_the_delegator_id():
    """The same communicator with a new delegator id is accepted, latest id wins."""
    from fairlib.modules.agent.worker_manager import build_worker_manager
    from fairlib.modules.communication.in_memory_communicator import (
        InMemoryCommunicator,
    )

    tool = _tool()
    team = InMemoryCommunicator()
    build_worker_manager(ChatModel(ScriptedAdapter([])), [tool], communicator=team)
    assert (tool.communicator, tool.parent_agent_id) == (team, "manager")
    build_worker_manager(
        ChatModel(ScriptedAdapter([])),
        [tool],
        communicator=team,
        parent_agent_id="chief",
    )
    assert (tool.communicator, tool.parent_agent_id) == (team, "chief")


def test_the_same_wiring_built_again_is_accepted():
    """Building a tool again with the same communicator and id is allowed."""
    from fairlib.modules.agent.worker_manager import build_worker_manager
    from fairlib.modules.communication.in_memory_communicator import (
        InMemoryCommunicator,
    )

    tool = _tool()
    team = InMemoryCommunicator()
    for _ in range(2):
        build_worker_manager(
            ChatModel(ScriptedAdapter([])),
            [tool],
            communicator=team,
            parent_agent_id="chief",
        )
    assert (tool.communicator, tool.parent_agent_id) == (team, "chief")
    unwired = _tool(name="plain_worker")
    for _ in range(2):
        build_worker_manager(ChatModel(ScriptedAdapter([])), [unwired])
    assert (unwired.communicator, unwired.parent_agent_id) == (None, "manager")


# A worker whose tools come from a source has no default child bag.


class _ListsNothing(ToolSource):
    id = "lists_nothing"

    async def tools(self, context):
        return ()


def _source_fed_worker():
    registry = ToolRegistry()
    registry.add_source(_ListsNothing())
    worker = _EchoWorker()
    worker.tool_executor = ToolExecutor(registry)
    return worker


def test_a_source_fed_worker_under_a_parent_bag_is_refused_with_no_worker_bag():
    """Nobody has read the tools the default bag would be computed from."""
    from fairlib.core.capability_bag import CapabilityBag

    worker = _source_fed_worker()
    tool = _tool(worker, parent_bag=CapabilityBag.from_grants(tools=["x"]))
    with pytest.raises(ConfigurationError, match="worker_bag"):
        tool.effective_child_bag()
    with pytest.raises(ConfigurationError, match="echo_worker"):
        asyncio.run(tool.acall(WorkerSubtaskInput(subtask="x"), call_context(tool)))
    assert worker.seen == []


def test_a_source_fed_worker_takes_an_explicit_worker_bag_under_its_parent():
    from fairlib.core.capability_bag import CapabilityBag
    from fairlib.core.errors import CapabilityAttenuationError

    parent = CapabilityBag.from_grants(tools=["x", "y"])
    named = CapabilityBag.from_grants(tools=["x"])
    tool = _tool(_source_fed_worker(), parent_bag=parent, worker_bag=named)
    assert _child_bag(tool).tools == frozenset({"x"})
    wider = CapabilityBag.from_grants(tools=["z"])
    tool = _tool(_source_fed_worker(), parent_bag=parent, worker_bag=wider)
    with pytest.raises(CapabilityAttenuationError):
        tool.effective_child_bag()


def test_a_source_fed_worker_under_no_bag_is_not_refused():
    worker = _source_fed_worker()
    tool = _tool(worker)
    assert tool.effective_child_bag() is None
    asyncio.run(tool.acall(WorkerSubtaskInput(subtask="x"), call_context(tool)))
    assert worker.seen == ["x"]


def test_a_worker_with_registered_tools_keeps_its_computed_default_bag():
    from fairlib.core.capability_bag import CapabilityBag
    from fairlib.modules.action.tools.builtin_tools.simple_calculator import (
        SimpleCalculatorTool,
    )

    registry = ToolRegistry()
    registry.register_tool(SimpleCalculatorTool())
    worker = _EchoWorker()
    worker.tool_executor = ToolExecutor(registry)
    parent = CapabilityBag.from_grants(tools=["simple_calculator", "other"])
    tool = _tool(worker, parent_bag=parent)
    assert _child_bag(tool).tools == frozenset({"simple_calculator"})


def test_a_build_under_a_bag_refuses_a_source_fed_worker_with_no_worker_bag():
    """The team is refused while it is wired, not at the model's first delegation."""
    from fairlib.core.capability_bag import CapabilityBag
    from fairlib.modules.agent.worker_manager import build_worker_manager

    tool = _tool(_source_fed_worker())
    bag = CapabilityBag.from_grants(tools=["x"])
    with pytest.raises(ConfigurationError, match="worker_bag"):
        build_worker_manager(ChatModel(ScriptedAdapter([])), [tool], capability_bag=bag)
    assert tool.parent_bag is None


def test_a_build_under_a_bag_takes_a_source_fed_worker_with_a_worker_bag():
    from fairlib.core.capability_bag import CapabilityBag
    from fairlib.modules.agent.worker_manager import build_worker_manager

    bag = CapabilityBag.from_grants(tools=["x", "y"])
    tool = _tool(
        _source_fed_worker(), worker_bag=CapabilityBag.from_grants(tools=["x"])
    )
    build_worker_manager(ChatModel(ScriptedAdapter([])), [tool], capability_bag=bag)
    assert tool.parent_bag == bag
    assert _child_bag(tool).tools == frozenset({"x"})


def test_a_build_with_no_bag_takes_a_source_fed_worker():
    from fairlib.modules.agent.worker_manager import build_worker_manager

    tool = _tool(_source_fed_worker())
    build_worker_manager(ChatModel(ScriptedAdapter([])), [tool])
    assert tool.effective_child_bag() is None


def test_the_delegation_lock_holds_across_event_loops():
    # One worker agent outlives an event loop: delegations contended on a
    # second loop wait on a lock of that loop, never one bound to the first.
    class _SlowWorker(AbstractAgent):
        def __init__(self):
            self.in_flight = 0
            self.max_in_flight = 0

        async def arun(self, user_input, *, resume=False):
            self.in_flight += 1
            self.max_in_flight = max(self.max_in_flight, self.in_flight)
            await asyncio.sleep(0.02)
            self.in_flight -= 1
            return f"done:{user_input}"

    worker = _SlowWorker()
    tool = _tool(worker, name="across_loops")

    async def contended():
        await asyncio.wait_for(
            asyncio.gather(
                *(
                    tool.acall(WorkerSubtaskInput(subtask=text), call_context(tool))
                    for text in ("one", "two", "three")
                )
            ),
            10,
        )

    for _ in range(3):
        asyncio.run(contended())
    assert worker.max_in_flight == 1


# The worker's declared members are checked by type where the tool reads them.


class _DeclaresMembers(AbstractAgent):
    """A worker whose declared tool_executor and llm a row sets to any value."""

    def __init__(self, *, tool_executor=None, llm=None):
        self.tool_executor = tool_executor
        self.llm = llm
        self.seen = []

    async def arun(self, user_input, *, resume=False):
        self.seen.append(user_input)
        return "done"


class _ClaimsToolExecutor:
    """Says it is a ToolExecutor through __class__."""

    @property
    def __class__(self):  # pyright: ignore[reportIncompatibleMethodOverride]
        return ToolExecutor


@pytest.mark.parametrize(
    ("value", "shown"),
    [
        (ToolRegistry(), "ToolRegistry"),
        (object(), "object"),
        (_ClaimsToolExecutor(), "_ClaimsToolExecutor"),
    ],
    ids=["registry", "object", "claims_executor"],
)
def test_a_worker_executor_of_another_type_is_refused_at_construction(value, shown):
    with pytest.raises(ConfigurationError) as refused:
        _tool(_DeclaresMembers(tool_executor=value))
    assert f"_DeclaresMembers.tool_executor takes a ToolExecutor; got {shown}." in str(
        refused.value
    )


@pytest.mark.parametrize(
    ("value", "shown"),
    [(FakeAdapter("a reply"), "FakeAdapter"), (object(), "object")],
)
def test_a_worker_model_of_another_type_is_refused_at_construction(value, shown):
    with pytest.raises(ConfigurationError) as refused:
        _tool(_DeclaresMembers(llm=value))
    assert f"_DeclaresMembers.llm takes a ChatModel; got {shown}" in str(refused.value)


def test_a_worker_with_no_executor_and_no_model_is_taken():
    worker = _DeclaresMembers()
    tool = _tool(worker)
    asyncio.run(tool.acall(WorkerSubtaskInput(subtask="x"), call_context(tool)))
    assert worker.seen == ["x"]


def test_an_executor_swapped_after_construction_is_refused_where_it_is_read():
    """The members are plain attributes, so each read checks the type again."""
    from fairlib.core.capability_bag import CapabilityBag

    worker = _DeclaresMembers(tool_executor=ToolExecutor(ToolRegistry()))
    tool = _tool(worker, parent_bag=CapabilityBag.from_grants(tools=["x"]))
    worker.tool_executor = ToolRegistry()  # pyright: ignore[reportAttributeAccessIssue]
    with pytest.raises(ConfigurationError, match="got ToolRegistry"):
        tool.effective_child_bag()
    with pytest.raises(ConfigurationError, match="got ToolRegistry"):
        asyncio.run(tool.acall(WorkerSubtaskInput(subtask="x"), call_context(tool)))
    assert worker.seen == []


def test_a_failed_bag_restore_still_ends_the_delegation_chain():
    """The chain and the hold close even when restoring the worker raises."""
    from fairlib.core.capability_bag import CapabilityBag

    executor = ToolExecutor(ToolRegistry())

    class _Swapping(_DeclaresMembers):
        async def arun(self, user_input, *, resume=False):
            self.seen.append(user_input)
            if len(self.seen) == 1:
                self.tool_executor = ToolRegistry()  # pyright: ignore[reportAttributeAccessIssue]
            return "done"

    worker = _Swapping(tool_executor=executor)
    tool = _tool(worker, parent_bag=CapabilityBag.from_grants(tools=["x"]))

    async def _run():
        with pytest.raises(ConfigurationError, match="got ToolRegistry"):
            await tool.acall(WorkerSubtaskInput(subtask="a"), call_context(tool))
        worker.tool_executor = executor
        return await asyncio.wait_for(
            tool.acall(WorkerSubtaskInput(subtask="b"), call_context(tool)), 5
        )

    assert asyncio.run(_run()).render() == "done"
    assert worker.seen == ["a", "b"]


def test_a_model_swapped_after_construction_is_refused_where_it_is_read():
    from fairlib.core.capability_bag import CapabilityBag

    worker = _DeclaresMembers(llm=ChatModel(ScriptedAdapter([])))
    tool = _tool(worker, parent_bag=CapabilityBag.from_grants(tools=["x"]))
    worker.llm = FakeAdapter("a reply")  # pyright: ignore[reportAttributeAccessIssue]
    with pytest.raises(ConfigurationError, match="wrap it, as ChatModel"):
        tool.effective_child_bag()


class _ClaimsStr:
    """Says it is a str through __class__, and has no str methods."""

    @property
    def __class__(self):  # pyright: ignore[reportIncompatibleMethodOverride]
        return str


def test_an_answer_that_only_claims_to_be_a_str_is_refused_naming_its_type():
    class _Answers(AbstractAgent):
        async def arun(self, user_input, *, resume=False):  # pyright: ignore[reportIncompatibleMethodOverride]
            return _ClaimsStr()

    tool = _tool(_Answers())
    with pytest.raises(ToolInvocationError) as refused:
        asyncio.run(tool.acall(WorkerSubtaskInput(subtask="x"), call_context(tool)))
    assert "returned _ClaimsStr from arun" in str(refused.value)


class _BlankThatLies(str):
    """A blank str whose strip and str say it holds text."""

    def strip(self, chars=None):
        return "text"

    def __str__(self):
        return "text"


def test_an_answer_is_read_as_its_plain_text():
    """A str subclass cannot pass a blank answer off as one with text."""

    class _Answers(AbstractAgent):
        async def arun(self, user_input, *, resume=False):
            return _BlankThatLies("   ")

    tool = _tool(_Answers())
    with pytest.raises(ToolInvocationError, match="empty final answer"):
        asyncio.run(tool.acall(WorkerSubtaskInput(subtask="x"), call_context(tool)))


def test_a_custom_workers_nested_workers_are_found_through_its_executor():
    """A team's security manager reaches a worker nested under a custom agent."""
    from fairlib.core.security_manager import SecurityManager
    from fairlib.modules.agent.worker_manager import build_worker_manager
    from fairlib.modules.security.local_workspace import LocalWorkspace

    inner_worker = _DeclaresMembers(tool_executor=ToolExecutor(ToolRegistry()))
    inner = _tool(inner_worker, name="inner_worker")
    registry = ToolRegistry()
    registry.register_tool(inner)
    mid = _tool(_DeclaresMembers(tool_executor=ToolExecutor(registry)), name="mid")
    build_worker_manager(
        ChatModel(ScriptedAdapter([])),
        [mid],
        security_manager=SecurityManager(LocalWorkspace()),
    )
    assert inner_worker.tool_executor is not None
    assert inner_worker.tool_executor.security_manager is not None


def test_a_team_build_refuses_a_worker_executor_swapped_after_construction():
    from fairlib.core.security_manager import SecurityManager
    from fairlib.modules.agent.worker_manager import build_worker_manager
    from fairlib.modules.security.local_workspace import LocalWorkspace

    worker = _DeclaresMembers(tool_executor=ToolExecutor(ToolRegistry()))
    tool = _tool(worker)
    worker.tool_executor = ToolRegistry()  # pyright: ignore[reportAttributeAccessIssue]
    with pytest.raises(ConfigurationError) as refused:
        build_worker_manager(
            ChatModel(ScriptedAdapter([])),
            [tool],
            security_manager=SecurityManager(LocalWorkspace()),
        )
    assert (
        "_DeclaresMembers.tool_executor takes a ToolExecutor; got ToolRegistry."
        in str(refused.value)
    )


# A delegation runs the worker on a fresh log of its own, read through the
# declared session_log member, and gives the worker its own log back after.


class _LogWorker(AbstractAgent):
    """A worker that records the log each run reads and appends its request to it."""

    def __init__(self, session_log=None, *, fail=False):
        self.session_log = session_log
        self.fail = fail
        self.read = []
        self.entered = asyncio.Event()
        self.release: Optional[asyncio.Event] = None

    async def arun(self, user_input, *, resume=False):
        log = self.session_log
        self.read.append(log)
        if log is not None:
            from fairlib.core.message import Message
            from fairlib.core.session_records import Commit

            assert isinstance(user_input, str)
            await log.append([Commit("user", Message.user(user_input))])
        self.entered.set()
        if self.release is not None:
            await asyncio.wait_for(self.release.wait(), 5)
        if self.fail:
            raise ToolInvocationError("worker blew up", tool_name="inner")
        return f"done:{user_input}"


def _delegate(tool, text):
    return tool.acall(WorkerSubtaskInput(subtask=text), call_context(tool))


def test_each_delegation_runs_the_worker_on_a_fresh_log_and_restores_its_own():
    from fairlib.core.message import Message
    from fairlib.core.session_log import SessionLog
    from fairlib.core.session_records import Commit

    own = SessionLog()
    worker = _LogWorker(own)
    tool = _tool(worker)

    async def _run():
        await _delegate(tool, "a")
        await _delegate(tool, "b")

    asyncio.run(_run())
    first, second = worker.read
    assert type(first) is SessionLog and type(second) is SessionLog
    assert first is not own and second is not own and first is not second
    assert len(second.records) == 1
    (last,) = second.records
    assert isinstance(last, Commit) and isinstance(last.content, Message)
    assert last.content.text == "b"
    assert worker.session_log is own
    assert own.records == ()


def test_a_raising_delegation_gives_the_worker_its_own_log_back():
    from fairlib.core.session_log import SessionLog

    own = SessionLog()
    worker = _LogWorker(own, fail=True)
    tool = _tool(worker)
    with pytest.raises(ToolInvocationError, match="worker blew up"):
        asyncio.run(_delegate(tool, "a"))
    assert worker.read[0] is not own
    assert worker.session_log is own
    assert own.records == ()


def test_a_cancelled_delegation_gives_the_worker_its_own_log_back():
    from fairlib.core.session_log import SessionLog

    own = SessionLog()
    worker = _LogWorker(own)

    async def _run():
        worker.release = asyncio.Event()
        tool = _tool(worker)
        running = asyncio.create_task(_delegate(tool, "a"))
        await asyncio.wait_for(worker.entered.wait(), 5)
        assert worker.session_log is not own
        running.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(running, 5)

    asyncio.run(_run())
    assert worker.session_log is own
    assert own.records == ()


def test_a_delegation_waiting_for_the_worker_never_swaps_the_running_ones_log():
    """Only a delegation that held the worker gives a log back."""
    from fairlib.core.session_log import SessionLog

    own = SessionLog()
    worker = _LogWorker(own)

    async def _run():
        worker.release = asyncio.Event()
        tool = _tool(worker)
        first = asyncio.create_task(_delegate(tool, "a"))
        await asyncio.wait_for(worker.entered.wait(), 5)
        running_log = worker.session_log
        waiter = asyncio.create_task(_delegate(tool, "b"))
        for _ in range(5):
            await asyncio.sleep(0)
        waiter.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(waiter, 5)
        assert worker.session_log is running_log
        worker.release.set()
        await asyncio.wait_for(first, 5)
        assert len(worker.read) == 1
        return await asyncio.wait_for(_delegate(tool, "c"), 5)

    assert asyncio.run(_run()).render() == "done:c"
    assert len(worker.read) == 2
    assert worker.session_log is own


def test_a_raising_log_restore_still_restores_the_bag_and_frees_the_hold():
    """Giving the worker its log back and restoring its bag are separate steps."""
    from fairlib.core.capability_bag import CapabilityBag
    from fairlib.core.security_manager import SecurityManager
    from fairlib.core.session_log import SessionLog
    from fairlib.modules.security.local_workspace import LocalWorkspace

    own = SessionLog()
    prior = SecurityManager(LocalWorkspace(), capability_bag=None)

    class _RefusesItsLogBack(AbstractAgent):
        def __init__(self):
            self.tool_executor = ToolExecutor(ToolRegistry(), prior)
            self._log = own
            self.refuse = True
            self.bags = []

        @property
        def session_log(self):
            return self._log

        @session_log.setter
        def session_log(self, value):  # pyright: ignore[reportIncompatibleVariableOverride]
            if value is own and self.refuse:
                raise ConfigurationError("this worker refuses its log back")
            self._log = value

        async def arun(self, user_input, *, resume=False):
            self.bags.append(_bag(self))
            return f"done:{user_input}"

    worker = _RefusesItsLogBack()
    tool = _tool(worker, parent_bag=CapabilityBag.from_grants(tools=["x"]))

    async def _run():
        with pytest.raises(ConfigurationError, match="refuses its log back"):
            await asyncio.wait_for(_delegate(tool, "a"), 5)
        assert worker.tool_executor is not None
        restored = worker.tool_executor.security_manager
        worker.refuse = False
        # A delegation from another live loop is refused while this loop
        # still holds the worker, so it answers only once the hold is free.
        other_loop = asyncio.to_thread(asyncio.run, _delegate(tool, "b"))
        return restored, await asyncio.wait_for(other_loop, 5)

    restored, answer = asyncio.run(_run())
    assert worker.bags[0] is not None
    assert restored is prior
    assert answer.render() == "done:b"


def test_a_store_bound_worker_log_hears_nothing_from_a_delegation():
    from fairlib.conformance.partners import MinimalSessionStore
    from fairlib.core.session_log import SessionLog

    store = MinimalSessionStore()

    async def _run():
        own = await SessionLog.open(store, "worker-1")
        worker = _LogWorker(own)
        await _delegate(_tool(worker), "a")
        reopened = await SessionLog.open(store, "worker-1")
        return own, worker, reopened

    own, worker, reopened = asyncio.run(_run())
    assert worker.session_log is own
    assert reopened.records == ()
    assert len(worker.read[0].records) == 1


def test_a_worker_with_no_session_log_runs_with_none():
    worker = _LogWorker(None)
    tool = _tool(worker)
    result = asyncio.run(_delegate(tool, "a"))
    assert result.render() == "done:a"
    assert worker.read == [None]
    assert worker.session_log is None


class _ClaimsSessionLog:
    """Says it is a SessionLog through __class__."""

    @property
    def __class__(self):  # pyright: ignore[reportIncompatibleMethodOverride]
        from fairlib.core.session_log import SessionLog

        return SessionLog


@pytest.mark.parametrize(
    ("value", "shown"),
    [
        ("log", "str"),
        (object(), "object"),
        (_ClaimsSessionLog(), "_ClaimsSessionLog"),
    ],
    ids=["str", "object", "claims_log"],
)
def test_a_declared_session_log_of_another_type_is_refused_before_the_worker_runs(
    value, shown
):
    worker = _LogWorker(value)
    tool = _tool(worker)
    with pytest.raises(ConfigurationError) as refused:
        asyncio.run(_delegate(tool, "a"))
    assert f"_LogWorker.session_log takes a SessionLog; got {shown}." in str(
        refused.value
    )
    assert worker.read == []
    assert worker.session_log is value


def test_a_simple_agent_worker_publishes_a_delegation_and_keeps_its_own_log():
    """The delegation's records reach the worker's bus; its own log holds none."""
    from fairlib.conformance.partners import MinimalPlanner
    from fairlib.core.session_records import Commit
    from fairlib.modules.agent.simple_agent import SimpleAgent

    adapter = ScriptedAdapter(["ANSWER\nworked"])
    llm = ChatModel(adapter)
    worker = SimpleAgent(llm, MinimalPlanner(llm, ToolRegistry()))
    own = worker.session_log
    heard = []
    worker.events.subscribe(Commit, heard.append)
    result = asyncio.run(_delegate(_tool(worker), "do it"))
    assert result.render() == "worked"
    assert worker.session_log is own
    assert own.records == ()
    assert [record.content.text for record in heard] == ["do it", "worked"]


class _LetsAPauseOut(AbstractAgent):
    """A custom worker that lets a tool's InputRequired out of its own arun."""

    async def arun(self, user_input, *, resume=False):
        raise InputRequired([InputRequest(prompt="Which region?")], state={"k": 1})


def test_an_input_required_a_worker_lets_out_of_arun_is_a_typed_failed_delegation():
    tool = _tool(_LetsAPauseOut(), name="pauser")
    with pytest.raises(ToolInvocationError) as failed:
        asyncio.run(tool.acall(WorkerSubtaskInput(subtask="x"), call_context(tool)))
    error = failed.value
    assert type(error) is ToolInvocationError
    assert error.tool_name == "pauser"
    assert error.kind is ToolInvocationError.Kind.UNKNOWN
    assert error.refused is False
    assert error.retryable is False
    assert type(error.__cause__) is InputRequired
    assert "Which region?" not in str(error)


def test_a_workers_let_out_pause_is_a_failed_call_of_the_manager_not_its_pause():
    """The manager's executor never reads a worker's InputRequired as its own tool's pause."""
    registry = ToolRegistry()
    registry.register_tool(_tool(_LetsAPauseOut(), name="pauser"))
    executor = ToolExecutor(registry)

    (result,) = asyncio.run(
        dispatch_batch(executor, [Action("pauser", {"subtask": "task"})])
    )

    assert result.succeeded is False
    assert result.pause is None
    assert result.security_refusal is None
    assert result.error is not None
    assert result.error.kind is ToolInvocationError.Kind.UNKNOWN
    assert "nobody can be asked" in result.observation


@pytest.mark.parametrize(
    "text, ok",
    [("", False), ("saved", True)],
    ids=["its-only-call-fails", "its-call-succeeds"],
)
def test_a_worker_run_with_no_successful_tool_call_is_reported_not_ok(text, ok):
    """The manager reads that no tool result stands behind the worker's answer."""
    from fairlib.conformance.partners import MinimalPlanner, MinimalTool
    from fairlib.modules.agent.simple_agent import SimpleAgent
    from fairlib.modules.communication.in_memory_communicator import (
        InMemoryCommunicator,
    )

    call = f'CALL\n{{"tool": "minimal_echo", "input": {{"input": "{text}"}}}}'
    llm = ChatModel(ScriptedAdapter([call, "ANSWER\nThe note is saved."]))
    registry = ToolRegistry()
    registry.register_tool(MinimalTool())
    worker = SimpleAgent(llm, MinimalPlanner(llm, registry))
    comm = InMemoryCommunicator()
    result = asyncio.run(_delegate(_wired(_tool(worker, name="scribe"), comm), "save"))
    note = (
        "\n(Worker 'scribe' finished with no successful tool call, so no tool "
        "result stands behind this answer.)"
    )
    assert isinstance(result, WorkerSummaryResult)
    assert result.ok is ok
    assert result.render() == "The note is saved." + ("" if ok else note)
    summary = asyncio.run(comm.areceive_message("manager"))
    assert summary is not None and summary.metadata["ok"] is ok


class _Gated(MinimalTool):
    """Echoes after it opens an event, waits on a gate and runs an agent, each when given."""

    def __init__(self, name, *, error=None, opens=None, gate=None, nested=None):
        self.name, self._error, self._opens = name, error, opens
        self._gate, self._nested = gate, nested

    async def acall(self, tool_input, context):
        if self._opens is not None:
            self._opens.set()
        if self._gate is not None:
            await asyncio.wait_for(self._gate.wait(), 5)
        if self._nested is not None:
            await self._nested.arun("inner")
        if self._error is not None:
            raise self._error
        return await super().acall(tool_input, context)


def _calling(tool, bus=None, security=None):
    """A SimpleAgent on bus whose model calls tool once, then answers."""
    call = f'CALL\n{{"tool": "{tool.name}", "input": {{"input": "x"}}}}'
    llm = ChatModel(ScriptedAdapter([call, "ANSWER\nDone."]))
    registry = ToolRegistry()
    registry.register_tool(tool)
    executor = ToolExecutor(registry, security)
    return SimpleAgent(
        llm, MinimalPlanner(llm, registry), tool_executor=executor, events=bus
    )


class _StartsLate(AbstractAgent):
    """A worker that runs inner on its bus once gate is set, so another run starts first."""

    def __init__(self, inner, gate):
        self.inner, self.gate, self.events = inner, gate, inner.events

    async def arun(self, user_input, *, resume=False):
        await asyncio.wait_for(self.gate.wait(), 5)
        return await self.inner.arun(user_input)


_REFUSED = ToolInvocationError(
    "Refused.", tool_name="t", kind=ToolInvocationError.Kind.REFUSED, retryable=False
)


@pytest.mark.parametrize(
    "worker_error, other_error, failed",
    [
        (None, ToolInvocationError("No.", tool_name="t"), ()),
        (_REFUSED, None, (FailedCall("own", ToolInvocationError.Kind.REFUSED, False),)),
    ],
    ids=["another-run-fails", "the-worker-is-refused"],
)
def test_a_delegation_reads_only_its_worker_run_on_a_shared_bus(
    worker_error, other_error, failed
):
    """Another agent's run on the worker's bus, started inside the delegation, never sets its outcome."""
    bus = AgentEventBus()
    theirs_called, own_called, done = asyncio.Event(), asyncio.Event(), asyncio.Event()
    own = _Gated("own", error=worker_error, opens=own_called, gate=done)
    worker = _StartsLate(_calling(own, bus), theirs_called)
    theirs = _Gated("theirs", error=other_error, opens=theirs_called, gate=own_called)
    other = _calling(theirs, bus)

    async def other_run():
        await other.arun("go")
        done.set()

    async def both():
        return await asyncio.wait_for(
            asyncio.gather(_delegate(_tool(worker, name="scribe"), "go"), other_run()),
            5,
        )

    result, _ = asyncio.run(both())
    assert isinstance(result, WorkerSummaryResult)
    assert (result.failed_calls, result.ok) == (failed, not failed)


def _fails(kind):
    """A minimal_echo whose call fails with a ToolInvocationError of kind."""
    error = ToolInvocationError(
        "No.", tool_name="t", kind=ToolInvocationError.Kind[kind]
    )
    return _Gated("minimal_echo", error=error)


_DENY = SecurityManager(
    LocalWorkspace(), authorizers=[_Policy("no", [], lambda r: Deny("Not here."))]
)


@pytest.mark.parametrize(
    "tool, security, kind, retryable, note",
    [
        (
            MinimalTool(),
            _DENY,
            "REFUSED",
            False,
            "was refused calling 'minimal_echo'. A refusal does not depend on how "
            "the subtask is worded, so delegating it again is refused again.",
        ),
        (
            _fails("TIMEOUT"),
            None,
            "TIMEOUT",
            True,
            "finished with no successful tool call, and its calls failed for a "
            "reason a retry may fix, so delegating it again may succeed.",
        ),
        (
            _fails("VALIDATION"),
            None,
            "VALIDATION",
            False,
            "finished with no successful tool call, so no tool result stands "
            "behind this answer.",
        ),
    ],
    ids=["denied", "timed-out", "invalid-input"],
)
def test_a_worker_run_with_no_successful_call_names_its_failed_calls(
    tool, security, kind, retryable, note
):
    """The manager reads each failed call's kind, and a note fitting them."""
    worker = _calling(tool, security=security)
    result = asyncio.run(_delegate(_tool(worker, name="scribe"), "save"))
    expected = FailedCall("minimal_echo", ToolInvocationError.Kind[kind], retryable)
    assert isinstance(result, WorkerSummaryResult)
    assert set(result.failed_calls) == {expected}
    assert result.render() == f"Done.\n(Worker 'scribe' {note})"


def test_a_nested_run_on_the_worker_bus_is_not_the_worker_run():
    """A run the worker's tool starts on the same bus leaves the delegation's outcome alone."""
    bus = AgentEventBus()
    nested = _calling(MinimalTool(), bus)
    worker = _calling(
        _Gated("own", error=ToolInvocationError("No.", tool_name="t"), nested=nested),
        bus,
    )
    result = asyncio.run(_delegate(_tool(worker, name="scribe"), "go"))
    unknown = ToolInvocationError.Kind.UNKNOWN
    assert isinstance(result, WorkerSummaryResult)
    assert result.failed_calls == (FailedCall("own", unknown, False),)


def test_a_subscribe_that_raises_leaves_no_subscription_behind():
    """When the second subscribe raises, the first one's handle is unsubscribed."""
    bus = AgentEventBus()
    given, dropped = [], []
    subscribe, unsubscribe = bus.subscribe, bus.unsubscribe

    def once(event_type, callback):
        if given:
            raise ConfigurationError("No second subscription.")
        given.append(subscribe(event_type, callback))
        return given[-1]

    def drop(handle) -> None:
        dropped.append(handle)
        unsubscribe(handle)

    bus.subscribe = once
    bus.unsubscribe = drop
    with pytest.raises(ConfigurationError):
        asyncio.run(_delegate(_tool(_calling(MinimalTool(), bus)), "go"))
    assert len(given) == 1 and dropped == given
