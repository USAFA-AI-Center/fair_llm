# <NOT_REVIEWED>
"""Deterministic chaos-fault suite.

Seeded schedules prove circuit-breaker, timeout, checkpoint/resume, and
event-bus isolation under reproducible fault injection.
"""

import asyncio
import time
from unittest.mock import AsyncMock, MagicMock

import pytest

from fairlib import Verdict
from fairlib.chaos import (
    ChaosEventBus,
    ChaosRunAbortError,
    ChaosScenario,
    ChaosSeed,
    FaultInjector,
    FaultKind,
    get_scenario,
)
from fairlib.chaos.harness import (
    _DEFAULT_TIMEOUT_SECONDS,
    _DEGRADED_PROVIDER_OUTCOMES,
)
from fairlib.core.errors import (
    ConfigurationError,
    DegradedResponse,
    EventBusError,
    MaxStepsExceeded,
)
from fairlib.core.event_bus import AgentEventBus
from fairlib.core.events import (
    BreakerStateChangeEvent,
    ToolCallPostEvent,
    ToolCallPreEvent,
)
from fairlib.core.interfaces.tools import (
    AbstractTool,
    SideEffect,
    StringInput,
    TextResult,
    ToolOutput,
)
from fairlib.core.message import Action, FinalAnswer, Message, Thought, ToolCallBatch
from fairlib.core.session import JsonSessionStore
from fairlib.modules.action.executor import ToolExecutor
from fairlib.modules.action.tools.registry import ToolRegistry
from fairlib.modules.mal.circuit_breaker import CircuitBreakerRegistry
from fairlib.modules.mal.resilience import Resilience
from fairlib.modules.memory.base import WorkingMemory


def _ignore(event):
    """An emit target for a Resilience whose breaker changes the test does not read."""


def _format_turn_for_memory(step):
    if isinstance(step, FinalAnswer):
        return Message(role="assistant", content=step.text)
    return Message(role="assistant", content=step.thought.text)


def _make_ok_tool(tool_name: str = "chaos_ok") -> AbstractTool:
    class _OkTool(AbstractTool):
        name = tool_name
        description = "chaos ok tool"
        input_schema = StringInput
        output_schema = TextResult
        side_effect = SideEffect.READ_ONLY

        async def acall(self, tool_input: StringInput) -> ToolOutput:
            return TextResult(result=f"ok-{tool_input.input}")

    return _OkTool()


def _make_abort_tool() -> AbstractTool:
    class _AbortTool(AbstractTool):
        name = "chaos_abort"
        description = "chaos abort tool"
        input_schema = StringInput
        output_schema = TextResult
        side_effect = SideEffect.READ_ONLY

        async def acall(self, tool_input: StringInput) -> ToolOutput:
            raise ChaosRunAbortError(
                "chaos tool abort",
                step=0,
                partial_results=(),
            )

    return _AbortTool()


@pytest.mark.parametrize("seed", [71, 3701, 9001])
def test_fault_schedule_is_deterministic_for_fixed_seed(seed: int) -> None:
    injector = FaultInjector(ChaosSeed(seed))
    kinds = (
        FaultKind.PROVIDER_FAILURE,
        FaultKind.TIMEOUT,
        FaultKind.DROP_EVENT,
    )
    first = injector.fault_schedule(8, kinds)
    second = injector.fault_schedule(8, kinds)
    assert first == second
    assert len(first) == 8


@pytest.mark.parametrize("seed", [71, 1337])
def test_provider_failure_storm_opens_breaker_and_recovers(seed: int) -> None:
    scenario = ChaosScenario(
        name="param_breaker",
        seed=seed,
        steps=4,
        fault_kinds=(FaultKind.PROVIDER_FAILURE,),
    )
    outcomes = asyncio.run(
        scenario.arun_breaker_storm(
            "chaos-demo",
            failure_threshold=2,
        )
    )
    degraded_kinds = {
        DegradedResponse.Kind.SERVER_ERROR.value,
        DegradedResponse.Kind.TIMEOUT.value,
        DegradedResponse.Kind.RATE_LIMIT.value,
    }
    assert any(outcome in degraded_kinds for outcome in outcomes)
    assert DegradedResponse.Kind.CIRCUIT_OPEN.value in outcomes
    assert outcomes[-1] == "state:closed"
    assert outcomes[-2] == "probe:recovered"


def test_timeout_fault_classified_by_resilience() -> None:
    resilience = Resilience("chaos-timeout", timeout=0.15, emit=_ignore)

    async def hang() -> Message:
        await asyncio.sleep(2.0)
        return Message(role="assistant", content="late")

    start = time.monotonic()
    with pytest.raises(DegradedResponse) as exc_info:
        asyncio.run(resilience.invoke_async(hang, operation="ainvoke"))
    elapsed = time.monotonic() - start

    assert exc_info.value.kind is DegradedResponse.Kind.TIMEOUT
    assert elapsed < 1.0


def test_event_bus_subscriber_fault_does_not_stop_dispatch() -> None:
    bus = AgentEventBus()
    seen: list[str] = []

    def bad_listener(_event: ToolCallPostEvent) -> None:
        raise RuntimeError("chaos subscriber fault")

    def good_listener(event: ToolCallPostEvent) -> None:
        seen.append(event.tool_name)

    bus.subscribe(ToolCallPostEvent, bad_listener)
    bus.subscribe(ToolCallPostEvent, good_listener)

    event = ToolCallPostEvent(
        step=1,
        tool_name="chaos_tool",
        tool_input={},
        succeeded=True,
        observation="ok",
        call_index=0,
        output=TextResult(result="ok"),
    )
    bus.emit(event)

    assert seen == ["chaos_tool"]


@pytest.mark.asyncio
async def test_session_restore_preserves_agent_checkpoints(
    tmp_path, real_memory_components, build_agent
):
    registry = ToolRegistry()
    registry.register_tool(_make_ok_tool())
    bus = ChaosEventBus()
    executor = ToolExecutor(registry, events=bus)
    real_memory_components["tool_executor"] = executor
    agent = build_agent(real_memory_components, events=bus)

    ok_action = Action(tool_name="chaos_ok", tool_input="seed")
    real_memory_components["planner"].aplan = AsyncMock(
        side_effect=[
            ToolCallBatch(thought=Thought(text="record"), actions=(ok_action,)),
            FinalAnswer(text="checkpoint"),
        ]
    )
    real_memory_components["planner"].format_turn_for_memory = MagicMock(
        side_effect=_format_turn_for_memory
    )

    await agent.arun("before-kill")
    checkpoint = agent.save_state(metadata={"phase": "mid-run"})

    store = JsonSessionStore(tmp_path)
    store.save_agent("chaos-session", agent, metadata={"scenario": "kill"})

    recovered_memory = WorkingMemory(max_size=10)
    recovered_components = {
        **real_memory_components,
        "memory": recovered_memory,
        "tool_executor": executor,
    }
    recovered = build_agent(recovered_components, events=bus)
    record = store.restore_agent("chaos-session", recovered)

    assert record.metadata == {"scenario": "kill"}
    assert recovered.memory.history[0].content == "before-kill"
    assert any(message.content == "checkpoint" for message in recovered.memory.history)
    assert recovered._checkpoints[0].checkpoint_id == checkpoint.checkpoint_id
    assert record.checkpoints[0].checkpoint_id == checkpoint.checkpoint_id


@pytest.mark.asyncio
async def test_chaos_abort_tool_isolated_by_executor(
    real_memory_components,
    build_agent,
):
    registry = ToolRegistry()
    registry.register_tool(_make_ok_tool())
    registry.register_tool(_make_abort_tool())
    bus = ChaosEventBus()
    executor = ToolExecutor(registry, events=bus)
    real_memory_components["tool_executor"] = executor
    agent = build_agent(real_memory_components, events=bus)

    abort_action = Action(tool_name="chaos_abort", tool_input="kill")
    real_memory_components["planner"].aplan = AsyncMock(
        side_effect=[
            ToolCallBatch(thought=Thought(text="abort"), actions=(abort_action,)),
            FinalAnswer(text="after-abort"),
        ]
    )
    real_memory_components["planner"].format_turn_for_memory = MagicMock(
        side_effect=_format_turn_for_memory
    )

    result = await agent.arun("trigger-abort")
    assert result == "after-abort"
    history = [message.content for message in agent.memory.history]
    assert "trigger-abort" in history
    assert any("chaos_abort" in message.content for message in agent.memory.history)


@pytest.mark.asyncio
async def test_session_restore_then_arun_kill_via_max_steps(
    tmp_path, real_memory_components, build_agent
):
    registry = ToolRegistry()
    registry.register_tool(_make_ok_tool())
    bus = ChaosEventBus()
    executor = ToolExecutor(registry, events=bus)
    real_memory_components["tool_executor"] = executor
    agent = build_agent(real_memory_components, events=bus)

    ok_action = Action(tool_name="chaos_ok", tool_input="seed")
    real_memory_components["planner"].aplan = AsyncMock(
        side_effect=[
            ToolCallBatch(thought=Thought(text="record"), actions=(ok_action,)),
            FinalAnswer(text="checkpoint"),
        ]
    )
    real_memory_components["planner"].format_turn_for_memory = MagicMock(
        side_effect=_format_turn_for_memory
    )

    await agent.arun("before-kill")
    checkpoint = agent.save_state(metadata={"phase": "mid-run"})

    store = JsonSessionStore(tmp_path)
    store.save_agent("chaos-session", agent, metadata={"scenario": "kill"})

    recovered_memory = WorkingMemory(max_size=10)
    recovered_components = {
        **real_memory_components,
        "memory": recovered_memory,
        "tool_executor": executor,
    }
    recovered = build_agent(recovered_components, events=bus, max_steps=2)
    record = store.restore_agent("chaos-session", recovered)

    assert recovered._checkpoints[0].checkpoint_id == checkpoint.checkpoint_id
    assert record.checkpoints[0].checkpoint_id == checkpoint.checkpoint_id

    loop_action = Action(tool_name="chaos_ok", tool_input="loop")
    real_memory_components["planner"].aplan = AsyncMock(
        return_value=ToolCallBatch(
            thought=Thought(text="loop"),
            actions=(loop_action,),
        )
    )

    with pytest.raises(MaxStepsExceeded) as exc_info:
        await recovered.arun("trigger-kill")
    assert exc_info.value.max_steps == 2


@pytest.mark.asyncio
async def test_drop_event_hides_executor_tool_post_event(
    real_memory_components,
    build_agent,
):
    registry = ToolRegistry()
    registry.register_tool(_make_ok_tool())
    bus = ChaosEventBus()
    seen_posts: list[str] = []

    def _arm_drop_on_pre(_event: ToolCallPreEvent) -> None:
        bus.arm_drop_next_emit()

    bus.subscribe(ToolCallPreEvent, _arm_drop_on_pre)
    bus.subscribe(ToolCallPostEvent, lambda event: seen_posts.append(event.tool_name))

    executor = ToolExecutor(registry, events=bus)
    real_memory_components["tool_executor"] = executor
    agent = build_agent(real_memory_components, events=bus)
    action = Action(tool_name="chaos_ok", tool_input="x")
    real_memory_components["planner"].aplan = AsyncMock(
        side_effect=[
            ToolCallBatch(thought=Thought(text="try"), actions=(action,)),
            FinalAnswer(text="done"),
        ]
    )
    real_memory_components["planner"].format_turn_for_memory = MagicMock(
        side_effect=_format_turn_for_memory
    )

    await agent.arun("go")

    assert seen_posts == []
    assert any(isinstance(event, ToolCallPostEvent) for event in bus.dropped_events)


@pytest.mark.parametrize(
    "scenario_name",
    ["breaker_storm", "mixed_faults", "timeout_focus"],
)
def test_registered_scenarios_have_stable_schedules(scenario_name: str) -> None:
    scenario = get_scenario(scenario_name)
    assert scenario.schedule() == get_scenario(scenario_name).schedule()


def test_get_scenario_bind_does_not_leak_to_other_callers() -> None:
    first = get_scenario("timeout_focus")
    first.bind_event_bus(AgentEventBus())
    second = get_scenario("timeout_focus")
    assert second._bound_bus is None


@pytest.mark.asyncio
async def test_arun_breaker_storm_emits_state_change_on_bound_bus() -> None:
    bus = AgentEventBus()
    transitions: list[str] = []

    def _capture(event: BreakerStateChangeEvent) -> None:
        transitions.append(event.new_state)

    bus.subscribe(BreakerStateChangeEvent, _capture)
    scenario = ChaosScenario(
        name="breaker_bus",
        seed=71,
        steps=4,
        fault_kinds=(FaultKind.PROVIDER_FAILURE,),
    )
    scenario.bind_event_bus(bus)
    await scenario.arun_breaker_storm("chaos-demo", failure_threshold=2)
    assert "open" in transitions


@pytest.mark.asyncio
async def test_run_scheduled_provider_failure_outcome() -> None:
    bus = AgentEventBus()
    transitions: list[str] = []

    def _capture(event: BreakerStateChangeEvent) -> None:
        transitions.append(event.new_state)

    bus.subscribe(BreakerStateChangeEvent, _capture)
    scenario = ChaosScenario(
        name="provider_only",
        seed=71,
        steps=2,
        fault_kinds=(FaultKind.PROVIDER_FAILURE,),
    )
    scenario.bind_event_bus(bus)
    results = await scenario.run_scheduled(failure_threshold=1)
    assert all(result.outcome in _DEGRADED_PROVIDER_OUTCOMES for result in results)
    assert "open" in transitions


def test_fault_schedule_includes_drop_event_and_run_abort() -> None:
    injector = FaultInjector(ChaosSeed(3701))
    schedule = injector.fault_schedule(
        24,
        (FaultKind.DROP_EVENT, FaultKind.RUN_ABORT),
    )
    assert FaultKind.DROP_EVENT in schedule
    assert FaultKind.RUN_ABORT in schedule


def test_mixed_faults_scenario_registers_all_fault_kinds() -> None:
    scenario = get_scenario("mixed_faults")
    schedule = scenario.schedule()
    assert len(schedule) == scenario.steps
    assert schedule[0] is not FaultKind.RUN_ABORT
    assert set(schedule) == {
        FaultKind.PROVIDER_FAILURE,
        FaultKind.TIMEOUT,
        FaultKind.DROP_EVENT,
        FaultKind.RUN_ABORT,
    }


def test_breaker_registry_chaos_seed_reproduces_failure_count() -> None:
    registry = CircuitBreakerRegistry(enabled=True, failure_threshold=3)
    injector = FaultInjector(ChaosSeed(42))
    provider = "seeded-provider"

    async def fail_once(i: int) -> None:
        async def _inner() -> None:
            raise injector.provider_failure(provider, attempt=i)

        await registry.acall(provider, _inner)

    failures = 0
    for i in range(5):
        try:
            asyncio.run(fail_once(i))
        except DegradedResponse:
            failures += 1

    assert failures == 5
    assert registry.state_of(provider).value == "open"


def test_drop_event_suppresses_scheduled_emit() -> None:
    bus = ChaosEventBus()
    seen: list[str] = []
    bus.subscribe(ToolCallPostEvent, lambda event: seen.append(event.tool_name))
    bus.arm_drop_next_emit()
    bus.emit(
        ToolCallPostEvent(
            step=0,
            tool_name="dropped",
            tool_input={},
            succeeded=True,
            observation="gone",
            call_index=0,
            output=TextResult(result="gone"),
        )
    )
    bus.emit(
        ToolCallPostEvent(
            step=0,
            tool_name="kept",
            tool_input={},
            succeeded=True,
            observation="ok",
            call_index=1,
            output=TextResult(result="ok"),
        )
    )

    assert len(bus.dropped_events) == 1
    assert seen == ["kept"]


def test_chaos_event_bus_rejects_malformed_emit_when_armed() -> None:
    bus = ChaosEventBus()
    bus.arm_drop_next_emit()
    with pytest.raises(EventBusError):
        bus.emit("not-an-event")  # type: ignore[arg-type]
    assert not bus._drop_next
    seen: list[str] = []
    bus.subscribe(ToolCallPostEvent, lambda event: seen.append(event.tool_name))
    bus.emit(
        ToolCallPostEvent(
            step=0,
            tool_name="kept",
            tool_input={},
            succeeded=True,
            observation="ok",
            call_index=0,
            output=TextResult(result="ok"),
        )
    )
    assert seen == ["kept"]


@pytest.mark.asyncio
async def test_run_scheduled_injects_drop_event_from_schedule() -> None:
    scenario = ChaosScenario(
        name="drop_only",
        seed=11,
        steps=1,
        fault_kinds=(FaultKind.DROP_EVENT,),
    )
    results = await scenario.run_scheduled()
    assert results[0].kind is FaultKind.DROP_EVENT
    assert results[0].outcome == "dropped:1:seen:kept"


@pytest.mark.asyncio
async def test_run_scheduled_aborts_with_partial_results() -> None:
    scenario = ChaosScenario(
        name="abort_only",
        seed=13,
        steps=1,
        fault_kinds=(FaultKind.RUN_ABORT,),
    )
    with pytest.raises(ChaosRunAbortError) as exc_info:
        await scenario.run_scheduled()
    assert exc_info.value.step == 0
    assert exc_info.value.partial_results == ()


@pytest.mark.asyncio
async def test_run_scheduled_walks_full_schedule_without_abort() -> None:
    scenario = ChaosScenario(
        name="mixed_no_abort",
        seed=3701,
        steps=3,
        fault_kinds=(
            FaultKind.PROVIDER_FAILURE,
            FaultKind.TIMEOUT,
            FaultKind.DROP_EVENT,
        ),
    )
    results = await scenario.run_scheduled()
    assert [result.kind for result in results] == scenario.schedule()
    for result in results:
        if result.kind is FaultKind.PROVIDER_FAILURE:
            assert result.outcome in _DEGRADED_PROVIDER_OUTCOMES
        elif result.kind is FaultKind.TIMEOUT:
            assert result.outcome == DegradedResponse.Kind.TIMEOUT.value
        elif result.kind is FaultKind.DROP_EVENT:
            assert result.outcome == "dropped:1:seen:kept"


@pytest.mark.asyncio
async def test_mixed_faults_run_scheduled_returns_partial_results_before_abort() -> (
    None
):
    scenario = get_scenario("mixed_faults")
    schedule = scenario.schedule()
    abort_step = next(
        index for index, kind in enumerate(schedule) if kind is FaultKind.RUN_ABORT
    )
    with pytest.raises(ChaosRunAbortError) as exc_info:
        await scenario.run_scheduled()
    assert exc_info.value.step == abort_step
    assert len(exc_info.value.partial_results) == abort_step
    assert [result.kind for result in exc_info.value.partial_results] == schedule[
        :abort_step
    ]


def test_chaos_scenario_bind_event_bus_forwards_to_resilience() -> None:
    from fairlib.core.events import BreakerStateChangeEvent

    scenario = get_scenario("timeout_focus")
    bus = AgentEventBus()
    seen: list = []
    bus.subscribe(BreakerStateChangeEvent, seen.append)
    scenario.bind_event_bus(bus)
    registry = CircuitBreakerRegistry(enabled=True, failure_threshold=1)
    resilience = Resilience(
        "chaos-probe",
        timeout=_DEFAULT_TIMEOUT_SECONDS,
        breaker=registry,
        emit=scenario._emit,
    )
    scenario._timeout_resilience(_DEFAULT_TIMEOUT_SECONDS)
    registry.get(resilience.provider).record_failure(resilience.provider)
    # The emit target reads the scenario's bus at delivery time.
    assert [event.new_state for event in seen] == ["open"]


def test_get_scenario_unknown_raises_configuration_error() -> None:
    with pytest.raises(ConfigurationError, match="Unknown chaos scenario"):
        get_scenario("no-such-scenario")


@pytest.mark.asyncio
async def test_validator_retry_recovers_after_rejection(
    real_memory_components,
    build_agent,
) -> None:
    agent = build_agent(real_memory_components)
    attempts = {"count": 0}

    async def _validator(output: str) -> Verdict:
        attempts["count"] += 1
        if attempts["count"] == 1:
            return Verdict.reject("validator rejection")
        return Verdict.approve()

    async def _aplan(history, current_request, **kwargs):
        return FinalAnswer(text="planner answer")

    real_memory_components["planner"].aplan = AsyncMock(side_effect=_aplan)
    real_memory_components["planner"].format_turn_for_memory = MagicMock(
        side_effect=_format_turn_for_memory
    )
    real_memory_components["llm"].ainvoke = AsyncMock(
        return_value=Message(role="assistant", content="retry answer")
    )

    result = await agent.arun("hello", validator=_validator, max_retries=1)
    assert result == "retry answer"
    assert attempts["count"] == 2
