"""Deterministic chaos-fault suite (issue #71).

Seeded schedules prove circuit-breaker, timeout, checkpoint/resume, and
event-bus isolation under reproducible fault injection.
"""

import asyncio
import time
from unittest.mock import AsyncMock, MagicMock

import pytest

from fairlib import Verdict
from fairlib.core.base_agent import BaseAgent
from fairlib.core.errors import ConfigurationError, DegradedResponse
from fairlib.core.event_bus import AgentEventBus
from fairlib.core.events import ToolCallPostEvent
from fairlib.core.message import FinalAnswer, Message
from fairlib.core.session import JsonSessionStore
from fairlib.modules.mal.circuit_breaker import CircuitBreakerRegistry
from fairlib.modules.mal.resilience import Resilience
from fairlib.modules.memory.base import WorkingMemory
from fairlib.testing.chaos import (
    ChaosEventBus,
    ChaosRunAbortError,
    ChaosScenario,
    ChaosSeed,
    FaultInjector,
    FaultKind,
    get_scenario,
)

pytest_plugins = ["tests.modules.agent.conftest"]


class _CheckpointAgent(BaseAgent):
    async def arun(self, user_input):
        return str(user_input)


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
            cooldown_seconds=0.1,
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
    resilience = Resilience("chaos-timeout", timeout=0.15)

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
    )
    bus.emit(event)

    assert seen == ["chaos_tool"]


def test_session_restore_resumes_killed_agent(tmp_path) -> None:
    store = JsonSessionStore(tmp_path)
    agent = _CheckpointAgent()
    agent.memory = WorkingMemory(max_size=10)
    agent.memory.add_message(Message(role="user", content="before-kill"))
    checkpoint = agent.save_state(metadata={"phase": "mid-run"})

    store.save_agent("chaos-session", agent, metadata={"scenario": "kill"})

    recovered = _CheckpointAgent()
    recovered.memory = WorkingMemory(max_size=10)
    record = store.restore_agent("chaos-session", recovered)

    assert record.metadata == {"scenario": "kill"}
    assert [message.content for message in recovered.memory.history] == ["before-kill"]
    assert record.checkpoints[0].checkpoint_id == checkpoint.checkpoint_id


@pytest.mark.parametrize(
    "scenario_name",
    ["breaker_storm", "mixed_faults", "timeout_focus"],
)
def test_registered_scenarios_have_stable_schedules(scenario_name: str) -> None:
    scenario = get_scenario(scenario_name)
    assert scenario.schedule() == get_scenario(scenario_name).schedule()


def test_should_inject_is_deterministic_for_fixed_seed() -> None:
    first = FaultInjector(ChaosSeed(42))
    second = FaultInjector(ChaosSeed(42))
    draws = [first.should_inject(FaultKind.DROP_EVENT, 0.5) for _ in range(12)]
    assert draws == [second.should_inject(FaultKind.DROP_EVENT, 0.5) for _ in range(12)]


def test_provider_failure_is_independent_of_should_inject_order() -> None:
    injector_a = FaultInjector(ChaosSeed(71))
    injector_b = FaultInjector(ChaosSeed(71))
    alone = injector_a.provider_failure("p", attempt=0).kind
    injector_b.should_inject(FaultKind.DROP_EVENT, 0.5)
    after = injector_b.provider_failure("p", attempt=0).kind
    assert alone == after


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
        )
    )

    assert len(bus.dropped_events) == 1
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
    assert results[0].outcome.startswith("dropped:1:seen:kept")


@pytest.mark.asyncio
async def test_run_scheduled_aborts_on_run_abort_kind() -> None:
    scenario = ChaosScenario(
        name="abort_only",
        seed=13,
        steps=1,
        fault_kinds=(FaultKind.RUN_ABORT,),
    )
    with pytest.raises(ChaosRunAbortError):
        await scenario.run_scheduled()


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
    assert all(result.outcome for result in results)


def test_get_scenario_unknown_raises_configuration_error() -> None:
    with pytest.raises(ConfigurationError, match="Unknown chaos scenario"):
        get_scenario("no-such-scenario")


@pytest.mark.asyncio
async def test_validator_retry_recovers_under_chaos_seed(
    real_memory_components,
    build_agent,
) -> None:
    agent = build_agent(real_memory_components)
    attempts = {"count": 0}

    async def _validator(output: str) -> Verdict:
        attempts["count"] += 1
        if attempts["count"] == 1:
            return Verdict.reject("chaos-seeded rejection")
        return Verdict.approve()

    async def _aplan(history, current_request, **kwargs):
        return FinalAnswer(text="recovered answer")

    real_memory_components["planner"].aplan = AsyncMock(side_effect=_aplan)
    real_memory_components["planner"].format_turn_for_memory = MagicMock(
        side_effect=lambda step: Message(role="assistant", content=step.text)
    )
    real_memory_components["llm"].ainvoke = AsyncMock(
        return_value=Message(role="assistant", content="retry answer")
    )

    injector = FaultInjector(ChaosSeed(9001))
    assert injector.fault_schedule(1, (FaultKind.PROVIDER_FAILURE,)) == [
        FaultKind.PROVIDER_FAILURE
    ]

    result = await agent.arun("hello", validator=_validator, max_retries=1)
    assert result == "retry answer"
    assert attempts["count"] == 2
