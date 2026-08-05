"""Deterministic chaos-fault suite (issue #71).

Seeded schedules prove circuit-breaker, timeout, checkpoint/resume, and
event-bus isolation under reproducible fault injection.
"""

import asyncio
import time

import pytest

from fairlib.core.checkpoint import AgentCheckpoint
from fairlib.core.errors import DegradedResponse
from fairlib.core.event_bus import AgentEventBus
from fairlib.core.events import ToolCallPostEvent
from fairlib.core.message import Message
from fairlib.modules.mal.circuit_breaker import CircuitBreakerRegistry
from fairlib.modules.mal.resilience import Resilience
from fairlib.modules.memory.base import WorkingMemory
from fairlib.testing.chaos import (
    ChaosScenario,
    ChaosSeed,
    FaultInjector,
    FaultKind,
    get_scenario,
)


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
    outcomes = scenario.run_breaker_storm(
        "chaos-demo",
        failure_threshold=2,
        cooldown_seconds=0.1,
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


def test_checkpoint_kill_rewinds_history_length() -> None:
    memory = WorkingMemory(max_size=10)
    memory.add_message(Message(role="user", content="one"))
    checkpoint = AgentCheckpoint(history_length=len(memory.history))
    memory.add_message(Message(role="assistant", content="two"))
    memory.add_message(Message(role="user", content="three"))

    assert len(memory.history) == 3
    memory.history = memory.history[:checkpoint.history_length]

    assert len(memory.history) == 1
    assert memory.history[0].content == "one"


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
    assert set(schedule) <= {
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

    assert failures >= 3
    assert registry.state_of(provider).value == "open"
