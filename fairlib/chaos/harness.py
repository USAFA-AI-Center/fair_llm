# <NOT_REVIEWED>
"""Seeded fault-injection harness for reproducible resilience tests.

Maps a fixed seed and scenario name to a deterministic fault schedule so
chaos suites rerun identically in CI and local development.
"""

from __future__ import annotations

import asyncio
import hashlib
import random
from dataclasses import dataclass, field, replace
from enum import Enum
from typing import Iterator, Mapping, Sequence

from fairlib.chaos.event_bus import ChaosEventBus
from fairlib.core.errors import ConfigurationError, DegradedResponse, FairlibError
from fairlib.core.events import BreakerStateChangeEvent, FairlibEvent, ToolCallPostEvent
from fairlib.core.interfaces.event_bus import AbstractEventBus
from fairlib.core.interfaces.tools import TextResult
from fairlib.core.message import Message
from fairlib.modules.mal.circuit_breaker import CircuitBreakerRegistry
from fairlib.modules.mal.resilience import Resilience

_DEFAULT_BREAKER_COOLDOWN_SECONDS = 2.0
_DEFAULT_TIMEOUT_SECONDS = 0.15


class FaultKind(Enum):
    """Categories of injected faults the harness can schedule."""

    PROVIDER_FAILURE = "provider_failure"
    TIMEOUT = "timeout"
    DROP_EVENT = "drop_event"
    RUN_ABORT = "run_abort"


_DEGRADED_PROVIDER_OUTCOMES = frozenset(
    {
        DegradedResponse.Kind.SERVER_ERROR.value,
        DegradedResponse.Kind.TIMEOUT.value,
        DegradedResponse.Kind.RATE_LIMIT.value,
        DegradedResponse.Kind.CIRCUIT_OPEN.value,
    }
)


class ChaosRunAbortError(FairlibError):
    """Raised when the chaos harness aborts a run on schedule."""

    def __init__(
        self,
        message: str,
        *,
        step: int,
        partial_results: Sequence["ScheduledStepResult"] = (),
    ) -> None:
        super().__init__(message)
        self.step = step
        self.partial_results = tuple(partial_results)


@dataclass(frozen=True)
class ChaosSeed:
    """Fixed RNG seed for reproducible chaos schedules."""

    value: int

    def rng(self) -> random.Random:
        return random.Random(self.value)


def _derive_rng_seed(base_seed: int, operation: str) -> int:
    digest = hashlib.blake2b(
        f"{base_seed}:{operation}".encode(),
        digest_size=4,
    ).digest()
    return int.from_bytes(digest, "big")


class SeededRNG:
    """Thin wrapper exposing deterministic draws from a ChaosSeed."""

    def __init__(self, seed: ChaosSeed | int) -> None:
        if isinstance(seed, ChaosSeed):
            self._rng = seed.rng()
        else:
            self._rng = random.Random(seed)

    def uniform(self, low: float, high: float) -> float:
        return self._rng.uniform(low, high)

    def randint(self, low: int, high: int) -> int:
        return self._rng.randint(low, high)


class FaultInjector:
    """Schedules faults from a seed-driven timeline."""

    _PROVIDER_FAILURE_KINDS = (
        DegradedResponse.Kind.SERVER_ERROR,
        DegradedResponse.Kind.TIMEOUT,
        DegradedResponse.Kind.RATE_LIMIT,
    )

    def __init__(self, seed: ChaosSeed | int) -> None:
        if isinstance(seed, ChaosSeed):
            self._seed_value = seed.value
        else:
            self._seed_value = seed

    def _rng_for(self, operation: str) -> SeededRNG:
        return SeededRNG(_derive_rng_seed(self._seed_value, operation))

    def provider_failure(self, provider: str, *, attempt: int = 0) -> DegradedResponse:
        rng = self._rng_for(f"provider_failure:{attempt}")
        idx = rng.randint(0, len(self._PROVIDER_FAILURE_KINDS) - 1)
        kind = self._PROVIDER_FAILURE_KINDS[idx]
        return DegradedResponse.for_kind(
            kind,
            f"chaos-injected {kind.value} on attempt {attempt}",
            provider=provider,
        )

    def fault_schedule(self, steps: int, kinds: Sequence[FaultKind]) -> list[FaultKind]:
        """Return a deterministic per-step fault list of length steps."""
        if not kinds:
            return [FaultKind.PROVIDER_FAILURE] * steps
        schedule_rng = self._rng_for("fault_schedule")
        schedule: list[FaultKind] = []
        for _ in range(steps):
            idx = schedule_rng.randint(0, len(kinds) - 1)
            schedule.append(kinds[idx])
        return schedule


@dataclass(frozen=True)
class ScheduledStepResult:
    """Outcome from executing one scheduled fault step."""

    step: int
    kind: FaultKind
    outcome: str


@dataclass
class ChaosScenario:
    """Named scenario with a fixed seed and step count."""

    name: str
    seed: int
    steps: int
    fault_kinds: tuple[FaultKind, ...] = (
        FaultKind.PROVIDER_FAILURE,
        FaultKind.TIMEOUT,
        FaultKind.DROP_EVENT,
    )
    _bound_bus: AbstractEventBus | None = field(
        default=None, init=False, repr=False, compare=False
    )

    def bind_event_bus(self, bus: AbstractEventBus) -> None:
        """Forward breaker/resilience observability events to a consumer bus."""
        self._bound_bus = bus

    def _breaker_registry(
        self,
        *,
        failure_threshold: int,
        cooldown_seconds: float,
    ) -> CircuitBreakerRegistry:
        registry = CircuitBreakerRegistry(
            enabled=True,
            failure_threshold=failure_threshold,
            cooldown_seconds=cooldown_seconds,
        )
        if self._bound_bus is not None:

            def _listener(
                provider: str,
                old_state,
                new_state,
                failure_count: int,
            ) -> None:
                # Read at call time so a harness rebound to another bus, or
                # unbound, routes the change there or drops it.
                bus = self._bound_bus
                if bus is None:
                    return
                bus.emit(
                    BreakerStateChangeEvent(
                        provider=provider,
                        old_state=old_state.value,
                        new_state=new_state.value,
                        failure_count=failure_count,
                    )
                )

            registry.add_state_change_listener(_listener)
        return registry

    def _timeout_resilience(self, timeout_seconds: float) -> Resilience:
        return Resilience(
            f"chaos-{self.name}",
            timeout=timeout_seconds,
            emit=self._emit,
        )

    def _emit(self, event: FairlibEvent) -> None:
        """Deliver an observability event to the bus bound at the time, if any."""
        bus = self._bound_bus
        if bus is not None:
            bus.emit(event)

    def schedule(self) -> list[FaultKind]:
        injector = FaultInjector(ChaosSeed(self.seed))
        return injector.fault_schedule(self.steps, self.fault_kinds)

    async def arun_breaker_storm(
        self,
        provider: str,
        *,
        failure_threshold: int = 2,
        cooldown_seconds: float = _DEFAULT_BREAKER_COOLDOWN_SECONDS,
    ) -> list[str]:
        """Drive the scenario schedule through a breaker until recovery.

        Returns a log of outcome labels for assertions.
        """
        registry = self._breaker_registry(
            failure_threshold=failure_threshold,
            cooldown_seconds=cooldown_seconds,
        )
        injector = FaultInjector(ChaosSeed(self.seed))
        outcomes: list[str] = []

        for step, kind in enumerate(self.schedule()):
            if kind is not FaultKind.PROVIDER_FAILURE:
                outcomes.append(f"unexpected:{kind.value}")
                continue

            async def _inner(step_index: int = step) -> str:
                raise injector.provider_failure(provider, attempt=step_index)

            try:
                await registry.acall(provider, _inner)
                outcomes.append("ok")
            except DegradedResponse as exc:
                outcomes.append(exc.kind.value)

        await asyncio.sleep(cooldown_seconds + 0.25)

        async def _ok() -> str:
            return "recovered"

        result = await registry.acall(provider, _ok)
        outcomes.append(f"probe:{result}")
        outcomes.append(f"state:{registry.state_of(provider).value}")
        return outcomes

    async def run_scheduled(
        self,
        *,
        provider: str = "chaos-provider",
        failure_threshold: int = 2,
        cooldown_seconds: float = _DEFAULT_BREAKER_COOLDOWN_SECONDS,
        timeout_seconds: float = _DEFAULT_TIMEOUT_SECONDS,
    ) -> list[ScheduledStepResult]:
        """Walk the scenario schedule and inject each scheduled fault."""
        injector = FaultInjector(ChaosSeed(self.seed))
        registry = self._breaker_registry(
            failure_threshold=failure_threshold,
            cooldown_seconds=cooldown_seconds,
        )
        resilience = self._timeout_resilience(timeout_seconds)
        results: list[ScheduledStepResult] = []

        for step, kind in enumerate(self.schedule()):
            if kind is FaultKind.PROVIDER_FAILURE:

                async def _fail(step_index: int = step) -> str:
                    raise injector.provider_failure(provider, attempt=step_index)

                try:
                    await registry.acall(provider, _fail)
                    outcome = "ok"
                except DegradedResponse as exc:
                    outcome = exc.kind.value
            elif kind is FaultKind.TIMEOUT:

                async def _hang() -> Message:
                    await asyncio.sleep(2.0)
                    return Message(role="assistant", content="late")

                try:
                    await resilience.invoke_async(_hang, operation="ainvoke")
                    outcome = "ok"
                except DegradedResponse as exc:
                    outcome = exc.kind.value
            elif kind is FaultKind.DROP_EVENT:
                bus = ChaosEventBus()
                seen: list[str] = []
                bus.subscribe(
                    ToolCallPostEvent,
                    lambda event: seen.append(event.tool_name),
                )
                bus.arm_drop_next_emit()
                bus.emit(
                    ToolCallPostEvent(
                        step=step,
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
                        step=step,
                        tool_name="kept",
                        tool_input={},
                        succeeded=True,
                        observation="ok",
                        call_index=1,
                        output=TextResult(result="ok"),
                    )
                )
                outcome = f"dropped:{len(bus.dropped_events)}:seen:{','.join(seen)}"
            elif kind is FaultKind.RUN_ABORT:
                raise ChaosRunAbortError(
                    f"chaos schedule step {step} requested run abort",
                    step=step,
                    partial_results=tuple(results),
                )
            else:
                outcome = f"unknown:{kind.value}"

            results.append(ScheduledStepResult(step=step, kind=kind, outcome=outcome))

        return results


_SCENARIOS: Mapping[str, ChaosScenario] = {
    "breaker_storm": ChaosScenario(
        name="breaker_storm",
        seed=71,
        steps=4,
        fault_kinds=(FaultKind.PROVIDER_FAILURE,),
    ),
    "mixed_faults": ChaosScenario(
        name="mixed_faults",
        seed=4242,
        steps=48,
        fault_kinds=(
            FaultKind.PROVIDER_FAILURE,
            FaultKind.TIMEOUT,
            FaultKind.DROP_EVENT,
            FaultKind.RUN_ABORT,
        ),
    ),
    "timeout_focus": ChaosScenario(
        name="timeout_focus",
        seed=9001,
        steps=3,
        fault_kinds=(FaultKind.TIMEOUT,),
    ),
}


def get_scenario(name: str) -> ChaosScenario:
    """Return a fresh copy of a registered scenario by name."""
    try:
        return replace(_SCENARIOS[name])
    except KeyError as exc:
        raise ConfigurationError(f"Unknown chaos scenario: {name!r}") from exc


def registered_scenarios() -> Iterator[ChaosScenario]:
    """Iterate fresh copies of all built-in scenario definitions."""
    for scenario in _SCENARIOS.values():
        yield replace(scenario)
