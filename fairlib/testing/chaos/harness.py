"""Seeded fault-injection harness for reproducible resilience tests.

Maps a fixed seed and scenario name to a deterministic fault schedule so
chaos suites rerun identically in CI and local development.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from enum import Enum
from typing import Iterator, Mapping, Sequence

from fairlib.core.errors import DegradedResponse


class FaultKind(str, Enum):
    """Categories of injected faults the harness can schedule."""

    PROVIDER_FAILURE = "provider_failure"
    TIMEOUT = "timeout"
    DROP_EVENT = "drop_event"
    RUN_ABORT = "run_abort"


@dataclass(frozen=True)
class ChaosSeed:
    """Fixed RNG seed for reproducible chaos schedules."""

    value: int

    def rng(self) -> random.Random:
        return random.Random(self.value)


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

    def choice(self, seq: Sequence[str]) -> str:
        return self._rng.choice(list(seq))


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
        self._rng = SeededRNG(self._seed_value)

    def provider_failure(self, provider: str, *, attempt: int = 0) -> DegradedResponse:
        idx = self._rng.randint(0, len(self._PROVIDER_FAILURE_KINDS) - 1)
        kind = self._PROVIDER_FAILURE_KINDS[idx]
        return DegradedResponse.for_kind(
            kind,
            f"chaos-injected {kind.value} on attempt {attempt}",
            provider=provider,
        )

    def should_inject(self, kind: FaultKind, probability: float) -> bool:
        if probability <= 0:
            return False
        if probability >= 1:
            return True
        draw = self._rng.uniform(0.0, 1.0)
        return draw < probability

    def fault_schedule(self, steps: int, kinds: Sequence[FaultKind]) -> list[FaultKind]:
        """Return a deterministic per-step fault list of length ``steps``."""
        if not kinds:
            return [FaultKind.PROVIDER_FAILURE] * steps
        schedule_rng = SeededRNG(self._seed_value)
        schedule: list[FaultKind] = []
        for _ in range(steps):
            idx = schedule_rng.randint(0, len(kinds) - 1)
            schedule.append(kinds[idx])
        return schedule


@dataclass(frozen=True)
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

    def schedule(self) -> list[FaultKind]:
        injector = FaultInjector(ChaosSeed(self.seed))
        return injector.fault_schedule(self.steps, self.fault_kinds)

    def run_breaker_storm(
        self,
        provider: str,
        *,
        failure_threshold: int = 2,
        cooldown_seconds: float = 0.1,
    ) -> list[str]:
        """Drive call until the breaker opens, then recover after cooldown.

        Returns a log of outcome labels for assertions.
        """
        import asyncio
        import time

        from fairlib.modules.mal.circuit_breaker import CircuitBreakerRegistry

        registry = CircuitBreakerRegistry(
            enabled=True,
            failure_threshold=failure_threshold,
            cooldown_seconds=cooldown_seconds,
        )
        injector = FaultInjector(ChaosSeed(self.seed))
        outcomes: list[str] = []

        async def _attempt(i: int) -> None:
            async def _inner() -> str:
                raise injector.provider_failure(provider, attempt=i)

            await registry.acall(provider, _inner)

        for i in range(self.steps):
            try:
                asyncio.run(_attempt(i))
                outcomes.append("ok")
            except DegradedResponse as exc:
                outcomes.append(exc.kind.value)

        time.sleep(cooldown_seconds + 0.05)

        async def _ok() -> str:
            return "recovered"

        result = asyncio.run(registry.acall(provider, _ok))
        outcomes.append(f"probe:{result}")
        outcomes.append(f"state:{registry.state_of(provider).value}")
        return outcomes


_SCENARIOS: Mapping[str, ChaosScenario] = {
    "breaker_storm": ChaosScenario(
        name="breaker_storm",
        seed=71,
        steps=4,
        fault_kinds=(FaultKind.PROVIDER_FAILURE,),
    ),
    "mixed_faults": ChaosScenario(
        name="mixed_faults",
        seed=3701,
        steps=6,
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
    """Return a registered scenario by name."""
    try:
        return _SCENARIOS[name]
    except KeyError:
        raise KeyError(f"Unknown chaos scenario: {name!r}") from None


def registered_scenarios() -> Iterator[ChaosScenario]:
    """Iterate all built-in scenario definitions."""
    return iter(_SCENARIOS.values())
