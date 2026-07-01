import pytest

from fairlib.modules.mal.circuit_breaker import CircuitBreakerRegistry


@pytest.fixture(autouse=True)
def _reset_circuit_breaker_registries():
    """Prevent cross-test and subset-run poisoning from shared breaker state."""
    yield
    CircuitBreakerRegistry.reset_all()
