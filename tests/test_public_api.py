<NOT_REVIEWED>
# tests/test_public_api.py
"""Guards for the fairlib top-level API surface.

Downstream consumers import public symbols from the fairlib package
root, so symbols promoted to the root are locked here: each must
resolve through the lazy loader and be listed in __all__.
"""

import pytest

import fairlib

PROMOTED_NAMES = [
    "TextResult",
    "WorkerSummaryResult",
    "ToolOutput",
    "StringInput",
    "CapabilityBag",
    "attenuate",
    "BreakerState",
    "CircuitBreakerRegistry",
    "AbstractModelManager",
    "ModelManager",
    "load_agent",
    "save_agent_config",
    "DocumentProcessor",
    "create_mcp_enhanced_registry",
    "AbstractCommunicator",
    "InMemoryCommunicator",
    "CrossEncoderRerankingRetriever",
]


@pytest.mark.parametrize("name", PROMOTED_NAMES)
def test_promoted_name_resolves_from_root(name):
    assert getattr(fairlib, name) is not None


@pytest.mark.parametrize("name", PROMOTED_NAMES)
def test_promoted_name_listed_in_all(name):
    assert name in fairlib.__all__


def test_every_public_name_resolves_from_root():
    # The whole advertised surface, not just the latest promotions: every
    # name in __all__ must resolve through the lazy loader.
    for name in fairlib.__all__:
        assert getattr(fairlib, name) is not None, name


def test_all_has_no_duplicates():
    assert len(fairlib.__all__) == len(set(fairlib.__all__))
