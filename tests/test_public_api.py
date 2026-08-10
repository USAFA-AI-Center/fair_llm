# tests/test_public_api.py
"""Guards for the fairlib top-level API surface.

The tutorial series imports everything it teaches from the fairlib
package root, so symbols promoted to the root for that purpose are
locked here: each must resolve through the lazy loader and be listed
in __all__.
"""

import pytest

import fairlib

PROMOTED_NAMES = [
    "TextResult",
    "ToolOutput",
    "StringInput",
    "BreakerState",
    "CircuitBreakerRegistry",
    "load_agent",
    "save_agent_config",
    "DocumentProcessor",
    "create_mcp_enhanced_registry",
]


@pytest.mark.parametrize("name", PROMOTED_NAMES)
def test_promoted_name_resolves_from_root(name):
    assert getattr(fairlib, name) is not None


@pytest.mark.parametrize("name", PROMOTED_NAMES)
def test_promoted_name_listed_in_all(name):
    assert name in fairlib.__all__
