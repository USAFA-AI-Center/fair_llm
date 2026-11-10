# <NOT_REVIEWED>
# tests/test_collection_freeze.py
"""The collected test tree is out of the collector's way for the whole run."""

from __future__ import annotations

import gc

import pytest


def test_the_collected_tree_is_frozen(request: pytest.FixtureRequest) -> None:
    node = request.node
    assert not any(tracked is node for tracked in gc.get_objects())
