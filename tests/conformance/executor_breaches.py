# <NOT_REVIEWED>
# tests/conformance/executor_breaches.py
"""Executor seams the conformance tests break, to prove a suite row reads them."""

import dataclasses
from typing import Callable

import pytest

from fairlib.core import tool_executor


def scope_with(monkeypatch: pytest.MonkeyPatch, **made: Callable[[], object]) -> None:
    """Every run scope the executor opens sets each field to what its maker gives."""

    @dataclasses.dataclass
    class _Scope(tool_executor._RunScope):
        def __post_init__(self) -> None:
            for name, maker in made.items():
                setattr(self, name, maker())

    monkeypatch.setattr(tool_executor, "_RunScope", _Scope)


def never_delegated(monkeypatch: pytest.MonkeyPatch) -> None:
    """A run opened inside a dispatch reads as a run of its own."""
    scope_with(monkeypatch, delegated=lambda: False)
