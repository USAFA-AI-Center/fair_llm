"""Abstract checkpoint contracts for agent history-position bookmarks."""

from __future__ import annotations

import abc
from pathlib import Path
from typing import Any, Mapping, Self


class AbstractCheckpoint(abc.ABC):
    """Versioned bookmark anchored to an agent memory history position."""

    @abc.abstractmethod
    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable representation."""

    @classmethod
    @abc.abstractmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Self:
        """Load a checkpoint from a mapping."""

    @abc.abstractmethod
    def save(self, path: str | Path) -> Path:
        """Persist this checkpoint and return the path written."""

    @classmethod
    @abc.abstractmethod
    def load(cls, path: str | Path) -> Self:
        """Load a checkpoint from disk."""


__all__ = ["AbstractCheckpoint"]
