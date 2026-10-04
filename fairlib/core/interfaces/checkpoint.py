"""Abstract checkpoint contracts for agent history-position bookmarks."""

from __future__ import annotations

import abc
from pathlib import Path
from typing import Any, Mapping, Self


class AbstractCheckpoint(abc.ABC):
    """Versioned bookmark anchored to an agent memory history position."""

    @abc.abstractmethod
    def to_dict(self) -> dict[str, Any]:
        """Return the checkpoint as strict JSON data.

        The result holds only dict, list, str, int, float (finite), bool and
        None, with str keys and valid UTF-8 text, so it writes and reads
        back equal; an enum member is written as its value. fairlib checks
        what it writes with fairlib.core.persistence.strict_json_data, which
        refuses anything else with ConfigurationError naming the key path.
        """

    @classmethod
    @abc.abstractmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Self:
        """Load a checkpoint from a mapping."""

    @abc.abstractmethod
    def save(self, path: str | Path) -> Path:
        """Persist this checkpoint and return the path written.

        The written data follows the to_dict rule; a value that breaks it is
        refused with ConfigurationError before anything is written.
        """

    @classmethod
    @abc.abstractmethod
    def load(cls, path: str | Path) -> Self:
        """Load a checkpoint from disk."""


__all__ = ["AbstractCheckpoint"]
