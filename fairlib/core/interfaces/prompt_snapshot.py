"""Abstract prompt-run snapshot contracts."""

from __future__ import annotations

import abc
from pathlib import Path
from typing import Any, Mapping


class AbstractPromptRunSnapshot(abc.ABC):
    """Structured snapshot of every prompt configuration that shaped a run."""

    @abc.abstractmethod
    def to_dict(self) -> dict[str, Any]: ...

    @abc.abstractmethod
    def save(self, path: str | Path, *, format: str | None = None) -> Path: ...

    @classmethod
    @abc.abstractmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "AbstractPromptRunSnapshot": ...

    @classmethod
    @abc.abstractmethod
    def load(cls, path: str | Path) -> "AbstractPromptRunSnapshot": ...

    @abc.abstractmethod
    def deterministic_dict(self) -> dict[str, Any]:
        """Return a diff-friendly view with non-deterministic metadata removed."""


__all__ = ["AbstractPromptRunSnapshot"]
