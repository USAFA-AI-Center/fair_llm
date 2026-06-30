"""Abstract response-pool contracts for deterministic template cycling."""

from __future__ import annotations

import abc
from dataclasses import dataclass
from typing import Mapping, Sequence


@dataclass(frozen=True)
class ResponsePoolState:
    """Serializable cursor state for a ResponsePool."""

    index: int


class AbstractResponsePool(abc.ABC):
    """Cycle deterministically through a non-empty set of templates."""

    @property
    @abc.abstractmethod
    def templates(self) -> Sequence[str]:
        ...

    @abc.abstractmethod
    def next(self) -> str:
        ...

    @abc.abstractmethod
    def peek(self) -> str:
        ...

    @abc.abstractmethod
    def render(self, **values: object) -> str:
        ...

    @abc.abstractmethod
    def state(self) -> ResponsePoolState:
        ...

    @abc.abstractmethod
    def load_state(self, state: "ResponsePoolState | Mapping[str, int]") -> None:
        ...


__all__ = ["AbstractResponsePool", "ResponsePoolState"]
