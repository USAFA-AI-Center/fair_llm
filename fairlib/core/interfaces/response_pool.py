# <NOT_REVIEWED>
"""The saved cursor state of a ResponsePool."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ResponsePoolState:
    """Serializable cursor state for a ResponsePool."""

    index: int


__all__ = ["ResponsePoolState"]
