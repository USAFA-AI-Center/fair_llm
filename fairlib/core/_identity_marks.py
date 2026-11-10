# <NOT_REVIEWED>
# fairlib/core/_identity_marks.py
"""A mark on objects by identity that lasts as long as each object lives."""

from __future__ import annotations

import weakref
from typing import Dict


class IdentityMarks:
    """Objects marked by identity while they live.

    Each mark is keyed by id() and holds a weak reference, so a mark never
    keeps its object alive, it leaves when the object is collected, and an
    object that later reuses the id is not read as marked.
    """

    def __init__(self) -> None:
        self._held: Dict[int, "weakref.ref[BaseException]"] = {}

    def mark(self, value: BaseException) -> None:
        """Mark value for as long as it lives."""
        key = id(value)
        self._held[key] = weakref.ref(value, lambda _: self._held.pop(key, None))

    def holds(self, value: object) -> bool:
        """Whether value itself was marked, by identity."""
        held = self._held.get(id(value))
        return held is not None and held() is value

    def __len__(self) -> int:
        """How many marked objects are still alive."""
        return len(self._held)
