"""Deterministic response-template cycling utilities.

ResponsePool is a tiny primitive for places that need varied but predictable
fallback, redirect, hint, or tutor phrasing.  It intentionally avoids randomness:
callers can write stable tests, reproduce demos, and keep multi-process behavior
simple by storing the integer cursor if they need to resume a cycle.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Iterator, Mapping, Sequence

from fairlib.core.errors import ConfigurationError


@dataclass(frozen=True)
class ResponsePoolState:
    """Serializable cursor state for a :class:`ResponsePool`."""

    index: int


class ResponsePool:
    """Cycle deterministically through a non-empty set of templates.

    Args:
        templates: Ordered response strings.  Empty strings are rejected rather
            than silently skipped, because accidental blank fallbacks are almost
            always a bug.
        start_index: Zero-based cursor.  Values outside the template range are
            wrapped with modulo arithmetic, which makes persisted cursors robust
            to a process restart.

    Examples:
        >>> pool = ResponsePool(["Try this", "Let's redirect"])
        >>> pool.next()
        'Try this'
        >>> pool.next()
        "Let's redirect"
        >>> pool.next()
        'Try this'
    """

    def __init__(self, templates: Iterable[str], *, start_index: int = 0) -> None:
        items = tuple(templates)
        if not items:
            raise ConfigurationError("ResponsePool requires at least one template.")
        if any(not isinstance(item, str) for item in items):
            raise ConfigurationError("ResponsePool templates must all be strings.")
        if any(item == "" for item in items):
            raise ConfigurationError("ResponsePool templates must not be empty strings.")
        self._templates: tuple[str, ...] = items
        self._index = int(start_index) % len(self._templates)

    @property
    def templates(self) -> Sequence[str]:
        """The immutable template sequence backing this pool."""

        return self._templates

    @property
    def index(self) -> int:
        """The index that will be returned on the next call to :meth:`next`."""

        return self._index

    def next(self) -> str:
        """Return the next template and advance the cursor by one."""

        template = self._templates[self._index]
        self._index = (self._index + 1) % len(self._templates)
        return template

    def render(self, **values: object) -> str:
        """Return the next template formatted with ``str.format`` values."""

        return self.next().format(**values)

    def peek(self) -> str:
        """Return the next template without advancing the cursor."""

        return self._templates[self._index]

    def reset(self, index: int = 0) -> None:
        """Reset the cursor.  Out-of-range values wrap modulo the pool length."""

        self._index = int(index) % len(self._templates)

    def state(self) -> ResponsePoolState:
        """Return a serializable cursor snapshot."""

        return ResponsePoolState(index=self._index)

    def load_state(self, state: ResponsePoolState | Mapping[str, int]) -> None:
        """Restore the cursor from :meth:`state` or a compatible mapping."""

        if isinstance(state, ResponsePoolState):
            index = state.index
        else:
            index = int(state["index"])
        self.reset(index)

    def __iter__(self) -> Iterator[str]:
        """Yield templates forever, advancing the same cursor as :meth:`next`."""

        while True:
            yield self.next()

    def __call__(self, **values: object) -> str:
        """Alias for :meth:`render`, convenient when passing as a callback."""

        return self.render(**values)


# TemplateCycler is the issue wording; keep it as a friendly alias.
TemplateCycler = ResponsePool

__all__ = ["ResponsePool", "ResponsePoolState", "TemplateCycler"]
