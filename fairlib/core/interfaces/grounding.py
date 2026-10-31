# <NOT_REVIEWED>
"""Contracts for two-sided RAG grounding: the context builder and the source lookup."""

from __future__ import annotations

import abc
from typing import Awaitable, Callable, Sequence

from fairlib.core.grounding import GroundedContext, SourceLookupResult
from fairlib.core.types import Document


class AbstractGroundedContextBuilder(abc.ABC):
    """Turn retrieved documents into numbered sources and a cite-only prompt."""

    @abc.abstractmethod
    def build(
        self,
        documents: Sequence[Document],
        *,
        start_index: int = 1,
    ) -> GroundedContext:
        """Number documents starting at start_index and return the context."""


SourceLookup = Callable[[str], Awaitable[SourceLookupResult]]
"""An async callable that checks one external locator (URL or DOI) without guessing.

It answers with a SourceLookupResult whose status is one of three:
found: the locator exists.
absent: the check ran and the locator does not exist.
unavailable: the check could not complete.

An unreachable source answers unavailable, never a raise. A raise, a FairlibError,
says the lookup itself has broken.
"""
