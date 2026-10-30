# <NOT_REVIEWED>
"""Contracts for two-sided RAG grounding: the context builder and the source lookup."""

from __future__ import annotations

import abc
from typing import Sequence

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


class AbstractSourceLookup(abc.ABC):
    """Look up an external locator (URL or DOI) without guessing existence."""

    @abc.abstractmethod
    def lookup(self, locator: str) -> SourceLookupResult:
        """Check one locator.

        found: the locator exists.
        absent: the check ran and the locator does not exist.
        unavailable: the check could not complete.
        """
