# <NOT_REVIEWED>
"""Contracts for two-sided RAG grounding and citation verification."""

from __future__ import annotations

import abc
import asyncio
from typing import Optional, Sequence

from fairlib.core.grounding import (
    CitationReport,
    GroundedContext,
    SourceLookupResult,
)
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

    async def alookup(self, locator: str) -> SourceLookupResult:
        """Async wrapper around lookup."""
        return await asyncio.to_thread(self.lookup, locator)


class AbstractCitationVerifier(abc.ABC):
    """Verify citations in generated text against a grounded context."""

    @abc.abstractmethod
    def verify(
        self,
        text: str,
        context: GroundedContext,
        *,
        lookup: Optional[AbstractSourceLookup] = None,
    ) -> CitationReport:
        """Check citations against the injected set; lookup is optional.

        Without a lookup, any citation that resolves to an injected source
        is verified. With a lookup, sources that carry locators are also
        checked for external reachability.
        """

    async def averify(
        self,
        text: str,
        context: GroundedContext,
        *,
        lookup: Optional[AbstractSourceLookup] = None,
    ) -> CitationReport:
        """Async wrapper around verify."""
        return await asyncio.to_thread(self.verify, text, context, lookup=lookup)
