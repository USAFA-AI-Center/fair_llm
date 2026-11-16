# <REVIEWED_APPROVED>
# fairlib/core/interfaces/grounding.py
"""Contracts for two-sided RAG grounding: the context builder and the source lookup."""

from __future__ import annotations

from typing import Awaitable, Callable, Sequence

from fairlib.core.grounding import GroundedContext, SourceLookupResult
from fairlib.core.types import Document

GroundedContextBuilder = Callable[[Sequence[Document], int], Awaitable[GroundedContext]]
"""An async callable that turns retrieved documents into sources and the block a model reads.

Its arguments are documents and start_index, the place in the run's numbering of
the first document.

It returns one GroundedSource per document, in order, whose content carries that
document's text.

Each source gets a marker no other source has, and a call whose start_index follows
the last source of an earlier call gives markers that do not collide with that call.
A document's marker depends only on that document and its place, start_index plus
its offset: the same document at the same place gets the same marker on every call,
whatever else the call holds, so a passage shown again reads with the marker it was
first given.

Each source's marker appears in prompt_block.

A model cites a source by copying its marker verbatim, and the citation path finds
exactly those characters in an answer, so a marker is a distinctive token: prose
does not contain it by chance, and it is not a URL or a DOI. Only the [S<n>] family
has a grammar, so an invented [S9] is caught as not found, and an invented marker of
another form is not seen.

Retrieved text is untrusted data. prompt_block frames it as data, and a marker of
another source written inside a passage is neutralized, so that passage cannot
forge a citation. escape_grounding_delimiters does this for the [S<n>] family.

Empty input gives a context with no sources and no raise. What cannot be built
refuses with a FairlibError.
"""


SourceLookup = Callable[[str], Awaitable[SourceLookupResult]]
"""An async callable that checks one external locator (URL or DOI) without guessing.

It answers with a SourceLookupResult whose status is one of three:
found: the locator exists.
absent: the check ran and the locator does not exist.
unavailable: the check could not complete.

An unreachable source answers unavailable, never a raise. A raise, a FairlibError,
says the lookup itself has broken.
"""
