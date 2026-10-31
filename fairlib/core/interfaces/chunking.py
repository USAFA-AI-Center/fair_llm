# <NOT_REVIEWED>
"""The chunking contract: how a document's text is cut into chunks for RAG ingestion."""

from __future__ import annotations

from typing import Awaitable, Callable

Chunker = Callable[[str, int], Awaitable[list[str]]]
"""An async callable that cuts text into chunks, given text and max_chars.

DocumentProcessor.split_text takes one as its strategy, beside the names "semantic",
"sentence" and "fixed". Empty text gives no chunks. Every chunk comes from the text,
though it may normalize whitespace. A chunk stays within max_chars where the text
allows, so a unit the chunker will not cut, such as a whole word, may stand over it.
The same arguments give the same chunks. What cannot be chunked refuses with a
FairlibError.
"""
