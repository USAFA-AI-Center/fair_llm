# <NOT_REVIEWED>
"""The chunking contract: how a document's text is cut into chunks for RAG ingestion."""

from typing import Protocol


class ChunkingStrategy(Protocol):
    """Protocol implemented by document chunkers.

    DocumentProcessor.split_text takes one as its strategy argument, beside
    the names "semantic", "sentence" and "fixed". A protocol rather than an
    ABC: any object with a split_text method of this shape is a strategy,
    so a chunker of your own needs no base class.
    """

    def split_text(self, text: str, *, max_chars: int) -> list[str]:
        """Split text into chunks whose size is bounded where possible."""
        ...
