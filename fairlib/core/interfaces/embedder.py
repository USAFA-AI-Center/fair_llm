# <REVIEWED_APPROVED>
# fairlib/core/interfaces/embedder.py
"""The embedder contract."""

import abc
from typing import List


class AbstractEmbedder(abc.ABC):
    """Converts text into dense vectors for semantic search and RAG.

    Both members are async, and an implementation hands blocking work (a local
    model, a socket) off the event loop. Every vector an embedder returns has
    one length and holds finite floats, and a query shares the space of the
    documents. A failure raises a FairlibError, as does a text past an input limit
    the embedder has. fairlib.conformance.EmbedderCase proves all of it.
    """

    @abc.abstractmethod
    async def aembed_documents(self, texts: List[str]) -> List[List[float]]:
        """Return one vector per text, in order; no texts answer an empty list."""
        ...

    @abc.abstractmethod
    async def aembed_query(self, text: str) -> List[float]:
        """Return the vector of one query."""
        ...
