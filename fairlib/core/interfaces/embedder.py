# <NOT_REVIEWED>
import abc
import asyncio
from typing import List


class AbstractEmbedder(abc.ABC):
    """
    An abstract interface for text embedding models.

    An embedder converts text into dense numerical vectors for semantic search
    and RAG. It distinguishes embedding a batch of documents (for ingestion
    into a vector store) from embedding a single query string (for a search).
    """

    @abc.abstractmethod
    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """Embeds a list of documents into a list of vectors."""
        ...

    async def aembed_documents(self, texts: List[str]) -> List[List[float]]:
        """Asynchronously embeds a list of documents."""
        return await asyncio.to_thread(self.embed_documents, texts)

    @abc.abstractmethod
    def embed_query(self, text: str) -> List[float]:
        """Embeds a single query string into a vector."""
        ...

    async def aembed_query(self, text: str) -> List[float]:
        """Asynchronously embeds a single query."""
        return await asyncio.to_thread(self.embed_query, text)
