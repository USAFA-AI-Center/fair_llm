# <NOT_REVIEWED>
# fairlib.modules.memory/retriever.py
"""
This module provides a concrete implementation of the AbstractRetriever interface.
Retrievers are responsible for fetching relevant information from a vector store.
"""

from dataclasses import dataclass
from typing import Any, List, Mapping, Optional

from fairlib.core.interfaces.memory import AbstractRetriever, AbstractVectorStore
from fairlib.core.log import get_logger
from fairlib.core.types import Document

logger = get_logger(__name__)


@dataclass(frozen=True)
class HybridRetrievalResult:
    """Two-stage retrieval result for preload-vs-explore RAG flows."""

    preloaded: List[Document]
    deferred_query: str
    deferred_top_k: int
    metadata_filter: Optional[Mapping[str, Any]] = None


class SimpleRetriever(AbstractRetriever):
    """
    A straightforward implementation of the AbstractRetriever interface.

    This class acts as a thin wrapper around a vector store. Its primary role
    is to expose the vector store's search functionality to the rest of the
    framework (e.g., to a RetrieverTool used by an agent) in a standardized way.
    It aligns with the design that the Vector Store itself handles the embedding
    of queries.
    """

    def __init__(self, vector_store: AbstractVectorStore):
        """
        Initializes the SimpleRetriever.

        Args:
            vector_store: An initialized, concrete instance of AbstractVectorStore
                          that this retriever will query against.
        """
        # The retriever's sole dependency is the vector store it will search.
        self.vector_store = vector_store
        logger.info("SimpleRetriever initialized.")

    def retrieve(
        self,
        query: str,
        top_k: int = 2,
        *,
        metadata_filter: Optional[Mapping[str, Any]] = None,
        **kwargs: Any,
    ) -> List[Document]:
        """
        Synchronously retrieves the top_k relevant documents for a query.

        This method implements the abstract method from AbstractRetriever and
        delegates the search operation directly to the vector store.

        Args:
            query: The raw text query from the user.
            top_k: The number of documents to retrieve.
            **kwargs: Placeholder for any additional search parameters.

        Returns:
            A list of Document objects, each containing the content and metadata
            of a relevant document chunk.
        """
        # Preserve the historical contract: arbitrary kwargs are ignored. Only
        # explicit metadata filters are forwarded to stores that support them.
        filter_value = (
            metadata_filter if metadata_filter is not None else kwargs.get("filters")
        )
        if filter_value is None:
            return self.vector_store.similarity_search(query, k=top_k)
        return self.vector_store.similarity_search(
            query,
            k=top_k,
            metadata_filter=filter_value,
        )

    async def aretrieve(
        self,
        query: str,
        top_k: int = 5,
        *,
        metadata_filter: Optional[Mapping[str, Any]] = None,
        **kwargs: Any,
    ) -> List[Document]:
        """
        Asynchronously retrieves the top_k relevant documents for a query.

        This method implements the abstract method from AbstractRetriever and
        delegates the async search operation to the vector store.

        Args:
            query: The raw text query from the user.
            top_k: The number of documents to retrieve.
            **kwargs: Placeholder for any additional search parameters.

        Returns:
            A list of Document objects.
        """
        # Await the asynchronous search method of the vector store.
        filter_value = (
            metadata_filter if metadata_filter is not None else kwargs.get("filters")
        )
        if filter_value is None:
            return await self.vector_store.asimilarity_search(query, k=top_k)
        return await self.vector_store.asimilarity_search(
            query,
            k=top_k,
            metadata_filter=filter_value,
        )

    def retrieve_hybrid(
        self,
        query: str,
        *,
        preload_k: int = 2,
        explore_k: int = 5,
        metadata_filter: Optional[Mapping[str, Any]] = None,
        **kwargs: Any,
    ) -> HybridRetrievalResult:
        """Preload high-signal context and leave a deferred retrieval budget.

        The caller can inject preloaded into the prompt up front, then expose
        deferred_query and deferred_top_k to a retrieval tool so the agent can
        explore additional context only when needed.
        """

        preloaded = self.retrieve(
            query,
            top_k=preload_k,
            metadata_filter=metadata_filter,
            **kwargs,
        )
        return HybridRetrievalResult(
            preloaded=preloaded,
            deferred_query=query,
            deferred_top_k=explore_k,
            metadata_filter=metadata_filter,
        )
