# <NOT_REVIEWED>
# fairlib/modules/memory/retriever.py
"""
This module provides a concrete implementation of the AbstractRetriever interface.
Retrievers are responsible for fetching relevant information from a vector store.
"""

from typing import Any, List, Mapping, Optional

from fairlib.core.interfaces.memory import AbstractRetriever, AbstractVectorStore
from fairlib.core.log import get_logger
from fairlib.core.types import Document

logger = get_logger(__name__)


class SimpleRetriever(AbstractRetriever):
    """
    A straightforward implementation of the AbstractRetriever interface.

    This class acts as a thin wrapper around a vector store. Its primary role
    is to expose the vector store's search functionality to the rest of the
    framework (e.g., to a RetrieverTool used by an agent) in a standardized way.
    It aligns with the design that the Vector Store itself handles the embedding
    of queries.
    """

    supports_metadata_filter = True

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

    async def aretrieve(
        self,
        query: str,
        top_k: int = 5,
        *,
        metadata_filter: Optional[Mapping[str, Any]] = None,
    ) -> List[Document]:
        """Return the store's top_k nearest documents for query that match the filter."""
        return await self.vector_store.asimilarity_search(
            query, k=top_k, metadata_filter=metadata_filter
        )
