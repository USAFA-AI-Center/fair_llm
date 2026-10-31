# <NOT_REVIEWED>
# memory/vector_inmemory.py

"""In-memory implementation of the AbstractVectorStore interface.

A lightweight, non-persistent store for quick prototyping, tests, and learning how
vector stores fit into a RAG pipeline, without standing up an external database. It does
no real vector math - it just keeps the Documents it is given and returns the first k on a
search - but it honours the AbstractVectorStore contract (Documents in, Documents out).
"""

from typing import Any, Dict, List, Mapping, Optional

from fairlib.core.interfaces.memory import AbstractVectorStore
from fairlib.core.log import get_logger
from fairlib.core.metadata_filter import checked_metadata_filter
from fairlib.core.types import Document
from fairlib.modules.memory.filters import metadata_matches

logger = get_logger(__name__)


class InMemoryVectorStore(AbstractVectorStore):
    """
    A simple in-memory vector store. Useful for testing, demos, or understanding how
    vector stores work without using an external DB.

    Limitations:
        - No real vector math (no embedding comparisons or distance calculations)
        - No persistence (data is lost when process exits)
    """

    def __init__(self):
        # Documents keyed by a hash of their content, so re-adding identical content is a no-op.
        self.documents: Dict[str, Document] = {}

    def add_documents(self, documents: List[Document]) -> None:
        """
        Stores documents in memory, keyed by a hash of their text content.
        Note: embedding generation is skipped here for simplicity.
        """
        for doc in documents:
            self.documents[str(hash(doc.page_content))] = doc
        logger.info(f"Added {len(documents)} documents to in-memory store.")

    def similarity_search(
        self,
        query: str,
        k: int = 5,
        *,
        metadata_filter: Optional[Mapping[str, Any]] = None,
        **kwargs: Any,
    ) -> List[Document]:
        """
        Returns the first k stored documents matching optional metadata filters.
        No similarity is computed; query is ignored. The filter is read
        through checked_metadata_filter first, so one outside the vocabulary
        is refused with ConfigurationError even on an empty store.
        """
        checked = checked_metadata_filter(metadata_filter)
        matches = [
            doc
            for doc in self.documents.values()
            if metadata_matches(doc.metadata, checked)
        ]
        return matches[:k]
