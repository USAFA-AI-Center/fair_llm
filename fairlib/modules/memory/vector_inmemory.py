# memory/vector_inmemory.py

"""In-memory implementation of the AbstractVectorStore interface.

A lightweight, non-persistent store for quick prototyping, tests, and learning how
vector stores fit into a RAG pipeline, without standing up an external database. It does
no real vector math - it just keeps the Documents it is given and returns the first k on a
search - but it honours the AbstractVectorStore contract (Documents in, Documents out).
"""

import logging
from typing import Dict, List

from fairlib.core.interfaces.memory import AbstractVectorStore
from fairlib.core.types import Document

logger = logging.getLogger(__name__)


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

    def similarity_search(self, query: str, k: int = 5) -> List[Document]:
        """
        Returns the first k stored documents. No similarity is computed; query is ignored.
        """
        return list(self.documents.values())[:k]
