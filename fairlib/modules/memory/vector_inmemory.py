# memory/vector_inmemory.py

"""In-memory implementation of the AbstractVectorStore interface.

A lightweight, non-persistent store for quick prototyping, tests, and learning how
vector stores fit into a RAG pipeline, without standing up an external database.
"""

from typing import Any, Dict, List, Optional

from fairlib.core.interfaces.memory import AbstractVectorStore


class InMemoryVectorStore(AbstractVectorStore):
    """
    A simple in-memory vector store. This class is useful for testing,
    demos, or understanding how vector stores work without using an external DB.

    Limitations:
        - No real vector math (no embedding comparisons or distance calculations)
        - No persistence (data is lost when process exits)
    """
    def __init__(self):
        # `vectors` stores empty placeholders for now, indexed by hashed document IDs.
        self.vectors: Dict[str, List[float]] = {}

        # `documents` stores the actual document strings, keyed by the same ID.
        self.documents: Dict[str, str] = {}

    def add_documents(self, documents: List[str], metadatas: Optional[List[Dict[str, Any]]] = None):
        """
        Stores documents in memory using a hash of the text as a unique ID.
        Note: Embedding generation is skipped here for simplicity.

        Args:
            documents: A list of text chunks to store.
            metadatas: Unused in this version, but kept for interface compatibility.
        """
        for doc in documents:
            doc_id = str(hash(doc))  # Use the hash of the text as a simple unique ID.
            self.documents[doc_id] = doc
            self.vectors[doc_id] = []  # Placeholder for a real vector (not used in demo)

        print(f"Added {len(documents)} documents to in-memory store.")

    def similarity_search(self, query: str, k: int = 5) -> List[str]:
        """
        Returns the first `k` documents from memory. No similarity is computed.

        Args:
            query: Ignored in this implementation.
            k: Number of documents to return.

        Returns:
            A list of up to `k` documents.
        """
        return list(self.documents.values())[:k]
