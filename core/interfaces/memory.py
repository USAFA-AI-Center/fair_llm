# core/interfaces/memory.py

from abc import ABC, abstractmethod
from typing import List, Dict, Any, Optional
from ..message import Message

"""
This module defines the abstract interfaces for all memory-related components
in the framework. These contracts ensure that different memory systems and their
sub-components (like vector stores and embedders) are interchangeable.
"""

class AbstractMemory(ABC):
    """
    A high-level interface for an agent's memory. This could be short-term
    (working memory) or long-term (knowledge base).
    """
    @abstractmethod
    def add_message(self, message: Message):
        """Adds a message to the memory."""
        pass

    @abstractmethod
    def get_history(self) -> List[Message]:
        """Retrieves the full conversational history."""
        pass

    @abstractmethod
    def clear(self):
        """Clears the memory of all messages."""
        pass


class AbstractEmbedder(ABC):
    """
    An interface for a class that can convert text into numerical vectors (embeddings).
    """
    @abstractmethod
    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """
        Creates embeddings for a list of documents.

        Args:
            texts: A list of document contents to embed.

        Returns:
            A list of embeddings, where each embedding is a list of floats.
        """
        pass

    @abstractmethod
    def embed_query(self, text: str) -> List[float]:
        """
        Creates an embedding for a single query text.

        Args:
            text: The single query string to embed.

        Returns:
            The embedding for the query as a list of floats.
        """
        pass


class AbstractVectorStore(ABC):
    """
    An interface for a vector database. This component stores document embeddings
    and allows for efficient similarity searching.
    """
    @abstractmethod
    def add_documents(self, documents: List[str], metadatas: Optional[List[Dict[str, Any]]] = None):
        """
        Adds documents to the vector store. The implementation should handle
        embedding the documents before storage.

        Args:
            documents: A list of text documents to add.
            metadatas: An optional list of metadata dictionaries corresponding
                       to each document.
        """
        pass

    @abstractmethod
    def similarity_search(self, query: str, k: int = 5) -> List[str]:
        """
        Finds the `k` most similar documents to a given query string. The
        implementation should handle embedding the query internally.

        Args:
            query: The text query to search for.
            k: The number of similar documents to return.

        Returns:
            A list of the k most similar document contents.
        """
        pass

