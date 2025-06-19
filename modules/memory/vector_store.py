# memory/vector_store.py

from typing import List, Dict, Any, Optional
from core.interfaces.memory import AbstractVectorStore, AbstractEmbedder

"""
This module provides concrete implementations of the AbstractVectorStore interface.
Vector stores are specialized databases that store numerical representations
(embeddings) of text and allow for efficient similarity searching. They are a
core component of any RAG system.
"""

# Original implementation from your project
class InMemoryVectorStore(AbstractVectorStore):
    """A simple in-memory vector store for demonstration purposes."""
    def __init__(self):
        self.vectors: Dict[str, List[float]] = {}
        self.documents: Dict[str, str] = {}

    def add_documents(self, documents: List[str], metadatas: Optional[List[Dict[str, Any]]] = None):
        """In a real implementation, this would embed and store the documents."""
        for doc in documents:
            # Using hash as a simple ID and placeholder for an embedding
            doc_id = str(hash(doc))
            self.documents[doc_id] = doc
            self.vectors[doc_id] = [] # Placeholder for actual vector
        print(f"Added {len(documents)} documents to in-memory store.")

    def similarity_search(self, query: str, k: int = 5) -> List[str]:
        """
        In a real implementation, this would find the most similar documents.
        For this demo class, it just returns the first k documents.
        """
        return list(self.documents.values())[:k]


# New, production-ready implementation
class ChromaDBVectorStore(AbstractVectorStore):
    """
    A vector store implementation that uses ChromaDB as the backend.

    ChromaDB is a popular open-source vector database that can be run in-memory
    or as a separate client-server application.
    """
    def __init__(self, embedder: AbstractEmbedder, client: Any, collection_name: str = "fair_llm_collection"):
        """
        Initializes the ChromaDBVectorStore.

        To use this class, you must first install chromadb:
        `pip install chromadb`

        Args:
            embedder: An object that conforms to the AbstractEmbedder interface,
                      used to convert text to vectors.
            client: An active ChromaDB client instance (e.g., chromadb.Client()).
            collection_name: The name of the collection to use within ChromaDB.
        """
        try:
            import chromadb
        except ImportError:
            raise ImportError("ChromaDB is not installed. Please install it with `pip install chromadb`")

        self.embedder = embedder
        self.client = client
        # Get or create the collection in ChromaDB.
        self.collection = self.client.get_or_create_collection(name=collection_name)

    def add_documents(self, documents: List[str], metadatas: Optional[List[Dict[str, Any]]] = None):
        """
        Embeds documents and adds them to the ChromaDB collection.
        """
        if not documents:
            return

        embeddings = self.embedder.embed_documents(documents)
        ids = [str(hash(doc)) for doc in documents]
        
        self.collection.add(
            embeddings=embeddings,
            documents=documents,
            metadatas = [{"source": f"chunk_{i}"} for i in range(len(documents))],  # fallback option
            ids=ids
        )


    def similarity_search(self, query: str, k: int = 5) -> List[str]:
        """
        Performs a similarity search for a given query.
        """
        if not query:
            return []

        query_embedding = self.embedder.embed_query(query)
        
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=k
        )
        
        return results['documents'][0] if results and results['documents'] else []
