# memory/vector_chroma.py

"""ChromaDB-backed implementation of the AbstractVectorStore interface.

A production-ready vector store using ChromaDB's native Python client for embedding
storage and similarity search in a RAG pipeline. ChromaDB is an optional dependency,
imported lazily so the rest of the framework does not require it.
"""

from typing import Any, Dict, List, Optional

from fairlib.core.interfaces.memory import AbstractEmbedder, AbstractVectorStore


class ChromaDBVectorStore(AbstractVectorStore):
    """
    A full-featured vector store implementation backed by ChromaDB.

    ChromaDB is a high-performance, open-source vector database that supports
    similarity search, filtering, and more. This implementation uses ChromaDB's
    native Python client.

    Typical usage in a RAG pipeline:
        - Embed incoming documents
        - Add them to ChromaDB
        - At query time, embed the query
        - Run similarity search against stored vectors
    """

    def __init__(self, embedder: AbstractEmbedder, client: Any, collection_name: str = "fair_llm_collection"):
        """
        Constructor for ChromaDBVectorStore.

        Args:
            embedder: An object that provides `embed_documents()` and `embed_query()` methods.
                      Must implement AbstractEmbedder.
            client: A ChromaDB client object (typically from `chromadb.Client()`).
            collection_name: Name of the ChromaDB collection to use or create.
        """
        try:
            import chromadb  # Just to confirm the library is installed
        except ImportError:
            raise ImportError("ChromaDB is not installed. Run `pip install chromadb` to use this backend.")

        self.embedder = embedder
        self.client = client
        self.collection = self.client.get_or_create_collection(name=collection_name)

    def add_documents(self, documents: List[str], metadatas: Optional[List[Dict[str, Any]]] = None):
        """
        Embeds documents using the provided embedder, and adds them to the ChromaDB collection.

        Args:
            documents: A list of raw document strings to embed and store.
            metadatas: Optional metadata dictionaries. Each dict should contain at least one key-value pair.
                When omitted, a default per-chunk source metadata is generated, since ChromaDB
                requires non-empty metadata.
        """
        if not documents:
            return  # Nothing to do

        # Convert documents to vectors
        embeddings = self.embedder.embed_documents(documents)

        # Generate unique IDs for each document (based on hash of content)
        ids = [str(hash(doc)) for doc in documents]

        # Ensure metadatas is a non-empty dict per document (required by ChromaDB)
        metadatas = metadatas if metadatas else [{"source": f"chunk_{i}"} for i in range(len(documents))]

        # Add to ChromaDB collection
        self.collection.add(
            embeddings=embeddings,
            documents=documents,
            metadatas=metadatas,
            ids=ids
        )

    def similarity_search(self, query: str, k: int = 5) -> List[str]:
        """
        Performs semantic similarity search against the ChromaDB collection.

        Args:
            query: A natural language string.
            k: The number of top documents to retrieve based on similarity.

        Returns:
            A list of up to `k` documents, sorted by similarity to the query.
        """
        if not query:
            return []

        # Generate embedding for the query
        query_embedding = self.embedder.embed_query(query)

        # Query the ChromaDB vector index
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=k
        )

        # Return documents if found, else an empty list
        return results['documents'][0] if results and results['documents'] else []
