# memory/vector_chroma.py

"""ChromaDB-backed implementation of the AbstractVectorStore interface.

A production-ready vector store using ChromaDB's native Python client for embedding
storage and similarity search in a RAG pipeline. ChromaDB is an optional dependency,
imported lazily so the rest of the framework does not require it. Honours the
AbstractVectorStore contract (Documents in, Documents out); ChromaDB's string payloads
and metadata dicts are mapped to and from Document objects at the boundary.
"""

from typing import Any, List, Mapping, Optional

from fairlib.core.interfaces.memory import AbstractEmbedder, AbstractVectorStore
from fairlib.core.json_utils import plain_data
from fairlib.core.optional_deps import missing_extra_error
from fairlib.core.types import Document

try:
    import chromadb  # noqa: F401
except ImportError:
    chromadb = None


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

    def __init__(
        self,
        embedder: AbstractEmbedder,
        client: Any,
        collection_name: str = "fair_llm_collection",
    ):
        """
        Constructor for ChromaDBVectorStore.

        Args:
            embedder: An object that provides embed_documents() and embed_query() methods.
                      Must implement AbstractEmbedder.
            client: A ChromaDB client object (typically from chromadb.Client()).
            collection_name: Name of the ChromaDB collection to use or create.
        """
        if chromadb is None:
            missing_extra_error(
                extra="rag", purpose="ChromaDBVectorStore", package="chromadb"
            )

        self.embedder = embedder
        self.client = client
        self.collection = self.client.get_or_create_collection(name=collection_name)

    def add_documents(self, documents: List[Document]) -> None:
        """
        Embeds documents and adds them to the ChromaDB collection. Each Document's
        page_content is embedded and stored; its metadata is preserved (a default
        per-chunk source is supplied when a Document carries none, since ChromaDB
        requires non-empty metadata).
        """
        if not documents:
            return  # Nothing to do

        texts = [doc.page_content for doc in documents]
        embeddings = self.embedder.embed_documents(texts)
        ids = [str(hash(text)) for text in texts]
        # An enum member in caller metadata is written as its value, which
        # ChromaDB's metadata type check accepts.
        metadatas = [
            plain_data(
                doc.metadata if doc.metadata else {"source": f"chunk_{i}"},
                copy_leaves=False,
            )
            for i, doc in enumerate(documents)
        ]

        self.collection.add(
            embeddings=embeddings,
            documents=texts,
            metadatas=metadatas,
            ids=ids,
        )

    def similarity_search(
        self,
        query: str,
        k: int = 5,
        *,
        metadata_filter: Optional[Mapping[str, Any]] = None,
        **kwargs: Any,
    ) -> List[Document]:
        """
        Performs semantic similarity search against the ChromaDB collection and
        returns the matches as Document objects (content plus any stored metadata).

        Args:
            query: Search text to embed and query against the collection.
            k: Maximum number of matching documents to return.
            metadata_filter: Optional Chroma-compatible where filter used to
                scope results by metadata; an enum member in it is sent as
                its value.
            **kwargs: Reserved for backend-specific search options accepted by
                future vector-store implementations.
        """
        if not query or k <= 0:
            return []

        query_embedding = self.embedder.embed_query(query)
        query_kwargs = {"query_embeddings": [query_embedding], "n_results": k}
        if metadata_filter:
            # Chroma calls metadata filters where filters. Keep the public
            # fairlib interface backend-neutral while delegating to Chroma's API.
            query_kwargs["where"] = plain_data(dict(metadata_filter), copy_leaves=False)
        results = self.collection.query(**query_kwargs)

        docs = results["documents"][0] if results and results.get("documents") else []
        meta_lists = results.get("metadatas") if results else None
        metas = meta_lists[0] if meta_lists else []
        return [
            Document(
                page_content=text,
                metadata=(metas[i] if i < len(metas) and metas[i] else {}),
            )
            for i, text in enumerate(docs)
        ]
