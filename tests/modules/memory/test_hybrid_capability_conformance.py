"""S-37: supports_hybrid_search matches hybrid_search for shipped stores."""

from __future__ import annotations

import inspect

import pytest

from fairlib.core.interfaces.memory import AbstractVectorStore
from fairlib.modules.memory.vector_chroma import ChromaDBVectorStore
from fairlib.modules.memory.vector_faiss import FaissVectorStore
from fairlib.modules.memory.vector_inmemory import InMemoryVectorStore


class _StubEmbedder:
    def embed_query(self, text: str) -> list[float]:
        return [0.1, 0.2, 0.3]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [[0.1, 0.2, 0.3] for _ in texts]


@pytest.mark.parametrize(
    "factory",
    [
        lambda: InMemoryVectorStore(),
        lambda: FaissVectorStore(embedder=_StubEmbedder()),
    ],
    ids=["inmemory", "faiss"],
)
def test_non_hybrid_stores_declare_false(factory):
    store = factory()
    assert isinstance(store, AbstractVectorStore)
    assert store.supports_hybrid_search is False
    with pytest.raises(NotImplementedError):
        store.hybrid_search("q", dense_k=1, sparse_k=1, fused_k=1)


def test_chroma_declares_hybrid_false():
    assert ChromaDBVectorStore.supports_hybrid_search is False
    # Inherited default raises NotImplementedError (not overridden).
    assert "hybrid_search" not in ChromaDBVectorStore.__dict__


def test_qdrant_declares_hybrid_true():
    from fairlib.modules.memory.vector_qdrant import QdrantVectorStore

    assert QdrantVectorStore.supports_hybrid_search is True
    assert "hybrid_search" in QdrantVectorStore.__dict__
    src = inspect.getsource(QdrantVectorStore.hybrid_search)
    assert "NotImplementedError" not in src
