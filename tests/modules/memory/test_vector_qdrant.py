"""Tests for Qdrant vector store with mocked client."""

from __future__ import annotations

from types import SimpleNamespace

from fairlib.core.types import Document
from fairlib.modules.memory.sparse_encoder import SparseLexicalEncoder
from fairlib.modules.memory.vector_qdrant import QdrantVectorStore


class _FakeEmbedder:
    def embed_query(self, text: str) -> list[float]:
        return [0.1, 0.2, 0.3]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [[0.1, 0.2, 0.3] for _ in texts]


class _FakeClient:
    def __init__(self):
        self.points = []
        self.queries = []

    def collection_exists(self, name: str) -> bool:
        return True

    def upsert(self, *, collection_name: str, points: list) -> None:
        self.points.extend(points)

    def query_points(self, **kwargs):
        self.queries.append(kwargs)
        limit = kwargs.get("limit", 5)
        selected = self.points[:limit]
        return SimpleNamespace(
            points=[SimpleNamespace(id=p["id"], payload=p["payload"]) for p in selected]
        )


def test_qdrant_add_and_dense_search():
    client = _FakeClient()
    store = QdrantVectorStore(
        _FakeEmbedder(),
        client=client,
        sparse_encoder=SparseLexicalEncoder(),
    )
    docs = [
        Document("agentic rag hybrid retrieval", {"url": "https://example.com/a"}),
        Document("vector database benchmarks", {"url": "https://example.com/b"}),
    ]
    store.add_documents(docs)
    assert len(client.points) == 2
    results = store.similarity_search("agentic rag", k=1)
    assert len(results) == 1
    assert "agentic" in results[0].page_content


def test_sparse_encoder_accumulates_across_batches():
    enc = SparseLexicalEncoder()
    enc.update(["doc one two", "doc two three", "doc three four", "doc four five"])
    assert enc._doc_count == 4
    enc.update(["single doc"])
    assert enc._doc_count == 5


def test_qdrant_incremental_sparse_on_double_add():
    client = _FakeClient()
    enc = SparseLexicalEncoder()
    store = QdrantVectorStore(_FakeEmbedder(), client=client, sparse_encoder=enc)
    store.add_documents([Document("first batch doc", {"url": "https://a.example"})])
    assert enc._doc_count == 1
    store.add_documents([Document("second batch doc", {"url": "https://b.example"})])
    assert enc._doc_count == 2


def test_qdrant_hybrid_search_fuses_lists():
    client = _FakeClient()
    store = QdrantVectorStore(
        _FakeEmbedder(),
        client=client,
        sparse_encoder=SparseLexicalEncoder(),
    )
    store.add_documents(
        [
            Document("semantic CVE analysis", {"url": "https://cve.example/1"}),
            Document("ATT&CK technique T1059", {"url": "https://attack.example/2"}),
        ]
    )
    docs = store.hybrid_search("CVE ATT&CK", dense_k=2, sparse_k=2, fused_k=2)
    assert docs
    assert any("query_points" in str(q) or q.get("using") for q in client.queries)
