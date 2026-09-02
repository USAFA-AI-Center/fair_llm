"""Tests for Qdrant vector store with mocked client."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from fairlib.core.types import Document
from fairlib.modules.memory.sparse_encoder import SparseTermEncoder, tokenize
from fairlib.modules.memory.vector_qdrant import QdrantVectorStore, _sparse_to_qdrant


class _FakeEmbedder:
    def embed_query(self, text: str) -> list[float]:
        return [0.1, 0.2, 0.3]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [[0.1, 0.2, 0.3] for _ in texts]


class _FakeClient:
    def __init__(self):
        self.points = []
        self.queries = []
        self.create_kwargs = None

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


def test_sparse_term_encoder_is_tf_only():
    enc = SparseTermEncoder()
    vec = enc.encode_document("alpha alpha beta")
    # Two "alpha" tokens collide to same hash index with value 2.0 TF
    assert all(v >= 1.0 for v in vec.values())
    assert sum(vec.values()) == 3.0
    # No corpus stats / IDF bookkeeping
    assert not hasattr(enc, "_doc_freq")
    assert not hasattr(enc, "_doc_count")


def test_tokenize_lowercases():
    assert tokenize("CVE-2024-1234") == ["cve-2024-1234"]


def test_qdrant_add_and_dense_search():
    client = _FakeClient()
    store = QdrantVectorStore(
        _FakeEmbedder(),
        client=client,
        sparse_encoder=SparseTermEncoder(),
    )
    docs = [
        Document("agentic rag hybrid retrieval", {"url": "https://example.com/a"}),
        Document("vector database benchmarks", {"url": "https://example.com/b"}),
    ]
    store.add_documents(docs)
    assert len(client.points) == 2
    # Stored sparse values are raw TF (integers as floats), not IDF-scaled
    sparse = client.points[0]["vector"]["sparse"]
    assert all(isinstance(v, float) for v in sparse["values"])
    results = store.similarity_search("agentic rag", k=1)
    assert len(results) == 1
    assert "agentic" in results[0].page_content


def test_qdrant_deterministic_point_id_from_chunk_id():
    client = _FakeClient()
    store = QdrantVectorStore(_FakeEmbedder(), client=client)
    doc = Document(
        "same content",
        {"chunk_id": "chunk-abc", "url": "https://example.com/x"},
    )
    store.add_documents([doc])
    first_id = client.points[0]["id"]
    store.add_documents([doc])
    assert client.points[1]["id"] == first_id


def test_qdrant_create_collection_uses_modifier_idf():
    fake_client = MagicMock()
    fake_client.collection_exists.return_value = False
    create_kwargs: dict = {}

    def _capture_create(**kwargs):
        create_kwargs.update(kwargs)

    fake_client.create_collection.side_effect = _capture_create

    with (
        patch("qdrant_client.QdrantClient", return_value=fake_client),
        patch("qdrant_client.models.Distance"),
        patch("qdrant_client.models.VectorParams"),
    ):
        from qdrant_client.models import Modifier, SparseVectorParams

        with (
            patch("qdrant_client.models.Modifier", Modifier),
            patch("qdrant_client.models.SparseVectorParams", SparseVectorParams),
        ):
            QdrantVectorStore(_FakeEmbedder(), url="http://localhost:6333")

    sparse_cfg = create_kwargs.get("sparse_vectors_config", {})
    assert "sparse" in sparse_cfg
    params = sparse_cfg["sparse"]
    assert params.modifier == Modifier.IDF


def test_qdrant_hybrid_search_fuses_lists():
    client = _FakeClient()
    store = QdrantVectorStore(
        _FakeEmbedder(),
        client=client,
        sparse_encoder=SparseTermEncoder(),
    )
    store.add_documents(
        [
            Document("semantic CVE analysis", {"url": "https://cve.example/1"}),
            Document("ATT&CK technique T1059", {"url": "https://attack.example/2"}),
        ]
    )
    docs = store.hybrid_search("CVE ATT&CK", dense_k=2, sparse_k=2, fused_k=2)
    assert docs
    assert any(q.get("using") for q in client.queries)


def test_sparse_to_qdrant_sorted():
    out = _sparse_to_qdrant({3: 1.0, 1: 2.0})
    assert out["indices"] == [1, 3]
    assert out["values"] == [2.0, 1.0]
