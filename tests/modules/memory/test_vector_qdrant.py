"""Tests for Qdrant vector store with mocked client."""

from __future__ import annotations

import enum
import sys
import types
from types import SimpleNamespace

import pytest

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
            points=[SimpleNamespace(id=p.id, payload=p.payload) for p in selected]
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
    pytest.importorskip("qdrant_client")
    from qdrant_client.models import PointStruct, SparseVector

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
    assert isinstance(client.points[0], PointStruct)
    sparse = client.points[0].vector["sparse"]
    assert isinstance(sparse, SparseVector)
    assert all(isinstance(v, float) for v in sparse.values)
    results = store.similarity_search("agentic rag", k=1)
    assert len(results) == 1
    assert "agentic" in results[0].page_content


def test_qdrant_deterministic_point_id_from_chunk_id():
    pytest.importorskip("qdrant_client")
    client = _FakeClient()
    store = QdrantVectorStore(_FakeEmbedder(), client=client)
    doc = Document(
        "same content",
        {"chunk_id": "chunk-abc", "url": "https://example.com/x"},
    )
    store.add_documents([doc])
    first_id = client.points[0].id
    store.add_documents([doc])
    assert client.points[1].id == first_id


def test_qdrant_create_collection_uses_modifier_idf(monkeypatch):
    """Modifier.IDF wiring without requiring the optional qdrant-client package."""
    create_kwargs: dict = {}

    class FakeModifier(enum.Enum):
        IDF = "idf"
        NONE = "none"

    class FakeSparseVectorParams:
        def __init__(self, **kwargs):
            self.kwargs = kwargs
            for key, value in kwargs.items():
                setattr(self, key, value)

    class FakeDistance:
        COSINE = "Cosine"

    class FakeVectorParams:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

    class FakeQdrantClient:
        def __init__(self, **kwargs):
            self.init_kwargs = kwargs

        def collection_exists(self, name: str) -> bool:
            return False

        def create_collection(self, **kwargs):
            create_kwargs.update(kwargs)

    fake_models = types.ModuleType("qdrant_client.models")
    fake_models.Distance = FakeDistance
    fake_models.Modifier = FakeModifier
    fake_models.SparseVectorParams = FakeSparseVectorParams
    fake_models.VectorParams = FakeVectorParams

    fake_qc = types.ModuleType("qdrant_client")
    fake_qc.QdrantClient = FakeQdrantClient
    fake_qc.models = fake_models

    monkeypatch.setitem(sys.modules, "qdrant_client", fake_qc)
    monkeypatch.setitem(sys.modules, "qdrant_client.models", fake_models)

    # No client= - __init__ must import qdrant_client and create the collection.
    QdrantVectorStore(_FakeEmbedder(), url="http://localhost:6333")

    sparse_cfg = create_kwargs.get("sparse_vectors_config", {})
    assert "sparse" in sparse_cfg
    params = sparse_cfg["sparse"]
    assert params.modifier == FakeModifier.IDF
    assert params.kwargs.get("modifier") == FakeModifier.IDF


def test_qdrant_hybrid_search_fuses_lists():
    pytest.importorskip("qdrant_client")
    from qdrant_client.models import SparseVector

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
    sparse_queries = [q for q in client.queries if q.get("using") == "sparse"]
    assert sparse_queries
    assert isinstance(sparse_queries[0]["query"], SparseVector)


def test_sparse_to_qdrant_sorted():
    pytest.importorskip("qdrant_client")
    out = _sparse_to_qdrant({3: 1.0, 1: 2.0})
    assert list(out.indices) == [1, 3]
    assert list(out.values) == [2.0, 1.0]


def test_qdrant_memory_client_add_and_hybrid_search():
    qdrant_client = pytest.importorskip("qdrant_client")
    from qdrant_client import QdrantClient
    from qdrant_client.models import (
        Distance,
        Modifier,
        SparseVectorParams,
        VectorParams,
    )

    client = QdrantClient(":memory:")
    client.create_collection(
        collection_name="fair_llm_test_hybrid",
        vectors_config={"dense": VectorParams(size=3, distance=Distance.COSINE)},
        sparse_vectors_config={"sparse": SparseVectorParams(modifier=Modifier.IDF)},
    )
    store = QdrantVectorStore(
        _FakeEmbedder(),
        client=client,
        collection_name="fair_llm_test_hybrid",
        sparse_encoder=SparseTermEncoder(),
    )
    store.add_documents(
        [
            Document(
                "agentic rag hybrid retrieval",
                {"chunk_id": "c1", "url": "https://example.com/a"},
            ),
            Document(
                "unrelated weather forecast",
                {"chunk_id": "c2", "url": "https://example.com/b"},
            ),
        ]
    )
    hits = store.hybrid_search("agentic rag", dense_k=2, sparse_k=2, fused_k=2)
    assert hits
    assert any("agentic" in d.page_content for d in hits)
    assert getattr(store, "supports_hybrid_search", False) is True
    del qdrant_client


def test_hybrid_search_metadata_filter_fills_fused_k():
    """Filtered hybrid must return up to fused_k matches when candidates contain them.

    Trigger: interleaved keep/drop tags; fused_k=3 with metadata_filter tag=keep.
    Expected: three keep docs (parity with dense similarity_search).
    """
    pytest.importorskip("qdrant_client")
    client = _FakeClient()
    store = QdrantVectorStore(
        _FakeEmbedder(),
        client=client,
        sparse_encoder=SparseTermEncoder(),
    )
    store.add_documents(
        [
            Document(
                f"match topic {i}",
                {"chunk_id": str(i), "tag": ("keep" if i % 2 else "drop")},
            )
            for i in range(1, 6)
        ]
    )
    hybrid = store.hybrid_search(
        "match topic",
        dense_k=5,
        sparse_k=5,
        fused_k=3,
        metadata_filter={"tag": "keep"},
    )
    dense = store.similarity_search(
        "match topic", k=3, metadata_filter={"tag": "keep"}
    )
    assert len(dense) == 3
    assert len(hybrid) == 3
    assert [d.metadata["chunk_id"] for d in hybrid] == [
        d.metadata["chunk_id"] for d in dense
    ]


def test_qdrant_client_boundary_errors_become_configuration_error(monkeypatch):
    """SDK ApiException / ValueError at construction must not escape raw."""
    from fairlib.core.errors import ConfigurationError

    http_exc = types.ModuleType("qdrant_client.http.exceptions")

    class ApiException(Exception):
        pass

    http_exc.ApiException = ApiException
    http_pkg = types.ModuleType("qdrant_client.http")
    http_pkg.exceptions = http_exc

    class _Boom(ApiException):
        def __init__(self):
            Exception.__init__(self, "403 forbidden")

    class _BoomClient:
        def __init__(self, *args, **kwargs):
            raise _Boom()

    fake_mod = types.ModuleType("qdrant_client")
    fake_mod.QdrantClient = _BoomClient
    models = types.ModuleType("qdrant_client.models")

    class _Distance(enum.Enum):
        COSINE = "Cosine"

    class _Modifier(enum.Enum):
        IDF = "idf"

    models.Distance = _Distance
    models.Modifier = _Modifier
    models.SparseVectorParams = lambda **kw: kw
    models.VectorParams = lambda **kw: kw
    monkeypatch.setitem(sys.modules, "qdrant_client", fake_mod)
    monkeypatch.setitem(sys.modules, "qdrant_client.models", models)
    monkeypatch.setitem(sys.modules, "qdrant_client.http", http_pkg)
    monkeypatch.setitem(sys.modules, "qdrant_client.http.exceptions", http_exc)

    with pytest.raises(ConfigurationError, match="Qdrant client error"):
        QdrantVectorStore(_FakeEmbedder(), url="http://localhost:6333")
