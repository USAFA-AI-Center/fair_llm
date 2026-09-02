"""Stack factory wiring regressions (F-010, F-011)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from fairlib.core.errors import ConfigurationError
from fairlib.core.interfaces.memory import AbstractVectorStore
from fairlib.modules.memory.hybrid_retriever import HybridDenseSparseRetriever
from fairlib.modules.memory.retriever import SimpleRetriever
from fairlib.modules.memory.vector_faiss import FaissVectorStore
from fairlib.modules.research.stack_factory import build_research_stack


class _StubEmbedder:
    def embed_query(self, text: str) -> list[float]:
        return [0.1, 0.2, 0.3]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [[0.1, 0.2, 0.3] for _ in texts]


class _StubSearcher:
    providers = ()
    network_egress = ()


def _settings(*, backend: str = "faiss", providers=None) -> SimpleNamespace:
    return SimpleNamespace(
        research=SimpleNamespace(
            retrieval=SimpleNamespace(backend=backend),
            qdrant=SimpleNamespace(
                url="http://localhost:6333",
                api_key=None,
                collection="fair_llm_web_rag",
            ),
            firecrawl=None,
            crawl4ai=None,
            acquisition=None,
            loop=None,
            source_quality=None,
            providers=providers,
        ),
        rag_system=None,
    )


class _NamedProvider:
    def __init__(self, name: str) -> None:
        self.name = name


def test_qdrant_backend_fails_closed_no_faiss_fallback(monkeypatch, tmp_path):
    """F-010: backend=qdrant + constructor failure raises; never returns FAISS."""
    import fairlib.modules.memory.vector_qdrant as vq

    def _boom(*_args, **_kwargs):
        raise RuntimeError("forced qdrant failure")

    monkeypatch.setattr(vq, "QdrantVectorStore", _boom)

    with pytest.raises(ConfigurationError, match="Qdrant") as exc_info:
        build_research_stack(
            _settings(backend="qdrant"),
            searcher=_StubSearcher(),
            embedder=_StubEmbedder(),
            index_dir=tmp_path,
        )
    assert isinstance(exc_info.value.__cause__, RuntimeError)
    assert "forced qdrant failure" in str(exc_info.value.__cause__)


def test_faiss_backend_uses_non_hybrid_retriever(tmp_path):
    """F-011: FAISS lacks hybrid override — wire SimpleRetriever, not Hybrid."""
    stack = build_research_stack(
        _settings(backend="faiss"),
        searcher=_StubSearcher(),
        embedder=_StubEmbedder(),
        index_dir=tmp_path,
    )
    assert isinstance(stack.vector_store, FaissVectorStore)
    assert type(stack.vector_store).hybrid_search is AbstractVectorStore.hybrid_search
    assert isinstance(stack.retriever, SimpleRetriever)
    assert not isinstance(stack.retriever, HybridDenseSparseRetriever)


def test_federated_respects_disabled_provider_toggles(tmp_path):
    """F-018: settings.research.providers.exa=False must drop Exa from federated."""
    searcher = _StubSearcher()
    searcher.providers = [_NamedProvider("Tavily"), _NamedProvider("Exa")]
    stack = build_research_stack(
        _settings(
            backend="faiss",
            providers=SimpleNamespace(tavily=True, exa=False, google=False),
        ),
        searcher=searcher,
        embedder=_StubEmbedder(),
        index_dir=tmp_path,
    )
    names = [p.name.lower() for p in stack.federated_search.providers]
    assert "exa" not in names
    assert "tavily" in names
