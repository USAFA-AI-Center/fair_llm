"""Stack factory wiring regressions."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from fairlib.core.config_schemas import (
    RAGSystemSettings,
    ResearchHybridRetrievalSettings,
    ResearchProviderSettings,
    ResearchSettings,
)
from fairlib.core.errors import ConfigurationError
from fairlib.modules.mal.null_chat_model import NullChatModel
from fairlib.modules.memory.hybrid_retriever import HybridDenseSparseRetriever
from fairlib.modules.memory.retriever import SimpleRetriever
from fairlib.modules.memory.vector_faiss import FaissVectorStore
from fairlib.modules.research.stack_factory import build_research_stack
from fairlib.utils.chunking import HierarchicalChunker

_CHUNKER = HierarchicalChunker()
_LLM = NullChatModel()


class _StubEmbedder:
    def embed_query(self, text: str) -> list[float]:
        return [0.1, 0.2, 0.3]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [[0.1, 0.2, 0.3] for _ in texts]


class _StubSearcher:
    providers = ()
    network_egress = ()


def _settings(*, backend: str = "faiss", providers=None) -> SimpleNamespace:
    research = ResearchSettings(
        retrieval=ResearchHybridRetrievalSettings(backend=backend),
        providers=providers if providers is not None else ResearchProviderSettings(),
    )
    return SimpleNamespace(research=research, rag_system=RAGSystemSettings())


class _NamedProvider:
    def __init__(self, name: str) -> None:
        self.name = name


def test_qdrant_backend_fails_closed_no_faiss_fallback(monkeypatch, tmp_path):
    """backend=qdrant + constructor failure raises; never returns FAISS."""
    import fairlib.modules.memory.vector_qdrant as vq

    def _boom(*_args, **_kwargs):
        raise RuntimeError("forced qdrant failure")

    monkeypatch.setattr(vq, "QdrantVectorStore", _boom)

    with pytest.raises(ConfigurationError, match="Qdrant") as exc_info:
        build_research_stack(
            _settings(backend="qdrant"),
            searcher=_StubSearcher(),
            chunker=_CHUNKER,
            llm=_LLM,
            embedder=_StubEmbedder(),
            index_dir=tmp_path,
        )
    assert isinstance(exc_info.value.__cause__, RuntimeError)
    assert "forced qdrant failure" in str(exc_info.value.__cause__)


def test_faiss_backend_uses_non_hybrid_retriever(tmp_path):
    """FAISS lacks hybrid support - wire SimpleRetriever, not Hybrid."""
    stack = build_research_stack(
        _settings(backend="faiss"),
        searcher=_StubSearcher(),
        chunker=_CHUNKER,
        llm=_LLM,
        embedder=_StubEmbedder(),
        index_dir=tmp_path,
    )
    assert isinstance(stack.vector_store, FaissVectorStore)
    assert getattr(stack.vector_store, "supports_hybrid_search", False) is False
    assert isinstance(stack.retriever, SimpleRetriever)
    assert not isinstance(stack.retriever, HybridDenseSparseRetriever)


def test_federated_respects_disabled_provider_toggles(tmp_path):
    """settings.research.providers.exa=False must drop Exa from federated."""
    searcher = _StubSearcher()
    searcher.providers = [_NamedProvider("Tavily"), _NamedProvider("Exa")]
    stack = build_research_stack(
        _settings(
            backend="faiss",
            providers=ResearchProviderSettings(tavily=True, exa=False, google=False),
        ),
        searcher=searcher,
        chunker=_CHUNKER,
        llm=_LLM,
        embedder=_StubEmbedder(),
        index_dir=tmp_path,
    )
    names = [p.name.lower() for p in stack.federated_search.providers]
    assert "exa" not in names
    assert "tavily" in names


def test_exa_toggle_keeps_unrelated_example_provider(tmp_path):
    """exa=False must not drop providers whose names only contain those letters."""
    searcher = _StubSearcher()
    searcher.providers = [
        _NamedProvider("Tavily"),
        _NamedProvider("ExampleSearch"),
        _NamedProvider("Exa"),
    ]
    stack = build_research_stack(
        _settings(
            backend="faiss",
            providers=ResearchProviderSettings(tavily=True, exa=False, google=False),
        ),
        searcher=searcher,
        chunker=_CHUNKER,
        llm=_LLM,
        embedder=_StubEmbedder(),
        index_dir=tmp_path,
    )
    names = [p.name for p in stack.federated_search.providers]
    assert "ExampleSearch" in names
    assert "Tavily" in names
    assert "Exa" not in names
