# tests/modules/memory/test_embedder.py
import asyncio

import numpy as np
import pytest

import fairlib.modules.memory.embedder as embedder_mod
import fairlib.modules.memory.retriever as retriever_mod
from fairlib import EmbedderCase, check_conformance
from fairlib.conformance.partners import MinimalEmbedder
from fairlib.core.errors import AdapterError


def test_sentence_transformer_embedder_import_error_when_missing(monkeypatch):
    monkeypatch.setattr(
        embedder_mod, "SENTENCE_TRANSFORMERS_AVAILABLE", False, raising=True
    )
    with pytest.raises(ImportError, match="fair-llm\\[rag\\]"):
        embedder_mod.SentenceTransformerEmbedder()


class _FakeSentenceTransformer:
    """
    Lightweight fake that mimics the real API:
    - .encode(list[str]) -> np.ndarray (2D)
    - .encode(str)       -> np.ndarray (1D)

    Created so we dont have to invoke model from scentence transformers.
    """

    def __init__(self, model_name):
        self.model_name = model_name
        self.calls = []

    def encode(self, x):
        self.calls.append(x)
        if isinstance(x, list):
            return np.array([[float(i)] for i, _ in enumerate(x)], dtype=float)
        else:
            return np.array([42.0], dtype=float)


def _install_fake_sentence_transformer(monkeypatch):
    monkeypatch.setattr(
        embedder_mod, "SENTENCE_TRANSFORMERS_AVAILABLE", True, raising=True
    )
    monkeypatch.setattr(
        embedder_mod, "SentenceTransformer", _FakeSentenceTransformer, raising=True
    )


def test_sentence_transformer_embedder_documents(monkeypatch):
    _install_fake_sentence_transformer(monkeypatch)
    e = embedder_mod.SentenceTransformerEmbedder(model_name="all-MiniLM-L6-v2")
    texts = ["doc1", "doc2", "doc3"]
    out = asyncio.run(e.aembed_documents(texts))

    assert out == [[0.0], [1.0], [2.0]]
    assert isinstance(e.model, _FakeSentenceTransformer)
    assert e.model.calls[-1] == texts


def test_sentence_transformer_embedder_query(monkeypatch):
    _install_fake_sentence_transformer(monkeypatch)
    e = embedder_mod.SentenceTransformerEmbedder(model_name="all-MiniLM-L6-v2")
    out = asyncio.run(e.aembed_query("hello world!"))
    assert out == [42.0]
    assert isinstance(e.model, _FakeSentenceTransformer)
    assert e.model.calls[-1] == "hello world!"


@pytest.mark.asyncio
async def test_sentence_transformer_embedder_async(monkeypatch):
    _install_fake_sentence_transformer(monkeypatch)
    e = embedder_mod.SentenceTransformerEmbedder()
    docs = await e.aembed_documents(["A", "B"])
    q = await e.aembed_query("C")
    assert docs == [[0.0], [1.0]]
    assert q == [42.0]


def test_retrieve_with_inmemory_vector_store():
    from fairlib.core.types import Document
    from fairlib.modules.memory.vector_inmemory import InMemoryVectorStore

    vs = InMemoryVectorStore(MinimalEmbedder())
    asyncio.run(
        vs.aadd_documents([Document(page_content=t) for t in ["D0", "D1", "D2", "D3"]])
    )
    r = retriever_mod.SimpleRetriever(vs)

    out3 = asyncio.run(r.aretrieve("any query", top_k=3))
    out_default = asyncio.run(r.aretrieve("whatever"))

    assert len(out3) == 3
    assert len(out_default) == 4


class _BrokenModel(_FakeSentenceTransformer):
    def encode(self, x):
        raise RuntimeError("CUDA out of memory")


def _broken_embedder(monkeypatch):
    monkeypatch.setattr(embedder_mod, "SENTENCE_TRANSFORMERS_AVAILABLE", True)
    monkeypatch.setattr(embedder_mod, "SentenceTransformer", _BrokenModel)
    return embedder_mod.SentenceTransformerEmbedder()


@pytest.mark.asyncio
async def test_a_model_failure_is_an_adapter_error(monkeypatch):
    embedder = _broken_embedder(monkeypatch)
    for call in (embedder.aembed_query("q"), embedder.aembed_documents(["q"])):
        with pytest.raises(AdapterError, match="CUDA out of memory"):
            await call


class _ModelOfTwo:
    """A model of two dimensions, batch or not, as sentence-transformers answers."""

    def __init__(self, model_name):
        self.model_name = model_name

    def encode(self, x):
        if isinstance(x, list):
            return np.array([[float(len(t)), 1.0] for t in x], dtype=float)
        return np.array([float(len(x)), 1.0], dtype=float)


@pytest.mark.asyncio
async def test_the_shipped_embedder_conforms_on_a_stubbed_model(monkeypatch):
    monkeypatch.setattr(embedder_mod, "SENTENCE_TRANSFORMERS_AVAILABLE", True)

    def working():
        monkeypatch.setattr(embedder_mod, "SentenceTransformer", _ModelOfTwo)
        return embedder_mod.SentenceTransformerEmbedder()

    def failing():
        return _broken_embedder(monkeypatch)

    report = await check_conformance(EmbedderCase(make=working, failing_make=failing))
    assert report.ok, report.render()


@pytest.mark.asyncio
async def test_no_texts_never_reach_the_model(monkeypatch):
    monkeypatch.setattr(embedder_mod, "SENTENCE_TRANSFORMERS_AVAILABLE", True)
    monkeypatch.setattr(embedder_mod, "SentenceTransformer", _BrokenModel)
    embedder = embedder_mod.SentenceTransformerEmbedder()
    assert await embedder.aembed_documents([]) == []
