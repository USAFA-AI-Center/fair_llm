# tests/modules/memory/test_retriever.py
import pytest

import fairlib.modules.memory.retriever as retriever_mod


class _FakeVectorStore:
    """Captures how the retriever calls it; returns k documents of a fixed pool."""

    def __init__(self):
        self.pool = [f"DOC_{i}" for i in range(10)]
        self.last = {"query": None, "k": None, "metadata_filter": None}

    async def asimilarity_search(self, query, k=5, *, metadata_filter=None):
        self.last = {"query": query, "k": k, "metadata_filter": metadata_filter}
        return self.pool[:k]


def test_simple_retriever_initializes_with_vector_store():
    vs = _FakeVectorStore()
    r = retriever_mod.SimpleRetriever(vs)  # pyright: ignore[reportArgumentType]
    assert r.vector_store is vs


def test_simple_retriever_declares_a_filter():
    assert retriever_mod.SimpleRetriever.supports_metadata_filter is True


@pytest.mark.asyncio
async def test_aretrieve_uses_vector_store_and_respects_top_k():
    vs = _FakeVectorStore()
    r = retriever_mod.SimpleRetriever(vs)  # pyright: ignore[reportArgumentType]

    out = await r.aretrieve("async hello", top_k=4)

    assert out == ["DOC_0", "DOC_1", "DOC_2", "DOC_3"]
    assert vs.last == {"query": "async hello", "k": 4, "metadata_filter": None}


@pytest.mark.asyncio
async def test_aretrieve_default_top_k_is_the_contracts():
    vs = _FakeVectorStore()

    out = await retriever_mod.SimpleRetriever(vs).aretrieve("q")  # pyright: ignore[reportArgumentType]

    assert len(out) == 5


@pytest.mark.asyncio
async def test_aretrieve_forwards_metadata_filter():
    vs = _FakeVectorStore()
    r = retriever_mod.SimpleRetriever(vs)  # pyright: ignore[reportArgumentType]

    out = await r.aretrieve("q", top_k=2, metadata_filter={"topic": "math"})

    assert out == ["DOC_0", "DOC_1"]
    assert vs.last["metadata_filter"] == {"topic": "math"}


@pytest.mark.asyncio
async def test_aretrieve_takes_only_the_contracts_keywords():
    r = retriever_mod.SimpleRetriever(_FakeVectorStore())  # pyright: ignore[reportArgumentType]

    with pytest.raises(TypeError, match="unused"):
        await r.aretrieve("q", top_k=1, unused="x")  # pyright: ignore[reportCallIssue]


@pytest.mark.asyncio
async def test_aretrieve_allows_top_k_zero():
    vs = _FakeVectorStore()

    assert await retriever_mod.SimpleRetriever(vs).aretrieve("q", top_k=0) == []  # pyright: ignore[reportArgumentType]
    assert vs.last["k"] == 0
