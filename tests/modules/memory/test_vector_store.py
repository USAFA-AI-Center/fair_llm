# tests/modules/memory/test_vector_store.py
import asyncio
import threading
import types

import pytest

import fairlib.modules.memory.vector_inmemory as vector_inmemory_module
from fairlib.conformance.partners import MinimalEmbedder
from fairlib.core.interfaces.embedder import AbstractEmbedder
from fairlib.core.types import Document
from fairlib.modules.memory.vector_chroma import ChromaDBVectorStore
from fairlib.modules.memory.vector_inmemory import InMemoryVectorStore


def _docs(*texts):
    """The stores speak Document; build them from plain text for the tests."""
    return [Document(page_content=t) for t in texts]


class _FakeEmbedder(AbstractEmbedder):
    async def aembed_documents(self, texts):
        # embeddings: [[0.0], [1.0], ...]
        return [[float(i)] for i, _ in enumerate(texts)]

    async def aembed_query(self, text):
        return [99.0]


class _FakeCollection:
    def __init__(self):
        self.add_calls = []
        self.query_calls = []

    def add(self, *, embeddings, documents, metadatas, ids):
        self.add_calls.append(
            dict(
                embeddings=embeddings, documents=documents, metadatas=metadatas, ids=ids
            )
        )

    def query(self, *, query_embeddings, n_results, where=None):
        self.query_calls.append(
            dict(query_embeddings=query_embeddings, n_results=n_results, where=where)
        )
        # Return documents shaped like Chroma's typical structure
        # (list-of-lists, one list per query; we only do single query)
        pool = [f"D{i}" for i in range(10)]
        return {"documents": [pool[:n_results]]}


class _FakeClient:
    def __init__(self):
        self.collections = {}

    def get_or_create_collection(self, name: str):
        if name not in self.collections:
            self.collections[name] = _FakeCollection()
        return self.collections[name]


def _inmemory():
    return InMemoryVectorStore(MinimalEmbedder())


def test_inmemory_ranks_by_the_embedders_vectors_and_keeps_repeats():
    store = _inmemory()
    asyncio.run(store.aadd_documents(_docs("peach", "lemon", "lemon")))

    nearest = asyncio.run(store.asimilarity_search("query", k=1))
    every = asyncio.run(store.asimilarity_search("query", k=10))

    assert [d.page_content for d in nearest] == ["lemon"]
    assert [d.page_content for d in every] == ["lemon", "lemon", "peach"]


def test_inmemory_scans_the_filter_off_the_event_loop(monkeypatch):
    threads = []
    real_matches = vector_inmemory_module.metadata_matches

    def recording(metadata, wanted):
        threads.append(threading.get_ident())
        return real_matches(metadata, wanted)

    monkeypatch.setattr(vector_inmemory_module, "metadata_matches", recording)
    store = _inmemory()

    async def search():
        await store.aadd_documents(_docs("one", "two"))
        return threading.get_ident(), await store.asimilarity_search("q", k=1)

    loop_thread, found = asyncio.run(search())
    assert len(found) == 1
    assert threads
    assert loop_thread not in threads


def test_inmemory_search_that_matches_nothing_costs_no_embedding():
    class _CountsQueries(_FakeEmbedder):
        queries = 0

        async def aembed_query(self, text):
            type(self).queries += 1
            return await super().aembed_query(text)

    store = InMemoryVectorStore(_CountsQueries())

    async def search():
        await store.aadd_documents([Document("one", {"topic": "a"})])
        return await store.asimilarity_search(
            "q", metadata_filter={"topic": "not there"}
        )

    assert asyncio.run(search()) == []
    assert _CountsQueries.queries == 0


def test_inmemory_scan_reads_a_snapshot_so_a_concurrent_add_does_not_reach_it(
    monkeypatch,
):
    """A document added while the scan is off the loop waits for the next search."""
    store = _inmemory()
    started, proceed = threading.Event(), threading.Event()
    real_matches = vector_inmemory_module.metadata_matches

    def waiting(metadata, wanted):
        started.set()
        proceed.wait(timeout=30)
        return real_matches(metadata, wanted)

    async def search():
        await store.aadd_documents([Document("one", {"topic": "a"})])
        monkeypatch.setattr(vector_inmemory_module, "metadata_matches", waiting)
        searching = asyncio.create_task(
            store.asimilarity_search("q", metadata_filter={"topic": "a"})
        )
        await asyncio.to_thread(started.wait, 30)
        await store.aadd_documents([Document("two", {"topic": "a"})])
        proceed.set()
        return await searching

    assert [document.page_content for document in asyncio.run(search())] == ["one"]


def test_inmemory_similarity_empty_store():
    assert asyncio.run(_inmemory().asimilarity_search("anything", k=3)) == []


def test_inmemory_similarity_k_zero():
    store = _inmemory()
    asyncio.run(store.aadd_documents(_docs("X", "Y")))
    assert asyncio.run(store.asimilarity_search("ignored", k=0)) == []


def test_chromadb_import_error(monkeypatch):
    import fairlib.modules.memory.vector_chroma as vector_chroma_mod

    monkeypatch.setattr(vector_chroma_mod, "chromadb", None)
    with pytest.raises(ImportError, match="fair-llm\\[rag\\]"):
        ChromaDBVectorStore(embedder=_FakeEmbedder(), client=_FakeClient())


def _install_fake_chromadb(monkeypatch):
    """
    Install a minimal 'chromadb' module in sys.modules so the guarded import succeeds.
    We don't need real functionality because we hand our own client into the ctor.
    """
    fake_chromadb = types.ModuleType("chromadb")
    monkeypatch.setitem(__import__("sys").modules, "chromadb", fake_chromadb)


def test_chromadb_add_documents_writes_no_metadata_as_none(monkeypatch):
    _install_fake_chromadb(monkeypatch)

    embedder = _FakeEmbedder()
    client = _FakeClient()
    store = ChromaDBVectorStore(embedder=embedder, client=client, collection_name="col")

    asyncio.run(store.aadd_documents(_docs("alpha", "beta", "gamma")))

    col = client.collections["col"]
    assert len(col.add_calls) == 1
    call = col.add_calls[0]

    # the store passes page_content strings through to ChromaDB
    assert call["documents"] == ["alpha", "beta", "gamma"]
    assert call["embeddings"] == [[0.0], [1.0], [2.0]]
    # ids present and count matches
    assert len(call["ids"]) == 3
    # ChromaDB refuses an empty dict, and a document with none reads back empty
    assert call["metadatas"] == [None, None, None]


def test_chromadb_add_documents_noop_on_empty(monkeypatch):
    _install_fake_chromadb(monkeypatch)

    embedder = _FakeEmbedder()
    client = _FakeClient()
    store = ChromaDBVectorStore(embedder=embedder, client=client)

    # Should not call collection.add at all
    asyncio.run(store.aadd_documents([]))
    # no collections accessed? ctor still creates one by name; check no add
    col = client.collections["fair_llm_collection"]
    assert col.add_calls == []


def test_chromadb_similarity_search_basic(monkeypatch):
    _install_fake_chromadb(monkeypatch)

    embedder = _FakeEmbedder()
    client = _FakeClient()
    store = ChromaDBVectorStore(embedder=embedder, client=client, collection_name="c1")

    out = asyncio.run(store.asimilarity_search("search", k=4))
    assert [d.page_content for d in out] == ["D0", "D1", "D2", "D3"]

    col = client.collections["c1"]
    # query called once with our embedder's embedding and requested k
    assert len(col.query_calls) == 1
    qc = col.query_calls[0]
    assert qc["query_embeddings"] == [[99.0]]  # list-of-one embedding
    assert qc["n_results"] == 4
    assert qc["where"] is None


def test_chromadb_similarity_search_forwards_metadata_filter(monkeypatch):
    _install_fake_chromadb(monkeypatch)

    embedder = _FakeEmbedder()
    client = _FakeClient()
    store = ChromaDBVectorStore(
        embedder=embedder, client=client, collection_name="filtered"
    )

    out = asyncio.run(
        store.asimilarity_search("search", k=2, metadata_filter={"topic": "math"})
    )

    assert [d.page_content for d in out] == ["D0", "D1"]
    col = client.collections["filtered"]
    assert col.query_calls[0]["where"] == {"topic": "math"}


def test_chromadb_similarity_search_empty_query(monkeypatch):
    _install_fake_chromadb(monkeypatch)

    store = ChromaDBVectorStore(embedder=_FakeEmbedder(), client=_FakeClient())
    assert asyncio.run(store.asimilarity_search("", k=5)) == []  # early-return branch


def test_chromadb_similarity_search_handles_empty_results(monkeypatch):
    _install_fake_chromadb(monkeypatch)

    class _EmptyResultCollection(_FakeCollection):
        def query(self, *, query_embeddings, n_results, where=None):
            self.query_calls.append(
                dict(
                    query_embeddings=query_embeddings, n_results=n_results, where=where
                )
            )
            return {"documents": []}  # no per-query list

    class _ClientWithEmpty(_FakeClient):
        def get_or_create_collection(self, name: str):
            self.collections[name] = _EmptyResultCollection()
            return self.collections[name]

    store = ChromaDBVectorStore(embedder=_FakeEmbedder(), client=_ClientWithEmpty())
    assert asyncio.run(store.asimilarity_search("anything", k=3)) == []


def test_chromadb_add_documents_writes_an_enum_in_metadata_as_its_value(monkeypatch):
    from fairlib.core.types import SideEffect

    _install_fake_chromadb(monkeypatch)
    client = _FakeClient()
    store = ChromaDBVectorStore(
        embedder=_FakeEmbedder(), client=client, collection_name="enums"
    )

    asyncio.run(
        store.aadd_documents(
            [Document(page_content="alpha", metadata={"effect": SideEffect.READ_ONLY})]
        )
    )

    call = client.collections["enums"].add_calls[0]
    assert call["metadatas"] == [{"effect": "read_only"}]


def test_chromadb_similarity_search_sends_an_enum_filter_as_its_value(monkeypatch):
    from fairlib.core.types import SideEffect

    _install_fake_chromadb(monkeypatch)
    client = _FakeClient()
    store = ChromaDBVectorStore(
        embedder=_FakeEmbedder(), client=client, collection_name="where"
    )

    asyncio.run(
        store.asimilarity_search(
            "q", k=1, metadata_filter={"effect": [SideEffect.READ_ONLY]}
        )
    )

    where = client.collections["where"].query_calls[0]["where"]
    assert where == {"effect": {"$in": ["read_only"]}}


def _chroma_where(monkeypatch, metadata_filter):
    _install_fake_chromadb(monkeypatch)
    client = _FakeClient()
    store = ChromaDBVectorStore(
        embedder=_FakeEmbedder(), client=client, collection_name="where"
    )
    hits = asyncio.run(
        store.asimilarity_search("q", k=3, metadata_filter=metadata_filter)
    )
    return hits, client.collections["where"].query_calls


def test_chromadb_sends_a_list_filter_as_membership(monkeypatch):
    _, calls = _chroma_where(monkeypatch, {"topic": ["math", "poetry"]})

    assert calls[0]["where"] == {"topic": {"$in": ["math", "poetry"]}}


def test_chromadb_sends_two_keys_as_a_conjunction(monkeypatch):
    _, calls = _chroma_where(monkeypatch, {"topic": "math", "level": [1, 2]})

    assert calls[0]["where"] == {
        "$and": [{"topic": "math"}, {"level": {"$in": [1, 2]}}]
    }


def test_chromadb_answers_an_empty_membership_without_a_query(monkeypatch):
    hits, calls = _chroma_where(monkeypatch, {"topic": "math", "level": []})

    assert hits == []
    assert calls == []
