# <NOT_REVIEWED>
import asyncio
import os
import pickle
import sys
import types

import numpy as np
import pytest

import fairlib.modules.memory.vector_faiss as vf_mod
import fairlib.utils.chunking as chunking_mod
from fairlib.core.errors import ConfigurationError
from fairlib.core.types import Document
from fairlib.modules.memory.retriever import SimpleRetriever
from fairlib.modules.memory.vector_inmemory import InMemoryVectorStore
from fairlib.utils.chunking import FixedSizeChunker, resolve_chunking_strategy
from fairlib.utils.document_processor import DocumentProcessor


class _DummyEmbedder:
    def __init__(self, dim=3):
        self.dim = dim

    def _vec_for_text(self, text):
        v = np.zeros(self.dim, dtype=np.float32)
        v[0] = float(len(text))
        v[1] = float(sum(1 for c in text.lower() if c == "z"))
        v[2] = 1.0
        return v.tolist()

    async def aembed_documents(self, texts):
        return [self._vec_for_text(t) for t in texts]

    async def aembed_query(self, text):
        return self._vec_for_text(text)


class _FakeIndexFlatIP:
    def __init__(self, d):
        self.d = d
        self._vecs = np.zeros((0, d), dtype=np.float32)


class _FakeIndexIDMap:
    def __init__(self, base):
        self.base = base
        self.d = base.d
        self._ids = np.array([], dtype=np.int64)

    @property
    def ntotal(self):
        return int(self._ids.size)

    def add_with_ids(self, embs, ids):
        self.base._vecs = (
            embs if self.base._vecs.size == 0 else np.vstack([self.base._vecs, embs])
        )
        self._ids = np.concatenate([self._ids, ids])

    def search(self, q, k):
        sims = self.base._vecs @ q[0]
        order = np.argsort(-sims)[:k]
        return sims[order][None, :], self._ids[order][None, :]


def _normalize_l2(arr):
    norms = np.linalg.norm(arr, axis=1, keepdims=True) + 1e-12
    arr /= norms


def _write_index(index, path):
    with open(path, "wb") as f:
        pickle.dump({"d": index.d, "ids": index._ids, "vecs": index.base._vecs}, f)


def _read_index(path):
    with open(path, "rb") as f:
        payload = pickle.load(f)
    base = _FakeIndexFlatIP(payload["d"])
    base._vecs = payload["vecs"]
    idx = _FakeIndexIDMap(base)
    idx._ids = payload["ids"]
    return idx


def _install_fake_faiss(monkeypatch):
    fake = types.SimpleNamespace(
        IndexFlatIP=_FakeIndexFlatIP,
        IndexIDMap=_FakeIndexIDMap,
        normalize_L2=_normalize_l2,
        write_index=_write_index,
        read_index=_read_index,
        omp_set_num_threads=lambda n: None,
    )
    monkeypatch.setitem(sys.modules, "faiss", fake)
    monkeypatch.setattr(vf_mod, "faiss", fake, raising=False)
    monkeypatch.setattr(vf_mod, "_FAISS_AVAILABLE", True, raising=True)
    monkeypatch.setattr(vf_mod, "_TORCH_AVAILABLE", False, raising=True)


def test_document_processor_supports_pluggable_chunkers(tmp_path):
    text = "Alpha sentence. Beta sentence.\n\nGamma paragraph is here."
    proc = DocumentProcessor(
        {
            "files_directory": str(tmp_path / "files"),
            "supported_extensions": {".txt"},
            "max_chunk_chars": 20,
            "chunking_strategy": "sentence",
        }
    )

    sentence_chunks = proc.split_text(text)
    fixed_chunks = proc.split_text(
        text, strategy=FixedSizeChunker(overlap=2), max_chars=10
    )
    semantic_chunks = proc.split_text(text, strategy="semantic", max_chars=30)

    assert all(len(chunk) <= 20 for chunk in sentence_chunks)
    assert all(len(chunk) <= 10 for chunk in fixed_chunks)
    assert any("Gamma" in chunk for chunk in semantic_chunks)


@pytest.mark.parametrize(
    ("name", "chunker_type"),
    [
        ("semantic", chunking_mod._SemanticChunker),
        ("sentence", chunking_mod._SentenceChunker),
        ("fixed", FixedSizeChunker),
    ],
)
def test_each_strategy_name_resolves_to_its_chunker(name, chunker_type):
    assert type(resolve_chunking_strategy(name)) is chunker_type


def test_the_chunking_contract_asks_for_split_text_alone():
    """A chunker is any object with split_text: neither the protocol nor a
    built-in chunker carries a name label."""
    from fairlib.core.interfaces.chunking import ChunkingStrategy

    assert not hasattr(ChunkingStrategy, "name")
    for name in ("semantic", "sentence", "fixed"):
        assert not hasattr(resolve_chunking_strategy(name), "name")


@pytest.mark.parametrize("name", ["paragraph", "Semantic", " fixed ", ""])
def test_a_name_outside_the_three_strategies_is_refused(name):
    with pytest.raises(ConfigurationError, match="Unknown chunking strategy"):
        resolve_chunking_strategy(name)


def test_retriever_passes_metadata_filters_to_inmemory_store():
    store = InMemoryVectorStore(_DummyEmbedder())
    asyncio.run(
        store.aadd_documents(
            [
                Document("algebra", {"topic": "math"}),
                Document("poetry", {"topic": "literature"}),
                Document("geometry", {"topic": "math"}),
            ]
        )
    )
    retriever = SimpleRetriever(store)

    hits = asyncio.run(
        retriever.aretrieve("anything", top_k=5, metadata_filter={"topic": "math"})
    )

    assert sorted(doc.page_content for doc in hits) == ["algebra", "geometry"]


def test_faiss_store_incremental_add_filter_and_json_mapping(tmp_path, monkeypatch):
    _install_fake_faiss(monkeypatch)
    store = vf_mod.FaissVectorStore(
        _DummyEmbedder(), index_dir=str(tmp_path), normalize=False
    )
    asyncio.run(store.aadd_documents([Document("alpha", {"topic": "a"})]))
    asyncio.run(store.aadd_documents([Document("zzzzzz", {"topic": "z"})]))

    assert store.ntotal == 2
    assert os.path.exists(tmp_path / "mapping.json")

    hits = asyncio.run(
        store.asimilarity_search("zz", k=1, metadata_filter={"topic": "z"})
    )
    assert [doc.page_content for doc in hits] == ["zzzzzz"]

    reloaded = vf_mod.FaissVectorStore(
        _DummyEmbedder(), index_dir=str(tmp_path), normalize=False
    )
    assert asyncio.run(reloaded.load()) is True
    assert reloaded.ntotal == 2
    assert (
        asyncio.run(
            reloaded.asimilarity_search("zz", k=1, metadata_filter={"topic": "z"})
        )[0].metadata["topic"]
        == "z"
    )


def test_metadata_matches_compares_an_enum_member_as_its_value():
    from fairlib.core.metadata_filter import metadata_matches
    from fairlib.core.types import SideEffect

    member = SideEffect.READ_ONLY
    assert metadata_matches({"effect": member}, {"effect": "read_only"})
    assert metadata_matches({"effect": "read_only"}, {"effect": member})
    assert metadata_matches({"effect": "read_only"}, {"effect": [member]})
    assert metadata_matches({"effect": member}, {"effect": {"read_only"}})
    assert not metadata_matches({"effect": "mutating"}, {"effect": member})


def test_metadata_matches_refuses_a_filter_value_outside_the_vocabulary():
    """A dataclass or a mapping filter value is refused naming the key; a stored
    dataclass never matches a scalar filter."""
    from dataclasses import dataclass

    import pytest

    from fairlib.core.errors import ConfigurationError
    from fairlib.core.metadata_filter import metadata_matches

    @dataclass
    class First:
        x: int

    for value in (First(1), [First(1)], {"d": "read_only"}, {"$in": ["a"]}):
        with pytest.raises(ConfigurationError, match='"k"'):
            metadata_matches({"k": First(1)}, {"k": value})
    assert not metadata_matches({"k": First(1)}, {"k": 1})


class _HostileIter(list):
    def __iter__(self):
        raise RuntimeError("the filter cannot be iterated")


def test_a_membership_filter_of_another_container_type_is_refused_unread():
    import pytest

    from fairlib.core.errors import ConfigurationError
    from fairlib.core.metadata_filter import metadata_matches

    for kind in (list, tuple, set, frozenset):
        subclass = type("Sub", (kind,), {})
        with pytest.raises(ConfigurationError, match="status"):
            metadata_matches({"status": "active"}, {"status": subclass(["active"])})
    with pytest.raises(ConfigurationError, match="status"):
        metadata_matches({"status": "active"}, {"status": _HostileIter(["active"])})


class _RaisesOnCompare:
    def __eq__(self, other):
        raise RuntimeError("cannot compare")

    __hash__ = object.__hash__


def test_a_stored_value_of_another_type_never_matches_and_is_never_compared():
    from fairlib.core.metadata_filter import metadata_matches
    from fairlib.core.types import SideEffect

    member = SideEffect.READ_ONLY
    for expected in (member, [member], (member,), {member}, [1, 2], "read_only"):
        assert not metadata_matches({"k": _RaisesOnCompare()}, {"k": expected})


class _UnreadableDict(dict):
    def items(self):
        raise RuntimeError("the mapping cannot be read")


def test_a_stored_mapping_is_never_read_and_a_mapping_filter_is_refused():
    import pytest

    from fairlib.core.errors import ConfigurationError
    from fairlib.core.metadata_filter import metadata_matches

    assert not metadata_matches({"k": _UnreadableDict(a=1)}, {"k": "a"})
    with pytest.raises(ConfigurationError, match='"k"'):
        metadata_matches({"k": {"a": 1}}, {"k": _UnreadableDict(a=1)})
