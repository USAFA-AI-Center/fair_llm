import importlib
import os
import pickle
import sys
import types

import numpy as np

import fairlib.modules.memory.vector_faiss as vf_mod
from fairlib.core.types import Document
from fairlib.modules.memory.retriever import SimpleRetriever
from fairlib.modules.memory.vector_inmemory import InMemoryVectorStore
from fairlib.utils.chunking import FixedSizeChunker, SemanticChunker, SentenceChunker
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

    def embed_documents(self, texts):
        return [self._vec_for_text(t) for t in texts]

    def embed_query(self, text):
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
    sys.modules["faiss"] = fake
    importlib.reload(vf_mod)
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
    semantic_chunks = SemanticChunker().split_text(text, max_chars=30)

    assert all(len(chunk) <= 20 for chunk in sentence_chunks)
    assert all(len(chunk) <= 10 for chunk in fixed_chunks)
    assert any("Gamma" in chunk for chunk in semantic_chunks)
    assert SentenceChunker().name == "sentence"


def test_retriever_passes_metadata_filters_to_inmemory_store():
    store = InMemoryVectorStore()
    store.add_documents(
        [
            Document("algebra", {"topic": "math"}),
            Document("poetry", {"topic": "literature"}),
            Document("geometry", {"topic": "math"}),
        ]
    )
    retriever = SimpleRetriever(store)

    hits = retriever.retrieve("anything", top_k=5, metadata_filter={"topic": "math"})

    assert [doc.page_content for doc in hits] == ["algebra", "geometry"]


def test_faiss_store_incremental_add_filter_and_json_mapping(tmp_path, monkeypatch):
    _install_fake_faiss(monkeypatch)
    store = vf_mod.FaissVectorStore(
        _DummyEmbedder(), index_dir=str(tmp_path), normalize=False
    )
    store.add_documents([Document("alpha", {"topic": "a"})])
    store.add_documents([Document("zzzzzz", {"topic": "z"})])

    assert store.ntotal == 2
    assert os.path.exists(tmp_path / "mapping.json")

    hits = store.similarity_search("zz", k=1, metadata_filter={"topic": "z"})
    assert [doc.page_content for doc in hits] == ["zzzzzz"]

    reloaded = vf_mod.FaissVectorStore(
        _DummyEmbedder(), index_dir=str(tmp_path), normalize=False
    )
    assert reloaded.load() is True
    assert reloaded.ntotal == 2
    assert (
        reloaded.similarity_search("zz", k=1, metadata_filter={"topic": "z"})[
            0
        ].metadata["topic"]
        == "z"
    )


def test_metadata_matches_compares_an_enum_member_as_its_value():
    from fairlib.core.interfaces.tools import SideEffect
    from fairlib.modules.memory.filters import metadata_matches

    member = SideEffect.READ_ONLY
    assert metadata_matches({"effect": member}, {"effect": "read_only"})
    assert metadata_matches({"effect": "read_only"}, {"effect": member})
    assert metadata_matches({"effect": "read_only"}, {"effect": [member]})
    assert metadata_matches({"effect": member}, {"effect": {"read_only"}})
    assert not metadata_matches({"effect": "mutating"}, {"effect": member})


def test_metadata_matches_keeps_each_other_value_on_its_own_equality():
    from dataclasses import dataclass

    from fairlib.core.interfaces.tools import SideEffect
    from fairlib.modules.memory.filters import metadata_matches

    @dataclass
    class First:
        x: int

    @dataclass
    class Second:
        x: int

    assert not metadata_matches({"k": First(1)}, {"k": Second(1)})
    assert not metadata_matches({"k": First(1)}, {"k": [Second(1)]})
    assert not metadata_matches({"k": {"d": First(1)}}, {"k": {"d": Second(1)}})
    assert metadata_matches({"k": First(1)}, {"k": First(1)})
    assert metadata_matches(
        {"k": {"effect": "read_only"}}, {"k": {"effect": SideEffect.READ_ONLY}}
    )


def _raise_on_iteration(self):
    raise RuntimeError("the filter cannot be iterated")


def test_a_membership_filter_that_cannot_be_read_is_refused_typed():
    import pytest

    from fairlib.core.errors import ConfigurationError
    from fairlib.modules.memory.filters import metadata_matches

    for kind in (list, tuple, set, frozenset):
        broken = type("Broken", (kind,), {"__iter__": _raise_on_iteration})
        assert metadata_matches({"status": "active"}, {"status": broken(["active"])})
        with pytest.raises(ConfigurationError, match="could not be compared"):
            metadata_matches({"status": "open"}, {"status": broken(["active"])})


class _RaisesAgainstStr:
    def __eq__(self, other):
        if isinstance(other, str):
            raise RuntimeError("cannot compare with a str")
        return NotImplemented

    __hash__ = object.__hash__


def test_a_value_that_fails_against_an_enum_value_is_refused_typed():
    import pytest

    from fairlib.core.errors import ConfigurationError
    from fairlib.core.interfaces.tools import SideEffect
    from fairlib.modules.memory.filters import metadata_matches

    member = SideEffect.READ_ONLY
    for expected in (member, [member], (member,), {member}):
        with pytest.raises(ConfigurationError, match="could not be compared"):
            metadata_matches({"k": _RaisesAgainstStr()}, {"k": expected})
    assert not metadata_matches({"k": _RaisesAgainstStr()}, {"k": [1, 2]})


class _UnreadableDict(dict):
    def items(self):
        raise RuntimeError("the mapping cannot be read")


def test_a_conversion_refusal_reaches_the_caller_unwrapped():
    import pytest

    from fairlib.core.errors import ConfigurationError
    from fairlib.modules.memory.filters import metadata_matches

    with pytest.raises(ConfigurationError, match="plain data") as info:
        metadata_matches({"k": _UnreadableDict(a=1)}, {"k": {"a": 1}})
    assert "could not be compared" not in str(info.value)
    assert not isinstance(info.value.__cause__, ConfigurationError)
