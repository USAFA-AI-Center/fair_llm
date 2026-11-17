# tests/modules/memory/test_vector_faiss.py
import asyncio
import inspect
import os
import pickle
import sys
import threading
import types

import numpy as np
import pytest

import fairlib.modules.memory.vector_faiss as vf_mod
from fairlib.core.errors import ConfigurationError
from fairlib.core.interfaces.embedder import AbstractEmbedder
from fairlib.core.types import Document


class _Doc(Document):
    """The document type the store builds while the test patches it in."""


class _DummyEmbedder(AbstractEmbedder):
    def __init__(self, dim=3):
        self.dim = dim

    def _vec_for_text(self, t: str):
        # Simple deterministic embedding:
        v = np.zeros(self.dim, dtype=np.float32)
        v[0] = float(len(t))
        v[1] = float(sum(1 for c in t.lower() if c == "a"))
        v[2] = 1.0
        return v.tolist()

    async def aembed_documents(self, texts):
        return [self._vec_for_text(t) for t in texts]

    async def aembed_query(self, text):
        return self._vec_for_text(text)


class _FakeIndexFlatIP:
    def __init__(self, d: int):
        self.d = d
        self._vecs = np.zeros((0, d), dtype=np.float32)
        self.ntotal = 0


class _FakeIndexIDMap:
    def __init__(self, base: _FakeIndexFlatIP):
        self.base = base
        self.d = base.d
        self._ids = np.array([], dtype=np.int64)

    @property
    def ntotal(self) -> int:
        return int(self._ids.size)

    def add_with_ids(self, embs: np.ndarray, ids: np.ndarray):
        assert embs.shape[1] == self.d
        if self.base._vecs.size == 0:
            self.base._vecs = embs.astype(np.float32, copy=True)
        else:
            self.base._vecs = np.vstack(
                [self.base._vecs, embs.astype(np.float32, copy=False)]
            )
        self._ids = np.concatenate([self._ids, ids.astype(np.int64, copy=False)])

    def search(self, q: np.ndarray, k: int):
        # inner product search
        if self.ntotal == 0:
            return np.empty((q.shape[0], 0), dtype=np.float32), np.empty(
                (q.shape[0], 0), dtype=np.int64
            )
        # q: (1, d); vecs: (N, d)
        sims = self.base._vecs @ q[0].astype(np.float32)
        # top-k indices in descending order
        order = np.argsort(-sims)[:k]
        indices = self._ids[order][None, :]  # shape (1, k)
        D = sims[order][None, :].astype(np.float32)
        return D, indices


def _normalize_L2(arr: np.ndarray):
    # Normalize each row to unit L2 norm (in place)
    if arr.ndim == 1:
        denom = np.linalg.norm(arr) + 1e-12
        arr /= denom
        return
    norms = np.linalg.norm(arr, axis=1, keepdims=True) + 1e-12
    arr /= norms


def _write_index(index: _FakeIndexIDMap, path: str):
    payload = {
        "d": index.d,
        "ids": index._ids,
        "vecs": index.base._vecs,
    }
    with open(path, "wb") as f:
        pickle.dump(payload, f)


def _read_index(path: str) -> _FakeIndexIDMap:
    with open(path, "rb") as f:
        payload = pickle.load(f)
    base = _FakeIndexFlatIP(payload["d"])
    base._vecs = payload["vecs"]
    idx = _FakeIndexIDMap(base)
    idx._ids = payload["ids"]
    return idx


class _FakeGpuResources:
    pass


def _index_cpu_to_gpu(resources, device, index_obj):
    # Just return the same object (pretend GPU mirror)
    return index_obj


def _install_fake_faiss(monkeypatch):
    """Point the store module at the fake faiss for this test only."""
    fake = types.SimpleNamespace(
        IndexFlatIP=_FakeIndexFlatIP,
        IndexIDMap=_FakeIndexIDMap,
        normalize_L2=_normalize_L2,
        write_index=_write_index,
        read_index=_read_index,
        StandardGpuResources=_FakeGpuResources,
        index_cpu_to_gpu=_index_cpu_to_gpu,
        omp_set_num_threads=lambda n: None,
    )
    monkeypatch.setitem(sys.modules, "faiss", fake)
    monkeypatch.setattr(vf_mod, "faiss", fake, raising=False)
    monkeypatch.setattr(vf_mod, "_FAISS_AVAILABLE", True, raising=True)


def _install_no_torch(monkeypatch):
    monkeypatch.setattr(vf_mod, "_TORCH_AVAILABLE", False, raising=True)


def _install_torch_cuda_available(monkeypatch, available=True):
    class _Cuda:
        @staticmethod
        def is_available():
            return available

    class _Torch:
        cuda = _Cuda()

    monkeypatch.setattr(vf_mod, "_TORCH_AVAILABLE", True, raising=True)
    monkeypatch.setattr(vf_mod, "torch", _Torch(), raising=True)


def _patch_document(monkeypatch):
    monkeypatch.setattr(vf_mod, "Document", _Doc, raising=True)


def test_importerror_when_faiss_missing(monkeypatch):
    monkeypatch.setattr(vf_mod, "_FAISS_AVAILABLE", False, raising=True)
    with pytest.raises(ImportError):
        vf_mod.FaissVectorStore(embedder=_DummyEmbedder())


def test_add_and_search_cpu_basic(tmp_path, monkeypatch):
    _install_fake_faiss(monkeypatch)
    _install_no_torch(monkeypatch)
    _patch_document(monkeypatch)

    emb = _DummyEmbedder(dim=3)
    store = vf_mod.FaissVectorStore(
        embedder=emb, index_dir=str(tmp_path), use_gpu=False, normalize=True
    )

    docs: list[Document] = [
        _Doc("alpha", {"id": 1}),
        _Doc("beta", {"id": 2}),
        _Doc("aardvark", {"id": 3}),
    ]
    asyncio.run(store.aadd_documents(docs))

    assert store.ntotal == 3

    hits = asyncio.run(store.asimilarity_search("aard", k=2))
    # Expect "aardvark" near top because 'a' count is high + length
    assert len(hits) == 2
    assert isinstance(hits[0], _Doc)
    assert any(h.page_content == "aardvark" for h in hits)


@pytest.mark.asyncio
async def test_async_search(tmp_path, monkeypatch):
    _install_fake_faiss(monkeypatch)
    _install_no_torch(monkeypatch)
    _patch_document(monkeypatch)

    emb = _DummyEmbedder()
    store = vf_mod.FaissVectorStore(embedder=emb, index_dir=str(tmp_path))
    await store.aadd_documents([_Doc("alpha"), _Doc("beta")])

    hits = await store.asimilarity_search("alp", k=1)
    assert len(hits) == 1
    assert hits[0].page_content in ("alpha", "beta")


def test_search_edge_cases(tmp_path, monkeypatch):
    _install_fake_faiss(monkeypatch)
    _install_no_torch(monkeypatch)
    _patch_document(monkeypatch)

    store = vf_mod.FaissVectorStore(embedder=_DummyEmbedder(), index_dir=str(tmp_path))
    # No index yet
    assert asyncio.run(store.asimilarity_search("", k=3)) == []
    assert (
        asyncio.run(store.asimilarity_search("q", k=3)) == []
    )  # index is None / ntotal==0

    # After adding, empty query still returns []
    asyncio.run(store.aadd_documents([_Doc("x")]))
    assert asyncio.run(store.asimilarity_search("", k=3)) == []


def test_dimension_mismatch_raises(tmp_path, monkeypatch):
    _install_fake_faiss(monkeypatch)
    _install_no_torch(monkeypatch)
    _patch_document(monkeypatch)

    emb3 = _DummyEmbedder(dim=3)
    store = vf_mod.FaissVectorStore(embedder=emb3, index_dir=str(tmp_path))
    asyncio.run(store.aadd_documents([_Doc("aaa")]))

    # A later add through an embedder of another dimension.
    class _Embedder4(_DummyEmbedder):
        def __init__(self):
            super().__init__(dim=4)

    store.embedder = _Embedder4()

    with pytest.raises(ConfigurationError):
        asyncio.run(store.aadd_documents([_Doc("bbbb")]))


def test_persist_and_load_roundtrip(tmp_path, monkeypatch):
    _install_fake_faiss(monkeypatch)
    _install_no_torch(monkeypatch)
    _patch_document(monkeypatch)

    emb = _DummyEmbedder()
    store = vf_mod.FaissVectorStore(embedder=emb, index_dir=str(tmp_path))
    docs: list[Document] = [_Doc("alpha", {"i": 1}), _Doc("beta", {"i": 2})]
    asyncio.run(store.aadd_documents(docs))

    # The index and its JSON mapping exist; no pickle is written.
    idx_path = os.path.join(str(tmp_path), "index.faiss")
    map_path = os.path.join(str(tmp_path), "mapping.json")
    assert os.path.exists(idx_path) and os.path.exists(map_path)
    assert not os.path.exists(os.path.join(str(tmp_path), "mapping.pkl"))

    # New instance, same dir, load
    store2 = vf_mod.FaissVectorStore(embedder=emb, index_dir=str(tmp_path))
    ok = asyncio.run(store2.load())
    assert ok is True
    assert store2.ntotal == 2

    # Search returns Documents with correct contents
    hits = asyncio.run(store2.asimilarity_search("alp", k=2))
    assert any(h.page_content == "alpha" for h in hits)
    assert any(h.metadata.get("i") == 2 for h in hits)


def test_gpu_path_when_available(tmp_path, monkeypatch):
    _install_fake_faiss(monkeypatch)
    _install_torch_cuda_available(monkeypatch, available=True)
    _patch_document(monkeypatch)

    emb = _DummyEmbedder()
    store = vf_mod.FaissVectorStore(embedder=emb, index_dir=str(tmp_path), use_gpu=True)

    asyncio.run(store.aadd_documents([_Doc("gamma"), _Doc("delta")]))
    # After add, GPU mirror should be attempted and marked
    assert store.use_gpu is True
    # In our fake, we always "succeed"
    assert store.faiss_on_gpu is True

    hits = asyncio.run(store.asimilarity_search("gam", k=1))
    assert len(hits) == 1


def test_gpu_not_available_disables_gpu(tmp_path, monkeypatch):
    _install_fake_faiss(monkeypatch)
    _install_torch_cuda_available(monkeypatch, available=False)
    _patch_document(monkeypatch)

    emb = _DummyEmbedder()
    store = vf_mod.FaissVectorStore(embedder=emb, index_dir=str(tmp_path), use_gpu=True)

    asyncio.run(store.aadd_documents([_Doc("x"), _Doc("y")]))
    assert store.faiss_on_gpu is False
    # Search should still work via CPU
    assert asyncio.run(store.asimilarity_search("x", k=1))


def test_an_enum_in_document_metadata_persists_as_its_value(tmp_path, monkeypatch):
    import json

    from fairlib.core.types import SideEffect

    _install_fake_faiss(monkeypatch)
    _install_no_torch(monkeypatch)
    _patch_document(monkeypatch)

    store = vf_mod.FaissVectorStore(embedder=_DummyEmbedder(), index_dir=str(tmp_path))
    asyncio.run(store.aadd_documents([_Doc("alpha", {"effect": SideEffect.READ_ONLY})]))

    with open(store._mapping_json_path, encoding="utf-8") as f:
        payload = json.load(f)
    assert payload["metadatas"] == [{"effect": "read_only"}]


def _stored_store(tmp_path, monkeypatch, docs):
    _install_fake_faiss(monkeypatch)
    _install_no_torch(monkeypatch)
    _patch_document(monkeypatch)
    store = vf_mod.FaissVectorStore(embedder=_DummyEmbedder(), index_dir=str(tmp_path))
    asyncio.run(store.aadd_documents(docs))
    return store


def test_persist_writes_the_json_mapping_only(tmp_path, monkeypatch):
    store = _stored_store(tmp_path, monkeypatch, [_Doc("alpha", {"i": 1})])
    (tmp_path / "mapping.pkl").write_bytes(b"stale")

    asyncio.run(store.persist())

    assert sorted(p.name for p in tmp_path.iterdir()) == [
        "index.faiss",
        "mapping.json",
        "mapping.pkl",
    ]
    assert (tmp_path / "mapping.pkl").read_bytes() == b"stale"
    reloaded = vf_mod.FaissVectorStore(
        embedder=_DummyEmbedder(), index_dir=str(tmp_path)
    )
    assert asyncio.run(reloaded.load()) is True
    assert [d.page_content for d in reloaded._documents] == ["alpha"]


def test_a_pickle_only_index_directory_is_refused_naming_the_reingest(
    tmp_path, monkeypatch
):
    _stored_store(tmp_path, monkeypatch, [_Doc("alpha")])
    (tmp_path / "mapping.json").unlink()
    (tmp_path / "mapping.pkl").write_bytes(pickle.dumps({"page_contents": ["x"]}))

    store = vf_mod.FaissVectorStore(embedder=_DummyEmbedder(), index_dir=str(tmp_path))
    with pytest.raises(ConfigurationError, match="mapping.pkl") as caught:
        asyncio.run(store.load())

    assert "re-ingest" in str(caught.value)
    assert store._documents == []


@pytest.mark.parametrize("bad", [float("nan"), [1], {"a": 1}, None], ids=repr)
def test_a_mapping_holding_a_non_scalar_is_refused_naming_the_file(
    tmp_path, monkeypatch, bad
):
    import json

    _stored_store(tmp_path, monkeypatch, [_Doc("alpha", {"score": 1.0})])
    mapping = tmp_path / "mapping.json"
    payload = json.loads(mapping.read_text())
    payload["metadatas"][0]["score"] = bad
    mapping.write_text(json.dumps(payload))

    store = vf_mod.FaissVectorStore(embedder=_DummyEmbedder(), index_dir=str(tmp_path))
    with pytest.raises(ConfigurationError, match="mapping.json.*score"):
        asyncio.run(store.load())


def test_a_new_mapping_takes_the_mode_of_the_index_beside_it(tmp_path, monkeypatch):
    import stat

    previous = os.umask(0o022)
    try:
        _stored_store(tmp_path, monkeypatch, [_Doc("alpha")])
    finally:
        os.umask(previous)

    index_mode = stat.S_IMODE(os.stat(tmp_path / "index.faiss").st_mode)
    mapping_mode = stat.S_IMODE(os.stat(tmp_path / "mapping.json").st_mode)
    assert mapping_mode == index_mode == 0o644


@pytest.mark.parametrize(
    "document",
    [
        [{"page_contents": ["alpha"], "metadatas": [{}]}],
        {"page_contents": ["alpha", 5], "metadatas": [{}, {}], "version": 1},
    ],
    ids=["a-list", "a-non-str-page-content"],
)
def test_a_mapping_of_another_shape_is_refused_naming_the_file(
    tmp_path, monkeypatch, document
):
    import json

    _stored_store(tmp_path, monkeypatch, [_Doc("alpha")])
    (tmp_path / "mapping.json").write_text(json.dumps(document))

    store = vf_mod.FaissVectorStore(embedder=_DummyEmbedder(), index_dir=str(tmp_path))
    with pytest.raises(ConfigurationError, match="mapping.json"):
        asyncio.run(store.load())


def test_a_mapping_write_that_fails_mid_write_leaves_the_previous_mapping(
    tmp_path, monkeypatch
):
    from tests.core.torn_writes import torn_writes

    store = _stored_store(tmp_path, monkeypatch, [_Doc("alpha", {"i": 1})])
    before = (tmp_path / "mapping.json").read_bytes()
    # A changed mapping in memory, so the torn write differs from the file.
    store._documents.append(_Doc("beta " * 200, {"i": 2}))
    # Only the mapping write is torn; the index write is not under test here.
    monkeypatch.setattr(vf_mod.faiss, "write_index", lambda index, path: None)

    with torn_writes(), pytest.raises(OSError):
        asyncio.run(store.persist())

    assert (tmp_path / "mapping.json").read_bytes() == before
    assert not [p.name for p in tmp_path.iterdir() if p.name.endswith(".tmp")]


def _on_disk_call_recorder(store, target, attribute, monkeypatch):
    """Record, when target.attribute runs, whether it is off the loop and under the lock."""
    original = getattr(target, attribute)
    seen = []

    def recording(*args, **kwargs):
        seen.append((threading.current_thread(), store._lock.locked()))
        return original(*args, **kwargs)

    monkeypatch.setattr(target, attribute, recording)
    return seen


def test_load_reads_the_disk_off_the_loop_under_the_lock(tmp_path, monkeypatch):
    stored = _stored_store(tmp_path, monkeypatch, [_Doc("alpha", {"i": 1})])
    seen = _on_disk_call_recorder(stored, vf_mod.faiss, "read_index", monkeypatch)

    async def scenario():
        answer = stored.load()
        assert inspect.isawaitable(answer)
        assert await answer is True
        return threading.current_thread()

    loop_thread = asyncio.run(scenario())
    assert [(thread is not loop_thread, locked) for thread, locked in seen] == [
        (True, True)
    ]


def test_persist_writes_the_disk_off_the_loop_under_the_lock(tmp_path, monkeypatch):
    stored = _stored_store(tmp_path, monkeypatch, [_Doc("alpha", {"i": 1})])
    seen = _on_disk_call_recorder(stored, vf_mod.faiss, "write_index", monkeypatch)

    async def scenario():
        answer = stored.persist()
        assert inspect.isawaitable(answer)
        await answer
        return threading.current_thread()

    loop_thread = asyncio.run(scenario())
    assert [(thread is not loop_thread, locked) for thread, locked in seen] == [
        (True, True)
    ]


def test_a_search_during_a_load_waits_for_the_load(tmp_path, monkeypatch):
    """A search that reaches the index mid-load sees the loaded store, whole."""
    stored = _stored_store(
        tmp_path, monkeypatch, [_Doc("alpha", {"i": 1}), _Doc("beta", {"i": 2})]
    )
    loading = threading.Event()
    finish = threading.Event()
    read_index = vf_mod.faiss.read_index

    def held_read(path):
        loading.set()
        assert finish.wait(5)
        return read_index(path)

    monkeypatch.setattr(vf_mod.faiss, "read_index", held_read)

    async def scenario():
        load = asyncio.ensure_future(stored.load())
        await asyncio.to_thread(loading.wait, 5)
        search = asyncio.ensure_future(stored.asimilarity_search("alp", k=2))
        await asyncio.sleep(0.05)
        assert not search.done()
        finish.set()
        assert await load is True
        return await search

    hits = asyncio.run(scenario())
    assert sorted(hit.page_content for hit in hits) == ["alpha", "beta"]


def test_a_query_of_another_length_is_refused_typed(tmp_path, monkeypatch):
    stored = _stored_store(tmp_path, monkeypatch, [_Doc("alpha", {"i": 1})])

    async def short_query(text):
        return [1.0, 0.0]

    monkeypatch.setattr(stored.embedder, "aembed_query", short_query)

    with pytest.raises(ConfigurationError, match="length 2"):
        asyncio.run(stored.asimilarity_search("alp", k=1))


@pytest.mark.parametrize(
    "answer",
    [
        [[1.0, 0.0, 0.0], [1.0]],
        [[1.0, 0.0, 0.0]],
        [],
        [[]],
        ["a", "b"],
        [1.0, 2.0],
        [["a"], ["b"]],
        [[[1.0]], [[2.0]]],
    ],
    ids=repr,
)
def test_an_embedder_answer_that_is_no_rectangle_is_refused_typed(
    tmp_path, monkeypatch, answer
):
    _install_fake_faiss(monkeypatch)
    _install_no_torch(monkeypatch)
    _patch_document(monkeypatch)
    store = vf_mod.FaissVectorStore(embedder=_DummyEmbedder(), index_dir=str(tmp_path))

    async def what_it_answers(texts):
        return answer

    monkeypatch.setattr(store.embedder, "aembed_documents", what_it_answers)

    with pytest.raises(ConfigurationError, match="The embedder answered"):
        asyncio.run(store.aadd_documents([_Doc("alpha"), _Doc("beta")]))
    assert store.ntotal == 0
    assert list(tmp_path.iterdir()) == []
