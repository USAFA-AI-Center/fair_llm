# tests/modules/memory/conformance/test_vector_store_conformance.py
"""The shipped vector stores through the shared vector-store conformance suite.

Chroma runs on an in-process EphemeralClient with telemetry off, FAISS on
the real faiss library over a temporary directory, InMemory as it is, and the
minimal partner beside them; all run on the suite's own deterministic embedder, so nothing here
reaches the network or a GPU. Each check is one row, with the three stores
inside it. Each planted store below breaks one row, so each row is seen to fail.
"""

import asyncio
import inspect
import math
import time
import uuid

import pytest

from fairlib.conformance import (
    CheckStatus,
    VectorStoreCase,
    check_conformance,
)
from fairlib.conformance.partners import MinimalEmbedder, MinimalVectorStore
from fairlib.conformance.vector_stores import _NEAREST_FIRST, _QUERY, SUITE
from fairlib.core.errors import ConfigurationError, FairlibError
from fairlib.core.interfaces.memory import AbstractVectorStore
from fairlib.core.metadata_filter import (
    checked_document_metadata,
    checked_metadata_filter,
    metadata_matches,
)
from fairlib.core.types import Document
from fairlib.modules.memory.vector_inmemory import InMemoryVectorStore

chromadb = pytest.importorskip("chromadb", reason="chromadb not installed")
pytest.importorskip("faiss", reason="faiss not installed")

from chromadb.config import Settings  # noqa: E402

from fairlib.modules.memory.vector_chroma import ChromaDBVectorStore  # noqa: E402
from fairlib.modules.memory.vector_faiss import FaissVectorStore  # noqa: E402


def _check(case: VectorStoreCase):
    return asyncio.run(check_conformance(case))


def _chroma(embedder):
    client = chromadb.EphemeralClient(Settings(anonymized_telemetry=False))
    return ChromaDBVectorStore(
        embedder=embedder, client=client, collection_name=f"c{uuid.uuid4().hex}"
    )


@pytest.fixture(scope="module")
def reports(tmp_path_factory):
    root = tmp_path_factory.mktemp("faiss")
    cases = [
        VectorStoreCase(make=_chroma, name="chroma"),
        VectorStoreCase(
            make=lambda embedder: FaissVectorStore(
                embedder, index_dir=str(root / uuid.uuid4().hex)
            ),
            name="faiss",
        ),
        VectorStoreCase(make=InMemoryVectorStore, name="inmemory"),
        VectorStoreCase(make=MinimalVectorStore, name="minimal"),
    ]
    return [_check(case) for case in cases]


@pytest.mark.parametrize("check", [check.name for check in SUITE.checks])
def test_every_shipped_store_and_the_partner_pass(reports, check):
    for report in reports:
        (finding,) = [f for f in report.findings if f.check == check]
        assert finding.status is CheckStatus.PASSED, (
            report.subject + ": " + (finding.render())
        )


class _IgnoresTheFilter(MinimalVectorStore):
    """Answers every search with every document, whatever the filter."""

    async def asimilarity_search(self, query, k=5, *, metadata_filter=None):
        return await super().asimilarity_search(query, k)


class _AcceptsACallable(MinimalVectorStore):
    """Applies a callable filter value as a predicate, outside the vocabulary."""

    async def asimilarity_search(self, query, k=5, *, metadata_filter=None):
        rule = dict(metadata_filter or {})
        if any(callable(value) for value in rule.values()):
            hits = await super().asimilarity_search(query, k)
            return [
                doc
                for doc in hits
                if all(
                    value(doc.metadata.get(key)) if callable(value) else True
                    for key, value in rule.items()
                )
            ]
        return await super().asimilarity_search(
            query, k, metadata_filter=metadata_filter
        )


def test_the_suite_fails_a_store_that_ignores_the_filter():
    report = _check(VectorStoreCase(make=_IgnoresTheFilter, name="lax"))

    failed = {f.check for f in report.failures}
    assert "equality" in failed
    assert not report.ok
    assert "lax" in report.render()


def test_the_suite_fails_a_store_that_accepts_a_callable():
    report = _check(VectorStoreCase(make=_AcceptsACallable, name="lax"))

    failed = {f.check for f in report.failures}
    assert failed == {"refuses_callable"}
    assert "<function _never>" in report.failures[0].detail


def test_each_check_holds_its_own_store_given_the_minimal_embedder():
    built = []

    def make(embedder):
        built.append(InMemoryVectorStore(embedder))
        return built[-1]

    report = _check(VectorStoreCase(make=make))
    assert report.ok, report.render()
    assert report.subject == "InMemoryVectorStore"
    assert report.interface == "AbstractVectorStore"
    assert len(built) >= len(SUITE.checks) + 2
    assert len({id(store) for store in built}) == len(built)


def test_a_store_is_made_with_the_minimal_embedder():
    embedders = []

    def make(embedder):
        embedders.append(embedder)
        return MinimalVectorStore(embedder)

    _check(VectorStoreCase(make=make))
    assert type(embedders[0]) is MinimalEmbedder


def test_a_factory_returning_one_store_twice_fails_every_check():
    shared = MinimalVectorStore(MinimalEmbedder())
    report = _check(VectorStoreCase(make=lambda e: shared))
    assert {f.status for f in report.findings} == {CheckStatus.FAILED}
    assert all("fresh subject" in f.detail for f in report.findings)


class _RefusesToAdd(MinimalVectorStore):
    async def aadd_documents(self, documents):
        raise ValueError("read only")


def test_a_store_that_cannot_add_fails_the_rows_that_add_with_the_reason():
    report = _check(VectorStoreCase(make=_RefusesToAdd))
    (equality,) = [f for f in report.findings if f.check == "equality"]
    assert equality.status is CheckStatus.FAILED
    assert "aadd_documents raised ValueError" in equality.detail


class _SearchHangs(MinimalVectorStore):
    async def asimilarity_search(self, query, k=5, *, metadata_filter=None):
        await asyncio.sleep(30)
        return []


def test_a_store_that_hangs_is_a_finding_within_the_bound():
    started = time.perf_counter()
    report = _check(VectorStoreCase(make=_SearchHangs, timeout_seconds=0.05))
    assert time.perf_counter() - started < 20
    (equality,) = [f for f in report.findings if f.check == "equality"]
    assert equality.status is CheckStatus.FAILED
    assert "timeout_seconds" in equality.detail


def _status(report, check):
    (finding,) = [f for f in report.findings if f.check == check]
    return finding.status


class _IgnoresK(MinimalVectorStore):
    async def asimilarity_search(self, query, k=5, *, metadata_filter=None):
        return await super().asimilarity_search(
            query, 100, metadata_filter=metadata_filter
        )


class _NeverRanks(MinimalVectorStore):
    """Returns what matches in the order it was added, as a list would."""

    async def asimilarity_search(self, query, k=5, *, metadata_filter=None):
        checked = checked_metadata_filter(metadata_filter)
        return [
            document
            for document, _ in self._entries
            if metadata_matches(document.metadata, checked)
        ][: max(k, 0)]


class _FarthestFirst(MinimalVectorStore):
    async def asimilarity_search(self, query, k=5, *, metadata_filter=None):
        hits = await super().asimilarity_search(
            query, 100, metadata_filter=metadata_filter
        )
        return list(reversed(hits))[: max(k, 0)]


class _DropsMetadata(MinimalVectorStore):
    async def asimilarity_search(self, query, k=5, *, metadata_filter=None):
        hits = await super().asimilarity_search(
            query, k, metadata_filter=metadata_filter
        )
        return [Document(hit.page_content) for hit in hits]


class _StringifiesMetadata(MinimalVectorStore):
    async def asimilarity_search(self, query, k=5, *, metadata_filter=None):
        hits = await super().asimilarity_search(
            query, k, metadata_filter=metadata_filter
        )
        return [
            Document(hit.page_content, {key: str(v) for key, v in hit.metadata.items()})
            for hit in hits
        ]


class _LosesEarlierDocuments(MinimalVectorStore):
    async def aadd_documents(self, documents):
        self._entries.clear()
        await super().aadd_documents(documents)


class _FailsOnNothing(MinimalVectorStore):
    async def aadd_documents(self, documents):
        if not documents:
            raise ValueError("nothing to add")
        await super().aadd_documents(documents)


class _KeepsOneOfEachText(MinimalVectorStore):
    async def aadd_documents(self, documents):
        by_text = {document.page_content: document for document in documents}
        await super().aadd_documents(list(by_text.values()))


class _ReadsADimension(MinimalVectorStore):
    async def aadd_documents(self, documents):
        getattr(self._embedder, "dimension", None)
        await super().aadd_documents(documents)


class _SwallowsEmbedderFailure(MinimalVectorStore):
    async def aadd_documents(self, documents):
        try:
            await super().aadd_documents(documents)
        except FairlibError:
            pass

    async def asimilarity_search(self, query, k=5, *, metadata_filter=None):
        try:
            return await super().asimilarity_search(
                query, k, metadata_filter=metadata_filter
            )
        except ConfigurationError:
            checked_metadata_filter(metadata_filter)
            return []


class _WrapsEmbedderFailureRaw(MinimalVectorStore):
    async def aadd_documents(self, documents):
        try:
            await super().aadd_documents(documents)
        except FairlibError as exc:
            raise ValueError("raw") from exc


class _SharedStateSearch(MinimalVectorStore):
    """Holds a search's answer on self across an await, so concurrent searches cross."""

    async def asimilarity_search(self, query, k=5, *, metadata_filter=None):
        self.answer = await super().asimilarity_search(
            query, k, metadata_filter=metadata_filter
        )
        await asyncio.sleep(0)
        self.answer = self.answer[:1]
        await asyncio.sleep(0)
        return self.answer


class _Blocks(MinimalVectorStore):
    async def asimilarity_search(self, query, k=5, *, metadata_filter=None):
        if k == 2:
            time.sleep(0.25)
        return await super().asimilarity_search(
            query, k, metadata_filter=metadata_filter
        )


class _SyncSearch(MinimalVectorStore):
    def asimilarity_search(self, query, k=5, *, metadata_filter=None):  # type: ignore[override]
        return []


class _StoresAList(MinimalVectorStore):
    """Stores any metadata as it is given."""

    async def aadd_documents(self, documents):
        for document in documents:
            vector = await self._embedder.aembed_query(document.page_content)
            self._entries.append((document, vector))


class _StoresThePartBeforeTheRefusal(MinimalVectorStore):
    async def aadd_documents(self, documents):
        for document in documents:
            await super().aadd_documents([document])


class _DeleteRemovesNothing(MinimalVectorStore):
    async def adelete(self, metadata_filter):
        checked_metadata_filter(metadata_filter, required=True)
        return 0


class _DeleteCountsWrong(MinimalVectorStore):
    async def adelete(self, metadata_filter):
        await super().adelete(metadata_filter)
        return 1


class _DeleteTakesNoneForAll(MinimalVectorStore):
    async def adelete(self, metadata_filter):
        if metadata_filter is None:
            removed = len(self._entries)
            self._entries.clear()
            return removed
        return await super().adelete(metadata_filter)


class _DeleteWipesOnEmpty(MinimalVectorStore):
    async def adelete(self, metadata_filter):
        if not metadata_filter:
            removed = len(self._entries)
            self._entries.clear()
            return removed
        return await super().adelete(metadata_filter)


class _DeleteAcceptsAnything(MinimalVectorStore):
    async def adelete(self, metadata_filter):
        try:
            return await super().adelete(metadata_filter)
        except ConfigurationError:
            return 0


class _AddBrokenByDelete(MinimalVectorStore):
    async def adelete(self, metadata_filter):
        removed = await super().adelete(metadata_filter)
        self.aadd_documents = self._refuses  # type: ignore[method-assign]
        return removed

    async def _refuses(self, documents):
        raise ValueError("closed")


class _EmptyStoreAnswersNone(MinimalVectorStore):
    async def asimilarity_search(self, query, k=5, *, metadata_filter=None):  # pyright: ignore[reportIncompatibleMethodOverride]
        hits = await super().asimilarity_search(
            query, k, metadata_filter=metadata_filter
        )
        return hits or None


class _StripsMetadataStrings(MinimalVectorStore):
    """Trims a metadata str's edges on the way in, as a tidy backend might."""

    async def aadd_documents(self, documents):
        await super().aadd_documents(
            [
                Document(
                    document.page_content,
                    {
                        key: value.strip() if isinstance(value, str) else value
                        for key, value in document.metadata.items()
                    },
                )
                for document in documents
            ]
        )


class _ClearRemovesNothing(MinimalVectorStore):
    async def aclear(self):
        return None


class _ClearKeepsTheUnlabeled(MinimalVectorStore):
    """Clears through what a filter can reach, so an unlabeled document stays."""

    async def aclear(self):
        self._entries = [entry for entry in self._entries if not entry[0].metadata]


class _ClearCounts(MinimalVectorStore):
    async def aclear(self):  # pyright: ignore[reportIncompatibleMethodOverride]
        removed = len(self._entries)
        await super().aclear()
        return removed


class _AddBrokenByClear(MinimalVectorStore):
    async def aclear(self):
        await super().aclear()
        self.aadd_documents = self._refuses  # type: ignore[method-assign]

    async def _refuses(self, documents):
        raise ValueError("closed")


class _ClearIsSync(MinimalVectorStore):
    def aclear(self):  # type: ignore[override]
        self._entries = []


class _EmptyQueryRanks(MinimalVectorStore):
    """Embeds an empty query and ranks on it."""

    async def asimilarity_search(self, query, k=5, *, metadata_filter=None):
        return await super().asimilarity_search(
            query or "a stand-in", k, metadata_filter=metadata_filter
        )


class _ZipsWhatTheEmbedderAnswers(MinimalVectorStore):
    """Pairs documents with vectors without counting, so a short answer drops some."""

    async def aadd_documents(self, documents):
        vectors = await self._embedder.aembed_documents(
            [document.page_content for document in documents]
        )
        self._entries.extend(zip(documents, vectors))


class _TruncatesTheQuery(MinimalVectorStore):
    """Compares a query of another length over the length both share."""

    async def asimilarity_search(self, query, k=5, *, metadata_filter=None):
        checked = checked_metadata_filter(metadata_filter)
        if not query or k < 1:
            return []
        wanted = await self._embedder.aembed_query(query)
        return [
            document
            for document, _ in sorted(
                self._entries,
                key=lambda e: sum((x - y) ** 2 for x, y in zip(wanted, e[1])),
            )
            if metadata_matches(document.metadata, checked)
        ][:k]


class _NoFilterMeansNothing(MinimalVectorStore):
    async def asimilarity_search(self, query, k=5, *, metadata_filter=None):
        if not metadata_filter:
            return []
        return await super().asimilarity_search(
            query, k, metadata_filter=metadata_filter
        )


@pytest.mark.parametrize(
    ("planted", "row"),
    [
        (_IgnoresK, "k_is_a_ceiling"),
        (_NeverRanks, "nearest_first"),
        (_FarthestFirst, "nearest_first"),
        (_DropsMetadata, "document_round_trips"),
        (_StringifiesMetadata, "document_round_trips"),
        (_NoFilterMeansNothing, "no_filter_means_all"),
        (_EmptyStoreAnswersNone, "empty_store_answers_empty"),
        (_LosesEarlierDocuments, "add_after_search"),
        (_FailsOnNothing, "add_nothing_is_fine"),
        (_KeepsOneOfEachText, "duplicate_texts_kept"),
        (_ReadsADimension, "embedder_contract_only"),
        (_SwallowsEmbedderFailure, "embedder_failure_is_typed"),
        (_WrapsEmbedderFailureRaw, "embedder_failure_is_typed"),
        (_SharedStateSearch, "concurrent_searches"),
        (_Blocks, "cooperates_with_the_loop"),
        (_SyncSearch, "members_are_async"),
        (_StoresAList, "refuses_non_scalar_metadata"),
        (_StoresThePartBeforeTheRefusal, "refuses_non_scalar_metadata"),
        (_DeleteRemovesNothing, "delete_removes_what_matches"),
        (_DeleteCountsWrong, "delete_removes_what_matches"),
        (_DeleteCountsWrong, "delete_matching_nothing_is_zero"),
        (_DeleteTakesNoneForAll, "delete_refuses_no_filter"),
        (_DeleteWipesOnEmpty, "delete_refuses_no_filter"),
        (_DeleteAcceptsAnything, "delete_refuses_a_bad_filter"),
        (_AddBrokenByDelete, "add_after_delete"),
        (_StripsMetadataStrings, "document_round_trips"),
        (_ClearRemovesNothing, "clear_removes_everything"),
        (_ClearKeepsTheUnlabeled, "clear_removes_everything"),
        (_ClearCounts, "clear_removes_everything"),
        (_AddBrokenByClear, "add_after_clear"),
        (_ClearIsSync, "members_are_async"),
        (_EmptyQueryRanks, "an_empty_query_answers_empty"),
        (_ZipsWhatTheEmbedderAnswers, "a_short_embedder_answer_is_refused"),
        (_TruncatesTheQuery, "a_short_embedder_answer_is_refused"),
    ],
)
def test_each_planted_breach_fails_its_row(planted, row):
    report = _check(VectorStoreCase(make=planted, name="lax"))
    assert _status(report, row) is CheckStatus.FAILED, report.render()


def test_the_rows_on_k_rank_and_round_trip_are_in_the_table():
    names = {check.name for check in SUITE.checks}
    assert {"k_is_a_ceiling", "nearest_first", "document_round_trips"} <= names


def test_nearest_first_agrees_under_every_metric_a_store_may_use():
    """The ranked documents sit on one side of the query, so the metrics agree."""
    embedder = MinimalEmbedder()

    async def vectors():
        query = await embedder.aembed_query(_QUERY)
        documents = await embedder.aembed_documents(list(_NEAREST_FIRST))
        return query, documents

    query, documents = asyncio.run(vectors())

    def squared(a, b):
        return sum((x - y) ** 2 for x, y in zip(a, b))

    def inner(a, b):
        return sum(x * y for x, y in zip(a, b))

    def cosine(a, b):
        return inner(a, b) / math.sqrt(inner(a, a) * inner(b, b))

    by_distance = [squared(query, doc) for doc in documents]
    by_inner = [inner(query, doc) for doc in documents]
    by_cosine = [cosine(query, doc) for doc in documents]
    assert by_distance == sorted(by_distance)
    assert by_inner == sorted(by_inner, reverse=True)
    assert by_cosine == sorted(by_cosine, reverse=True)
    assert len(set(by_distance)) == len(by_distance)


def test_a_faiss_delete_survives_a_reload(tmp_path):
    """The rewritten index and mapping load back with what the delete left."""

    async def scenario():
        store = FaissVectorStore(MinimalEmbedder(), index_dir=str(tmp_path))
        await store.aadd_documents(
            [
                Document("lemon", {"topic": "fruit"}),
                Document("sigma", {"topic": "letter"}),
                Document("peach", {"topic": "fruit"}),
                Document("alpha", {"topic": "letter"}),
            ]
        )
        assert await store.adelete({"topic": "fruit"}) == 2
        reloaded = FaissVectorStore(MinimalEmbedder(), index_dir=str(tmp_path))
        assert await reloaded.load() is True
        assert reloaded.ntotal == 2
        hits = await reloaded.asimilarity_search("query", k=5)
        assert [hit.page_content for hit in hits] == ["sigma", "alpha"]
        await reloaded.aadd_documents([Document("mango", {"topic": "fruit"})])
        hits = await reloaded.asimilarity_search(
            "query", k=5, metadata_filter={"topic": "fruit"}
        )
        assert [hit.page_content for hit in hits] == ["mango"]
        assert await reloaded.adelete({"topic": ["fruit", "letter"]}) == 3
        assert await reloaded.asimilarity_search("query", k=5) == []

    asyncio.run(scenario())


def test_a_faiss_clear_survives_a_reload(tmp_path):
    """Clearing forgets the saved files too, so a reload cannot bring a document back."""

    async def scenario():
        store = FaissVectorStore(MinimalEmbedder(), index_dir=str(tmp_path))
        await store.aadd_documents([Document("lemon", {}), Document("sigma", {"a": 1})])
        assert await store.aclear() is None
        assert store.ntotal == 0
        reloaded = FaissVectorStore(MinimalEmbedder(), index_dir=str(tmp_path))
        assert await reloaded.load() is False
        assert await reloaded.asimilarity_search("query", k=5) == []

    asyncio.run(scenario())


def test_a_faiss_short_answer_leaves_documents_and_vectors_paired(tmp_path):
    """A refused add moves no id, so the documents after it still find their vectors."""

    class OneShort(MinimalEmbedder):
        short = True

        async def aembed_documents(self, texts):
            vectors = await super().aembed_documents(texts)
            return vectors[:-1] if self.short else vectors

    async def scenario():
        embedder = OneShort()
        store = FaissVectorStore(embedder, index_dir=str(tmp_path))
        with pytest.raises(ConfigurationError, match="2 documents"):
            await store.aadd_documents([Document("lemon", {}), Document("sigma", {})])
        embedder.short = False
        await store.aadd_documents([Document("alpha", {})])
        assert store.ntotal == 1
        hits = await store.asimilarity_search("query", k=5)
        assert [hit.page_content for hit in hits] == ["alpha"]

    asyncio.run(scenario())


@pytest.mark.parametrize("remove", ["aclear", "adelete"])
def test_a_chroma_removal_outlasts_the_backend_statement_limit(remove):
    """A removal of thousands of documents goes through in batches the backend takes."""
    held = 6000

    async def scenario():
        store = _chroma(MinimalEmbedder())
        for start in range(0, held, 5000):
            size = min(5000, held - start)
            store.collection.add(
                embeddings=[[1.0, 0.0, 0.0, 0.5]] * size,
                documents=["the same text"] * size,
                metadatas=[{"topic": "fruit"}] * size,
                ids=[uuid.uuid4().hex for _ in range(size)],
            )
        if remove == "aclear":
            await store.aclear()
        else:
            assert await store.adelete({"topic": "fruit"}) == held
        assert store.collection.count() == 0

    asyncio.run(scenario())


def test_the_contract_is_async_only_with_an_abstract_delete():
    assert AbstractVectorStore.__abstractmethods__ == {
        "aadd_documents",
        "asimilarity_search",
        "adelete",
        "aclear",
    }
    clear = inspect.signature(AbstractVectorStore.aclear)
    assert list(clear.parameters) == ["self"]
    assert clear.return_annotation is None
    assert inspect.iscoroutinefunction(AbstractVectorStore.aclear)
    for member in ("add_documents", "similarity_search"):
        assert not hasattr(AbstractVectorStore, member)
    parameters = inspect.signature(AbstractVectorStore.asimilarity_search).parameters
    assert list(parameters) == ["self", "query", "k", "metadata_filter"]
    delete = inspect.signature(AbstractVectorStore.adelete).parameters
    assert delete["metadata_filter"].default is inspect.Parameter.empty


def test_the_memory_interfaces_module_holds_no_embedder():
    from fairlib.core.interfaces import memory

    assert not hasattr(memory, "AbstractEmbedder")


def test_the_store_checker_reads_document_metadata():
    import enum

    class Effect(enum.Enum):
        READ = "read"

    checked = checked_document_metadata(
        {"effect": Effect.READ, "page": 3, "score": 0.5, "kept": True, "source": "a"}
    )
    assert checked == {
        "effect": "read",
        "page": 3,
        "score": 0.5,
        "kept": True,
        "source": "a",
    }
    assert checked_document_metadata(None) == {}
    assert checked_document_metadata({}) == {}


@pytest.mark.parametrize(
    "bad",
    [
        {"a": ["b"]},
        {"a": ("b",)},
        {"a": {"b": 1}},
        {"a": None},
        {"a": float("nan")},
        {"a": 2**63},
        {1: "a"},
        {"$a": 1},
        {"a": "\ud800"},
        "not a mapping",
    ],
    ids=repr,
)
def test_the_store_checker_refuses_what_is_not_a_scalar(bad):
    with pytest.raises(ConfigurationError):
        checked_document_metadata(bad)


def test_the_filter_checker_refuses_no_filter_when_one_is_required():
    assert checked_metadata_filter({"a": 1}, required=True) == {"a": 1}
    for missing in (None, {}):
        with pytest.raises(ConfigurationError, match="refused"):
            checked_metadata_filter(missing, required=True)


def test_the_root_exports_the_store_authors_helpers():
    import fairlib

    assert fairlib.checked_document_metadata is checked_document_metadata
    assert fairlib.metadata_matches is metadata_matches


def test_the_store_checker_reads_the_vocabulary():
    """The ABC's checker returns the filter as plain values and refuses anything else."""
    import enum

    class Effect(enum.Enum):
        READ = "read"

    checked = checked_metadata_filter(
        {"effect": Effect.READ, "level": [1, 2.5], "tag": frozenset({"a"})}
    )

    assert checked == {"effect": "read", "level": (1, 2.5), "tag": ("a",)}
    assert checked_metadata_filter(None) == {}
    with pytest.raises(ConfigurationError, match="'level'|\"level\""):
        checked_metadata_filter({"level": None})
