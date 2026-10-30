# <NOT_REVIEWED>
"""The shipped vector stores through the shared vector-store conformance suite.

Chroma runs on an in-process EphemeralClient with telemetry off, FAISS on
the real faiss library over a temporary directory, InMemory as it is; all
three run on the suite's own deterministic embedder, so nothing here
reaches the network or a GPU. Each check is one row, with the three stores
inside it.
"""

import uuid

import pytest

from fairlib.conformance import (
    CheckStatus,
    VectorStoreConformanceCase,
    check_vector_store_conformance,
)
from fairlib.conformance.vector_stores import _SEARCHES
from fairlib.core.errors import ConfigurationError
from fairlib.core.interfaces.memory import AbstractVectorStore
from fairlib.modules.memory.vector_inmemory import InMemoryVectorStore

chromadb = pytest.importorskip("chromadb", reason="chromadb not installed")
pytest.importorskip("faiss", reason="faiss not installed")

from chromadb.config import Settings  # noqa: E402

from fairlib.modules.memory.vector_chroma import ChromaDBVectorStore  # noqa: E402
from fairlib.modules.memory.vector_faiss import FaissVectorStore  # noqa: E402


def _chroma(embedder):
    client = chromadb.EphemeralClient(Settings(anonymized_telemetry=False))
    return ChromaDBVectorStore(
        embedder=embedder, client=client, collection_name=f"c{uuid.uuid4().hex}"
    )


@pytest.fixture(scope="module")
def reports(tmp_path_factory):
    root = tmp_path_factory.mktemp("faiss")
    cases = [
        VectorStoreConformanceCase(name="chroma", make_store=_chroma),
        VectorStoreConformanceCase(
            name="faiss",
            make_store=lambda embedder: FaissVectorStore(
                embedder, index_dir=str(root / uuid.uuid4().hex)
            ),
        ),
        VectorStoreConformanceCase(
            name="inmemory", make_store=lambda embedder: InMemoryVectorStore()
        ),
    ]
    return [check_vector_store_conformance(case) for case in cases]


@pytest.mark.parametrize("check", [name for name, _ in _SEARCHES])
def test_every_shipped_store_passes(reports, check):
    for report in reports:
        (finding,) = [f for f in report.findings if f.check == check]
        assert finding.status is CheckStatus.PASSED, (
            report.subject + ": " + (finding.render())
        )


class _IgnoresTheFilter(InMemoryVectorStore):
    """Answers every search with every document, whatever the filter."""

    def similarity_search(self, query, k=5, *, metadata_filter=None, **kwargs):
        return list(self.documents.values())[:k]


class _AcceptsACallable(InMemoryVectorStore):
    """Applies a callable filter value as a predicate, outside the vocabulary."""

    def similarity_search(self, query, k=5, *, metadata_filter=None, **kwargs):
        rule = dict(metadata_filter or {})
        if any(callable(value) for value in rule.values()):
            return [
                doc
                for doc in self.documents.values()
                if all(
                    value(doc.metadata.get(key)) if callable(value) else True
                    for key, value in rule.items()
                )
            ][:k]
        return super().similarity_search(
            query, k, metadata_filter=metadata_filter, **kwargs
        )


def test_the_suite_fails_a_store_that_ignores_the_filter():
    report = check_vector_store_conformance(
        VectorStoreConformanceCase(name="lax", make_store=lambda e: _IgnoresTheFilter())
    )

    failed = {f.check for f in report.failures}
    assert "equality" in failed
    assert not report.ok
    assert "lax" in report.render()


def test_the_suite_fails_a_store_that_accepts_a_callable():
    report = check_vector_store_conformance(
        VectorStoreConformanceCase(name="lax", make_store=lambda e: _AcceptsACallable())
    )

    failed = {f.check for f in report.failures}
    assert failed == {"refuses_callable"}


def test_the_store_checker_reads_the_vocabulary():
    """The ABC's checker returns the filter as plain values and refuses anything else."""
    import enum

    class Effect(enum.Enum):
        READ = "read"

    checked = AbstractVectorStore.checked_metadata_filter(
        {"effect": Effect.READ, "level": [1, 2.5], "tag": frozenset({"a"})}
    )

    assert checked == {"effect": "read", "level": (1, 2.5), "tag": ("a",)}
    assert AbstractVectorStore.checked_metadata_filter(None) == {}
    with pytest.raises(ConfigurationError, match="'level'|\"level\""):
        AbstractVectorStore.checked_metadata_filter({"level": None})
