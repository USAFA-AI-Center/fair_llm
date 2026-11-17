# tests/conformance/test_retriever_conformance.py
"""The retriever and scorer conformance suites, the partner, and what makes each row fail."""

import asyncio
import inspect
import time

import numpy as np
import pytest

import fairlib
from fairlib import (
    AbstractRetriever,
    CrossEncoderScorerCase,
    RetrieverCase,
    check_conformance,
)
from fairlib.conformance import CheckStatus
from fairlib.conformance.partners import (
    MinimalEmbedder,
    MinimalRetriever,
    MinimalVectorStore,
)
from fairlib.conformance.retrievers import RETRIEVER_SUITE as SUITE
from fairlib.core.errors import ConfigurationError
from fairlib.core.metadata_filter import checked_metadata_filter, metadata_matches
from fairlib.core.types import Document
from fairlib.modules.memory.retriever import SimpleRetriever
from fairlib.modules.memory.retriever_rerank import CrossEncoderRerankingRetriever


def _check(case):
    return asyncio.run(check_conformance(case))


def _status(report, check: str) -> CheckStatus:
    (finding,) = [f for f in report.findings if f.check == check]
    return finding.status


class _KeepsTheOrder:
    """Scores each candidate by its place, so a re-rank keeps the store's order."""

    def predict(self, pairs, /):
        return [float(-index) for index, _ in enumerate(pairs)]


class _ByLength:
    def predict(self, pairs, /):
        return [float(len(passage)) for _, passage in pairs]


def _reranking(store):
    return CrossEncoderRerankingRetriever(
        SimpleRetriever(store), _KeepsTheOrder(), rerank_k=20
    )


@pytest.mark.parametrize(
    ("make", "subject"),
    [
        (MinimalRetriever, "MinimalRetriever"),
        (SimpleRetriever, "SimpleRetriever"),
        (_reranking, "CrossEncoderRerankingRetriever"),
    ],
)
def test_the_partner_and_the_shipped_retrievers_conform(make, subject) -> None:
    report = _check(RetrieverCase(make=make))
    assert report.interface == "AbstractRetriever"
    assert report.subject == subject
    assert report.ok, report.render()


def test_a_declared_filter_takes_each_arm_of_its_row() -> None:
    declared_off = _check(RetrieverCase(make=MinimalRetriever))
    honored = _check(RetrieverCase(make=SimpleRetriever))
    for report, word in ((declared_off, "declared"), (honored, "honored")):
        (finding,) = [
            f for f in report.findings if f.check == "filter_honored_or_declared_off"
        ]
        assert word in finding.detail


class _Base(AbstractRetriever):
    supports_metadata_filter = True

    def __init__(self, store) -> None:
        self.store = store

    async def aretrieve(self, query, top_k=5, *, metadata_filter=None):
        return await self.store.asimilarity_search(
            query, k=top_k, metadata_filter=metadata_filter
        )


class _PositionalOnly(_Base):
    async def aretrieve(self, q, k=5, *, metadata_filter=None):  # pyright: ignore[reportIncompatibleMethodOverride]
        return await super().aretrieve(q, k, metadata_filter=metadata_filter)


class _IgnoresTopK(_Base):
    async def aretrieve(self, query, top_k=5, *, metadata_filter=None):
        return await super().aretrieve(query, 100, metadata_filter=metadata_filter)


class _Reversed(_Base):
    async def aretrieve(self, query, top_k=5, *, metadata_filter=None):
        hits = await super().aretrieve(query, 100, metadata_filter=metadata_filter)
        return list(reversed(hits))[:top_k]


class _DropsMetadata(_Base):
    async def aretrieve(self, query, top_k=5, *, metadata_filter=None):
        hits = await super().aretrieve(query, top_k, metadata_filter=metadata_filter)
        return [Document(hit.page_content) for hit in hits]


class _ChangesAKey(_Base):
    async def aretrieve(self, query, top_k=5, *, metadata_filter=None):
        hits = await super().aretrieve(query, top_k, metadata_filter=metadata_filter)
        return [Document(hit.page_content, {"topic": "other"}) for hit in hits]


class _DropsAKeyAddsAScore(_Base):
    async def aretrieve(self, query, top_k=5, *, metadata_filter=None):
        hits = await super().aretrieve(query, top_k, metadata_filter=metadata_filter)
        return [Document(hit.page_content, {"score": 0.5}) for hit in hits]


class _AddsAScore(_Base):
    async def aretrieve(self, query, top_k=5, *, metadata_filter=None):
        hits = await super().aretrieve(query, top_k, metadata_filter=metadata_filter)
        return [
            Document(hit.page_content, {**hit.metadata, "score": 0.5}) for hit in hits
        ]


class _ReturnsText(_Base):
    async def aretrieve(self, query, top_k=5, *, metadata_filter=None):
        hits = await super().aretrieve(query, top_k, metadata_filter=metadata_filter)
        return [hit.page_content for hit in hits]


class _NoneForNothing(_Base):
    async def aretrieve(self, query, top_k=5, *, metadata_filter=None):
        hits = await super().aretrieve(query, top_k, metadata_filter=metadata_filter)
        return hits or None


class _IgnoresTheFilter(_Base):
    async def aretrieve(self, query, top_k=5, *, metadata_filter=None):
        return await super().aretrieve(query, top_k)


class _SilentlyOff(_Base):
    """Declares no filter and still answers when given one."""

    supports_metadata_filter = False

    async def aretrieve(self, query, top_k=5, *, metadata_filter=None):
        return await super().aretrieve(query, top_k)


class _NotADeclaration(_Base):
    supports_metadata_filter = "yes"


class _SwallowsFailure(_Base):
    async def aretrieve(self, query, top_k=5, *, metadata_filter=None):
        try:
            return await super().aretrieve(
                query, top_k, metadata_filter=metadata_filter
            )
        except ConfigurationError:
            if metadata_filter is None:
                return []
            raise


class _Blocks(_Base):
    async def aretrieve(self, query, top_k=5, *, metadata_filter=None):
        if top_k == 2:
            time.sleep(0.25)
        return await super().aretrieve(query, top_k, metadata_filter=metadata_filter)


class _SyncMember(_Base):
    def aretrieve(self, query, top_k=5, *, metadata_filter=None):  # pyright: ignore[reportIncompatibleMethodOverride]
        return []


@pytest.mark.parametrize(
    ("planted", "row"),
    [
        (_PositionalOnly, "called_by_keyword"),
        (_IgnoresTopK, "top_k_is_a_ceiling"),
        (_Reversed, "nearest_first"),
        (_DropsMetadata, "returns_documents"),
        (_ChangesAKey, "returns_documents"),
        (_DropsAKeyAddsAScore, "returns_documents"),
        (_ReturnsText, "returns_documents"),
        (_ReturnsText, "runs_with_partners"),
        (_NoneForNothing, "no_results_is_an_empty_list"),
        (_IgnoresTheFilter, "filter_honored_or_declared_off"),
        (_SilentlyOff, "filter_honored_or_declared_off"),
        (_NotADeclaration, "filter_honored_or_declared_off"),
        (_SwallowsFailure, "failure_is_typed"),
        (_Blocks, "cooperates_with_the_loop"),
        (_SyncMember, "members_are_async"),
    ],
)
def test_each_planted_breach_fails_its_row(planted, row) -> None:
    report = _check(RetrieverCase(make=planted, name="lax"))
    assert _status(report, row) is CheckStatus.FAILED, report.render()


def test_a_retriever_adding_a_key_keeps_the_metadata_whole() -> None:
    report = _check(RetrieverCase(make=_AddsAScore))
    assert _status(report, "returns_documents") is CheckStatus.PASSED, report.render()


def test_every_row_is_in_the_table() -> None:
    assert {check.name for check in SUITE.checks} == {
        "members_are_async",
        "called_by_keyword",
        "top_k_is_a_ceiling",
        "nearest_first",
        "returns_documents",
        "no_results_is_an_empty_list",
        "filter_honored_or_declared_off",
        "failure_is_typed",
        "cooperates_with_the_loop",
        "runs_with_partners",
    }


def test_the_contract_is_async_only_and_names_its_keywords() -> None:
    assert AbstractRetriever.__abstractmethods__ == {"aretrieve"}
    assert AbstractRetriever.supports_metadata_filter is False
    assert not hasattr(AbstractRetriever, "retrieve")
    parameters = inspect.signature(AbstractRetriever.aretrieve).parameters
    assert list(parameters) == ["self", "query", "top_k", "metadata_filter"]
    assert parameters["metadata_filter"].kind is inspect.Parameter.KEYWORD_ONLY
    assert inspect.iscoroutinefunction(AbstractRetriever.aretrieve)


@pytest.mark.parametrize(
    "sync_form", ["retrieve", "retrieve_hybrid"], ids=lambda name: name
)
def test_the_shipped_retrievers_have_only_the_async_form(sync_form) -> None:
    assert not hasattr(SimpleRetriever, sync_form)
    assert not hasattr(CrossEncoderRerankingRetriever, sync_form)


def test_the_root_holds_no_hybrid_retrieval() -> None:
    assert not hasattr(fairlib, "HybridRetrievalResult")


def test_a_filters_keyword_is_refused_by_python() -> None:
    """The contract names its keywords, so filters= never reaches a store."""
    with pytest.raises(TypeError, match="filters"):
        SimpleRetriever(None).aretrieve("q", filters={"a": 1})  # pyright: ignore[reportArgumentType, reportCallIssue]


def test_the_reranker_declares_what_its_base_declares() -> None:
    store = MinimalVectorStore(MinimalEmbedder())
    off = CrossEncoderRerankingRetriever(MinimalRetriever(store), _ByLength())
    on = CrossEncoderRerankingRetriever(SimpleRetriever(store), _ByLength())
    assert off.supports_metadata_filter is False
    assert on.supports_metadata_filter is True


def test_the_filter_checker_and_matcher_read_one_vocabulary() -> None:
    assert metadata_matches({"a": 1}, checked_metadata_filter({"a": [1, 2]}))


class _NumpyScores:
    def predict(self, pairs, /):
        return np.asarray([float(len(p)) for _, p in pairs], dtype="float32")


class _OneScoreShort(_ByLength):
    def predict(self, pairs, /):
        return super().predict(pairs)[1:]


class _Strings(_ByLength):
    def predict(self, pairs, /):  # pyright: ignore[reportIncompatibleMethodOverride]
        return [str(score) for score in super().predict(pairs)]


class _Bools(_ByLength):
    def predict(self, pairs, /):  # pyright: ignore[reportIncompatibleMethodOverride]
        return [True for _ in pairs]


class _Infinite(_ByLength):
    def predict(self, pairs, /):
        return [float("inf") for _ in pairs]


class _Sorted(_ByLength):
    """Answers in score order, not in the pairs' order."""

    def predict(self, pairs, /):
        return sorted(super().predict(pairs))


class _Raises(_ByLength):
    def predict(self, pairs, /):
        raise ValueError("no model")


class _NoPredict:
    pass


@pytest.mark.parametrize("scorer", [_ByLength, _NumpyScores])
def test_a_conforming_scorer_passes_its_row(scorer) -> None:
    report = _check(CrossEncoderScorerCase(make=scorer))
    assert report.interface == "CrossEncoderScorer"
    assert report.ok, report.render()


@pytest.mark.parametrize(
    "scorer",
    [_OneScoreShort, _Strings, _Bools, _Infinite, _Sorted, _Raises, _NoPredict],
)
def test_a_scorer_breaking_the_rule_fails_its_row(scorer) -> None:
    """Each fails in a run too, except one that breaks only the order of its scores."""
    report = _check(CrossEncoderScorerCase(make=scorer, name="lax"))
    in_a_run = [] if scorer is _Sorted else ["runs_with_partners"]
    rows = ["one_finite_number_per_pair_in_order", *in_a_run]
    assert [f.check for f in report.failures] == rows
