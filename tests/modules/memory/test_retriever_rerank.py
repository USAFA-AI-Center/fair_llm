# <NOT_REVIEWED>
# tests/modules/memory/test_retriever_rerank.py
import asyncio
import importlib.util
import itertools
import json
import subprocess
import sys
import typing
from collections.abc import AsyncIterator, Iterator
from pathlib import Path

import pytest

import fairlib.modules.memory.retriever_rerank as rr_mod
from fairlib.core.errors import ConfigurationError
from fairlib.core.interfaces.llm import AbstractChatModel, AbstractLanguageModel


class _Doc:
    def __init__(self, page_content, metadata=None):
        self.page_content = page_content
        self.metadata = metadata or {}


class _FakeBaseRetriever:
    def __init__(self, docs_sync=None, docs_async=None):
        self.docs_sync = docs_sync if docs_sync is not None else []
        self.docs_async = docs_async if docs_async is not None else list(self.docs_sync)
        self.sync_calls = []
        self.async_calls = []

    def retrieve(self, query: str, top_k: int = 5, **kwargs):
        # record calls for asserts
        self.sync_calls.append({"query": query, "top_k": top_k, "kwargs": kwargs})
        return list(self.docs_sync)[:top_k]

    async def aretrieve(self, query: str, top_k: int = 5, **kwargs):
        self.async_calls.append({"query": query, "top_k": top_k, "kwargs": kwargs})
        # pretend async work
        await asyncio.sleep(0)
        return list(self.docs_async)[:top_k]


class _FakeCrossEncoder:
    def __init__(self, scores):
        self.scores = scores
        self.calls = []

    def predict(self, pairs):
        self.calls.append(list(pairs))
        return list(self.scores[: len(pairs)])


def test_sync_rerank_basic(monkeypatch):
    monkeypatch.setattr(rr_mod, "Document", _Doc, raising=True)

    base_docs = [_Doc("d0"), _Doc("d1"), _Doc("d2")]
    base = _FakeBaseRetriever(docs_sync=base_docs)
    # scores for d0, d1, d2 -> best is d1, then d2, then d0
    ce = _FakeCrossEncoder(scores=[0.1, 0.9, 0.5])

    retr = rr_mod.CrossEncoderRerankingRetriever(
        base=base, cross_encoder=ce, rerank_k=10
    )

    out = retr.retrieve("q", top_k=2)
    assert [d.page_content for d in out] == ["d1", "d2"]
    # base was called once with rerank_k (10), not with requested top_k (2)
    assert base.sync_calls[0]["top_k"] == 10
    # cross-encoder saw 3 pairs with the original query and doc contents
    assert ce.calls and len(ce.calls[0]) == 3
    assert ce.calls[0][0] == ("q", "d0")


def test_sync_empty_candidates(monkeypatch):
    monkeypatch.setattr(rr_mod, "Document", _Doc, raising=True)
    base = _FakeBaseRetriever(docs_sync=[])
    ce = _FakeCrossEncoder(scores=[])
    retr = rr_mod.CrossEncoderRerankingRetriever(base, ce, rerank_k=5)

    out = retr.retrieve("q", top_k=3)
    assert out == []  # no candidates -> no results
    assert ce.calls == []  # predict not called


def test_sync_respects_rerank_k_and_kwargs(monkeypatch):
    monkeypatch.setattr(rr_mod, "Document", _Doc, raising=True)
    base_docs = [_Doc("a"), _Doc("b"), _Doc("c")]
    base = _FakeBaseRetriever(docs_sync=base_docs)
    ce = _FakeCrossEncoder(
        scores=[0.2, 0.3]
    )  # only 2 will be considered due to rerank_k
    retr = rr_mod.CrossEncoderRerankingRetriever(base, ce, rerank_k=2)

    out = retr.retrieve("query", top_k=5, foo=123)
    # The base should have been asked for only rerank_k=2 docs
    assert base.sync_calls[0]["top_k"] == 2
    assert base.sync_calls[0]["kwargs"]["foo"] == 123
    # We ranked only 2 docs, so at most 2 returned
    assert len(out) == 2
    assert [d.page_content for d in out] in (["b", "a"], ["a", "b"])  # based on scores


def test_sync_topk_more_than_candidates(monkeypatch):
    monkeypatch.setattr(rr_mod, "Document", _Doc, raising=True)
    base_docs = [_Doc("x"), _Doc("y"), _Doc("z")]
    base = _FakeBaseRetriever(docs_sync=base_docs)
    ce = _FakeCrossEncoder(scores=[0.3, 0.1, 0.2])
    retr = rr_mod.CrossEncoderRerankingRetriever(base, ce, rerank_k=10)

    # Ask for more than available
    out = retr.retrieve("q", top_k=10)
    assert len(out) == 3
    # order by scores desc: x (0.3), z (0.2), y (0.1)
    assert [d.page_content for d in out] == ["x", "z", "y"]


@pytest.mark.asyncio
async def test_async_rerank_basic(monkeypatch):
    monkeypatch.setattr(rr_mod, "Document", _Doc, raising=True)

    base_docs = [_Doc("p"), _Doc("q"), _Doc("r")]
    base = _FakeBaseRetriever(docs_async=base_docs)
    ce = _FakeCrossEncoder(scores=[0.0, 2.0, 1.0])

    retr = rr_mod.CrossEncoderRerankingRetriever(
        base=base, cross_encoder=ce, rerank_k=5
    )
    out = await retr.aretrieve("query-async", top_k=2)

    # Should re-order by CE scores: q (2.0), r (1.0)
    assert [d.page_content for d in out] == ["q", "r"]
    # Base aretrieve used rerank_k
    assert base.async_calls[0]["top_k"] == 5
    # CE predict called via to_thread; pairs recorded
    assert ce.calls and ce.calls[0][1] == ("query-async", "q")


@pytest.mark.asyncio
async def test_async_empty_candidates(monkeypatch):
    monkeypatch.setattr(rr_mod, "Document", _Doc, raising=True)

    base = _FakeBaseRetriever(docs_async=[])
    ce = _FakeCrossEncoder(scores=[])
    retr = rr_mod.CrossEncoderRerankingRetriever(base, ce, rerank_k=3)

    out = await retr.aretrieve("q", top_k=2)
    assert out == []
    assert ce.calls == []


# The typed cross-encoder contract: rerank_k, the scorer and its scores.


class _ReturnsScores:
    def __init__(self, result):
        self.result = result

    def predict(self, pairs):
        return self.result


def _retriever_returning(result, docs=("d0", "d1", "d2")):
    base = _FakeBaseRetriever(docs_sync=[_Doc(text) for text in docs])
    return rr_mod.CrossEncoderRerankingRetriever(base, _ReturnsScores(result))


def test_construction_refuses_a_rerank_k_that_is_not_an_int_and_a_scorer_without_predict(
    monkeypatch,
):
    monkeypatch.setattr(rr_mod, "Document", _Doc, raising=True)
    base = _FakeBaseRetriever()
    for refused in ("20", True, 2.0):
        with pytest.raises(ConfigurationError, match="rerank_k"):
            rr_mod.CrossEncoderRerankingRetriever(
                base, _FakeCrossEncoder([]), rerank_k=refused
            )
    with pytest.raises(ConfigurationError, match="predict"):
        rr_mod.CrossEncoderRerankingRetriever(base, object(), rerank_k=5)


def test_construction_refuses_a_rerank_k_below_one(monkeypatch):
    for refused in (0, -1):
        with pytest.raises(ConfigurationError, match="rerank_k"):
            rr_mod.CrossEncoderRerankingRetriever(
                _FakeBaseRetriever(), _FakeCrossEncoder([]), rerank_k=refused
            )


def test_the_model_abcs_type_streaming_alike():
    kinds = {}
    for cls in (AbstractLanguageModel, AbstractChatModel):
        for name in ("stream", "astream"):
            returns = typing.get_type_hints(getattr(cls, name))["return"]
            kinds[(cls.__name__, name)] = typing.get_origin(returns)
    assert kinds == {
        ("AbstractLanguageModel", "stream"): Iterator,
        ("AbstractLanguageModel", "astream"): AsyncIterator,
        ("AbstractChatModel", "stream"): Iterator,
        ("AbstractChatModel", "astream"): AsyncIterator,
    }


def test_a_score_result_of_the_wrong_length_is_refused(monkeypatch):
    monkeypatch.setattr(rr_mod, "Document", _Doc, raising=True)
    for result in ([0.1, 0.2], [0.1, 0.2, 0.3, 0.4]):
        with pytest.raises(ConfigurationError, match="3"):
            _retriever_returning(result).retrieve("q", top_k=2)


def test_numpy_float_and_int_scores_are_accepted(monkeypatch):
    numpy = pytest.importorskip("numpy")
    monkeypatch.setattr(rr_mod, "Document", _Doc, raising=True)
    floats = numpy.array([0.1, 0.9, 0.5], dtype=numpy.float32)
    ints = [numpy.int64(1), numpy.int64(3), numpy.int64(2)]
    assert [d.page_content for d in _retriever_returning(floats).retrieve("q")] == [
        "d1",
        "d2",
        "d0",
    ]
    assert [d.page_content for d in _retriever_returning(ints).retrieve("q")] == [
        "d1",
        "d2",
        "d0",
    ]


def test_a_str_bool_or_nan_score_is_refused_naming_its_index(monkeypatch):
    monkeypatch.setattr(rr_mod, "Document", _Doc, raising=True)
    for bad in ("0.5", True, float("nan")):
        with pytest.raises(ConfigurationError, match="score 1"):
            _retriever_returning([0.1, bad, 0.3]).retrieve("q")


@pytest.mark.skipif(
    importlib.util.find_spec("sentence_transformers") is None
    or importlib.util.find_spec("pyright") is None,
    reason="needs sentence-transformers and pyright",
)
def test_sentence_transformers_cross_encoder_satisfies_the_protocol_under_pyright():
    snippet = Path(__file__).with_name("cross_encoder_scorer_snippet.py")
    completed = subprocess.run(
        [sys.executable, "-m", "pyright", "--outputjson", str(snippet)],
        capture_output=True,
        text=True,
        cwd=Path(__file__).resolve().parents[3],
        timeout=600,
    )
    report = json.loads(completed.stdout)
    errors = [
        d["message"]
        for d in report["generalDiagnostics"]
        if d.get("severity") == "error"
    ]
    assert errors == []
    assert report["summary"]["filesAnalyzed"] >= 1


def test_a_2d_score_row_and_a_score_whose_float_raises_are_refused(monkeypatch):
    numpy = pytest.importorskip("numpy")
    monkeypatch.setattr(rr_mod, "Document", _Doc, raising=True)

    class _FloatRefused(float):
        def __float__(self):
            raise RuntimeError("float refused")

    rows = numpy.array([[0.1, 0.2], [0.3, 0.4], [0.5, 0.6]])
    with pytest.raises(ConfigurationError, match="score 0"):
        _retriever_returning(rows).retrieve("q")
    with pytest.raises(ConfigurationError, match="score 2.*float refused"):
        _retriever_returning([0.1, 0.2, _FloatRefused(0.3)]).retrieve("q")


def test_numpy_bool_numpy_str_and_tensor_scores_are_refused_naming_index_and_type(
    monkeypatch,
):
    numpy = pytest.importorskip("numpy")
    monkeypatch.setattr(rr_mod, "Document", _Doc, raising=True)
    bad_scores = [numpy.bool_(True), numpy.str_("0.5")]
    if importlib.util.find_spec("torch") is not None:
        import torch

        bad_scores.append(torch.tensor(0.5))
    for bad in bad_scores:
        with pytest.raises(
            ConfigurationError, match=f"score 2 is {type(bad).__name__}"
        ):
            _retriever_returning([0.1, 0.2, bad]).retrieve("q")


def test_an_endless_score_result_is_refused_after_one_score_past_the_pairs(
    monkeypatch,
):
    monkeypatch.setattr(rr_mod, "Document", _Doc, raising=True)
    produced = []

    def endless():
        for value in itertools.count():
            produced.append(value)
            yield float(value)

    with pytest.raises(ConfigurationError, match="3"):
        _retriever_returning(endless()).retrieve("q")
    assert len(produced) <= 4
