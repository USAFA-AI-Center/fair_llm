# tests/conformance/test_embedder_conformance.py
"""The embedder conformance suite, its minimal partner, and what makes each row fail."""

import asyncio
import inspect
import time

import pytest

import fairlib
from fairlib import AbstractEmbedder, EmbedderCase, check_conformance
from fairlib.conformance import CheckStatus
from fairlib.conformance.embedders import SUITE
from fairlib.conformance.partners import MinimalEmbedder
from fairlib.core.errors import AdapterError, ConfigurationError


def _check(case: EmbedderCase):
    return asyncio.run(check_conformance(case))


def _status(report, check: str) -> CheckStatus:
    (finding,) = [f for f in report.findings if f.check == check]
    return finding.status


class _Down(MinimalEmbedder):
    """An embedder whose model is gone: every call raises a typed error."""

    async def aembed_documents(self, texts):
        raise ConfigurationError("the embedding model is gone")

    async def aembed_query(self, text):
        raise ConfigurationError("the embedding model is gone")


class _RawDown(MinimalEmbedder):
    async def aembed_documents(self, texts):
        raise ValueError("raw")

    async def aembed_query(self, text):
        raise ValueError("raw")


def test_the_minimal_embedder_passes_its_suite_and_never_fails() -> None:
    """It has no way to fail, so the failure row reads not observed, honestly."""
    report = _check(EmbedderCase(make=MinimalEmbedder))
    assert report.interface == "AbstractEmbedder"
    assert report.subject == "MinimalEmbedder"
    assert not report.failures, report.render()
    assert [f.check for f in report.not_observed] == ["failure_is_typed"]


def test_the_case_with_a_failing_embedder_observes_the_failure() -> None:
    report = _check(EmbedderCase(make=MinimalEmbedder, failing_make=_Down))
    assert report.ok, report.render()


def test_a_raw_failure_fails_the_row() -> None:
    report = _check(EmbedderCase(make=MinimalEmbedder, failing_make=_RawDown))
    assert _status(report, "failure_is_typed") is CheckStatus.FAILED
    assert "ValueError" in report.render()


class _OneShort(MinimalEmbedder):
    async def aembed_documents(self, texts):
        return (await super().aembed_documents(texts))[1:]


class _Reversed(MinimalEmbedder):
    async def aembed_documents(self, texts):
        return list(reversed(await super().aembed_documents(texts)))


class _QueryElsewhere(MinimalEmbedder):
    async def aembed_documents(self, texts):
        return [vector[:3] for vector in await super().aembed_documents(texts)]


class _VaryingLength(MinimalEmbedder):
    async def aembed_documents(self, texts):
        vectors = await super().aembed_documents(texts)
        return [vector[: 2 + i] for i, vector in enumerate(vectors)]


class _NotFinite(MinimalEmbedder):
    async def aembed_query(self, text):
        return [float("nan"), 1.0, 1.0, 1.0]


class _NotFloats(MinimalEmbedder):
    async def aembed_documents(self, texts):  # pyright: ignore[reportIncompatibleMethodOverride]
        return [[1, 2, 3, 4] for _ in texts]


class _EmptyBatchRaises(MinimalEmbedder):
    async def aembed_documents(self, texts):
        if not texts:
            raise ValueError("no texts")
        return await super().aembed_documents(texts)


class _RefusesUnicode(MinimalEmbedder):
    async def aembed_documents(self, texts):
        if any(not text.isascii() for text in texts):
            raise ConfigurationError("ascii only")
        return await super().aembed_documents(texts)


class _RefusesLongText(MinimalEmbedder):
    """An honest embedder with an input limit, refusing past it with a typed error."""

    async def aembed_documents(self, texts):
        if any(len(text) > 1000 for text in texts):
            raise AdapterError("past the model's input limit", provider="planted")
        return await super().aembed_documents(texts)

    async def aembed_query(self, text):
        if len(text) > 1000:
            raise AdapterError("past the model's input limit", provider="planted")
        return await super().aembed_query(text)


class _RawOnLongQuery(MinimalEmbedder):
    async def aembed_query(self, text):
        if len(text) > 1000:
            raise ValueError("too long")
        return await super().aembed_query(text)


class _RawOnLongBatch(MinimalEmbedder):
    async def aembed_documents(self, texts):
        if any(len(text) > 1000 for text in texts):
            raise ValueError("too long")
        return await super().aembed_documents(texts)


class _LongBatchComesShort(MinimalEmbedder):
    """Drops the long text from a batch, so the vectors no longer pair with the texts."""

    async def aembed_documents(self, texts):
        kept = [text for text in texts if len(text) <= 1000]
        return await super().aembed_documents(kept)


class _LongBatchIsNotAList(MinimalEmbedder):
    async def aembed_documents(self, texts):  # pyright: ignore[reportIncompatibleMethodOverride]
        if any(len(text) > 1000 for text in texts):
            return "too long"
        return await super().aembed_documents(texts)


class _UnicodeBatchComesShort(MinimalEmbedder):
    async def aembed_documents(self, texts):
        kept = [text for text in texts if text.isascii()]
        return await super().aembed_documents(kept)


class _LongQueryCutShort(MinimalEmbedder):
    async def aembed_query(self, text):
        vector = await super().aembed_query(text)
        return vector[:2] if len(text) > 1000 else vector


class _Blocks(MinimalEmbedder):
    """Holds the loop on its first query, past the budget the suite allows."""

    blocked = False

    async def aembed_query(self, text):
        if not self.blocked:
            self.blocked = True
            time.sleep(0.25)
        return await super().aembed_query(text)


class _SyncMember(AbstractEmbedder):
    async def aembed_documents(self, texts):
        return [[1.0, 0.0] for _ in texts]

    def aembed_query(self, text):  # pyright: ignore[reportIncompatibleMethodOverride]
        return [1.0, 0.0]


@pytest.mark.parametrize(
    ("planted", "row"),
    [
        (_OneShort, "one_vector_per_text"),
        (_Reversed, "order_kept"),
        (_QueryElsewhere, "query_shares_the_space"),
        (_VaryingLength, "one_dimension"),
        (_NotFinite, "finite_floats"),
        (_NotFloats, "finite_floats"),
        (_EmptyBatchRaises, "empty_batch_is_empty"),
        (_RefusesUnicode, "unicode_answered_long_text_answered_or_refused"),
        (_RawOnLongQuery, "unicode_answered_long_text_answered_or_refused"),
        (_RawOnLongBatch, "unicode_answered_long_text_answered_or_refused"),
        (_LongBatchComesShort, "unicode_answered_long_text_answered_or_refused"),
        (_LongBatchIsNotAList, "unicode_answered_long_text_answered_or_refused"),
        (_UnicodeBatchComesShort, "unicode_answered_long_text_answered_or_refused"),
        (_LongQueryCutShort, "unicode_answered_long_text_answered_or_refused"),
        (_Blocks, "cooperates_with_the_loop"),
        (_SyncMember, "members_are_async"),
    ],
)
def test_each_planted_breach_fails_its_row(planted, row) -> None:
    report = _check(EmbedderCase(make=planted, name="lax"))
    assert _status(report, row) is CheckStatus.FAILED, report.render()


def test_a_typed_refusal_of_the_long_text_passes_its_row() -> None:
    report = _check(EmbedderCase(make=_RefusesLongText))
    assert (
        _status(report, "unicode_answered_long_text_answered_or_refused")
        is CheckStatus.PASSED
    )


class _SameVector(MinimalEmbedder):
    async def aembed_documents(self, texts):
        return [[1.0, 0.0] for _ in texts]

    async def aembed_query(self, text):
        return [1.0, 0.0]


def test_order_cannot_be_seen_when_every_text_gets_one_vector() -> None:
    report = _check(EmbedderCase(make=_SameVector))
    assert _status(report, "order_kept") is CheckStatus.NOT_OBSERVED


def test_every_row_is_in_the_table() -> None:
    assert {check.name for check in SUITE.checks} == {
        "members_are_async",
        "one_vector_per_text",
        "order_kept",
        "query_shares_the_space",
        "one_dimension",
        "finite_floats",
        "empty_batch_is_empty",
        "unicode_answered_long_text_answered_or_refused",
        "cooperates_with_the_loop",
        "failure_is_typed",
        "runs_with_partners",
    }


def test_the_contract_is_async_only() -> None:
    assert AbstractEmbedder.__abstractmethods__ == {"aembed_documents", "aembed_query"}
    assert inspect.iscoroutinefunction(AbstractEmbedder.aembed_documents)
    assert inspect.iscoroutinefunction(AbstractEmbedder.aembed_query)
    assert not hasattr(AbstractEmbedder, "embed_documents")
    assert not hasattr(AbstractEmbedder, "embed_query")


def test_the_root_exports_the_case() -> None:
    assert fairlib.EmbedderCase is EmbedderCase
