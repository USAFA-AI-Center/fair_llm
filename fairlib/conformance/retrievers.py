# <NOT_REVIEWED>
# fairlib/conformance/retrievers.py
"""The retriever conformance suite, and the small check of a cross-encoder scorer.

make receives the minimal store, already holding the suite's documents, and
returns a retriever that answers from it; a store is what a retriever holds.
A retriever that ranks by its own measure passes nearest_first by being made
with a measure that agrees with the store's. CrossEncoderScorer is the one
contract a third-party class satisfies as written, so what its checks prove is
that class's answer, with no store and no retriever, alone and in a run.
"""

from __future__ import annotations

import math
import numbers
from dataclasses import dataclass
from typing import Any, List, Mapping, Optional, Sequence, Tuple, cast

from fairlib.conformance._report import ConformanceFinding, failed, passed
from fairlib.conformance._runner import (
    Check,
    ConformanceCase,
    Suite,
    Wrong,
    answered,
    body_check,
    failure_text,
    members_cooperate,
    members_give_awaitables,
    touch,
    typed_refusal,
)
from fairlib.conformance._with_partners import gives_back, partners_row
from fairlib.conformance.partners import MinimalEmbedder, MinimalVectorStore
from fairlib.conformance.vector_stores import (
    _NEAREST_FIRST,
    _QUERY,
    _RANKED_TOPICS,
    _ranked_documents,
    _read_hits,
)
from fairlib.core.errors import ConfigurationError
from fairlib.core.interfaces.memory import (
    AbstractRetriever,
    AbstractVectorStore,
    CrossEncoderScorer,
)
from fairlib.core.limits import exact_isinstance, type_name
from fairlib.core.types import Document

_DUTY = "AbstractRetriever.aretrieve"
_DECLARED = "AbstractRetriever.supports_metadata_filter"
_SCORER = "CrossEncoderScorer.predict"


@dataclass(frozen=True, kw_only=True)
class RetrieverCase(ConformanceCase[AbstractRetriever]):
    """A retriever to check.

    make receives the store the retriever answers from, and returns a retriever
    over it.
    """


@dataclass(frozen=True, kw_only=True)
class CrossEncoderScorerCase(ConformanceCase[CrossEncoderScorer]):
    """A scorer to check; make takes no arguments."""


async def _retrieved(
    case: RetrieverCase,
    retriever: AbstractRetriever,
    top_k: int,
    metadata_filter: Optional[Mapping[str, Any]] = None,
) -> Tuple[Optional[List[Document]], str]:
    """The documents retrieved by keyword, or None and why there are none."""
    answer = await answered(
        case,
        lambda: retriever.aretrieve(
            query=_QUERY, top_k=top_k, metadata_filter=metadata_filter
        ),
    )
    return await touch(case, lambda: _read_hits(answer))


async def _texts(
    case: RetrieverCase, retriever: AbstractRetriever, top_k: int
) -> Tuple[Optional[List[str]], str]:
    hits, why = await _retrieved(case, retriever, top_k)
    if hits is None:
        return None, why
    return await touch(case, lambda: [hit.page_content for hit in hits]), ""


async def _members_are_async(case: RetrieverCase, retriever: AbstractRetriever) -> str:
    return await members_give_awaitables(
        case, (("aretrieve", lambda: retriever.aretrieve(_QUERY, top_k=1)),)
    )


async def _called_by_keyword(case: RetrieverCase, retriever: AbstractRetriever) -> str:
    hits, why = await _retrieved(case, retriever, 2)
    if hits is None:
        raise Wrong(why)
    return "aretrieve called by keyword answered Documents"


async def _top_k_is_a_ceiling(case: RetrieverCase, retriever: AbstractRetriever) -> str:
    held = len(_NEAREST_FIRST)
    for top_k, wanted in ((1, 1), (2, 2), (100, held), (0, 0), (-1, 0)):
        texts, why = await _texts(case, retriever, top_k)
        if texts is None:
            raise Wrong(f"top_k={top_k} {why}")
        if len(texts) != wanted:
            raise Wrong(f"top_k={top_k} of {held} documents gave {len(texts)}")
    return f"top_k 1, 2, 100, 0 and -1 of {held} documents gave 1, 2, {held}, 0 and 0"


async def _nearest_first(case: RetrieverCase, retriever: AbstractRetriever) -> str:
    texts, why = await _texts(case, retriever, len(_NEAREST_FIRST))
    if texts is None:
        raise Wrong(why)
    if tuple(texts) != _NEAREST_FIRST:
        raise Wrong(f"answered {texts}; nearest first is {list(_NEAREST_FIRST)}")
    return f"answered {texts}, nearest first"


async def _returns_documents(case: RetrieverCase, retriever: AbstractRetriever) -> str:
    hits, why = await _retrieved(case, retriever, len(_NEAREST_FIRST))
    if hits is None:
        raise Wrong(why)

    def verdict() -> str:
        for hit in hits:
            topic = _RANKED_TOPICS.get(hit.page_content)
            if topic is None or hit.metadata.get("topic") != topic:
                return f"{hit.page_content!a} came back with metadata {hit.metadata!a}"
        return ""

    problem = await touch(case, verdict)
    if problem:
        raise Wrong(problem)
    return "each Document came back with its metadata"


async def _empty_store() -> AbstractVectorStore:
    return MinimalVectorStore(MinimalEmbedder())


async def _no_results_is_an_empty_list(
    case: RetrieverCase, retriever: AbstractRetriever
) -> str:
    store = await _empty_store()
    over_nothing = cast(
        AbstractRetriever, await answered(case, lambda: case.make(store))
    )
    answer = await answered(case, lambda: over_nothing.aretrieve(query=_QUERY, top_k=3))
    if not exact_isinstance(answer, list) or answer:
        shown = await touch(case, lambda: repr(answer))
        raise Wrong(f"an empty store answered {shown}; no result is an empty list")
    return "an empty store answered []"


async def _refused(
    case: RetrieverCase, retriever: AbstractRetriever, metadata_filter: object
) -> Tuple[bool, str]:
    """Whether a filter was refused with a ConfigurationError, and what happened else."""
    given = cast(Mapping[str, Any], metadata_filter)
    try:
        answer = await answered(
            case,
            lambda: retriever.aretrieve(query=_QUERY, top_k=4, metadata_filter=given),
        )
    except Exception as exc:
        if exact_isinstance(exc, ConfigurationError):
            return True, ""
        return False, f"raised {await failure_text(case, exc)}"
    shown = await touch(case, lambda: type_name(answer))
    return False, f"answered with a {shown}"


async def _filter_honored_or_declared_off(
    case: RetrieverCase, retriever: AbstractRetriever
) -> ConformanceFinding:
    check = "filter_honored_or_declared_off"
    declared = await touch(case, lambda: retriever.supports_metadata_filter)
    if not exact_isinstance(declared, bool):
        return failed(
            check, f"supports_metadata_filter is a {type_name(declared)}, not a bool"
        )
    if not declared:
        refused, did = await _refused(case, retriever, {"topic": "letter"})
        if not refused:
            return failed(
                check,
                f"it declares no filter and a filter {did}; it is ConfigurationError",
            )
        return passed(check, "declared off, and a filter is refused")
    try:
        hits, why = await _retrieved(case, retriever, 4, {"topic": "letter"})
    except Exception as exc:
        return failed(
            check, f"a declared filter raised {await failure_text(case, exc)}"
        )
    if hits is None:
        return failed(check, why)
    texts = await touch(case, lambda: [hit.page_content for hit in hits])
    if texts != ["sigma", "alpha"]:
        return failed(check, f"a declared filter answered {texts}")
    refused, did = await _refused(case, retriever, {"topic": None})
    if not refused:
        return failed(check, f"a filter outside the vocabulary {did}")
    return passed(check, "honored, and a filter outside the vocabulary is refused")


class _FailingStore(AbstractVectorStore):
    """A store whose backend is gone: every call raises a typed error."""

    async def aadd_documents(self, documents: List[Document]) -> None:
        raise ConfigurationError("the suite's store is down")

    async def asimilarity_search(
        self,
        query: str,
        k: int = 5,
        *,
        metadata_filter: Optional[Mapping[str, Any]] = None,
    ) -> List[Document]:
        raise ConfigurationError("the suite's store is down")

    async def adelete(self, metadata_filter: Mapping[str, Any]) -> int:
        raise ConfigurationError("the suite's store is down")

    async def aclear(self) -> None:
        raise ConfigurationError("the suite's store is down")


async def _failure_is_typed(
    case: RetrieverCase, retriever: AbstractRetriever
) -> ConformanceFinding:
    check = "failure_is_typed"
    store = _FailingStore()
    over_failing = cast(
        AbstractRetriever, await answered(case, lambda: case.make(store))
    )
    try:
        answer = await answered(
            case, lambda: over_failing.aretrieve(query=_QUERY, top_k=2)
        )
    except Exception as exc:
        return await typed_refusal(case, check, "it", exc)
    shown = await touch(case, lambda: type_name(answer))
    return failed(check, f"a retriever over a failed store answered a {shown}")


async def _cooperates(
    case: RetrieverCase, retriever: AbstractRetriever
) -> ConformanceFinding:
    return await members_cooperate(
        case,
        "cooperates_with_the_loop",
        (("aretrieve", lambda: retriever.aretrieve(query=_QUERY, top_k=2)),),
    )


async def _store_with_documents(case: RetrieverCase) -> Tuple[object, ...]:
    store = MinimalVectorStore(MinimalEmbedder())
    await store.aadd_documents(_ranked_documents())
    return (store,)


async def _runs_with_partners(case: RetrieverCase, retriever: AbstractRetriever) -> str:
    """A run whose one call retrieves the nearest of the suite's documents."""

    async def found(text: str) -> str:
        texts, why = await _texts(case, retriever, 1)
        return texts[0] if texts else why

    return await gives_back(case, found, _NEAREST_FIRST[0])


RETRIEVER_SUITE: Suite[RetrieverCase, AbstractRetriever] = Suite(
    interface="AbstractRetriever",
    checks=(
        body_check("members_are_async", _DUTY, _members_are_async),
        body_check("called_by_keyword", _DUTY, _called_by_keyword),
        body_check("top_k_is_a_ceiling", _DUTY, _top_k_is_a_ceiling),
        body_check("nearest_first", _DUTY, _nearest_first),
        body_check("returns_documents", _DUTY, _returns_documents),
        body_check("no_results_is_an_empty_list", _DUTY, _no_results_is_an_empty_list),
        Check(
            name="filter_honored_or_declared_off",
            duty=_DECLARED,
            run=_filter_honored_or_declared_off,
        ),
        Check(name="failure_is_typed", duty=_DUTY, run=_failure_is_typed),
        Check(name="cooperates_with_the_loop", duty=_DUTY, run=_cooperates),
        partners_row(_DUTY, _runs_with_partners),
    ),
    subject_type=AbstractRetriever,
    make_arguments=_store_with_documents,
)

_PAIRS: List[Tuple[str, str]] = [
    ("what does the suite ask", "a short passage"),
    ("what does the suite ask", "a passage a good deal longer than the first one"),
    ("another question altogether", "the third passage of the suite"),
]
_SAME_SCORE_TOLERANCE = 1e-3


def _bad_score(scores: Sequence[object]) -> str:
    """What breaks the one-finite-number-per-pair rule; empty when nothing does."""
    if len(scores) != len(_PAIRS):
        return f"{len(_PAIRS)} pairs gave {len(scores)} scores"
    for index, score in enumerate(scores):
        if exact_isinstance(score, bool) or not exact_isinstance(score, numbers.Real):
            return f"score {index} is a {type_name(score)}, not a real number"
        if not math.isfinite(float(cast(float, score))):
            return f"score {index} is {score!r}, not finite"
    return ""


async def _one_finite_number_per_pair_in_order(
    case: CrossEncoderScorerCase, scorer: CrossEncoderScorer
) -> ConformanceFinding:
    check = "one_finite_number_per_pair_in_order"
    batch: List[object] = []
    alone: List[object] = []
    try:
        batch = await touch(case, lambda: list(scorer.predict(list(_PAIRS))))
        for pair in _PAIRS:
            alone.extend(
                await touch(case, lambda given=pair: list(scorer.predict([given])))
            )
    except Exception as exc:
        return failed(check, f"predict raised {await failure_text(case, exc)}")
    for scores in (batch, alone):
        problem = await touch(case, lambda given=scores: _bad_score(given))
        if problem:
            return failed(check, problem)
    together = [float(cast(float, score)) for score in batch]
    apart = [float(cast(float, score)) for score in alone]
    if any(abs(a - b) > _SAME_SCORE_TOLERANCE for a, b in zip(together, apart)):
        return failed(check, "a pair's place in a batch does not hold its own score")
    return passed(
        check, f"{len(_PAIRS)} pairs gave one finite score each, alone and in a batch"
    )


async def _scores_in_a_run(
    case: CrossEncoderScorerCase, scorer: CrossEncoderScorer
) -> str:
    """A run whose one call scores the suite's pairs, giving its text back when each score holds."""

    async def scored(text: str) -> str:
        scores = await touch(case, lambda: list(scorer.predict(list(_PAIRS))))
        return await touch(case, lambda: _bad_score(scores) or text)

    return await gives_back(case, scored)


SCORER_SUITE: Suite[CrossEncoderScorerCase, CrossEncoderScorer] = Suite(
    interface="CrossEncoderScorer",
    checks=(
        Check(
            name="one_finite_number_per_pair_in_order",
            duty=_SCORER,
            run=_one_finite_number_per_pair_in_order,
        ),
        partners_row(_SCORER, _scores_in_a_run),
    ),
)


__all__ = ["CrossEncoderScorerCase", "RetrieverCase"]
