# <NOT_REVIEWED>
# fairlib/conformance/embedders.py
"""The embedder conformance suite.

Each check gets a fresh embedder and holds it to what AbstractEmbedder states.
An embedder has no partner to fail through, so whether its failure is typed is
seen only when the case gives a failing one; without it that row reads not
observed.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Awaitable, Callable, List, Optional, Sequence, Tuple, TypeVar, cast

from fairlib.conformance._report import (
    CheckStatus,
    ConformanceFinding,
    failed,
    not_observed,
    passed,
)
from fairlib.conformance._runner import (
    Check,
    ConformanceCase,
    Suite,
    Wrong,
    answered,
    blew_the_bound,
    body_check,
    failure_text,
    members_cooperate,
    members_give_awaitables,
    touch,
    typed_refusal,
)
from fairlib.conformance._with_partners import kept_and_found, partners_row
from fairlib.conformance.partners import MinimalVectorStore
from fairlib.core.errors import FairlibError
from fairlib.core.interfaces.embedder import AbstractEmbedder
from fairlib.core.limits import exact_isinstance, type_name

_DUTY_DOCUMENTS = "AbstractEmbedder.aembed_documents"
_DUTY_QUERY = "AbstractEmbedder.aembed_query"

_Answer = TypeVar("_Answer")

_TEXTS: Tuple[str, ...] = (
    "the first of the suite's texts",
    "a second text, longer and about something else entirely",
    "3",
)
# A unicode text holds what a real document holds, and a long one what a real
# chunk can reach; neither holds a lone surrogate, which no encoder can read.
_UNICODE = "caf\u00e9 \u4e2d\u6587 \U0001f600 \u0627\u0644\u0639"
_LONG = "a long passage of text " * 2000
# Two runs of one model on one text differ by rounding, more so in a batch.
_SAME_VECTOR_TOLERANCE = 1e-3


class _NotAVector(FairlibError):
    """What an embedder answered is not the contract's shape."""


@dataclass(frozen=True, kw_only=True)
class EmbedderCase(ConformanceCase[AbstractEmbedder]):
    """An embedder to check.

    make takes no arguments. failing_make, when given, returns an embedder
    whose calls fail, such as one pointed at a port nothing listens on; with
    None, whether a failure is typed is not observed.
    """

    failing_make: Optional[Callable[[], AbstractEmbedder]] = None


async def _documents(
    case: EmbedderCase, embedder: AbstractEmbedder, texts: Sequence[str]
) -> List[List[float]]:
    answer = await answered(case, lambda: embedder.aembed_documents(list(texts)))
    return await touch(case, lambda: _as_vectors(answer))


async def _query(
    case: EmbedderCase, embedder: AbstractEmbedder, text: str
) -> List[float]:
    answer = await answered(case, lambda: embedder.aembed_query(text))
    return await touch(case, lambda: _as_vector(answer))


def _as_vector(answer: object) -> List[float]:
    if not exact_isinstance(answer, list):
        raise _NotAVector(f"a vector is a list, not a {type_name(answer)}")
    return cast(List[float], answer)


def _as_vectors(answer: object) -> List[List[float]]:
    if not exact_isinstance(answer, list):
        raise _NotAVector(f"a batch is a list of vectors, not a {type_name(answer)}")
    return [_as_vector(vector) for vector in cast(List[object], answer)]


async def _members_are_async(case: EmbedderCase, embedder: AbstractEmbedder) -> str:
    return await members_give_awaitables(
        case,
        (
            ("aembed_documents", lambda: embedder.aembed_documents([_TEXTS[0]])),
            ("aembed_query", lambda: embedder.aembed_query(_TEXTS[0])),
        ),
    )


async def _one_vector_per_text(case: EmbedderCase, embedder: AbstractEmbedder) -> str:
    vectors = await _documents(case, embedder, _TEXTS)
    if len(vectors) != len(_TEXTS):
        raise Wrong(f"{len(_TEXTS)} texts gave {len(vectors)} vectors")
    return f"{len(_TEXTS)} texts gave {len(vectors)} vectors"


def _close(first: Sequence[float], second: Sequence[float]) -> bool:
    return len(first) == len(second) and all(
        abs(a - b) <= _SAME_VECTOR_TOLERANCE for a, b in zip(first, second)
    )


async def _order_kept(
    case: EmbedderCase, embedder: AbstractEmbedder
) -> ConformanceFinding:
    check = "order_kept"
    try:
        batch = await _documents(case, embedder, _TEXTS)
        alone = [(await _documents(case, embedder, (text,)))[0] for text in _TEXTS]
    except Exception as exc:
        return failed(check, f"the call raised {await failure_text(case, exc)}")
    if len(batch) != len(_TEXTS):
        return failed(check, "a batch did not give one vector per text")
    if all(_close(alone[0], vector) for vector in alone):
        return not_observed(
            check, "every text got one vector, so their order cannot be seen"
        )
    if not all(_close(a, b) for a, b in zip(batch, alone)):
        return failed(check, "a text's place in a batch does not hold its own vector")
    return passed(
        check, f"each of {len(_TEXTS)} places in a batch holds its text's vector"
    )


async def _query_shares_the_space(
    case: EmbedderCase, embedder: AbstractEmbedder
) -> str:
    (document,) = await _documents(case, embedder, _TEXTS[:1])
    query = await _query(case, embedder, _TEXTS[0])
    if len(query) != len(document):
        raise Wrong(
            f"a query has {len(query)} dimensions and a document {len(document)}, "
            "so no store can compare them"
        )
    return f"a query and a document each have {len(query)} dimensions"


async def _one_dimension(case: EmbedderCase, embedder: AbstractEmbedder) -> str:
    vectors = await _documents(case, embedder, _TEXTS)
    lengths = {len(vector) for vector in vectors}
    if len(lengths) != 1 or 0 in lengths:
        raise Wrong(f"the vectors of one batch have lengths {sorted(lengths)}")
    return f"every vector of one batch has {lengths.pop()} dimensions"


def _finite_floats_in(vector: Sequence[object]) -> None:
    for index, value in enumerate(vector):
        if not exact_isinstance(value, float):
            raise Wrong(f"member {index} is a {type_name(value)}, not a float")
        if not math.isfinite(cast(float, value)):
            raise Wrong(f"member {index} is {value!r}, not finite")


async def _finite_floats(case: EmbedderCase, embedder: AbstractEmbedder) -> str:
    vectors = await _documents(case, embedder, _TEXTS)
    vectors.append(await _query(case, embedder, _TEXTS[0]))
    for vector in vectors:
        await touch(case, lambda given=vector: _finite_floats_in(given))
    return f"every member of {len(vectors)} vectors is a finite float"


async def _empty_batch_is_empty(case: EmbedderCase, embedder: AbstractEmbedder) -> str:
    vectors = await _documents(case, embedder, ())
    if vectors:
        raise Wrong(f"no texts gave {len(vectors)} vectors")
    return "no texts gave no vectors"


async def _unless_refused(
    read: Callable[[], Awaitable[_Answer]],
) -> Optional[_Answer]:
    """What a call on the long text answered, or None when it refused it, typed."""
    try:
        return await read()
    except _NotAVector:
        raise
    except Exception as exc:
        if blew_the_bound(exc) or not exact_isinstance(exc, FairlibError):
            raise
        return None


async def _unicode_and_long_text(case: EmbedderCase, embedder: AbstractEmbedder) -> str:
    wanted = len((await _documents(case, embedder, _TEXTS[:1]))[0])
    answers = await _documents(case, embedder, (_UNICODE, _TEXTS[0]))
    if len(answers) != 2:
        raise Wrong(f"two texts, one of them unicode, gave {len(answers)} vectors")
    answers.append(await _query(case, embedder, _UNICODE))
    batch = await _unless_refused(
        lambda: _documents(case, embedder, (_TEXTS[0], _LONG))
    )
    if batch is not None:
        if len(batch) != 2:
            raise Wrong(f"two texts, one of them long, gave {len(batch)} vectors")
        answers.extend(batch)
    query = await _unless_refused(lambda: _query(case, embedder, _LONG))
    if query is not None:
        answers.append(query)
    if any(len(vector) != wanted for vector in answers):
        raise Wrong(f"a vector did not hold the {wanted} dimensions of the others")
    return f"{len(answers)} answers each hold {wanted} dimensions"


async def _cooperates(
    case: EmbedderCase, embedder: AbstractEmbedder
) -> ConformanceFinding:
    return await members_cooperate(
        case,
        "cooperates_with_the_loop",
        (
            ("aembed_documents", lambda: embedder.aembed_documents(list(_TEXTS))),
            ("aembed_query", lambda: embedder.aembed_query(_TEXTS[0])),
        ),
    )


async def _failure_is_typed(
    case: EmbedderCase, embedder: AbstractEmbedder
) -> ConformanceFinding:
    check = "failure_is_typed"
    failing_make = case.failing_make
    if failing_make is None:
        return not_observed(check, "the case gives no failing_make")
    failing = cast(AbstractEmbedder, await answered(case, failing_make))
    for member, begin in (
        ("aembed_documents", lambda: failing.aembed_documents([_TEXTS[0]])),
        ("aembed_query", lambda: failing.aembed_query(_TEXTS[0])),
    ):
        try:
            await answered(case, begin)
        except Exception as exc:
            refusal = await typed_refusal(case, check, member, exc)
            if refusal.status is CheckStatus.FAILED:
                return refusal
            continue
        return failed(check, f"{member} of the failing embedder answered")
    return passed(
        check,
        "aembed_documents and aembed_query of the failing embedder raised FairlibErrors",
    )


SUITE: Suite[EmbedderCase, AbstractEmbedder] = Suite(
    interface="AbstractEmbedder",
    checks=(
        body_check("members_are_async", _DUTY_DOCUMENTS, _members_are_async),
        body_check("one_vector_per_text", _DUTY_DOCUMENTS, _one_vector_per_text),
        Check(name="order_kept", duty=_DUTY_DOCUMENTS, run=_order_kept),
        body_check("query_shares_the_space", _DUTY_QUERY, _query_shares_the_space),
        body_check("one_dimension", _DUTY_DOCUMENTS, _one_dimension),
        body_check("finite_floats", _DUTY_DOCUMENTS, _finite_floats),
        body_check("empty_batch_is_empty", _DUTY_DOCUMENTS, _empty_batch_is_empty),
        body_check(
            "unicode_answered_long_text_answered_or_refused",
            _DUTY_DOCUMENTS,
            _unicode_and_long_text,
        ),
        Check(name="cooperates_with_the_loop", duty=_DUTY_DOCUMENTS, run=_cooperates),
        Check(name="failure_is_typed", duty=_DUTY_DOCUMENTS, run=_failure_is_typed),
        partners_row(
            _DUTY_DOCUMENTS,
            lambda case, embedder: kept_and_found(case, MinimalVectorStore(embedder)),
        ),
    ),
    subject_type=AbstractEmbedder,
)


__all__ = ["EmbedderCase"]
