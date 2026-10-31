# <NOT_REVIEWED>
"""The embedder conformance suite.

Each check gets a fresh embedder and holds it to what AbstractEmbedder states.
An embedder has no partner to fail through, so whether its failure is typed is
seen only when the case gives a failing one; without it that row reads not
observed.
"""

from __future__ import annotations

import inspect
import math
from dataclasses import dataclass
from typing import Awaitable, Callable, List, Optional, Sequence, Tuple, TypeVar, cast

from fairlib.conformance._bounded import largest_loop_gap, loop_cooperation
from fairlib.conformance._report import CheckStatus, ConformanceFinding
from fairlib.conformance._runner import (
    Check,
    ConformanceCase,
    Suite,
    answered,
    blew_the_bound,
    bound,
    failure_text,
    start,
    touch,
)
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


def _passed(check: str, detail: str = "") -> ConformanceFinding:
    return ConformanceFinding(check, CheckStatus.PASSED, detail)


def _failed(check: str, detail: str) -> ConformanceFinding:
    return ConformanceFinding(check, CheckStatus.FAILED, detail)


def _not_observed(check: str, detail: str) -> ConformanceFinding:
    return ConformanceFinding(check, CheckStatus.NOT_OBSERVED, detail)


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


def _check(
    name: str,
    duty: str,
    body: Callable[[EmbedderCase, AbstractEmbedder], Awaitable[str]],
) -> Check[EmbedderCase, AbstractEmbedder]:
    """A check whose body returns what is wrong; what the embedder raises is wrong too."""

    async def run(case: EmbedderCase, embedder: AbstractEmbedder) -> ConformanceFinding:
        try:
            problem = await body(case, embedder)
        except Exception as exc:
            return _failed(name, f"the call raised {await failure_text(case, exc)}")
        return _failed(name, problem) if problem else _passed(name)

    return Check(name=name, duty=duty, run=run)


async def _members_are_async(case: EmbedderCase, embedder: AbstractEmbedder) -> str:
    for member, begin in (
        ("aembed_documents", lambda: embedder.aembed_documents([_TEXTS[0]])),
        ("aembed_query", lambda: embedder.aembed_query(_TEXTS[0])),
    ):
        started = await start(case, begin)
        if not await touch(case, lambda: inspect.isawaitable(started)):
            return f"calling {member} did not give an awaitable"
        await bound(case, cast(Awaitable[object], started))
    return ""


async def _one_vector_per_text(case: EmbedderCase, embedder: AbstractEmbedder) -> str:
    vectors = await _documents(case, embedder, _TEXTS)
    if len(vectors) != len(_TEXTS):
        return f"{len(_TEXTS)} texts gave {len(vectors)} vectors"
    return ""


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
        return _failed(check, f"the call raised {await failure_text(case, exc)}")
    if len(batch) != len(_TEXTS):
        return _failed(check, "a batch did not give one vector per text")
    if all(_close(alone[0], vector) for vector in alone):
        return _not_observed(
            check, "every text got one vector, so their order cannot be seen"
        )
    if not all(_close(a, b) for a, b in zip(batch, alone)):
        return _failed(check, "a text's place in a batch does not hold its own vector")
    return _passed(check)


async def _query_shares_the_space(
    case: EmbedderCase, embedder: AbstractEmbedder
) -> str:
    (document,) = await _documents(case, embedder, _TEXTS[:1])
    query = await _query(case, embedder, _TEXTS[0])
    if len(query) != len(document):
        return (
            f"a query has {len(query)} dimensions and a document {len(document)}, "
            "so no store can compare them"
        )
    return ""


async def _one_dimension(case: EmbedderCase, embedder: AbstractEmbedder) -> str:
    vectors = await _documents(case, embedder, _TEXTS)
    lengths = {len(vector) for vector in vectors}
    if len(lengths) != 1 or 0 in lengths:
        return f"the vectors of one batch have lengths {sorted(lengths)}"
    return ""


def _not_finite_floats(vector: Sequence[object]) -> str:
    for index, value in enumerate(vector):
        if not exact_isinstance(value, float):
            return f"member {index} is a {type_name(value)}, not a float"
        if not math.isfinite(cast(float, value)):
            return f"member {index} is {value!r}, not finite"
    return ""


async def _finite_floats(case: EmbedderCase, embedder: AbstractEmbedder) -> str:
    vectors = await _documents(case, embedder, _TEXTS)
    vectors.append(await _query(case, embedder, _TEXTS[0]))
    for vector in vectors:
        problem = await touch(case, lambda given=vector: _not_finite_floats(given))
        if problem:
            return problem
    return ""


async def _empty_batch_is_empty(case: EmbedderCase, embedder: AbstractEmbedder) -> str:
    vectors = await _documents(case, embedder, ())
    return f"no texts gave {len(vectors)} vectors" if vectors else ""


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
        return f"two texts, one of them unicode, gave {len(answers)} vectors"
    answers.append(await _query(case, embedder, _UNICODE))
    batch = await _unless_refused(
        lambda: _documents(case, embedder, (_TEXTS[0], _LONG))
    )
    if batch is not None:
        if len(batch) != 2:
            return f"two texts, one of them long, gave {len(batch)} vectors"
        answers.extend(batch)
    query = await _unless_refused(lambda: _query(case, embedder, _LONG))
    if query is not None:
        answers.append(query)
    if any(len(vector) != wanted for vector in answers):
        return f"a vector did not hold the {wanted} dimensions of the others"
    return ""


async def _cooperates(
    case: EmbedderCase, embedder: AbstractEmbedder
) -> ConformanceFinding:
    check = "cooperates_with_the_loop"
    verdict = _not_observed(check, "no member gave an awaitable")
    for member, begin in (
        ("aembed_documents", lambda: embedder.aembed_documents(list(_TEXTS))),
        ("aembed_query", lambda: embedder.aembed_query(_TEXTS[0])),
    ):
        started = await start(case, begin)
        if not await touch(case, lambda: inspect.isawaitable(started)):
            continue
        try:
            gap = await largest_loop_gap(bound(case, cast(Awaitable[object], started)))
        except Exception as exc:
            return _failed(check, f"{member} raised {await failure_text(case, exc)}")
        verdict = loop_cooperation(check, member, gap)
        if verdict.status is CheckStatus.FAILED:
            return verdict
    return verdict


async def _failure_is_typed(
    case: EmbedderCase, embedder: AbstractEmbedder
) -> ConformanceFinding:
    check = "failure_is_typed"
    failing_make = case.failing_make
    if failing_make is None:
        return _not_observed(check, "the case gives no failing_make")
    failing = cast(AbstractEmbedder, await answered(case, failing_make))
    for member, begin in (
        ("aembed_documents", lambda: failing.aembed_documents([_TEXTS[0]])),
        ("aembed_query", lambda: failing.aembed_query(_TEXTS[0])),
    ):
        try:
            await answered(case, begin)
        except Exception as exc:
            shown = await failure_text(case, exc)
            if blew_the_bound(exc):
                return _failed(check, f"{member} gave {shown}, which refuses nothing")
            if not exact_isinstance(exc, FairlibError):
                return _failed(check, f"{member} raised {shown}, not a FairlibError")
            continue
        return _failed(check, f"{member} of the failing embedder answered")
    return _passed(check)


SUITE: Suite[EmbedderCase, AbstractEmbedder] = Suite(
    interface="AbstractEmbedder",
    checks=(
        _check("members_are_async", _DUTY_DOCUMENTS, _members_are_async),
        _check("one_vector_per_text", _DUTY_DOCUMENTS, _one_vector_per_text),
        Check(name="order_kept", duty=_DUTY_DOCUMENTS, run=_order_kept),
        _check("query_shares_the_space", _DUTY_QUERY, _query_shares_the_space),
        _check("one_dimension", _DUTY_DOCUMENTS, _one_dimension),
        _check("finite_floats", _DUTY_DOCUMENTS, _finite_floats),
        _check("empty_batch_is_empty", _DUTY_DOCUMENTS, _empty_batch_is_empty),
        _check(
            "unicode_answered_long_text_answered_or_refused",
            _DUTY_DOCUMENTS,
            _unicode_and_long_text,
        ),
        Check(name="cooperates_with_the_loop", duty=_DUTY_DOCUMENTS, run=_cooperates),
        Check(name="failure_is_typed", duty=_DUTY_DOCUMENTS, run=_failure_is_typed),
    ),
    subject_type=AbstractEmbedder,
)


__all__ = ["EmbedderCase"]
