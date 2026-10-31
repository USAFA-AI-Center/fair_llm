# <NOT_REVIEWED>
"""The vector-store conformance suite.

Every check is written against the metadata_filter vocabulary that
AbstractVectorStore states in fairlib.core.interfaces.memory, never against
a particular store. Each check gets a fresh store built with the minimal
embedder, adds a fixed set of documents to it, and runs searches whose answer
the vocabulary fixes: the names of the documents that match, or a
ConfigurationError for a filter outside the vocabulary.

Each search asks for every stored document (k is the number of documents),
so a store that ranks by similarity still returns every match.
"""

from __future__ import annotations

import datetime
import enum
from dataclasses import dataclass
from typing import Any, Dict, FrozenSet, Optional, Tuple

from fairlib.conformance._bounded import close_stray
from fairlib.conformance._report import CheckStatus, ConformanceFinding
from fairlib.conformance._runner import Check, ConformanceCase, Suite, touch
from fairlib.conformance.partners import MinimalEmbedder
from fairlib.core.errors import ConfigurationError
from fairlib.core.interfaces.memory import AbstractVectorStore
from fairlib.core.limits import (
    exact_isinstance,
    exception_text,
    exception_type_name,
    type_name,
)
from fairlib.core.types import Document


@dataclass(frozen=True, kw_only=True)
class VectorStoreCase(ConformanceCase[AbstractVectorStore]):
    """A store to check.

    make receives the embedder the suite's documents and queries are embedded
    with, and returns a store that holds nothing yet.
    """


class _Effect(enum.Enum):
    READ_ONLY = "read_only"


class _Level(enum.IntEnum):
    TWO = 2


# The documents every check searches, by name.
_DOCUMENTS: Tuple[Tuple[str, Dict[str, Any]], ...] = (
    ("true", {"k": True, "topic": "math", "level": 1}),
    ("int-1", {"k": 1, "topic": "math", "level": 2}),
    ("float-1", {"k": 1.0, "topic": "poetry", "level": 1}),
    ("half", {"k": 1.5, "topic": "poetry", "level": 2}),
    ("str-1", {"k": "1", "topic": "history", "level": 1}),
    ("int-2", {"k": 2, "topic": "history", "level": 2}),
    ("float-2p53", {"k": 2.0**53, "topic": "math", "level": 3}),
    ("int-2p53", {"k": 2**53, "topic": "poetry", "level": 3}),
    ("int-2p53-plus-1", {"k": 2**53 + 1, "topic": "history", "level": 3}),
    ("int-min", {"k": -(2**63), "topic": "math", "level": 4}),
    ("effect", {"k": "read_only", "topic": "tools", "level": 4}),
)

# A search and its answer: the names that match, or None for a refusal.
_Answer = Optional[FrozenSet[str]]
_Search = Tuple[Dict[Any, Any], _Answer]


def _names(*names: str) -> FrozenSet[str]:
    return frozenset(names)


def _never(value: Any) -> bool:
    return True


_SEARCHES: Tuple[Tuple[str, Tuple[_Search, ...]], ...] = (
    (
        "equality",
        (
            ({"topic": "poetry"}, _names("float-1", "half", "int-2p53")),
            ({"topic": "chemistry"}, _names()),
        ),
    ),
    (
        "membership",
        (
            (
                {"topic": ["math", "tools"]},
                _names("true", "int-1", "float-2p53", "int-min", "effect"),
            ),
            ({"topic": ("tools",)}, _names("effect")),
        ),
    ),
    (
        "set_membership",
        (
            ({"topic": {"history"}}, _names("str-1", "int-2", "int-2p53-plus-1")),
            ({"topic": frozenset({"tools"})}, _names("effect")),
        ),
    ),
    (
        "empty_membership",
        (
            ({"topic": []}, _names()),
            ({"topic": "math", "level": ()}, _names()),
        ),
    ),
    (
        "several_keys",
        (
            ({"topic": "math", "level": 1}, _names("true")),
            (
                {"topic": ["math", "poetry"], "level": [1, 3]},
                _names("true", "float-1", "float-2p53", "int-2p53"),
            ),
        ),
    ),
    (
        "bool_matches_only_a_bool",
        (
            ({"k": True}, _names("true")),
            ({"k": [True]}, _names("true")),
            ({"k": False}, _names()),
        ),
    ),
    (
        "int_and_float_compare_by_value",
        (
            ({"k": 1}, _names("int-1", "float-1")),
            ({"k": 1.0}, _names("int-1", "float-1")),
            ({"k": 2.0}, _names("int-2")),
        ),
    ),
    (
        "a_fraction_never_matches_an_int",
        (
            ({"k": 1.5}, _names("half")),
            ({"k": [1.5, 2]}, _names("half", "int-2")),
            ({"k": 2.5}, _names()),
        ),
    ),
    (
        "enum_member_as_its_value",
        (
            ({"k": _Effect.READ_ONLY}, _names("effect")),
            ({"k": [_Effect.READ_ONLY]}, _names("effect")),
            ({"k": _Level.TWO}, _names("int-2")),
        ),
    ),
    (
        "mixed_int_and_float_membership",
        (({"k": [1, 1.5]}, _names("int-1", "float-1", "half")),),
    ),
    (
        "mixed_int_and_str_membership",
        (({"k": [1, "1"]}, _names("int-1", "float-1", "str-1")),),
    ),
    (
        "mixed_int_and_bool_membership",
        (({"k": [1, True]}, _names("int-1", "float-1", "true")),),
    ),
    (
        "a_float_beside_its_truncation",
        (({"k": [1.0, 1.5]}, _names("int-1", "float-1", "half")),),
    ),
    ("a_float_beside_a_bool", (({"k": [1.5, True]}, _names("half", "true")),)),
    (
        "an_int_past_float_precision",
        (
            ({"k": 2**53 + 1}, _names("int-2p53-plus-1")),
            ({"k": 2**53}, _names("float-2p53", "int-2p53")),
        ),
    ),
    (
        "ints_past_float_precision_as_membership",
        (
            (
                {"k": [2**53, 2**53 + 1]},
                _names("float-2p53", "int-2p53", "int-2p53-plus-1"),
            ),
        ),
    ),
    ("a_list_with_a_bool_and_a_number", (({"k": [True, 2]}, _names("true", "int-2")),)),
    (
        "the_bottom_of_the_number_range",
        (
            ({"k": -(2**63)}, _names("int-min")),
            ({"k": float(-(2**63))}, _names("int-min")),
        ),
    ),
    ("refuses_callable", (({"topic": _never}, None),)),
    ("refuses_none", (({"topic": None}, None), ({"k": [1, None]}, None))),
    (
        "refuses_operator_key",
        (({"$or": [{"topic": "math"}]}, None), ({"$topic": "math"}, None)),
    ),
    (
        "refuses_mapping_value",
        (({"topic": {"$in": ["math"]}}, None), ({"topic": {"a": 1}}, None)),
    ),
    (
        "refuses_non_finite_and_non_scalar",
        (
            ({"k": float("nan")}, None),
            ({"k": float("inf")}, None),
            ({"k": datetime.date(2026, 1, 1)}, None),
            ({"k": [[1]]}, None),
        ),
    ),
    (
        "refuses_a_number_past_the_range",
        (
            ({"k": 1e19}, None),
            ({"k": -1e300}, None),
            ({"k": float(2**63)}, None),
            ({"k": 2**63 - 1}, None),
            ({"k": 2**63}, None),
            ({"k": -(2**63) - 1}, None),
        ),
    ),
    (
        "refuses_a_set_mixing_a_bool_and_a_number",
        (({"k": {True, 2}}, None), ({"k": frozenset({True, 2.5})}, None)),
    ),
    ("refuses_a_non_str_key", (({1: 1}, None),)),
    (
        "refuses_a_lone_surrogate",
        (
            ({"\ud800": "a"}, None),
            ({"topic": "\ud800"}, None),
            ({"topic": ["a", "\ud800"]}, None),
        ),
    ),
)


def _filter_text(metadata_filter: Dict[Any, Any]) -> str:
    """The filter as text for a finding; ascii keeps a lone surrogate printable."""
    return ascii(metadata_filter)


def _add_documents(store: AbstractVectorStore) -> str:
    """Give the store the suite's documents; the text says why that failed."""
    try:
        added = store.add_documents(
            [
                Document(page_content=name, metadata=dict(meta))
                for name, meta in _DOCUMENTS
            ]
        )
    except Exception as exc:
        return f"add_documents raised {exception_type_name(exc)}: {exception_text(exc)}"
    close_stray(added)
    return ""


def _search(
    store: AbstractVectorStore, metadata_filter: Dict[Any, Any]
) -> Tuple[Optional[FrozenSet[str]], str]:
    """The names a search returns, or None and why there are none.

    The reason starts with "refused" for a ConfigurationError, the one
    refusal the vocabulary names; anything else the store raises, or a hit
    that is not a Document, is a failure of its own.
    """
    try:
        hits = store.similarity_search(
            "conformance", k=len(_DOCUMENTS), metadata_filter=metadata_filter
        )
    except Exception as exc:
        if exact_isinstance(exc, ConfigurationError):
            return None, f"refused: {exception_text(exc)}"
        return None, f"raised {exception_type_name(exc)}: {exception_text(exc)}"
    close_stray(hits)
    names = []
    for hit in hits:
        if not exact_isinstance(hit, Document):
            return None, f"returned {type_name(hit)}, not a Document"
        names.append(hit.page_content)
    return frozenset(names), ""


def _problem(
    store: AbstractVectorStore, metadata_filter: Dict[Any, Any], expected: _Answer
) -> str:
    """What is wrong with one search's answer; empty when the vocabulary agrees."""
    where = _filter_text(metadata_filter)
    found, reason = _search(store, metadata_filter)
    if found is None and not (expected is None and reason.startswith("refused")):
        return f"{where} {reason}"
    if expected is None and found is not None:
        return (
            f"{where} answered {sorted(found)}; it is refused with ConfigurationError"
        )
    if expected is not None and found != expected:
        return (
            f"{where} answered {sorted(found or ())}; the vocabulary answers "
            f"{sorted(expected)}"
        )
    return ""


def _search_check(
    name: str, searches: Tuple[_Search, ...]
) -> Check[VectorStoreCase, AbstractVectorStore]:
    async def run(
        case: VectorStoreCase, store: AbstractVectorStore
    ) -> ConformanceFinding:
        problem = await touch(case, lambda: _add_documents(store))
        if problem:
            return ConformanceFinding(name, CheckStatus.FAILED, problem)
        for metadata_filter, expected in searches:
            problem = await touch(
                case,
                lambda given=metadata_filter, answer=expected: _problem(
                    store, given, answer
                ),
            )
            if problem:
                return ConformanceFinding(name, CheckStatus.FAILED, problem)
        return ConformanceFinding(name, CheckStatus.PASSED)

    return Check(name=name, duty="AbstractVectorStore.similarity_search", run=run)


def _embedder_for(case: VectorStoreCase) -> Tuple[object, ...]:
    return (MinimalEmbedder(),)


SUITE: Suite[VectorStoreCase, AbstractVectorStore] = Suite(
    interface="AbstractVectorStore",
    checks=tuple(_search_check(name, searches) for name, searches in _SEARCHES),
    subject_type=AbstractVectorStore,
    make_arguments=_embedder_for,
)


__all__ = ["VectorStoreCase"]
