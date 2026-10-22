# <NOT_REVIEWED>
"""The vector-store conformance suite.

Every check is written against the metadata_filter vocabulary that
AbstractVectorStore states in fairlib.core.interfaces.memory, never against
a particular store. A case builds a fresh store from the suite's own
deterministic embedder; the suite adds a fixed set of documents to it once
and runs each check as searches whose answer the vocabulary fixes: the
names of the documents that match, or a ConfigurationError for a filter
outside the vocabulary. A check never raises: its verdict is a
ConformanceFinding, and the findings for one store form a
ConformanceReport, as in the tool suite. The suite is pytest-free.

Each search asks for every stored document (k is the number of documents),
so a store that ranks by similarity still returns every match. The store
under test runs in the caller's thread without a time bound.
"""

from __future__ import annotations

import datetime
import enum
from dataclasses import dataclass
from typing import Any, Callable, Dict, FrozenSet, List, Optional, Tuple

from fairlib.conformance.tools import (
    CheckStatus,
    ConformanceFinding,
    ConformanceReport,
)
from fairlib.core.errors import ConfigurationError
from fairlib.core.interfaces.memory import AbstractEmbedder, AbstractVectorStore
from fairlib.core.limits import (
    exact_isinstance,
    exception_text,
    exception_type_name,
    type_name,
)
from fairlib.core.types import Document


@dataclass(frozen=True)
class VectorStoreConformanceCase:
    """A store to check: a name for the report and a factory for a fresh, empty store.

    make_store receives the embedder the suite's documents and queries are
    embedded with, and returns a store that holds nothing yet.
    """

    name: str
    make_store: Callable[[AbstractEmbedder], AbstractVectorStore]


class _SuiteEmbedder(AbstractEmbedder):
    """A fixed embedding per text, so every store sees the same vectors."""

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return [self.embed_query(text) for text in texts]

    def embed_query(self, text: str) -> List[float]:
        codes = [ord(c) for c in text] or [0]
        return [1.0, len(text) / 16.0, (sum(codes) % 97) / 97.0, 0.5]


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
_Search = Tuple[Dict[Any, Any], Optional[FrozenSet[str]]]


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

VECTOR_STORE_CHECKS: Tuple[str, ...] = tuple(name for name, _ in _SEARCHES)
"""The check names, in the order a report lists them."""


def _filter_text(metadata_filter: Dict[Any, Any]) -> str:
    """The filter as text for a finding; ascii keeps a lone surrogate printable."""
    return ascii(metadata_filter)


def _run(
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
    names = []
    for hit in hits:
        if not exact_isinstance(hit, Document):
            return None, f"returned {type_name(hit)}, not a Document"
        names.append(hit.page_content)
    return frozenset(names), ""


def _check(
    name: str, store: AbstractVectorStore, searches: Tuple[_Search, ...]
) -> ConformanceFinding:
    for metadata_filter, expected in searches:
        where = _filter_text(metadata_filter)
        found, reason = _run(store, metadata_filter)
        if found is None and not (expected is None and reason.startswith("refused")):
            return ConformanceFinding(name, CheckStatus.FAILED, f"{where} {reason}")
        if expected is None and found is not None:
            return ConformanceFinding(
                name,
                CheckStatus.FAILED,
                f"{where} answered {sorted(found)}; it is refused with "
                "ConfigurationError",
            )
        if expected is not None and found != expected:
            return ConformanceFinding(
                name,
                CheckStatus.FAILED,
                f"{where} answered {sorted(found or ())}; the vocabulary answers "
                f"{sorted(expected)}",
            )
    return ConformanceFinding(name, CheckStatus.PASSED)


def check_vector_store_conformance(
    case: VectorStoreConformanceCase,
) -> ConformanceReport:
    """Run every check over a fresh store from the case and return the report.

    The store is built and given the suite's documents once; a failure
    there fails every check with its text. Nothing the store raises
    escapes, except KeyboardInterrupt and SystemExit.
    """
    try:
        store = case.make_store(_SuiteEmbedder())
        store.add_documents(
            [
                Document(page_content=name, metadata=dict(meta))
                for name, meta in _DOCUMENTS
            ]
        )
    except Exception as exc:
        detail = f"building the store raised {exception_type_name(exc)}: {exception_text(exc)}"
        return ConformanceReport(
            case.name,
            tuple(
                ConformanceFinding(name, CheckStatus.FAILED, detail)
                for name in VECTOR_STORE_CHECKS
            ),
        )
    return ConformanceReport(
        case.name,
        tuple(_check(name, store, searches) for name, searches in _SEARCHES),
    )


__all__ = [
    "VECTOR_STORE_CHECKS",
    "VectorStoreConformanceCase",
    "check_vector_store_conformance",
]
