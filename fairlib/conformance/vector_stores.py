# <REVIEWED_APPROVED>
# fairlib/conformance/vector_stores.py
"""The vector-store conformance suite.

Every filter row is written against the vocabulary fairlib.core.metadata_filter
states, never against a particular store. Each check gets a fresh store built
with the minimal embedder and adds its own documents. A filter row asks for
every stored document (k is the number of documents), so a store that ranks by
similarity still returns every match; the rows on k and on rank read the minimal
embedder's fixed vectors. An adopter's store is held to the contract alone: it
needs nothing beyond the two embed members and answers alike on any metric,
since the ranked documents sit on one side of the query.
"""

from __future__ import annotations

import asyncio
import datetime
import enum
import re
from dataclasses import dataclass
from typing import (
    Any,
    Callable,
    Dict,
    FrozenSet,
    List,
    Mapping,
    Optional,
    Sequence,
    Set,
    Tuple,
    cast,
)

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
    quoted,
    touch,
    typed_refusal,
)
from fairlib.conformance._with_partners import kept_and_found, partners_row
from fairlib.conformance.partners import MinimalEmbedder
from fairlib.core.errors import ConfigurationError
from fairlib.core.interfaces.embedder import AbstractEmbedder
from fairlib.core.interfaces.memory import AbstractVectorStore
from fairlib.core.limits import exact_isinstance, type_name
from fairlib.core.types import Document

_ADD = "AbstractVectorStore.aadd_documents"
_SEARCH = "AbstractVectorStore.asimilarity_search"
_DELETE = "AbstractVectorStore.adelete"
_CLEAR = "AbstractVectorStore.aclear"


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


# The texts the rows on rank use, nearest to the query first. Under the minimal
# embedder they differ in one coordinate and sit below the query on it, so
# distance, cosine and inner product put them in this order alike.
_QUERY = "query"
_NEAREST_FIRST: Tuple[str, ...] = ("lemon", "sigma", "alpha", "peach")
_RANKED_TOPICS = {
    "lemon": "fruit",
    "peach": "fruit",
    "sigma": "letter",
    "alpha": "letter",
}
# Added in an order that is neither the rank nor its reverse.
_ADDED_ORDER: Tuple[str, ...] = ("peach", "lemon", "alpha", "sigma")

# One document for each kind of value metadata holds, and one holding none.
_ROUND_TRIPS: Tuple[Tuple[str, Dict[str, Any]], ...] = (
    (
        "a document with every kind of value",
        {
            "text": "a",
            "padded": "  edge whitespace \n",
            "count": 3,
            "share": 1.5,
            "whole": 2.0,
            "kept": True,
        },
    ),
    ("a document with a large int", {"big": 2**53 + 1, "low": -(2**63)}),
    ("caf\u00e9 \u4e2d\u6587\nsecond line", {"source": "caf\u00e9.txt"}),
    ("a document with no metadata", {}),
)

_NOT_SCALARS: Tuple[Dict[Any, Any], ...] = (
    {"tags": ["a", "b"]},
    {"tags": ("a",)},
    {"nested": {"a": 1}},
    {"missing": None},
    {"score": float("nan")},
    {"when": datetime.date(2026, 1, 1)},
    {1: "a key that is not a str"},
)


def _filter_text(metadata_filter: object) -> str:
    """The filter as text for a finding, the same on every run.

    ascii keeps a lone surrogate printable, and a callable shows by its name,
    without the address it has in this process.
    """
    return re.sub(r" at 0x[0-9a-f]+>", ">", ascii(metadata_filter))


def _documents(
    pairs: Sequence[Tuple[str, Mapping[str, Any]]],
) -> List[Document]:
    return [Document(page_content=text, metadata=dict(meta)) for text, meta in pairs]


def _ranked_documents() -> List[Document]:
    return [
        Document(page_content=text, metadata={"topic": _RANKED_TOPICS[text]})
        for text in _ADDED_ORDER
    ]


async def _added(
    case: VectorStoreCase, store: AbstractVectorStore, documents: List[Document]
) -> str:
    """Give the store documents; the text says why that failed."""
    try:
        await answered(case, lambda: store.aadd_documents(documents))
    except Exception as exc:
        return f"aadd_documents raised {await failure_text(case, exc)}"
    return ""


def _read_hits(hits: object) -> Tuple[Optional[List[Document]], str]:
    """The documents a search returned, or None and why they are not documents."""
    if not exact_isinstance(hits, list):
        return None, f"returned a {type_name(hits)}, not a list"
    documents: List[Document] = []
    for hit in cast(List[object], hits):
        if not exact_isinstance(hit, Document):
            return None, f"returned {type_name(hit)}, not a Document"
        documents.append(cast(Document, hit))
    return documents, ""


async def _search(
    case: VectorStoreCase,
    store: AbstractVectorStore,
    k: int,
    metadata_filter: object = None,
    query: str = _QUERY,
) -> Tuple[Optional[List[Document]], str]:
    """The documents a search returns, or None and why there are none.

    The reason starts with "refused" for a ConfigurationError, the one
    refusal the vocabulary names; anything else the store raises, or a hit
    that is not a Document, is a failure of its own.
    """
    given = cast(Optional[Mapping[str, Any]], metadata_filter)
    try:
        hits = await answered(
            case, lambda: store.asimilarity_search(query, k=k, metadata_filter=given)
        )
    except Exception as exc:
        if exact_isinstance(exc, ConfigurationError):
            return None, f"refused: {await failure_text(case, exc)}"
        return None, f"raised {await failure_text(case, exc)}"
    return await touch(case, lambda: _read_hits(hits))


async def _texts(
    case: VectorStoreCase,
    store: AbstractVectorStore,
    k: int,
    metadata_filter: object = None,
) -> Tuple[Optional[List[str]], str]:
    hits, why = await _search(case, store, k, metadata_filter)
    if hits is None:
        return None, why
    return await touch(case, lambda: [hit.page_content for hit in hits]), ""


async def _problem(
    case: VectorStoreCase,
    store: AbstractVectorStore,
    metadata_filter: Dict[Any, Any],
    expected: _Answer,
) -> str:
    """What is wrong with one search's answer; empty when the vocabulary agrees."""
    where = _filter_text(metadata_filter)
    texts, reason = await _texts(case, store, len(_DOCUMENTS), metadata_filter)
    if texts is None:
        if expected is None and reason.startswith("refused"):
            return ""
        return f"{where} {reason}"
    if expected is None:
        return (
            f"{where} answered {sorted(texts)}; it is refused with ConfigurationError"
        )
    if frozenset(texts) != expected:
        return (
            f"{where} answered {sorted(texts)}; the vocabulary answers "
            f"{sorted(expected)}"
        )
    return ""


def _search_check(
    name: str, searches: Tuple[_Search, ...]
) -> Check[VectorStoreCase, AbstractVectorStore]:
    async def run(
        case: VectorStoreCase, store: AbstractVectorStore
    ) -> ConformanceFinding:
        problem = await _added(case, store, _documents(_DOCUMENTS))
        if problem:
            return failed(name, problem)
        for metadata_filter, expected in searches:
            problem = await _problem(case, store, metadata_filter, expected)
            if problem:
                return failed(name, problem)
        return passed(
            name,
            "each search answered what the vocabulary says, for "
            + ", ".join(quoted(_filter_text(sent)) for sent, _ in searches),
        )

    return Check(name=name, duty=_SEARCH, run=run)


async def _k_is_a_ceiling(case: VectorStoreCase, store: AbstractVectorStore) -> str:
    problem = await _added(case, store, _ranked_documents())
    if problem:
        raise Wrong(problem)
    for k, wanted in (
        (1, 1),
        (2, 2),
        (3, 3),
        (100, len(_ADDED_ORDER)),
        (0, 0),
        (-1, 0),
    ):
        texts, why = await _texts(case, store, k)
        if texts is None:
            raise Wrong(f"k={k} {why}")
        if len(texts) != wanted:
            raise Wrong(f"k={k} of {len(_ADDED_ORDER)} documents gave {len(texts)}")
    return f"k 1, 2, 3, 100, 0 and -1 of {len(_ADDED_ORDER)} documents gave 1, 2, 3, {len(_ADDED_ORDER)}, 0 and 0"


async def _nearest_first(case: VectorStoreCase, store: AbstractVectorStore) -> str:
    problem = await _added(case, store, _ranked_documents())
    if problem:
        raise Wrong(problem)
    texts, why = await _texts(case, store, len(_NEAREST_FIRST))
    if texts is None:
        raise Wrong(why)
    if tuple(texts) != _NEAREST_FIRST:
        raise Wrong(f"answered {texts}; nearest first is {list(_NEAREST_FIRST)}")
    filtered, why = await _texts(case, store, 2, {"topic": "letter"})
    if filtered is None:
        raise Wrong(f"a filtered search {why}")
    if filtered != ["sigma", "alpha"]:
        raise Wrong(f"a filtered search answered {filtered}, not nearest first")
    return f"answered {texts} nearest first, and a filtered search {filtered}"


def _same_value(first: object, second: object) -> bool:
    """Equal and of one type, so True never passes for 1 nor 2.0 for 2."""
    return type(first) is type(second) and first == second


def _changed(stored: Mapping[str, Any], read: object) -> str:
    """What differs between metadata stored and metadata read back; empty when none."""
    if not exact_isinstance(read, dict):
        return f"metadata came back as a {type_name(read)}"
    read = cast(Dict[str, Any], read)
    if set(read) != set(stored):
        return f"its metadata keys came back as {sorted(read)}"
    for key, value in stored.items():
        if not _same_value(value, read[key]):
            return f"metadata {key!r} came back as {read[key]!r}, not {value!r}"
    return ""


async def _document_round_trips(
    case: VectorStoreCase, store: AbstractVectorStore
) -> str:
    problem = await _added(case, store, _documents(_ROUND_TRIPS))
    if problem:
        raise Wrong(problem)
    enum_problem = await _added(
        case, store, [Document("an enum member", {"effect": _Effect.READ_ONLY})]
    )
    if enum_problem:
        raise Wrong(enum_problem)
    expected = dict(_ROUND_TRIPS)
    expected["an enum member"] = {"effect": _Effect.READ_ONLY.value}
    hits, why = await _search(case, store, len(expected))
    if hits is None:
        raise Wrong(why)

    def verdict() -> str:
        read = {hit.page_content: hit.metadata for hit in hits}
        if set(read) != set(expected):
            raise Wrong(f"the contents came back as {sorted(read)!a}")
        for text, stored in expected.items():
            changed = _changed(stored, read[text])
            if changed:
                raise Wrong(f"{text!a}: {changed}")
        return f"each of {len(expected)} documents came back with its text and metadata"

    return await touch(case, verdict)


async def _an_empty_query_answers_empty(
    case: VectorStoreCase, store: AbstractVectorStore
) -> str:
    problem = await _added(case, store, _ranked_documents())
    if problem:
        raise Wrong(problem)
    for metadata_filter in (None, {"topic": "fruit"}):
        hits, why = await _search(case, store, 10, metadata_filter, query="")
        if hits is None:
            raise Wrong(f"an empty query with {metadata_filter!r} {why}")
        if hits:
            raise Wrong(
                f"an empty query with {metadata_filter!r} answered {len(hits)} documents"
            )
    refused, why = await _search(case, store, 10, {"topic": None}, query="")
    if refused is not None or not why.startswith("refused"):
        raise Wrong("a filter outside the vocabulary is refused on an empty query too")
    return "an empty query answered no documents, filtered or not, and refused a filter outside the vocabulary"


async def _no_filter_means_all(
    case: VectorStoreCase, store: AbstractVectorStore
) -> str:
    problem = await _added(case, store, _documents(_DOCUMENTS))
    if problem:
        raise Wrong(problem)
    for metadata_filter in (None, {}):
        texts, why = await _texts(case, store, len(_DOCUMENTS), metadata_filter)
        if texts is None:
            raise Wrong(f"{metadata_filter!r} {why}")
        if len(texts) != len(_DOCUMENTS):
            raise Wrong(
                f"{metadata_filter!r} answered {len(texts)} of {len(_DOCUMENTS)} "
                "documents"
            )
    return f"None and {{}} each answered all {len(_DOCUMENTS)} documents"


async def _empty_store_answers_empty(
    case: VectorStoreCase, store: AbstractVectorStore
) -> str:
    for metadata_filter in (None, {"topic": "math"}):
        hits, why = await _search(case, store, 3, metadata_filter)
        if hits is None:
            raise Wrong(f"{metadata_filter!r} {why}")
        if hits:
            raise Wrong(f"{metadata_filter!r} answered {len(hits)} documents")
    refused, why = await _search(case, store, 3, {"topic": None})
    if refused is not None or not why.startswith("refused"):
        raise Wrong("a filter outside the vocabulary is refused on an empty store too")
    return "an empty store answered no documents, filtered or not, and refused a filter outside the vocabulary"


async def _add_after_search(case: VectorStoreCase, store: AbstractVectorStore) -> str:
    problem = await _added(case, store, _ranked_documents()[:2])
    if problem:
        raise Wrong(problem)
    first, why = await _texts(case, store, 10)
    if first is None:
        raise Wrong(why)
    problem = await _added(case, store, _ranked_documents()[2:])
    if problem:
        raise Wrong(f"after a search {problem}")
    second, why = await _texts(case, store, 10)
    if second is None:
        raise Wrong(why)
    if set(second) != set(_ADDED_ORDER):
        raise Wrong(f"after a later add a search answered {sorted(second)}")
    return f"after a later add a search answered all {len(second)} documents"


async def _add_nothing_is_fine(
    case: VectorStoreCase, store: AbstractVectorStore
) -> str:
    problem = await _added(case, store, [])
    if problem:
        raise Wrong(f"on an empty store {problem}")
    problem = await _added(case, store, _ranked_documents())
    if problem:
        raise Wrong(problem)
    problem = await _added(case, store, [])
    if problem:
        raise Wrong(f"on a store holding documents {problem}")
    texts, why = await _texts(case, store, 10)
    if texts is None:
        raise Wrong(why)
    if len(texts) != len(_ADDED_ORDER):
        raise Wrong(f"after adding nothing a search answered {len(texts)} documents")
    return f"adding nothing raised nothing, and a search answered all {len(texts)} documents"


async def _duplicate_texts_kept(
    case: VectorStoreCase, store: AbstractVectorStore
) -> str:
    problem = await _added(
        case,
        store,
        [
            Document("the same text", {"copy": 1}),
            Document("the same text", {"copy": 2}),
        ],
    )
    if problem:
        raise Wrong(problem)
    problem = await _added(case, store, [Document("the same text", {"copy": 3})])
    if problem:
        raise Wrong(f"a later add of the same text {problem}")
    hits, why = await _search(case, store, 10)
    if hits is None:
        raise Wrong(why)
    copies = await touch(case, lambda: [hit.metadata.get("copy") for hit in hits])
    if sorted(copies, key=str) != [1, 2, 3]:
        raise Wrong(f"three documents with one text came back as copies {copies}")
    return "three documents with one text came back as the copies 1, 2 and 3"


class _WatchedEmbedder(AbstractEmbedder):
    """The minimal embedder's vectors, recording every other name a store reads."""

    def __init__(self) -> None:
        object.__setattr__(self, "beyond", set())
        object.__setattr__(self, "inner", MinimalEmbedder())

    def __getattribute__(self, name: str) -> Any:
        allowed = {"aembed_documents", "aembed_query", "beyond", "inner"}
        if not name.startswith("__") and name not in allowed:
            object.__getattribute__(self, "beyond").add(name)
        return object.__getattribute__(self, name)

    def __getattr__(self, name: str) -> Any:
        raise AttributeError(name)

    async def aembed_documents(self, texts: List[str]) -> List[List[float]]:
        return await self.inner.aembed_documents(texts)

    async def aembed_query(self, text: str) -> List[float]:
        return await self.inner.aembed_query(text)


class _FailingEmbedder(AbstractEmbedder):
    """An embedder whose model is gone: every call raises a typed error."""

    async def aembed_documents(self, texts: List[str]) -> List[List[float]]:
        raise ConfigurationError("the suite's embedder is down")

    async def aembed_query(self, text: str) -> List[float]:
        raise ConfigurationError("the suite's embedder is down")


class _ShortEmbedder(AbstractEmbedder):
    """The minimal embedder's vectors, coming short in the way short names.

    "batch" drops the last vector of a batch, "ragged" cuts it, "vectors" cuts
    every vector of a batch, and "query" cuts the vector of a query.
    """

    def __init__(self) -> None:
        self.inner = MinimalEmbedder()
        self.short = ""

    async def aembed_documents(self, texts: List[str]) -> List[List[float]]:
        vectors = await self.inner.aembed_documents(texts)
        if self.short == "batch":
            return vectors[:-1]
        if self.short == "ragged":
            return vectors[:-1] + [vectors[-1][:-1]]
        if self.short == "vectors":
            return [vector[:-1] for vector in vectors]
        return vectors

    async def aembed_query(self, text: str) -> List[float]:
        vector = await self.inner.aembed_query(text)
        return vector[:-1] if self.short == "query" else vector


async def _made_with(
    case: VectorStoreCase, embedder: AbstractEmbedder
) -> AbstractVectorStore:
    return cast(AbstractVectorStore, await answered(case, lambda: case.make(embedder)))


async def _embedder_contract_only(
    case: VectorStoreCase, store: AbstractVectorStore
) -> str:
    embedder = _WatchedEmbedder()
    watched = await _made_with(case, embedder)
    problem = await _added(case, watched, _ranked_documents())
    if problem:
        raise Wrong(problem)
    _, why = await _search(case, watched, 2)
    if why:
        raise Wrong(why)
    beyond: Set[str] = embedder.beyond
    if beyond:
        raise Wrong(f"the store read {sorted(beyond)} of its embedder")
    return "the store read only the embedder's contract members"


async def _embedder_failure_is_typed(
    case: VectorStoreCase, store: AbstractVectorStore
) -> ConformanceFinding:
    check = "embedder_failure_is_typed"
    failing = await _made_with(case, _FailingEmbedder())
    try:
        await answered(case, lambda: failing.aadd_documents(_ranked_documents()))
    except Exception as exc:
        return await typed_refusal(case, check, "aadd_documents", exc)
    try:
        hits = await answered(case, lambda: failing.asimilarity_search(_QUERY, k=2))
    except Exception as exc:
        return await typed_refusal(case, check, "asimilarity_search", exc)
    shown = await touch(case, lambda: type_name(hits))
    return failed(
        check, f"a store whose embedder is down answered a search with a {shown}"
    )


async def _concurrent_searches(
    case: VectorStoreCase, store: AbstractVectorStore
) -> str:
    problem = await _added(case, store, _ranked_documents())
    if problem:
        raise Wrong(problem)
    wanted = {1: ["lemon"], 2: ["lemon", "sigma"], 3: ["lemon", "sigma", "alpha"]}
    sizes = list(wanted) * 3
    answers = await asyncio.gather(*(_texts(case, store, size) for size in sizes))
    for size, (texts, why) in zip(sizes, answers):
        if texts is None:
            raise Wrong(why)
        if texts != wanted[size]:
            raise Wrong(f"k={size} beside other searches answered {texts}")
    return f"{len(sizes)} searches at once each answered its own nearest documents"


async def _members_are_async(case: VectorStoreCase, store: AbstractVectorStore) -> str:
    return await members_give_awaitables(
        case,
        (
            ("aadd_documents", lambda: store.aadd_documents(_ranked_documents())),
            ("asimilarity_search", lambda: store.asimilarity_search(_QUERY, k=1)),
            ("adelete", lambda: store.adelete({"topic": "fruit"})),
            ("aclear", lambda: store.aclear()),
        ),
    )


async def _cooperates(
    case: VectorStoreCase, store: AbstractVectorStore
) -> ConformanceFinding:
    return await members_cooperate(
        case,
        "cooperates_with_the_loop",
        (
            ("aadd_documents", lambda: store.aadd_documents(_ranked_documents())),
            ("asimilarity_search", lambda: store.asimilarity_search(_QUERY, k=2)),
            ("adelete", lambda: store.adelete({"topic": "fruit"})),
            ("aclear", lambda: store.aclear()),
        ),
    )


async def _refused_with(
    case: VectorStoreCase, begin: Callable[[], object]
) -> Tuple[bool, str]:
    """Whether a call was refused with a ConfigurationError, and what it did instead."""
    try:
        answer = await answered(case, begin)
    except Exception as exc:
        if exact_isinstance(exc, ConfigurationError):
            return True, ""
        return False, f"raised {await failure_text(case, exc)}"
    shown = await touch(case, lambda: repr(answer))
    return False, f"answered {shown}"


async def _refuses_non_scalar_metadata(
    case: VectorStoreCase, store: AbstractVectorStore
) -> str:
    for metadata in _NOT_SCALARS:
        batch = [
            Document("a good document", {"kept": True}),
            Document("a bad document", dict(metadata)),
        ]
        refused, did = await _refused_with(case, lambda: store.aadd_documents(batch))
        if not refused:
            raise Wrong(
                f"metadata {_filter_text(metadata)} {did}; it is ConfigurationError"
            )
        texts, why = await _texts(case, store, 10)
        if texts is None:
            raise Wrong(why)
        if texts:
            raise Wrong(
                f"a refused add of {_filter_text(metadata)} still stored {sorted(texts)}"
            )
    return f"each of {len(_NOT_SCALARS)} non-scalar metadata raised ConfigurationError, and nothing was stored"


async def _deleted(
    case: VectorStoreCase, store: AbstractVectorStore, metadata_filter: object
) -> object:
    given = cast(Mapping[str, Any], metadata_filter)
    return await answered(case, lambda: store.adelete(given))


async def _delete_removes_what_matches(
    case: VectorStoreCase, store: AbstractVectorStore
) -> str:
    problem = await _added(case, store, _ranked_documents())
    if problem:
        raise Wrong(problem)
    removed = await _deleted(case, store, {"topic": ["fruit"]})
    if not _same_value(removed, 2):
        raise Wrong(f"adelete of two documents returned {removed!r}")
    texts, why = await _texts(case, store, 10)
    if texts is None:
        raise Wrong(why)
    if sorted(texts) != ["alpha", "sigma"]:
        raise Wrong(f"after adelete a search answered {sorted(texts)}")
    return "adelete of two documents returned 2 and left alpha and sigma"


async def _delete_matching_nothing_is_zero(
    case: VectorStoreCase, store: AbstractVectorStore
) -> str:
    empty = await _deleted(case, store, {"topic": "fruit"})
    if not _same_value(empty, 0):
        raise Wrong(f"adelete on an empty store returned {empty!r}")
    problem = await _added(case, store, _ranked_documents())
    if problem:
        raise Wrong(problem)
    for metadata_filter in ({"topic": "chemistry"}, {"topic": []}):
        removed = await _deleted(case, store, metadata_filter)
        if not _same_value(removed, 0):
            raise Wrong(f"adelete of {metadata_filter!r} returned {removed!r}")
    texts, why = await _texts(case, store, 10)
    if texts is None:
        raise Wrong(why)
    if len(texts) != len(_ADDED_ORDER):
        raise Wrong(f"a delete that matched nothing left {len(texts)} documents")
    return "adelete that matched nothing returned 0 and removed nothing"


async def _delete_refused(
    case: VectorStoreCase,
    store: AbstractVectorStore,
    filters: Sequence[object],
) -> str:
    """That a delete of each filter refuses and removes nothing; Wrong naming what did not."""
    problem = await _added(case, store, _ranked_documents())
    if problem:
        raise Wrong(problem)
    for metadata_filter in filters:
        refused, did = await _refused_with(
            case,
            lambda given=metadata_filter: store.adelete(cast(Mapping[str, Any], given)),
        )
        if not refused:
            raise Wrong(
                f"adelete of {_filter_text(metadata_filter)} {did}; it is "
                "ConfigurationError"
            )
    texts, why = await _texts(case, store, 10)
    if texts is None:
        raise Wrong(why)
    if len(texts) != len(_ADDED_ORDER):
        raise Wrong(f"a refused delete left {len(texts)} documents")
    return f"adelete of each of {len(filters)} filters raised ConfigurationError and removed nothing"


async def _delete_refuses_no_filter(
    case: VectorStoreCase, store: AbstractVectorStore
) -> str:
    return await _delete_refused(case, store, (None, {}))


async def _delete_refuses_a_bad_filter(
    case: VectorStoreCase, store: AbstractVectorStore
) -> str:
    return await _delete_refused(
        case,
        store,
        ({"topic": None}, {"$or": []}, {"topic": _never}, {"topic": {"a": 1}}),
    )


async def _add_after_delete(case: VectorStoreCase, store: AbstractVectorStore) -> str:
    problem = await _added(case, store, _ranked_documents())
    if problem:
        raise Wrong(problem)
    await _deleted(case, store, {"topic": "fruit"})
    problem = await _added(case, store, [Document("mango", {"topic": "fruit"})])
    if problem:
        raise Wrong(f"after adelete {problem}")
    hits, why = await _search(case, store, 10, {"topic": "fruit"})
    if hits is None:
        raise Wrong(why)
    texts = await touch(case, lambda: [hit.page_content for hit in hits])
    if texts != ["mango"]:
        raise Wrong(f"after adelete and an add a search answered {texts}")
    all_texts, why = await _texts(case, store, 10)
    if all_texts is None:
        raise Wrong(why)
    if sorted(all_texts) != ["alpha", "mango", "sigma"]:
        raise Wrong(f"after adelete and an add the store holds {sorted(all_texts)}")
    return "after adelete and an add the store holds alpha, mango and sigma"


async def _a_short_embedder_answer_is_refused(
    case: VectorStoreCase, store: AbstractVectorStore
) -> str:
    embedder = _ShortEmbedder()
    planted = await _made_with(case, embedder)

    async def refusal(short: str, begin: Callable[[], object]) -> str:
        embedder.short = short
        refused, did = await _refused_with(case, begin)
        embedder.short = ""
        if refused:
            return ""
        return f"an embedder answer short by {short!r} {did}; it is ConfigurationError"

    for short in ("batch", "ragged"):
        problem = await refusal(
            short, lambda: planted.aadd_documents(_ranked_documents())
        )
        if problem:
            raise Wrong(problem)
        texts, why = await _texts(case, planted, 10)
        if texts is None:
            raise Wrong(why)
        if texts:
            raise Wrong(
                f"a refused add short by {short!r} still stored {sorted(texts)}"
            )
    problem = await _added(case, planted, _ranked_documents())
    if problem:
        raise Wrong(problem)
    problem = await refusal(
        "vectors", lambda: planted.aadd_documents([Document("mango", {})])
    )
    if problem:
        raise Wrong(problem)
    problem = await refusal("query", lambda: planted.asimilarity_search(_QUERY, k=2))
    if problem:
        raise Wrong(problem)
    texts, why = await _texts(case, planted, 10)
    if texts is None:
        raise Wrong(why)
    if sorted(texts) != sorted(_ADDED_ORDER):
        raise Wrong(f"after the refusals the store holds {sorted(texts)}")
    return "each short embedder answer raised ConfigurationError, and the store kept what it held"


async def _cleared(case: VectorStoreCase, store: AbstractVectorStore) -> str:
    """Call aclear; the text says what its answer did wrong."""
    answer = await answered(case, lambda: store.aclear())
    if answer is None:
        return ""
    shown = await touch(case, lambda: repr(answer))
    return f"aclear answered {shown}; it answers None"


async def _clear_removes_everything(
    case: VectorStoreCase, store: AbstractVectorStore
) -> str:
    problem = await _cleared(case, store)
    if problem:
        raise Wrong(f"on an empty store {problem}")
    problem = await _added(
        case, store, _ranked_documents() + [Document("unlabeled", {})]
    )
    if problem:
        raise Wrong(problem)
    problem = await _cleared(case, store)
    if problem:
        raise Wrong(problem)
    texts, why = await _texts(case, store, 10)
    if texts is None:
        raise Wrong(why)
    if texts:
        raise Wrong(f"after aclear a search answered {sorted(texts)}")
    return "aclear answered None, and a search after it answered nothing"


async def _add_after_clear(case: VectorStoreCase, store: AbstractVectorStore) -> str:
    problem = await _added(case, store, _ranked_documents())
    if problem:
        raise Wrong(problem)
    problem = await _cleared(case, store)
    if problem:
        raise Wrong(problem)
    problem = await _added(
        case, store, [Document("mango", {"topic": "fruit"}), Document("unlabeled", {})]
    )
    if problem:
        raise Wrong(f"after aclear {problem}")
    texts, why = await _texts(case, store, 10)
    if texts is None:
        raise Wrong(why)
    if sorted(texts) != ["mango", "unlabeled"]:
        raise Wrong(f"after aclear and an add the store holds {sorted(texts)}")
    return "after aclear and an add the store holds mango and unlabeled"


_CONTRACT_ROWS: Tuple[Check[VectorStoreCase, AbstractVectorStore], ...] = (
    body_check("members_are_async", _SEARCH, _members_are_async),
    body_check("k_is_a_ceiling", _SEARCH, _k_is_a_ceiling),
    body_check("nearest_first", _SEARCH, _nearest_first),
    body_check("document_round_trips", _ADD, _document_round_trips),
    body_check("no_filter_means_all", _SEARCH, _no_filter_means_all),
    body_check("empty_store_answers_empty", _SEARCH, _empty_store_answers_empty),
    body_check("an_empty_query_answers_empty", _SEARCH, _an_empty_query_answers_empty),
    body_check("add_after_search", _ADD, _add_after_search),
    body_check("add_nothing_is_fine", _ADD, _add_nothing_is_fine),
    body_check("duplicate_texts_kept", _ADD, _duplicate_texts_kept),
    body_check("refuses_non_scalar_metadata", _ADD, _refuses_non_scalar_metadata),
    body_check("embedder_contract_only", _ADD, _embedder_contract_only),
    Check(name="embedder_failure_is_typed", duty=_ADD, run=_embedder_failure_is_typed),
    body_check("concurrent_searches", _SEARCH, _concurrent_searches),
    body_check("delete_removes_what_matches", _DELETE, _delete_removes_what_matches),
    body_check(
        "delete_matching_nothing_is_zero", _DELETE, _delete_matching_nothing_is_zero
    ),
    body_check("delete_refuses_no_filter", _DELETE, _delete_refuses_no_filter),
    body_check("delete_refuses_a_bad_filter", _DELETE, _delete_refuses_a_bad_filter),
    body_check("add_after_delete", _ADD, _add_after_delete),
    body_check("clear_removes_everything", _CLEAR, _clear_removes_everything),
    body_check("add_after_clear", _ADD, _add_after_clear),
    body_check(
        "a_short_embedder_answer_is_refused", _ADD, _a_short_embedder_answer_is_refused
    ),
    Check(name="cooperates_with_the_loop", duty=_SEARCH, run=_cooperates),
    partners_row(_SEARCH, kept_and_found),
)


async def _embedder_for(case: VectorStoreCase) -> Tuple[object, ...]:
    return (MinimalEmbedder(),)


SUITE: Suite[VectorStoreCase, AbstractVectorStore] = Suite(
    interface="AbstractVectorStore",
    checks=tuple(_search_check(name, searches) for name, searches in _SEARCHES)
    + _CONTRACT_ROWS,
    subject_type=AbstractVectorStore,
    make_arguments=_embedder_for,
)


__all__ = ["VectorStoreCase"]
