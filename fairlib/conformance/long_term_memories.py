# <NOT_REVIEWED>
# fairlib/conformance/long_term_memories.py
"""The long-term memory conformance suite.

Each check gets a fresh memory, remembers what it needs and reads what recall
answers. The suite's texts differ in length, so even an embedder that reads
little more than a text's length tells them apart.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import Any, Awaitable, Callable, Dict, List, Sequence, Tuple, cast

from fairlib.conformance._report import CheckStatus, ConformanceFinding
from fairlib.conformance._runner import (
    Check,
    ConformanceCase,
    Suite,
    Wrong,
    answered,
    bind_takes_a_bus_and_none,
    body_check,
    bound,
    members_cooperate,
    members_give_awaitables,
    started_call,
    touch,
    typed_refusal,
)
from fairlib.conformance._with_partners import gives_back, partners_row
from fairlib.core.interfaces.long_term_memory import AbstractLongTermMemory
from fairlib.core.limits import exact_isinstance
from fairlib.core.message import Message, contribution_problem
from fairlib.core.metadata_filter import checked_document_metadata
from fairlib.core.types import Taint

_REMEMBER = "AbstractLongTermMemory.remember"
_RECALL = "AbstractLongTermMemory.recall"
_FORGET = "AbstractLongTermMemory.forget"

# What the suite remembers: each text and its metadata, an enum member among them.
_Remembered = Sequence[Tuple[str, Dict[str, Any]]]
_MESSAGES: _Remembered = (
    (
        "The build server is ci-7.",
        {
            "topic": "infra",
            "count": 3,
            "share": 1.5,
            "kept": True,
            "taint": Taint.CLEAN,
        },
    ),
    ("Lunch is at noon.", {"topic": "daily"}),
    ("My editor is vim with a dark theme.", {"topic": "tools", "count": 3}),
    ("Deploys run on Fridays only.", {}),
)
_FIRST = _MESSAGES[0][0]
_REFUSED = "A note the memory refuses to keep, whatever it holds."
_CONCURRENT_REMEMBERS = 24


@dataclass(frozen=True, kw_only=True)
class LongTermMemoryCase(ConformanceCase[AbstractLongTermMemory]):
    """A long-term memory to check.

    make takes no arguments and returns a fresh memory holding nothing, so a
    backend over a shared server scopes each one to its own collection.
    """


async def _remember_all(
    case: LongTermMemoryCase, memory: AbstractLongTermMemory, messages: _Remembered
) -> None:
    for text, metadata in messages:
        message = Message.user(text, metadata=metadata)
        await answered(case, lambda given=message: memory.remember(given))


async def _recalled(
    case: LongTermMemoryCase,
    memory: AbstractLongTermMemory,
    query: str,
    top_k: int = len(_MESSAGES),
) -> List[Tuple[str, Dict[str, Any]]]:
    """What recall answers, as each message's text and metadata."""
    answer = await answered(case, lambda: memory.recall(query, top_k))
    return await touch(
        case,
        lambda: [(m.text, dict(m.metadata)) for m in cast(Sequence[Message], answer)],
    )


async def _each_first(
    case: LongTermMemoryCase, memory: AbstractLongTermMemory, messages: _Remembered
) -> str:
    """That each message is recalled first, whole, by its own text; Wrong when one is not."""
    for text, metadata in messages:
        got = await _recalled(case, memory, text)
        if not got or got[0] != (text, checked_document_metadata(metadata)):
            raise Wrong(
                f"recall({text!r}) did not give that message first with its "
                "text and metadata whole"
            )
    return f"recall gave each of {len(messages)} messages back first, whole"


def _members(
    memory: AbstractLongTermMemory,
) -> Sequence[Tuple[str, Callable[[], object]]]:
    return (
        ("remember", lambda: memory.remember(Message.user(_FIRST))),
        ("recall", lambda: memory.recall(_FIRST, 1)),
        ("forget", lambda: memory.forget({"topic": "absent"})),
    )


async def _gives_awaitables(
    case: LongTermMemoryCase, memory: AbstractLongTermMemory
) -> str:
    return await members_give_awaitables(case, _members(memory))


async def _cooperates(
    case: LongTermMemoryCase, memory: AbstractLongTermMemory
) -> ConformanceFinding:
    return await members_cooperate(case, "members_cooperate", _members(memory))


async def _gives_each_back(
    case: LongTermMemoryCase, memory: AbstractLongTermMemory
) -> str:
    await _remember_all(case, memory, _MESSAGES)
    return await _each_first(case, memory, _MESSAGES)


async def _user_messages(
    case: LongTermMemoryCase, memory: AbstractLongTermMemory
) -> str:
    await _remember_all(case, memory, _MESSAGES)
    answer = await answered(case, lambda: memory.recall(_FIRST, len(_MESSAGES)))
    problem = await touch(case, lambda: contribution_problem(answer))
    if problem:
        raise Wrong(f"recall {problem}")
    if not await touch(case, lambda: len(cast(Sequence[Message], answer))):
        raise Wrong("recall answered nothing for a remembered text")
    return "recall answered well-formed user messages for a remembered text"


async def _top_k_ceiling(
    case: LongTermMemoryCase, memory: AbstractLongTermMemory
) -> str:
    await _remember_all(case, memory, _MESSAGES)
    for top_k in range(1, len(_MESSAGES)):
        count = len(await _recalled(case, memory, _FIRST, top_k))
        if count > top_k:
            raise Wrong(f"recall with top_k {top_k} gave {count} messages")
    return f"recall with top_k 1 to {len(_MESSAGES) - 1} gave no more than top_k"


async def _nothing_answers_nothing(
    case: LongTermMemoryCase, memory: AbstractLongTermMemory
) -> str:
    if await _recalled(case, memory, _FIRST):
        raise Wrong("recall over an empty memory gave messages")
    await _remember_all(case, memory, _MESSAGES)
    for query, top_k in (("", len(_MESSAGES)), (_FIRST, 0), (_FIRST, -1)):
        if await _recalled(case, memory, query, top_k):
            raise Wrong(f"recall({query!r}, {top_k}) gave messages; it answers none")
    return "an empty memory, an empty query and a top_k of 0 or -1 recalled nothing"


async def _forget_removes(
    case: LongTermMemoryCase, memory: AbstractLongTermMemory
) -> str:
    await _remember_all(case, memory, _MESSAGES)
    for metadata_filter, wanted in (({"topic": "absent"}, 0), ({"count": 3}, 2)):
        count = await answered(case, lambda given=metadata_filter: memory.forget(given))
        if type(count) is not int or count != wanted:
            raise Wrong(f"forget({metadata_filter!r}) did not return {wanted}")
    for text, metadata in _MESSAGES:
        if metadata.get("count") == 3 and any(
            got == text for got, _ in await _recalled(case, memory, text)
        ):
            raise Wrong(f"{text!r} was forgotten and recalled after")
    kept = [(text, metadata) for text, metadata in _MESSAGES if "count" not in metadata]
    return f"forget counted 0 and 2, and {await _each_first(case, memory, kept)}"


def _refusal_row(
    name: str, duty: str, *calls: Callable[[AbstractLongTermMemory], object]
) -> Check[LongTermMemoryCase, AbstractLongTermMemory]:
    """A row whose calls must each raise a FairlibError, keeping and removing nothing."""
    member = duty.rpartition(".")[2]

    async def body(case: LongTermMemoryCase, memory: AbstractLongTermMemory) -> str:
        await _remember_all(case, memory, _MESSAGES)
        for call in calls:
            try:
                await answered(case, lambda given=call: given(memory))
            except Exception as exc:
                refusal = await typed_refusal(case, name, member, exc)
                if refusal.status is CheckStatus.FAILED:
                    raise Wrong(refusal.detail) from None
            else:
                raise Wrong(f"{member} answered; it refuses with a FairlibError")
        if len(await _recalled(case, memory, _REFUSED, len(_MESSAGES) + 1)) > len(
            _MESSAGES
        ):
            raise Wrong(f"a refused {member} kept a message")
        kept = await _each_first(case, memory, _MESSAGES)
        return f"each {member} call raised a FairlibError, and {kept}"

    return body_check(name, duty, body)


async def _concurrent_remembers(
    case: LongTermMemoryCase, memory: AbstractLongTermMemory
) -> str:
    """Every remember is begun before any is awaited, so they overlap on the loop."""
    texts = [f"note {'x' * (index + 1)}" for index in range(_CONCURRENT_REMEMBERS)]
    begun: List[Awaitable[object]] = []
    for text in texts:
        message = Message.user(text)
        started = await started_call(case, lambda given=message: memory.remember(given))
        if started is not None:
            begun.append(bound(case, started))
    # Every remember ends before the first failure is raised, so none outlives the row.
    for answer in await asyncio.gather(*begun, return_exceptions=True):
        if exact_isinstance(answer, BaseException):
            raise cast(BaseException, answer)
    return await _each_first(case, memory, [(text, {}) for text in texts])


async def _runs_with_partners(
    case: LongTermMemoryCase, memory: AbstractLongTermMemory
) -> str:
    """A run whose one call remembers its text and recalls it first."""

    async def recalled(text: str) -> str:
        await _remember_all(case, memory, ((text, {}),))
        return " ".join(kept for kept, _ in await _recalled(case, memory, text, 1))

    return await gives_back(case, recalled)


SUITE: Suite[LongTermMemoryCase, AbstractLongTermMemory] = Suite(
    interface="AbstractLongTermMemory",
    checks=(
        body_check("members_give_awaitables", _REMEMBER, _gives_awaitables),
        Check(name="members_cooperate", duty=_RECALL, run=_cooperates),
        body_check(
            "recall_gives_each_message_back_first_by_its_text",
            _RECALL,
            _gives_each_back,
        ),
        body_check("recall_answers_user_messages", _RECALL, _user_messages),
        body_check("top_k_is_a_ceiling", _RECALL, _top_k_ceiling),
        body_check(
            "nothing_to_recall_answers_nothing", _RECALL, _nothing_answers_nothing
        ),
        _refusal_row(
            "remember_refuses_non_scalar_metadata",
            _REMEMBER,
            lambda memory: memory.remember(
                Message.user(_REFUSED, metadata={"tags": ["a", "b"]})
            ),
            lambda memory: memory.remember(
                Message.user(_REFUSED, metadata={"nested": {"a": 1}})
            ),
        ),
        _refusal_row(
            "remember_refuses_a_message_with_no_text",
            _REMEMBER,
            lambda memory: memory.remember(Message.user("")),
        ),
        body_check(
            "forget_removes_what_matches_and_counts_it", _FORGET, _forget_removes
        ),
        _refusal_row(
            "forget_refuses_no_filter",
            _FORGET,
            lambda memory: memory.forget(cast(Any, None)),
            lambda memory: memory.forget({}),
        ),
        _refusal_row(
            "forget_refuses_a_filter_outside_the_vocabulary",
            _FORGET,
            lambda memory: memory.forget({"$topic": "infra"}),
            lambda memory: memory.forget({"topic": {"$in": ["infra"]}}),
        ),
        body_check("concurrent_remembers_lose_none", _REMEMBER, _concurrent_remembers),
        body_check(
            "bind_event_bus_takes_a_bus_and_none",
            "AbstractLongTermMemory.bind_event_bus",
            bind_takes_a_bus_and_none,
        ),
        partners_row(_RECALL, _runs_with_partners),
    ),
    subject_type=AbstractLongTermMemory,
)


__all__ = ["LongTermMemoryCase"]
