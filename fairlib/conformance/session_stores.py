# <NOT_REVIEWED>
"""The session store conformance suite.

Each check gets a fresh store from the case and names its sessions by a
token of its own, deleting them when it ends, so a store whose every make
reads one backend (a directory, a database) is left as it was. The rows hold
the store to what AbstractSessionStore states: every member gives an
awaitable; an append of one record of each type reads back equal through
to_dict, its keys in the order written; a stale expected_position is refused
with PositionConflict naming both positions and writes nothing; a batch
stamped wrongly, or an empty one, is refused with nothing written, and so is
one whose boundary is not on its last record alone; a dropped position is
never reused and a drop never lowers the next position; read starts at a
position and an unknown session reads empty; a position, a read's start, an
expected position or a limit that is not an int is refused typed; a fork
copies the prefix under the new id and nothing else, refuses an id already
held, a position the source does not reach, position 0 and a source never
written, and leaves the source as it was; exists
follows append and delete, delete is idempotent, a drop is all or none and
keeps the last record; list_sessions is sorted; search finds a Commit's text
and a Status's metadata without regard to case, and honours its limit; and
the members cooperate with the loop.

The crash row starts a second process, with the spawn method, that makes a
store from the case and appends batches until the row kills it at a random
moment, then reads the session back through a store of its own: every batch
is there whole or not at all. It reads not applicable for a store whose
second make does not read what the first wrote, and not observed when make
cannot be pickled or no child reached its first append.
"""

from __future__ import annotations

import asyncio
import inspect
import json
import multiprocessing
import pickle
import random
import tempfile
import time
import uuid
from dataclasses import dataclass, replace
from pathlib import Path
from typing import (
    Any,
    Awaitable,
    Callable,
    List,
    Optional,
    Sequence,
    Tuple,
    cast,
)

from fairlib.conformance._report import (
    ConformanceFinding,
    failed,
    not_applicable,
    not_observed,
    passed,
)
from fairlib.conformance._runner import (
    RUNS_WITH_PARTNERS,
    Check,
    ConformanceCase,
    Members,
    Suite,
    answered,
    failure_text,
    members_cooperate,
    members_give_awaitables,
)
from fairlib.conformance._with_partners import missed, runs_with_partners
from fairlib.core.errors import FairlibError, PositionConflict
from fairlib.core.interfaces.session_store import AbstractSessionStore
from fairlib.core.limits import exact_isinstance, type_name
from fairlib.core.message import Action, Message, Provenance, Thought, ToolCallBatch
from fairlib.core.session_log import SessionLog
from fairlib.core.session_records import (
    SESSION_RECORD_TYPES,
    Answered,
    Commit,
    InputRequest,
    InputResponse,
    LogRecord,
    Pending,
    PendingCall,
    Range,
    Reset,
    Rewound,
    RunState,
    Status,
)
from fairlib.core.types import SessionStatus, Taint

_APPEND = "AbstractSessionStore.append"
_READ = "AbstractSessionStore.read"
_FORK = "AbstractSessionStore.fork"
_EXISTS = "AbstractSessionStore.exists"
_DELETE = "AbstractSessionStore.delete"
_DROP = "AbstractSessionStore.drop"
_LIST = "AbstractSessionStore.list_sessions"
_SEARCH = "AbstractSessionStore.search"

_CRASH_ROW = "an_append_survives_the_death_of_its_process"
# The crash row: how many children it kills, how many records each append
# carries, the longest a child appends on its own should nothing kill it, how
# long after the first append the kill may come, and how long a killed child
# may take to be reaped.
_CRASH_TRIALS = 4
_CRASH_BATCH = 4
_CHILD_WALL_S = 30.0
_KILL_WINDOW_S = 0.15
_REAP_S = 5.0
_RANDOM = random.SystemRandom()


@dataclass(frozen=True, kw_only=True)
class SessionStoreCase(ConformanceCase[AbstractSessionStore]):
    """A session store to check.

    make takes no arguments and returns a fresh store. Each row names its
    sessions by a fresh token and deletes them when it ends, so a store whose
    every make reads one backend is left as it was. The crash row pickles make
    into a second process, so a class, a module-level function or a partial of
    one lets that row run, and a lambda leaves it not observed; it reads not
    applicable for a store whose second make does not read what the first
    wrote, such as one held in this process's memory.
    """


class _Sessions:
    """The ids a row names, under one prefix, so the row deletes them when it ends."""

    def __init__(self) -> None:
        self.prefix = f"conformance-{uuid.uuid4().hex[:12]}"
        self.named: List[str] = []

    def new(self, suffix: str) -> str:
        session_id = f"{self.prefix}-{suffix}"
        self.named.append(session_id)
        return session_id


Body = Callable[[SessionStoreCase, AbstractSessionStore, _Sessions], Awaitable[str]]


# The records the rows write.


def _commits(
    session_id: str, start: int, count: int, text: str = "turn"
) -> Tuple[Commit, ...]:
    """count user commits stamped from start, the last one a boundary."""
    return tuple(
        Commit(
            kind="user",
            content=Message.user(f"{text} {start + i}"),
            session_id=session_id,
            position=start + i,
            boundary=i == count - 1,
        )
        for i in range(count)
    )


def _run_state() -> RunState:
    return RunState(
        run_id="run-1",
        step=3,
        generation_options={"temperature": 0.25, "stop": ["END"]},
        max_retries=2,
        similarity_threshold=0.75,
        parse_failures=1,
        tool_attempts=4,
        tool_successes=2,
        guard=("d1", "d2"),
        external_count=1,
        retries={"deploy": 2},
        callables=("validator",),
        authorizers=("approve",),
        tool_state={"deploy": {"cursor": 1}},
        in_step=({"call_id": "c3", "digest": "d3", "succeeded": True},),
    )


def _pending_call() -> PendingCall:
    request = InputRequest(
        prompt="Which region?",
        tool_name="deploy",
        tool_input={"region": None, "sizes": [1, 2]},
        origin="authorizer",
        request_id="r1",
    )
    return PendingCall(
        call_id="c1",
        decision={"kind": "ask", "policy": "approve"},
        requests=(request,),
        state={"cursor": [1, 2]},
    )


def _sample(cls: type, session_id: str, position: int) -> LogRecord:
    """One record of cls with every field away from its default."""
    stamp: dict[str, Any] = {"session_id": session_id, "position": position}
    if cls is Commit:
        return Commit(
            kind="step",
            content=ToolCallBatch(
                Thought("calling"),
                (
                    Action("echo", {"n": 1}, call_id="c1"),
                    Action("echo", "x", call_id="c2"),
                ),
            ),
            call_ids=("c1", "c2"),
            taint=Taint.UNTRUSTED,
            **stamp,
        )
    if cls is Range:
        return Range(
            from_position=0,
            to_position=position,
            cause="compaction",
            compactor_id="summary",
            messages=(Message.user("short", provenance=Provenance.SUMMARY),),
            taint=Taint.CLEAN,
            **stamp,
        )
    if cls is Rewound:
        return Rewound(to_position=0, **stamp)
    if cls is Reset:
        return Reset(**stamp)
    if cls is Status:
        return Status(
            status=SessionStatus.RUNNING,
            metadata={"job": "j1", "sizes": [1, 2.5, None, True]},
            **stamp,
        )
    if cls is Pending:
        return Pending(run_state=_run_state(), calls=(_pending_call(),), **stamp)
    response = InputResponse(
        request_id="r1", allowed=False, arguments={"region": "west"}, answer="west"
    )
    return Answered(response=response, **stamp)


def _one_of_each(session_id: str, start: int) -> Tuple[LogRecord, ...]:
    """One record of every type, stamped from start, the last one a boundary."""
    records = [
        _sample(cls, session_id, start + i)
        for i, cls in enumerate(SESSION_RECORD_TYPES)
    ]
    records[-1] = replace(records[-1], boundary=True)
    return tuple(records)


# What the rows read back.


async def _call(case: SessionStoreCase, begin: Callable[[], object]) -> Any:
    """One call of the store, sync or async, under the case's bound."""
    return await answered(case, begin)


async def _refusal(
    case: SessionStoreCase, begin: Callable[[], object]
) -> Optional[BaseException]:
    """What the call raised, or None when it returned."""
    try:
        await _call(case, begin)
    except Exception as exc:
        return exc
    return None


def _positions(records: object) -> Tuple[object, ...]:
    if not exact_isinstance(records, tuple):
        return ()
    return tuple(getattr(record, "position", None) for record in records)


def _same_records(written: Sequence[LogRecord], back: object) -> str:
    """What differs between the records written and what read back, or nothing."""
    if not exact_isinstance(back, tuple):
        return f"read returned a {type_name(back)}, not a tuple"
    if len(back) != len(written):
        return (
            f"read returned {len(back)} record(s) at positions {_positions(back)}, "
            f"not the {len(written)} written at {_positions(written)}"
        )
    for i, (wrote, read) in enumerate(zip(written, back)):
        if type(read) is not type(wrote):
            return (
                f"record {i} read back as a {type_name(read)}, not a {type_name(wrote)}"
            )
        before, after = wrote.to_dict(), read.to_dict()
        differing = [key for key in before if before[key] != after.get(key)]
        if differing or set(after) != set(before):
            return (
                f"record {i} ({type_name(wrote)}) read back with "
                f"{sorted(differing or set(after) ^ set(before))} changed"
            )
    return ""


async def _not_typed(
    case: SessionStoreCase, exc: Optional[BaseException], what: str
) -> str:
    """Why exc is not a typed refusal of what, or nothing."""
    if exc is None:
        return f"{what} was not refused"
    if not exact_isinstance(exc, FairlibError):
        return f"{what} raised {await failure_text(case, exc)}, not a FairlibError"
    return ""


async def _not_a_conflict(
    case: SessionStoreCase,
    exc: Optional[BaseException],
    what: str,
    fields: Optional[Tuple[str, int, int]] = None,
) -> str:
    """Why exc is not a PositionConflict, with fields when given, or nothing."""
    problem = await _not_typed(case, exc, what)
    if problem or exc is None:
        return problem
    if exact_isinstance(exc, PositionConflict):
        found = (exc.session_id, exc.expected, exc.actual)
        if fields is not None and found != fields:
            return (
                f"{what} raised PositionConflict{found}, not "
                f"PositionConflict{fields} (session_id, expected, actual)"
            )
        return ""
    return f"{what} raised {await failure_text(case, exc)}, not PositionConflict"


async def _members(
    case: SessionStoreCase, store: AbstractSessionStore, sessions: _Sessions
) -> Members:
    """Each member, called once in an order every call of which succeeds."""
    source, copy = sessions.new("source"), sessions.new("copy")
    await _call(
        case, lambda: store.append(source, _commits(source, 0, 2), expected_position=0)
    )
    return (
        (
            _APPEND,
            lambda: store.append(source, _commits(source, 2, 1), expected_position=2),
        ),
        (_READ, lambda: store.read(source)),
        (_EXISTS, lambda: store.exists(source)),
        (_LIST, lambda: store.list_sessions()),
        (_SEARCH, lambda: store.search("turn", limit=1)),
        (_DROP, lambda: store.drop(source, (0,))),
        (_FORK, lambda: store.fork(source, copy, 2)),
        (_DELETE, lambda: store.delete(copy)),
    )


# The rows.


async def _gives_awaitables(
    case: SessionStoreCase, store: AbstractSessionStore, sessions: _Sessions
) -> str:
    return await members_give_awaitables(case, await _members(case, store, sessions))


async def _round_trip(
    case: SessionStoreCase, store: AbstractSessionStore, sessions: _Sessions
) -> str:
    session_id = sessions.new("types")
    written = _one_of_each(session_id, 0)
    await _call(case, lambda: store.append(session_id, written, expected_position=0))
    return _same_records(written, await _call(case, lambda: store.read(session_id)))


async def _key_order(
    case: SessionStoreCase, store: AbstractSessionStore, sessions: _Sessions
) -> str:
    session_id = sessions.new("order")
    written = (
        Status(
            status=SessionStatus.RUNNING,
            metadata={"zeta": 1, "alpha": {"y": 1, "x": [{"b": 1, "a": 2}]}},
            session_id=session_id,
            position=0,
        ),
        Commit(
            kind="user",
            content=Message.user("hello", metadata={"second": 2, "first": 1}),
            session_id=session_id,
            position=1,
            boundary=True,
        ),
    )
    await _call(case, lambda: store.append(session_id, written, expected_position=0))
    back = await _call(case, lambda: store.read(session_id))
    problem = _same_records(written, back)
    if problem:
        return problem
    for i, (wrote, read) in enumerate(zip(written, back)):
        if json.dumps(wrote.to_dict()) != json.dumps(read.to_dict()):
            return (
                f"record {i} ({type_name(wrote)}) read back with its keys in another "
                f"order: {json.dumps(read.to_dict())}"
            )
    return ""


async def _stale_position(
    case: SessionStoreCase, store: AbstractSessionStore, sessions: _Sessions
) -> str:
    session_id = sessions.new("stale")
    written = _commits(session_id, 0, 2)
    await _call(case, lambda: store.append(session_id, written, expected_position=0))
    for expected in (0, 5):
        late = _commits(session_id, expected, 1)
        exc = await _refusal(
            case,
            lambda: store.append(session_id, late, expected_position=expected),
        )
        problem = await _not_a_conflict(
            case,
            exc,
            f"an append at {expected} with the session at 2",
            (session_id, expected, 2),
        )
        if problem:
            return problem
    problem = _same_records(written, await _call(case, lambda: store.read(session_id)))
    return f"after the refused appends, {problem}" if problem else ""


async def _all_or_none(
    case: SessionStoreCase, store: AbstractSessionStore, sessions: _Sessions
) -> str:
    session_id = sessions.new("stamps")
    written = _commits(session_id, 0, 1)
    await _call(case, lambda: store.append(session_id, written, expected_position=0))
    good = replace(_commits(session_id, 1, 1)[0], boundary=False)
    batches = (
        (
            "a batch whose second record is stamped at 7",
            (good, _commits(session_id, 7, 1)[0]),
        ),
        (
            "a batch whose second record carries another session id",
            (good, _commits(sessions.new("other"), 2, 1)[0]),
        ),
        ("an empty batch", ()),
    )
    for what, batch in batches:
        exc = await _refusal(
            case, lambda: store.append(session_id, batch, expected_position=1)
        )
        problem = await _not_typed(case, exc, what)
        if problem:
            return problem
        problem = _same_records(
            written, await _call(case, lambda: store.read(session_id))
        )
        if problem:
            return f"{what} was refused and changed the session: {problem}"
    return ""


async def _boundary_on_the_last(
    case: SessionStoreCase, store: AbstractSessionStore, sessions: _Sessions
) -> str:
    session_id = sessions.new("boundary")
    written = _commits(session_id, 0, 1)
    await _call(case, lambda: store.append(session_id, written, expected_position=0))
    first, second = _commits(session_id, 1, 2)
    batches = (
        (
            "a batch with no boundary",
            (first, replace(second, boundary=False)),
        ),
        (
            "a batch with the boundary on its first record alone",
            (replace(first, boundary=True), replace(second, boundary=False)),
        ),
        (
            "a batch with the boundary on both its records",
            (replace(first, boundary=True), second),
        ),
    )
    for what, batch in batches:
        exc = await _refusal(
            case, lambda: store.append(session_id, batch, expected_position=1)
        )
        problem = await _not_typed(case, exc, what)
        if problem:
            return problem
        problem = _same_records(
            written, await _call(case, lambda: store.read(session_id))
        )
        if problem:
            return f"{what} was refused and changed the session: {problem}"
    return ""


async def _never_reused(
    case: SessionStoreCase, store: AbstractSessionStore, sessions: _Sessions
) -> str:
    session_id = sessions.new("gap")
    written = _commits(session_id, 0, 3)
    await _call(case, lambda: store.append(session_id, written, expected_position=0))
    await _call(case, lambda: store.drop(session_id, (1,)))
    late = _commits(session_id, 1, 1)
    exc = await _refusal(
        case, lambda: store.append(session_id, late, expected_position=1)
    )
    problem = await _not_a_conflict(case, exc, "an append at the dropped position 1")
    if problem:
        return problem
    back = await _call(case, lambda: store.read(session_id))
    if _positions(back) != (0, 2):
        return (
            f"after the refused append the session holds positions {_positions(back)}, "
            "not (0, 2)"
        )
    return ""


async def _read_from(
    case: SessionStoreCase, store: AbstractSessionStore, sessions: _Sessions
) -> str:
    session_id = sessions.new("start")
    written = _commits(session_id, 0, 4)
    await _call(case, lambda: store.append(session_id, written, expected_position=0))
    whole = await _call(case, lambda: store.read(session_id))
    problem = _same_records(written, whole)
    if problem:
        return problem
    from_two = await _call(case, lambda: store.read(session_id, start=2))
    problem = _same_records(written[2:], from_two)
    if problem:
        return f"read from 2: {problem}"
    from_zero = await _call(case, lambda: store.read(session_id, start=0))
    problem = _same_records(written, from_zero)
    if problem:
        return f"read from 0: {problem}"
    past = await _call(case, lambda: store.read(session_id, start=10))
    if not exact_isinstance(past, tuple) or past:
        return f"read from 10 of a session at 4 returned {_positions(past)}, not ()"
    return ""


async def _non_int_refused(
    case: SessionStoreCase, store: AbstractSessionStore, sessions: _Sessions
) -> str:
    session_id, copy = sessions.new("ints"), sessions.new("copy")
    written = _commits(session_id, 0, 2)
    await _call(case, lambda: store.append(session_id, written, expected_position=0))
    late = _commits(session_id, 2, 1)
    # What the contract types as an int, given as a str, None and a bool.
    text: Any = "2"
    none: Any = None
    flag: Any = True
    attempts = (
        (
            "an append with expected_position '2'",
            lambda: store.append(session_id, late, expected_position=text),
        ),
        (
            "an append with expected_position None",
            lambda: store.append(session_id, late, expected_position=none),
        ),
        ("a read from start '2'", lambda: store.read(session_id, start=text)),
        ("a read from start True", lambda: store.read(session_id, start=flag)),
        ("a fork at position True", lambda: store.fork(session_id, copy, flag)),
        ("a drop of position True", lambda: store.drop(session_id, (flag,))),
        ("a search with limit '2'", lambda: store.search("turn", limit=text)),
        ("a search with limit True", lambda: store.search("turn", limit=flag)),
    )
    for what, begin in attempts:
        exc = await _refusal(case, begin)
        problem = await _not_typed(case, exc, what)
        if problem:
            return problem
        if exact_isinstance(exc, PositionConflict):
            return f"{what} raised PositionConflict, which names a stale position"
    problem = _same_records(written, await _call(case, lambda: store.read(session_id)))
    if problem:
        return f"after the refused calls, {problem}"
    if await _call(case, lambda: store.exists(copy)):
        return "a fork at position True was refused and wrote a copy"
    return ""


async def _unknown_reads_empty(
    case: SessionStoreCase, store: AbstractSessionStore, sessions: _Sessions
) -> str:
    session_id = sessions.new("unknown")
    back = await _call(case, lambda: store.read(session_id))
    if not exact_isinstance(back, tuple) or back:
        return (
            f"read of a session never written returned a {type_name(back)} "
            f"of {_positions(back)}, not an empty tuple"
        )
    return ""


async def _fork_copies(
    case: SessionStoreCase, store: AbstractSessionStore, sessions: _Sessions
) -> str:
    source, copy = sessions.new("source"), sessions.new("copy")
    first, second = _commits(source, 0, 2), _commits(source, 2, 2)
    await _call(case, lambda: store.append(source, first, expected_position=0))
    await _call(case, lambda: store.append(source, second, expected_position=2))
    await _call(case, lambda: store.fork(source, copy, 2))
    expected = tuple(replace(record, session_id=copy) for record in first)
    problem = _same_records(expected, await _call(case, lambda: store.read(copy)))
    if problem:
        return f"the copy at 2: {problem}"
    if await _call(case, lambda: store.exists(copy)) is not True:
        return "exists reads False for the copy"
    exc = await _refusal(
        case, lambda: store.append(copy, _commits(copy, 2, 1), expected_position=2)
    )
    if exc is not None:
        return (
            "an append to the copy at its position 2 was refused: "
            f"{await failure_text(case, exc)}"
        )
    return ""


async def _fork_refuses_a_held_id(
    case: SessionStoreCase, store: AbstractSessionStore, sessions: _Sessions
) -> str:
    source, taken = sessions.new("source"), sessions.new("taken")
    held = _commits(taken, 0, 1)
    await _call(
        case, lambda: store.append(source, _commits(source, 0, 3), expected_position=0)
    )
    await _call(case, lambda: store.append(taken, held, expected_position=0))
    exc = await _refusal(case, lambda: store.fork(source, taken, 1))
    problem = await _not_typed(case, exc, "a fork onto an id already held")
    if problem:
        return problem
    problem = _same_records(held, await _call(case, lambda: store.read(taken)))
    return f"a refused fork onto {taken!r} changed it: {problem}" if problem else ""


async def _fork_refuses_unreached(
    case: SessionStoreCase, store: AbstractSessionStore, sessions: _Sessions
) -> str:
    source, copy = sessions.new("source"), sessions.new("copy")
    await _call(
        case, lambda: store.append(source, _commits(source, 0, 3), expected_position=0)
    )
    await _call(case, lambda: store.drop(source, (1,)))
    attempts = (
        ("a fork at 9 of a source at 3", lambda: store.fork(source, copy, 9)),
        (
            "a fork at 2, one past the dropped position 1",
            lambda: store.fork(source, copy, 2),
        ),
    )
    for what, begin in attempts:
        problem = await _not_typed(case, await _refusal(case, begin), what)
        if problem:
            return problem
        if await _call(case, lambda: store.exists(copy)):
            return f"{what} was refused and wrote a copy"
    return ""


async def _fork_refuses_zero(
    case: SessionStoreCase, store: AbstractSessionStore, sessions: _Sessions
) -> str:
    source, copy = sessions.new("source"), sessions.new("copy")
    await _call(
        case, lambda: store.append(source, _commits(source, 0, 2), expected_position=0)
    )
    exc = await _refusal(case, lambda: store.fork(source, copy, 0))
    problem = await _not_typed(case, exc, "a fork at 0")
    if problem:
        return problem
    if await _call(case, lambda: store.exists(copy)):
        return "a fork at 0 was refused and wrote a copy"
    return ""


async def _fork_refuses_a_missing_source(
    case: SessionStoreCase, store: AbstractSessionStore, sessions: _Sessions
) -> str:
    missing, copy = sessions.new("missing"), sessions.new("copy")
    exc = await _refusal(case, lambda: store.fork(missing, copy, 1))
    problem = await _not_typed(case, exc, "a fork of a source never written")
    if problem:
        return problem
    if await _call(case, lambda: store.exists(copy)):
        return "a fork of a source never written was refused and wrote a copy"
    return ""


async def _fork_leaves_the_source(
    case: SessionStoreCase, store: AbstractSessionStore, sessions: _Sessions
) -> str:
    source, copy = sessions.new("source"), sessions.new("copy")
    written = _commits(source, 0, 3)
    await _call(case, lambda: store.append(source, written, expected_position=0))
    await _call(case, lambda: store.fork(source, copy, 2))
    problem = _same_records(written, await _call(case, lambda: store.read(source)))
    if problem:
        return f"the fork changed the source: {problem}"
    copied = await _call(case, lambda: store.read(copy))
    at = copied[-1].position + 1 if copied else 0
    grown = _commits(copy, at, 1)
    await _call(case, lambda: store.append(copy, grown, expected_position=at))
    problem = _same_records(written, await _call(case, lambda: store.read(source)))
    if problem:
        return f"an append to the copy reached the source: {problem}"
    await _call(
        case, lambda: store.append(source, _commits(source, 3, 1), expected_position=3)
    )
    problem = _same_records(
        (*copied, *grown), await _call(case, lambda: store.read(copy))
    )
    if problem:
        return f"an append to the source reached the copy: {problem}"
    return ""


async def _exists_follows(
    case: SessionStoreCase, store: AbstractSessionStore, sessions: _Sessions
) -> str:
    session_id = sessions.new("exists")
    steps: Tuple[Tuple[str, Callable[[], object], bool], ...] = (
        ("before any append", lambda: None, False),
        (
            "after an append",
            lambda: store.append(
                session_id, _commits(session_id, 0, 1), expected_position=0
            ),
            True,
        ),
        ("after a delete", lambda: store.delete(session_id), False),
    )
    for when, act, wanted in steps:
        await _call(case, act)
        answer = await _call(case, lambda: store.exists(session_id))
        if not exact_isinstance(answer, bool):
            return f"exists returned a {type_name(answer)} {when}, not a bool"
        if answer is not wanted:
            return f"exists reads {answer} {when}"
    return ""


async def _delete_idempotent(
    case: SessionStoreCase, store: AbstractSessionStore, sessions: _Sessions
) -> str:
    never, held = sessions.new("never"), sessions.new("held")
    exc = await _refusal(case, lambda: store.delete(never))
    if exc is not None:
        return (
            f"delete of a session never written raised {await failure_text(case, exc)}"
        )
    await _call(
        case, lambda: store.append(held, _commits(held, 0, 1), expected_position=0)
    )
    for time_ in ("first", "second"):
        exc = await _refusal(case, lambda: store.delete(held))
        if exc is not None:
            return f"the {time_} delete of a session raised {await failure_text(case, exc)}"
    return ""


async def _drop_atomic(
    case: SessionStoreCase, store: AbstractSessionStore, sessions: _Sessions
) -> str:
    session_id = sessions.new("atomic")
    written = _commits(session_id, 0, 4)
    await _call(case, lambda: store.append(session_id, written, expected_position=0))
    exc = await _refusal(case, lambda: store.drop(session_id, (1, 9)))
    problem = await _not_typed(case, exc, "a drop naming the unheld position 9")
    if problem:
        return problem
    problem = _same_records(written, await _call(case, lambda: store.read(session_id)))
    return (
        f"the refused drop of (1, 9) changed the session: {problem}" if problem else ""
    )


async def _drop_keeps_the_last(
    case: SessionStoreCase, store: AbstractSessionStore, sessions: _Sessions
) -> str:
    session_id = sessions.new("last")
    written = _commits(session_id, 0, 4)
    await _call(case, lambda: store.append(session_id, written, expected_position=0))
    for positions in ((3,), (1, 3)):
        exc = await _refusal(case, lambda: store.drop(session_id, positions))
        what = f"a drop of {positions}, which names the last record"
        problem = await _not_typed(case, exc, what)
        if problem:
            return problem
        problem = _same_records(
            written, await _call(case, lambda: store.read(session_id))
        )
        if problem:
            return f"{what} was refused and changed the session: {problem}"
    await _call(case, lambda: store.drop(session_id, (0, 1, 2)))
    problem = _same_records(
        written[3:], await _call(case, lambda: store.read(session_id))
    )
    return f"after dropping all but the last record, {problem}" if problem else ""


async def _drop_never_lowers(
    case: SessionStoreCase, store: AbstractSessionStore, sessions: _Sessions
) -> str:
    session_id = sessions.new("lower")
    written = _commits(session_id, 0, 3)
    await _call(case, lambda: store.append(session_id, written, expected_position=0))
    await _call(case, lambda: store.drop(session_id, (0, 1)))
    problem = _same_records(
        written[2:], await _call(case, lambda: store.read(session_id))
    )
    if problem:
        return f"after dropping positions 0 and 1, {problem}"
    grown = _commits(session_id, 3, 1)
    exc = await _refusal(
        case, lambda: store.append(session_id, grown, expected_position=3)
    )
    if exc is not None:
        return (
            "an append at 3 after dropping positions 0 and 1 was refused: "
            f"{await failure_text(case, exc)}"
        )
    problem = _same_records(
        (*written[2:], *grown), await _call(case, lambda: store.read(session_id))
    )
    return f"after the append at 3, {problem}" if problem else ""


async def _list_sorted(
    case: SessionStoreCase, store: AbstractSessionStore, sessions: _Sessions
) -> str:
    ids = [sessions.new(suffix) for suffix in ("c", "a", "b")]
    for session_id in ids:
        await _call(
            case,
            lambda: store.append(
                session_id, _commits(session_id, 0, 1), expected_position=0
            ),
        )
    listed = await _call(case, lambda: store.list_sessions())
    if not exact_isinstance(listed, tuple) or not all(
        exact_isinstance(item, str) for item in listed
    ):
        return f"list_sessions returned a {type_name(listed)}, not a tuple of str"
    if list(listed) != sorted(listed):
        return f"list_sessions is not sorted: {listed}"
    if not set(ids) <= set(listed):
        return f"list_sessions leaves out {sorted(set(ids) - set(listed))}"
    await _call(case, lambda: store.delete(ids[0]))
    if ids[0] in await _call(case, lambda: store.list_sessions()):
        return "a deleted session is still listed"
    return ""


async def _search_finds(
    case: SessionStoreCase, store: AbstractSessionStore, sessions: _Sessions
) -> str:
    needle = f"Needle-{sessions.prefix}"
    commit, status, quiet = (
        sessions.new("commit"),
        sessions.new("status"),
        sessions.new("quiet"),
    )
    marked = Status(
        status=SessionStatus.IDLE,
        metadata={"job": needle},
        session_id=status,
        position=0,
        boundary=True,
    )
    await _call(
        case,
        lambda: store.append(
            commit, _commits(commit, 0, 1, f"the {needle} is here"), expected_position=0
        ),
    )
    await _call(case, lambda: store.append(status, (marked,), expected_position=0))
    await _call(
        case, lambda: store.append(quiet, _commits(quiet, 0, 1), expected_position=0)
    )
    wanted = tuple(sorted((commit, status)))
    for query, how in ((needle, "as written"), (needle.upper(), "in upper case")):
        found = await _call(case, lambda: store.search(query))
        if not exact_isinstance(found, tuple):
            return f"search returned a {type_name(found)}, not a tuple"
        if found != wanted:
            return f"search for the needle {how} found {found}, not {wanted}"
    found = await _call(case, lambda: store.search(""))
    if found:
        return f"an empty query matched {found}"
    return ""


async def _search_limit(
    case: SessionStoreCase, store: AbstractSessionStore, sessions: _Sessions
) -> str:
    needle = f"needle-{sessions.prefix}"
    ids = {sessions.new(suffix) for suffix in ("a", "b", "c")}
    for session_id in ids:
        await _call(
            case,
            lambda: store.append(
                session_id, _commits(session_id, 0, 1, needle), expected_position=0
            ),
        )
    found = await _call(case, lambda: store.search(needle, limit=None))
    if not exact_isinstance(found, tuple) or set(found) != ids:
        return f"search with limit None found {found}, not all of {sorted(ids)}"
    for limit in (2, 1):
        found = await _call(case, lambda: store.search(needle, limit=limit))
        if not exact_isinstance(found, tuple) or len(found) != limit:
            return f"search with limit {limit} found {found}"
        if not set(found) <= ids:
            return f"search with limit {limit} found {found}, outside {sorted(ids)}"
    return ""


# The crash row.


def _batch(session_id: str, start: int, batch: int) -> Tuple[Commit, ...]:
    """The records of one append the child makes, each saying which batch it is of."""
    return tuple(
        Commit(
            kind="user",
            content=Message.user(
                f"batch {batch} record {i}", metadata={"batch": batch, "index": i}
            ),
            session_id=session_id,
            position=start + i,
            boundary=i == _CRASH_BATCH - 1,
        )
        for i in range(_CRASH_BATCH)
    )


def _append_until_killed(
    make: Callable[[], object], session_id: str, ready: str
) -> None:
    """The child the crash row kills: it makes a store and appends batches until it dies."""
    asyncio.run(_appending(make, session_id, Path(ready)))


async def _appending(make: Callable[[], object], session_id: str, ready: Path) -> None:
    store = make()
    if inspect.isawaitable(store):
        store = await store
    if not exact_isinstance(store, AbstractSessionStore):
        return
    deadline = time.monotonic() + _CHILD_WALL_S
    position = batch = 0
    while time.monotonic() < deadline:
        records = _batch(session_id, position, batch)
        await store.append(session_id, records, expected_position=position)
        position += _CRASH_BATCH
        batch += 1
        if batch == 1:
            ready.touch()


async def _reaped(alive: Callable[[], bool]) -> None:
    """Wait, bounded, for the killed child to be reaped."""
    deadline = time.monotonic() + _REAP_S
    while alive() and time.monotonic() < deadline:
        await asyncio.sleep(0.02)


async def _first_append(ready: Path, ended: Callable[[], bool], bound: float) -> bool:
    """Whether the child reached its first append before it ended or the bound ran out."""
    deadline = time.monotonic() + bound
    while time.monotonic() < deadline:
        if ready.exists():
            return True
        if ended():
            return False
        await asyncio.sleep(0.01)
    return False


async def _killed_while_appending(case: SessionStoreCase, session_id: str) -> bool:
    """Start a child appending to session_id and kill it; whether it was appending."""
    with tempfile.TemporaryDirectory(prefix="fairlib-session-crash-") as where:
        ready = Path(where) / "ready"
        child = multiprocessing.get_context("spawn").Process(
            target=_append_until_killed,
            args=(case.make, session_id, str(ready)),
            daemon=True,
        )
        child.start()
        try:
            started = await _first_append(
                ready, lambda: child.exitcode is not None, case.timeout_seconds / 2
            )
            if started:
                await asyncio.sleep(_RANDOM.uniform(0.0, _KILL_WINDOW_S))
        finally:
            child.kill()
            await _reaped(child.is_alive)
            if not child.is_alive():
                child.close()
    return started


def _whole_batches(records: object) -> str:
    """How the records fall short of whole batches, dense from 0, or nothing."""
    positions = _positions(records)
    if not exact_isinstance(records, tuple):
        return f"as a {type_name(records)}, not a tuple of records"
    if positions != tuple(range(len(positions))):
        return f"at positions {positions}, which are not dense from 0"
    if len(positions) % _CRASH_BATCH:
        return (
            f"with {len(positions)} records, which ends inside a batch of "
            f"{_CRASH_BATCH}: an append was written in part"
        )
    for i, record in enumerate(records):
        batch, index = divmod(i, _CRASH_BATCH)
        if not exact_isinstance(record, Commit) or dict(
            cast(Message, record.content).metadata
        ) != {
            "batch": batch,
            "index": index,
        }:
            return f"with record {i} not being record {index} of batch {batch}"
    return ""


async def _crash_verdict(
    case: SessionStoreCase, store: AbstractSessionStore, sessions: _Sessions
) -> ConformanceFinding:
    name = _CRASH_ROW
    try:
        pickle.dumps(case.make)
    except Exception as exc:
        return not_observed(
            name,
            f"make cannot be pickled ({await failure_text(case, exc)}), so no "
            "second process can make a store for the suite to kill",
        )
    probe = sessions.new("probe")
    await _call(
        case, lambda: store.append(probe, _commits(probe, 0, 1), expected_position=0)
    )
    second = await _call(case, case.make)
    if not await _call(case, lambda: second.read(probe)):
        return not_applicable(
            name,
            "a second make does not read what the first wrote, so no process can "
            "read what a killed one wrote: a store held in this process alone",
        )
    observed = 0
    for trial in range(_CRASH_TRIALS):
        session_id = sessions.new(f"crash-{trial}")
        if not await _killed_while_appending(case, session_id):
            continue
        observed += 1
        reader = await _call(case, case.make)
        problem = _whole_batches(await _call(case, lambda: reader.read(session_id)))
        if problem:
            return failed(
                name,
                f"in trial {trial + 1} the killed process left the session {problem}",
            )
    if not observed:
        return not_observed(
            name,
            f"no child reached its first append within {case.timeout_seconds / 2:.0f} s "
            f"in {_CRASH_TRIALS} trials",
        )
    return passed(
        name,
        f"{observed} of {_CRASH_TRIALS} trials killed a process mid-append, and each "
        "session read back whole batches, dense from 0",
    )


# The table.


async def _scrub(
    case: SessionStoreCase, store: AbstractSessionStore, sessions: _Sessions
) -> None:
    """Delete the sessions a row named; what delete raises here is the delete row's to judge."""
    for session_id in sessions.named:
        try:
            await _call(case, lambda named=session_id: store.delete(named))
        except Exception:
            continue


def _row(name: str, duty: str, body: Body, *, detail: str = "") -> Check:
    """A check whose body returns what is wrong; what the body raises is wrong too."""

    async def run(
        case: SessionStoreCase, store: AbstractSessionStore
    ) -> ConformanceFinding:
        sessions = _Sessions()
        try:
            problem = await body(case, store, sessions)
        except Exception as exc:
            return failed(name, f"the call raised {await failure_text(case, exc)}")
        finally:
            await _scrub(case, store, sessions)
        return failed(name, problem) if problem else passed(name, detail)

    return Check(name=name, duty=duty, run=run)


async def _check_crash(
    case: SessionStoreCase, store: AbstractSessionStore
) -> ConformanceFinding:
    sessions = _Sessions()
    try:
        return await _crash_verdict(case, store, sessions)
    except Exception as exc:
        return failed(_CRASH_ROW, f"the call raised {await failure_text(case, exc)}")
    finally:
        await _scrub(case, store, sessions)


async def _check_cooperate(
    case: SessionStoreCase, store: AbstractSessionStore
) -> ConformanceFinding:
    sessions = _Sessions()
    try:
        members = await _members(case, store, sessions)
        return await members_cooperate(case, "members_cooperate", members)
    except Exception as exc:
        return failed(
            "members_cooperate", f"the call raised {await failure_text(case, exc)}"
        )
    finally:
        await _scrub(case, store, sessions)


async def _runs_with_partners(
    case: SessionStoreCase, store: AbstractSessionStore, sessions: _Sessions
) -> str:
    """A run on a log opened over the store, which then reads every record the run wrote."""
    session_id = sessions.new("run")
    log = await _call(case, lambda: SessionLog.open(store, session_id))
    problem = await missed(
        case, await runs_with_partners(case, agent={"session_log": log})
    )
    held = await _call(case, lambda: store.read(session_id))
    return problem or _same_records(log.records, held)


SUITE: Suite[SessionStoreCase, AbstractSessionStore] = Suite(
    interface="AbstractSessionStore",
    checks=(
        _row(
            "gives_awaitables",
            "AbstractSessionStore",
            _gives_awaitables,
            detail="each of the eight members gave an awaitable",
        ),
        _row(
            "append_then_read_round_trips_every_record_type",
            _READ,
            _round_trip,
            detail=f"one record of each of the {len(SESSION_RECORD_TYPES)} types read back equal",
        ),
        _row(
            "key_order_survives",
            _READ,
            _key_order,
            detail="nested metadata read back with its keys in the order written",
        ),
        _row(
            "stale_position_writes_nothing",
            _APPEND,
            _stale_position,
            detail="appends at 0 and 5 with the session at 2 raised PositionConflict naming both",
        ),
        _row(
            "an_append_is_all_or_none",
            _APPEND,
            _all_or_none,
            detail="a batch with a wrong position, with another session's id, and an empty one were refused with nothing written",
        ),
        _row(
            "boundary_is_on_the_last_record_alone",
            _APPEND,
            _boundary_on_the_last,
            detail="batches with no boundary, with it on the first record alone, and with it on both records were refused with nothing written",
        ),
        _row(
            "positions_are_never_reused_after_drop",
            _APPEND,
            _never_reused,
            detail="an append at a dropped position raised PositionConflict and wrote nothing",
        ),
        _row(
            "read_from_a_position",
            _READ,
            _read_from,
            detail="read from 2 gave positions 2 and 3, from 0 everything, from 10 nothing",
        ),
        _row(
            "unknown_session_reads_empty",
            _READ,
            _unknown_reads_empty,
            detail="a session never written read an empty tuple",
        ),
        _row(
            "a_position_or_limit_that_is_not_an_int_is_refused",
            "AbstractSessionStore",
            _non_int_refused,
            detail="an expected position, a read start, a fork position, a dropped position and a search limit given as a str, None or a bool were each refused with nothing written",
        ),
        _row(
            "fork_copies_the_prefix",
            _FORK,
            _fork_copies,
            detail="the copy held the two records below 2 under its own id and took an append at 2",
        ),
        _row(
            "fork_refuses_an_id_already_held",
            _FORK,
            _fork_refuses_a_held_id,
            detail="a fork onto a held id was refused and left it as it was",
        ),
        _row(
            "fork_refuses_a_position_the_source_does_not_reach",
            _FORK,
            _fork_refuses_unreached,
            detail="forks at 9 of a source at 3 and at 2 past a dropped 1 were refused with nothing written",
        ),
        _row(
            "fork_refuses_position_zero",
            _FORK,
            _fork_refuses_zero,
            detail="a fork at 0 was refused with nothing written",
        ),
        _row(
            "fork_refuses_a_source_never_written",
            _FORK,
            _fork_refuses_a_missing_source,
            detail="a fork of a session never written was refused with nothing written",
        ),
        _row(
            "fork_leaves_the_source_as_it_was",
            _FORK,
            _fork_leaves_the_source,
            detail="the fork, an append to the copy and an append to the source each left the other as it was",
        ),
        _row(
            "exists_follows_append_and_delete",
            _EXISTS,
            _exists_follows,
            detail="False, then True after an append, then False after a delete",
        ),
        _row(
            "delete_is_idempotent",
            _DELETE,
            _delete_idempotent,
            detail="a delete of a session never written, and a second delete, raised nothing",
        ),
        _row(
            "drop_is_atomic",
            _DROP,
            _drop_atomic,
            detail="a drop naming an unheld position was refused with nothing dropped",
        ),
        _row(
            "drop_keeps_the_last_record",
            _DROP,
            _drop_keeps_the_last,
            detail="drops naming the last record were refused, and one of all the others left it",
        ),
        _row(
            "drop_never_lowers_the_position",
            _DROP,
            _drop_never_lowers,
            detail="after dropping positions 0 and 1, the record at 2 stayed and an append landed at 3",
        ),
        _row(
            "list_sessions_is_sorted",
            _LIST,
            _list_sorted,
            detail="a sorted tuple of ids holding the three written, less the one deleted",
        ),
        _row(
            "search_finds_commit_text",
            _SEARCH,
            _search_finds,
            detail="the sessions holding the needle in a Commit's text and in a Status's metadata, in either case; an empty query found nothing",
        ),
        _row(
            "search_honours_limit",
            _SEARCH,
            _search_limit,
            detail="limit None found all three, limits 2 and 1 that many",
        ),
        Check(name=_CRASH_ROW, duty=_APPEND, run=_check_crash),
        Check(
            name="members_cooperate", duty="AbstractSessionStore", run=_check_cooperate
        ),
        _row(RUNS_WITH_PARTNERS, _APPEND, _runs_with_partners),
    ),
    subject_type=AbstractSessionStore,
)


__all__ = ["SessionStoreCase"]
