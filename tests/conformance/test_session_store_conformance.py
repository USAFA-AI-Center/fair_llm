# <NOT_REVIEWED>
"""The session store suite, its minimal partner, and what makes each row fail."""

from __future__ import annotations

import asyncio
import dataclasses
import functools
import importlib
import inspect
import json
import os
import time
from pathlib import Path
from typing import Any, Set

import pytest

import fairlib
from fairlib import (
    AbstractSessionStore,
    PositionConflict,
    SessionStoreCase,
    check_conformance,
    checked_search,
)
from fairlib.conformance import CheckStatus, ConformanceReport
from fairlib.conformance.partners import MinimalSessionStore
from fairlib.conformance.session_stores import SUITE
from fairlib.core.errors import ConfigurationError, FairlibError
from fairlib.core.limits import exact_int
from fairlib.core.session_records import Pending, record_from_dict

# The longest a whole suite run may take; a call under test has its own bound.
_RUN_BOUND_S = 240.0

_MEMBERS = (
    "append",
    "read",
    "fork",
    "exists",
    "delete",
    "drop",
    "list_sessions",
    "search",
)

_ROWS = (
    "gives_awaitables",
    "append_then_read_round_trips_every_record_type",
    "key_order_survives",
    "stale_position_writes_nothing",
    "an_append_is_all_or_none",
    "boundary_is_on_the_last_record_alone",
    "positions_are_never_reused_after_drop",
    "read_from_a_position",
    "unknown_session_reads_empty",
    "a_position_or_limit_that_is_not_an_int_is_refused",
    "fork_copies_the_prefix",
    "fork_refuses_an_id_already_held",
    "fork_refuses_a_position_the_source_does_not_reach",
    "fork_refuses_position_zero",
    "fork_refuses_a_source_never_written",
    "fork_leaves_the_source_as_it_was",
    "exists_follows_append_and_delete",
    "delete_is_idempotent",
    "drop_is_atomic",
    "drop_keeps_the_last_record",
    "drop_never_lowers_the_position",
    "list_sessions_is_sorted",
    "search_finds_commit_text",
    "search_honours_limit",
    "an_append_survives_the_death_of_its_process",
    "members_cooperate",
)
_CRASH = "an_append_survives_the_death_of_its_process"


def _check(case: Any) -> ConformanceReport:
    async def bounded() -> ConformanceReport:
        return await asyncio.wait_for(check_conformance(case), _RUN_BOUND_S)

    return asyncio.run(bounded())


def _failed_rows(report: ConformanceReport) -> Set[str]:
    return {finding.check for finding in report.failures}


def _status(report: ConformanceReport, row: str) -> CheckStatus:
    return next(f.status for f in report.findings if f.check == row)


def _detail(report: ConformanceReport, row: str) -> str:
    return next(f.detail for f in report.findings if f.check == row)


# The contract, the error and the root names.


def test_the_contract_has_eight_abstract_coroutine_members() -> None:
    abstract = set(AbstractSessionStore.__abstractmethods__)
    assert abstract == set(_MEMBERS)
    for name in _MEMBERS:
        member = getattr(AbstractSessionStore, name)
        assert inspect.iscoroutinefunction(member), name
        assert member.__doc__, name


def test_position_conflict_carries_the_session_and_both_positions() -> None:
    exc = PositionConflict("job-7", 2, 5)
    assert isinstance(exc, FairlibError)
    assert (exc.session_id, exc.expected, exc.actual) == ("job-7", 2, 5)
    assert "job-7" in str(exc) and "2" in str(exc) and "5" in str(exc)


def test_the_session_store_names_are_root_names() -> None:
    from fairlib.core.interfaces.session_store import AbstractSessionStore as abc_

    assert fairlib.AbstractSessionStore is abc_
    assert fairlib.PositionConflict is PositionConflict
    assert fairlib.SessionStoreCase is SessionStoreCase
    assert SUITE.interface == "AbstractSessionStore"
    assert SUITE.subject_type is AbstractSessionStore


def test_the_old_contract_lives_beside_its_json_store() -> None:
    from fairlib.core.session import AbstractSessionRecord, AbstractSessionRecordStore

    assert fairlib.AbstractSessionRecordStore is AbstractSessionRecordStore
    assert fairlib.AbstractSessionRecord is AbstractSessionRecord
    assert issubclass(fairlib.JsonSessionStore, AbstractSessionRecordStore)
    with pytest.raises(ModuleNotFoundError):
        importlib.import_module("fairlib.core.interfaces.session")


# The partner through the suite.


def test_the_partner_passes_every_row_that_reaches_it() -> None:
    report = _check(SessionStoreCase(make=MinimalSessionStore))
    assert tuple(f.check for f in report.findings) == _ROWS
    assert report.ok, report.render()
    assert _status(report, _CRASH) is CheckStatus.NOT_APPLICABLE
    assert "a second make does not read what the first wrote" in _detail(report, _CRASH)
    for row in _ROWS:
        if row != _CRASH:
            assert _status(report, row) is CheckStatus.PASSED, row


def test_the_cooperate_row_names_its_largest_gap() -> None:
    report = _check(SessionStoreCase(make=MinimalSessionStore))
    detail = _detail(report, "members_cooperate")
    assert "largest gap" in detail and "during" in detail


# One planted defect per row, each failing that row alone.


class _SyncExists(MinimalSessionStore):
    """exists is a plain function, so a caller has nothing to await."""

    def exists(self, session_id):  # type: ignore[override]
        return session_id in self._held


class _DropsPendingCalls(MinimalSessionStore):
    """A Pending reads back without its calls."""

    async def read(self, session_id, *, start=0):
        records = await super().read(session_id, start=start)
        return tuple(
            dataclasses.replace(r, calls=()) if isinstance(r, Pending) else r
            for r in records
        )


class _SortsKeysOnRead(MinimalSessionStore):
    """Documents read back with their keys sorted, not as written."""

    async def read(self, session_id, *, start=0):
        first = exact_int(start, "A read start")
        held = self._held.get(session_id, [])
        return tuple(
            record_from_dict(json.loads(json.dumps(doc, sort_keys=True)))
            for doc in held
            if doc["position"] >= first
        )


class _ConflictMisreportsActual(MinimalSessionStore):
    """A stale append is refused, but the error reports the expected position as actual."""

    async def append(self, session_id, records, *, expected_position):
        try:
            await super().append(
                session_id, records, expected_position=expected_position
            )
        except PositionConflict as exc:
            raise PositionConflict(
                session_id, expected_position, expected_position
            ) from exc


class _WritesThenConflicts(MinimalSessionStore):
    """A stale append writes its records and then raises."""

    async def append(self, session_id, records, *, expected_position):
        try:
            await super().append(
                session_id, records, expected_position=expected_position
            )
        except PositionConflict:
            held = self._held.setdefault(session_id, [])
            held.extend(record.to_dict() for record in records)
            raise


def _checked_up_front(records: Any, expected_position: Any) -> None:
    """The int and boundary checks a store writing record by record still makes first."""
    exact_int(expected_position, "An append's expected position")
    flags = [record.boundary for record in records]
    if flags != [False] * (len(flags) - 1) + [True]:
        raise ConfigurationError("The boundary is not on the last record alone.")


class _WritesUntilTheBadStamp(MinimalSessionStore):
    """Each record's stamp is checked and the record written in turn, so a bad stamp leaves the ones before it."""

    async def append(self, session_id, records, *, expected_position):
        _checked_up_front(records, expected_position)
        for offset, record in enumerate(records):
            at = expected_position + offset
            if self._next(session_id) != at:
                raise PositionConflict(session_id, at, self._next(session_id))
            if (record.session_id, record.position) != (session_id, at):
                raise ConfigurationError(f"Record {offset} is stamped wrongly.")
            self._held.setdefault(session_id, []).append(record.to_dict())


class _IgnoresBoundaries(MinimalSessionStore):
    """The stamps are checked; where the boundary flags sit is not."""

    async def append(self, session_id, records, *, expected_position):
        restamped = [
            dataclasses.replace(record, boundary=offset == len(records) - 1)
            for offset, record in enumerate(records)
        ]
        await super().append(session_id, restamped, expected_position=expected_position)
        held = self._held[session_id]
        held[len(held) - len(records) :] = [record.to_dict() for record in records]


class _CoercesInts(MinimalSessionStore):
    """A str or a bool where an int is due is converted, so '2' and True pass."""

    async def append(self, session_id, records, *, expected_position):
        await super().append(
            session_id, records, expected_position=int(expected_position)
        )

    async def read(self, session_id, *, start=0):
        return await super().read(session_id, start=int(start))

    async def fork(self, session_id, new_id, position):
        await super().fork(session_id, new_id, int(position))

    async def drop(self, session_id, positions):
        await super().drop(session_id, [int(p) for p in positions])

    async def search(self, query, *, limit=None):
        return await super().search(query, limit=None if limit is None else int(limit))


class _FillsInteriorGaps(MinimalSessionStore):
    """The next position is the first free one between held records."""

    async def append(self, session_id, records, *, expected_position):
        held = self._held.get(session_id, [])
        positions = [doc["position"] for doc in held]
        gaps = set(range(positions[-1] + 1)) - set(positions) if positions else set()
        if gaps and expected_position == min(gaps):
            docs = [record.to_dict() for record in records]
            held.extend(docs)
            held.sort(key=lambda doc: doc["position"])
            return
        await super().append(session_id, records, expected_position=expected_position)


class _ReadsPastTheStart(MinimalSessionStore):
    async def read(self, session_id, *, start=0):
        records = await super().read(session_id, start=start)
        return tuple(r for r in records if not start or r.position > start)


class _ReadsNoneForUnknown(MinimalSessionStore):
    async def read(self, session_id, *, start=0):
        if session_id not in self._held:
            return None
        return await super().read(session_id, start=start)


class _ForksEverything(MinimalSessionStore):
    """The copy holds the whole source, whatever position was asked."""

    async def fork(self, session_id, new_id, position):
        await super().fork(session_id, new_id, position)
        self._held[new_id] = [
            {**doc, "session_id": new_id} for doc in self._held[session_id]
        ]


class _KeepsTheOldIdOnFork(MinimalSessionStore):
    async def fork(self, session_id, new_id, position):
        await super().fork(session_id, new_id, position)
        self._held[new_id] = [
            {**doc, "session_id": session_id} for doc in self._held[new_id]
        ]


class _OverwritesOnFork(MinimalSessionStore):
    async def fork(self, session_id, new_id, position):
        self._held.pop(new_id, None)
        await super().fork(session_id, new_id, position)


class _ForksAnyPosition(MinimalSessionStore):
    """Any int position forks, 0 and one past the source among them, and so does a source never written."""

    async def fork(self, session_id, new_id, position):
        at = exact_int(position, "A fork position")
        if new_id in self._held:
            raise ConfigurationError(f"{new_id!r} is held.")
        self._held[new_id] = [
            {**doc, "session_id": new_id}
            for doc in self._held.get(session_id, [])
            if doc["position"] < at
        ]


class _ForksUnreached(MinimalSessionStore):
    """A fork at 0 or of a source never written is refused; any other position copies what lies below it."""

    async def fork(self, session_id, new_id, position):
        at = exact_int(position, "A fork position", minimum=1)
        if session_id not in self._held or new_id in self._held:
            raise ConfigurationError(
                f"A fork of {session_id!r} to {new_id!r} is refused."
            )
        self._held[new_id] = [
            {**doc, "session_id": new_id}
            for doc in self._held[session_id]
            if doc["position"] < at
        ]


class _ForksAtZero(MinimalSessionStore):
    """A fork at 0 holds an empty copy under the new id."""

    async def fork(self, session_id, new_id, position):
        if position == 0 and session_id in self._held and new_id not in self._held:
            self._held[new_id] = []
            return
        await super().fork(session_id, new_id, position)


class _ForksAMissingSource(MinimalSessionStore):
    """A source never written forks as an empty copy."""

    async def fork(self, session_id, new_id, position):
        if session_id not in self._held and new_id not in self._held:
            self._held[new_id] = []
            return
        await super().fork(session_id, new_id, position)


class _ForkMovesTheSource(MinimalSessionStore):
    async def fork(self, session_id, new_id, position):
        await super().fork(session_id, new_id, position)
        self._held.pop(session_id, None)


class _ExistsOnceAppended(MinimalSessionStore):
    """exists stays true after a delete."""

    def __init__(self) -> None:
        super().__init__()
        self._ever: Set[str] = set()

    async def append(self, session_id, records, *, expected_position):
        await super().append(session_id, records, expected_position=expected_position)
        self._ever.add(session_id)

    async def exists(self, session_id):
        return session_id in self._ever or await super().exists(session_id)


class _DeleteRefusesAMissingId(MinimalSessionStore):
    async def delete(self, session_id):
        if session_id not in self._held:
            raise ConfigurationError(f"{session_id!r} is not held.")
        await super().delete(session_id)


class _DropsWhatItFinds(MinimalSessionStore):
    """Held positions go before a missing one is refused."""

    async def drop(self, session_id, positions):
        held = self._held.get(session_id, [])
        present = {doc["position"] for doc in held}
        found = [p for p in positions if p in present]
        await super().drop(session_id, found)
        if set(positions) - present:
            raise ConfigurationError("A position is not held.")


class _DropsTheLast(MinimalSessionStore):
    async def drop(self, session_id, positions):
        held = self._held.get(session_id, [])
        positions = {exact_int(p, "A dropped position") for p in positions}
        if not positions <= {doc["position"] for doc in held}:
            raise ConfigurationError("A position is not held.")
        self._held[session_id] = [d for d in held if d["position"] not in positions]


class _CountsHeldRecords(MinimalSessionStore):
    """The next position is the count of held records, so a drop lowers it."""

    async def append(self, session_id, records, *, expected_position):
        exact_int(expected_position, "An append's expected position")
        held = len(self._held.get(session_id, []))
        if expected_position != held:
            raise PositionConflict(session_id, expected_position, held)
        await super().append(session_id, records, expected_position=expected_position)


class _ListsUnsorted(MinimalSessionStore):
    async def list_sessions(self):
        return tuple(reversed(await super().list_sessions()))


class _SearchIsCaseSensitive(MinimalSessionStore):
    async def search(self, query, *, limit=None):
        checked_search(query, limit)
        found = await super().search(query, limit=None)
        kept = []
        for session_id in found:
            records = await super().read(session_id)
            texts = [r.message.text for r in records if type(r).__name__ == "Commit"]
            texts += [
                json.dumps(dict(r.metadata))
                for r in records
                if type(r).__name__ == "Status"
            ]
            if any(query in text for text in texts):
                kept.append(session_id)
        return tuple(kept[:limit])


class _SearchIgnoresStatus(MinimalSessionStore):
    async def search(self, query, *, limit=None):
        checked_search(query, limit)
        found = await super().search(query, limit=None)
        kept = []
        for session_id in found:
            records = await super().read(session_id)
            if any(
                query.lower() in r.message.text.lower()
                for r in records
                if type(r).__name__ == "Commit"
            ):
                kept.append(session_id)
        return tuple(kept[:limit])


class _IgnoresLimit(MinimalSessionStore):
    async def search(self, query, *, limit=None):
        checked_search(query, limit)
        return await super().search(query, limit=None)


class _HoldsTheLoop(MinimalSessionStore):
    """list_sessions holds the loop past the budget the suite allows."""

    async def list_sessions(self):
        time.sleep(0.25)
        return await super().list_sessions()


_DEFECTS = [
    (_SyncExists, {"gives_awaitables"}),
    (_DropsPendingCalls, {"append_then_read_round_trips_every_record_type"}),
    (_SortsKeysOnRead, {"key_order_survives"}),
    (_ConflictMisreportsActual, {"stale_position_writes_nothing"}),
    (
        _WritesThenConflicts,
        {"stale_position_writes_nothing", "positions_are_never_reused_after_drop"},
    ),
    (_WritesUntilTheBadStamp, {"an_append_is_all_or_none"}),
    (_IgnoresBoundaries, {"boundary_is_on_the_last_record_alone"}),
    (_FillsInteriorGaps, {"positions_are_never_reused_after_drop"}),
    (_ReadsPastTheStart, {"read_from_a_position"}),
    (_ReadsNoneForUnknown, {"unknown_session_reads_empty"}),
    (_CoercesInts, {"a_position_or_limit_that_is_not_an_int_is_refused"}),
    (_ForksEverything, {"fork_copies_the_prefix"}),
    (_KeepsTheOldIdOnFork, {"fork_copies_the_prefix"}),
    (_OverwritesOnFork, {"fork_refuses_an_id_already_held"}),
    (
        _ForksAnyPosition,
        {
            "fork_refuses_a_position_the_source_does_not_reach",
            "fork_refuses_position_zero",
            "fork_refuses_a_source_never_written",
        },
    ),
    (_ForksUnreached, {"fork_refuses_a_position_the_source_does_not_reach"}),
    (_ForksAtZero, {"fork_refuses_position_zero"}),
    (_ForksAMissingSource, {"fork_refuses_a_source_never_written"}),
    (_ForkMovesTheSource, {"fork_leaves_the_source_as_it_was"}),
    (_ExistsOnceAppended, {"exists_follows_append_and_delete"}),
    (_DeleteRefusesAMissingId, {"delete_is_idempotent"}),
    (_DropsWhatItFinds, {"drop_is_atomic"}),
    (_DropsTheLast, {"drop_keeps_the_last_record"}),
    (_CountsHeldRecords, {"drop_never_lowers_the_position"}),
    (_ListsUnsorted, {"list_sessions_is_sorted"}),
    (_SearchIsCaseSensitive, {"search_finds_commit_text"}),
    (_SearchIgnoresStatus, {"search_finds_commit_text"}),
    (_IgnoresLimit, {"search_honours_limit"}),
    (_HoldsTheLoop, {"members_cooperate"}),
]


@pytest.mark.parametrize(
    ("store", "rows"), _DEFECTS, ids=[store.__name__ for store, _ in _DEFECTS]
)
def test_a_planted_defect_fails_its_row(store: type, rows: Set[str]) -> None:
    report = _check(SessionStoreCase(make=store, timeout_seconds=10.0))
    assert _failed_rows(report) == rows, report.render()


def test_every_row_has_a_planted_defect() -> None:
    covered = set().union(*(rows for _, rows in _DEFECTS))
    assert covered == set(_ROWS) - {_CRASH}


# The crash row: a store two processes share.


class _WholeDocument(MinimalSessionStore):
    """Each session in one JSON file, rewritten whole by a rename, so a kill tears nothing."""

    def __init__(self, directory: str) -> None:
        super().__init__()
        self._directory = Path(directory)

    def _load(self) -> None:
        self._held = {}
        for path in sorted(self._directory.glob("*.json")):
            self._held[path.stem] = json.loads(path.read_text(encoding="utf-8"))

    def _save(self, *session_ids: str) -> None:
        for session_id in session_ids:
            path = self._directory / f"{session_id}.json"
            held = self._held.get(session_id)
            if not held:
                path.unlink(missing_ok=True)
                continue
            scratch = self._directory / f".{session_id}.tmp"
            scratch.write_text(json.dumps(held), encoding="utf-8")
            os.replace(scratch, path)

    async def append(self, session_id, records, *, expected_position):
        self._load()
        await super().append(session_id, records, expected_position=expected_position)
        self._save(session_id)

    async def read(self, session_id, *, start=0):
        self._load()
        return await super().read(session_id, start=start)

    async def fork(self, session_id, new_id, position):
        self._load()
        await super().fork(session_id, new_id, position)
        self._save(new_id)

    async def exists(self, session_id):
        self._load()
        return await super().exists(session_id)

    async def delete(self, session_id):
        self._load()
        await super().delete(session_id)
        self._save(session_id)

    async def drop(self, session_id, positions):
        self._load()
        await super().drop(session_id, positions)
        self._save(session_id)

    async def list_sessions(self):
        self._load()
        return await super().list_sessions()

    async def search(self, query, *, limit=None):
        self._load()
        return await super().search(query, limit=limit)


class _OneRecordAtATime(_WholeDocument):
    """Each record of an append reaches the file on its own, so a kill leaves part of a batch."""

    async def append(self, session_id, records, *, expected_position):
        _checked_up_front(records, expected_position)
        for offset, record in enumerate(records):
            if offset:
                time.sleep(0.02)
            self._load()
            at = expected_position + offset
            if self._next(session_id) != at:
                raise PositionConflict(session_id, at, self._next(session_id))
            if (record.session_id, record.position) != (session_id, at):
                raise ConfigurationError(f"Record {offset} is stamped wrongly.")
            self._held.setdefault(session_id, []).append(record.to_dict())
            self._save(session_id)


def test_a_store_two_processes_share_passes_the_crash_row(tmp_path: Path) -> None:
    make = functools.partial(_WholeDocument, str(tmp_path))
    report = _check(SessionStoreCase(make=make, timeout_seconds=60.0))
    assert report.ok, report.render()
    assert _status(report, _CRASH) is CheckStatus.PASSED
    assert "trials" in _detail(report, _CRASH)
    assert sorted(tmp_path.glob("*.json")) == []


def test_a_store_writing_one_record_at_a_time_fails_the_crash_row(
    tmp_path: Path,
) -> None:
    make = functools.partial(_OneRecordAtATime, str(tmp_path))
    report = _check(SessionStoreCase(make=make, timeout_seconds=60.0))
    assert _failed_rows(report) == {_CRASH, "an_append_is_all_or_none"}, report.render()
    assert "batch" in _detail(report, _CRASH)


def test_a_make_that_cannot_be_pickled_leaves_the_crash_row_not_observed(
    tmp_path: Path,
) -> None:
    report = _check(SessionStoreCase(make=lambda: _WholeDocument(str(tmp_path))))
    assert _status(report, _CRASH) is CheckStatus.NOT_OBSERVED
    assert "make cannot be pickled" in _detail(report, _CRASH)
    assert _failed_rows(report) == set()


# The partner's own duties that no row of the suite reaches alone.


@pytest.mark.asyncio
async def test_the_partner_refuses_an_empty_append() -> None:
    store = MinimalSessionStore()
    with pytest.raises(ConfigurationError):
        await store.append("s1", [], expected_position=0)
    assert await store.exists("s1") is False
