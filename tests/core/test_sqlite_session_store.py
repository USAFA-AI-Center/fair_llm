# tests/core/test_sqlite_session_store.py
"""SqliteSessionStore: each session's records as rows of one SQLite file in WAL mode."""

from __future__ import annotations

import asyncio
import contextlib
import functools
import json
import multiprocessing
import sqlite3
import time
from dataclasses import replace
from pathlib import Path
from typing import Any
from unittest import mock

import pytest

import fairlib
import fairlib.core.sqlite_session_store as store_module
from fairlib.conformance import CheckStatus, check_conformance
from fairlib.conformance.session_stores import SessionStoreCase
from fairlib.core.errors import ConfigurationError, PositionConflict
from fairlib.core.interfaces.session_store import AbstractSessionStore
from fairlib.core.message import Message
from fairlib.core.session_records import Commit
from fairlib.core.sqlite_session_store import SqliteSessionStore
from tests.core.session_store_children import (
    BATCH,
    appeared,
    commits,
    race_for_position,
)

_CRASH = "an_append_survives_the_death_of_its_process"
# The longest a child may take to reach its mark, or to end once killed.
_CHILD_BOUND_S = 30.0
_REAL_CONNECT = sqlite3.connect


def _names(directory: Path) -> set:
    return {path.name for path in directory.iterdir()}


def _run(coroutine: Any) -> Any:
    return asyncio.run(asyncio.wait_for(coroutine, _CHILD_BOUND_S))


def _reaped(child: Any) -> None:
    child.kill()
    child.join(timeout=_CHILD_BOUND_S)
    assert child.exitcode is not None, "the child did not end once killed"
    child.close()


# The construction and the contract.


def test_it_is_the_contract_and_its_constructor_touches_no_file(
    tmp_path: Path,
) -> None:
    store = SqliteSessionStore(tmp_path / "runs.db")
    assert isinstance(store, AbstractSessionStore)
    assert fairlib.SqliteSessionStore is SqliteSessionStore
    assert _names(tmp_path) == set()


@pytest.mark.parametrize("bad", [None, 7, b"runs.db", ["runs.db"], ""])
def test_a_path_that_is_no_path_is_refused(bad: Any) -> None:
    with pytest.raises(ConfigurationError):
        SqliteSessionStore(bad)


@pytest.mark.parametrize(
    "session_id", [".hidden", "a/b", "", "x" * 129, "sp ace", 7, "..", None]
)
def test_a_session_id_outside_the_alphabet_is_refused_by_every_member(
    tmp_path: Path, session_id: Any
) -> None:
    store = SqliteSessionStore(tmp_path / "runs.db")
    for begin in (
        lambda: store.append(session_id, commits("s1", 0, 0), expected_position=0),
        lambda: store.read(session_id),
        lambda: store.fork(session_id, "s2", 0),
        lambda: store.fork("s1", session_id, 0),
        lambda: store.exists(session_id),
        lambda: store.delete(session_id),
        lambda: store.drop(session_id, [0]),
    ):
        with pytest.raises(ConfigurationError):
            _run(begin())


def test_the_store_passes_the_suite_and_the_crash_row_is_observed(
    tmp_path: Path,
) -> None:
    path = tmp_path / "runs.db"
    make = functools.partial(SqliteSessionStore, str(path))
    report = asyncio.run(
        asyncio.wait_for(
            check_conformance(SessionStoreCase(make=make, timeout_seconds=60.0)), 240.0
        )
    )
    assert report.ok, report.render()
    assert not report.not_observed, report.render()
    crash = next(f for f in report.findings if f.check == _CRASH)
    assert crash.status is CheckStatus.PASSED
    assert "trials" in crash.detail
    assert _run(make().list_sessions()) == ()
    assert _names(tmp_path) == {"runs.db"}


# Durability: a killed writer, a lock another process holds, a racing peer.


class _StallsAtCommit(sqlite3.Connection):
    """A connection whose COMMIT marks the file the test watches, then waits to be killed."""

    ready = ""

    def execute(self, sql: str, *args: Any) -> Any:
        if sql.strip().upper() == "COMMIT":
            Path(self.ready).touch()
            time.sleep(_CHILD_BOUND_S * 2)
        return super().execute(sql, *args)


def _stalling_connect(*args: Any, **kwargs: Any) -> Any:
    return _REAL_CONNECT(*args, factory=_StallsAtCommit, **kwargs)


def stall_mid_transaction(path: str, session_id: str, ready: str) -> None:
    """The child the killed-writer test starts: it dies inside its write transaction."""
    _StallsAtCommit.ready = ready
    store = SqliteSessionStore(path)
    with mock.patch.object(sqlite3, "connect", _stalling_connect):
        asyncio.run(
            store.append(
                session_id, commits(session_id, BATCH, 1), expected_position=BATCH
            )
        )


@pytest.mark.asyncio
async def test_a_writer_killed_mid_transaction_leaves_the_session_whole_and_a_peer_waits_typed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "runs.db"
    store = SqliteSessionStore(path)
    first = commits("s1", 0, 0)
    await store.append("s1", first, expected_position=0)
    ready = tmp_path / "ready-mark"
    child = multiprocessing.get_context("spawn").Process(
        target=stall_mid_transaction, args=(str(path), "s1", str(ready)), daemon=True
    )
    child.start()
    try:
        assert appeared(ready, _CHILD_BOUND_S), "the child never reached its commit"
        assert (tmp_path / "runs.db-wal").exists()
        monkeypatch.setattr(store_module, "_BUSY_TIMEOUT_S", 0.2)
        with pytest.raises(ConfigurationError, match="lock"):
            await store.append("s1", commits("s1", BATCH, 2), expected_position=BATCH)
    finally:
        _reaped(child)
    assert [r.to_dict() for r in await store.read("s1")] == [r.to_dict() for r in first]
    await store.append("s1", commits("s1", BATCH, 2), expected_position=BATCH)
    batches = []
    for record in await store.read("s1"):
        assert isinstance(record, Commit) and isinstance(record.content, Message)
        batches.append(dict(record.content.metadata)["batch"])
    assert batches == [0] * BATCH + [2] * BATCH
    assert _names(tmp_path) == {"runs.db", "ready-mark"}


def test_two_processes_racing_one_position_leave_one_whole_batch(
    tmp_path: Path,
) -> None:
    make = functools.partial(SqliteSessionStore, str(tmp_path / "runs.db"))
    ctx = multiprocessing.get_context("spawn")
    barrier = ctx.Barrier(2)
    outcomes = [tmp_path / f"outcome-{i}" for i in range(2)]
    racers = [
        ctx.Process(
            target=race_for_position,
            args=(make, "s1", i, barrier, str(outcomes[i])),
            daemon=True,
        )
        for i in range(2)
    ]
    for racer in racers:
        racer.start()
    try:
        for racer in racers:
            racer.join(timeout=_CHILD_BOUND_S)
            assert racer.exitcode == 0, "a racer did not end cleanly"
    finally:
        for racer in racers:
            _reaped(racer)
    results = [path.read_text(encoding="utf-8") for path in outcomes]
    assert sorted(results) == ["PositionConflict", "won"], results
    winner = results.index("won")
    back = _run(make().read("s1"))
    assert [dict(r.content.metadata)["batch"] for r in back] == [winner] * BATCH
    assert [r.position for r in back] == list(range(BATCH))


@pytest.mark.asyncio
async def test_a_stale_position_inserts_no_row(tmp_path: Path) -> None:
    store = SqliteSessionStore(tmp_path / "runs.db")
    first = commits("s1", 0, 0)
    await store.append("s1", first, expected_position=0)
    with pytest.raises(PositionConflict) as caught:
        await store.append("s1", commits("s1", 0, 1), expected_position=0)
    assert (caught.value.session_id, caught.value.expected, caught.value.actual) == (
        "s1",
        0,
        BATCH,
    )
    with contextlib.closing(sqlite3.connect(tmp_path / "runs.db")) as raw:
        assert raw.execute("select count(*) from records").fetchone() == (BATCH,)


# The rows on disk.


@pytest.mark.asyncio
async def test_a_planted_document_with_a_newer_format_version_is_refused_on_read(
    tmp_path: Path,
) -> None:
    path = tmp_path / "runs.db"
    store = SqliteSessionStore(path)
    await store.append("s1", commits("s1", 0, 0), expected_position=0)
    with contextlib.closing(sqlite3.connect(path)) as raw, raw:
        (document,) = raw.execute(
            "select document from records where position = ?", (BATCH - 1,)
        ).fetchone()
        planted = json.loads(document)
        planted["format_version"] = 2
        raw.execute(
            "update records set document = ? where position = ?",
            (json.dumps(planted), BATCH - 1),
        )
    with pytest.raises(ConfigurationError, match="newer"):
        await store.read("s1")
    with pytest.raises(ConfigurationError, match="newer"):
        await store.fork("s1", "s2", BATCH)
    assert await store.exists("s2") is False


@pytest.mark.asyncio
async def test_a_drop_of_more_positions_than_one_statement_binds_is_one_unit(
    tmp_path: Path,
) -> None:
    store = SqliteSessionStore(tmp_path / "runs.db")
    many = 1200
    session_id = "s1"
    records = tuple(
        replace(
            commits(session_id, start, start // BATCH)[i],
            boundary=start + i == many - 1,
        )
        for start in range(0, many, BATCH)
        for i in range(BATCH)
    )
    await store.append(session_id, records, expected_position=0)
    with pytest.raises(ConfigurationError):
        await store.drop(session_id, list(range(many)))
    assert len(await store.read(session_id)) == many
    await store.drop(session_id, list(range(many - 1)))
    back = await store.read(session_id)
    assert [r.position for r in back] == [many - 1]
    await store.append(session_id, commits(session_id, many, 0), expected_position=many)
    assert [r.position for r in await store.read(session_id)] == list(
        range(many - 1, many + BATCH)
    )


@pytest.mark.asyncio
async def test_no_wal_or_temp_file_is_left_once_every_call_has_closed(
    tmp_path: Path,
) -> None:
    path = tmp_path / "runs.db"
    store = SqliteSessionStore(path)
    await store.append("s1", commits("s1", 0, 0), expected_position=0)
    await store.append("s1", commits("s1", BATCH, 1), expected_position=BATCH)
    await store.fork("s1", "s2", BATCH)
    await store.drop("s1", [0, 1])
    await store.delete("s2")
    assert await store.search("batch 1") == ("s1",)
    assert await store.list_sessions() == ("s1",)
    assert _names(tmp_path) == {"runs.db"}
    with contextlib.closing(sqlite3.connect(path)) as raw:
        (mode,) = raw.execute("pragma journal_mode").fetchone()
    assert mode == "wal"
