# <REVIEWED_APPROVED>
# fairlib/core/sqlite_session_store.py
"""A session store keeping every session's records as rows of one SQLite file."""

from __future__ import annotations

import asyncio
import json
import sqlite3
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Generator, List, Optional, Sequence, Tuple

from fairlib.core.errors import ConfigurationError, PositionConflict
from fairlib.core.interfaces.session_store import AbstractSessionStore
from fairlib.core.limits import exact_isinstance, exception_text, type_name
from fairlib.core.persistence import checked_storage_id, strict_json_data
from fairlib.core.session_records import LogRecord, record_from_dict
from fairlib.core.session_store_checks import (
    checked_batch,
    checked_drop,
    checked_fork,
    checked_search,
    checked_start,
    search_text,
)

__all__ = ["SqliteSessionStore"]

# How long a call waits for another process's write transaction to end, and
# how often it looks again while the first call on a file races a peer's.
_BUSY_TIMEOUT_S = 10.0
_RETRY_S = 0.01
# The primary result codes SQLite answers while another connection holds a lock.
_BUSY_CODES = (sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED)
# The positions one delete statement names; a larger drop runs several in one transaction.
_BIND_LIMIT = 500
_SCHEMA = """
create table if not exists records (
    session_id text not null,
    position integer not null,
    text text not null,
    document text not null,
    primary key (session_id, position)
) without rowid
"""


class SqliteSessionStore(AbstractSessionStore):
    """Every session's records as rows of one SQLite database file.

    A row holds one record's to_dict() document as JSON text, keyed by session
    id and position, beside the text search_text reads (a Commit's words, a
    Status's metadata as JSON, lower-cased). The database runs in WAL mode with
    synchronous full, so a committed append survives a crash and a reader never
    waits for a writer. Each call opens one connection on a worker thread and
    closes it when the call ends, so the connection's -wal and -shm side files
    are removed with the last close; an append, a fork and a drop each run as
    one transaction begun immediately, so a stale expected_position inserts no
    row and raises PositionConflict, and a batch is in the file whole or not at
    all. A call that waits 10 s for another process's write transaction is
    refused with ConfigurationError, nothing written. An append costs one
    fsync, whatever the session holds, so this is the store for a long session.
    A session id is 1 to 128 characters of A-Z, a-z, 0-9, underscore, dot and
    hyphen, not starting with a dot, the same alphabet as FileSessionStore, so
    a session moves between the two; any other id is refused with
    ConfigurationError by every member. The file and its table are made by the
    first call; the constructor touches nothing.
    """

    def __init__(self, path: str | Path) -> None:
        if not exact_isinstance(path, (str, Path)):
            raise ConfigurationError(
                f"SqliteSessionStore path must be a str or a Path; got {type_name(path)}"
            )
        self._path = Path(path)
        if not self._path.name or "\0" in str(self._path):
            raise ConfigurationError(
                "SqliteSessionStore path must name a file, without a NUL byte."
            )

    async def append(
        self,
        session_id: str,
        records: Sequence[LogRecord],
        *,
        expected_position: int,
    ) -> None:
        await asyncio.to_thread(
            self._append_now, session_id, records, expected_position
        )

    async def read(self, session_id: str, *, start: int = 0) -> Tuple[LogRecord, ...]:
        return await asyncio.to_thread(self._read_now, session_id, start)

    async def fork(self, session_id: str, new_id: str, position: int) -> None:
        await asyncio.to_thread(self._fork_now, session_id, new_id, position)

    async def exists(self, session_id: str) -> bool:
        return await asyncio.to_thread(self._exists_now, session_id)

    async def delete(self, session_id: str) -> None:
        await asyncio.to_thread(self._delete_now, session_id)

    async def drop(self, session_id: str, positions: Sequence[int]) -> None:
        await asyncio.to_thread(self._drop_now, session_id, positions)

    async def list_sessions(self) -> Tuple[str, ...]:
        return await asyncio.to_thread(self._list_now)

    async def search(
        self, query: str, *, limit: Optional[int] = None
    ) -> Tuple[str, ...]:
        return await asyncio.to_thread(self._search_now, query, limit)

    # Each member's work, on a worker thread, over a connection of its own.

    @contextmanager
    def _connection(self) -> Generator[sqlite3.Connection, None, None]:
        """One connection for one call; a transaction left open is rolled back on exit."""
        try:
            connection = sqlite3.connect(
                self._path, timeout=_BUSY_TIMEOUT_S, isolation_level=None
            )
        except sqlite3.Error as exc:
            raise ConfigurationError(
                f"Could not open the session database {self._path}: "
                f"{exception_text(exc)}"
            ) from exc
        try:
            _prepared(connection)
            yield connection
        except sqlite3.Error as exc:
            raise ConfigurationError(
                f"The session database {self._path} refused a call: "
                f"{exception_text(exc)}"
            ) from exc
        finally:
            try:
                if connection.in_transaction:
                    connection.execute("ROLLBACK")
            finally:
                connection.close()

    def _append_now(
        self, session_id: str, records: Sequence[LogRecord], expected_position: int
    ) -> None:
        checked = _checked_id(session_id)
        rows = _rows(records, checked, expected_position)
        with self._connection() as connection:
            connection.execute("BEGIN IMMEDIATE")
            actual = _next_position(connection, checked)
            if actual != expected_position:
                raise PositionConflict(checked, expected_position, actual)
            connection.executemany(
                "insert into records (session_id, position, text, document) "
                "values (?, ?, ?, ?)",
                rows,
            )
            connection.execute("COMMIT")

    def _read_now(self, session_id: str, start: int) -> Tuple[LogRecord, ...]:
        checked = _checked_id(session_id)
        first = checked_start(start)
        with self._connection() as connection:
            found = connection.execute(
                "select document from records where session_id = ? and position >= ? "
                "order by position",
                (checked, first),
            ).fetchall()
        return tuple(_record(document) for (document,) in found)

    def _fork_now(self, session_id: str, new_id: str, position: int) -> None:
        source = _checked_id(session_id)
        target = _checked_id(new_id)
        with self._connection() as connection:
            connection.execute("BEGIN IMMEDIATE")
            at = checked_fork(
                source,
                target,
                position,
                held=_held_positions(connection, source),
                target_held=bool(_held_positions(connection, target)),
            )
            copied = connection.execute(
                "select position, text, document from records "
                "where session_id = ? and position < ? order by position",
                (source, at),
            ).fetchall()
            rows = [
                (target, held_at, text, _renamed(document, target))
                for held_at, text, document in copied
            ]
            connection.executemany(
                "insert into records (session_id, position, text, document) "
                "values (?, ?, ?, ?)",
                rows,
            )
            connection.execute("COMMIT")

    def _exists_now(self, session_id: str) -> bool:
        checked = _checked_id(session_id)
        with self._connection() as connection:
            return bool(_held_positions(connection, checked))

    def _delete_now(self, session_id: str) -> None:
        checked = _checked_id(session_id)
        with self._connection() as connection:
            connection.execute("BEGIN IMMEDIATE")
            connection.execute("delete from records where session_id = ?", (checked,))
            connection.execute("COMMIT")

    def _drop_now(self, session_id: str, positions: Sequence[int]) -> None:
        checked = _checked_id(session_id)
        with self._connection() as connection:
            connection.execute("BEGIN IMMEDIATE")
            wanted = checked_drop(
                checked, positions, held=_held_positions(connection, checked)
            )
            for first in range(0, len(wanted), _BIND_LIMIT):
                chunk = wanted[first : first + _BIND_LIMIT]
                marks = ", ".join("?" for _ in chunk)
                connection.execute(
                    f"delete from records where session_id = ? and position in ({marks})",
                    (checked, *chunk),
                )
            connection.execute("COMMIT")

    def _list_now(self) -> Tuple[str, ...]:
        with self._connection() as connection:
            found = connection.execute(
                "select distinct session_id from records order by session_id"
            ).fetchall()
        return tuple(session_id for (session_id,) in found)

    def _search_now(self, query: str, limit: Optional[int]) -> Tuple[str, ...]:
        needle, most = checked_search(query, limit)
        if not needle:
            return ()
        with self._connection() as connection:
            found = connection.execute(
                "select distinct session_id from records where instr(text, ?) > 0 "
                "order by session_id limit ?",
                (needle, -1 if most is None else most),
            ).fetchall()
        return tuple(session_id for (session_id,) in found)


def _prepared(connection: sqlite3.Connection) -> None:
    """Put the connection in WAL mode with full sync and make the table.

    The first call on a new file makes the file, switches it to WAL and
    writes the schema, and two processes doing so at once contend for the
    rollback-mode locks, where SQLite answers busy at once rather than invoke
    the busy handler (its deadlock rule for a reader turning writer); the
    loser looks again until the busy timeout runs out. Every later call finds
    the mode and the table in place and writes nothing here.
    """
    deadline = time.monotonic() + _BUSY_TIMEOUT_S
    while True:
        try:
            connection.execute("pragma journal_mode=wal")
            connection.execute("pragma synchronous=full")
            connection.execute(_SCHEMA)
            return
        except sqlite3.OperationalError as exc:
            busy = exc.sqlite_errorcode & 0xFF in _BUSY_CODES
            if not busy or time.monotonic() >= deadline:
                raise
            time.sleep(_RETRY_S)


def _checked_id(session_id: object) -> str:
    return checked_storage_id(session_id, what="A session id")


def _next_position(connection: sqlite3.Connection, session_id: str) -> int:
    (last,) = connection.execute(
        "select max(position) from records where session_id = ?", (session_id,)
    ).fetchone()
    return 0 if last is None else last + 1


def _held_positions(connection: sqlite3.Connection, session_id: str) -> set:
    found = connection.execute(
        "select position from records where session_id = ?", (session_id,)
    ).fetchall()
    return {position for (position,) in found}


def _rows(
    records: Sequence[LogRecord], session_id: str, expected_position: int
) -> List[Tuple[str, int, str, str]]:
    """The rows of one append, when checked_batch passes the batch."""
    rows = []
    for record in checked_batch(records, session_id, expected_position):
        document = strict_json_data(record.to_dict(), what="A session record")
        rows.append(
            (session_id, record.position, search_text(record), json.dumps(document))
        )
    return rows


def _document(text: str) -> dict:
    """The stored JSON text as the object it holds, refused typed otherwise."""
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ConfigurationError(
            f"A stored record is not JSON: {exception_text(exc)}"
        ) from exc
    if not exact_isinstance(data, dict):
        raise ConfigurationError(
            f"A stored record is a {type_name(data)}, not an object."
        )
    return data


def _record(text: str) -> LogRecord:
    return record_from_dict(_document(text))


def _renamed(text: str, session_id: str) -> str:
    """The stored document under another session id, its other keys in their order."""
    document = _document(text)
    record_from_dict(document)
    document["session_id"] = session_id
    return json.dumps(document)
