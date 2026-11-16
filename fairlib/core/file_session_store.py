# <REVIEWED_APPROVED>
# fairlib/core/file_session_store.py
"""A session store keeping each session as one JSON file in a directory."""

from __future__ import annotations

import asyncio
import json
from dataclasses import replace
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

from fairlib.core.errors import ConfigurationError, PositionConflict
from fairlib.core.interfaces.session_store import AbstractSessionStore
from fairlib.core.limits import exact_isinstance, type_name
from fairlib.core.persistence import (
    checked_storage_id,
    fsync_directory,
    is_storage_id,
    read_json_document,
    strict_json_data,
    write_text_atomic,
)
from fairlib.core.posix_file_lock import PosixFileLock
from fairlib.core.session_records import LogRecord, record_from_dict
from fairlib.core.session_store_checks import (
    checked_batch,
    checked_drop,
    checked_fork,
    checked_search,
    checked_start,
    search_text,
)

__all__ = ["FileSessionStore"]

# The lock every writer of a directory holds, and how long one waits for a peer.
_LOCK_NAME = ".sessions.lock"
_LOCK_TIMEOUT_S = 10.0
_LOCK_RETRY_S = 0.02
_SUFFIX = ".json"


class FileSessionStore(AbstractSessionStore):
    """Each session's records in one JSON file, <directory>/<session id>.json.

    The file holds the list of the records' to_dict() documents in position
    order, and every write (an append, a fork, a drop, a delete) rewrites the
    whole file: a temporary file in the directory is written, fsynced and
    renamed over the old one, so a crash at any moment leaves the previous
    document whole, and the directory is fsynced once the lock is released.
    Each write therefore costs the whole session, so an append is O(n) in the
    records held: for a long session, SqliteSessionStore is the store. The
    writers of one directory serialize on a flock at <directory>/.sessions.lock,
    held across read, compare and rename; a wait of 10 s for another process
    is refused with ConfigurationError, nothing written. A read takes no lock,
    since the rename is atomic. A session id is 1 to 128 characters of A-Z,
    a-z, 0-9, underscore, dot and hyphen, not starting with a dot, so it names
    a file; any other id is refused with ConfigurationError by every member.
    The directory is made by the first write; the constructor touches nothing.
    """

    def __init__(self, directory: str | Path) -> None:
        if not exact_isinstance(directory, (str, Path)):
            raise ConfigurationError(
                "FileSessionStore directory must be a str or a Path; "
                f"got {type_name(directory)}"
            )
        self._directory = Path(directory)
        if "\0" in str(self._directory):
            raise ConfigurationError(
                "FileSessionStore directory must be a path without a NUL byte."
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

    # Each member's work, on a worker thread. A writer holds the flock from the
    # read through the rename and syncs the directory after releasing it.

    def _file(self, session_id: object) -> Path:
        checked = checked_storage_id(session_id, what="A session id")
        return self._directory / f"{checked}{_SUFFIX}"

    def _lock(self) -> PosixFileLock:
        return PosixFileLock(
            self._directory / _LOCK_NAME,
            timeout_s=_LOCK_TIMEOUT_S,
            retry_s=_LOCK_RETRY_S,
            busy_message=(
                f"could not lock the session directory {self._directory} "
                f"within {_LOCK_TIMEOUT_S:.2f}s"
            ),
        )

    def _load(self, path: Path) -> Tuple[LogRecord, ...]:
        """The records a session file holds, or none when there is no file."""
        if not path.exists():
            return ()
        data = read_json_document(path, what="A session document")
        if not exact_isinstance(data, list) or not data:
            raise ConfigurationError(
                f"A session document {path} must be a list of at least one record."
            )
        records: List[LogRecord] = []
        for document in data:
            if not exact_isinstance(document, dict):
                raise ConfigurationError(
                    f"A session document {path} holds a {type_name(document)} "
                    "where a record was expected."
                )
            record = record_from_dict(document)
            if records and record.position <= records[-1].position:
                raise ConfigurationError(
                    f"A session document {path} holds position {record.position} "
                    f"after {records[-1].position}; positions must rise."
                )
            records.append(record)
        return tuple(records)

    def _write(self, path: Path, records: Sequence[LogRecord]) -> None:
        documents = strict_json_data(
            [record.to_dict() for record in records], what="A session document"
        )
        write_text_atomic(path, json.dumps(documents), sync_directory=False)

    def _append_now(
        self, session_id: str, records: Sequence[LogRecord], expected_position: int
    ) -> None:
        path = self._file(session_id)
        batch = checked_batch(records, session_id, expected_position)
        with self._lock():
            held = self._load(path)
            actual = _next_position(held)
            if actual != expected_position:
                raise PositionConflict(session_id, expected_position, actual)
            self._write(path, (*held, *batch))
        fsync_directory(self._directory)

    def _exists_now(self, session_id: str) -> bool:
        return self._file(session_id).is_file()

    def _read_now(self, session_id: str, start: int) -> Tuple[LogRecord, ...]:
        path = self._file(session_id)
        first = checked_start(start)
        held = self._load(path)
        return tuple(record for record in held if record.position >= first)

    def _fork_now(self, session_id: str, new_id: str, position: int) -> None:
        source = self._file(session_id)
        target = self._file(new_id)
        with self._lock():
            held = self._load(source)
            at = checked_fork(
                session_id,
                new_id,
                position,
                held=_positions(held),
                target_held=target.exists(),
            )
            self._write(
                target,
                [
                    replace(record, session_id=new_id)
                    for record in held
                    if record.position < at
                ],
            )
        fsync_directory(self._directory)

    def _delete_now(self, session_id: str) -> None:
        path = self._file(session_id)
        with self._lock():
            path.unlink(missing_ok=True)
        fsync_directory(self._directory)

    def _drop_now(self, session_id: str, positions: Sequence[int]) -> None:
        path = self._file(session_id)
        with self._lock():
            held = self._load(path)
            wanted = checked_drop(session_id, positions, held=_positions(held))
            if wanted:
                self._write(
                    path, [record for record in held if record.position not in wanted]
                )
        fsync_directory(self._directory)

    def _list_now(self) -> Tuple[str, ...]:
        if not self._directory.is_dir():
            return ()
        return tuple(
            sorted(
                path.stem
                for path in self._directory.iterdir()
                if path.suffix == _SUFFIX
                and is_storage_id(path.stem)
                and path.is_file()
            )
        )

    def _search_now(self, query: str, limit: Optional[int]) -> Tuple[str, ...]:
        needle, most = checked_search(query, limit)
        found: List[str] = []
        for session_id in self._list_now():
            if most is not None and len(found) >= most:
                break
            if needle and any(
                needle in search_text(record)
                for record in self._load(self._file(session_id))
            ):
                found.append(session_id)
        return tuple(found)


def _next_position(held: Sequence[LogRecord]) -> int:
    return held[-1].position + 1 if held else 0


def _positions(held: Sequence[LogRecord]) -> set:
    return {record.position for record in held}
