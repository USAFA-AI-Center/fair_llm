# <REVIEWED_APPROVED>
# fairlib/core/interfaces/session_store.py
"""The durable store of a session's records."""

from __future__ import annotations

import abc
from typing import Optional, Sequence, Tuple

from fairlib.core.session_records import LogRecord


class AbstractSessionStore(abc.ABC):
    """A store holding each session's records by position, durably.

    An implementer persists each record's to_dict() document under its
    session id and position, and reads it back through record_from_dict,
    which refuses a document whose format version is newer than this build
    reads, typed. A session's next position is one past its last held
    record, or 0 with none held: positions are never reused, drop refuses the
    session's last record, and a fork's copy ends at the position before its
    own, so a reader takes a session's position from its last record. Every
    member is a coroutine; a call that blocks runs its work off the loop. A
    refusal is a FairlibError: PositionConflict for a stale expected_position,
    ConfigurationError otherwise. The checks every store makes are public
    functions a store may call: checked_batch, checked_start, checked_fork,
    checked_drop, checked_search and search_text.
    """

    @abc.abstractmethod
    async def append(
        self,
        session_id: str,
        records: Sequence[LogRecord],
        *,
        expected_position: int,
    ) -> None:
        """Write records as one unit, or nothing.

        When the session's next position is not expected_position, raise
        PositionConflict(session_id, expected_position, actual), writing nothing.
        The records arrive stamped with session_id and, in order, the positions
        from expected_position, the boundary on the last alone; as checked_batch
        refuses it, any other batch, or an expected_position that is not a
        non-negative int, is refused with ConfigurationError, nothing written.
        Write each to_dict() document so it reads back equal, keys in order.
        """

    @abc.abstractmethod
    async def read(self, session_id: str, *, start: int = 0) -> Tuple[LogRecord, ...]:
        """Return every held record whose position is at least start, in position order.

        Each record is read through record_from_dict. A session not held reads
        an empty tuple. A start that is not a non-negative int is refused with
        ConfigurationError, as checked_start refuses it.
        """

    @abc.abstractmethod
    async def fork(self, session_id: str, new_id: str, position: int) -> None:
        """Copy the source's records below position under new_id.

        Each copy carries new_id as its session_id and is otherwise unchanged,
        so the copy's next position is position. position is one past a
        position the source holds, so at least 1. Refuse, with
        ConfigurationError and nothing written, a source not held, a new_id
        already held, or any other position, as checked_fork refuses them.
        """

    @abc.abstractmethod
    async def exists(self, session_id: str) -> bool:
        """Whether at least one record is held under session_id."""

    @abc.abstractmethod
    async def delete(self, session_id: str) -> None:
        """Remove every record held under session_id; a session not held is not an error."""

    @abc.abstractmethod
    async def drop(self, session_id: str, positions: Sequence[int]) -> None:
        """Remove exactly the records at positions, as one unit or none.

        The positions arrive as a list or tuple of ints; as checked_drop
        refuses them, anything else (a set or a str among them), a position
        that is not a non-negative int, one not held, or the session's last
        record is refused with ConfigurationError, nothing written. The next
        position does not move, so an append after a drop follows the last
        record as before.
        """

    @abc.abstractmethod
    async def list_sessions(self) -> Tuple[str, ...]:
        """Return every session id with at least one record held, sorted."""

    @abc.abstractmethod
    async def search(
        self, query: str, *, limit: Optional[int] = None
    ) -> Tuple[str, ...]:
        """Return the ids, sorted, of the sessions whose records contain query.

        A session matches when a record's text, as search_text reads it,
        contains query (a Commit's words, a Status's metadata written as
        JSON), compared without regard to case. At
        most limit ids are returned when limit is not None. An empty query
        matches nothing; a query that is not a str, or a limit that is neither
        None nor a non-negative int, is refused with ConfigurationError, as
        checked_search refuses them.
        """


__all__ = ["AbstractSessionStore"]
