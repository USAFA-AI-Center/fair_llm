# <REVIEWED_APPROVED>
# fairlib/core/session_store_checks.py
"""The checks every AbstractSessionStore makes, for a store to call.

A store calls checked_batch where an append's records enter it, checked_start
on the start of a read, checked_fork and checked_drop once it has read what it
holds and before it writes, checked_search on a search's arguments, and
search_text where it writes or compares the text a search reads. Each refusal
is a ConfigurationError, so a store that calls them refuses what the contract
refuses with nothing written and in one wording.
"""

from __future__ import annotations

import json
from typing import Collection, Optional, Sequence, Tuple, cast

from fairlib.core.errors import ConfigurationError
from fairlib.core.limits import exact_int, exact_isinstance, type_name
from fairlib.core.message import FinalAnswer, Message, Observation, ToolCallBatch
from fairlib.core.session_records import (
    SESSION_RECORD_TYPES,
    Commit,
    CommitContent,
    LogRecord,
    Status,
)


def checked_batch(
    records: Sequence[LogRecord], session_id: str, expected_position: int
) -> Tuple[LogRecord, ...]:
    """Return records as a tuple, or refuse them as one append to session_id.

    A store calls this before it compares expected_position with the
    session's next position, so a refused batch writes nothing.

    Raises:
        ConfigurationError: When expected_position is not a non-negative int,
            records is empty or holds anything but a session record, a record
            is not stamped with session_id and, in order, the positions from
            expected_position, or the boundary is not on the last record alone.
    """
    at = exact_int(expected_position, "An append's expected position")
    if exact_isinstance(records, (str, bytes)) or not exact_isinstance(
        records, (list, tuple)
    ):
        raise ConfigurationError(
            f"An append takes a list or tuple of session records; got "
            f"{type_name(records)}."
        )
    batch = tuple(records)
    for record in batch:
        if not exact_isinstance(record, SESSION_RECORD_TYPES):
            raise ConfigurationError(
                f"An append to {session_id!r} holds a {type_name(record)}, which "
                "is not a session record."
            )
    stamps = [(record.session_id, record.position) for record in batch]
    wanted = [(session_id, at + i) for i in range(len(batch))]
    if not batch or stamps != wanted:
        raise ConfigurationError(
            f"An append to {session_id!r} at {at} holds records stamped "
            f"{stamps}, not {wanted or 'at least one record'}."
        )
    flags = [record.boundary for record in batch]
    if flags != [False] * (len(batch) - 1) + [True]:
        marked = [at + i for i, flag in enumerate(flags) if flag]
        raise ConfigurationError(
            f"An append to {session_id!r} at {at} marks the boundary on "
            f"{len(marked)} of its {len(batch)} records, at {marked[:8]}"
            f"{' and on' if len(marked) > 8 else ''}; one append ends at its last "
            f"record, {at + len(batch) - 1}, and nowhere else."
        )
    return batch


def checked_start(start: object) -> int:
    """Return start, the position a read begins at, or refuse it.

    Raises:
        ConfigurationError: When start is not a non-negative int.
    """
    return exact_int(start, "A read start")


def checked_fork(
    session_id: str,
    new_id: str,
    position: object,
    *,
    held: Collection[int],
    target_held: bool,
) -> int:
    """Return position, or refuse the fork of session_id to new_id there.

    held is every position the source holds and target_held whether new_id
    holds any record; a store reads both before it calls this, and writes the
    copy only once it returns.

    Raises:
        ConfigurationError: When position is not an int of at least 1, the
            source holds nothing, new_id is already held, or the position
            before position is not one the source holds.
    """
    at = exact_int(position, "A fork position", minimum=1)
    if not held:
        raise ConfigurationError(
            f"A fork of {session_id!r} to {new_id!r} is refused: the source is not held."
        )
    if target_held:
        raise ConfigurationError(
            f"A fork of {session_id!r} to {new_id!r} is refused: {new_id!r} is "
            "already held."
        )
    if at - 1 not in held:
        raise ConfigurationError(
            f"A fork of {session_id!r} to {new_id!r} at {at} is refused: the "
            f"source does not hold position {at - 1}, so {at} is not one past a "
            "held position."
        )
    return at


def checked_drop(
    session_id: str, positions: Sequence[object], *, held: Collection[int]
) -> Tuple[int, ...]:
    """Return positions sorted, or refuse the drop of them from session_id.

    positions is the list or tuple of ints the store's drop takes; held is
    every position the session holds, which a store reads before it calls
    this, and it drops only once this returns.

    Raises:
        ConfigurationError: When positions is not a list or tuple, or a
            position is not a non-negative int, is not held, or is the
            session's last record.
    """
    if exact_isinstance(positions, (str, bytes)) or not exact_isinstance(
        positions, (list, tuple)
    ):
        raise ConfigurationError(
            f"A drop from {session_id!r} takes a list or tuple of positions; got "
            f"{type_name(positions)}."
        )
    wanted = sorted(
        {exact_int(position, "A dropped position") for position in positions}
    )
    kept = set(held)
    if not set(wanted) <= kept:
        raise ConfigurationError(
            f"A drop of {wanted} from {session_id!r} names a position not held: "
            f"{sorted(set(wanted) - kept)}."
        )
    if kept and max(kept) in wanted:
        raise ConfigurationError(
            f"A drop of {wanted} from {session_id!r} names the session's last "
            f"record, {max(kept)}, which stays."
        )
    return tuple(wanted)


def checked_search(query: object, limit: object) -> Tuple[str, Optional[int]]:
    """Return the query lower-cased with the limit, or refuse a search's arguments.

    The query comes back in the case search_text writes, so a store compares
    the two as they are; an empty query is returned, and matches nothing.

    Raises:
        ConfigurationError: When query is not a str, or limit is neither None
            nor a non-negative int.
    """
    if not exact_isinstance(query, str):
        raise ConfigurationError(
            f"A search query must be a str, not {type_name(query)}."
        )
    most = None if limit is None else exact_int(limit, "A search limit")
    return query.lower(), most


def _commit_text(content: CommitContent) -> str:
    """The words of a Commit's content, before they are lower-cased."""
    if exact_isinstance(content, Observation):
        return content.tool_output
    if exact_isinstance(content, FinalAnswer):
        return content.text
    if exact_isinstance(content, ToolCallBatch):
        parts = [content.thought.text]
        for action in content.actions:
            parts.append(action.tool_name)
            parts.append(json.dumps(action.to_dict()["tool_input"], ensure_ascii=False))
        return "\n".join(parts)
    return cast(Message, content).text


def search_text(record: LogRecord) -> str:
    """The text a search compares for one record, lower-cased.

    A user turn's or a correction's message text, a final answer's text, a
    tool step's thought with each call's tool name and its input written as
    JSON, an observation's text, a Status's metadata written as JSON, and
    nothing for any other record.
    """
    if exact_isinstance(record, Commit):
        return _commit_text(record.content).lower()
    if exact_isinstance(record, Status):
        return json.dumps(record.to_dict()["metadata"]).lower()
    return ""


__all__ = [
    "checked_batch",
    "checked_drop",
    "checked_fork",
    "checked_search",
    "checked_start",
    "search_text",
]
