# <NOT_REVIEWED>
"""The view a set of stamped records folds to, read through a log opened on a store.

A test holding records from a trace or a bus, stamped with their session id and
positions, reads their view the way an adopter does: a store holds them and a
SessionLog opened on it folds them. The store's append takes a contiguous
batch with the boundary on its last record alone, so a placeholder Status
stands at each position the records skip and is dropped before the log opens,
as a purge would leave it, and the batch is restamped as one append; the
messages a view folds to read no boundary.
"""

from dataclasses import replace
from typing import Sequence, Tuple

from fairlib.conformance.partners import MinimalSessionStore
from fairlib.core.message import Message
from fairlib.core.session_log import SessionLog, TranscriptView
from fairlib.core.session_records import LogRecord, Status
from fairlib.core.types import SessionStatus


async def view_of(records: Sequence[LogRecord]) -> Tuple[Message, ...]:
    """The messages a log holding exactly records, at their own positions, reads."""
    return TranscriptView(await log_of(records)).messages


async def log_of(records: Sequence[LogRecord]) -> SessionLog:
    """A log opened on a store holding exactly records, at their own positions."""
    if not records:
        return await SessionLog.open(MinimalSessionStore(), "empty")
    held = {record.position: record for record in records}
    session_id = records[0].session_id
    last = max(held)
    batch = [
        replace(
            held.get(position)
            or Status(SessionStatus.RUNNING, session_id=session_id, position=position),
            boundary=position == last,
        )
        for position in range(last + 1)
    ]
    store = MinimalSessionStore()
    await store.append(session_id, batch, expected_position=0)
    gaps = [position for position in range(last + 1) if position not in held]
    if gaps:
        await store.drop(session_id, gaps)
    return await SessionLog.open(store, session_id)
