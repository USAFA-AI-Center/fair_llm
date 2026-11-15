# <REVIEWED_APPROVED>
# fairlib/core/interfaces/compactor.py
"""The contract of a compactor: what a session's view reads in place of a span of it."""

from __future__ import annotations

import abc
from typing import TYPE_CHECKING, Optional

from fairlib.core.session_records import Compaction

if TYPE_CHECKING:
    from fairlib.core.event_bus import AgentEventBus
    from fairlib.core.session_log import TranscriptView


class Compactor(abc.ABC):
    """Decides what a session's view reads in place of a span of its groups.

    SessionLog.compact asks compact for one change and records it as one
    Range named by id, so an implementer reads the view, never writes the log
    and never sees a store. A Compaction spans whole groups of view.groups. A
    group marked request or pinned in the span reads whole, in its order,
    after the replacement, unless the replacement carries its messages as the
    same objects, in order, to place them itself; a group carried in part
    reads whole, once, after the replacement. A tool's result in the
    replacement keeps its OBSERVATION provenance. Anything else is refused:
    the log records nothing and publishes CompactionFailedEvent, as it does
    when compact raises. The log, not the compactor, publishes every
    compaction event.
    """

    @property
    @abc.abstractmethod
    def id(self) -> str:
        """A non-empty str naming this compactor on Range.compactor_id and its events.

        Keep it the same across runs.
        """

    @abc.abstractmethod
    async def compact(self, view: TranscriptView) -> Optional[Compaction]:
        """Return one Compaction of view, or None when nothing should change.

        Read view only. Raise to decline: the log records nothing and
        publishes CompactionFailedEvent naming the error. An agent asks once
        per step, so a compactor needing more makes the next change on its
        next call.
        """

    def bind_event_bus(self, events: Optional[AgentEventBus]) -> None:
        """Route this compactor's own events to events; None detaches them.

        It replaces any bus bound before and does no I/O. A model call it makes
        in a run reaches that run's bus without it, so it never binds a bus to a
        model. A compactor that emits nothing keeps this default, which does
        nothing.
        """
