# <NOT_REVIEWED>
"""A session log with a compactor, driven the way an agent drives it.

A test of a compactor writes messages to the log, asks the compactor for one
change through SessionLog.compact, and reads the transcript, as SimpleAgent
does at each step. commit gives a message the Commit an outside caller's
message takes: an observation, a correction and a user turn commit as
themselves, under a fresh call id for an observation, and any other message
as a step naming no call.
"""

import uuid
from typing import Any, List, Optional

from fairlib.core.chat_model import ChatModel
from fairlib.core.event_bus import AgentEventBus
from fairlib.core.interfaces.compactor import Compactor
from fairlib.core.message import Message, Provenance
from fairlib.core.session_log import SessionLog, TranscriptView
from fairlib.core.session_records import Commit
from fairlib.modules.memory.compactors import SummarizingCompactor, WindowCompactor


def commit_of(message: Message) -> Commit:
    """The Commit that adds message as an outside caller hands it in."""
    if message.provenance is Provenance.OBSERVATION:
        return Commit("observation", message, call_ids=(uuid.uuid4().hex,))
    if message.role == "user":
        if message.provenance is Provenance.CORRECTION:
            return Commit("correction", message)
        return Commit("user", message)
    return Commit("step", message)


class CompactingLog:
    """A SessionLog, the compactor that bounds its view, and the bus both publish on."""

    def __init__(
        self, compactor: Compactor, events: Optional[AgentEventBus] = None
    ) -> None:
        self.session_log = SessionLog()
        self.compactor = compactor
        if events is not None:
            self.session_log.bind_event_bus(events)
            compactor.bind_event_bus(events)

    async def commit(self, message: Message) -> None:
        """Append message to the log as one Commit."""
        await self.session_log.append([commit_of(message)])

    async def read(self) -> List[Message]:
        """Ask the compactor for one change, then return the view."""
        await self.session_log.compact(self.compactor, TranscriptView(self.session_log))
        return self.view

    @property
    def view(self) -> List[Message]:
        """The view as it stands, a new list on every read."""
        return list(TranscriptView(self.session_log).messages)


def summarizing_log(
    llm: ChatModel,
    *args: Any,
    events: Optional[AgentEventBus] = None,
    **keywords: Any,
) -> CompactingLog:
    """A CompactingLog over a SummarizingCompactor built from the same arguments."""
    return CompactingLog(SummarizingCompactor(llm, *args, **keywords), events)


def window_log(max_size: int) -> CompactingLog:
    """A CompactingLog over a WindowCompactor of max_size."""
    return CompactingLog(WindowCompactor(max_size))
