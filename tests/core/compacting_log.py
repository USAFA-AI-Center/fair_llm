# <NOT_REVIEWED>
# tests/core/compacting_log.py
"""A session log with a compactor, driven the way an agent drives it.

A test of a compactor writes messages to the log, asks the compactor for one
change through SessionLog.compact, and reads the transcript through a planner
that renders what it planted, as SimpleAgent does at each step. commit_of
gives a message the Commit an outside caller's message takes: a user turn and
a correction commit as themselves; an observation as the Observation of the
call its result block answers, or of a fresh call id when it answers none, so
it reads where the orphan rule places it; an assistant turn holding tool calls
as the batch of those calls under their ids, and any other assistant turn as a
final answer of its text. No Commit holds a system turn.
"""

import uuid
from typing import Any, List, Optional

from fairlib.core.chat_model import ChatModel
from fairlib.core.event_bus import AgentEventBus
from fairlib.core.interfaces.compactor import Compactor
from fairlib.core.interfaces.planner import AbstractPlanner
from fairlib.core.message import (
    Action,
    FinalAnswer,
    Message,
    Observation,
    Provenance,
    TextBlock,
    Thought,
    ToolCallBatch,
    ToolCallBlock,
    ToolResultBlock,
)
from fairlib.core.session_log import SessionLog, TranscriptView
from fairlib.core.session_records import Commit
from fairlib.modules.memory.compactors import SummarizingCompactor, WindowCompactor
from tests.core.log_view import TEXT


def commit_of(message: Message) -> Commit:
    """The Commit that adds message as an outside caller hands it in."""
    if message.provenance is Provenance.OBSERVATION:
        result = next(
            (block for block in message.content if isinstance(block, ToolResultBlock)),
            None,
        )
        call_id = (result.tool_call_id if result else None) or uuid.uuid4().hex
        name = (result.name if result else None) or "f"
        return Commit(
            "observation", Observation(name, message.text), call_ids=(call_id,)
        )
    if message.role == "user":
        if message.provenance is Provenance.CORRECTION:
            return Commit("correction", message)
        return Commit("user", message)
    if message.role != "assistant":
        raise AssertionError(f"No Commit holds a {message.role} turn.")
    calls = [block for block in message.content if isinstance(block, ToolCallBlock)]
    if not calls:
        return Commit("step", FinalAnswer(message.text, usage=message.usage))
    thought = "".join(
        block.text for block in message.content if isinstance(block, TextBlock)
    )
    actions = tuple(
        Action(call.name, call.arguments, call_id=call.id) for call in calls
    )
    return Commit(
        "step",
        ToolCallBatch(Thought(thought), actions, usage=message.usage),
        call_ids=tuple(call.id for call in calls),
    )


class CompactingLog:
    """A SessionLog, the compactor that bounds its view, the planner it reads through, and the bus."""

    def __init__(
        self,
        compactor: Compactor,
        events: Optional[AgentEventBus] = None,
        *,
        planner: AbstractPlanner = TEXT,
    ) -> None:
        self.session_log = SessionLog()
        self.compactor = compactor
        self.planner = planner
        if events is not None:
            self.session_log.bind_event_bus(events)
            compactor.bind_event_bus(events)

    async def commit(self, message: Message) -> None:
        """Append message to the log as one Commit."""
        await self.session_log.append([commit_of(message)])

    async def read(self) -> List[Message]:
        """Ask the compactor for one change, then return the view."""
        await self.session_log.compact(
            self.compactor, TranscriptView(self.session_log, self.planner)
        )
        return self.view

    @property
    def view(self) -> List[Message]:
        """The view as it stands, a new list on every read."""
        return list(TranscriptView(self.session_log, self.planner).messages)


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
