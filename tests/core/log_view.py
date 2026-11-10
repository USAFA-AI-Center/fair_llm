# <NOT_REVIEWED>
# tests/core/log_view.py
"""Planners that render what a test plants, and the view of a set of stamped records.

TEXT and BLOCKS are planners that only render: a test plants steps and
observations in a log and reads them back as the turns it would once have
planted. TEXT renders a step as an assistant turn holding its thought or its
answer, and an observation as a user turn holding the tool's text, as a text
planner reads them. BLOCKS renders a batch as an assistant turn of one
ToolCallBlock per call, keyed by the provider's id or fairlib's, after its
thought when there is one, and an observation as a role "tool" turn answering
the call. Both render a final answer as an assistant turn of its text, with
its usage. step_of and observation_of build the records they render.

A test holding records from a trace or a bus, stamped with their session id
and positions, reads their view the way an adopter does: a store holds them
and a SessionLog opened on it folds them. The store's append takes a
contiguous batch with the boundary on its last record alone, so a placeholder
Status stands at each position the records skip and is dropped before the log
opens, as a purge would leave it, and the batch is restamped as one append;
the messages a view folds to read no boundary.
"""

from dataclasses import replace
from typing import Any, Mapping, Optional, Sequence, Tuple, Union, cast

from fairlib.conformance.partners import MinimalSessionStore
from fairlib.core.errors import ConfigurationError
from fairlib.core.interfaces.planner import AbstractPlanner
from fairlib.core.message import (
    Action,
    Block,
    FinalAnswer,
    Message,
    Observation,
    TextBlock,
    Thought,
    ToolCallBatch,
    ToolCallBlock,
)
from fairlib.core.session_log import SessionLog, TranscriptView
from fairlib.core.session_records import Commit, LogRecord, Status
from fairlib.core.types import ModelNeeds, SessionStatus, Taint


class TextRenderer(AbstractPlanner):
    """Renders a step as its text in an assistant turn, an observation as a user turn."""

    model_needs = ModelNeeds()

    async def aplan(
        self,
        messages: Sequence[Message],
        request: Optional[Message],
        *,
        step: int,
        generation_options: Mapping[str, Any],
    ) -> Union[ToolCallBatch, FinalAnswer]:
        raise ConfigurationError(f"{type(self).__name__} renders and never plans.")

    def render_step(self, step: Union[ToolCallBatch, FinalAnswer]) -> Message:
        if isinstance(step, FinalAnswer):
            return Message.assistant(step.text, usage=step.usage)
        return Message.assistant(step.thought.text, usage=step.usage)

    def render_observation(
        self, tool_name: str, observation: str, call_id: str
    ) -> Message:
        return Message.user(observation)


class BlockRenderer(TextRenderer):
    """Renders a batch as tool call blocks and an observation as the tool turn answering it."""

    def render_step(self, step: Union[ToolCallBatch, FinalAnswer]) -> Message:
        if isinstance(step, FinalAnswer):
            return Message.assistant(step.text, usage=step.usage)
        text: Tuple[Block, ...] = (
            (TextBlock(step.thought.text),) if step.thought.text else ()
        )
        calls = tuple(
            ToolCallBlock(
                action.provider_call_id or cast(str, action.call_id),
                action.tool_name,
                action.tool_input,
            )
            for action in step.actions
        )
        return Message("assistant", text + calls, usage=step.usage)

    def render_observation(
        self, tool_name: str, observation: str, call_id: str
    ) -> Message:
        return Message.tool_result(call_id, observation)


TEXT = TextRenderer()
BLOCKS = BlockRenderer()


def step_of(
    text: str = "",
    *call_ids: str,
    tool: str = "f",
    taint: Taint = Taint.UNKNOWN,
) -> Commit:
    """A step Commit: a final answer of text, or a batch under the thought text calling tool once per id."""
    if not call_ids:
        return Commit("step", FinalAnswer(text), taint=taint)
    actions = tuple(Action(tool, {}, call_id=call_id) for call_id in call_ids)
    return Commit(
        "step", ToolCallBatch(Thought(text), actions), call_ids=call_ids, taint=taint
    )


def observation_of(
    call_id: str, text: str = "", *, tool: str = "f", taint: Taint = Taint.UNKNOWN
) -> Commit:
    """The observation Commit of call_id, holding text, or "result of <id>" when text is empty."""
    return Commit(
        "observation",
        Observation(tool, text or f"result of {call_id}"),
        call_ids=(call_id,),
        taint=taint,
    )


async def view_of(
    records: Sequence[LogRecord], planner: AbstractPlanner
) -> Tuple[Message, ...]:
    """The messages a log holding exactly records, at their own positions, reads through planner."""
    return TranscriptView(await log_of(records), planner).messages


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
