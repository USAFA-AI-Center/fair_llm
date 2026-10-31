# <NOT_REVIEWED>
"""The session log: the one writer of a session's records, and the folds over them.

The log is the state. SessionLog.append is the only write, and every change to
the view goes through it, so nothing else can disagree with the records. A read
is a pure fold: TranscriptView says what the model reads, and SessionLog.turn says
what each call of the last step is. Neither calls a model nor holds anything.
"""

import uuid
from dataclasses import dataclass, replace
from typing import Dict, List, Literal, Optional, Sequence, Set, Tuple, Union

from fairlib.core.errors import InvalidAgentInputError
from fairlib.core.event_bus import AgentEventBus
from fairlib.core.limits import exact_isinstance, type_name
from fairlib.core.message import Message, Provenance, ToolCallBlock, ToolResultBlock
from fairlib.core.session_records import (
    SESSION_RECORD_TYPES,
    Answered,
    Commit,
    InputRequest,
    LogRecord,
    Pending,
    PendingCall,
    Range,
    Reset,
    Rewound,
)

CallStateName = Literal[
    "settled", "paused", "answered", "not_dispatched", "may_have_started"
]


def _in_scope(records: Sequence[LogRecord]) -> Tuple[LogRecord, ...]:
    """Return the records the log stands on: Rewound and Reset move the scope.

    A Rewound returns to the scope as it stood at its position, which may hold
    records an earlier Rewound had left behind, so the scope at each position a
    Rewound names is kept as the walk passes it.

    Each kept scope and each Rewound copies the scope, so a log of many distinct
    rewinds over a long scope costs O(targets times scope) to read.
    """
    waiting = sorted(
        {record.to_position for record in records if isinstance(record, Rewound)},
        reverse=True,
    )
    kept: Dict[int, Tuple[LogRecord, ...]] = {}
    scope: List[LogRecord] = []
    for record in records:
        while waiting and waiting[-1] <= record.position:
            kept[waiting.pop()] = tuple(scope)
        if isinstance(record, Rewound):
            scope = list(kept[record.to_position])
        elif isinstance(record, Reset):
            scope = []
        else:
            scope.append(record)
    return tuple(scope)


def _items_after_ranges(
    scope: Sequence[LogRecord],
) -> List[Tuple[int, Union[Commit, Message]]]:
    """Return the commits and literal messages left once each Range has replaced its span."""
    items: List[Tuple[int, Union[Commit, Message]]] = []
    for record in scope:
        if isinstance(record, Commit):
            items.append((record.position, record))
        elif isinstance(record, Range):
            kept = [
                item
                for item in items
                if not record.from_position <= item[0] < record.to_position
            ]
            place = sum(1 for item in kept if item[0] < record.from_position)
            literal = [(record.from_position, message) for message in record.messages]
            items = kept[:place] + literal + kept[place:]
    return items


def _answered_call_id(message: Message) -> Optional[str]:
    """Return the call id a turn's result block answers; None when it holds none."""
    for block in message.content:
        if isinstance(block, ToolResultBlock):
            return block.tool_call_id
    return None


def _without_orphan_observations(messages: Sequence[Message]) -> Tuple[Message, ...]:
    """Leave out an observation whose call is not in the view.

    An observation holding a call id reads only when the assistant turn it
    follows, with nothing but observations between them, holds a call of that
    id. A text planner's action has no id, so an observation with no call id
    reads when it follows an assistant turn or an observation that reads.
    Commits already read whole, so this holds a Range's literal messages to the
    same rule.
    """
    kept: List[Message] = []
    calls: Optional[Set[str]] = None
    for message in messages:
        if message.provenance is Provenance.OBSERVATION:
            if calls is None:
                continue
            call_id = _answered_call_id(message)
            if call_id is not None and call_id not in calls:
                continue
        elif message.role == "assistant":
            calls = {
                block.id
                for block in message.content
                if isinstance(block, ToolCallBlock)
            }
        else:
            calls = None
        kept.append(message)
    return tuple(kept)


def _fold_messages(records: Sequence[LogRecord]) -> Tuple[Message, ...]:
    """Return the messages the records fold to.

    A step reads only when every call has an observation, and then with them in
    call order, wherever the log holds them. So a step with an unsettled call is
    not in the view, an observation never reads without its call, and a call
    never reads without its observation. The first observation of a call stands.
    """
    items = _items_after_ranges(_in_scope(records))
    observations: Dict[str, Commit] = {}
    for _, item in items:
        if isinstance(item, Commit) and item.kind == "observation":
            observations.setdefault(item.call_ids[0], item)
    messages: List[Message] = []
    for _, item in items:
        if isinstance(item, Message):
            messages.append(item)
        elif item.kind == "step":
            if all(call_id in observations for call_id in item.call_ids):
                messages.append(item.message)
                messages.extend(
                    observations[call_id].message for call_id in item.call_ids
                )
        elif item.kind != "observation":
            messages.append(item.message)
    return _without_orphan_observations(messages)


@dataclass(frozen=True)
class CallState:
    """What the records in scope say about one call of the last step.

    state is "settled" (it has an observation), "paused" (a request waits),
    "answered" (every request is answered and it has no observation yet),
    "not_dispatched" (a Pending names it with no requests) or "may_have_started"
    (no observation and no Pending entry, so the records cannot say more).
    unanswered holds the latest round's requests still waiting.
    """

    call_id: str
    state: CallStateName
    unanswered: Tuple[InputRequest, ...] = ()


@dataclass(frozen=True)
class TurnFold:
    """The last step in scope and the state of each of its calls."""

    step: Optional[Commit] = None
    calls: Tuple[CallState, ...] = ()

    @property
    def unfinished(self) -> bool:
        """Whether any call of the last step has not settled."""
        return any(call.state != "settled" for call in self.calls)

    @property
    def pending(self) -> Tuple[InputRequest, ...]:
        """The requests still waiting, in call order."""
        return tuple(request for call in self.calls for request in call.unanswered)


def _call_state(
    call_id: str,
    observed: Set[str],
    entries: Sequence[PendingCall],
    answered: Set[str],
) -> CallState:
    if call_id in observed:
        return CallState(call_id, "settled")
    if not entries:
        return CallState(call_id, "may_have_started")
    # An Ask's answers are the latest round's, so the latest entry says what waits.
    unanswered = tuple(
        request
        for request in entries[-1].requests
        if request.request_id not in answered
    )
    if unanswered:
        return CallState(call_id, "paused", unanswered)
    if any(entry.requests for entry in entries):
        return CallState(call_id, "answered")
    return CallState(call_id, "not_dispatched")


def _turn_fold(records: Sequence[LogRecord]) -> TurnFold:
    """Say what each call of the last step is, from the records in scope.

    A later user turn ends the turn, so the fold then holds no step. A Rewound or
    a Reset that puts a Pending out of scope puts what it says out of the fold,
    and a Rewound to a position with it in scope brings it back.
    """
    scope = _in_scope(records)
    last: Optional[int] = None
    for index, record in enumerate(scope):
        if isinstance(record, Commit) and record.kind in ("step", "user"):
            last = index
    if last is None:
        return TurnFold()
    step = scope[last]
    if not isinstance(step, Commit) or step.kind != "step":
        return TurnFold()
    answered = {record.request_id for record in scope if isinstance(record, Answered)}
    observed: Set[str] = set()
    entries: Dict[str, List[PendingCall]] = {}
    for record in scope[last + 1 :]:
        if isinstance(record, Commit) and record.kind == "observation":
            observed.add(record.call_ids[0])
        elif isinstance(record, Pending):
            for call in record.calls:
                entries.setdefault(call.call_id, []).append(call)
    calls = tuple(
        _call_state(call_id, observed, entries.get(call_id, ()), answered)
        for call_id in step.call_ids
    )
    return TurnFold(step, calls)


class SessionLog:
    """One session's records, held in this process, under a minted id.

    append is the only write, and every change to the view goes through it. An
    append is one atomic write, so one turn's records go in one append, and its
    last record is the boundary rewind may return to.

    Every record is published on the bus an agent binds when it takes the log. A
    log no agent holds has no bus, so its records reach no subscriber.

    An append's cost follows what it appends, whatever the log already holds, but
    for a Range, which folds to find the turn it may cover.
    """

    def __init__(self) -> None:
        self._session_id = uuid.uuid4().hex
        self._records: List[LogRecord] = []
        self._bus: Optional[AgentEventBus] = None
        # What append checks against, held as records enter so it never walks them.
        self._boundaries: Set[int] = {0}
        self._step_call_ids: Set[str] = set()

    @property
    def session_id(self) -> str:
        """The id every record of this log carries."""
        return self._session_id

    @property
    def records(self) -> Tuple[LogRecord, ...]:
        """Every record, in order, read with no planner."""
        return tuple(self._records)

    @property
    def position(self) -> int:
        """The position the next record takes, a value a caller holds for rewind."""
        return self._records[-1].position + 1 if self._records else 0

    @property
    def turn(self) -> TurnFold:
        """The last step in scope and what each of its calls is, read with no run."""
        return _turn_fold(self._records)

    @property
    def pending(self) -> Tuple[InputRequest, ...]:
        """What a paused run waits on, read with no run."""
        return self.turn.pending

    def bind_event_bus(self, bus: AgentEventBus) -> None:
        """Publish every later record on bus, in place of any bus bound before."""
        self._bus = bus

    async def append(self, records: Sequence[LogRecord]) -> None:
        """Write records as one atomic append, and publish each after the write.

        Each record is stamped with this log's id and its position, and the last
        is marked as the boundary. A refused record leaves the log as it stood.

        Raises:
            InvalidAgentInputError: When records is not a list or tuple, holds
                anything but a session record, holds a Rewound to a position that
                is not an append boundary, holds a Range over an unfinished step,
                or holds a step reusing a call id of any step already in the log.
            ConfigurationError: When a Range reaches past its own position.
        """
        stamped = self._stamped(records)
        self._write(stamped)
        if self._bus is not None:
            for record in stamped:
                self._bus.emit(record)

    async def rewind(self, position: int) -> None:
        """Return the view to where it was when the log stood at position.

        position is a value position returned, an append boundary, and earlier
        records stay in records. A paused turn in scope there comes back.

        Raises:
            InvalidAgentInputError: When position is not an append boundary.
            ConfigurationError: When position is not an int from 0.
        """
        await self.append([Rewound(position)])

    async def reset(self) -> None:
        """Empty the view. Earlier records stay in records."""
        await self.append([Reset()])

    def _stamped(self, records: Sequence[LogRecord]) -> List[LogRecord]:
        if not exact_isinstance(records, (list, tuple)):
            raise InvalidAgentInputError(
                f"append takes a list or tuple of records; got {type_name(records)}."
            )
        start = self.position
        step_call_ids: Set[str] = set()
        last = len(records) - 1
        stamped: List[LogRecord] = []
        for offset, record in enumerate(records):
            if not exact_isinstance(record, SESSION_RECORD_TYPES):
                raise InvalidAgentInputError(
                    f"append was given {type_name(record)}, not a session record."
                )
            if (
                isinstance(record, Rewound)
                and record.to_position not in self._boundaries
            ):
                raise InvalidAgentInputError(
                    f"rewind takes an append boundary, a value position returned; "
                    f"{record.to_position} is not one."
                )
            if isinstance(record, Commit) and record.kind == "step":
                self._refuse_a_reused_call_id(record, step_call_ids)
                step_call_ids.update(record.call_ids)
            entry = replace(
                record,
                session_id=self._session_id,
                position=start + offset,
                boundary=offset == last,
            )
            if isinstance(entry, Range):
                self._refuse_a_range_over_an_unfinished_step(entry, stamped)
            stamped.append(entry)
        return stamped

    def _refuse_a_reused_call_id(self, step: Commit, earlier: Set[str]) -> None:
        """Hold the whole log to one id per call, in scope or not.

        A rewind or a reset does not free an id: a call out of scope may have
        run, and a tool dedupes on its id. A rewind brings a stored step back with
        no second record, so a second step under an id is a different call.
        """
        for call_id in step.call_ids:
            if call_id in self._step_call_ids or call_id in earlier:
                raise InvalidAgentInputError(
                    f"A step reuses the call id {call_id!r}, which a step in this "
                    "log already holds. Two different calls never share an id."
                )

    def _refuse_a_range_over_an_unfinished_step(
        self, entry: Range, stamped: Sequence[LogRecord]
    ) -> None:
        fold = _turn_fold([*self._records, *stamped])
        if (
            fold.unfinished
            and fold.step is not None
            and entry.to_position > fold.step.position
        ):
            raise InvalidAgentInputError(
                f"A Range to {entry.to_position} covers the unfinished step at "
                f"{fold.step.position}. Settle the step or rewind first."
            )

    def _write(self, stamped: Sequence[LogRecord]) -> None:
        """Hold one append's records. The one place records enter the log."""
        self._records.extend(stamped)
        for record in stamped:
            if record.boundary:
                self._boundaries.add(record.position + 1)
            if isinstance(record, Commit) and record.kind == "step":
                self._step_call_ids.update(record.call_ids)


class TranscriptView:
    """The messages a session's records fold to, read with no model call.

    It holds nothing, so each read folds the log's records as they stand and
    returns a tuple no reader can change the log through.
    """

    def __init__(self, session_log: SessionLog) -> None:
        self._session_log = session_log

    @property
    def messages(self) -> Tuple[Message, ...]:
        """The view now."""
        return _fold_messages(self._session_log.records)
