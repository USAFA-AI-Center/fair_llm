# <REVIEWED_APPROVED>
# fairlib/core/session_log.py
"""The session log: the one writer of a session's records, and the folds over them.

The log is the state. SessionLog.append is the only write, and every change to
the view goes through it, so nothing else can disagree with the records. A read
is a pure fold: TranscriptView says what the model reads, each stored step and
observation rendered by the planner it names, and SessionLog.turn says what
each call of the last step is. Neither calls a model.
"""

import asyncio
import uuid
from dataclasses import dataclass, replace
from typing import (
    Awaitable,
    Callable,
    Dict,
    List,
    Literal,
    Optional,
    Sequence,
    Set,
    Tuple,
    Union,
    cast,
)

from fairlib.core.errors import (
    ConfigurationError,
    FairlibError,
    InvalidAgentInputError,
    PauseRefused,
    PositionConflict,
)
from fairlib.core.event_bus import AgentEventBus
from fairlib.core.events import (
    CompactionFailedEvent,
    FairlibEvent,
    MemorySummarizedEvent,
)
from fairlib.core.interfaces.compactor import Compactor
from fairlib.core.interfaces.planner import AbstractPlanner
from fairlib.core.interfaces.session_store import AbstractSessionStore
from fairlib.core.limits import (
    checked,
    exact_isinstance,
    exception_text,
    exception_type_name,
    type_name,
)
from fairlib.core.message import (
    FinalAnswer,
    Message,
    Observation,
    Provenance,
    ToolCallBatch,
    ToolCallBlock,
    ToolResultBlock,
    current_request_index,
    tool_turn_violation,
)
from fairlib.core.persistence import plain_containers
from fairlib.core.session_records import (
    SESSION_RECORD_TYPES,
    Answered,
    CallResume,
    Commit,
    Compaction,
    InputRequest,
    InputResponse,
    LogRecord,
    Pending,
    PendingCall,
    Range,
    RangeCause,
    Reset,
    Rewound,
    RunState,
    Status,
)
from fairlib.core.types import SessionStatus, Taint

CallStateName = Literal[
    "settled", "paused", "answered", "not_dispatched", "may_have_started"
]

# The correction a run commits before its user turn when the request before it
# ended after a settled step with no final answer.
_UNANSWERED_REQUEST_NOTE = (
    "The previous request ended without an answer. The next message is a new request."
)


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


_Item = Tuple[int, Union[Commit, Message], Taint]


def _items_after_ranges(
    scope: Sequence[LogRecord],
) -> Tuple[List[_Item], List[Range]]:
    """Return what is left once each Range has replaced its span, and the Ranges in effect.

    Each item is a commit or a Range's literal message, with its position and
    taint; a literal message reads the taint of its Range. A Range is in effect
    until a later Range covers its from_position, so one whose span no later
    Range covers still counts when it left no message.
    """
    items: List[_Item] = []
    ranges: List[Range] = []
    for record in scope:
        if isinstance(record, Commit):
            items.append((record.position, record, record.taint))
        elif isinstance(record, Range):
            low, high = record.from_position, record.to_position
            kept = [item for item in items if not low <= item[0] < high]
            ranges = [
                effect for effect in ranges if not low <= effect.from_position < high
            ]
            ranges.append(record)
            place = sum(1 for item in kept if item[0] < low)
            literal: List[_Item] = [
                (low, message, record.taint) for message in record.messages
            ]
            items = kept[:place] + literal + kept[place:]
    return items, ranges


def _records_the_view_reads(records: Sequence[LogRecord]) -> Tuple[LogRecord, ...]:
    """Return the records of the scope the view still reads, in log order.

    Those are the commits no Range in effect covers, the Ranges in effect, and
    the Status, Pending and Answered records; Rewound and Reset have done their
    work on the scope. Folding them reads the view and the taint the whole log
    reads, and so does folding them with any records appended after them but a
    Rewound or a Reset, since each record keeps its log position.
    """
    scope = _in_scope(records)
    items, ranges = _items_after_ranges(scope)
    read = {id(item) for _, item, _ in items if isinstance(item, Commit)}
    read.update(id(effect) for effect in ranges)
    return tuple(
        record
        for record in scope
        if not isinstance(record, (Commit, Range)) or id(record) in read
    )


def _answered_call_id(message: Message) -> Optional[str]:
    """Return the call id a turn's result block answers; None when it holds none."""
    for block in message.content:
        if isinstance(block, ToolResultBlock):
            return block.tool_call_id
    return None


def _is_observation(message: Message) -> bool:
    """Whether message is a tool's result: by its provenance, its role "tool" or a result block."""
    return (
        message.provenance is Provenance.OBSERVATION
        or message.role == "tool"
        or any(isinstance(block, ToolResultBlock) for block in message.content)
    )


def _introduces(note: Message, following: Message) -> bool:
    """Whether note is a correction that opens the request following it."""
    return (
        note.provenance is Provenance.CORRECTION
        and following.role == "user"
        and following.provenance is None
        and not _is_observation(following)
    )


@dataclass
class _Group:
    """An atomic group of the view, which a Range takes or leaves whole.

    A group is a step with its observations, a summary exchange, or one other
    turn, with the corrections that follow it. positions holds the log position
    each message reads from; a Range's literal messages read from its
    from_position. taint is the strongest taint of the records its messages
    read from. opens marks a correction that opens the turn after it, which
    joins it.
    """

    messages: List[Message]
    positions: List[int]
    summary: bool = False
    taint: Taint = Taint.CLEAN
    opens: bool = False


def _answers(group: _Group, observation: Message) -> bool:
    """Whether observation reads after group: its call is the group's last call turn.

    The group ends in an assistant turn followed by observations only, and when
    the observation names a call id that turn holds a call of that id. A text
    planner's action has no id, so an observation naming none reads after any
    assistant turn.
    """
    for message in reversed(group.messages):
        if _is_observation(message):
            continue
        if message.role != "assistant":
            return False
        call_id = _answered_call_id(observation)
        return call_id is None or any(
            isinstance(block, ToolCallBlock) and block.id == call_id
            for block in message.content
        )
    return False


def _join(group: _Group, position: int, message: Message, taint: Taint) -> None:
    group.messages.append(message)
    group.positions.append(position)
    group.taint = max(group.taint, taint)


def _place(
    groups: List[_Group],
    position: int,
    message: Message,
    taint: Taint = Taint.CLEAN,
    *,
    opens: bool = False,
) -> None:
    """Place one message the records do not pair, under the one orphan rule.

    An observation, by its provenance, its role or its result block, joins the
    group whose call it answers and is left out when there is none. A
    correction joins the group before it, or opens the turn after it when
    opens says it introduces that turn. A summary exchange reads as one group.
    Any other message is a group of its own. A group takes the taint of a
    message it takes when that is stronger.
    """
    last = groups[-1] if groups else None
    if _is_observation(message):
        if last is not None and not last.opens and _answers(last, message):
            _join(last, position, message, taint)
        return
    if opens:
        groups.append(_Group([message], [position], taint=taint, opens=True))
        return
    if last is not None and last.opens:
        _join(last, position, message, taint)
        last.opens = False
        return
    if last is not None and message.provenance is Provenance.CORRECTION:
        _join(last, position, message, taint)
        return
    summary = message.provenance is Provenance.SUMMARY
    if summary and last is not None and last.summary:
        _join(last, position, message, taint)
        return
    groups.append(_Group([message], [position], summary, taint))


def _readable_at(messages: Sequence[Message]) -> List[int]:
    """Return the indices of the messages the view reads, an orphan's left out."""
    groups: List[_Group] = []
    for index, message in enumerate(messages):
        following = messages[index + 1] if index + 1 < len(messages) else None
        opens = following is not None and _introduces(message, following)
        _place(groups, index, message, opens=opens)
    return [index for group in groups for index in group.positions]


def _readable(messages: Sequence[Message]) -> List[Message]:
    """Return messages as the view reads them: an orphaned observation left out."""
    return [messages[index] for index in _readable_at(messages)]


@dataclass(frozen=True)
class _Scope:
    """What a log's records fold to before any planner renders them.

    items and ranges are what is left once each Range has replaced its span,
    and the Ranges in effect. wire_ids maps the call id of every action a step
    of the log holds, in the view or not, to the id its observation is
    rendered under: the provider's id when the action has one, else fairlib's.
    """

    items: List[_Item]
    ranges: List[Range]
    wire_ids: Dict[str, str]


def _scope_of(records: Sequence[LogRecord]) -> _Scope:
    """Fold records to their _Scope."""
    items, ranges = _items_after_ranges(_in_scope(records))
    wire_ids: Dict[str, str] = {}
    for record in records:
        if isinstance(record, Commit) and exact_isinstance(
            record.content, ToolCallBatch
        ):
            for action in cast(ToolCallBatch, record.content).actions:
                call_id = cast(str, action.call_id)
                wire_ids[call_id] = action.provider_call_id or call_id
    return _Scope(items, ranges, wire_ids)


@dataclass(frozen=True)
class _Folded:
    """One fold of a log: what is left after the Ranges, its groups, and the Ranges in effect."""

    items: List[_Item]
    groups: List[_Group]
    ranges: List[Range]


def _plain_step(
    step: Union[ToolCallBatch, FinalAnswer],
) -> Union[ToolCallBatch, FinalAnswer]:
    """A copy of step as the log holds it: no raw_text, tool inputs as plain dicts and lists."""
    if not exact_isinstance(step, ToolCallBatch):
        return replace(step, raw_text=None)
    batch = cast(ToolCallBatch, step)
    return replace(
        batch,
        raw_text=None,
        actions=tuple(
            replace(
                action,
                tool_input=plain_containers(
                    action.tool_input, what="A stored action's tool_input"
                ),
            )
            for action in batch.actions
        ),
    )


def _rendered_turn(
    planner: AbstractPlanner, member: str, render: Callable[[], object]
) -> Message:
    """What render returns, refused typed unless a Message, as is any raise not a fairlib error."""
    try:
        turn = render()
    except Exception as exc:  # a planner is a plugin; its raise is typed by name
        if exact_isinstance(exc, FairlibError):
            raise
        raise ConfigurationError(
            f"{type_name(planner)}.{member} raised {exception_type_name(exc)}: "
            f"{exception_text(exc)}"
        ) from None
    if not exact_isinstance(turn, Message):
        raise ConfigurationError(
            f"{type_name(planner)}.{member} returned {type_name(turn)}; it "
            "must return a Message."
        )
    return cast(Message, turn)


def rendered_step(
    planner: AbstractPlanner, step: Union[ToolCallBatch, FinalAnswer]
) -> Message:
    """The turn planner renders step as, the step handed over as the log holds it.

    The agent's commit and every read of a view render through this, so a
    step renders alike wherever it is read.

    Raises:
        ConfigurationError: When render_step returns anything but a Message,
            or raises anything but a fairlib error, naming the planner.
        FairlibError: What render_step raises of that family, as raised.
    """
    return _rendered_turn(
        planner, "render_step", lambda: planner.render_step(_plain_step(step))
    )


def rendered_observation(
    planner: AbstractPlanner, observation: Observation, call_id: str
) -> Message:
    """Render one call's observation through planner, media last, unchecked.

    The agent's commit and every read of a view render through this, and
    checked_observation then checks and stamps the turn. The observation's
    MediaBlocks follow the blocks the planner returned.

    Raises:
        ConfigurationError: When render_observation returns anything but a
            Message, or raises anything but a fairlib error, naming the
            planner.
        FairlibError: What render_observation raises of that family, as
            raised.
    """
    turn = _rendered_turn(
        planner,
        "render_observation",
        lambda: planner.render_observation(
            observation.tool_name, observation.tool_output, call_id
        ),
    )
    if not observation.media:
        return turn
    return replace(turn, content=(*turn.content, *observation.media))


def checked_planner(value: object, owner: str) -> AbstractPlanner:
    """Return value when its real type is an AbstractPlanner; a taker of a planner runs this first.

    Raises:
        ConfigurationError: When it is not, naming owner and the type got.
    """
    return checked(
        value,
        AbstractPlanner,
        owner,
        " A planner subclasses AbstractPlanner and implements aplan, render_step"
        " and render_observation.",
    )


def checked_observation(
    planner: AbstractPlanner, step_turn: Optional[Message], observation: Message
) -> Message:
    """Return the observation planner rendered, stamped, when it has a shape a model reads.

    The accepted shapes are a role "user" Message, and a role "tool" Message
    that answers a tool_calls entry of step_turn, the rendered turn of its
    step, as tool_turn_violation states. With no step_turn, for an
    observation whose step the view does not read, a role "tool" one reads
    only where a turn before it holds its call. The returned copy holds
    Provenance.OBSERVATION, so a planner has no provenance to write.

    Raises:
        ConfigurationError: Naming the planner class and the rule, when the
            observation has any other shape.
    """
    planner_name = type_name(planner)
    message = observation
    if message.role == "user":
        return replace(message, provenance=Provenance.OBSERVATION)
    if message.role == "tool":
        if step_turn is not None:
            violation = tool_turn_violation([step_turn, message])
            if violation is not None:
                raise ConfigurationError(
                    f"{planner_name}.render_observation returned a role "
                    f"'tool' observation that breaks the tool-turn rule: {violation}."
                )
        return replace(message, provenance=Provenance.OBSERVATION)
    role = message.role
    shown = repr(role) if type(role) is str else type_name(role)
    raise ConfigurationError(
        f"{planner_name}.render_observation returned a role "
        f"{shown} observation; an observation is a role 'user' "
        "turn, or a keyed role 'tool' turn on a model that declares tool_results."
    )


def _observation_turn(
    planner: AbstractPlanner,
    commit: Commit,
    scope: _Scope,
    step_turn: Optional[Message],
) -> Message:
    """The turn planner renders an observation Commit as, checked and stamped."""
    call_id = commit.call_ids[0]
    rendered = rendered_observation(
        planner,
        cast(Observation, commit.content),
        scope.wire_ids.get(call_id, call_id),
    )
    return checked_observation(planner, step_turn, rendered)


def _fold_all(scope: _Scope, planner: AbstractPlanner) -> _Folded:
    """Fold a log's scope to its groups, in order, rendered by planner.

    A step reads only when every call has an observation, and then with them in
    call order, wherever the log holds them, so a step with an unsettled call is
    not in the view and the first observation of a call stands. planner
    renders each step and observation the view reads; a user turn, a
    correction and a Range's literal messages read as stored. An observation
    whose call id names no step in the view, and a Range's literal messages,
    are placed by the one orphan rule (_place), so an observation whose call
    is not in the view is left out, whichever compactor made the view. A
    correction appended just before a user turn, in the same append, opens
    that turn; a literal correction opens the request literal after it.
    """
    items, ranges = scope.items, scope.ranges
    step_call_ids = {
        call_id
        for _, item, _ in items
        if isinstance(item, Commit) and item.kind == "step"
        for call_id in item.call_ids
    }
    observations: Dict[str, Commit] = {}
    for _, item, _ in items:
        if (
            isinstance(item, Commit)
            and item.kind == "observation"
            and item.call_ids[0] in step_call_ids
        ):
            observations.setdefault(item.call_ids[0], item)
    groups: List[_Group] = []
    for index, (position, item, taint) in enumerate(items):
        following = items[index + 1][1] if index + 1 < len(items) else None
        if isinstance(item, Message):
            opens = (
                isinstance(following, Message)
                and items[index + 1][0] == position
                and _introduces(item, following)
            )
            _place(groups, position, item, taint, opens=opens)
        elif item.kind == "step" and item.call_ids:
            if all(call_id in observations for call_id in item.call_ids):
                answers = [observations[call_id] for call_id in item.call_ids]
                turn = rendered_step(
                    planner, cast(Union[ToolCallBatch, FinalAnswer], item.content)
                )
                groups.append(
                    _Group(
                        [
                            turn,
                            *(
                                _observation_turn(planner, answer, scope, turn)
                                for answer in answers
                            ),
                        ],
                        [position, *(answer.position for answer in answers)],
                        taint=max(taint, *(answer.taint for answer in answers)),
                    )
                )
        elif item.kind != "observation" or item.call_ids[0] not in step_call_ids:
            opens = (
                item.kind == "correction"
                and not item.boundary
                and isinstance(following, Commit)
                and following.kind == "user"
                and following.position == position + 1
            )
            if item.kind == "step":
                message = rendered_step(
                    planner, cast(Union[ToolCallBatch, FinalAnswer], item.content)
                )
            elif item.kind == "observation":
                message = _observation_turn(planner, item, scope, None)
            else:
                message = cast(Message, item.content)
            _place(groups, position, message, taint, opens=opens)
    return _Folded(items, groups, ranges)


def _strongest(groups: Sequence[_Group], ranges: Sequence[Range]) -> Taint:
    """The strongest taint of the groups and the Ranges in effect, CLEAN when none."""
    return max(
        (*(group.taint for group in groups), *(effect.taint for effect in ranges)),
        default=Taint.CLEAN,
    )


def _request_group(groups: Sequence[_Group]) -> Optional[int]:
    """Return the index of the group holding the request of the turn in progress."""
    at = current_request_index(
        [message for group in groups for message in group.messages]
    )
    if at is None:
        return None
    for index, group in enumerate(groups):
        if at < len(group.messages):
            return index
        at -= len(group.messages)
    return None


def _same(group: _Group, messages: Sequence[Message], at: int) -> bool:
    """Whether messages hold group's messages, the same objects, from index at."""
    end = at + len(group.messages)
    return end <= len(messages) and all(
        kept is given for kept, given in zip(group.messages, messages[at:end])
    )


def _rewrite(
    records: Sequence[LogRecord],
    folded: _Folded,
    messages: Sequence[Message],
    cause: RangeCause,
    compactor_id: Optional[str] = None,
) -> Optional[Range]:
    """Return the Range that makes the view read messages, or None when it does.

    The groups messages keeps unchanged at the head and at the tail, the same
    objects, stay as they are; the Range covers every group between them whole
    and holds the rest of messages literally, but for an orphan the view would
    leave out, so the log never stores one a later Range could put back in the
    view. A group that shares a position with a covered one is covered too and
    its messages written again, so a Range never takes part of a group. A Range
    that covers a group reaches back over the earlier Ranges in effect that the
    view reads nothing of before it, and so replaces them: however many trims
    a log holds, the Ranges in effect stay few.

    The Range takes the strongest taint of the groups and the Ranges in effect
    it covers, so a summary or a trim never lowers the view's taint. folded
    is the fold of records the messages were read from.
    """
    groups, ranges = folded.groups, folded.ranges
    head, taken = 0, 0
    while head < len(groups) and _same(groups[head], messages, taken):
        taken += len(groups[head].messages)
        head += 1
    tail, left = len(groups), len(messages)
    while tail > head:
        at = left - len(groups[tail - 1].messages)
        if at < taken or not _same(groups[tail - 1], messages, at):
            break
        tail -= 1
        left = at
    readable = set(_readable_at(messages))
    if head == tail and not readable.intersection(range(taken, left)):
        return None
    end = max(
        (position + 1 for group in groups for position in group.positions),
        default=_scope_end(records),
    )
    while True:
        covered = [p for group in groups[head:tail] for p in group.positions]
        if covered:
            low, high = min(covered), max(covered) + 1
        else:
            low = min(groups[tail].positions) if tail < len(groups) else end
            high = low
        if head and max(groups[head - 1].positions) >= low:
            head -= 1
            taken -= len(groups[head].messages)
        elif tail < len(groups) and min(groups[tail].positions) < high:
            left += len(groups[tail].messages)
            tail += 1
        else:
            break
    if covered:
        low = _reach_back(
            folded, low, max(groups[head - 1].positions) + 1 if head else 0
        )
    literal = tuple(messages[i] for i in range(taken, left) if i in readable)
    taint = _strongest(
        groups[head:tail],
        [effect for effect in ranges if low <= effect.from_position < high],
    )
    return Range(low, high, cause, literal, compactor_id, taint=taint)


def _reach_back(folded: _Folded, low: int, floor: int) -> int:
    """Return where a Range starting at low may start instead, reaching back to floor at most.

    It reaches the earliest Range in effect with nothing the fold still holds
    between it and low, so it covers only what the view no longer reads.
    """
    for position, _, _ in folded.items:
        if floor <= position < low:
            floor = position + 1
    return min(
        (
            effect.from_position
            for effect in folded.ranges
            if floor <= effect.from_position < low
        ),
        default=low,
    )


def _pinned(group: _Group) -> bool:
    """Whether the group holds a message whose importance is pinned."""
    return any(message.importance == "pinned" for message in group.messages)


def _carries(messages: Sequence[Message], kept: Sequence[Message]) -> bool:
    """Whether messages hold every message of kept, the same objects, in their order."""
    at = 0
    for message in kept:
        while at < len(messages) and messages[at] is not message:
            at += 1
        if at == len(messages):
            return False
        at += 1
    return True


def _kept(groups: Sequence[_Group], compaction: Compaction) -> List[Message]:
    """The request and pinned groups of the span that compaction's messages do not carry.

    Each is whole and in its order. A group the messages carry, the same
    objects in order, is placed by them.
    """
    request = _request_group(groups)
    return [
        message
        for index in range(compaction.start, compaction.stop)
        if (index == request or _pinned(groups[index]))
        and not _carries(compaction.messages, groups[index].messages)
        for message in groups[index].messages
    ]


def _compactor_id(compactor: Compactor) -> str:
    """Read compactor.id, refusing one that is not a non-empty str.

    Raises:
        ConfigurationError: When reading the id raises or gives anything but
            a non-empty str.
    """
    try:
        name = compactor.id
    except Exception as exc:  # a plugin's property, rendered by name
        raise ConfigurationError(
            f"Reading the compactor's id raised {exception_type_name(exc)}: "
            f"{exception_text(exc)}"
        ) from None
    if not exact_isinstance(name, str) or not name:
        raise ConfigurationError(
            f"A compactor's id must be a non-empty str; got {type_name(name)}."
        )
    return name


def _scope_end(records: Sequence[LogRecord]) -> int:
    """The position after the last record, where an empty view's Range starts."""
    return records[-1].position + 1 if records else 0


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
    """The last step in scope, the state of each of its calls, and the run state saved after it.

    run_state is the RunState of the latest Pending after the step, written
    when a tool step settled or the run paused, None with none.
    """

    step: Optional[Commit] = None
    calls: Tuple[CallState, ...] = ()
    run_state: Optional[RunState] = None

    @property
    def unfinished(self) -> bool:
        """Whether any call of the last step has not settled."""
        return any(call.state != "settled" for call in self.calls)

    @property
    def answered(self) -> bool:
        """Whether the last step in scope is a final answer: a step with no call ids.

        False with no step, so a user turn after a final answer reads False again.
        """
        return self.step is not None and not self.step.call_ids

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


def _last_step(
    scope: Sequence[LogRecord],
) -> Tuple[Optional[Commit], Sequence[LogRecord]]:
    """The last step of the scope's turn and the records after it, or None and nothing."""
    last: Optional[int] = None
    for index, record in enumerate(scope):
        if isinstance(record, Commit) and record.kind in ("step", "user"):
            last = index
    if last is None:
        return None, ()
    step = scope[last]
    if not isinstance(step, Commit) or step.kind != "step":
        return None, ()
    return step, scope[last + 1 :]


def _entries(after: Sequence[LogRecord]) -> Dict[str, List[PendingCall]]:
    """Each call id's Pending entries, oldest first."""
    entries: Dict[str, List[PendingCall]] = {}
    for record in after:
        if isinstance(record, Pending):
            for call in record.calls:
                entries.setdefault(call.call_id, []).append(call)
    return entries


def _turn_fold(records: Sequence[LogRecord]) -> TurnFold:
    """Say what each call of the last step is, from the records in scope.

    A later user turn ends the turn, so the fold then holds no step. A Rewound or
    a Reset that puts a Pending out of scope puts what it says out of the fold,
    and a Rewound to a position with it in scope brings it back.
    """
    scope = _in_scope(records)
    step, after = _last_step(scope)
    if step is None:
        return TurnFold()
    answered = {record.request_id for record in scope if isinstance(record, Answered)}
    observed = {
        record.call_ids[0]
        for record in after
        if isinstance(record, Commit) and record.kind == "observation"
    }
    entries = _entries(after)
    calls = tuple(
        _call_state(call_id, observed, entries.get(call_id, ()), answered)
        for call_id in step.call_ids
    )
    saved = [record.run_state for record in after if isinstance(record, Pending)]
    return TurnFold(step, calls, saved[-1] if saved else None)


def _last_request(
    records: Sequence[LogRecord], boundaries: Set[int]
) -> Optional[Tuple[Optional[int], bool]]:
    """Fold SessionLog.last_request from records, read by position, and the log's append boundaries.

    Each record is read by its own position, so a log a purge left gaps in
    folds as it did before them; the append a user turn belongs to starts at
    the last boundary at or below it.
    """
    target: Optional[int] = None
    scope = _in_scope(records)
    while True:
        users = [
            index
            for index, record in enumerate(scope)
            if isinstance(record, Commit) and record.kind == "user"
        ]
        if not users:
            return None if target is None else (target, False)
        later = [
            record for record in scope[users[-1] + 1 :] if isinstance(record, Commit)
        ]
        if any(commit.kind != "correction" for commit in later):
            break
        position = scope[users[-1]].position
        start = max(boundary for boundary in boundaries if boundary <= position)
        group = [record for record in records if start <= record.position < position]
        if not any(isinstance(record, Status) for record in group):
            return target, False
        target = start
        scope = _in_scope([record for record in records if record.position < start])
    steps = [commit for commit in later if commit.kind == "step"]
    if not steps or not steps[-1].call_ids:
        return target, False
    observed = {commit.call_ids[0] for commit in later if commit.kind == "observation"}
    return target, all(call_id in observed for call_id in steps[-1].call_ids)


def _first_answers(records: Sequence[LogRecord]) -> Dict[str, InputResponse]:
    """The first answer to each request id among records."""
    given: Dict[str, InputResponse] = {}
    for record in records:
        if isinstance(record, Answered):
            given.setdefault(record.request_id, record.response)
    return given


def _answered_of(
    requests: Sequence[InputRequest], given: Dict[str, InputResponse], origin: str
) -> Tuple[InputResponse, ...]:
    """The answers given to those of requests that origin asked, in their order."""
    return tuple(
        given[r.request_id]
        for r in requests
        if r.origin == origin and r.request_id in given
    )


async def _store_then(write: Awaitable[None], then: Callable[[], None]) -> None:
    """Await a store's write, then make the change in this process.

    A store's write may finish after the awaiting task is cancelled, as one run
    in a thread does. On a cancel the write is still awaited to its end, and
    then runs when the store wrote, before the cancel goes on, so the log and
    its bus never fall behind the store. A refusal is raised as it comes,
    except under a cancel, which it does not replace.
    """
    task = asyncio.ensure_future(write)
    try:
        await asyncio.shield(task)
    except asyncio.CancelledError:
        while not task.done():
            try:
                await asyncio.wait({task})
            except asyncio.CancelledError:
                continue
        if not task.cancelled() and task.exception() is None:
            then()
        raise
    then()


class SessionLog:
    """One session's records, in this process under a minted id or over a store.

    SessionLog() holds its records in this process. A log opened with open
    holds the records a store has under a session id and writes the store
    first on every append, so a second log opened on the same store and id
    reads the same records; a store is the only way records outlive the
    process. append is the only write, and every change to the view goes
    through it. An append is one atomic write, so one turn's records go in one
    append, and its last record is the boundary rewind may return to.

    Every record is published on the bus an agent binds when it takes the log. A
    log no agent holds has no bus, so its records reach no subscriber.

    An append costs what it appends, whatever the log already holds, except a
    Range: it folds the records to find the step it may cover, so it costs what
    the log holds, as every read of the view does.
    """

    def __init__(self) -> None:
        self._session_id = uuid.uuid4().hex
        self._store: Optional[AbstractSessionStore] = None
        self._records: List[LogRecord] = []
        self._bus: Optional[AgentEventBus] = None
        # What append checks against, held as records enter so it never walks them.
        self._boundaries: Set[int] = {0}
        self._step_call_ids: Set[str] = set()
        # The positions below position no record holds: dropped by a purge, or
        # absent from what a store read back.
        self._dropped: Set[int] = set()
        # The fold of the records no planner reads, kept until the next write
        # or drop; a view renders from it, and its identity tells a view when
        # what it rendered is stale.
        self._scope: Optional[_Scope] = None

    @classmethod
    async def open(cls, store: AbstractSessionStore, session_id: str) -> "SessionLog":
        """Return a log over the records store holds under session_id, bound to it.

        The log holds the store's records as they stand and its position is one
        past the last of them; a session the store does not hold opens empty.
        Every later append writes the store first, with the position the log
        expects, and a conflict leaves the log as it stood. A record whose
        format version is newer than this build reads is refused by the store,
        typed, as record_from_dict refuses it.

        Raises:
            ConfigurationError: When store is not an AbstractSessionStore,
                session_id is not a non-empty str, the store refuses a
                record it holds, or its read answers anything but a tuple.
        """
        checked(store, AbstractSessionStore, "SessionLog.open")
        if not exact_isinstance(session_id, str) or not session_id:
            raise ConfigurationError(
                f"SessionLog.open takes a non-empty str session id; got "
                f"{type_name(session_id)}."
            )
        log = cls()
        log._session_id = session_id
        log._store = store
        records = checked(
            await store.read(session_id),
            tuple,
            "SessionLog.open",
            f" It is what {type_name(store)}.read answered.",
        )
        log._write(records)
        log._dropped = set(range(log.position)) - {r.position for r in records}
        return log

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

    @property
    def last_status(self) -> Optional[Status]:
        """The last Status record in scope, None with none: the record status reads.

        Its metadata is the session's, the marks a host wrote with it.
        """
        for record in reversed(_in_scope(self._records)):
            if isinstance(record, Status):
                return record
        return None

    @property
    def status(self) -> SessionStatus:
        """Where the session stands: PAUSED while pending holds a request, else last_status's status, IDLE with none.

        No Status record holds PAUSED: the fold says a run paused, so a paused
        session reads apart from a crashed one, whose last Status says running.
        """
        if self.pending:
            return SessionStatus.PAUSED
        last = self.last_status
        return last.status if last is not None else SessionStatus.IDLE

    def answered(self, responses: Sequence[InputResponse]) -> Tuple[Answered, ...]:
        """Return an Answered for each response the unfinished turn has no answer to yet.

        Nothing is written. The same answer again is dropped. A custom agent
        that pauses appends what this returns, and passes it to resume_map.

        Raises:
            PauseRefused: When the log has nothing unfinished, a response names
                no request of the turn, or conflicts with an answer given or
                given beside it, or two answers to one call's latest requests
                carry different arguments.
            ConfigurationError: When responses is not a list or tuple of
                InputResponse.
        """
        scope = _in_scope(self._records)
        _, after = _last_step(scope)
        if not self.turn.unfinished:
            raise PauseRefused(
                "The log has nothing unfinished to answer; session_log.pending "
                "says what waits."
            )
        if not exact_isinstance(responses, (list, tuple)):
            raise ConfigurationError(
                f"answered takes a list or tuple of InputResponse; got "
                f"{type_name(responses)}."
            )
        entries = _entries(after)
        known = {
            r.request_id for held in entries.values() for e in held for r in e.requests
        }
        given = _first_answers(scope)
        new: List[Answered] = []
        for response in responses:
            if not exact_isinstance(response, InputResponse):
                raise ConfigurationError(
                    f"answered takes InputResponse values; got {type_name(response)}."
                )
            if response.request_id not in known:
                raise PauseRefused(
                    f"No request of the turn has the id {response.request_id!r}."
                )
            earlier = given.get(response.request_id)
            if earlier is None:
                given[response.request_id] = response
                new.append(Answered(response))
            elif earlier != response:
                raise PauseRefused(
                    f"The request {response.request_id!r} has another answer."
                )
        for call_id, held in entries.items():
            rewrites = [
                given[r.request_id].arguments
                for r in held[-1].requests
                if r.origin == "authorizer"
                and r.request_id in given
                and given[r.request_id].arguments is not None
            ]
            if any(rewrite != rewrites[0] for rewrite in rewrites):
                raise PauseRefused(
                    f"Two answers on the call {call_id!r} carry different arguments."
                )
        return tuple(new)

    def resume_map(self, answers: Sequence[Answered] = ()) -> Dict[str, CallResume]:
        """Return the CallResume of each unsettled call a Pending names, for ToolExecutor.run(resume=).

        answers are read beside the Answered records in scope, the first answer
        to a request standing. An Ask's answers are its latest round's, and a
        tool's own are every answer to its requests so far, with the state of
        its latest entry. A call no Pending names may have started, and has none.
        """
        scope = _in_scope(self._records)
        given = _first_answers([*scope, *answers])
        entries = _entries(_last_step(scope)[1])
        plan: Dict[str, CallResume] = {}
        for call in self.turn.calls:
            held = entries.get(call.call_id)
            if call.state == "settled" or not held:
                continue
            latest = held[-1]
            asked = [r for e in held for r in e.requests if r.origin == "tool"]
            plan[call.call_id] = CallResume(
                decision=latest.decision,
                policy=_answered_of(latest.requests, given, "authorizer"),
                responses=_answered_of(asked, given, "tool"),
                state=latest.state if asked else None,
                tool_paused=bool(asked),
            )
        return plan

    async def abandon(self, reason: str) -> None:
        """End an unfinished turn: an observation for each unsettled call, then Status(failed).

        The observation says the call may have started, with reason, and all of
        it goes in one append. A log with nothing unfinished is left as it
        stands. There is no status check: a session has one writer, and a live
        writer elsewhere ends typed at its next append.

        Raises:
            ConfigurationError: When reason is not a str, or the store refuses
                the records.
            PositionConflict: When another log wrote the session.
        """
        if not exact_isinstance(reason, str):
            raise ConfigurationError(
                f"abandon takes a str reason; got {type_name(reason)}."
            )
        fold = self.turn
        if not fold.unfinished or fold.step is None:
            return
        batch = cast(ToolCallBatch, fold.step.content)
        names = {action.call_id: action.tool_name for action in batch.actions}
        text = f"The call was abandoned and may have started: {reason}"
        await self.append(
            [
                *(
                    Commit(
                        "observation",
                        Observation(names[call.call_id], text),
                        call_ids=(call.call_id,),
                        taint=Taint.CLEAN,
                    )
                    for call in fold.calls
                    if call.state != "settled"
                ),
                Status(SessionStatus.FAILED),
            ]
        )

    @property
    def last_request(self) -> Optional[Tuple[Optional[int], bool]]:
        """What a new request finds of the last one, or None with no user turn.

        An agent reads it before it appends a new user turn. The first value is
        the position a Rewound returns to so the view drops a bare user turn, or
        None when there is none. A bare user turn is one a run appended with its
        Status and nothing but corrections after it, as a run whose planner
        replies never parsed leaves; a user turn appended with no Status, as a
        caller appending a Commit alone writes one, stands. The second value
        says whether, once that turn is dropped, the last request has a settled
        step after it and no final answer: it ended without an answer, and the
        new request reads as its own only after a correction saying so. None
        means the scope holds no user turn, so a run that would resume has none
        to resume.
        """
        return _last_request(self._records, self._boundaries)

    @property
    def resume_continues_turn(self) -> bool:
        """True while the last user turn has no final answer, so a resume continues it."""
        return self.last_request is not None and not self.turn.answered

    def entry_records(
        self, message: Message, *, resume: bool = False, taint: Taint = Taint.CLEAN
    ) -> List[LogRecord]:
        """The records a run appends together at its entry; nothing is written.

        resume=True while the last user turn has no final answer continues that
        turn: Status running alone. Otherwise a bare user turn is dropped by a
        Rewound, Status running follows, then a CLEAN correction when the last
        request ended without an answer, and message as the user turn under taint.
        """
        if resume and self.resume_continues_turn:
            return [Status(SessionStatus.RUNNING)]
        rewind_to, unanswered = self.last_request or (None, False)
        note = Message.user(_UNANSWERED_REQUEST_NOTE, provenance=Provenance.CORRECTION)
        return [
            *([] if rewind_to is None else [Rewound(rewind_to)]),
            Status(SessionStatus.RUNNING),
            *([Commit("correction", note, taint=Taint.CLEAN)] if unanswered else []),
            Commit("user", message, taint=taint),
        ]

    def bind_event_bus(self, events: Optional[AgentEventBus]) -> None:
        """Publish every later record on events, in place of any bus bound before; None detaches."""
        self._bus = events

    async def compact(
        self, compactor: Compactor, view: "TranscriptView"
    ) -> Optional[Range]:
        """Ask compactor for one change to view and record it as one Range, or nothing.

        The change is read against the messages view rendered through its
        planner, which compactor reads. The Range is named by compactor.id and
        covers the span's groups whole, widened to any group sharing a position
        with them; it keeps the strongest taint of what it covers. A request or
        pinned group in the span that the messages do not carry, the same
        objects in order, reads whole, in its order, after them. Once the Range
        is appended, MemorySummarizedEvent follows it on the bus. None, or a
        change that leaves the view as it reads, records nothing. A raise, a
        return that is not a Compaction, a span past the view, a tool's result
        among the messages with no provenance, a message stamped
        Provenance.CONTEXT among them, a span reaching an unfinished step, a log
        that moved while compactor ran, or a store refusing the Range records
        nothing and publishes CompactionFailedEvent instead. A cancel during the
        store's write records and announces what the store wrote, as append
        does.

        Raises:
            ConfigurationError: When compactor is not a Compactor, its id is
                not a non-empty str, view is not a TranscriptView of this
                log, or the store refuses the Range. Whatever else the store
                raises but PositionConflict is raised too, after the event.
        """
        checked(compactor, Compactor, "SessionLog.compact")
        if not exact_isinstance(view, TranscriptView) or view._session_log is not self:
            raise ConfigurationError(
                "compact takes a TranscriptView of this log as its view."
            )
        compactor_id = _compactor_id(compactor)
        position = self.position
        folded = view._folded()
        try:
            compaction = await compactor.compact(view)
            if compaction is None:
                return None
            change = self._change_of(compaction, position, folded, compactor_id)
        # A compactor is a plugin: whatever it raises, and every refusal of
        # what it returned, records nothing and is published, typed by name.
        except Exception as exc:
            self._emit(
                CompactionFailedEvent(
                    compactor_id, exception_type_name(exc), exception_text(exc)
                )
            )
            return None
        if change is None:
            return None
        entry, dropped = change
        summarized = MemorySummarizedEvent(
            compactor_id, entry.cause, dropped, entry.messages
        )
        stamped = self._stamped([entry])
        try:
            await self._write_stamped(stamped)
        except asyncio.CancelledError:
            # The store may finish the write under a cancel; the Range it
            # wrote is held and published, so its event follows it.
            if self._records and self._records[-1] is stamped[0]:
                self._emit(summarized)
            raise
        except Exception as exc:
            self._emit(
                CompactionFailedEvent(
                    compactor_id, exception_type_name(exc), exception_text(exc)
                )
            )
            if exact_isinstance(exc, PositionConflict):
                return None
            raise
        self._emit(summarized)
        return cast(Range, stamped[0])

    def _scope_now(self) -> _Scope:
        """The scope of the records as they stand, folded once per write."""
        if self._scope is None:
            self._scope = _scope_of(self._records)
        return self._scope

    def _change_of(
        self,
        compaction: object,
        position: int,
        folded: _Folded,
        compactor_id: str,
    ) -> Optional[Tuple[Range, Tuple[Message, ...]]]:
        """Return the Range compaction asks of the view folded at position, and what it drops.

        None when the view would read as it does.

        Raises:
            ConfigurationError: When compaction is not a Compaction, spans past
                the view, or holds a tool's result with no provenance or a
                message stamped Provenance.CONTEXT.
            PositionConflict: When the log is no longer at position.
            InvalidAgentInputError: When the Range would reach an unfinished step.
        """
        if not exact_isinstance(compaction, Compaction):
            raise ConfigurationError(
                f"compact returned {type_name(compaction)}, not a Compaction or None."
            )
        if self.position != position:
            raise PositionConflict(self._session_id, position, self.position)
        groups = folded.groups
        if compaction.stop > len(groups):
            raise ConfigurationError(
                f"The compaction spans groups {compaction.start} to "
                f"{compaction.stop} of a view of {len(groups)}."
            )
        kept = _kept(groups, compaction)
        held = {id(message) for message in kept}
        replacement = [m for m in compaction.messages if id(m) not in held]
        carried = {id(message) for message in (*replacement, *kept)}
        in_view = {id(message) for group in groups for message in group.messages}
        for message in compaction.messages:
            if (
                id(message) not in in_view
                and _is_observation(message)
                and message.provenance is None
            ):
                raise ConfigurationError(
                    "The compaction's messages hold a tool's result with no "
                    "provenance; an observation keeps Provenance.OBSERVATION."
                )
            if message.provenance is Provenance.CONTEXT:
                raise ConfigurationError(
                    "The compaction's messages hold a message stamped "
                    "Provenance.CONTEXT; a context provider's contribution is "
                    "never stored, so no compaction carries one."
                )
        flat = [
            *(m for group in groups[: compaction.start] for m in group.messages),
            *replacement,
            *kept,
            *(m for group in groups[compaction.stop :] for m in group.messages),
        ]
        entry = _rewrite(self._records, folded, flat, compaction.cause, compactor_id)
        if entry is None:
            return None
        self._refuse_a_range_over_an_unfinished_step(entry, ())
        dropped = tuple(
            message
            for group in groups[compaction.start : compaction.stop]
            for message in group.messages
            if id(message) not in carried
        )
        return entry, dropped

    def _emit(self, event: FairlibEvent) -> None:
        if self._bus is not None:
            self._bus.emit(event)

    async def append(self, records: Sequence[LogRecord]) -> None:
        """Write records as one atomic append, and publish each after the write.

        Each record is stamped with this log's id and its position, and the last
        is marked as the boundary. A refused record leaves the log as it stood.
        A log opened on a store writes the store first, with the position it
        expects, and holds the records in this process once the store has them;
        a store's refusal leaves the log as it stood. A cancel during the
        store's write waits for the write to end, and the records the store
        wrote are held and published before the cancel goes on.

        Raises:
            InvalidAgentInputError: When records is not a list or tuple, holds
                anything but a session record, holds a Rewound to a position that
                is not an append boundary or lies past a dropped record no Range
                in scope there covers, holds a Range over an unfinished step, or
                holds a step reusing a call id of any step already in the log.
            ConfigurationError: When a Range reaches past its own position, or
                the store refuses the records.
            PositionConflict: When the store's next position is not the one
                this log expects: another log wrote the session.
        """
        await self._write_stamped(self._stamped(records))

    async def _write_stamped(self, stamped: List[LogRecord]) -> None:
        """Write records append has stamped, the store first, then hold and publish them."""

        def hold() -> None:
            self._write(stamped)
            self._publish(stamped)

        if self._store is None:
            hold()
            return
        await _store_then(
            self._store.append(
                self._session_id, stamped, expected_position=self.position
            ),
            hold,
        )

    def _publish(self, stamped: Sequence[LogRecord]) -> None:
        if self._bus is not None:
            for record in stamped:
                self._bus.emit(record)

    async def rewind(self, position: int) -> None:
        """Return the view to where it was when the log stood at position.

        position is a value position returned, an append boundary, and earlier
        records stay in records. A paused turn in scope there comes back. A
        position past a record a purge dropped is refused when the record would
        be in scope there and no Range in scope there covers it, since the view
        there would read it; the check reads gaps in positions and cannot tell
        a dropped Pending from a dropped commit, so it can refuse a position
        whose view reads only kept records, and never allows one that would
        read a dropped record.

        Raises:
            InvalidAgentInputError: When position is not an append boundary, or
                lies past a dropped record no Range in scope there covers.
            ConfigurationError: When position is not an int from 0.
        """
        await self.append([Rewound(position)])

    async def reset(self) -> None:
        """Empty the view. Earlier records stay in records."""
        await self.append([Reset()])

    async def fork(self, new_id: str, position: int) -> "SessionLog":
        """Return a new log under new_id holding this log's records below position.

        position is one past a held record that ends an append, so the copy
        ends at a boundary and its position is position; a position past a
        record a purge dropped is held to the rule rewind states. A paused turn
        in scope at position is paused in the copy. A log opened on a store
        forks through the store and returns a log opened on the new id; a log
        in this process returns one in this process. This log is unchanged.

        Raises:
            InvalidAgentInputError: When position is not one past a held record
                that ends an append, or lies past a dropped record no Range in
                scope there covers.
            ConfigurationError: When new_id is not a non-empty str, position is
                not an int, or the store refuses the fork, an id it already
                holds among the reasons.
        """
        if not exact_isinstance(new_id, str) or not new_id:
            raise ConfigurationError(
                f"fork takes a non-empty str id for the copy; got {type_name(new_id)}."
            )
        if not exact_isinstance(position, int):
            raise ConfigurationError(
                f"fork takes an int position; got {type_name(position)}."
            )
        if not 1 <= position <= self.position or position not in self._boundaries:
            raise InvalidAgentInputError(
                f"fork takes a position one past a held record that ends an "
                f"append; {position} is not one."
            )
        self._refuse_a_gap_below(position, "fork")
        if self._store is not None:
            await self._store.fork(self._session_id, new_id, position)
            return await SessionLog.open(self._store, new_id)
        copy = SessionLog()
        copy._session_id = new_id
        copy._write(
            [
                replace(record, session_id=new_id)
                for record in self._records
                if record.position < position
            ]
        )
        copy._dropped = {gap for gap in self._dropped if gap < position}
        return copy

    async def purge(self) -> None:
        """Drop every record the view no longer reads.

        Kept: the records the view reads (the commits no Range in effect
        covers, the Ranges in effect, and every Status, Pending and Answered in
        scope) and the last Rewound or Reset; the last record, which the
        position stands on, is always among them. A secret still in the view
        needs a compaction or a reset first. A log opened on a store drops
        through the store first, and a cancel during the drop waits for it to
        end and drops here what the store dropped. Nothing is appended and
        nothing is published, and the view, the taint, last_request, turn and
        pending read the same after a purge. A rewind or fork past a dropped record is then refused
        unless a Range in scope there covers it.

        Raises:
            ConfigurationError: When the store refuses the drop; the log is as
                it stood.
        """
        dropped = self._purgeable()
        if not dropped:
            return
        if self._store is None:
            self._drop(dropped)
            return
        await _store_then(
            self._store.drop(self._session_id, dropped), lambda: self._drop(dropped)
        )

    def _purgeable(self) -> List[int]:
        """The positions purge drops, in log order."""
        records = self._records
        if not records:
            return []
        kept = {id(record) for record in _records_the_view_reads(records)}
        moves = [record for record in records if isinstance(record, (Rewound, Reset))]
        if moves:
            kept.add(id(moves[-1]))
        return [record.position for record in records if id(record) not in kept]

    def _refuse_a_gap_below(self, position: int, what: str) -> None:
        """Refuse a rewind or fork to position when a dropped record would be read there.

        A placeholder stands at each dropped position below position, so the
        scope walk says whether the record that stood there is in scope at
        position; one in scope that no Range in effect there covers refuses.
        It reads the dropped positions the log holds, so a log nothing was
        dropped from walks no record.
        """
        gaps = [gap for gap in self._dropped if gap < position]
        if not gaps:
            return
        placeholders = {
            id(gap): gap
            for gap in (
                Status(SessionStatus.RUNNING, session_id=self._session_id, position=p)
                for p in gaps
            )
        }
        standing = sorted(
            [*placeholders.values(), *self._records], key=lambda record: record.position
        )
        scope = _in_scope([record for record in standing if record.position < position])
        _, ranges = _items_after_ranges(scope)
        for record in scope:
            if id(record) in placeholders and not any(
                effect.from_position <= record.position < effect.to_position
                for effect in ranges
            ):
                raise InvalidAgentInputError(
                    f"A {what} to {position} would read the dropped record at "
                    f"{record.position}, which no Range in scope there covers."
                )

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
            if isinstance(record, Rewound):
                if record.to_position not in self._boundaries:
                    raise InvalidAgentInputError(
                        f"rewind takes an append boundary, a value position "
                        f"returned; {record.to_position} is not one."
                    )
                self._refuse_a_gap_below(record.to_position, "rewind")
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
        """Hold one append's records, or the records a store holds. The one place records enter the log."""
        self._scope = None
        self._records.extend(stamped)
        for record in stamped:
            if record.boundary:
                self._boundaries.add(record.position + 1)
            if isinstance(record, Commit) and record.kind == "step":
                self._step_call_ids.update(record.call_ids)

    def _drop(self, positions: Sequence[int]) -> None:
        """Let go of the records at positions. The one place records leave the log.

        The boundaries and the call ids stay: a boundary is still one, and a
        call that ran keeps its id.
        """
        self._scope = None
        gone = set(positions)
        kept = [record for record in self._records if record.position not in gone]
        self._records.clear()
        self._records.extend(kept)
        self._dropped.update(gone)


@dataclass(frozen=True)
class ViewGroup:
    """One atomic group of a view, which a Compaction takes or leaves whole.

    messages are the group's messages as the view reads them. request marks
    the group holding the request of the turn in progress, and pinned a group
    holding a message whose importance is "pinned".
    """

    messages: Tuple[Message, ...]
    request: bool = False
    pinned: bool = False


class TranscriptView:
    """The messages a session's records fold to, rendered by a planner, read with no model call.

    planner renders each stored step and observation the view reads, through
    render_step and render_observation, so a history reads in that planner's
    format as it stands; a user turn, a correction and a Range's messages read
    as stored. Each read returns a tuple no reader can change the log through.
    A view holds what it rendered until the log next writes, so its reads
    between writes return the same objects, which is how compact matches a
    compactor's messages to the view; a new view renders afresh.

    A read raises what render_step or render_observation raises when that
    is a fairlib error, and ConfigurationError naming the planner when it is
    anything else or the planner returns a turn no model reads.

    Raises:
        ConfigurationError: When session_log is not a SessionLog, or the real
            type of planner is not an AbstractPlanner.
    """

    def __init__(self, session_log: SessionLog, planner: AbstractPlanner) -> None:
        self._session_log = checked(session_log, SessionLog, "TranscriptView")
        self._planner = checked_planner(planner, "TranscriptView")
        self._held: Optional[Tuple[_Scope, _Folded]] = None

    def _folded(self) -> _Folded:
        """The fold this view reads, rendered once per write of its log."""
        scope = self._session_log._scope_now()
        if self._held is None or self._held[0] is not scope:
            self._held = (scope, _fold_all(scope, self._planner))
        return self._held[1]

    @property
    def messages(self) -> Tuple[Message, ...]:
        """The view now."""
        return tuple(
            message for group in self._folded().groups for message in group.messages
        )

    @property
    def groups(self) -> Tuple[ViewGroup, ...]:
        """The view now as its atomic groups, in order: what a Compaction spans."""
        groups = self._folded().groups
        request = _request_group(groups)
        return tuple(
            ViewGroup(tuple(group.messages), index == request, _pinned(group))
            for index, group in enumerate(groups)
        )

    @property
    def records(self) -> Tuple[LogRecord, ...]:
        """The records this view reads now, in log order."""
        return _records_the_view_reads(self._session_log.records)

    @property
    def taint(self) -> Taint:
        """The strongest taint of the records the view reads now, CLEAN when it reads none.

        A Range in effect counts whether or not it left a message, so a trim or
        a summary never lowers it.
        """
        folded = self._folded()
        return _strongest(folded.groups, folded.ranges)
