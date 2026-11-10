# <NOT_REVIEWED>
# fairlib/conformance/compactors.py
"""The compactor conformance suite.

Each check gets a fresh compactor and a log the suite writes, asks the
compactor once for its change to that log's view, and holds the answer to
what Compactor states. A check that needs the change recorded applies the
answer through the concrete owner, SessionLog.compact, and reads the view
after. A compactor that answers None, or declines by raising, on a check's
view shows that check no change, so the check is not observed.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Awaitable, Callable, List, Optional, Sequence, Set, Tuple

from fairlib.conformance._report import (
    ConformanceFinding,
    failed,
    not_observed,
    passed,
)
from fairlib.conformance._runner import (
    ECHO,
    RUNS_WITH_PARTNERS,
    Check,
    ConformanceCase,
    Suite,
    Wrong,
    bind_takes_a_bus_and_none,
    blew_the_bound,
    body_check,
    bound,
    failure_text,
    id_is_a_stable_name,
    members_cooperate,
    members_give_awaitables,
    started_call,
    touch,
)
from fairlib.conformance._views import lookup_step, view_of
from fairlib.conformance._with_partners import (
    ANSWERS,
    TEXT,
    calls,
    missed,
    runs_with_partners,
)
from fairlib.core.event_bus import AgentEventBus
from fairlib.core.events import CompactionFailedEvent, MemorySummarizedEvent
from fairlib.core.interfaces.compactor import Compactor
from fairlib.core.limits import exact_isinstance, exact_str, type_name
from fairlib.core.message import (
    FinalAnswer,
    Message,
    Provenance,
    ToolCallBlock,
    ToolResultBlock,
)
from fairlib.core.session_log import SessionLog, TranscriptView, ViewGroup
from fairlib.core.session_records import Commit, Compaction, LogRecord, Range
from fairlib.core.types import Taint


@dataclass(frozen=True, kw_only=True)
class CompactorCase(ConformanceCase[Compactor]):
    """A compactor to check.

    make returns a fresh compactor set to compact the suite's views. Each view
    is a request in progress with three steps after it, most with an earlier
    question and answer before it: six groups, about a dozen messages. A
    check whose compactor answers None on its view is not observed.
    """


# The text of the tool result a view leaves out because its call is gone.
_LOST = "a result whose call the view no longer reads"


def _user(text: str, *, pinned: bool = False, taint: Taint = Taint.CLEAN) -> Commit:
    importance = "pinned" if pinned else "normal"
    return Commit("user", Message.user(text, importance=importance), taint=taint)


def _answer(text: str) -> Commit:
    return Commit("step", FinalAnswer(text), taint=Taint.CLEAN)


async def _written(*appends: Sequence[LogRecord]) -> SessionLog:
    """A log in this process holding each append in turn."""
    log = SessionLog()
    for records in appends:
        await log.append(list(records))
    return log


def _earlier(
    *, pinned: bool = False, taint: Taint = Taint.CLEAN
) -> List[Sequence[LogRecord]]:
    return [
        [_user("an earlier question", pinned=pinned, taint=taint)],
        [_answer("an earlier answer")],
    ]


def _request_and_steps(unsettled: bool = False) -> List[Sequence[LogRecord]]:
    steps = [lookup_step(call_id) for call_id in ("c1", "c2", "c3")]
    if unsettled:
        # The note joins the group before it, so that group's positions
        # straddle the unfinished step, which the view does not read.
        note = Message.user("a note on the step", provenance=Provenance.CORRECTION)
        steps.extend([lookup_step("c4", settled=False), [Commit("correction", note)]])
    return [[_user("the question")], *steps]


async def _plain() -> SessionLog:
    return await _written(*_earlier(), *_request_and_steps())


async def _request_first() -> SessionLog:
    return await _written(*_request_and_steps())


async def _pinned_first() -> SessionLog:
    return await _written(*_earlier(pinned=True), *_request_and_steps())


async def _unfinished_last() -> SessionLog:
    return await _written(*_earlier(), *_request_and_steps(unsettled=True))


async def _left_out_first() -> SessionLog:
    lost = Message.tool_result("gone", _LOST)
    return await _written(
        [Range(0, 0, "compaction", (lost,))], *_earlier(), *_request_and_steps()
    )


async def _tainted_first() -> SessionLog:
    return await _written(*_earlier(taint=Taint.UNTRUSTED), *_request_and_steps())


class _Answered(Compactor):
    """Hands the log the answer the subject already gave, under the subject's id."""

    def __init__(self, name: str, answer: Compaction) -> None:
        self._name = name
        self._answer = answer

    @property
    def id(self) -> str:
        return self._name

    async def compact(self, view: TranscriptView) -> Optional[Compaction]:
        return self._answer


async def _name(case: CompactorCase, subject: Compactor) -> str:
    """The subject's id when it is a name, else a stand-in, so only the id row judges it."""
    name = await touch(case, lambda: subject.id)
    if exact_isinstance(name, str) and exact_str(name).strip():
        return exact_str(name)
    return "subject"


async def _asked(
    case: CompactorCase, subject: Compactor, view: TranscriptView
) -> Tuple[Optional[Compaction], str]:
    """The subject's change to view, or None and why no change can be seen."""
    groups = len(view.groups)
    started = await started_call(case, lambda: subject.compact(view))
    if started is None:
        return None, "compact gave nothing to await"
    try:
        answer = await bound(case, started)
    except Exception as exc:
        if blew_the_bound(exc):
            raise
        return None, f"compact declined, raising {await failure_text(case, exc)}"
    if answer is None:
        return None, f"compact answered None on a view of {groups} groups"
    if not exact_isinstance(answer, Compaction) or answer.stop > groups:
        return None, "compact answered something that is not a Compaction of the view"
    return answer, ""


async def _recorded(
    case: CompactorCase,
    subject: Compactor,
    log: SessionLog,
    view: TranscriptView,
    answer: Compaction,
) -> str:
    """Record answer through SessionLog.compact; the log's refusal, or nothing."""
    events = AgentEventBus()
    refused: List[CompactionFailedEvent] = []
    events.subscribe(CompactionFailedEvent, refused.append)
    log.bind_event_bus(events)
    await bound(case, log.compact(_Answered(await _name(case, subject), answer), view))
    if refused:
        return (
            f"the log refused the change: {refused[0].error_type}: {refused[0].reason}"
        )
    return ""


_Judge = Callable[[Tuple[ViewGroup, ...], Compaction, SessionLog], Awaitable[str]]


def _change_row(
    name: str, views: Sequence[Callable[[], Awaitable[SessionLog]]], judge: _Judge
) -> Check[CompactorCase, Compactor]:
    """A row asking for a change to each view, recording it, and judging what it did.

    judge gets the groups before, the change, and the log after, and returns
    what is wrong. The row is not observed when a view showed no change.
    """

    async def run(case: CompactorCase, subject: Compactor) -> ConformanceFinding:
        unseen, seen = "", []
        for written in views:
            log = await written()
            view = view_of(log)
            before = view.groups
            answer, why = await _asked(case, subject, view)
            if answer is None:
                unseen = unseen or why
                continue
            refused = await _recorded(case, subject, log, view, answer)
            if refused:
                return failed(name, refused)
            problem = await judge(before, answer, log)
            if problem:
                return failed(name, problem)
            seen.append(f"groups {answer.start} to {answer.stop} of {len(before)}")
        if unseen:
            return not_observed(name, f"{unseen}, so no change was seen")
        return passed(name, f"the change over {' and '.join(seen)} held once recorded")

    return Check(name=name, duty="Compactor.compact", run=run)


def _messages(groups: Sequence[ViewGroup]) -> List[Message]:
    return [message for group in groups for message in group.messages]


def _asked_for(groups: Sequence[ViewGroup], answer: Compaction) -> List[Message]:
    """The messages the view reads once answer is recorded."""
    return [
        *_messages(groups[: answer.start]),
        *answer.messages,
        *_messages(groups[answer.stop :]),
    ]


def _orphans(messages: Sequence[Message]) -> int:
    """How many tool results in messages follow no call they answer."""
    calls: Set[str] = set()
    after_a_call_turn = False
    count = 0
    for message in messages:
        results = [b for b in message.content if isinstance(b, ToolResultBlock)]
        if (
            results
            or message.role == "tool"
            or message.provenance is Provenance.OBSERVATION
        ):
            call_id = results[0].tool_call_id if results else None
            answered = after_a_call_turn if call_id is None else call_id in calls
            if not answered:
                count += 1
            continue
        after_a_call_turn = message.role == "assistant"
        calls.update(b.id for b in message.content if isinstance(b, ToolCallBlock))
    return count


async def _the_unfinished_step_reads(
    before: Tuple[ViewGroup, ...], answer: Compaction, log: SessionLog
) -> str:
    """The log refuses a Range reaching an unfinished step; that refusal is the check."""
    return ""


async def _the_request_and_pins_read(
    before: Tuple[ViewGroup, ...], answer: Compaction, log: SessionLog
) -> str:
    """The view after the change reads every request and pinned group whole, in order.

    The log keeps a group the change spans and does not carry, so the row
    proves the compactor's change and the log's keeping hold together.
    """
    reads = iter(view_of(log).messages)
    for group in before:
        if (group.request or group.pinned) and not all(
            any(read == message for read in reads) for message in group.messages
        ):
            what = "request" if group.request else "pinned message"
            return f"the view no longer reads the {what} whole and in order"
    return ""


async def _no_orphan(
    before: Tuple[ViewGroup, ...], answer: Compaction, log: SessionLog
) -> str:
    left = _orphans(_asked_for(before, answer))
    if left:
        return f"the change leaves {left} tool result(s) whose call it removed"
    return ""


async def _the_left_out_item_stays_out(
    before: Tuple[ViewGroup, ...], answer: Compaction, log: SessionLog
) -> str:
    reads = list(view_of(log).messages)
    if any(message.text == _LOST for message in reads):
        return "the view reads the item it left out before the change"
    head = _messages(before[: answer.start])
    tail = _messages(before[answer.stop :])
    if reads[: len(head)] != head or (tail and reads[-len(tail) :] != tail):
        return "the groups outside the span no longer read as they did"
    return ""


async def _the_taint_holds(
    before: Tuple[ViewGroup, ...], answer: Compaction, log: SessionLog
) -> str:
    """The view keeps its taint: the compactor's change and the log's taint rule hold together."""
    taint = view_of(log).taint
    if taint < Taint.UNTRUSTED:
        return f"the view reads {taint.value} after the change, untrusted before"
    return ""


async def _id_is_a_stable_name(case: CompactorCase, subject: Compactor) -> str:
    view = view_of(await _plain())
    return await id_is_a_stable_name(
        case, subject, lambda: subject.compact(view), "compact"
    )


async def _gives_an_awaitable(case: CompactorCase, subject: Compactor) -> str:
    view = view_of(await _plain())
    return await members_give_awaitables(
        case, [("compact", lambda: subject.compact(view))]
    )


async def _a_compaction_or_none(case: CompactorCase, subject: Compactor) -> str:
    view = view_of(await _plain())
    groups = len(view.groups)
    started = await started_call(case, lambda: subject.compact(view))
    if started is None:
        return "compact gave nothing to await, so no answer was read"
    answer = await bound(case, started)
    if answer is None:
        return "compact answered None"
    if not exact_isinstance(answer, Compaction):
        shown = await touch(case, lambda: type_name(answer))
        raise Wrong(f"compact answered a {shown}, not a Compaction or None")
    if answer.stop > groups:
        raise Wrong(
            f"the Compaction spans groups {answer.start} to {answer.stop} "
            f"of a view of {groups}"
        )
    return f"compact answered a Compaction over groups {answer.start} to {answer.stop} of {groups}"


async def _cooperates(case: CompactorCase, subject: Compactor) -> ConformanceFinding:
    view = view_of(await _plain())
    return await members_cooperate(
        case,
        "compact_cooperates_with_the_loop",
        [("compact", lambda: subject.compact(view))],
    )


async def _runs_with_partners(
    case: CompactorCase, subject: Compactor
) -> ConformanceFinding:
    """Six calls and an answer after an earlier turn: every compaction is the compactor's, none refused."""
    echoes = [calls(ECHO, {"text": f"{TEXT} {n}"}) for n in range(6)]
    log = await _written(*_earlier())
    ran = await runs_with_partners(
        case,
        replies=(*echoes, ANSWERS),
        agent={"compactor": subject, "session_log": log},
    )
    refused = ran.of(CompactionFailedEvent)
    try:
        observed = await missed(case, ran)
    except Wrong as wrong:
        return failed(RUNS_WITH_PARTNERS, exact_str(wrong.args[0]))
    if refused:
        return failed(RUNS_WITH_PARTNERS, refused[0].reason)
    named = sorted({event.compactor_id for event in ran.of(MemorySummarizedEvent)})
    if not named:
        return not_observed(RUNS_WITH_PARTNERS, "the compactor compacted nothing")
    if named != [await touch(case, lambda: subject.id)]:
        problem = f"the run's compactions name {named}, not the compactor's id alone"
        return failed(RUNS_WITH_PARTNERS, problem)
    return passed(RUNS_WITH_PARTNERS, f"{observed}, every compaction named {named[0]}")


SUITE: Suite[CompactorCase, Compactor] = Suite(
    interface="Compactor",
    checks=(
        body_check("id_is_a_stable_name", "Compactor.id", _id_is_a_stable_name),
        body_check(
            "compact_gives_an_awaitable", "Compactor.compact", _gives_an_awaitable
        ),
        body_check(
            "compact_answers_a_compaction_or_none",
            "Compactor.compact",
            _a_compaction_or_none,
        ),
        _change_row(
            "never_covers_an_unfinished_step",
            [_unfinished_last],
            _the_unfinished_step_reads,
        ),
        _change_row(
            "keeps_the_request_and_pins",
            [_request_first, _pinned_first],
            _the_request_and_pins_read,
        ),
        _change_row("leaves_no_orphan_observation", [_plain], _no_orphan),
        _change_row(
            "a_left_out_item_before_the_change",
            [_left_out_first],
            _the_left_out_item_stays_out,
        ),
        _change_row(
            "the_change_keeps_the_taint_it_replaced", [_tainted_first], _the_taint_holds
        ),
        body_check(
            "bind_event_bus_takes_a_bus_and_none",
            "Compactor.bind_event_bus",
            bind_takes_a_bus_and_none,
        ),
        Check(
            name="compact_cooperates_with_the_loop",
            duty="Compactor.compact",
            run=_cooperates,
        ),
        Check(RUNS_WITH_PARTNERS, "Compactor.compact", _runs_with_partners),
    ),
    subject_type=Compactor,
)


__all__ = ["CompactorCase"]
