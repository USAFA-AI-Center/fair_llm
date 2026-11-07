# <NOT_REVIEWED>
"""The context provider conformance suite.

Each check gets a fresh provider and asks it for its messages over a log the
suite writes: a request in progress, or a session that holds nothing, where
the request is None. The suite reads what the provider answers and the log it
was given after, never what an agent does with the answer.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Awaitable, Callable, List, Optional, Sequence, cast

from fairlib.conformance._report import (
    ConformanceFinding,
    failed,
    not_observed,
    passed,
)
from fairlib.conformance._runner import (
    Check,
    ConformanceCase,
    Suite,
    blew_the_bound,
    body_check,
    bound,
    failure_text,
    members_cooperate,
    members_give_awaitables,
    started_call,
    touch,
)
from fairlib.conformance.partners import MinimalNativePlanner, ScriptedAdapter
from fairlib.core.chat_model import ChatModel
from fairlib.core.event_bus import AgentEventBus
from fairlib.core.interfaces.context_provider import ContextProvider
from fairlib.core.interfaces.planner import AbstractPlanner
from fairlib.core.limits import exact_isinstance, exact_str, type_name
from fairlib.core.message import (
    Action,
    FinalAnswer,
    Message,
    Observation,
    Thought,
    ToolCallBatch,
    contribution_problem,
    current_request_index,
)
from fairlib.core.session_log import SessionLog, TranscriptView
from fairlib.core.session_records import Commit, LogRecord
from fairlib.core.tool_registry import ToolRegistry
from fairlib.core.types import Taint


@dataclass(frozen=True, kw_only=True)
class ContextProviderCase(ConformanceCase[ContextProvider]):
    """A context provider to check.

    make returns a fresh provider set to answer the suite's views and takes no
    arguments. One view is a request in progress, with an earlier question and
    answer before it and a tool step after it; the other holds nothing, so the
    request is None. A check whose provider answers nothing to the request is
    not observed.
    """


def _reader() -> AbstractPlanner:
    """The planner every view of the suite renders through; its model is never called.

    MinimalNativePlanner renders a step as native tool calls and an
    observation as a tool result, so a view reads as a model with tool calling
    is sent it.
    """
    return MinimalNativePlanner(ChatModel(ScriptedAdapter([])), ToolRegistry())


def _view(log: SessionLog) -> TranscriptView:
    return TranscriptView(log, _reader())


def _step(call_id: str) -> List[Commit]:
    call = ToolCallBatch(Thought(""), (Action("lookup", {}, call_id=call_id),))
    result = Observation("lookup", f"the result of {call_id}")
    return [
        Commit("step", call, call_ids=(call_id,), taint=Taint.CLEAN),
        Commit("observation", result, call_ids=(call_id,), taint=Taint.CLEAN),
    ]


async def _in_progress() -> SessionLog:
    """A log in this process holding a request in progress after an earlier exchange."""
    log = SessionLog()
    appends: List[Sequence[LogRecord]] = [
        [Commit("user", Message.user("an earlier question"), taint=Taint.CLEAN)],
        [Commit("step", FinalAnswer("an earlier answer"), taint=Taint.CLEAN)],
        [Commit("user", Message.user("the question"), taint=Taint.CLEAN)],
        _step("c1"),
    ]
    for records in appends:
        await log.append(records)
    return log


async def _empty() -> SessionLog:
    """A log in this process holding nothing, so the view holds no request."""
    return SessionLog()


def _request(view: TranscriptView) -> Optional[Message]:
    """The turn's request as the view holds it, or None."""
    messages = view.messages
    index = current_request_index(messages)
    return None if index is None else messages[index]


_Views = Callable[[], Awaitable[SessionLog]]


def _answer_row(name: str, written: _Views, *, needs_messages: bool) -> Check:
    """A row asking for messages over one view and holding the answer to its shape.

    With needs_messages, an empty answer leaves the row not observed, since no
    message's shape was seen.
    """

    async def run(
        case: ContextProviderCase, subject: ContextProvider
    ) -> ConformanceFinding:
        try:
            view = _view(await written())
            request = _request(view)
            started = await started_call(case, lambda: subject.provide(view, request))
            if started is None:
                return not_observed(name, "provide gave nothing to await")
            answer = await bound(case, started)
            problem = await touch(case, lambda: contribution_problem(answer))
            count = (
                0
                if problem
                else await touch(case, lambda: len(cast(Sequence[Message], answer)))
            )
        except Exception as exc:
            return failed(name, f"the call raised {await failure_text(case, exc)}")
        if problem:
            return failed(name, f"provide {problem}")
        if needs_messages and not count:
            return not_observed(
                name, "provide answered no messages, so their shape was not seen"
            )
        return passed(name)

    return Check(name=name, duty="ContextProvider.provide", run=run)


async def _id_is_a_stable_name(
    case: ContextProviderCase, subject: ContextProvider
) -> str:
    first = await touch(case, lambda: subject.id)
    if not exact_isinstance(first, str) or not exact_str(first).strip():
        shown = await touch(case, lambda: type_name(first))
        return f"id is a {shown} that holds no name"
    view = _view(await _in_progress())
    request = _request(view)
    started = await started_call(case, lambda: subject.provide(view, request))
    if started is not None:
        try:
            await bound(case, started)
        except Exception as exc:
            if blew_the_bound(exc):
                raise
    second = await touch(case, lambda: subject.id)
    if not exact_isinstance(second, str) or exact_str(second) != exact_str(first):
        return "id reads differently after a second read and a provide"
    return ""


async def _gives_an_awaitable(
    case: ContextProviderCase, subject: ContextProvider
) -> str:
    view = _view(await _in_progress())
    request = _request(view)
    return await members_give_awaitables(
        case, [("provide", lambda: subject.provide(view, request))]
    )


async def _reads_the_view_only(
    case: ContextProviderCase, subject: ContextProvider
) -> str:
    log = await _in_progress()
    view = _view(log)
    request = _request(view)
    position, records = log.position, log.records
    started = await started_call(case, lambda: subject.provide(view, request))
    if started is not None:
        await bound(case, started)
    if log.position != position or log.records != records:
        return "the session log changed while provide ran; provide reads the view only"
    return ""


async def _bind_takes_a_bus_and_none(
    case: ContextProviderCase, subject: ContextProvider
) -> str:
    events = AgentEventBus()
    for given in (events, None):
        answer = await touch(case, lambda: subject.bind_event_bus(given))
        if answer is not None:
            return "bind_event_bus returned a value; it returns None"
    return ""


async def _cooperates(
    case: ContextProviderCase, subject: ContextProvider
) -> ConformanceFinding:
    view = _view(await _in_progress())
    request = _request(view)
    return await members_cooperate(
        case,
        "provide_cooperates_with_the_loop",
        [("provide", lambda: subject.provide(view, request))],
    )


SUITE: Suite[ContextProviderCase, ContextProvider] = Suite(
    interface="ContextProvider",
    checks=(
        body_check("id_is_a_stable_name", "ContextProvider.id", _id_is_a_stable_name),
        body_check(
            "provide_gives_an_awaitable",
            "ContextProvider.provide",
            _gives_an_awaitable,
        ),
        _answer_row("provide_answers_user_messages", _in_progress, needs_messages=True),
        body_check(
            "provide_reads_the_view_only",
            "ContextProvider.provide",
            _reads_the_view_only,
        ),
        _answer_row("provide_answers_without_a_request", _empty, needs_messages=False),
        body_check(
            "bind_event_bus_takes_a_bus_and_none",
            "ContextProvider.bind_event_bus",
            _bind_takes_a_bus_and_none,
        ),
        Check(
            name="provide_cooperates_with_the_loop",
            duty="ContextProvider.provide",
            run=_cooperates,
        ),
    ),
    subject_type=ContextProvider,
)


__all__ = ["ContextProviderCase"]
