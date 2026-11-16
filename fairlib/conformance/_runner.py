# <REVIEWED_APPROVED>
# fairlib/conformance/_runner.py
"""The one loop every conformance suite runs on, the case form it reads, and the suites' own tools.

A subject under test is untrusted code. The runner builds a fresh one for
each check, and every synchronous touch of it runs off the loop under the
case's bound. An await of it runs on the loop, under the same bound, and only
a body that yields can be stopped there: an async body that blocks holds the
timer too. The cooperate check finds that body when it returns, so one that
never returns hangs the suite.

What the subject raises is a failed finding, an interrupt raised during a
touch included. Two things escape: a cancellation of the suite's own task,
and a coroutine raising KeyboardInterrupt or SystemExit on the loop itself,
which cannot be caught and cannot be told from the caller's own.

The authorizer, input channel and tool suites hold the executor with the
same tool that gives its text back, an authorizer that asks and a tool that
delegates to a worker run, kept here once, and the suites of components that
name themselves or take a bus share those rows' bodies here, as the
agent suites share one traced run.
"""

from __future__ import annotations

import asyncio
import inspect
import math
import random
from dataclasses import dataclass
from typing import (
    Any,
    Awaitable,
    Callable,
    Generic,
    List,
    Optional,
    Protocol,
    Sequence,
    Tuple,
    TypeVar,
    cast,
)

from pydantic import BaseModel

from fairlib.conformance._bounded import (
    CallDeadlineError,
    bounded_await,
    close_stray,
    largest_loop_gap,
    loop_cooperation,
    off_loop,
)
from fairlib.conformance._report import (
    CheckStatus,
    ConformanceFinding,
    ConformanceReport,
    failed,
    not_observed,
    passed,
)
from fairlib.core.authorization import Allow, Ask, AuthorizationRequest, Decision
from fairlib.core.errors import (
    ConfigurationError,
    FairlibError,
    InputRequired,
    ToolInvocationError,
)
from fairlib.core.event_bus import AgentEventBus
from fairlib.core.interfaces.agent import AbstractAgent
from fairlib.core.interfaces.authorizer import Authorizer
from fairlib.core.interfaces.streaming import AbstractStreamFilter
from fairlib.core.interfaces.tools import AbstractTool
from fairlib.core.limits import (
    bounded,
    exact_isinstance,
    exact_str,
    exception_text,
    exception_type_name,
    type_name,
)
from fairlib.core.message import Action
from fairlib.core.sandbox import JsonValue
from fairlib.core.security_manager import SecurityManager
from fairlib.core.session_records import InputRequest
from fairlib.core.tool_executor import ToolExecutor
from fairlib.core.tool_registry import ToolRegistry
from fairlib.core.trace import TraceRecorder
from fairlib.core.types import (
    SideEffect,
    Taint,
    TextResult,
    ToolCallContext,
    ToolCallResult,
    ToolOutput,
)

_S = TypeVar("_S")
_T = TypeVar("_T")

_BLOWN_BOUND = (asyncio.TimeoutError, CallDeadlineError)

# The members a suite sweeps: each one's name, and how to call it on the subject.
Members = Sequence[Tuple[str, Callable[[], object]]]

# How much of a text a finding quotes.
_SHOWN_CHARS = 60

# The seeds of the random splits of a streamed reply, fixed so a report reads
# the same every run, and how many places each cuts the reply at, at most.
_SEEDS = (0, 1, 2)
_CUTS = 8


def _positive_and_finite(seconds: object) -> bool:
    """A number of seconds as an exact int or float; True and huge ints are refused."""
    if type(seconds) is not int and type(seconds) is not float:
        return False
    try:
        return math.isfinite(seconds) and seconds > 0
    except OverflowError:
        return False


@dataclass(frozen=True, kw_only=True)
class ConformanceCase(Generic[_S]):
    """What one conformance check needs: a way to make the subject.

    Attributes:
        make: Returns a fresh subject each time it is called, sync or async.
            Its arguments are fixed by the case type. Each check gets its own
            subject, so no check sees another's state.
        name: The report's subject; the subject's type name when None.
        timeout_seconds: The bound on every touch of the subject: a positive
            finite number of seconds. A touch that overruns it is a failed
            finding. A subject that hangs costs up to this much per check, and
            twice this when its cleanup hangs too.

    Each case type adds only what its suite cannot make itself.
    """

    make: Callable[..., _S | Awaitable[_S]]
    name: Optional[str] = None
    timeout_seconds: float = 30.0

    def __post_init__(self) -> None:
        kind = type(self).__name__
        if not callable(self.make):
            raise ConfigurationError(
                f"{kind}.make is a {type_name(self.make)}; it is a callable that "
                "returns a fresh subject each time it is called."
            )
        if self.name is not None and type(self.name) is not str:
            raise ConfigurationError(
                f"{kind}.name is a {type_name(self.name)}; it is a str or None."
            )
        if not _positive_and_finite(self.timeout_seconds):
            raise ConfigurationError(
                f"{kind}.timeout_seconds, a {type_name(self.timeout_seconds)}, is "
                "not a positive finite number of seconds."
            )


_C = TypeVar("_C", bound=ConformanceCase)


@dataclass(frozen=True)
class Check(Generic[_C, _S]):
    """One named check of a suite.

    duty names the contract member it proves, such as
    AbstractVectorStore.asimilarity_search.
    """

    name: str
    duty: str
    run: Callable[[_C, _S], Awaitable[ConformanceFinding]]


async def _no_arguments(case: object) -> Tuple[object, ...]:
    return ()


@dataclass(frozen=True)
class Suite(Generic[_C, _S]):
    """A suite's check table and what its runner needs to make a subject.

    subject_type is the type make must return, or None when the suite's own
    checks judge what make returned. make_arguments is awaited for make's
    arguments, once per check. fresh is False only for a subject with no state
    to leak, such as a function, which may be the same object every time.
    """

    interface: str
    checks: Tuple[Check[_C, _S], ...]
    subject_type: Optional[type] = None
    make_arguments: Callable[[_C], Awaitable[Tuple[object, ...]]] = _no_arguments
    fresh: bool = True


async def touch(case: ConformanceCase, read: Callable[[], _T]) -> _T:
    """One synchronous touch of the subject, off the loop, under the case's bound.

    A coroutine it hands back is one nobody will await, as when an async def
    stands where a sync call was expected, so it is closed; the caller can
    still see what it was.
    """
    answer = await start(case, read)
    close_stray(answer)
    return answer


async def start(case: ConformanceCase, begin: Callable[[], _T]) -> _T:
    """Begin a call of the subject off the loop, for a caller that awaits what comes back."""
    return await off_loop(begin, lambda awaited: bound(case, awaited))


async def bound(case: ConformanceCase, awaited: Awaitable[_T]) -> _T:
    """Await a call of the subject under the case's bound."""
    return await bounded_await(awaited, case.timeout_seconds)


async def answered(case: ConformanceCase, begin: Callable[[], object]) -> object:
    """Call the subject off the loop, and await the answer under the bound when it can be."""
    answer = await start(case, begin)
    if await touch(case, lambda: inspect.isawaitable(answer)):
        return await bound(case, cast(Awaitable[object], answer))
    return answer


def _is_the_callers(exc: BaseException) -> bool:
    """Whether exc is an interrupt, or a cancellation of the suite's own task."""
    if exact_isinstance(exc, (KeyboardInterrupt, SystemExit)):
        return True
    if exact_isinstance(exc, asyncio.CancelledError):
        task = asyncio.current_task()
        return task is not None and bool(task.cancelling())
    return False


def blew_the_bound(exc: BaseException) -> bool:
    """Whether exc says the call ran out of time, which refuses nothing."""
    return exact_isinstance(exc, _BLOWN_BOUND)


def failure_words(exc: BaseException) -> str:
    """What the subject raised, as text, read where this is called.

    A blown bound is named plainly.
    """
    if blew_the_bound(exc):
        return "a timeout: the call exceeded timeout_seconds"
    return f"{exception_type_name(exc)}: {exception_text(exc)}"


async def failure_text(case: ConformanceCase, exc: BaseException) -> str:
    """failure_words read off the loop, since the message is the subject's own code."""
    if blew_the_bound(exc):
        return failure_words(exc)
    try:
        return await touch(case, lambda: failure_words(exc))
    except BaseException as unread:
        if _is_the_callers(unread):
            raise
        return "an exception whose message could not be read"


# The name of every suite's last row, which runs its subject inside a real agent.
RUNS_WITH_PARTNERS = "runs_with_partners"


class Wrong(FairlibError):
    """What a check's body found wrong part-way through, raised to end that check."""


class Unmet(FairlibError):
    """A step a check's body stands on, the duty of another row, did not hold."""


def body_check(
    name: str, duty: str, body: Callable[[_C, _S], Awaitable[str]]
) -> Check[_C, _S]:
    """A check whose body returns what it observed and raises Wrong with what is wrong.

    What the subject raises is wrong too, a body that observed nothing fails,
    and a body that raises Unmet reads not observed, naming the step.
    """

    async def run(case: _C, subject: _S) -> ConformanceFinding:
        try:
            observed = await body(case, subject)
        except Wrong as wrong:
            return failed(name, exact_str(wrong.args[0]))
        except Unmet as unmet:
            return not_observed(
                name, f"a step the row stands on failed: {exact_str(unmet.args[0])}"
            )
        except Exception as exc:
            return failed(name, f"the call raised {await failure_text(case, exc)}")
        if not observed:
            return failed(name, "the check reported nothing it observed")
        return passed(name, observed)

    return Check(name=name, duty=duty, run=run)


def quoted(text: str) -> str:
    """A text as a finding quotes it: its repr, bounded."""
    return repr(bounded(text, _SHOWN_CHARS))


def splits(reply: str) -> List[Tuple[str, List[str]]]:
    """A streamed reply whole, one character at a time, and cut at fixed random places.

    Each split is named by how it was cut.
    """
    cut = [("whole", [reply]), ("one character at a time", list(reply))]
    if len(reply) < 2:
        return cut
    for seed in _SEEDS:
        chance = random.Random(seed)
        places = sorted({chance.randrange(1, len(reply)) for _ in range(_CUTS)})
        edges = [0, *places, len(reply)]
        pieces = [reply[start:stop] for start, stop in zip(edges, edges[1:])]
        cut.append((f"cut at random places (seed {seed})", pieces))
    return cut


async def _filter_text(case: ConformanceCase, member: str, answer: object) -> str:
    """answer as an exact str; Wrong naming member when it is not one."""
    if not exact_isinstance(answer, str):
        shown = await touch(case, lambda: type_name(answer))
        raise Wrong(f"{member} returned a {shown}, not a str")
    return exact_str(answer)


async def fed(
    case: ConformanceCase, stream_filter: AbstractStreamFilter, delta: str
) -> str:
    """What a stream filter gives for one delta, which must be a str."""
    return await _filter_text(
        case, "feed", await touch(case, lambda: stream_filter.feed(delta))
    )


async def finished(case: ConformanceCase, stream_filter: AbstractStreamFilter) -> str:
    """What a stream filter gives when finished, which must be a str."""
    return await _filter_text(case, "finish", await touch(case, stream_filter.finish))


async def streamed(
    case: ConformanceCase, stream_filter: AbstractStreamFilter, pieces: Sequence[str]
) -> str:
    """A stream filter fed each piece, then finished; what its outputs join to."""
    joined = [await fed(case, stream_filter, piece) for piece in pieces]
    joined.append(await finished(case, stream_filter))
    return "".join(joined)


async def started_call(
    case: ConformanceCase, begin: Callable[[], object]
) -> Optional[Awaitable[object]]:
    """Begin a call off the loop; what it gives to await, or None when it gives nothing.

    Started off the loop, a body that blocks before its first await costs a
    thread rather than the loop.
    """
    started = await start(case, begin)
    if not await touch(case, lambda: inspect.isawaitable(started)):
        return None
    return cast(Awaitable[object], started)


async def members_give_awaitables(case: ConformanceCase, members: Members) -> str:
    """Call each member and await it under the bound; Wrong naming one that gives none."""
    names = []
    for member, begin in members:
        started = await started_call(case, begin)
        if started is None:
            raise Wrong(f"calling {member} did not give an awaitable")
        await bound(case, started)
        names.append(member)
    return f"{', '.join(names)}: each call gave an awaitable that finished in time"


async def members_cooperate(
    case: ConformanceCase, check: str, members: Members
) -> ConformanceFinding:
    """The loop-cooperation verdict over members.

    A member that raises or goes over the budget fails at once. One that
    gives nothing to await is not measured, and with none measured the row
    is not observed. A pass names the member with the largest gap, and that
    gap.
    """
    verdict = not_observed(check, "no call gave an awaitable")
    largest = -1.0
    for member, begin in members:
        started = await started_call(case, begin)
        if started is None:
            continue
        try:
            gap = await largest_loop_gap(bound(case, started))
        except Exception as exc:
            return failed(check, f"{member} raised {await failure_text(case, exc)}")
        finding = loop_cooperation(check, member, gap)
        if finding.status is CheckStatus.FAILED:
            return finding
        if gap > largest:
            largest, verdict = gap, finding
    return verdict


async def typed_refusal(
    case: ConformanceCase, check: str, who: str, exc: BaseException
) -> ConformanceFinding:
    """The verdict on what a failing call raised: only a FairlibError in time refuses."""
    shown = await failure_text(case, exc)
    if blew_the_bound(exc):
        return failed(check, f"{who} gave {shown}, which refuses nothing")
    if not exact_isinstance(exc, FairlibError):
        return failed(check, f"{who} raised {shown}, not a FairlibError")
    return passed(check, f"{who} raised {shown}")


async def traced(
    case: ConformanceCase,
    agent: AbstractAgent,
    turn: object,
    kind: type,
    seen: Callable[[Any], None],
) -> object:
    """One run of agent on turn through a TraceRecorder on its bus, under the bound.

    seen is called with each event of kind the bus carries during the run.
    """
    bus = await touch(case, lambda: agent.events)
    recorder = TraceRecorder(cast(AgentEventBus, bus))
    handle = recorder.bus.subscribe(kind, seen)
    try:
        return await bound(case, recorder.arun(agent, turn))
    finally:
        recorder.bus.unsubscribe(handle)


class _Binds(Protocol):
    def bind_event_bus(self, events: Optional[AgentEventBus], /) -> None: ...


class _Named(Protocol):
    @property
    def id(self) -> str: ...


async def bind_takes_a_bus_and_none(
    case: ConformanceCase, subject: _Binds, *buses: AgentEventBus
) -> str:
    """bind_event_bus answers None to each of buses, a fresh bus when none is given, then None."""
    for given in (*(buses or (AgentEventBus(),)), None):
        answer = await touch(case, lambda: subject.bind_event_bus(given))
        if answer is not None:
            raise Wrong("bind_event_bus returned a value; it returns None")
    return "bind_event_bus returned None for a bus and for None"


async def id_is_a_stable_name(
    case: ConformanceCase, subject: _Named, call: Callable[[], object], member: str
) -> str:
    """subject.id holds a name that reads the same after a second read and one call of member."""
    first = await touch(case, lambda: subject.id)
    if not exact_isinstance(first, str) or not exact_str(first).strip():
        shown = await touch(case, lambda: type_name(first))
        raise Wrong(f"id is a {shown} that holds no name")
    started = await started_call(case, call)
    if started is not None:
        try:
            await bound(case, started)
        except Exception as exc:
            if blew_the_bound(exc):
                raise
    second = await touch(case, lambda: subject.id)
    if not exact_isinstance(second, str) or exact_str(second) != exact_str(first):
        raise Wrong(f"id reads differently after a second read and a {member}")
    return f"id read {quoted(exact_str(first))} before and after a {member}"


async def _subject_raised(case: ConformanceCase, exc: BaseException) -> str:
    """The finding text for what reached the runner; re-raises what is the caller's."""
    if _is_the_callers(exc):
        raise exc
    if exact_isinstance(exc, asyncio.CancelledError):
        return "the subject let a cancellation escape that was not the suite's"
    return f"the check raised {await failure_text(case, exc)}"


async def _made(suite: Suite, case: ConformanceCase) -> Tuple[object, str]:
    """A subject from the case, and why there is none when the text is not empty."""
    try:
        arguments = await suite.make_arguments(case)
        made = await answered(case, lambda: case.make(*arguments))
    except Exception as exc:
        return None, f"making the subject raised {await failure_text(case, exc)}"
    wanted = suite.subject_type
    if wanted is not None and not exact_isinstance(made, wanted):
        shown = await touch(case, lambda: type_name(made))
        return None, f"make returned an instance of {shown}, not of {wanted.__name__}"
    return made, ""


async def _prepared(suite: Suite, case: ConformanceCase) -> Tuple[str, str]:
    """The report's subject, and why no check can run when the second text is not empty.

    make is called before any check: when it cannot make a subject, or two
    calls return one object, a check would see another's state, so every
    check fails with the reason.
    """
    subject = case.name if case.name is not None else suite.interface
    first, problem = await _made(suite, case)
    if problem:
        return subject, problem
    if case.name is None and suite.subject_type is not None:
        subject = await touch(case, lambda: type_name(first, suite.interface))
    if suite.fresh:
        second, problem = await _made(suite, case)
        if problem:
            return subject, problem
        if first is second:
            return subject, (
                "make returned the same object twice; each check needs a fresh subject"
            )
    return subject, ""


async def _finding(
    suite: Suite, case: ConformanceCase, check: Check
) -> ConformanceFinding:
    try:
        subject, problem = await _made(suite, case)
        if problem:
            return failed(check.name, problem)
        return await check.run(case, subject)
    except BaseException as exc:
        return failed(check.name, await _subject_raised(case, exc))


async def run_suite(suite: Suite[_C, _S], case: _C) -> ConformanceReport:
    """Run every check of the suite, in table order, and return the report."""
    try:
        subject, problem = await _prepared(suite, case)
    except BaseException as exc:
        subject = case.name if case.name is not None else suite.interface
        problem = await _subject_raised(case, exc)
    findings = []
    for check in suite.checks:
        if problem:
            findings.append(failed(check.name, problem))
        else:
            findings.append(await _finding(suite, case, check))
    return ConformanceReport(suite.interface, subject, tuple(findings))


# The suites' own tools and authorizer.

ECHO = "conformance_echo"


class EchoInput(BaseModel):
    """The input of the suites' own tools: one text."""

    text: str


class Echo(AbstractTool):
    """A suite's own tool: gives back the text it ran with.

    calls notes the text of every call and taints the taint it ran under; ran
    notes each text it gave back. With question set, a call that holds no
    answer first raises InputRequired asking it, with state. It refuses an
    empty text with ToolInvocationError.
    """

    description = "Give the text back."
    input_schema = EchoInput
    output_schema = TextResult

    def __init__(
        self,
        name: str = ECHO,
        side_effect: SideEffect = SideEffect.READ_ONLY,
        question: Optional[str] = None,
        state: JsonValue = None,
    ) -> None:
        self.name = name
        self.side_effect = side_effect
        self._question = question
        self._state = state
        self.calls: List[str] = []
        self.taints: List[Taint] = []
        self.ran: List[str] = []

    async def acall(
        self, tool_input: EchoInput, context: ToolCallContext
    ) -> ToolOutput:
        self.calls.append(tool_input.text)
        self.taints.append(context.taint)
        if self._question is not None and not context.responses:
            raise InputRequired(
                [InputRequest(prompt=self._question)], state=self._state
            )
        if not tool_input.text:
            raise ToolInvocationError(
                "There is no text to give back.", tool_name=self.name
            )
        self.ran.append(tool_input.text)
        return TextResult(result=tool_input.text)


class Asker(Authorizer):
    """A suite's own authorizer: asks prompt about the calls of tool and allows every other call.

    With tool None it asks about every call. With only set it asks only about
    a call whose input is only, so a person's rewrite meets an Allow. asked
    notes each request about tool.
    """

    def __init__(
        self,
        name: str,
        prompt: str,
        tool: Optional[str] = None,
        only: JsonValue = None,
    ) -> None:
        self.name = name
        self._prompt = prompt
        self._tool = tool
        self._only = only
        self.asked: List[AuthorizationRequest] = []

    async def authorize(self, request: AuthorizationRequest) -> Decision:
        if self._tool is not None and request.tool_name != self._tool:
            return Allow()
        self.asked.append(request)
        if self._only is None or request.tool_input == self._only:
            return Ask(self._prompt)
        return Allow()


class Delegates(AbstractTool):
    """A suite's own tool: hands its text to one call of tool in a worker run of its own, as a tool that awaits an agent does.

    The worker executor holds tool and manager, its run takes authorizers and
    its batch passes taint. It notes each worker call in calls and its result
    in results, and gives back the result's observation whether the call
    succeeded or not, as an agent reads a failed call and finishes. As an
    agent loop does, it raises the security refusal a worker call settles
    with, noted in refusals. It refuses an empty text with ToolInvocationError.
    """

    name = "conformance_delegate"
    description = "Hand the text to a worker and report what its call gave."
    input_schema = EchoInput
    output_schema = TextResult
    side_effect = SideEffect.READ_ONLY

    def __init__(
        self,
        tool: AbstractTool,
        *,
        manager: Optional[SecurityManager] = None,
        authorizers: Sequence[Authorizer] = (),
        taint: Taint = Taint.UNKNOWN,
    ) -> None:
        registry = ToolRegistry()
        registry.register_tool(tool)
        self._worker = ToolExecutor(registry, manager)
        self._tool_name = tool.name
        self._authorizers = tuple(authorizers)
        self._taint = taint
        self.calls: List[Action] = []
        self.results: List[ToolCallResult] = []
        self.refusals: List[FairlibError] = []

    async def acall(
        self, tool_input: EchoInput, context: ToolCallContext
    ) -> ToolOutput:
        if not tool_input.text:
            raise ToolInvocationError(
                "There is no text to hand on.", tool_name=self.name
            )
        call = Action(
            tool_name=self._tool_name,
            tool_input={"text": tool_input.text},
            call_id="conformance-worker-call",
        )
        self.calls.append(call)
        async with self._worker.run(authorizers=self._authorizers):
            (result,) = await self._worker.aexecute_batch([call], taint=self._taint)
        self.results.append(result)
        refusal = result.security_refusal
        if refusal is not None:
            self.refusals.append(refusal)
            raise refusal
        return TextResult(result=result.observation)
