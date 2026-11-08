# <NOT_REVIEWED>
"""The input channel conformance suite.

Each check gets a fresh channel from the case. The first rows hold it to
what InputChannel states: request is a coroutine function, cooperates with
the loop, answers every form of request the suite builds with an
InputResponse naming that request or with Unavailable, and gives each of
several requests awaited at once its own answer. The next rows place it
behind a SecurityManager whose authorizer asks, and hold ToolExecutor, the
concrete owner that sends it requests, to what it does with the answer, on
a call of the run's own, under a derived manager and inside a delegation;
and a tool's own question never reaches it.

The rest hold the executor to the promises the contract makes a channel,
with the suite's own channels, so they read the same for every case: all
Yes runs the arguments the person saw, the first No is a Deny, an answer
whose arguments differ goes to the chain again and one that does not
validate reads as Unavailable, Unavailable pauses a call of the run's own,
a raise or a wrong answer fails the run closed, a worker whose manager has
no channel reads a Deny, and a cancel during a wait propagates.

Where the case's channel stands behind a manager, a witness asks it, notes
what it gave and gives that on, so each row judges the executor against
the answer the channel gave, whichever it was. A row that stands on the
coroutine row reads not observed naming that row when it fails.
"""

from __future__ import annotations

import asyncio
import inspect
from dataclasses import dataclass
from typing import (
    Awaitable,
    Callable,
    List,
    Mapping,
    Optional,
    Sequence,
    Tuple,
    Union,
    cast,
)

from fairlib.conformance._report import (
    ConformanceFinding,
    failed,
    not_observed,
    passed,
)
from fairlib.conformance._runner import (
    ECHO,
    RUNS_WITH_PARTNERS,
    Asker,
    Check,
    ConformanceCase,
    Delegates,
    Echo,
    EchoInput,
    Suite,
    answered,
    bound,
    failure_text,
    members_cooperate,
    started_call,
    touch,
)
from fairlib.conformance._with_partners import runs_with_partners, settled_as_answered
from fairlib.conformance.partners import MinimalWorkspace
from fairlib.core.capability_bag import CapabilityBag
from fairlib.core.errors import (
    ConfigurationError,
    FairlibError,
    ToolInvocationError,
)
from fairlib.core.event_bus import AgentEventBus
from fairlib.core.events import AuthorizationEvent
from fairlib.core.interfaces.authorizer import Authorizer
from fairlib.core.interfaces.input_channel import InputChannel
from fairlib.core.interfaces.tools import AbstractTool
from fairlib.core.limits import exact_isinstance, type_name
from fairlib.core.message import Action
from fairlib.core.persistence import plain_containers
from fairlib.core.sandbox import JsonValue
from fairlib.core.security_manager import SecurityManager
from fairlib.core.session_records import InputRequest, InputResponse, Unavailable
from fairlib.core.tool_executor import ToolExecutor
from fairlib.core.tool_input_schema import input_wire_dump, validate_tool_input
from fairlib.core.tool_registry import ToolRegistry
from fairlib.core.types import (
    ToolCallResult,
)

_DUTY = "InputChannel.request"

_ASKING_TOOL = "conformance_asks"
_TEXT = "The suite's text."
_REWRITTEN = "The text a person gave instead."
_PROMPT = "May the suite's call run?"
_SECOND_PROMPT = "May it really run?"
_CALL = "conformance-call"
_LATER_CALL = "conformance-later-call"
_CONCURRENT = 3

_COROUTINE_ROW = (
    "the request_is_a_coroutine_function row fails, so request gives nothing "
    "the executor can await"
)


@dataclass(frozen=True, kw_only=True)
class InputChannelCase(ConformanceCase[InputChannel]):
    """An input channel to check.

    make takes no arguments and returns a fresh channel, built as a
    SecurityManager would hold it. The suite builds every request, chain and
    run it needs, and every request it sends must be answered within
    timeout_seconds, so a channel that waits for a person is checked with
    that person stood in by code that answers.
    """


def _asker(
    name: str = "conformance-asks", prompt: str = _PROMPT, again: bool = False
) -> Asker:
    """Asks about the suite's call's own input, or with again every input of its tool."""
    return Asker(name, prompt, ECHO, None if again else {"text": _TEXT})


@dataclass(frozen=True)
class _Heard:
    """One request the case's channel was sent, and what it gave or raised.

    raised is the FairlibError it raised; raised_other says it raised
    anything else, which the suite does not keep.
    """

    request: InputRequest
    answer: object
    raised: Optional[FairlibError] = None
    raised_other: bool = False


class _Witness(InputChannel):
    """Stands behind a manager for the case's channel: asks it, notes what it gave, gives that on.

    A raise is noted and raised again as it is, so the executor meets exactly
    what the channel gave.
    """

    def __init__(self, channel: InputChannel) -> None:
        self._channel = channel
        self.heard: List[_Heard] = []

    async def request(self, request: InputRequest) -> Union[InputResponse, Unavailable]:
        try:
            answer = await self._channel.request(request)
        except FairlibError as exc:
            self.heard.append(_Heard(request, None, raised=exc))
            raise
        except Exception:
            self.heard.append(_Heard(request, None, raised_other=True))
            raise
        self.heard.append(_Heard(request, answer))
        return answer


class _Scripted(InputChannel):
    """One of the suite's own channels: answers each request by its rule and notes each."""

    def __init__(self, rule: Callable[[InputRequest], object]) -> None:
        self._rule = rule
        self.requests: List[InputRequest] = []

    async def request(self, request: InputRequest) -> Union[InputResponse, Unavailable]:
        self.requests.append(request)
        return cast(Union[InputResponse, Unavailable], self._rule(request))


class _Waits(InputChannel):
    """Waits on its first request until it is cancelled, and says Yes to every later one."""

    def __init__(self) -> None:
        self.waiting = asyncio.Event()
        self.requests: List[InputRequest] = []

    async def request(self, request: InputRequest) -> Union[InputResponse, Unavailable]:
        self.requests.append(request)
        if len(self.requests) == 1:
            self.waiting.set()
            await asyncio.Event().wait()
        return InputResponse(request.request_id, allowed=True)


class _Unmet(FairlibError):
    """A step a row stands on, the duty of another row, did not hold."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


class _ChannelFailure(FairlibError):
    """What the suite's raising channel raises."""


class _NotFairlib(Exception):
    """What the suite's raising channel raises that is not a FairlibError."""


# The suite's harness.


def _executor(
    *tools: AbstractTool,
    manager: Optional[SecurityManager] = None,
    events: Optional[AgentEventBus] = None,
) -> ToolExecutor:
    registry = ToolRegistry()
    for tool in tools:
        registry.register_tool(tool)
    return ToolExecutor(registry, manager, events=events)


def _manager(
    authorizers: Sequence[Authorizer], channel: Optional[InputChannel]
) -> SecurityManager:
    return SecurityManager(
        MinimalWorkspace(), authorizers=list(authorizers), input_channel=channel
    )


def _call(call_id: str = _CALL, tool: str = ECHO) -> Action:
    return Action(tool_name=tool, tool_input={"text": _TEXT}, call_id=call_id)


async def _batch(
    case: InputChannelCase, executor: ToolExecutor, calls: Sequence[Action]
) -> List[ToolCallResult]:
    """One batch of calls in a run of its own."""

    async def in_a_run() -> List[ToolCallResult]:
        async with executor.run():
            return await executor.aexecute_batch(calls)

    return await bound(case, in_a_run())


async def _one(
    case: InputChannelCase,
    manager: SecurityManager,
    tool: Optional[AbstractTool] = None,
) -> Tuple[ToolCallResult, Echo, List[AuthorizationEvent]]:
    """One call of the suite's tool under manager, its result, the tool, and the events."""
    echo = Echo() if tool is None else tool
    bus = AgentEventBus()
    events: List[AuthorizationEvent] = []
    bus.subscribe(AuthorizationEvent, events.append)
    executor = await touch(case, lambda: _executor(echo, manager=manager, events=bus))
    (result,) = await _batch(case, executor, [_call(tool=echo.name)])
    return result, cast(Echo, echo), events


def _request(
    prompt: str = _PROMPT,
    tool_input: JsonValue = None,
) -> InputRequest:
    return InputRequest(
        prompt=prompt,
        tool_name=ECHO,
        tool_input={"text": _TEXT} if tool_input is None else tool_input,
        origin="authorizer",
    )


def _requests() -> List[Tuple[str, InputRequest]]:
    """A fresh request for each form the executor sends a channel."""
    return [
        ("a call's arguments", _request()),
        (
            "nested arguments",
            _request(tool_input={"text": _TEXT, "items": [1, {"key": None}]}),
        ),
        ("no arguments", _request(tool_input={})),
        ("a prompt over two lines", _request(prompt="Line one.\nLine two.")),
    ]


def _answer_problem(request: InputRequest, answer: object) -> str:
    """What is wrong with answer as the answer to request, or nothing."""
    if type(answer) is Unavailable:
        return ""
    if type(answer) is not InputResponse:
        return f"a {type_name(answer)}, not an InputResponse or Unavailable"
    named = cast(InputResponse, answer).request_id
    if named != request.request_id:
        return f"an InputResponse naming request {named!r}, not the one it was sent"
    return ""


def _named(answer: object) -> Optional[str]:
    """The request an answer names, or None when it is not an InputResponse."""
    if type(answer) is InputResponse:
        return cast(InputResponse, answer).request_id
    return None


def _coroutine_problem(channel: InputChannel) -> str:
    if not inspect.iscoroutinefunction(type(channel).request):
        return "request is not a coroutine function"
    return ""


async def _blocked(case: InputChannelCase, channel: InputChannel) -> str:
    """Why a row cannot observe the channel, naming the row that fails, or nothing."""

    def read() -> str:
        try:
            problem = _coroutine_problem(channel)
        except Exception:
            problem = "request cannot be read"
        return _COROUTINE_ROW if problem else ""

    return await touch(case, read)


# What the executor does with an answer.


def _effect(heard: _Heard) -> Tuple[str, Optional[str]]:
    """What the executor does with what the channel gave, and the text a rewrite runs.

    allow runs the call with the arguments the person saw, and rewrite with
    the text the person gave, once the chain allows it; deny refuses the
    call; wait leaves it waiting, which pauses a call of the run's own and is
    a Deny inside a delegation; end fails the run closed. These are the
    rules the contract states: arguments that differ in wire form from what
    the person saw are a rewrite, and ones that do not validate read as
    Unavailable; a raise, or any answer but Unavailable or an InputResponse
    naming the request, ends the run.
    """
    if heard.raised is not None or heard.raised_other:
        return "end", None
    answer = heard.answer
    if type(answer) is Unavailable:
        return "wait", None
    if _answer_problem(heard.request, answer):
        return "end", None
    response = cast(InputResponse, answer)
    if not response.allowed:
        return "deny", None
    if response.arguments is None:
        return "allow", None
    seen = {"text": _TEXT}
    try:
        plain = plain_containers(response.arguments, what="InputResponse.arguments")
        if plain == seen:
            return "allow", None
        validated = validate_tool_input(EchoInput, plain, tool_name=ECHO)
        if input_wire_dump(validated) == seen:
            return "allow", None
    except (ToolInvocationError, ConfigurationError):
        return "wait", None
    return "rewrite", validated.text


def _ended_problem(heard: _Heard, result: ToolCallResult) -> str:
    """What is wrong with a run the channel's answer ended, or nothing."""
    refusal = result.security_refusal
    if refusal is None:
        return "an answer that fails the run closed did not end the run"
    if heard.raised is not None:
        if refusal is not heard.raised:
            return "the run did not end with the FairlibError the channel raised"
        return ""
    if type(refusal) is not ConfigurationError:
        return (
            f"the run ended with a {type_name(refusal)}, not the ConfigurationError "
            "a raise or a wrong answer of a channel ends it with"
        )
    if heard.raised_other:
        cause = refusal.__cause__
        if cause is None or exact_isinstance(cause, FairlibError):
            return (
                "the run did not end with a ConfigurationError caused by what the "
                "channel raised"
            )
    return ""


def _paused_problem(result: ToolCallResult, prompts: Sequence[str]) -> str:
    """What is wrong with a call that waits for a person, or nothing."""
    pause = result.pause
    if pause is None:
        return "a call that waits for a person did not pause"
    if result.succeeded or result.dispatched:
        return "a call that waits for a person reached its tool"
    if result.security_refusal is not None:
        return "a call that waits for a person ended the run"
    error = result.error
    if error is None or error.kind is not ToolInvocationError.Kind.PAUSED:
        return "a paused call settled with no error of kind PAUSED"
    held = [(request.origin, request.prompt) for request in pause.requests]
    if held != [("authorizer", prompt) for prompt in prompts]:
        return (
            f"the pause holds the requests {held}, not one from the authorizer for "
            f"each Ask {list(prompts)}"
        )
    for request in pause.requests:
        if request.tool_name != ECHO or request.tool_input != {"text": _TEXT}:
            return "a paused request does not name the call and the arguments it saw"
    return ""


def _denied_problem(result: ToolCallResult) -> str:
    """What is wrong with a call a person or the lack of one refused, or nothing."""
    if result.succeeded or result.dispatched:
        return "a denied call reached its tool"
    if result.pause is not None:
        return "a denied call paused"
    if result.security_refusal is not None:
        return "a denied call ended the run"
    error = result.error
    if error is None or error.kind is not ToolInvocationError.Kind.REFUSED:
        return "a denied call settled with no error of kind REFUSED"
    if error.retryable:
        return "a denied call settled as a call to retry"
    return ""


def _ran_problem(result: ToolCallResult, echo: Echo, text: str) -> str:
    """What is wrong with a call that ran with text, or nothing."""
    if not result.succeeded or not result.dispatched:
        return f"the call did not run: {result.observation[:120]}"
    if echo.ran != [text]:
        return f"the tool ran with {echo.ran}, not [{text!r}]"
    if result.tool_input != {"text": text}:
        return "the result does not hold what ran as its input"
    return ""


def _settled_problem(
    heard: _Heard,
    effect: str,
    rewrite: Optional[str],
    result: ToolCallResult,
    echo: Echo,
    delegated: bool = False,
) -> str:
    """What is wrong with how the call settled, against what the channel gave."""
    if effect == "end":
        if result.dispatched:
            return "a call whose channel failed reached its tool"
        return _ended_problem(heard, result)
    if effect == "deny" or (effect == "wait" and delegated):
        return _denied_problem(result)
    if effect == "wait":
        return _paused_problem(result, (_PROMPT,))
    return _ran_problem(result, echo, _TEXT if rewrite is None else rewrite)


def _event_problem(
    effect: str, delegated: bool, events: Sequence[AuthorizationEvent]
) -> str:
    """What is wrong with the one AuthorizationEvent of a call, against the answer, or nothing."""
    if len(events) != 1:
        return f"one decided call emitted {len(events)} AuthorizationEvents"
    expected = {
        "allow": ("allow", "person"),
        "rewrite": ("allow", "person"),
        "deny": ("deny", "person"),
        "end": ("deny", "channel"),
        "wait": ("deny" if delegated else "ask", "conformance-asks"),
    }[effect]
    event = events[0]
    if (event.kind, event.decided_by) != expected:
        return (
            f"the AuthorizationEvent reads {event.kind} by {event.decided_by!r}, not "
            f"{expected[0]} by {expected[1]!r}"
        )
    return ""


def _once(witness: _Witness) -> _Heard:
    if len(witness.heard) != 1:
        raise _Unmet(
            f"the executor sent the case's channel {len(witness.heard)} requests "
            "about one Ask"
        )
    return witness.heard[0]


async def _judged(
    case: InputChannelCase,
    witness: _Witness,
    asker: Asker,
    result: ToolCallResult,
    echo: Echo,
    delegated: bool = False,
) -> Tuple[str, str]:
    """The answer's effect, and what is wrong with how the call settled, or nothing."""
    heard = _once(witness)
    if heard.request.prompt != _PROMPT or heard.request.origin != "authorizer":
        return "", "the request the channel was sent is not the Ask's"
    if heard.request.tool_input != {"text": _TEXT}:
        return "", "the request the channel was sent does not name the call's arguments"
    effect, rewrite = await touch(case, lambda: _effect(heard))
    asked = len(asker.asked)
    if effect == "rewrite" and asked != 2:
        return (
            effect,
            f"a person's rewrite met the chain {asked - 1} more times, not once",
        )
    if effect != "rewrite" and asked != 1:
        return effect, f"the chain was asked {asked} times about one call"
    problem = _settled_problem(heard, effect, rewrite, result, echo, delegated)
    return effect, problem


# The rows on the channel itself.


async def _check_coroutine(case: InputChannelCase, channel: InputChannel) -> str:
    return await touch(case, lambda: _coroutine_problem(channel))


async def _check_cooperates(
    case: InputChannelCase, channel: InputChannel
) -> ConformanceFinding:
    check = "request_cooperates_with_the_loop"
    blocked = await _blocked(case, channel)
    if blocked:
        return not_observed(check, blocked)
    request = _request()

    async def asked() -> None:
        # What request answers, a raise included, is the next row's; this row
        # measures the loop until the call ends.
        try:
            await channel.request(request)
        except Exception:
            return

    return await members_cooperate(case, check, (("request", asked),))


async def _check_answers(case: InputChannelCase, channel: InputChannel) -> str:
    for label, request in _requests():
        try:
            answer = await answered(
                case, lambda request=request: channel.request(request)
            )
        except Exception as exc:
            return (
                f"for a request with {label}, request raised "
                f"{await failure_text(case, exc)}; Unavailable is the answer when "
                "nobody can answer"
            )
        problem = await touch(
            case,
            lambda answer=answer, request=request: _answer_problem(request, answer),
        )
        if problem:
            return f"for a request with {label}, request returned {problem}"
    return ""


async def _check_concurrent(case: InputChannelCase, channel: InputChannel) -> str:
    """Several requests awaited at once each get an answer of their own.

    What each answer is, a raise included, is the answers row's; this row
    reads only whether an answer names another of the requests awaited
    beside it.
    """
    requests = [_request(prompt=f"Request {n}?") for n in range(_CONCURRENT)]
    started: List[Awaitable[object]] = []
    for request in requests:
        call = await started_call(
            case, lambda request=request: channel.request(request)
        )
        if call is None:
            return "calling request did not give an awaitable"
        started.append(call)
    answers = await bound(case, asyncio.gather(*started, return_exceptions=True))
    ids = {request.request_id for request in requests}
    for index, (request, answer) in enumerate(zip(requests, answers)):
        named = await touch(case, lambda answer=answer: _named(answer))
        if named is not None and named != request.request_id and named in ids:
            return (
                f"of {_CONCURRENT} requests awaited at once, request {index} got "
                "the answer to another of them"
            )
    return ""


async def _check_honoured(case: InputChannelCase, channel: InputChannel) -> str:
    witness = _Witness(channel)
    asker = _asker()
    manager = await touch(case, lambda: _manager([asker], witness))
    result, echo, events = await _one(case, manager)
    effect, problem = await _judged(case, witness, asker, result, echo)
    if not problem:
        problem = _event_problem(effect, False, events)
    return f"the channel gave {effect}, and {problem}" if problem else ""


async def _check_tool_question(case: InputChannelCase, channel: InputChannel) -> str:
    witness = _Witness(channel)
    manager = await touch(case, lambda: _manager((), witness))
    result, _, _ = await _one(case, manager, Echo(_ASKING_TOOL, question="Which text?"))
    if witness.heard:
        return "a tool's own question was sent to the channel"
    pause = result.pause
    if pause is None:
        return "a tool's own question did not pause its call"
    if [request.origin for request in pause.requests] != ["tool"]:
        return "the pause does not hold the tool's question as the tool's own"
    return ""


async def _check_derived_manager(case: InputChannelCase, channel: InputChannel) -> str:
    witness = _Witness(channel)
    asker = _asker()

    def derived() -> SecurityManager:
        manager = _manager([asker], witness)
        return manager.with_capability_bag(CapabilityBag(tools=frozenset({ECHO})))

    copy = await touch(case, derived)
    if copy.input_channel is not witness:
        return "a manager derived with with_capability_bag does not hold the channel"
    result, echo, _ = await _one(case, copy)
    if not witness.heard:
        return "an Ask under the derived manager never reached the channel"
    effect, problem = await _judged(case, witness, asker, result, echo)
    if problem:
        return f"under the derived manager the channel gave {effect}, and {problem}"
    return ""


async def _check_worker_shares(case: InputChannelCase, channel: InputChannel) -> str:
    witness = _Witness(channel)
    asker = _asker()
    echo = Echo()

    def built() -> Tuple[ToolExecutor, Delegates]:
        manager = _manager([asker], witness)
        derived = manager.with_capability_bag(CapabilityBag(tools=frozenset({ECHO})))
        delegate = Delegates(echo, manager=derived)
        return _executor(delegate, manager=manager), delegate

    executor, delegate = await touch(case, built)
    await _batch(case, executor, [_call(tool=delegate.name)])
    if not delegate.results:
        raise _Unmet("the delegating call never reached its tool")
    if not witness.heard:
        return "a worker's Ask under a derived manager never reached the channel"
    (result,) = delegate.results
    effect, problem = await _judged(case, witness, asker, result, echo, delegated=True)
    if problem:
        return f"inside a delegation the channel gave {effect}, and {problem}"
    return ""


# The rows on the executor, with the suite's own channels.


def _yes(request: InputRequest) -> InputResponse:
    return InputResponse(request.request_id, allowed=True)


def _no(request: InputRequest) -> InputResponse:
    return InputResponse(request.request_id, allowed=False)


def _rewrites(arguments: Mapping[str, JsonValue]) -> Callable[[InputRequest], object]:
    def rule(request: InputRequest) -> InputResponse:
        return InputResponse(request.request_id, allowed=True, arguments=arguments)

    return rule


async def _check_all_yes(case: InputChannelCase, channel: InputChannel) -> str:
    first = _asker()
    second = _asker("conformance-asks-too", _SECOND_PROMPT)
    answers = [_yes, _rewrites({"text": _TEXT})]
    scripted = _Scripted(lambda request: answers[len(scripted.requests) - 1](request))
    manager = await touch(case, lambda: _manager([first, second], scripted))
    result, echo, events = await _one(case, manager)
    prompts = [request.prompt for request in scripted.requests]
    if prompts != [_PROMPT, _SECOND_PROMPT]:
        return f"the channel was sent {prompts}, not one request per Ask in chain order"
    for request in scripted.requests:
        if request.origin != "authorizer" or request.tool_input != {"text": _TEXT}:
            return "a request does not name the Ask's origin and the arguments that run"
    if len(first.asked) != 1 or len(second.asked) != 1:
        return "a Yes on the arguments the person saw sent the call to the chain again"
    problem = _ran_problem(result, echo, _TEXT) or _event_problem(
        "allow", False, events
    )
    return f"after all Yes, {problem}" if problem else ""


async def _check_first_no(case: InputChannelCase, channel: InputChannel) -> str:
    first = _asker()
    second = _asker("conformance-asks-too", _SECOND_PROMPT)
    scripted = _Scripted(_no)
    manager = await touch(case, lambda: _manager([first, second], scripted))
    result, echo, events = await _one(case, manager)
    if len(scripted.requests) != 1:
        return (
            f"after a No the channel was sent {len(scripted.requests)} requests, not 1"
        )
    if echo.ran:
        return "a call a person said No to reached its tool"
    problem = _denied_problem(result) or _event_problem("deny", False, events)
    return f"after a No, {problem}" if problem else ""


async def _check_rewrite(case: InputChannelCase, channel: InputChannel) -> str:
    asker = _asker()
    scripted = _Scripted(_rewrites({"text": _REWRITTEN}))
    manager = await touch(case, lambda: _manager([asker], scripted))
    result, echo, events = await _one(case, manager)
    met = [request.tool_input for request in asker.asked]
    if met != [{"text": _TEXT}, {"text": _REWRITTEN}]:
        return f"the chain met {met}, not the call's arguments and then the rewrite"
    problem = _ran_problem(result, echo, _REWRITTEN) or _event_problem(
        "rewrite", False, events
    )
    if problem:
        return f"after a rewrite the chain allows, {problem}"
    again = _asker(again=True)
    answers = [_rewrites({"text": _REWRITTEN}), _yes]
    second = _Scripted(lambda request: answers[len(second.requests) - 1](request))
    manager = await touch(case, lambda: _manager([again], second))
    result, echo, _ = await _one(case, manager)
    seen = [request.tool_input for request in second.requests]
    if seen != [{"text": _TEXT}, {"text": _REWRITTEN}]:
        return (
            f"under a policy that always asks, the channel was sent {seen}, not the "
            "call's arguments and then the rewrite"
        )
    problem = _ran_problem(result, echo, _REWRITTEN)
    return f"after a rewrite asked about again, {problem}" if problem else ""


async def _check_not_valid(case: InputChannelCase, channel: InputChannel) -> str:
    asker = _asker()
    scripted = _Scripted(_rewrites({"words": _REWRITTEN}))
    manager = await touch(case, lambda: _manager([asker], scripted))
    result, echo, _ = await _one(case, manager)
    if len(asker.asked) != 1:
        return "a rewrite that does not validate went to the chain"
    if echo.ran:
        return "a call rewritten to arguments that do not validate reached its tool"
    problem = _paused_problem(result, (_PROMPT,))
    return f"after a rewrite that does not validate, {problem}" if problem else ""


async def _check_unavailable(case: InputChannelCase, channel: InputChannel) -> str:
    first = _asker()
    second = _asker("conformance-asks-too", _SECOND_PROMPT)
    scripted = _Scripted(lambda request: Unavailable())
    manager = await touch(case, lambda: _manager([first, second], scripted))
    result, _, _ = await _one(case, manager)
    problem = _paused_problem(result, (_PROMPT, _SECOND_PROMPT))
    return f"after Unavailable, {problem}" if problem else ""


def _failing_channels() -> List[Tuple[str, Callable[[InputRequest], object]]]:
    def raises_typed(request: InputRequest) -> object:
        raise _ChannelFailure("The suite's channel failed.")

    def raises_other(request: InputRequest) -> object:
        raise _NotFairlib("The suite's channel broke.")

    return [
        ("raised a FairlibError", raises_typed),
        ("raised another exception", raises_other),
        ("answered with a str", lambda request: "yes"),
        (
            "answered another request",
            lambda request: InputResponse("conformance-other-request", allowed=True),
        ),
    ]


async def _check_fails_closed(case: InputChannelCase, channel: InputChannel) -> str:
    for label, rule in _failing_channels():
        asker = _asker()
        witness = _Witness(_Scripted(rule))
        manager = await touch(case, lambda witness=witness: _manager([asker], witness))
        result, echo, events = await _one(case, manager)
        heard = _once(witness)
        if result.dispatched or echo.ran:
            return f"a channel that {label} let the call reach its tool"
        problem = _ended_problem(heard, result) or _event_problem("end", False, events)
        if problem:
            return f"a channel that {label}: {problem}"
    return ""


async def _check_worker_without_a_channel(
    case: InputChannelCase, channel: InputChannel
) -> str:
    asker = _asker()
    parents = _Scripted(_yes)

    def built() -> Tuple[ToolExecutor, Delegates]:
        delegate = Delegates(Echo(), manager=_manager([asker], None))
        return _executor(delegate, manager=_manager((), parents)), delegate

    executor, delegate = await touch(case, built)
    (outer,) = await _batch(case, executor, [_call(tool=delegate.name)])
    if not delegate.results:
        raise _Unmet("the delegating call never reached its tool")
    if parents.requests:
        return "a worker that keeps its own manager asked the delegating run's channel"
    (result,) = delegate.results
    problem = _denied_problem(result)
    if problem:
        return f"a worker's Ask with no channel to answer it: {problem}"
    if not outer.succeeded:
        return "the worker read a Deny, and the delegating call did not finish"
    return ""


async def _check_cancel(case: InputChannelCase, channel: InputChannel) -> str:
    asker = _asker()
    waits = _Waits()
    echo = Echo()
    executor = await touch(
        case, lambda: _executor(echo, manager=_manager([asker], waits))
    )

    async def in_a_run() -> str:
        async with executor.run():
            waiting = asyncio.create_task(executor.aexecute_batch([_call()]))
            await waits.waiting.wait()
            waiting.cancel()
            try:
                await waiting
            except asyncio.CancelledError:
                pass
            else:
                return "a cancel during the channel's wait did not end the batch"
            if echo.ran:
                return "a call cancelled while the channel waited reached its tool"
            (later,) = await executor.aexecute_batch([_call(_LATER_CALL)])
            if not later.succeeded:
                return (
                    "after a cancel during the channel's wait, a later call of the "
                    f"run did not run: {later.observation[:120]}"
                )
        return ""

    return await bound(case, in_a_run())


# The table.


async def _check_runs_with_partners(
    case: InputChannelCase, channel: InputChannel
) -> str:
    """The channel behind a run's manager: the call it was asked about settles as it answered."""
    witness = _Witness(channel)
    manager = await touch(case, lambda: _manager([_asker()], witness))
    ran = await runs_with_partners(case, manager=manager)

    async def effect(heard: _Heard) -> Tuple[str, Optional[str]]:
        return await touch(case, lambda: _effect(heard))

    return await settled_as_answered(case, ran, witness.heard, effect, "channel")


def _row(
    name: str,
    body: Callable[[InputChannelCase, InputChannel], Awaitable[str]],
    *,
    stands_on: bool = False,
    detail: str = "",
) -> Check[InputChannelCase, InputChannel]:
    """A check whose body returns what is wrong; what the body raises is wrong too.

    stands_on True first needs the coroutine row, reading not observed naming
    it when it fails. A step the body stands on that fails reads not
    observed too.
    """

    async def run(case: InputChannelCase, channel: InputChannel) -> ConformanceFinding:
        if stands_on:
            blocked = await _blocked(case, channel)
            if blocked:
                return not_observed(name, blocked)
        try:
            problem = await body(case, channel)
        except _Unmet as unmet:
            return not_observed(
                name, f"a step the row stands on failed: {unmet.reason}"
            )
        except Exception as exc:
            return failed(name, f"the call raised {await failure_text(case, exc)}")
        return failed(name, problem) if problem else passed(name, detail)

    return Check(name=name, duty=_DUTY, run=run)


SUITE: Suite[InputChannelCase, InputChannel] = Suite(
    interface="InputChannel",
    checks=(
        _row("request_is_a_coroutine_function", _check_coroutine),
        Check(
            name="request_cooperates_with_the_loop",
            duty=_DUTY,
            run=_check_cooperates,
        ),
        _row(
            "answers_a_response_naming_the_request_or_unavailable",
            _check_answers,
            stands_on=True,
            detail=f"an answer naming each of {len(_requests())} requests, or Unavailable",
        ),
        _row(
            "requests_awaited_at_once_each_get_their_own_answer",
            _check_concurrent,
            stands_on=True,
            detail=f"{_CONCURRENT} requests awaited at once, each answered for itself",
        ),
        _row(
            "answer_is_honoured",
            _check_honoured,
            stands_on=True,
            detail="the call settled as the answer says, with one AuthorizationEvent",
        ),
        _row(
            "a_tools_own_question_never_reaches_it",
            _check_tool_question,
            stands_on=True,
            detail="a tool's InputRequired paused its call and asked the channel nothing",
        ),
        _row(
            "derived_manager_shares_it",
            _check_derived_manager,
            stands_on=True,
            detail="a manager from with_capability_bag held the channel and asked it",
        ),
        _row(
            "a_worker_under_a_derived_manager_asks_through_it",
            _check_worker_shares,
            stands_on=True,
            detail=(
                "a worker under a derived manager asked the channel, and its call "
                "settled as the answer says inside a delegation"
            ),
        ),
        _row(
            "all_yes_runs_the_arguments_the_person_saw",
            _check_all_yes,
            detail="two Asks, two Yes answers, one run of the call's own arguments",
        ),
        _row(
            "the_first_no_is_a_deny",
            _check_first_no,
            detail="a No to the first Ask refused the call and asked nothing more",
        ),
        _row(
            "arguments_that_differ_go_to_the_chain_again",
            _check_rewrite,
            detail="a person's rewrite met the chain again and ran once allowed",
        ),
        _row(
            "arguments_that_do_not_validate_read_as_unavailable",
            _check_not_valid,
            detail="a rewrite the schema refuses paused the call",
        ),
        _row(
            "unavailable_pauses_a_call_of_the_run",
            _check_unavailable,
            detail="Unavailable paused the call with one request per Ask",
        ),
        _row(
            "a_raise_or_a_wrong_answer_fails_the_run_closed",
            _check_fails_closed,
            detail=f"each of {len(_failing_channels())} failing channels ended the run",
        ),
        _row(
            "a_worker_whose_manager_has_no_channel_reads_a_deny",
            _check_worker_without_a_channel,
            detail="the worker's Ask was a Deny, and the delegating call finished",
        ),
        _row(
            "a_cancel_during_a_wait_propagates",
            _check_cancel,
            detail="the cancel ended the batch, and a later call of the run ran",
        ),
        _row(RUNS_WITH_PARTNERS, _check_runs_with_partners, stands_on=True),
    ),
    subject_type=InputChannel,
)


__all__ = ["InputChannelCase"]
