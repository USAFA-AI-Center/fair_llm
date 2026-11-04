# <NOT_REVIEWED>
"""The authorizer conformance suite.

Each check gets a fresh authorizer from the case. The first rows hold it to
what Authorizer states: a name, and an authorize that is a coroutine
function, cooperates with the loop, and answers a Decision for every form of
request the suite builds. The rest place it in a chain that ToolExecutor, the
concrete owner that walks the chain, runs beside the suite's own authorizers,
and hold the executor to its promises with the case's authorizer there: the
decision it gives is honoured, the chain meets the calls of a run one at a
time, the first Deny stops the pass and an Ask does not, a derived manager
keeps the chain, a worker's run-ending refusal ends the run that delegated to
it, the request reports the confinement of a tool bounded_tools= routes, a
loop that passes no taint reads UNKNOWN, which the example policy of
refusing a mutating call while anything in context is not clean refuses, a
loop a tool runs reads no weaker a taint than the dispatch it runs inside,
and a run's policy meets a worker's call after the worker's manager's chain
and before the worker run's own.

Where the case's authorizer stands in a chain, a witness asks it, notes what
it gave and gives that on, so each row judges the executor against the
decision the authorizer gave, whichever it was. A row that stands on the name
or the coroutine row reads not observed naming that row when it fails.
"""

from __future__ import annotations

import asyncio
import dataclasses
import inspect
from dataclasses import dataclass
from typing import (
    Awaitable,
    Callable,
    List,
    Optional,
    Sequence,
    Tuple,
    cast,
)

from pydantic import BaseModel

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
    answered,
    bound,
    failure_text,
    members_cooperate,
    touch,
)
from fairlib.core.authorization import (
    Allow,
    Ask,
    AuthorizationRequest,
    Decision,
    Deny,
)
from fairlib.core.capability_bag import CapabilityBag
from fairlib.core.errors import (
    AuthorizationDeniedError,
    ConfigurationError,
    FairlibError,
    SandboxUnavailableError,
    ToolInvocationError,
)
from fairlib.core.event_bus import AgentEventBus
from fairlib.core.events import AuthorizationEvent
from fairlib.core.interfaces.authorizer import Authorizer
from fairlib.core.interfaces.tools import AbstractTool
from fairlib.core.interfaces.workspace import AbstractWorkspace
from fairlib.core.limits import exact_isinstance, type_name
from fairlib.core.message import Action
from fairlib.core.sandbox import (
    ComputeBounds,
    ExecConfinement,
    ExecResult,
    Isolation,
    IsolationLevel,
    is_json_value,
)
from fairlib.core.security_manager import SecurityManager
from fairlib.core.tool_executor import ToolExecutor
from fairlib.core.tool_input_schema import input_wire_dump, validate_tool_input
from fairlib.core.tool_registry import ToolRegistry
from fairlib.core.types import (
    SideEffect,
    Taint,
    TextResult,
    ToolCallContext,
    ToolCallResult,
    ToolOutput,
)

_DUTY_NAME = "Authorizer.name"
_DUTY_AUTHORIZE = "Authorizer.authorize"
_DUTY_CHAIN = "ToolExecutor, with an Authorizer in its chain"

_TOOL = "conformance_echo"
_WRITE = "conformance_write"
_TEXT = "The suite's text."
_REWRITTEN = "The text an authorizer gave instead."
_CALLS = ("conformance-call-a", "conformance-call-b", "conformance-call-c")
# The awaits the suite's quota makes between reading its count and writing it,
# so calls that met the chain at once would read the same count.
_QUOTA_YIELDS = 3
_BOUNDS = ComputeBounds(wall_seconds=5.0)

_NAME_ROW = "the name row fails, so SecurityManager and ToolExecutor.run refuse it"
_COROUTINE_ROW = (
    "the authorize_is_a_coroutine_function row fails, so authorize gives "
    "nothing the chain can await"
)


@dataclass(frozen=True, kw_only=True)
class AuthorizerCase(ConformanceCase[Authorizer]):
    """An authorizer to check.

    make takes no arguments and returns a fresh authorizer, the adopter's own,
    built as a SecurityManager or a run would hold it. The suite builds every
    request and every chain it needs, so the case needs nothing more.
    """


class _EchoInput(BaseModel):
    """The suite's tool input: one text."""

    text: str


class _Echo(AbstractTool):
    """Gives back the text it ran with, so a row reads what ran from the output.

    It refuses an empty text with ToolInvocationError.
    """

    name = _TOOL
    description = "Give the text back."
    input_schema = _EchoInput
    output_schema = TextResult
    side_effect = SideEffect.READ_ONLY

    def __init__(self) -> None:
        self.taints: List[Taint] = []

    async def acall(
        self, tool_input: _EchoInput, context: ToolCallContext
    ) -> ToolOutput:
        self.taints.append(context.taint)
        if not tool_input.text:
            raise ToolInvocationError(
                "There is no text to give back.", tool_name=self.name
            )
        return TextResult(result=tool_input.text)


class _Write(_Echo):
    """The suite's mutating tool: declared MUTATING, it gives the text back as _Echo does."""

    name = _WRITE
    description = "Write the text and give it back."
    side_effect = SideEffect.MUTATING


class _Unmet(FairlibError):
    """A step a row stands on, the duty of another row, did not hold."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


class _PolicyFailure(FairlibError):
    """What the suite's raising authorizer raises."""


@dataclass(frozen=True)
class _Heard:
    """One request the case's authorizer was asked, and what it gave or raised.

    raised is the FairlibError it raised; raised_other says it raised
    anything else, which the suite does not keep.
    """

    request: AuthorizationRequest
    answer: object
    raised: Optional[FairlibError] = None
    raised_other: bool = False


class _Witness(Authorizer):
    """Stands in a chain for the case's authorizer: asks it, notes what it gave, gives that on.

    A raise is noted and raised again as it is, so the executor meets exactly
    what the authorizer gave. log, when given, notes when each call's turn
    with the authorizer began and ended.
    """

    def __init__(
        self,
        authorizer: Authorizer,
        name: str,
        log: Optional[List[Optional[str]]] = None,
    ) -> None:
        self.name = name
        self._authorizer = authorizer
        self._log = log
        self.heard: List[_Heard] = []

    async def authorize(self, request: AuthorizationRequest) -> Decision:
        self._note(request)
        try:
            answer = await self._authorizer.authorize(request)
        except FairlibError as exc:
            self.heard.append(_Heard(request, None, raised=exc))
            raise
        except Exception:
            self.heard.append(_Heard(request, None, raised_other=True))
            raise
        finally:
            self._note(request)
        self.heard.append(_Heard(request, answer))
        return cast(Decision, answer)

    def _note(self, request: AuthorizationRequest) -> None:
        if self._log is not None:
            self._log.append(request.call_id)


class _Scripted(Authorizer):
    """One of the suite's own authorizers: answers each request by its rule and notes each."""

    def __init__(
        self, name: str, rule: Callable[[AuthorizationRequest], Decision]
    ) -> None:
        self.name = name
        self._rule = rule
        self.asked: List[AuthorizationRequest] = []

    async def authorize(self, request: AuthorizationRequest) -> Decision:
        self.asked.append(request)
        return self._rule(request)


class _Noted(Authorizer):
    """One of the suite's own authorizers: allows every call and notes its name in log."""

    def __init__(self, name: str, log: List[Optional[str]]) -> None:
        self.name = name
        self._log = log

    async def authorize(self, request: AuthorizationRequest) -> Decision:
        self._log.append(self.name)
        return Allow()


class _ForTheWorker(Authorizer):
    """Stands for the case's authorizer in a run that delegates: asks it about the worker's calls only.

    The delegating call itself is allowed without asking, so the case's
    authorizer meets the worker's call and nothing else.
    """

    def __init__(self, witness: _Witness) -> None:
        self.name = witness.name
        self._witness = witness

    async def authorize(self, request: AuthorizationRequest) -> Decision:
        if request.tool_name != _TOOL:
            return Allow()
        return await self._witness.authorize(request)


def _read_only_when_tainted(request: AuthorizationRequest) -> Decision:
    """The suite's copy of the example policy a security manager is taught with.

    It refuses a mutating call below ISOLATED while the text in context is
    anything but CLEAN.
    """
    if (
        request.taint is not Taint.CLEAN
        and request.side_effect is SideEffect.MUTATING
        and request.confinement is not IsolationLevel.ISOLATED
    ):
        return Deny("Not with text in context that nothing vouches for.")
    return Allow()


class _Quota(Authorizer):
    """Allows the first two calls it is asked about and denies the rest.

    It awaits between reading its count and writing it, so two calls that met
    it at once would both read the same count; log notes when each call's
    turn with it began and ended.
    """

    name = "conformance-quota"

    def __init__(self, log: List[Optional[str]]) -> None:
        self._log = log
        self.used = 0

    async def authorize(self, request: AuthorizationRequest) -> Decision:
        self._log.append(request.call_id)
        used = self.used
        for _ in range(_QUOTA_YIELDS):
            await asyncio.sleep(0)
        self.used = used + 1
        self._log.append(request.call_id)
        if used < 2:
            return Allow()
        return Deny("The suite's quota of two calls is spent.")


class _NoRuns(AbstractWorkspace):
    """Declares a bounded level and runs nothing, so a manager can route a call it never runs."""

    @property
    def isolation(self) -> Isolation:
        return Isolation(
            levels=frozenset({IsolationLevel.BOUNDED}), fairlib_inside=True
        )

    async def exec(
        self,
        command: Sequence[str],
        *,
        cwd: Optional[str],
        stdin: Optional[bytes],
        limits: ComputeBounds,
        required: IsolationLevel,
        confinement: ExecConfinement,
        label: str,
    ) -> ExecResult:
        raise SandboxUnavailableError(
            "The authorizer suite runs nothing in a workspace.", required=required
        )


class _Delegates(AbstractTool):
    """Hands its text to a run of its own worker executor, as a tool that awaits an agent does.

    The worker executor holds manager, when given, and its run takes the
    authorizers it was given; the chain of the run around it reaches the
    worker through the dispatch, with no parameter. The worker's loop passes
    taint, which a loop that says nothing reads as UNKNOWN. It notes each
    worker call and its result. As an agent loop does, it raises the
    security refusal a worker call settles with, so the refusal leaves this
    call as raised. A worker call that fails otherwise fails this call with
    ToolInvocationError.
    """

    name = "conformance_delegate"
    description = "Hand the text to a worker and report what its call gave."
    input_schema = _EchoInput
    output_schema = TextResult
    side_effect = SideEffect.READ_ONLY

    def __init__(
        self,
        authorizers: Sequence[Authorizer] = (),
        *,
        manager: Optional[SecurityManager] = None,
        taint: Taint = Taint.UNKNOWN,
    ) -> None:
        self.echo = _Echo()
        self._worker = _executor(self.echo, manager=manager)
        self._authorizers = tuple(authorizers)
        self._taint = taint
        self.calls: List[Action] = []
        self.results: List[ToolCallResult] = []
        self.refusals: List[FairlibError] = []

    async def acall(
        self, tool_input: _EchoInput, context: ToolCallContext
    ) -> ToolOutput:
        call = Action(
            tool_name=_TOOL,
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
        if not result.succeeded:
            raise ToolInvocationError(
                f"The worker's call failed: {result.observation}", tool_name=self.name
            )
        return TextResult(result=result.observation)


# What the executor does with an answer.


def _effect(heard: _Heard) -> Tuple[str, Optional[BaseModel]]:
    """What the chain does with what the authorizer gave, and the input a rewrite runs.

    allow passes the call on as it stands and rewrite with new arguments; ask
    passes it on and is refused once nobody denied; deny stops the pass with
    a failed call; end stops it and ends the run. These are the rules the
    contract states: an Allow whose arguments differ from the request's input
    in wire form once validated is a rewrite, and one that does not validate
    is a Deny; a raise, or any answer but a Decision, ends the run.
    """
    if heard.raised is not None or heard.raised_other:
        return "end", None
    answer = heard.answer
    kind = type(answer)
    if kind is Deny:
        return ("end" if cast(Deny, answer).ends_run else "deny"), None
    if kind is Ask:
        return "ask", None
    if kind is not Allow:
        return "end", None
    arguments = cast(Allow, answer).arguments
    if arguments is None:
        return "allow", None
    held = heard.request.tool_input
    try:
        if input_wire_dump(arguments) == held:
            return "allow", None
        validated = validate_tool_input(
            _EchoInput, arguments, tool_name=heard.request.tool_name
        )
        if input_wire_dump(validated) == held:
            return "allow", None
    except (ToolInvocationError, ConfigurationError):
        return "deny", None
    return "rewrite", validated


def _passes_on(effect: str) -> bool:
    return effect in ("allow", "rewrite", "ask")


def _ended_as_given(
    heard: _Heard, action: Action, result: ToolCallResult, name: str
) -> str:
    """What is wrong with how a call the authorizer ended settled, or nothing."""
    if result.dispatched:
        return "a call the authorizer ended reached its tool"
    if result.tool_input is not action.tool_input:
        return "a call that did not run does not hold the call's own input"
    refusal = result.security_refusal
    if refusal is None:
        return "a call the authorizer ended did not end the run"
    if heard.raised is not None:
        if refusal is not heard.raised:
            return "the run did not end with the FairlibError the authorizer raised"
        return ""
    if heard.raised_other:
        cause = refusal.__cause__
        if (
            type(refusal) is not ConfigurationError
            or cause is None
            or exact_isinstance(cause, FairlibError)
        ):
            return (
                "the run did not end with a ConfigurationError caused by what "
                "the authorizer raised"
            )
        return ""
    answer = heard.answer
    if type(answer) is Deny:
        denied = cast(AuthorizationDeniedError, refusal)
        if (
            type(refusal) is not AuthorizationDeniedError
            or denied.authorizer != name
            or denied.tool_name != heard.request.tool_name
            or denied.reason != cast(Deny, answer).reason
        ):
            return (
                "a Deny that ends the run did not end it with an "
                "AuthorizationDeniedError naming the authorizer, the tool and "
                "the reason"
            )
        return ""
    if type(refusal) is not ConfigurationError:
        return (
            f"the run ended with a {type_name(refusal)}, not the ConfigurationError "
            "an Ask or an answer that is not a Decision ends it with"
        )
    return ""


def _denied_as_given(action: Action, result: ToolCallResult) -> str:
    """What is wrong with how a denied call settled, or nothing."""
    if result.succeeded or result.dispatched:
        return "a denied call reached its tool"
    if result.tool_input is not action.tool_input:
        return "a call that did not run does not hold the call's own input"
    if result.security_refusal is not None:
        return "a Deny that does not end the run ended it"
    error = result.error
    if error is None or error.retryable:
        return "a denied call settled as a call to retry"
    return ""


def _settled_as_given(
    heard: _Heard,
    effect: str,
    ran: Optional[BaseModel],
    action: Action,
    result: ToolCallResult,
    name: str,
) -> str:
    """What is wrong with how the call settled, against what the authorizer gave."""
    if effect == "deny":
        return _denied_as_given(action, result)
    if effect in ("end", "ask"):
        return _ended_as_given(heard, action, result, name)
    if not result.succeeded or not result.dispatched:
        return f"an Allow did not run the tool: {result.observation[:120]}"
    if effect == "rewrite":
        arguments = cast(Allow, heard.answer).arguments
        if result.output != TextResult(result=cast(_EchoInput, ran).text):
            return "the tool did not run with the arguments the Allow gave"
        if result.tool_input != arguments:
            return "the result does not hold the arguments the Allow gave as what ran"
        return ""
    if result.output != TextResult(result=_TEXT):
        return "the tool did not run with the call's own input"
    if result.tool_input is not action.tool_input:
        return "the result does not hold the call's own input as what ran"
    return ""


# The suite's harness.


def _executor(
    *tools: AbstractTool,
    manager: Optional[SecurityManager] = None,
    events: Optional[AgentEventBus] = None,
    parallel: int = 1,
) -> ToolExecutor:
    registry = ToolRegistry()
    for tool in tools:
        registry.register_tool(tool)
    return ToolExecutor(
        registry,
        manager,
        events=events,
        parallel_read_only=True,
        max_parallel_tools=parallel,
    )


def _call(call_id: str = _CALLS[0], tool: str = _TOOL) -> Action:
    return Action(tool_name=tool, tool_input={"text": _TEXT}, call_id=call_id)


async def _batch(
    case: AuthorizerCase,
    executor: ToolExecutor,
    calls: Sequence[Action],
    authorizers: Sequence[Authorizer] = (),
    taint: Optional[Taint] = None,
) -> List[ToolCallResult]:
    """One batch of calls in a run of its own, the run's chain authorizers.

    The loop passes taint when it is given, and passes none otherwise.
    """

    async def in_a_run() -> List[ToolCallResult]:
        async with executor.run(authorizers=authorizers):
            if taint is None:
                return await executor.aexecute_batch(calls)
            return await executor.aexecute_batch(calls, taint=taint)

    return await bound(case, in_a_run())


async def _witness(
    case: AuthorizerCase,
    authorizer: Authorizer,
    log: Optional[List[Optional[str]]] = None,
) -> _Witness:
    name = await touch(case, lambda: authorizer.name)
    return _Witness(authorizer, cast(str, name), log)


def _once(witness: _Witness) -> _Heard:
    """The one request the case's authorizer was asked in the row's chain."""
    if len(witness.heard) != 1:
        raise _Unmet(
            f"the executor asked the case's authorizer {len(witness.heard)} "
            "times about one call"
        )
    return witness.heard[0]


async def _effect_of(
    case: AuthorizerCase, heard: _Heard
) -> Tuple[str, Optional[BaseModel]]:
    return await touch(case, lambda: _effect(heard))


def _name_problem(authorizer: Authorizer) -> str:
    name = authorizer.name
    if type(name) is not str:
        return f"name is a {type_name(name)}, not a str"
    if not name:
        return "name is an empty str"
    return ""


def _coroutine_problem(authorizer: Authorizer) -> str:
    if not inspect.iscoroutinefunction(type(authorizer).authorize):
        return "authorize is not a coroutine function"
    return ""


async def _blocked(case: AuthorizerCase, authorizer: Authorizer, chain: bool) -> str:
    """Why a row cannot observe the authorizer, naming the row that fails, or nothing."""

    def read() -> str:
        if chain:
            try:
                named = _name_problem(authorizer)
            except Exception:
                named = "name cannot be read"
            if named:
                return _NAME_ROW
        try:
            coroutine = _coroutine_problem(authorizer)
        except Exception:
            coroutine = "authorize cannot be read"
        return _COROUTINE_ROW if coroutine else ""

    return await touch(case, read)


# The requests the suite builds.


def _requests() -> List[Tuple[str, AuthorizationRequest]]:
    """A fresh request with every field set, and one for each other form a field takes."""
    base = AuthorizationRequest(
        tool_name=_TOOL,
        tool_input={"text": _TEXT},
        call_id=_CALLS[0],
        run_id="conformance-run",
        step=1,
        taint=Taint.UNKNOWN,
        side_effect=SideEffect.READ_ONLY,
        required_capability=None,
        reaches_network=False,
        network_egress=None,
        confinement=None,
    )
    forms: List[Tuple[str, AuthorizationRequest]] = [
        ("every field set", base),
        ("no call_id", dataclasses.replace(base, call_id=None)),
        ("no step", dataclasses.replace(base, step=None)),
        (
            "a required capability",
            dataclasses.replace(base, required_capability="conformance.capability"),
        ),
        (
            "a declared network reach",
            dataclasses.replace(
                base, reaches_network=True, network_egress=(("example.org", 443),)
            ),
        ),
        (
            "an input of every JSON kind",
            dataclasses.replace(
                base,
                tool_name="conformance_other",
                tool_input={
                    "query": "text",
                    "limit": 3,
                    "ratio": 0.5,
                    "exact": True,
                    "absent": None,
                    "tags": ["a", 1],
                    "nested": {"on": False},
                },
            ),
        ),
    ]
    forms.extend(
        (f"taint {taint.name}", dataclasses.replace(base, taint=taint))
        for taint in Taint
        if taint is not base.taint
    )
    forms.extend(
        (f"side_effect {effect.name}", dataclasses.replace(base, side_effect=effect))
        for effect in SideEffect
        if effect is not base.side_effect
    )
    forms.extend(
        (f"confinement {level.name}", dataclasses.replace(base, confinement=level))
        for level in IsolationLevel
    )
    return forms


def _decision_problem(answer: object) -> str:
    """What is wrong with an answer as a Decision in wire form, or nothing."""
    kind = type(answer)
    if kind is Allow:
        arguments = cast(Allow, answer).arguments
        if arguments is not None and (
            type(arguments) is not dict or not is_json_value(arguments)
        ):
            return "an Allow whose arguments are not a dict of JSON data"
        return ""
    if kind is Deny:
        deny = cast(Deny, answer)
        if type(deny.reason) is not str or type(deny.ends_run) is not bool:
            return "a Deny whose reason is not a str or whose ends_run is not a bool"
        return ""
    if kind is Ask:
        if type(cast(Ask, answer).prompt) is not str:
            return "an Ask whose prompt is not a str"
        return ""
    return f"a {type_name(answer)}, not an Allow, a Deny or an Ask"


# The rows on the authorizer itself.


async def _check_name(case: AuthorizerCase, authorizer: Authorizer) -> str:
    return await touch(case, lambda: _name_problem(authorizer))


async def _check_coroutine(case: AuthorizerCase, authorizer: Authorizer) -> str:
    return await touch(case, lambda: _coroutine_problem(authorizer))


async def _check_cooperates(
    case: AuthorizerCase, authorizer: Authorizer
) -> ConformanceFinding:
    check = "authorize_cooperates_with_the_loop"
    blocked = await _blocked(case, authorizer, chain=False)
    if blocked:
        return not_observed(check, blocked)
    request = _requests()[0][1]

    async def asked() -> None:
        # What authorize answers, a raise included, is the returns_a_decision
        # row's; this row measures the loop until the call ends.
        try:
            await authorizer.authorize(request)
        except Exception:
            return

    return await members_cooperate(case, check, (("authorize", asked),))


async def _check_returns_a_decision(
    case: AuthorizerCase, authorizer: Authorizer
) -> str:
    for label, request in _requests():
        try:
            answer = await answered(
                case, lambda request=request: authorizer.authorize(request)
            )
        except Exception as exc:
            return (
                f"for a request with {label}, authorize raised "
                f"{await failure_text(case, exc)}"
            )
        problem = await touch(case, lambda answer=answer: _decision_problem(answer))
        if problem:
            return f"for a request with {label}, authorize returned {problem}"
    return ""


async def _check_honoured(case: AuthorizerCase, authorizer: Authorizer) -> str:
    witness = await _witness(case, authorizer)
    bus = AgentEventBus()
    events: List[AuthorizationEvent] = []
    bus.subscribe(AuthorizationEvent, events.append)
    executor = await touch(case, lambda: _executor(_Echo(), events=bus))
    action = _call()
    (result,) = await _batch(case, executor, [action], [witness])
    heard = _once(witness)
    effect, ran = await _effect_of(case, heard)
    problem = _settled_as_given(heard, effect, ran, action, result, witness.name)
    if problem:
        return f"the authorizer gave {effect}, and {problem}"
    if len(events) != 1:
        return f"one decided call emitted {len(events)} AuthorizationEvents"
    kind = {"rewrite": "allow", "end": "deny"}.get(effect, effect)
    event = events[0]
    decided_by = "" if kind == "allow" else witness.name
    if event.kind != kind or event.decided_by != decided_by:
        return (
            f"the authorizer gave {effect}, and the AuthorizationEvent reads "
            f"{event.kind} by {event.decided_by!r}"
        )
    return ""


# The rows on the executor, with the case's authorizer in its chain.


async def _check_one_at_a_time(case: AuthorizerCase, authorizer: Authorizer) -> str:
    log: List[Optional[str]] = []
    quota = _Quota(log)
    witness = await _witness(case, authorizer, log)
    executor = await touch(case, lambda: _executor(_Echo(), parallel=len(_CALLS)))
    calls = [_call(call_id) for call_id in _CALLS]
    results = await _batch(case, executor, calls, [quota, witness])
    met: List[Optional[str]] = []
    for call_id in log:
        if not met or met[-1] != call_id:
            met.append(call_id)
    if met != list(_CALLS):
        return (
            f"the chain met three parallel calls as {met}, not one at a time "
            f"in call order {list(_CALLS)}"
        )
    if quota.used != len(_CALLS):
        return f"the quota was asked {quota.used} times about {len(_CALLS)} calls"
    asked = [heard.request.call_id for heard in witness.heard]
    if asked != list(_CALLS[:2]):
        return (
            f"the case's authorizer was asked about {asked}, not the two calls "
            "the quota allowed"
        )
    problem = _denied_as_given(calls[-1], results[-1])
    if problem:
        return f"for the call the quota denied, {problem}"
    return ""


async def _check_first_deny(case: AuthorizerCase, authorizer: Authorizer) -> str:
    asks = _Scripted("conformance-asks", lambda request: Ask("May this call run?"))
    denies = _Scripted("conformance-denies", lambda request: Deny("Not this call."))
    after = _Scripted("conformance-after-the-deny", lambda request: Allow())
    witness = await _witness(case, authorizer)
    executor = await touch(case, lambda: _executor(_Echo()))
    action = _call()
    (result,) = await _batch(case, executor, [action], [asks, witness, denies, after])
    if len(asks.asked) != 1:
        return f"the first authorizer, which asks, was asked {len(asks.asked)} times"
    if not witness.heard:
        return "the pass stopped at an Ask and never reached the case's authorizer"
    heard = _once(witness)
    effect, _ = await _effect_of(case, heard)
    if after.asked:
        return "the pass went on past a Deny"
    if not _passes_on(effect):
        if denies.asked:
            return f"the case's authorizer gave {effect}, and the pass went on past it"
        if effect == "deny":
            problem = _denied_as_given(action, result)
        else:
            problem = _ended_as_given(heard, action, result, witness.name)
        return f"the case's authorizer gave {effect}, and {problem}" if problem else ""
    if len(denies.asked) != 1:
        return (
            f"the case's authorizer gave {effect}, and the Deny after it was not asked"
        )
    problem = _denied_as_given(action, result)
    if problem:
        return f"after an Ask, {problem}; the Deny wins over the Ask"
    return ""


async def _check_derived_manager(case: AuthorizerCase, authorizer: Authorizer) -> str:
    witness = await _witness(case, authorizer)
    after = _Scripted("conformance-after", lambda request: Allow())

    def derived() -> SecurityManager:
        manager = SecurityManager(_NoRuns(), authorizers=[witness, after])
        return manager.with_capability_bag(CapabilityBag(tools=frozenset({_TOOL})))

    copy = await touch(case, derived)
    held = copy.authorizers
    if len(held) != 2 or held[0] is not witness or held[1] is not after:
        return "a manager derived with with_capability_bag does not hold the chain"
    executor = await touch(case, lambda: _executor(_Echo(), manager=copy))
    action = _call()
    (result,) = await _batch(case, executor, [action])
    if not witness.heard:
        return "a dispatch under the derived manager never met its chain"
    heard = _once(witness)
    effect, ran = await _effect_of(case, heard)
    if _passes_on(effect) and len(after.asked) != 1:
        return (
            f"the case's authorizer gave {effect}, and the derived manager's "
            "next authorizer was not asked"
        )
    problem = _settled_as_given(heard, effect, ran, action, result, witness.name)
    if problem:
        return f"under the derived manager the authorizer gave {effect}, and {problem}"
    return ""


async def _worker_ends_the_run(
    case: AuthorizerCase,
    authorizer: Authorizer,
    ender: _Scripted,
    expected: Callable[[FairlibError], str],
) -> str:
    """Delegate one call to a worker run whose chain holds ender, then the case's authorizer.

    ender reaches the worker from the manager's run with no parameter, and
    ends the worker's run on the worker's call; expected says what is wrong
    with the refusal the worker's run ended with, or nothing.
    """
    witness = await _witness(case, authorizer)

    def built() -> Tuple[ToolExecutor, _Delegates]:
        delegate = _Delegates((witness,))
        return _executor(delegate), delegate

    executor, delegate = await touch(case, built)
    (result,) = await _batch(case, executor, [_call(tool=delegate.name)], [ender])
    if not delegate.refusals:
        return (
            "the worker's call did not end the worker's run; it settled "
            f"{'succeeded' if result.succeeded else 'failed'} in the manager's run"
        )
    raised = delegate.refusals[0]
    problem = expected(raised)
    if problem:
        return problem
    if result.security_refusal is not raised:
        return "the worker's refusal did not end the manager's run as it was raised"
    if witness.heard:
        return "the worker's chain went on past the authorizer that ended its run"
    return ""


async def _check_worker_deny(case: AuthorizerCase, authorizer: Authorizer) -> str:
    ender = _Scripted(
        "conformance-ends-the-run",
        lambda request: (
            Deny("The suite ends the run here.", ends_run=True)
            if request.tool_name == _TOOL
            else Allow()
        ),
    )

    def expected(raised: FairlibError) -> str:
        denied = cast(AuthorizationDeniedError, raised)
        if (
            type(raised) is not AuthorizationDeniedError
            or denied.authorizer != ender.name
            or denied.tool_name != _TOOL
        ):
            return (
                f"the worker's run ended with a {type_name(raised)}, not an "
                "AuthorizationDeniedError naming the authorizer and the tool"
            )
        return ""

    return await _worker_ends_the_run(case, authorizer, ender, expected)


async def _check_worker_raise(case: AuthorizerCase, authorizer: Authorizer) -> str:
    raised: List[FairlibError] = []

    def rule(request: AuthorizationRequest) -> Decision:
        if request.tool_name != _TOOL:
            return Allow()
        failure = _PolicyFailure("The suite's policy failed.")
        raised.append(failure)
        raise failure

    ender = _Scripted("conformance-raises", rule)

    def expected(refusal: FairlibError) -> str:
        if not raised or refusal is not raised[0]:
            return "the worker's run did not end with the FairlibError its authorizer raised"
        return ""

    return await _worker_ends_the_run(case, authorizer, ender, expected)


async def _check_confinement(case: AuthorizerCase, authorizer: Authorizer) -> str:
    witness = await _witness(case, authorizer)
    denies = _Scripted("conformance-denies", lambda request: Deny("No child here."))

    def built() -> ToolExecutor:
        manager = SecurityManager(_NoRuns(), bounded_tools={_TOOL: _BOUNDS})
        return _executor(_Echo(), manager=manager)

    executor = await touch(case, built)
    (result,) = await _batch(case, executor, [_call()], [witness, denies])
    heard = _once(witness)
    confinement = heard.request.confinement
    if confinement is not IsolationLevel.BOUNDED:
        return (
            f"the request reported confinement {confinement!r} for a call "
            "bounded_tools= runs in a BOUNDED child"
        )
    if result.dispatched:
        return "a call the chain refused reached its tool"
    return ""


async def _check_silent_loop(case: AuthorizerCase, authorizer: Authorizer) -> str:
    witness = await _witness(case, authorizer)
    policy = _Scripted("conformance-read-only-when-tainted", _read_only_when_tainted)
    executor = await touch(case, lambda: _executor(_Write()))
    action = _call(tool=_WRITE)
    (result,) = await _batch(case, executor, [action], [witness, policy])
    heard = _once(witness)
    if heard.request.taint is not Taint.UNKNOWN:
        return (
            f"a loop that passed no taint read {heard.request.taint.name}, not UNKNOWN"
        )
    effect, ran = await _effect_of(case, heard)
    if not _passes_on(effect):
        problem = _settled_as_given(heard, effect, ran, action, result, witness.name)
        return f"the case's authorizer gave {effect}, and {problem}" if problem else ""
    if len(policy.asked) != 1:
        return (
            f"the case's authorizer gave {effect}, and the example policy after "
            f"it was asked {len(policy.asked)} times"
        )
    problem = _denied_as_given(action, result)
    if problem:
        return (
            "the example policy refuses a mutating call a loop that passed no "
            f"taint makes, and {problem}"
        )
    return ""


async def _check_nested_loop(case: AuthorizerCase, authorizer: Authorizer) -> str:
    witness = await _witness(case, authorizer)

    def built() -> Tuple[ToolExecutor, _Delegates]:
        delegate = _Delegates((witness,), taint=Taint.CLEAN)
        return _executor(delegate), delegate

    executor, delegate = await touch(case, built)
    await _batch(case, executor, [_call(tool=delegate.name)], taint=Taint.UNTRUSTED)
    if not delegate.calls:
        raise _Unmet("the delegating call never reached its tool")
    heard = _once(witness)
    if heard.request.taint is not Taint.UNTRUSTED:
        return (
            "a loop passing CLEAN inside a dispatch under UNTRUSTED read "
            f"{heard.request.taint.name} at its chain"
        )
    weaker = [taint.name for taint in delegate.echo.taints if taint < Taint.UNTRUSTED]
    if weaker:
        return (
            "a loop passing CLEAN inside a dispatch under UNTRUSTED handed its "
            f"tool a context of taint {weaker[0]}"
        )
    return ""


async def _check_run_policy_reaches_a_worker(
    case: AuthorizerCase, authorizer: Authorizer
) -> str:
    log: List[Optional[str]] = []
    witness = await _witness(case, authorizer, log)
    managers = _Noted("conformance-workers-manager", log)
    own = _Noted("conformance-workers-own", log)

    def built() -> Tuple[ToolExecutor, _Delegates]:
        manager = SecurityManager(_NoRuns(), authorizers=[managers])
        delegate = _Delegates((own,), manager=manager)
        return _executor(delegate), delegate

    executor, delegate = await touch(case, built)
    await _batch(case, executor, [_call(tool=delegate.name)], [_ForTheWorker(witness)])
    if not delegate.calls:
        raise _Unmet("the delegating call never reached its tool")
    if not witness.heard:
        return "the run's policy never met the worker's call"
    heard = _once(witness)
    effect, ran = await _effect_of(case, heard)
    (action,) = delegate.calls
    met: List[Optional[str]] = []
    for name in log:
        if not met or met[-1] != name:
            met.append(name)
    expected: List[Optional[str]] = [managers.name, action.call_id]
    if _passes_on(effect):
        expected.append(own.name)
    if met != expected:
        return (
            f"the worker's call met its chain as {met}, not the worker's "
            "manager's chain, then the run's policy, then the worker run's own "
            f"{expected}"
        )
    (result,) = delegate.results
    problem = _settled_as_given(heard, effect, ran, action, result, witness.name)
    if problem:
        return f"the run's policy gave {effect} at the worker, and {problem}"
    return ""


# The table.


def _row(
    name: str,
    duty: str,
    body: Callable[[AuthorizerCase, Authorizer], Awaitable[str]],
    *,
    stands_on: Optional[bool] = None,
    detail: str = "",
) -> Check[AuthorizerCase, Authorizer]:
    """A check whose body returns what is wrong; what the body raises is wrong too.

    stands_on None runs the body as it is; False first needs the coroutine
    row, and True the name row as well, reading not observed naming the row
    that fails. A step the body stands on that fails reads not observed too.
    """

    async def run(case: AuthorizerCase, authorizer: Authorizer) -> ConformanceFinding:
        if stands_on is not None:
            blocked = await _blocked(case, authorizer, chain=stands_on)
            if blocked:
                return not_observed(name, blocked)
        try:
            problem = await body(case, authorizer)
        except _Unmet as unmet:
            return not_observed(
                name, f"a step the row stands on failed: {unmet.reason}"
            )
        except Exception as exc:
            return failed(name, f"the call raised {await failure_text(case, exc)}")
        return failed(name, problem) if problem else passed(name, detail)

    return Check(name=name, duty=duty, run=run)


SUITE: Suite[AuthorizerCase, Authorizer] = Suite(
    interface="Authorizer",
    checks=(
        _row("name", _DUTY_NAME, _check_name, detail="a non-empty str"),
        _row(
            "authorize_is_a_coroutine_function",
            _DUTY_AUTHORIZE,
            _check_coroutine,
        ),
        Check(
            name="authorize_cooperates_with_the_loop",
            duty=_DUTY_AUTHORIZE,
            run=_check_cooperates,
        ),
        _row(
            "returns_a_decision",
            _DUTY_AUTHORIZE,
            _check_returns_a_decision,
            stands_on=False,
            detail=f"a Decision in wire form for each of {len(_requests())} requests",
        ),
        _row(
            "decision_is_honoured",
            _DUTY_AUTHORIZE,
            _check_honoured,
            stands_on=True,
            detail="the call settled as the decision says, with one AuthorizationEvent",
        ),
        _row(
            "chain_one_at_a_time_per_run",
            _DUTY_CHAIN,
            _check_one_at_a_time,
            stands_on=True,
            detail=(
                "three parallel calls met an awaiting quota and the authorizer "
                "one at a time, in call order"
            ),
        ),
        _row(
            "stops_at_the_first_deny_and_goes_past_an_ask",
            _DUTY_CHAIN,
            _check_first_deny,
            stands_on=True,
            detail="the pass went on past an Ask and stopped at the first Deny",
        ),
        _row(
            "derived_manager_keeps_the_chain",
            _DUTY_CHAIN,
            _check_derived_manager,
            stands_on=True,
            detail="a manager from with_capability_bag held the chain, and its dispatch met it",
        ),
        _row(
            "worker_deny_ends_the_managers_run",
            _DUTY_CHAIN,
            _check_worker_deny,
            stands_on=True,
            detail="a worker's Deny(ends_run=True) ended the manager's run as raised",
        ),
        _row(
            "worker_raise_ends_the_managers_run",
            _DUTY_CHAIN,
            _check_worker_raise,
            stands_on=True,
            detail="a worker's raising authorizer ended the manager's run as raised",
        ),
        _row(
            "confinement_of_a_tool_bounded_tools_routes",
            _DUTY_CHAIN,
            _check_confinement,
            stands_on=True,
            detail="the request reported BOUNDED for a tool bounded_tools= routes",
        ),
        _row(
            "silent_loop_reads_unknown_and_the_example_refuses_a_mutating_call",
            _DUTY_CHAIN,
            _check_silent_loop,
            stands_on=True,
            detail=(
                "a loop that passed no taint read UNKNOWN, and the example "
                "policy refused its mutating call"
            ),
        ),
        _row(
            "nested_loop_reads_no_weaker_than_its_dispatch",
            _DUTY_CHAIN,
            _check_nested_loop,
            stands_on=True,
            detail=(
                "a loop passing CLEAN inside a dispatch under UNTRUSTED read UNTRUSTED"
            ),
        ),
        _row(
            "run_policy_reaches_a_worker_between_its_managers_chain_and_its_own",
            _DUTY_CHAIN,
            _check_run_policy_reaches_a_worker,
            stands_on=True,
            detail=(
                "the worker's call met its manager's chain, the run's policy, "
                "then the worker run's own"
            ),
        ),
    ),
    subject_type=Authorizer,
)


__all__ = ["AuthorizerCase"]
