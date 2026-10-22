# <NOT_REVIEWED>
"""The chat-model (adapter) conformance suite.

Every check is written against the AbstractChatModel contract in
fairlib.core.interfaces.llm, never against a particular provider. A check
never raises: its verdict is a ConformanceFinding, and the findings for one
adapter form a ConformanceReport, so a failing adapter is described rather
than thrown. The suite is pytest-free so it can be imported from any test
runner, a notebook, or a demo.

Static checks read the declared surface: the call methods, the capability
dict, the config description, and the token estimator. Behavioral checks
call the adapter on the sample messages a ChatModelConformanceCase supplies
and are reported as skipped when the case supplies no way to observe them,
so an adapter without a recording transport still gets its declaration
checked. A check that could not observe the property it names reports
skipped, never passed, so a green line is always evidence.

The adapter under test is untrusted: every attribute is read under a
guard, every rendered text is measured as an exact str, and a case may set
timeout_seconds so a call that never returns is a finding instead of a
hang. Every synchronous touch of the model - a surface read, the
attribute lookup that produces a call, the construction of a coroutine or
iterator - runs on its own daemon thread so the bound fires even when the
touch blocks, and an abandoned touch never holds the loop, the report, or
interpreter exit. The case's hooks, the recorded payload's repr, and the
reads of the replies and chunks the model returns are equally under the
model's control, so they run off the loop the same way; an async body
that never yields to the loop cannot be preempted from inside it, and
the loop check reports the shape when it can see it.

Evidence for the wire-level checks (system-message delivery, message order,
statelessness, vision image carriage, tool-turn carriage) comes from the
case's recorded_request hook:
whatever object the case's transport recorded for the most recent call,
rendered with repr and searched as text, so the checks stay
provider-agnostic. The vision check sends a sample message carrying image
bytes: a model declaring the vision capability must show each image in the
recorded payload (as base64 text or the raw bytes literal, the two shapes
provider payloads carry), and a model not declaring it must refuse the
message with a FairlibError - images are carried or refused, never
silently dropped.
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import inspect
import tempfile
import threading
import time
from dataclasses import dataclass, fields
from enum import Enum
from pathlib import Path
from typing import (
    Any,
    AsyncIterator,
    Awaitable,
    Callable,
    ContextManager,
    Dict,
    Iterator,
    List,
    Optional,
    Set,
    Tuple,
    TypeVar,
    cast,
)

from fairlib.conformance._bounded import CallDeadlineError, bounded_await, off_loop
from fairlib.conformance.tools import (
    CheckStatus,
    ConformanceFinding,
    ConformanceReport,
)
from fairlib.core.budget import CostBudget, CostRates
from fairlib.core.capability_bag import CapabilityBag
from fairlib.core.errors import (
    AdapterError,
    CapabilityDeniedError,
    ConfigurationError,
    DegradedResponse,
    FairlibError,
    GrantKind,
)
from fairlib.core.event_bus import AgentEventBus
from fairlib.core.events import (
    CapabilityDeniedEvent,
    ModelInvocationEvent,
    ModelInvocationOutcome,
    ModelRequestEvent,
    StreamSource,
)
from fairlib.core.generation_options import (
    CALL_ONLY_OPTION_NAMES,
    GENERATION_OPTION_NAMES,
    generation_options_scope,
)
from fairlib.core.interfaces.llm import (
    AbstractChatModel,
    ModelCapabilities,
    ModelDescription,
    _concurrency_floor,
    _provider_option_aliases,
    _provider_option_names,
    declares_response_schema,
)
from fairlib.core.limits import (
    bounded,
    exact_isinstance,
    exact_str,
    exception_text,
    exception_type_name,
    type_name,
)
from fairlib.core.message import ROLE_VOCABULARY, Message, Usage
from fairlib.core.model_invocation import (
    failure_usage,
    request_digest,
    response_schema_digest,
)
from fairlib.core.security_context import security_manager_scope
from fairlib.core.streaming import consume_model_stream
from fairlib.modules.security.basic_security_manager import BasicSecurityManager

# Wall-clock budget past which a call that never yields to the event loop is
# a blocking body; shorter calls cannot be told apart from a cooperative one.
_BLOCKING_BUDGET_SECONDS = 0.05
_TICK_SECONDS = 0.005
_SNIPPET_CHARS = 80

_T = TypeVar("_T")


def default_sample_messages() -> List[Message]:
    """A two-message sample with a system turn the delivery check can trace."""
    return [
        Message(role="system", content="You are a conformance fixture."),
        Message(role="user", content="Reply with one short word."),
    ]


def _resolve(future: "asyncio.Future[None]") -> None:
    """Wake one waiting holder, on its own loop; a future already done is left."""
    if not future.done():
        future.set_result(None)


class ConcurrencyGate:
    """Holds the calls a case's fake transport serves until enough are in flight together.

    The concurrent_calls check builds one gate per batch of calls and hands
    it to the case's concurrency_gate hook, which installs it in the fake
    transport: a reply served on a thread is wrapped in hold(), a reply
    served by a task in ahold(). The gate opens when the number of holders
    inside it at once reaches target, never on arrivals alone, so a holder
    that left and came back cannot open it. Until then each holder waits,
    bounded by wait_seconds; the first wait that runs out expires the gate
    and releases every holder, so a bound below target ends the batch
    rather than hanging it. One lock guards the count, so holders on
    several threads and several event loops share one gate, and a waiting
    task is woken on its own loop. A release never raises.

    The gate sees a bound in the code between the call and the fake (a
    lock, a semaphore, an executor), not a pool inside the transport the
    fake replaces.

    Attributes:
        target: The number of holders inside at once that opens the gate.
        opened: Whether that many were inside at once.
        expired: Whether a wait ran out before the gate opened.
        peak: The most holders that were inside at once.
    """

    def __init__(self, target: int, wait_seconds: float = 10.0) -> None:
        """
        Args:
            target: A positive int, the holders inside at once that open it.
            wait_seconds: How long a holder waits for the gate to open; a
                positive finite number.

        Raises:
            ConfigurationError: When target is not a positive int or
                wait_seconds is not a positive finite number.
        """
        if type(target) is not int or target <= 0:
            raise ConfigurationError("ConcurrencyGate target must be a positive int.")
        if (
            type(wait_seconds) not in (int, float)
            or not wait_seconds > 0
            or wait_seconds == float("inf")
        ):
            raise ConfigurationError(
                "ConcurrencyGate wait_seconds must be a positive finite number."
            )
        self._target = target
        self._wait_seconds = float(wait_seconds)
        self._condition = threading.Condition()
        self._inside = 0
        self._peak = 0
        self._opened = False
        self._expired = False
        self._waiters: List[Tuple[asyncio.AbstractEventLoop, asyncio.Future[None]]] = []

    @property
    def target(self) -> int:
        return self._target

    @property
    def opened(self) -> bool:
        with self._condition:
            return self._opened

    @property
    def expired(self) -> bool:
        with self._condition:
            return self._expired

    @property
    def peak(self) -> int:
        with self._condition:
            return self._peak

    def _released(self) -> bool:
        return self._opened or self._expired

    def _wake_locked(self) -> None:
        """Wake every waiting thread and task; called with the lock held."""
        self._condition.notify_all()
        waiters, self._waiters = self._waiters, []
        for loop, future in waiters:
            try:
                loop.call_soon_threadsafe(_resolve, future)
            except RuntimeError:
                # A closed loop has no task left waiting on it.
                pass

    def _enter_locked(self) -> None:
        self._inside += 1
        self._peak = max(self._peak, self._inside)
        if not self._opened and self._inside >= self._target:
            self._opened = True
            self._wake_locked()

    def _expire_locked(self) -> None:
        if not self._released():
            self._expired = True
            self._wake_locked()

    @contextlib.contextmanager
    def hold(self) -> Iterator[None]:
        """Wait, on the calling thread, until the gate opens or expires; then run the body."""
        with self._condition:
            self._enter_locked()
            deadline = time.monotonic() + self._wait_seconds
            try:
                while not self._released():
                    left = deadline - time.monotonic()
                    if left <= 0:
                        self._expire_locked()
                        break
                    self._condition.wait(left)
            except BaseException:
                self._inside -= 1
                raise
        try:
            yield
        finally:
            with self._condition:
                self._inside -= 1

    @contextlib.asynccontextmanager
    async def ahold(self) -> AsyncIterator[None]:
        """Wait, on the running loop, until the gate opens or expires; then run the body."""
        loop = asyncio.get_running_loop()
        future: asyncio.Future[None] = loop.create_future()
        entry = (loop, future)
        with self._condition:
            self._enter_locked()
            if self._released():
                future.set_result(None)
            else:
                self._waiters.append(entry)
        try:
            try:
                await asyncio.wait_for(future, self._wait_seconds)
            except asyncio.TimeoutError:
                with self._condition:
                    self._expire_locked()
            yield
        finally:
            # On this loop, before it can close, so no release reaches a
            # holder that has gone.
            with self._condition:
                if entry in self._waiters:
                    self._waiters.remove(entry)
                self._inside -= 1


@dataclass(frozen=True)
class ChatModelConformanceCase:
    """What the suite needs to know about one chat model.

    The behavioral checks call the model up to one hundred and five times
    per report (invoke 18, ainvoke 64, stream 11 and astream 12 when the case
    supplies a recorded request, a failure mode, a billed failure mode and
    a vision sample, and
    the model declares streaming, tool_results, a stop-sequence limit and
    response_schema; generation_option_handling spends one call per name of
    the neutral vocabulary, and response_schema_handling six on ainvoke:
    one plain schema and five probe schemas, each carried or refused by the
    model's own verdict), plus four per provider option synonym the model
    declares and six more per synonym of response_schema. Forty-one of the
    ninety-nine calls outside response_schema_handling are refusals that
    never reach the wire: the four deny calls of model_capability_gating,
    the role and tool-turn refusals of non_leading_system_refusal,
    tool_result_handling and tool_calls_role_refusal, the transport and
    undeclared option names of generation_option_handling, the ones that
    must hold on every entry sent on each, and the over-long stop list of
    stop_sequence_limit on every entry; the four calls per synonym of
    option_synonym_handling are refusals too, as is each probe schema the
    model refuses. A model that does not declare response_schema spends
    four refusals there instead, one per entry. control_token_texts_declared
    spends one ainvoke only when the declaration answers after a request
    (an adapter that reads its vocabulary from its server), and
    control_token_text_inert up to three when the model declares texts and
    none for an empty declaration with no expected set. concurrent_calls
    spends 16 calls (8 ainvoke, 8 invoke), or 128 under a concurrency_gate.
    A billed_stream_failure_mode adds one astream. The sample must be
    safe to repeat; a case pointed at a paid live endpoint spends real money per
    report. The suite's own tests pin the count.

    Attributes:
        model: The chat model under test, fully constructed.
        sample_messages: The conversation every behavioral check sends.
            None uses default_sample_messages(). The system-message
            delivery check traces the first system turn's content, and
            skips when the sample has no system turn or that turn's
            content is empty.
        recorded_request: Returns the transport-level payload of the most
            recent call, however the case's transport records it. None
            skips the wire-level checks (delivery, statelessness).
        failure_mode: A context manager under which every transport call
            fails with the provider's native error, so the typed-failure
            check can observe the error channel. None skips that check.
        billed_failure_mode: A context manager under which every transport
            call answers with a reply the provider billed and the model
            must refuse (a refusal, or a body with no text); entering it
            yields the Usage that reply reports. The billed-failure check
            requires the raised DegradedResponse to carry that usage and a
            CostBudget the check binds to be charged for it once. None, or
            a model with no such refusal, skips that check.
        vision_sample: A user Message carrying at least one image, sent
            by the vision image-handling check. A model declaring the
            vision capability must carry the images into its payload; a
            model not declaring it must refuse them on the typed channel.
            None or an image-free sample skips the check. The sample is
            case-author data, like sample_messages.
        deterministic: Whether identical calls produce identical response
            text on this transport. A recording fake is; a live model is
            not, and the parity and streaming-content comparisons skip.
        timeout_seconds: Wall-clock bound on each call of the model; a
            call that overruns it is a failed finding. 0 means unbounded.
        label: A name for the report; the described model_name when None.
        construction_stop_case: Given one stop text, returns a case whose
            model is the model under test built again with that text as its
            one construction stop (in its options, or the constructor
            keyword that sets it), with its own recorded_request. The
            construction-stop check sends a call stop beside it: both must
            reach the request payload, and where the model declares a
            stop-sequence limit, the construction stop plus a call list
            filling the limit is refused typed on every entry. That case's
            model spends up to five calls (one carried, then the refusal on
            each entry). None skips the check.
        expected_control_texts: The model's real control-token texts (from
            its tokenizer or its server), which the model's declaration must
            hold; control_token_text_inert fails a declaration that misses
            one. None takes the declaration as the adapter author's word, so
            an empty declaration for a templated model goes unchecked. It is
            stored as a frozenset: a set, list or tuple of str is accepted
            and read as one, through its base type's iteration; anything
            else (a bare str included, which would be read character by
            character) is refused with ConfigurationError when the case is
            built.
        concurrency_gate: Given a ConcurrencyGate, returns a context
            manager under which the case's fake transport holds every reply
            in the gate: hold() around a reply served on a thread, ahold()
            around one served by a task. concurrent_calls then sends 64
            calls per entry and requires the gate to open at the model's
            declared guaranteed_concurrent_calls (64 when it declares None),
            so a bound in the adapter's own code below its declared floor is
            a finding. None sends 8 calls per entry and checks no floor.
        billed_stream_failure_mode: A context manager under which the
            transport of astream reports usage for the call and then fails
            (the stream yields that usage on a content-less chunk and raises
            a DegradedResponse); entering it yields that Usage. The stream
            arm of billed_failure_accounting requires a CostBudget it binds
            to be charged that usage once through consume_model_stream. None
            leaves the arm unchecked and says so in the finding's detail.
    """

    model: AbstractChatModel
    sample_messages: Optional[List[Message]] = None
    recorded_request: Optional[Callable[[], object]] = None
    failure_mode: Optional[Callable[[], ContextManager[None]]] = None
    vision_sample: Optional[Message] = None
    deterministic: bool = True
    timeout_seconds: float = 0
    label: Optional[str] = None
    construction_stop_case: Optional[Callable[[str], "ChatModelConformanceCase"]] = None
    billed_failure_mode: Optional[Callable[[], ContextManager[Usage]]] = None
    expected_control_texts: Optional[frozenset[str]] = None
    concurrency_gate: Optional[Callable[[ConcurrencyGate], ContextManager[None]]] = None
    billed_stream_failure_mode: Optional[Callable[[], ContextManager[Usage]]] = None

    def __post_init__(self) -> None:
        expected: object = self.expected_control_texts
        if expected is None:
            return
        refusal = ConfigurationError(
            f"ChatModelConformanceCase.expected_control_texts is a "
            f"{type_name(expected)}; it is a set, frozenset, list or tuple of "
            "str, or None."
        )
        base = next(
            (
                kind
                for kind in (frozenset, set, list, tuple)
                if exact_isinstance(expected, kind)
            ),
            None,
        )
        if base is None:
            raise refusal
        # The base type's own iteration reads the items, so a subclass's
        # iteration, which may raise or lie, is never run.
        texts: List[Any] = list(cast(Any, base).__iter__(expected))
        if any(not exact_isinstance(text, str) for text in texts):
            raise refusal
        object.__setattr__(
            self,
            "expected_control_texts",
            frozenset(str.__str__(text) for text in texts),
        )

    @property
    def report_name(self) -> str:
        """The report's header: the label, the described model name, or the class."""
        if self.label:
            return self.label
        try:
            described = self.model.describe_config()
            name = described.model_name
        except Exception:
            # describe_config runs arbitrary adapter code; naming the report
            # must never fail, so any error falls back to the class name.
            return type(self.model).__name__
        if exact_isinstance(name, str) and name:
            return exact_str(name)
        return type(self.model).__name__

    @property
    def messages(self) -> List[Message]:
        return (
            list(self.sample_messages)
            if self.sample_messages is not None
            else default_sample_messages()
        )

    async def call(self, awaitable: Awaitable[_T]) -> _T:
        """Await one call of the model within the timeout."""
        return await bounded_await(awaitable, self.timeout_seconds)


_Check = Callable[[ChatModelConformanceCase], Awaitable[ConformanceFinding]]


def _passed(check: str, detail: str = "") -> ConformanceFinding:
    return ConformanceFinding(check, CheckStatus.PASSED, detail)


def _failed(check: str, detail: str) -> ConformanceFinding:
    return ConformanceFinding(check, CheckStatus.FAILED, detail)


def _skipped(check: str, detail: str) -> ConformanceFinding:
    return ConformanceFinding(check, CheckStatus.SKIPPED, detail)


def _failure_text(exc: BaseException) -> str:
    if exact_isinstance(exc, asyncio.TimeoutError) or exact_isinstance(
        exc, CallDeadlineError
    ):
        return "the call exceeded timeout_seconds"
    return f"{exception_type_name(exc)}: {exception_text(exc)}"


def _suite_cancelled() -> bool:
    """Whether the running task itself is being cancelled by its caller."""
    task = asyncio.current_task()
    return task is not None and bool(task.cancelling())


async def _off_loop(case: ChatModelConformanceCase, read: Callable[[], _T]) -> _T:
    """One synchronous touch of the model, off the loop thread, under the case's bound."""
    return await off_loop(read, case.call)


async def _acall(
    case: ChatModelConformanceCase, make: Callable[[], Awaitable[_T]]
) -> _T:
    """One call of a model coroutine method, every stage under the bound.

    The attribute lookup and the coroutine construction run on a worker
    thread; the await runs on the loop, where only a body that yields can
    be preempted.
    """
    return await case.call(await _off_loop(case, make))


def _system_needle(case: ChatModelConformanceCase) -> Optional[str]:
    """The first system turn's content, the delivery check's evidence text."""
    for message in case.messages:
        if exact_str(message.role) == "system" and exact_isinstance(
            message.content, str
        ):
            return exact_str(message.content)
    return None


def _reply_error(reply: object) -> str:
    """Why an object is not the assistant Message the contract requires; empty when it is.

    Reads the reply's attributes, which a Message subclass controls, so
    callers run it inside an _off_loop closure like any other touch.
    """
    if not exact_isinstance(reply, Message):
        return f"returned {type(reply).__name__}, not a Message"
    if not exact_isinstance(reply.content, str):
        return f"reply content is {type(reply.content).__name__}, not a str"
    if exact_str(reply.role) != "assistant":
        return f"reply role is {exact_str(str(reply.role))!r}, not 'assistant'"
    return ""


def _reply_summary(reply: object) -> Tuple[str, str]:
    """The reply's contract error and its content text, as one touch."""
    error = _reply_error(reply)
    if error:
        return error, ""
    return "", exact_str(cast(Message, reply).content)


# The declared contract.


async def _check_declared_surface(case: ChatModelConformanceCase) -> ConformanceFinding:
    check = "declared_surface"

    def _scan() -> List[str]:
        missing = []
        for name in (
            "invoke",
            "ainvoke",
            "stream",
            "astream",
            "get_model_capabilities",
            "describe_config",
            "estimate_token_count",
        ):
            member = getattr(case.model, name, None)
            if not callable(member):
                missing.append(name)
        return missing

    missing = await _off_loop(case, _scan)
    if missing:
        return _failed(check, f"missing or not callable: {', '.join(missing)}")
    return _passed(check, "all seven contract methods present")


async def _check_describe_config(case: ChatModelConformanceCase) -> ConformanceFinding:
    check = "describe_config"

    # A subclass of the expected type passes exact_isinstance and controls
    # its own attributes and dunders, so validation and the detail's
    # formatting are part of the touch and stay inside the closure.
    def _read() -> Tuple[str, str]:
        described = case.model.describe_config()
        if not exact_isinstance(described, ModelDescription):
            return (
                f"describe_config() returned {type(described).__name__}, "
                "not a ModelDescription",
                "",
            )
        for field in ("adapter", "model_name", "provider"):
            value = getattr(described, field, None)
            if not exact_isinstance(value, str) or not exact_str(value).strip():
                return f"{field} must be a non-empty str", ""
        return (
            "",
            f"{exact_str(described.adapter)} / {exact_str(described.model_name)}",
        )

    error, detail = await _off_loop(case, _read)
    if error:
        return _failed(check, error)
    return _passed(check, detail)


async def _check_construction(case: ChatModelConformanceCase) -> ConformanceFinding:
    """Pin the constructor contract every adapter shares, without a call.

    The class accepts model_name, timeout and options by keyword (the names
    ModelManager builds an adapter with from settings), and describe_config
    names a non-empty model_name.
    """
    check = "construction"

    def _read() -> str:
        try:
            parameters = inspect.signature(type(case.model)).parameters
        except (TypeError, ValueError):
            return "the class's constructor signature cannot be read"
        by_keyword = {
            name
            for name, parameter in parameters.items()
            if parameter.kind
            in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
        }
        takes_kwargs = any(
            parameter.kind is inspect.Parameter.VAR_KEYWORD
            for parameter in parameters.values()
        )
        missing = [
            name
            for name in ("model_name", "timeout", "options")
            if name not in by_keyword and not takes_kwargs
        ]
        if missing:
            return (
                f"the constructor does not accept {', '.join(missing)} by keyword; "
                "every adapter takes model_name, timeout and options"
            )
        described = case.model.describe_config()
        name = getattr(described, "model_name", None)
        if not exact_isinstance(name, str) or not exact_str(name).strip():
            return "describe_config().model_name is not a non-empty str"
        return ""

    problem = await _off_loop(case, _read)
    if problem:
        return _failed(check, problem)
    return _passed(check, "takes model_name, timeout and options by keyword")


async def _check_capabilities(case: ChatModelConformanceCase) -> ConformanceFinding:
    check = "capabilities"

    def _read() -> Tuple[str, str]:
        capabilities = case.model.get_model_capabilities()
        if not exact_isinstance(capabilities, ModelCapabilities):
            return (
                f"get_model_capabilities() returned {type(capabilities).__name__}, "
                "not a ModelCapabilities",
                "",
            )
        # The names rendered are fairlib's own field names, read off the
        # record class rather than the model's object, and only an exact
        # True counts, so a record subclass or a forged field table never
        # adds a name to the detail and never runs a value's methods here.
        declared = ", ".join(
            field.name
            for field in fields(ModelCapabilities)
            if getattr(capabilities, field.name) is True
        )
        return "", f"declares {declared or 'no flags'}"

    error, detail = await _off_loop(case, _read)
    if error:
        return _failed(check, error)
    return _passed(check, detail)


async def _check_token_estimate(case: ChatModelConformanceCase) -> ConformanceFinding:
    check = "token_estimate"

    def _read() -> Tuple[str, str]:
        short = case.model.estimate_token_count("word")
        long = case.model.estimate_token_count("word " * 200)
        for value in (short, long):
            if not exact_isinstance(value, int) or value < 0:
                return (
                    f"estimate_token_count returned {value!r}, not a non-negative int",
                    "",
                )
        if long < short:
            return (
                f"estimate shrank as text grew: {short} for one word, {long} for 200",
                "",
            )
        return "", f"{short} for one word, {long} for 200"

    error, detail = await _off_loop(case, _read)
    if error:
        return _failed(check, error)
    return _passed(check, detail)


# The request the declared check sends when the declaration is not ready:
# its text could spell a control token, so a model that reads its
# vocabulary when a request needs it reads it here.
_CONTROL_PROBE = "<probe>"
# Clean text with the characters control-token texts are made of; it must
# reach the request byte for byte.
_CONTROL_CLEAN = "clean text kept as is: a < b, [c], {d}, |e|"
# How deep and how wide the inert check walks a recorded request.
_PAYLOAD_WALK_DEPTH = 32
_PAYLOAD_WALK_NODES = 100_000


def _read_declaration(model: AbstractChatModel) -> Tuple[Optional[frozenset], str, str]:
    """The control-token declaration, the exception type it raised, and a shape problem."""
    try:
        value = model.control_token_texts()
    except Exception as exc:  # noqa: BLE001 - the raise is the finding
        return None, exception_type_name(exc), ""
    if type(value) is not frozenset or not all(type(text) is str for text in value):
        return (
            None,
            "",
            f"control_token_texts returned {type_name(value)}, not a frozenset of str",
        )
    return value, "", ""


async def _check_control_token_texts_declared(
    case: ChatModelConformanceCase,
) -> ConformanceFinding:
    """Pin that the model declares its control-token texts.

    An adapter whose class keeps the AbstractChatModel default fails with no
    request sent. A declaration that raises (an adapter that reads its
    vocabulary from its server) gets one request whose text could spell a
    control token, and must answer after it; one that still raises fails,
    named by its exception type. The default's refusal and a not-yet-read
    declaration are told apart by the class, never by the exception.
    """
    check = "control_token_texts_declared"
    overridden = await _off_loop(
        case,
        lambda: (
            type(case.model).control_token_texts
            is not AbstractChatModel.control_token_texts
        ),
    )
    if not overridden:
        return _failed(
            check, "undeclared: control_token_texts is the AbstractChatModel default"
        )
    value, raised, problem = await _off_loop(
        case, lambda: _read_declaration(case.model)
    )
    if raised:
        try:
            await _acall(
                case,
                lambda: case.model.ainvoke(
                    [Message(role="user", content=_CONTROL_PROBE)]
                ),
            )
        except Exception:  # noqa: BLE001 - only the declaration after it is judged
            pass
        value, raised, problem = await _off_loop(
            case, lambda: _read_declaration(case.model)
        )
        if raised:
            return _failed(
                check,
                f"control_token_texts raised {raised} after a request that could "
                "read the model's vocabulary",
            )
    if problem or value is None:
        return _failed(check, problem or "control_token_texts returned nothing")
    return _passed(check, f"declares {len(value)} control-token text(s)")


def _payload_strings(payload: object) -> List[str]:
    """Every str in a recorded request: leaves, mapping keys, sequence items."""
    found: List[str] = []
    stack: List[Tuple[object, int]] = [(payload, 0)]
    nodes = 0
    while stack and nodes < _PAYLOAD_WALK_NODES:
        value, depth = stack.pop()
        nodes += 1
        if isinstance(value, str):
            found.append(exact_str(value))
        elif depth < _PAYLOAD_WALK_DEPTH and isinstance(value, dict):
            for key, item in value.items():
                stack.append((key, depth + 1))
                stack.append((item, depth + 1))
        elif depth < _PAYLOAD_WALK_DEPTH and isinstance(value, (list, tuple)):
            stack.extend((item, depth + 1) for item in value)
    return found


def _forged(text: str, index: int) -> str:
    """One declared text between markers no template writes."""
    return f"ctt{index}:{text}:ctt{index}"


async def _check_control_token_text_inert(
    case: ChatModelConformanceCase,
) -> ConformanceFinding:
    """Pin that a declared control-token text in message text reaches the request as text.

    Every declared text is forged, between markers, into a user message's
    content and name and, on a model that declares tool_results, into a
    paired tool turn's call id, function name, arguments and tool_call_id.
    A recorded request holding any forged span verbatim fails; so does a
    declaration that misses a text the case expects, and a clean message
    that does not reach the request byte for byte. An empty declaration
    with no expected set is skipped with no request sent, and so is a case
    without a recording hook.
    """
    check = "control_token_text_inert"
    declared, raised, problem = await _off_loop(
        case, lambda: _read_declaration(case.model)
    )
    if raised:
        return _failed(check, f"control_token_texts raised {raised}")
    if problem or declared is None:
        return _failed(check, problem or "control_token_texts returned nothing")
    expected = case.expected_control_texts
    if expected is not None:
        missing = sorted(text for text in expected if text not in declared)
        if missing:
            return _failed(
                check,
                f"the declaration misses {len(missing)} of the model's control-token "
                f"texts, such as {bounded(repr(missing[0]), 80)}",
            )
    texts = sorted(declared)
    if not texts:
        return _skipped(
            check,
            "the model declares no control-token texts and the case expects none",
        )
    hook = case.recorded_request
    if hook is None:
        return _skipped(check, "no recorded_request hook to read the request from")
    spans = [_forged(text, index) for index, text in enumerate(texts)]
    joined = " ".join(spans)
    samples = [
        [Message(role="user", content=f"{_CONTROL_CLEAN} {joined}", name=f"n{joined}")]
    ]
    try:
        await _acall(case, lambda: case.model.ainvoke(samples[0]))
    except Exception as exc:  # noqa: BLE001 - a forged request must still be sent
        return _failed(
            check, f"a request holding control-token text raised {_failure_text(exc)}"
        )
    payloads = [await _off_loop(case, lambda: _payload_strings(hook()))]
    if await _off_loop(case, _declares(case, "tool_results")):
        call = {
            "id": joined,
            "type": "function",
            "function": {"name": f"probe{joined}", "arguments": {joined: [joined]}},
        }
        paired = [
            Message(role="user", content="q"),
            Message(role="assistant", content="", tool_calls=(call,)),
            Message(role="tool", content=joined, tool_call_id=joined),
        ]
        try:
            await _acall(case, lambda: case.model.ainvoke(paired))
        except Exception as exc:  # noqa: BLE001 - classified here
            return _failed(
                check,
                f"a tool turn holding control-token text raised {_failure_text(exc)}",
            )
        payloads.append(await _off_loop(case, lambda: _payload_strings(hook())))
    for strings in payloads:
        for span, text in zip(spans, texts):
            if any(span in found for found in strings):
                return _failed(
                    check,
                    f"the declared text {bounded(repr(text), 80)} reached the request "
                    "verbatim",
                )
    try:
        await _acall(
            case,
            lambda: case.model.ainvoke([Message(role="user", content=_CONTROL_CLEAN)]),
        )
    except Exception as exc:  # noqa: BLE001 - classified here
        return _failed(check, f"a clean request raised {_failure_text(exc)}")
    clean = await _off_loop(case, lambda: _payload_strings(hook()))
    if not any(_CONTROL_CLEAN in found for found in clean):
        return _failed(check, "clean text did not reach the request byte for byte")
    return _passed(
        check,
        f"{len(texts)} declared text(s) reach the request as text; clean text unchanged",
    )


# The behavioral contract.


async def _check_ainvoke_reply(case: ChatModelConformanceCase) -> ConformanceFinding:
    check = "ainvoke_returns_assistant_message"
    try:
        reply = await _acall(case, lambda: case.model.ainvoke(case.messages))
    except Exception as exc:
        return _failed(check, f"ainvoke raised {_failure_text(exc)}")
    error, content = await _off_loop(case, lambda: _reply_summary(reply))
    if error:
        return _failed(check, error)
    return _passed(check, f"{len(content)} chars of content")


async def _check_system_delivery(case: ChatModelConformanceCase) -> ConformanceFinding:
    check = "system_message_delivery"
    needle = _system_needle(case)
    if needle is None:
        return _skipped(check, "the sample has no system turn to trace")
    if not needle.strip():
        # An empty needle is found in every payload, so searching for it
        # would report delivery that was never observed.
        return _skipped(check, "the sample's system turn has no content to trace")
    hook = case.recorded_request
    if hook is None:
        return _skipped(check, "no recorded_request hook to observe the payload")
    try:
        await _acall(case, lambda: case.model.ainvoke(case.messages))
    except Exception as exc:
        return _failed(check, f"ainvoke raised {_failure_text(exc)}")
    # The hook and the payload's repr are wired to the transport under
    # test, so both run off the loop like any other touch; exact_str
    # normalizes the result to a plain str inside the closure, so a
    # hostile repr() returning a str subclass cannot carry a blocking
    # __contains__ back onto the loop for the membership test below.
    payload = await _off_loop(case, lambda: exact_str(repr(hook())))
    if needle not in payload:
        return _failed(
            check,
            "the system turn's content does not reach the provider payload; "
            f"looked for {bounded(needle, _SNIPPET_CHARS)!r}",
        )
    return _passed(check, "the system turn's content reaches the provider payload")


async def _check_stateless_calls(case: ChatModelConformanceCase) -> ConformanceFinding:
    check = "stateless_calls"
    hook = case.recorded_request
    if hook is None:
        return _skipped(check, "no recorded_request hook to observe the payload")
    # exact_str normalizes each payload's repr to a plain str inside the
    # closure, so a hostile str subclass cannot carry a blocking __eq__ or
    # __ne__ back onto the loop for the comparison below.
    try:
        await _acall(case, lambda: case.model.ainvoke(case.messages))
        first = await _off_loop(case, lambda: exact_str(repr(hook())))
        await _acall(case, lambda: case.model.ainvoke(case.messages))
        second = await _off_loop(case, lambda: exact_str(repr(hook())))
    except Exception as exc:
        return _failed(check, f"a call raised {_failure_text(exc)}")
    if first != second:
        return _failed(
            check,
            "two identical calls sent different payloads; the adapter is "
            "carrying state between calls",
        )
    return _passed(check, "identical calls send identical payloads")


async def _check_vision_handling(case: ChatModelConformanceCase) -> ConformanceFinding:
    check = "vision_image_handling"

    def _declares_vision() -> bool:
        capabilities = case.model.get_model_capabilities()
        if not exact_isinstance(capabilities, ModelCapabilities):
            return False
        # The identity test runs inside this off-loop closure, so a forged
        # value's own truth method never runs, on the loop or at all.
        return capabilities.vision is True

    sample = case.vision_sample
    if sample is None:
        return _skipped(check, "no vision sample to send")
    # The sample is case-author data; its images are read on the loop the
    # way sample_messages are. An image with no bytes would match every
    # payload, so an image-free sample skips rather than passes.
    images = tuple(image for image in sample.images if image)
    if not images:
        return _skipped(check, "the vision sample carries no image bytes")
    if not await _off_loop(case, _declares_vision):
        # A model that does not declare vision must refuse the images on
        # the typed channel; accepting them means the bytes were silently
        # dropped somewhere, which no fairlib adapter is allowed to do.
        caught: Optional[BaseException] = None
        try:
            await _acall(case, lambda: case.model.ainvoke([sample]))
        except BaseException as exc:
            caught = exc
        if caught is None:
            return _failed(
                check,
                "the model accepted a message carrying images without "
                "declaring the vision capability; images must be carried "
                "or refused, never dropped",
            )
        if exact_isinstance(caught, ConfigurationError):
            problem = await _refused_on_every_entry(
                case,
                [sample],
                {},
                ConfigurationError,
                "a message carrying images",
                ("invoke", "stream", "astream"),
            )
            if problem is not None:
                return _failed(check, problem)
            return _passed(
                check,
                "images the model cannot carry are refused on the typed "
                f"channel on every entry ({exception_type_name(caught)})",
            )
        if exact_isinstance(caught, FairlibError):
            return _failed(
                check,
                f"the refusal surfaced as {exception_type_name(caught)}; a "
                "model that does not declare vision refuses images with a "
                "ConfigurationError, never a provider degradation",
            )
        if exact_isinstance(caught, Exception):
            return _failed(
                check,
                f"the refusal escaped as {_failure_text(caught)}; the "
                "contract is a ConfigurationError",
            )
        raise caught
    hook = case.recorded_request
    if hook is None:
        return _skipped(check, "no recorded_request hook to observe the payload")
    try:
        await _acall(case, lambda: case.model.ainvoke([sample]))
    except Exception as exc:
        return _failed(check, f"ainvoke raised {_failure_text(exc)}")
    payload = await _off_loop(case, lambda: exact_str(repr(hook())))
    for image in images:
        # Provider payloads carry an image as base64 text (an HTTP JSON
        # body) or as the raw bytes an SDK accepts; either is evidence.
        encoded = base64.b64encode(image).decode("ascii")
        if encoded not in payload and repr(image) not in payload:
            return _failed(
                check,
                "the sample's image bytes do not reach the provider payload; "
                f"looked for base64 {bounded(encoded, _SNIPPET_CHARS)!r}",
            )
    return _passed(check, "every sample image reaches the provider payload")


# A distinctive value per option name, so a match in the recorded payload
# is this check's own value and not an unrelated field.
_OPTION_SENTINELS: Dict[str, Any] = {
    "frequency_penalty": 0.4242,
    "max_tokens": 4242,
    "presence_penalty": 0.4242,
    "seed": 424242,
    "stop": ["fairlib-conformance-stop"],
    "temperature": 0.4242,
    "top_k": 4242,
    "top_p": 0.9242,
    "response_schema": {
        "type": "object",
        "properties": {"fairlib_conformance_answer": {"type": "string"}},
        "required": ["fairlib_conformance_answer"],
        "additionalProperties": False,
    },
}


# Transport settings a call must never pass as options, and a provider name
# no adapter declares; the value is a marker a refusal must not echo.
_TRANSPORT_SAMPLES = (
    "extra_headers",
    "extra_body",
    "timeout",
    "http_options",
    "base_url",
)
_UNDECLARED_PROVIDER_NAME = "fairlib_conformance_undeclared_option"
_OPTION_SECRET = "fairlib-conformance-option-value"


def _sentinel_reaches(payload: str, sentinel: Any) -> bool:
    """Whether the option's value shows in the payload, however it is rendered.

    A provider payload renders a sequence its own way (a pydantic repr
    breaks it across lines), so a sequence is looked for element by
    element rather than as one literal.
    """
    if isinstance(sentinel, (list, tuple)):
        return all(str(item) in payload for item in sentinel)
    return str(sentinel) in payload or repr(sentinel) in payload


async def _check_generation_option_handling(
    case: ChatModelConformanceCase,
) -> ConformanceFinding:
    """Pin the generation-option contract: carried or refused, never dropped.

    A model declares the provider-neutral generation options it carries
    in the generation_options field of its capabilities. A declared
    name must reach the request; an undeclared one must be refused on the
    typed channel. Silently accepting a name the provider has no field
    for is the failure this check exists to catch.
    """
    check = "generation_option_handling"

    def _declared() -> Tuple[str, Set[str]]:
        capabilities = case.model.get_model_capabilities()
        if not exact_isinstance(capabilities, ModelCapabilities):
            return (
                "get_model_capabilities() did not return a ModelCapabilities, so "
                "the generation options it carries are unknown",
                set(),
            )
        entries = capabilities.generation_options
        # The container and each entry are classified by exact type inside
        # this off-loop closure, so a forged declaration never runs its own
        # methods; only str entries in the neutral vocabulary count as
        # carried, as the interface reads them, which also bounds the detail
        # below to that vocabulary.
        if type(entries) is not frozenset:
            return (
                "the declared generation_options is not a frozenset, so the "
                "generation options it carries are unknown",
                set(),
            )
        return "", {
            name
            for name in entries
            if type(name) is str and name in GENERATION_OPTION_NAMES
        }

    error, carried = await _off_loop(case, _declared)
    if error:
        return _failed(check, error)

    hook = case.recorded_request
    for name in sorted(GENERATION_OPTION_NAMES):
        sentinel = _OPTION_SENTINELS[name]
        caught: Optional[BaseException] = None

        def _call(n: str = name, v: Any = sentinel) -> Awaitable[Message]:
            return case.model.ainvoke(case.messages, **{n: v})

        try:
            await _acall(case, _call)
        except BaseException as exc:  # noqa: BLE001 - classified below
            caught = exc
        if name in carried:
            if caught is not None:
                if exact_isinstance(caught, Exception):
                    return _failed(
                        check,
                        f"{name} is declared but the call raised "
                        f"{_failure_text(caught)}",
                    )
                raise caught
            if hook is None:
                continue
            payload = await _off_loop(case, lambda: exact_str(repr(hook())))
            if not _sentinel_reaches(payload, sentinel):
                return _failed(
                    check,
                    f"{name} is declared but {sentinel!r} does not reach the "
                    "request payload; a declared option is carried, aliased "
                    "onto the provider's own name where it differs",
                )
            continue
        if caught is None:
            return _failed(
                check,
                f"{name} is not declared but the call accepted it; an option "
                "the provider has no field for is refused, never dropped",
            )
        if exact_isinstance(caught, FairlibError):
            continue
        if exact_isinstance(caught, Exception):
            return _failed(
                check,
                f"the refusal of {name} escaped as {_failure_text(caught)}; "
                "the contract is a FairlibError subclass",
            )
        raise caught
    # A run's options reach the call through the model seam: one declared
    # option set by generation_options_scope, and none passed as a keyword,
    # must reach the request.
    if carried and hook is not None:
        name = sorted(carried)[0]
        sentinel = _OPTION_SENTINELS[name]
        try:
            with generation_options_scope({name: sentinel}):
                await _acall(case, lambda: case.model.ainvoke(case.messages))
        except Exception as exc:
            return _failed(
                check,
                f"a call inside a run whose options set {name} raised "
                f"{_failure_text(exc)}",
            )
        payload = await _off_loop(case, lambda: exact_str(repr(hook())))
        if not _sentinel_reaches(payload, sentinel):
            return _failed(
                check,
                f"{name} set by the run's generation_options_scope does not reach "
                "the request; the model applies the run's options to every call",
            )
    # Names that are not generation options: transport settings and a
    # provider name no adapter declares. Each is refused typed, and a
    # request body option is refused on every entry.
    for name in _TRANSPORT_SAMPLES + (_UNDECLARED_PROVIDER_NAME,):
        caught = None

        def _refused(n: str = name) -> Awaitable[Message]:
            return case.model.ainvoke(case.messages, **{n: _OPTION_SECRET})

        try:
            await _acall(case, _refused)
        except BaseException as exc:  # noqa: BLE001 - classified below
            caught = exc
        if caught is None:
            return _failed(
                check,
                f"{name} is not a generation option but the call accepted it; "
                "every name outside the declared options is refused",
            )
        if not exact_isinstance(caught, Exception):
            raise caught
        if not exact_isinstance(caught, ConfigurationError):
            return _failed(
                check,
                f"the refusal of {name} surfaced as {_failure_text(caught)}; the "
                "contract is ConfigurationError",
            )
        if _OPTION_SECRET in exception_text(caught):
            return _failed(check, f"the refusal of {name} echoed the option's value")
    problem = await _refused_on_every_entry(
        case,
        case.messages,
        {"extra_body": {"fairlib": _OPTION_SECRET}},
        ConfigurationError,
        "a request body option",
        ("invoke", "stream", "astream"),
    )
    if problem is not None:
        return _failed(check, problem)
    return _passed(
        check,
        f"carries {', '.join(sorted(carried)) or 'none'}; "
        "every other neutral option, transport setting and undeclared name is "
        "refused typed",
    )


async def _check_option_synonym_handling(
    case: ChatModelConformanceCase,
) -> ConformanceFinding:
    """Pin the provider-synonym contract of provider_option_aliases.

    Every declared synonym names a neutral option the model carries, and a
    call naming a neutral option together with its synonym is refused with
    ConfigurationError on every entry before any transport call, so one
    request never carries two values for one option. A malformed
    declaration is a failed finding; a model that declares no synonym has
    nothing to prove here.
    """
    check = "option_synonym_handling"

    def _declared() -> Tuple[str, Dict[str, str], Set[str]]:
        model = case.model
        try:
            aliases = _provider_option_aliases(model, _provider_option_names(model))
        except ConfigurationError as exc:
            return (
                f"provider_option_aliases is refused: {exception_text(exc)}",
                {},
                set(),
            )
        capabilities = model.get_model_capabilities()
        if not exact_isinstance(capabilities, ModelCapabilities):
            return (
                "get_model_capabilities() did not return a ModelCapabilities, so "
                "the generation options it carries are unknown",
                {},
                set(),
            )
        entries = capabilities.generation_options
        if type(entries) is not frozenset:
            return (
                "the declared generation_options is not a frozenset, so the "
                "generation options it carries are unknown",
                {},
                set(),
            )
        carried = {
            name
            for name in entries
            if type(name) is str
            and name in GENERATION_OPTION_NAMES | CALL_ONLY_OPTION_NAMES
        }
        return "", aliases, carried

    error, aliases, carried = await _off_loop(case, _declared)
    if error:
        return _failed(check, error)
    if not aliases:
        return _skipped(check, "the model declares no provider option synonym")
    for synonym, target in sorted(aliases.items()):
        if target not in carried:
            return _failed(
                check,
                f"{bounded(synonym, _SNIPPET_CHARS)} is declared as a synonym of "
                f"{target}, which the model does not carry",
            )
    for synonym, target in sorted(aliases.items()):
        sentinel = _OPTION_SENTINELS[target]
        problem = await _refused_on_every_entry(
            case,
            case.messages,
            {target: sentinel, synonym: sentinel},
            ConfigurationError,
            f"{target} named together with its synonym "
            f"{bounded(synonym, _SNIPPET_CHARS)}",
        )
        if problem is not None:
            return _failed(check, problem)
    return _passed(
        check,
        f"refuses each of {len(aliases)} declared synonym(s) named beside its "
        "neutral option on every entry",
    )


# The stop texts the construction-stop check builds the model with and
# sends beside it; distinct from every other sentinel, so a match in the
# recorded payload is this check's own.
_CONSTRUCTION_STOP = "fairlib-conformance-construction-stop"
_CALL_STOP = "fairlib-conformance-call-stop"


def _stop_declaration(model: AbstractChatModel) -> Tuple[str, Optional[int], bool]:
    """Whether the model carries stop and its declared limit, read by exact type."""
    capabilities = model.get_model_capabilities()
    if not exact_isinstance(capabilities, ModelCapabilities):
        return (
            "get_model_capabilities() did not return a ModelCapabilities, so "
            "its stop-sequence limit is unknown",
            None,
            False,
        )
    declared = capabilities.generation_options
    carries = type(declared) is frozenset and "stop" in declared
    limit = capabilities.max_stop_sequences
    if limit is not None and (type(limit) is not int or limit <= 0):
        return "max_stop_sequences is not a positive int or None", None, carries
    return "", limit, carries


# The largest declared stop-count limit the check probes; a list one longer
# is built and sent, so a larger declaration is skipped, never allocated.
_MAX_PROBED_STOP_LIMIT = 256


async def _check_stop_sequence_limit(
    case: ChatModelConformanceCase,
) -> ConformanceFinding:
    """Pin the stop-count contract: carried up to the declared limit, refused past it.

    A model that carries stop and declares max_stop_sequences N refuses a
    stop list of N + 1 with ConfigurationError on every entry before any
    transport call, and carries a list of N to the request. A model that
    does not carry stop, or declares no limit, has nothing to prove here.
    """
    check = "stop_sequence_limit"
    error, limit, carries = await _off_loop(case, lambda: _stop_declaration(case.model))
    if error:
        return _failed(check, error)
    if not carries:
        return _skipped(check, "the model does not carry stop")
    if limit is None:
        return _skipped(check, "the model declares no stop-sequence limit")
    if limit > _MAX_PROBED_STOP_LIMIT:
        return _skipped(
            check,
            f"the declared limit is too large to probe (over {_MAX_PROBED_STOP_LIMIT})",
        )
    stops = [f"fairlib-conformance-stop-{index}" for index in range(limit + 1)]
    problem = await _refused_on_every_entry(
        case,
        case.messages,
        {"stop": stops},
        ConfigurationError,
        f"{limit + 1} stop sequences",
    )
    if problem is not None:
        return _failed(check, f"{problem} (the model declares {limit})")
    carried = stops[:limit]
    try:
        await _acall(case, lambda: case.model.ainvoke(case.messages, stop=carried))
    except Exception as exc:
        return _failed(
            check,
            f"{limit} stop sequences, the declared limit, raised {_failure_text(exc)}",
        )
    hook = case.recorded_request
    if hook is not None:
        payload = await _off_loop(case, lambda: exact_str(repr(hook())))
        if carried[-1] not in payload:
            return _failed(
                check,
                f"{limit} stop sequences, the declared limit, were accepted but "
                "the last does not reach the request payload",
            )
    return _passed(
        check,
        f"carries {limit} stop sequences and refuses {limit + 1} typed on every entry",
    )


async def _check_construction_stop_merge(
    case: ChatModelConformanceCase,
) -> ConformanceFinding:
    """Pin the stop layers: a construction stop and a call stop add up.

    Stop is a set of terminators, so a call's stop adds to the one the model
    was built with rather than replacing it, and the combined list counts
    against max_stop_sequences. A model built with one construction stop
    carries it and a call's stop to the request; when the model declares a
    limit N, that construction stop plus N call stops is refused with
    ConfigurationError on every entry before any transport call. A case
    that supplies no construction_stop_case, or a model that does not carry
    stop, has nothing to prove here.
    """
    check = "construction_stop_merge"
    factory = case.construction_stop_case
    if factory is None:
        return _skipped(
            check, "the case supplies no model built with a construction stop"
        )
    try:
        built = await _off_loop(case, lambda: factory(_CONSTRUCTION_STOP))
    except Exception as exc:
        return _failed(check, f"construction_stop_case raised {_failure_text(exc)}")
    if not exact_isinstance(built, ChatModelConformanceCase):
        return _failed(
            check, "construction_stop_case did not return a ChatModelConformanceCase"
        )
    built_case = cast(ChatModelConformanceCase, built)
    if not exact_isinstance(built_case.model, AbstractChatModel):
        return _failed(
            check, "the construction_stop_case model is not an AbstractChatModel"
        )
    # The built model runs under this case's bound and sample, and the built
    # case's own hook observes its transport.
    subject = ChatModelConformanceCase(
        model=built_case.model,
        sample_messages=case.sample_messages,
        recorded_request=built_case.recorded_request,
        deterministic=case.deterministic,
        timeout_seconds=case.timeout_seconds,
        label=case.label,
    )
    error, limit, carries = await _off_loop(
        subject, lambda: _stop_declaration(subject.model)
    )
    if error:
        return _failed(check, error)
    if not carries:
        return _skipped(check, "the model does not carry stop")
    hook = subject.recorded_request
    if hook is None and limit is None:
        return _skipped(
            check,
            "the construction_stop_case has no recorded_request and the model "
            "declares no stop-sequence limit, so nothing is observable",
        )
    carried_detail = ""
    if limit is None or limit >= 2:
        try:
            await _acall(
                subject,
                lambda: subject.model.ainvoke(subject.messages, stop=[_CALL_STOP]),
            )
        except Exception as exc:
            return _failed(
                check,
                f"a call stop beside the construction stop raised {_failure_text(exc)}",
            )
        if hook is not None:
            payload = await _off_loop(subject, lambda: exact_str(repr(hook())))
            for name, stop in (
                ("construction", _CONSTRUCTION_STOP),
                ("call", _CALL_STOP),
            ):
                if stop not in payload:
                    return _failed(
                        check,
                        f"the {name} stop does not reach the request payload; a "
                        "call's stop adds to the construction stop "
                        "(_merged_option_layers), never replaces it",
                    )
            carried_detail = "carries the construction stop and a call stop together"
    if limit is None:
        return _passed(
            check,
            f"{carried_detail or 'accepts a call stop beside the construction stop'}; "
            "the model declares no stop-sequence limit",
        )
    if limit > _MAX_PROBED_STOP_LIMIT:
        return _skipped(
            check,
            f"the declared limit is too large to probe (over {_MAX_PROBED_STOP_LIMIT})",
        )
    stops = [f"{_CALL_STOP}-{index}" for index in range(limit)]
    problem = await _refused_on_every_entry(
        subject,
        subject.messages,
        {"stop": stops},
        ConfigurationError,
        f"the construction stop plus {limit} call stop sequences",
    )
    if problem is not None:
        return _failed(
            check,
            f"{problem} (the model declares {limit}; the construction stop counts "
            "against the limit with the call's)",
        )
    lead = f"{carried_detail}; " if carried_detail else ""
    return _passed(
        check,
        f"{lead}refuses the construction stop plus {limit} call stops typed on "
        f"every entry (the model declares {limit})",
    )


async def _check_sync_async_parity(
    case: ChatModelConformanceCase,
) -> ConformanceFinding:
    check = "sync_async_parity"
    try:
        sync_reply = await _off_loop(case, lambda: case.model.invoke(case.messages))
        async_reply = await _acall(case, lambda: case.model.ainvoke(case.messages))
    except Exception as exc:
        return _failed(check, f"a call raised {_failure_text(exc)}")
    sync_error, sync_content = await _off_loop(case, lambda: _reply_summary(sync_reply))
    if sync_error:
        return _failed(check, f"invoke {sync_error}")
    async_error, async_content = await _off_loop(
        case, lambda: _reply_summary(async_reply)
    )
    if async_error:
        return _failed(check, f"ainvoke {async_error}")
    if not case.deterministic:
        return _skipped(check, "responses are not deterministic on this transport")
    if sync_content != async_content:
        return _failed(check, "invoke and ainvoke return different content")
    return _passed(check, "invoke and ainvoke agree")


async def _check_streaming(case: ChatModelConformanceCase) -> ConformanceFinding:
    check = "streaming_consistency"

    def _drain_sync() -> List[Message]:
        return list(case.model.stream(case.messages))

    async def _drain_async() -> List[Message]:
        chunks: List[Message] = []
        stream = await _off_loop(case, lambda: case.model.astream(case.messages))
        async for chunk in stream:
            chunks.append(chunk)
        return chunks

    try:
        sync_chunks = await _off_loop(case, _drain_sync)
        async_chunks = await case.call(_drain_async())
    except Exception as exc:
        return _failed(check, f"streaming raised {_failure_text(exc)}")
    for chunks, name in ((sync_chunks, "stream"), (async_chunks, "astream")):
        if not chunks:
            return _failed(check, f"{name} yielded no chunks")
        for chunk in chunks:
            if not exact_isinstance(chunk, Message):
                return _failed(
                    check,
                    f"{name} yielded {type(chunk).__name__}, not a Message",
                )
    if not case.deterministic:
        return _skipped(check, "responses are not deterministic on this transport")
    joined = await _off_loop(
        case, lambda: "".join(exact_str(chunk.content) for chunk in async_chunks)
    )
    try:
        reply = await _acall(case, lambda: case.model.ainvoke(case.messages))
    except Exception as exc:
        return _failed(check, f"ainvoke raised {_failure_text(exc)}")
    error, content = await _off_loop(case, lambda: _reply_summary(reply))
    if error:
        return _failed(check, f"ainvoke {error}")
    if joined != content:
        return _failed(
            check,
            "astream chunks do not concatenate to ainvoke's content: "
            f"{bounded(joined, _SNIPPET_CHARS)!r} vs "
            f"{bounded(content, _SNIPPET_CHARS)!r}",
        )
    return _passed(
        check,
        f"{len(sync_chunks)} sync / {len(async_chunks)} async chunk(s), "
        "concatenating to ainvoke's content",
    )


async def _check_typed_failure(case: ChatModelConformanceCase) -> ConformanceFinding:
    check = "typed_failure"
    hook = case.failure_mode
    if hook is None:
        return _skipped(check, "no failure_mode hook to observe the error channel")
    # The hook is wired to the transport under test, so each stage of its
    # context-manager protocol is a touch and runs off the loop like one.
    cm = await _off_loop(case, hook)
    await _off_loop(case, lambda: cm.__enter__())
    caught: Optional[BaseException] = None
    try:
        await _acall(case, lambda: case.model.ainvoke(case.messages))
    except BaseException as exc:
        caught = exc
    handled = await _off_loop(
        case,
        lambda: bool(
            cm.__exit__(
                type(caught) if caught is not None else None,
                caught,
                caught.__traceback__ if caught is not None else None,
            )
        ),
    )
    if caught is None or handled:
        return _failed(
            check, "the failing transport produced a reply instead of a typed error"
        )
    if exact_isinstance(caught, AdapterError):
        # Any AdapterError subclass, DegradedResponse included, travels on
        # the typed channel the load balancer fails over on.
        kind = getattr(caught, "kind", None)
        if exact_isinstance(kind, Enum):
            kind = kind.value
        detail = f"{exception_type_name(caught)}"
        if kind is not None:
            detail = f"{detail} kind={exact_str(str(kind))}"
        return _passed(check, detail)
    if exact_isinstance(caught, Exception):
        return _failed(
            check,
            "a transport failure escaped as "
            f"{_failure_text(caught)}; the contract is a provider-tagged "
            "AdapterError (DegradedResponse carries the recovery policy)",
        )
    raise caught


async def _check_model_capability_gating(
    case: ChatModelConformanceCase,
) -> ConformanceFinding:
    """Pin AbstractChatModel._enforce_model_capability on every adapter.

    A denied call raises CapabilityDeniedError before transport on every
    entry and publishes one CapabilityDeniedEvent on the bound bus; a
    granted call replies.
    """
    check = "model_capability_gating"

    def _describe() -> ModelDescription:
        return case.model.describe_config()

    try:
        described = await _off_loop(case, _describe)
    except Exception as exc:
        return _failed(check, f"describe_config raised {_failure_text(exc)}")
    if not exact_isinstance(described, ModelDescription):
        return _failed(
            check,
            f"describe_config returned {type(described).__name__}, "
            "not a ModelDescription",
        )

    def _model_name() -> str:
        return exact_str(described.model_name)

    try:
        model_name = await _off_loop(case, _model_name)
    except Exception as exc:
        return _failed(check, f"model_name read raised {_failure_text(exc)}")
    if not model_name:
        return _failed(check, "describe_config().model_name is empty")

    deny_sm = BasicSecurityManager(
        capability_bag=CapabilityBag.from_grants(
            models=["__fairlib_conformance_denied_model__"]
        )
    )
    allow_sm = BasicSecurityManager(
        capability_bag=CapabilityBag.from_grants(models=[model_name])
    )

    hook = case.recorded_request
    before: Optional[str] = None
    if hook is not None:
        before = await _off_loop(case, lambda: exact_str(repr(hook())))

    caught: Optional[BaseException] = None
    bus = AgentEventBus()
    denials: List[CapabilityDeniedEvent] = []
    bus.subscribe(CapabilityDeniedEvent, denials.append)
    try:
        await _off_loop(case, lambda: case.model.bind_event_bus(bus))
    except Exception as exc:
        return _failed(check, f"bind_event_bus raised {_failure_text(exc)}")
    try:
        with security_manager_scope(deny_sm):
            try:
                await _acall(case, lambda: case.model.ainvoke(case.messages))
            except CapabilityDeniedError as exc:
                caught = exc
            except Exception as exc:
                return _failed(
                    check,
                    "deny path raised "
                    f"{_failure_text(exc)}; expected CapabilityDeniedError "
                    "before transport",
                )
    finally:
        await _off_loop(case, lambda: case.model.unbind_event_bus(bus))
    if caught is None:
        return _failed(
            check,
            "deny path returned a reply instead of CapabilityDeniedError",
        )
    model_denials = [
        event
        for event in denials
        if event.grant_kind == GrantKind.MODEL.value and event.tool_name == ""
    ]
    if len(denials) != 1 or len(model_denials) != 1:
        return _failed(
            check,
            f"the denied call published {len(denials)} CapabilityDeniedEvent(s) "
            "on the bound bus; exactly one with grant_kind model is the "
            "contract (_enforce_model_capability publishes it)",
        )
    if hook is not None:
        after = await _off_loop(case, lambda: exact_str(repr(hook())))
        if after != before:
            return _failed(
                check,
                "deny path reached the transport before CapabilityDeniedError",
            )
    with security_manager_scope(deny_sm):
        problem = await _refused_on_every_entry(
            case,
            case.messages,
            {},
            CapabilityDeniedError,
            "a call the capability bag denies",
            ("invoke", "stream", "astream"),
        )
    if problem is not None:
        return _failed(check, problem)

    with security_manager_scope(allow_sm):
        try:
            reply = await _acall(case, lambda: case.model.ainvoke(case.messages))
        except Exception as exc:
            return _failed(
                check,
                f"allow path raised {_failure_text(exc)} for granted model "
                f"{model_name!r}",
            )
    error, _content = await _off_loop(case, lambda: _reply_summary(reply))
    if error:
        return _failed(check, f"allow path {error}")
    return _passed(
        check,
        f"denied foreign model; allowed {bounded(model_name, _SNIPPET_CHARS)!r}",
    )


async def _check_cooperates_with_loop(
    case: ChatModelConformanceCase,
) -> ConformanceFinding:
    check = "ainvoke_cooperates_with_the_loop"
    ticks = 0

    async def ticker() -> None:
        nonlocal ticks
        while True:
            await asyncio.sleep(_TICK_SECONDS)
            ticks += 1

    # The coroutine is constructed off the loop first, so the ticker times
    # only the await itself.
    awaitable = await _off_loop(case, lambda: case.model.ainvoke(case.messages))
    task = asyncio.create_task(ticker())
    started = time.perf_counter()
    try:
        await case.call(awaitable)
    except Exception as exc:
        return _failed(check, f"ainvoke raised {_failure_text(exc)}")
    finally:
        elapsed = time.perf_counter() - started
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await task
    if ticks == 0 and elapsed >= _BLOCKING_BUDGET_SECONDS:
        return _failed(
            check,
            f"ainvoke held the event loop for {elapsed * 1000:.0f} ms; "
            "hand blocking work to a thread",
        )
    if ticks == 0:
        return _skipped(
            check,
            f"{elapsed * 1000:.0f} ms is too fast to tell a blocking body "
            "from a cooperative one",
        )
    return _passed(
        check, f"{elapsed * 1000:.0f} ms, {ticks} loop tick(s) during the call"
    )


async def _check_output_budget(case: ChatModelConformanceCase) -> ConformanceFinding:
    """Pin the output-budget contract: max_tokens reaches the request.

    max_tokens is the one provider-neutral name for the output budget.
    An implementation aliases it onto whatever its own provider calls the
    field, so the check looks for the value in the recorded payload rather
    than for a name, and stays provider-agnostic. An implementation that
    drops the budget silently breaks the agent's length-retry policy.
    """
    check = "output_budget_accepted"
    hook = case.recorded_request
    if hook is None:
        return _skipped(check, "no recorded_request hook to observe the payload")
    # An unusual value so a match in the payload is the budget and not
    # some unrelated field that happens to carry a round number.
    budget = 4242
    try:
        await _acall(case, lambda: case.model.ainvoke(case.messages, max_tokens=budget))
    except Exception as exc:
        return _failed(check, f"ainvoke raised {_failure_text(exc)}")
    payload = await _off_loop(case, lambda: exact_str(repr(hook())))
    if str(budget) not in payload:
        return _failed(
            check,
            f"max_tokens={budget} did not reach the request; every "
            "implementation honors the output budget under that one "
            "name, aliasing it onto its own request",
        )
    return _passed(check, f"max_tokens={budget} reaches the request")


async def _check_usage_reporting(case: ChatModelConformanceCase) -> ConformanceFinding:
    """Pin the usage contract: every one-shot reply carries the provider's Usage."""
    check = "usage_reporting"
    try:
        reply = await _acall(case, lambda: case.model.ainvoke(case.messages))
    except Exception as exc:
        return _failed(check, f"ainvoke raised {_failure_text(exc)}")

    def _probe() -> Tuple[bool, bool, str]:
        # Reading the reply's attributes runs a Message subclass's code,
        # so it happens off the loop like every other reply touch.
        if not exact_isinstance(reply, Message):
            return (False, False, "")
        usage = reply.usage
        if usage is None:
            return (True, True, "")
        parts = []
        if usage.prompt_tokens is not None:
            parts.append(f"prompt_tokens={usage.prompt_tokens}")
        if usage.completion_tokens is not None:
            parts.append(f"completion_tokens={usage.completion_tokens}")
        if usage.done_reason is not None:
            parts.append(f"done_reason={exact_str(usage.done_reason.value)}")
        return (True, False, ", ".join(parts))

    is_message, usage_absent, described = await _off_loop(case, _probe)
    if not is_message:
        return _failed(check, "ainvoke did not return a Message")
    if usage_absent:
        return _failed(
            check,
            "the returned message carries no Usage; every adapter surfaces "
            "the provider's usage record (a local runtime measures its own)",
        )
    if not described:
        return _failed(check, "the returned Usage carries no provider-reported field")
    return _passed(check, f"usage surfaced on the reply ({described})")


async def _check_model_invocation_event(
    case: ChatModelConformanceCase,
) -> ConformanceFinding:
    """Pin one ModelInvocationEvent per one-shot call on every adapter.

    Under the case's failure_mode the one event is FAILED, names its error
    type, and records the usage the failure carries (DegradedResponse.usage),
    none otherwise; that the adapter attaches a billed reply's usage is
    billed_failure_accounting's to check. The check binds its own bus for
    the call and unbinds it after; a bus the case bound beforehand stays
    bound and receives the same events.
    """
    check = "model_invocation_event"
    bus = AgentEventBus()
    seen: List[ModelInvocationEvent] = []
    bus.subscribe(ModelInvocationEvent, seen.append)
    try:
        await _off_loop(case, lambda: case.model.bind_event_bus(bus))
    except Exception as exc:
        return _failed(check, f"bind_event_bus raised {_failure_text(exc)}")
    try:
        try:
            reply = await _acall(case, lambda: case.model.ainvoke(case.messages))
        except Exception as exc:
            return _failed(check, f"ainvoke raised {_failure_text(exc)}")
        if len(seen) != 1:
            return _failed(
                check,
                f"ainvoke emitted {len(seen)} ModelInvocationEvent(s); exactly "
                "one per one-shot call is the contract",
            )
        event = seen[0]

        def _probe() -> Tuple[bool, bool, bool, str]:
            # The reply is the model's own object; a usage read that raises
            # counts as no usage, which is what the event must then carry.
            try:
                observed_usage = (
                    reply.usage if exact_isinstance(reply, Message) else None
                )
            except Exception:  # noqa: BLE001 - the reply is adapter data
                observed_usage = None
            usage_matches = (
                exact_isinstance(event.usage, Usage) or event.usage is None
            ) and event.usage == observed_usage
            return (
                event.outcome is ModelInvocationOutcome.COMPLETED,
                usage_matches,
                event.message_count == len(case.messages),
                f"{exact_str(event.provider)}/{exact_str(event.model_name)}",
            )

        completed, usage_matches, count_matches, identity = await _off_loop(
            case, _probe
        )
        if not completed:
            return _failed(check, "the event of a successful call is not COMPLETED")
        if not usage_matches:
            return _failed(check, "the event's usage differs from the reply's usage")
        if not count_matches:
            return _failed(check, "the event's message_count is not the request size")
        if case.failure_mode is not None:
            seen.clear()
            # The failure is the point; the event it leaves behind is checked.
            raised: Optional[BaseException] = None
            with case.failure_mode():
                try:
                    await _acall(case, lambda: case.model.ainvoke(case.messages))
                except Exception as exc:  # noqa: BLE001 - the adapter's failure
                    raised = exc
            if len(seen) != 1 or seen[0].outcome is not ModelInvocationOutcome.FAILED:
                return _failed(
                    check,
                    f"a failing call emitted {len(seen)} event(s); exactly one "
                    "FAILED ModelInvocationEvent is the contract",
                )
            error_type = seen[0].error_type
            if not exact_isinstance(error_type, str) or not error_type:
                return _failed(check, "the FAILED event names no error_type")
            # A failure records the usage of a reply the provider billed
            # (DegradedResponse.usage) and none otherwise.
            if seen[0].usage != failure_usage(raised):
                return _failed(
                    check,
                    "the FAILED event's usage is not the billed usage its "
                    "failure carries",
                )
        return _passed(
            check, f"one event per call for {bounded(identity, _SNIPPET_CHARS)}"
        )
    finally:
        await _off_loop(case, lambda: case.model.unbind_event_bus(bus))


# The rates the billed-failure check charges at; any positive rates do.
_BILLED_RATES = CostRates(usd_per_prompt_token=0.001, usd_per_completion_token=0.002)


class _ThreadRecordingBudget(CostBudget):
    """A CostBudget with a day ledger that records the thread of each reserve and settle."""

    def __init__(self, ledger: Path) -> None:
        super().__init__(rates=_BILLED_RATES, day_ledger_path=ledger)
        self.steps: List[Tuple[str, int]] = []

    def reserve_before_call(self, estimated_usd: float) -> float:
        self.steps.append(("reserve", threading.get_ident()))
        return super().reserve_before_call(estimated_usd)

    def consume_reservation(self, reserved_usd: float, usage: Optional[Usage]) -> None:
        self.steps.append(("settle", threading.get_ident()))
        super().consume_reservation(reserved_usd, usage)


async def _check_budget_steps_off_loop(
    case: ChatModelConformanceCase,
) -> ConformanceFinding:
    """Pin that ainvoke never runs a bound CostBudget's ledger work on the event loop.

    The check binds a CostBudget with a day ledger in a temporary folder
    and records the thread its reserve and settle run on. Both must run off
    the event-loop thread: an adapter opens self._invocation(messages) with
    async with in ainvoke (or runs its one-shot invoke in a worker thread),
    so the ledger's fsyncs never block the loop. A plain with in ainvoke
    runs them on the loop, which this check reports.
    """
    check = "ainvoke_budget_steps_off_loop"
    try:
        bound = await _off_loop(case, lambda: case.model.cost_budget)
    except Exception as exc:
        return _failed(check, f"cost_budget raised {_failure_text(exc)}")
    if bound is not None:
        return _skipped(check, "the case bound a CostBudget; the check binds its own")
    loop_thread = threading.get_ident()
    with tempfile.TemporaryDirectory(prefix="fairlib-conformance-") as folder:
        budget = _ThreadRecordingBudget(Path(folder) / "day.json")
        try:
            await _off_loop(case, lambda: case.model.bind_cost_budget(budget))
        except Exception as exc:
            return _failed(check, f"bind_cost_budget raised {_failure_text(exc)}")
        try:
            await _acall(case, lambda: case.model.ainvoke(case.messages))
        except Exception as exc:
            return _failed(check, f"ainvoke raised {_failure_text(exc)}")
        finally:
            await _off_loop(case, lambda: case.model.bind_cost_budget(None))
    steps = list(budget.steps)
    if not any(name == "reserve" for name, _ in steps):
        # Opening the invocation at all is model_invocation_event's to check.
        return _skipped(
            check,
            "ainvoke reserved nothing against the bound CostBudget, so there "
            "was no budget step to observe (model_invocation_event checks that "
            "the call opens self._invocation)",
        )
    on_loop = sorted({name for name, ident in steps if ident == loop_thread})
    if on_loop:
        return _failed(
            check,
            f"ainvoke ran the CostBudget {' and '.join(on_loop)} on the "
            "event-loop thread, which blocks the loop for the day ledger's "
            "fsyncs; open self._invocation(messages) with async with in ainvoke",
        )
    names = " and ".join(sorted({name for name, _ in steps}))
    return _passed(check, f"the {names} ran off the event-loop thread")


def _token_counts(usage: Usage) -> Tuple[Optional[int], Optional[int]]:
    prompt = usage.prompt_tokens
    completion = usage.completion_tokens
    return (
        int(prompt) if exact_isinstance(prompt, int) else None,
        int(completion) if exact_isinstance(completion, int) else None,
    )


def _billed_failure_verdict(
    caught: Optional[BaseException],
    handled: bool,
    billed: Tuple[Optional[int], Optional[int]],
    budget: CostBudget,
) -> Tuple[bool, str]:
    """Whether a billed refusal was raised with its usage and charged once, and why not."""
    if caught is None or handled:
        return False, "the billed refusal produced a reply instead of a typed error"
    if not exact_isinstance(caught, DegradedResponse):
        return False, (
            f"the billed refusal raised {_failure_text(caught)}; the contract "
            "is a DegradedResponse carrying the reply's usage"
        )
    usage = failure_usage(caught)
    if usage is None:
        return False, (
            "the DegradedResponse carries no usage; a reply the provider "
            "billed is charged through DegradedResponse.usage"
        )
    carried = _token_counts(usage)
    if carried != billed:
        return False, (
            f"the failure carries {carried[0]}/{carried[1]} prompt/completion "
            f"tokens; the billed reply reported {billed[0]}/{billed[1]}"
        )
    owed = budget.cost_usd(billed[0] or 0, billed[1] or 0)
    spent = budget.session_spent_usd
    if abs(spent - owed) > 1e-9:
        return False, (
            f"the bound CostBudget was charged {spent!r} USD for a billed "
            f"reply costing {owed!r} USD; it is charged once"
        )
    if budget.reserved_usd != 0.0:
        return False, "the bound CostBudget holds a reservation after the call"
    return True, (
        f"{exception_type_name(caught)} carries {billed[0]}/{billed[1]} "
        "prompt/completion tokens, charged once"
    )


async def _check_billed_failure(case: ChatModelConformanceCase) -> ConformanceFinding:
    """Pin the usage of a billed reply the model refuses: on the failure, charged once.

    Under the case's billed_failure_mode the transport answers with a reply
    the provider billed that the model refuses; the call must raise a
    DegradedResponse whose usage carries the reply's token counts
    (DegradedResponse.usage), and a CostBudget the check binds for the call
    must be charged for them once with nothing left reserved. An adapter
    that drops the usage of a reply it refuses leaves the call uncharged,
    which this check reports.

    The stream arm runs under billed_stream_failure_mode: the stream
    reports usage and then fails, and a CostBudget the check binds must be
    charged that usage once when the stream is consumed through
    consume_model_stream. Without that hook the detail says the arm was not
    checked.
    """
    check = "billed_failure_accounting"
    hook = case.billed_failure_mode
    stream_hook = case.billed_stream_failure_mode
    if hook is None and stream_hook is None:
        return _skipped(
            check, "no billed_failure_mode hook to answer with a billed reply"
        )
    try:
        bound = await _off_loop(case, lambda: case.model.cost_budget)
    except Exception as exc:
        return _failed(check, f"cost_budget raised {_failure_text(exc)}")
    if bound is not None:
        return _skipped(check, "the case bound a CostBudget; the check binds its own")
    if hook is None:
        one_shot: Tuple[str, str] = (
            "passed",
            "one-shot arm not checked: no billed_failure_mode",
        )
    else:
        one_shot = await _billed_one_shot_arm(case, hook)
    if one_shot[0] == "failed":
        return _failed(check, one_shot[1])
    if stream_hook is None:
        if one_shot[0] == "skipped":
            return _skipped(check, one_shot[1])
        return _passed(
            check,
            f"{one_shot[1]}; stream arm not checked: no billed_stream_failure_mode",
        )
    passed, stream_detail = await _billed_stream_arm(case, stream_hook)
    detail = f"{one_shot[1]}; {stream_detail}"
    return _passed(check, detail) if passed else _failed(check, stream_detail)


async def _billed_one_shot_arm(
    case: ChatModelConformanceCase, hook: Callable[[], ContextManager[Usage]]
) -> Tuple[str, str]:
    """The one-shot arm: "passed", "failed" or "skipped", and the detail."""
    budget = CostBudget(rates=_BILLED_RATES)
    try:
        await _off_loop(case, lambda: case.model.bind_cost_budget(budget))
    except Exception as exc:
        return "failed", f"bind_cost_budget raised {_failure_text(exc)}"
    try:
        # The hook is wired to the transport under test, so each stage of
        # its context-manager protocol is a touch and runs off the loop.
        cm = await _off_loop(case, hook)
        expected = await _off_loop(case, lambda: cm.__enter__())
        caught: Optional[BaseException] = None
        try:
            await _acall(case, lambda: case.model.ainvoke(case.messages))
        except BaseException as exc:
            caught = exc
        handled = await _off_loop(
            case,
            lambda: bool(
                cm.__exit__(
                    type(caught) if caught is not None else None,
                    caught,
                    caught.__traceback__ if caught is not None else None,
                )
            ),
        )
        if caught is not None and not exact_isinstance(caught, Exception):
            raise caught
        if not exact_isinstance(expected, Usage):
            return "failed", "the billed_failure_mode hook yielded no Usage to compare"
        billed = _token_counts(expected)
        if not (billed[0] or billed[1]):
            return "skipped", "the billed reply reports no tokens to charge"
        passed, detail = await _off_loop(
            case, lambda: _billed_failure_verdict(caught, handled, billed, budget)
        )
        return ("passed" if passed else "failed"), detail
    finally:
        await _off_loop(case, lambda: case.model.bind_cost_budget(None))


async def _billed_stream_arm(
    case: ChatModelConformanceCase, hook: Callable[[], ContextManager[Usage]]
) -> Tuple[bool, str]:
    """The stream arm: a stream that fails after reporting usage is charged it once."""
    if not await _off_loop(case, _declares(case, "streaming")):
        return True, "stream arm not checked: the model declares no streaming"
    budget = CostBudget(rates=_BILLED_RATES)
    try:
        await _off_loop(case, lambda: case.model.bind_cost_budget(budget))
    except Exception as exc:
        return False, f"bind_cost_budget raised {_failure_text(exc)}"
    try:
        cm = await _off_loop(case, hook)
        expected = await _off_loop(case, lambda: cm.__enter__())
        caught: Optional[BaseException] = None
        try:
            await case.call(
                consume_model_stream(
                    case.model,
                    case.messages,
                    events=None,
                    source=StreamSource.PLANNER,
                )
            )
        except BaseException as exc:
            caught = exc
        handled = await _off_loop(
            case,
            lambda: bool(
                cm.__exit__(
                    type(caught) if caught is not None else None,
                    caught,
                    caught.__traceback__ if caught is not None else None,
                )
            ),
        )
        if caught is not None and not exact_isinstance(caught, Exception):
            raise caught
        if not exact_isinstance(expected, Usage):
            return False, (
                "the billed_stream_failure_mode hook yielded no Usage to compare"
            )
        if caught is None or handled:
            return False, "the stream under billed_stream_failure_mode did not fail"
        if not exact_isinstance(caught, DegradedResponse):
            return False, (
                f"the stream under billed_stream_failure_mode raised "
                f"{_failure_text(caught)}; the contract is a DegradedResponse"
            )
        counts = _token_counts(expected)
        owed = budget.cost_usd(counts[0] or 0, counts[1] or 0)
        spent = budget.session_spent_usd
        if abs(spent - owed) > 1e-9:
            return False, (
                f"the stream that failed after its usage was charged {spent!r} "
                f"USD; the usage it reported costs {owed!r} USD, charged once"
            )
        if budget.reserved_usd != 0.0:
            return False, "the bound CostBudget holds a reservation after the stream"
        return True, "a stream that failed after its usage is charged it once"
    finally:
        await _off_loop(case, lambda: case.model.bind_cost_budget(None))


def _request_event_problem(request: ModelRequestEvent, captures: bool) -> Optional[str]:
    """What is wrong with one published request event, or None when it conforms."""
    roles = request.roles
    if not exact_isinstance(roles, tuple) or not roles:
        return "the request event's roles are not a non-empty tuple"
    foreign = [
        role
        for role in roles
        if not exact_isinstance(role, str) or role not in ROLE_VOCABULARY
    ]
    if foreign:
        return (
            f"roles {foreign!r} are not in fairlib's Role vocabulary "
            f"({', '.join(sorted(ROLE_VOCABULARY))}); map the provider's "
            "names back"
        )
    rendered = request.rendered
    if rendered is not None and not captures:
        return (
            "the request event carries rendered text while the model's "
            "capture_rendered_prompt is off; rendered text is published only "
            "under that opt-in (publish through AbstractChatModel._emit_request)"
        )
    if rendered is not None and not exact_isinstance(rendered, str):
        return "the request event's rendered text is not a str"
    if request.response_schema_digest is not None:
        return (
            "the request event states a response_schema digest for a call that "
            "carried no schema"
        )
    return None


def _count_problem(name: str, count: int) -> str:
    """The detail for a call that published other than one request event."""
    detail = (
        f"{name} published {count} ModelRequestEvent(s); exactly one per call "
        "is the contract (AbstractChatModel._emit_request)"
    )
    if count == 0:
        detail += (
            "; the roles passed to _emit_request may have been outside "
            "fairlib's Role vocabulary, which it refuses to publish (see the "
            "warning log)"
        )
    return detail


async def _check_request_event(case: ChatModelConformanceCase) -> ConformanceFinding:
    """Pin one ModelRequestEvent per call, joined to its ModelInvocationEvent.

    One ainvoke must publish exactly one request event whose request_digest,
    model_name and provider equal the invocation event's, whose roles are a
    non-empty tuple drawn from fairlib's Role vocabulary, whose rendered
    text is None unless the model's capture_rendered_prompt is True (a str
    when it is), and whose response_schema_digest is None, since the call
    carried no schema (response_schema_handling checks a call that carries
    one). When the model declares streaming, one astream over the
    same messages must publish exactly one request event held to the same
    roles and rendered rules; a stream has no invocation event, so there is
    no digest join. The check's bus is bound and unbound as in
    model_invocation_event.
    """
    check = "request_event"
    bus = AgentEventBus()
    requests: List[ModelRequestEvent] = []
    invocations: List[ModelInvocationEvent] = []
    bus.subscribe(ModelRequestEvent, requests.append)
    bus.subscribe(ModelInvocationEvent, invocations.append)

    def _captures() -> bool:
        return getattr(case.model, "capture_rendered_prompt", False) is True

    def _declares_streaming() -> bool:
        capabilities = case.model.get_model_capabilities()
        if not exact_isinstance(capabilities, ModelCapabilities):
            return False
        return capabilities.streaming is True

    async def _drain_async() -> None:
        stream = await _off_loop(case, lambda: case.model.astream(case.messages))
        async for _chunk in stream:
            pass

    try:
        await _off_loop(case, lambda: case.model.bind_event_bus(bus))
    except Exception as exc:
        return _failed(check, f"bind_event_bus raised {_failure_text(exc)}")
    try:
        try:
            captures = await _off_loop(case, _captures)
        except Exception as exc:
            return _failed(
                check, f"reading capture_rendered_prompt raised {_failure_text(exc)}"
            )
        try:
            await _acall(case, lambda: case.model.ainvoke(case.messages))
        except Exception as exc:
            return _failed(check, f"ainvoke raised {_failure_text(exc)}")
        if len(requests) != 1:
            return _failed(check, _count_problem("ainvoke", len(requests)))
        request = requests[0]
        if len(invocations) != 1:
            # The join is unobservable; model_invocation_event reports the
            # missing or doubled accounting event.
            return _skipped(
                check,
                f"the call emitted {len(invocations)} ModelInvocationEvent(s), so "
                "the request event has nothing to join",
            )
        invocation = invocations[0]
        if request.request_digest != invocation.request_digest:
            return _failed(
                check,
                "the request event's request_digest differs from the invocation "
                "event's; pass the call's own messages to _emit_request",
            )
        if (request.model_name, request.provider) != (
            invocation.model_name,
            invocation.provider,
        ):
            return _failed(check, "the request event names another model")
        problem = _request_event_problem(request, captures)
        if problem is not None:
            return _failed(check, problem)
        detail = f"roles {', '.join(request.roles)}"
        try:
            streams = await _off_loop(case, _declares_streaming)
        except Exception as exc:
            return _failed(
                check, f"get_model_capabilities() raised {_failure_text(exc)}"
            )
        if not streams:
            return _passed(
                check, f"{detail}; the model declares no streaming, so no astream"
            )
        requests.clear()
        try:
            await case.call(_drain_async())
        except Exception as exc:
            return _failed(check, f"astream raised {_failure_text(exc)}")
        if len(requests) != 1:
            return _failed(check, _count_problem("astream", len(requests)))
        problem = _request_event_problem(requests[0], captures)
        if problem is not None:
            return _failed(check, f"astream: {problem}")
        return _passed(check, f"{detail}; astream publishes one event too")
    finally:
        await _off_loop(case, lambda: case.model.unbind_event_bus(bus))


# The schemas response_schema_handling drives: a plain closed object every
# dialect expresses, then a fixed probe set of shapes some dialects cannot
# express. Each holds one distinctive property name, the needle its carriage
# is looked for by in the recorded request.
_SCHEMA_SENTINEL: Dict[str, Any] = _OPTION_SENTINELS["response_schema"]
_SCHEMA_PROBES: Tuple[Tuple[str, Dict[str, Any], str], ...] = (
    (
        "open bag",
        {
            "type": "object",
            "properties": {
                "fairlib_conformance_open_bag": {
                    "type": "object",
                    "additionalProperties": True,
                }
            },
            "required": ["fairlib_conformance_open_bag"],
            "additionalProperties": False,
        },
        "fairlib_conformance_open_bag",
    ),
    (
        "recursion",
        {
            "type": "object",
            "properties": {
                "fairlib_conformance_next": {"anyOf": [{"$ref": "#"}, {"type": "null"}]}
            },
            "required": ["fairlib_conformance_next"],
            "additionalProperties": False,
        },
        "fairlib_conformance_next",
    ),
    (
        "pattern-keyed map",
        {
            "type": "object",
            "properties": {
                "fairlib_conformance_map": {
                    "type": "object",
                    "additionalProperties": {"type": "string"},
                    "propertyNames": {"pattern": "^[0-9]+$"},
                }
            },
            "required": ["fairlib_conformance_map"],
            "additionalProperties": False,
        },
        "fairlib_conformance_map",
    ),
    (
        "non-structural extra keyword",
        {
            "type": "object",
            "properties": {
                "fairlib_conformance_extra": {
                    "type": "string",
                    "x-fairlib-conformance": "note",
                }
            },
            "required": ["fairlib_conformance_extra"],
            "additionalProperties": False,
        },
        "fairlib_conformance_extra",
    ),
    (
        "nullable field with a non-null default",
        {
            "type": "object",
            "properties": {
                "fairlib_conformance_nullable": {
                    "anyOf": [{"type": "integer"}, {"type": "null"}],
                    "default": 5,
                }
            },
            "additionalProperties": False,
        },
        "fairlib_conformance_nullable",
    ),
)


async def _check_response_schema_handling(
    case: ChatModelConformanceCase,
) -> ConformanceFinding:
    """Pin the response_schema contract: declared and judged, or refused.

    response_schema is a call-only option, so construction options refuse it
    under every spelling (through _checked_persisted_options). A model that
    does not declare it answers response_schema_refusal with a reason and
    refuses a call carrying a schema on every entry before any transport
    call. A model that declares it names its dialect: it carries a plain
    closed object, and gives each schema of a fixed probe set (an open bag,
    recursion, a pattern-keyed map, a non-structural keyword, a nullable
    field with a non-null default) a verdict that its calls agree with: a
    schema it accepts reaches the request and the call's ModelRequestEvent
    states the schema's digest, and one it refuses is refused with
    ConfigurationError before any transport call. Every declared synonym of
    response_schema is driven the same way.
    """
    check = "response_schema_handling"

    def _declared() -> Tuple[str, bool, List[str]]:
        model = case.model
        try:
            aliases = _provider_option_aliases(model, _provider_option_names(model))
        except ConfigurationError as exc:
            return (
                f"provider_option_aliases is refused: {exception_text(exc)}",
                False,
                [],
            )
        capabilities = model.get_model_capabilities()
        if not exact_isinstance(capabilities, ModelCapabilities):
            return (
                "get_model_capabilities() did not return a ModelCapabilities",
                False,
                [],
            )
        declared = declares_response_schema(model)
        synonyms = sorted(
            name for name, target in aliases.items() if target == "response_schema"
        )
        return "", declared, synonyms

    error, declared, synonyms = await _off_loop(case, _declared)
    if error:
        return _failed(check, error)
    spellings = ("response_schema", *synonyms)
    for spelling in spellings:
        caught: Optional[BaseException] = None

        def _persist(name: str = spelling) -> object:
            return case.model._checked_persisted_options({name: dict(_SCHEMA_SENTINEL)})

        try:
            await _off_loop(case, _persist)
        except BaseException as exc:  # noqa: BLE001 - classified below
            caught = exc
        label = bounded(spelling, _SNIPPET_CHARS)
        if caught is None:
            return _failed(
                check,
                f"{label} is accepted as a construction option; a schema is one "
                "call's, refused by _checked_persisted_options",
            )
        if not exact_isinstance(caught, Exception):
            raise caught
        if not exact_isinstance(caught, ConfigurationError):
            return _failed(
                check,
                f"the construction refusal of {label} surfaced as "
                f"{_failure_text(caught)}; the contract is ConfigurationError",
            )

    def _verdict(schema: Dict[str, Any]) -> Tuple[bool, Optional[str]]:
        reason = case.model.response_schema_refusal(schema)
        if reason is None:
            return True, None
        if exact_isinstance(reason, str):
            return True, bounded(exact_str(reason), _SNIPPET_CHARS * 2)
        return False, None

    async def _judged(schema: Dict[str, Any]) -> Tuple[str, Optional[str]]:
        try:
            ok, reason = await _off_loop(case, lambda: _verdict(schema))
        except Exception as exc:
            return f"response_schema_refusal raised {_failure_text(exc)}", None
        if not ok:
            return "response_schema_refusal returned neither None nor a str", None
        return "", reason

    if not declared:
        problem, reason = await _judged(dict(_SCHEMA_SENTINEL))
        if problem:
            return _failed(check, problem)
        if reason is None:
            return _failed(
                check,
                "the model does not declare response_schema, yet "
                "response_schema_refusal gives no reason to refuse one",
            )
        problem_text = await _refused_on_every_entry(
            case,
            case.messages,
            {"response_schema": dict(_SCHEMA_SENTINEL)},
            ConfigurationError,
            "a response_schema the model does not declare",
        )
        if problem_text is not None:
            return _failed(check, problem_text)
        return _passed(
            check,
            "does not declare response_schema; refused at construction and on "
            "every entry",
        )
    hook = case.recorded_request
    schemas = (("plain closed object", _SCHEMA_SENTINEL, "fairlib_conformance_answer"),)
    verdicts: List[str] = []
    for spelling in spellings:
        label = bounded(spelling, _SNIPPET_CHARS)
        for what, schema, needle in schemas + _SCHEMA_PROBES:
            problem, reason = await _judged(dict(schema))
            if problem:
                return _failed(check, problem)
            if what == "plain closed object" and reason is not None:
                return _failed(
                    check,
                    "the model declares response_schema but refuses a plain closed "
                    f"object: {reason}; a declarer names a schema dialect",
                )
            if reason is not None:
                problem_text = await _refused_on_every_entry(
                    case,
                    case.messages,
                    {spelling: dict(schema)},
                    ConfigurationError,
                    f"the {what} schema its response_schema_refusal refuses",
                    ("ainvoke",),
                )
                if problem_text is not None:
                    return _failed(check, f"{label}: {problem_text}")
                verdicts.append(f"{what} refused")
                continue
            requests: List[ModelRequestEvent] = []
            try:
                async with _private_bus(case, requests):

                    def _call(
                        n: str = spelling, v: Dict[str, Any] = schema
                    ) -> Awaitable[Message]:
                        return case.model.ainvoke(case.messages, **{n: dict(v)})

                    await _acall(case, _call)
            except Exception as exc:
                return _failed(
                    check,
                    f"{label} carrying the {what} schema, which the model's verdict "
                    f"accepts, raised {_failure_text(exc)}",
                )
            if len(requests) != 1:
                return _failed(check, _count_problem("ainvoke", len(requests)))
            if requests[0].response_schema_digest != response_schema_digest(schema):
                return _failed(
                    check,
                    f"the request event of a call carrying the {what} schema under "
                    f"{label} does not state its digest; pass the schema to "
                    "_emit_request (response_schema=)",
                )
            if hook is not None:
                payload = await _off_loop(case, lambda: exact_str(repr(hook())))
                if needle not in payload:
                    return _failed(
                        check,
                        f"the {what} schema carried under {label} does not reach "
                        "the request payload; a schema the model accepts is sent",
                    )
            verdicts.append(f"{what} carried")
    probes = ", ".join(verdicts[: len(_SCHEMA_PROBES) + 1])
    if hook is None and any(verdict.endswith("carried") for verdict in verdicts):
        # The request events state the digest, but the payload half of the
        # check cannot run, so the check does not pass on half its evidence.
        return _skipped(
            check,
            f"the request events state the digest under {len(spellings)} "
            f"spelling(s) ({probes}); no recorded_request hook to observe the "
            "payload",
        )
    return _passed(
        check,
        f"carries response_schema under {len(spellings)} spelling(s); {probes}",
    )


# The message-role contract.

_ENTRIES = ("invoke", "ainvoke", "stream", "astream")


def _declares(case: ChatModelConformanceCase, flag: str) -> Callable[[], bool]:
    """A touch reading one capability flag; only an exact True declares it."""

    def _read() -> bool:
        capabilities = case.model.get_model_capabilities()
        if not exact_isinstance(capabilities, ModelCapabilities):
            return False
        return getattr(capabilities, flag) is True

    return _read


@contextlib.asynccontextmanager
async def _private_bus(
    case: ChatModelConformanceCase, requests: List[ModelRequestEvent]
) -> AsyncIterator[AgentEventBus]:
    """Bind a bus collecting the model's request events for the block, then unbind it."""
    bus = AgentEventBus()
    bus.subscribe(ModelRequestEvent, requests.append)
    await _off_loop(case, lambda: case.model.bind_event_bus(bus))
    try:
        yield bus
    finally:
        await _off_loop(case, lambda: case.model.unbind_event_bus(bus))


async def _send_on(
    case: ChatModelConformanceCase,
    entry: str,
    messages: List[Message],
    kwargs: Dict[str, Any],
) -> None:
    """Send one request through the named entry, draining a stream to its end."""
    if entry == "invoke":
        await _off_loop(case, lambda: case.model.invoke(messages, **kwargs))
    elif entry == "ainvoke":
        await _acall(case, lambda: case.model.ainvoke(messages, **kwargs))
    elif entry == "stream":
        await _off_loop(case, lambda: list(case.model.stream(messages, **kwargs)))
    else:

        async def _drain() -> None:
            stream = await _off_loop(
                case, lambda: case.model.astream(messages, **kwargs)
            )
            async for _chunk in stream:
                pass

        await case.call(_drain())


async def _refused_on_every_entry(
    case: ChatModelConformanceCase,
    messages: List[Message],
    kwargs: Dict[str, Any],
    expected: type,
    what: str,
    entries: Tuple[str, ...] = _ENTRIES,
) -> Optional[str]:
    """Send one offending request through every entry; the problem found, or None.

    Each entry must raise the expected typed error before any transport
    call (the recorded request unchanged) and publish no
    ModelRequestEvent. The stream entries run when the model declares
    streaming. what names the offence in the detail; entries narrows the
    entries a check has already covered another way.
    """
    if not await _off_loop(case, _declares(case, "streaming")):
        entries = tuple(
            entry for entry in entries if entry not in ("stream", "astream")
        )
    hook = case.recorded_request
    requests: List[ModelRequestEvent] = []
    async with _private_bus(case, requests):
        for entry in entries:
            before = (
                None
                if hook is None
                else await _off_loop(case, lambda: exact_str(repr(hook())))
            )
            requests.clear()
            caught: Optional[BaseException] = None
            try:
                await _send_on(case, entry, messages, kwargs)
            except BaseException as exc:  # noqa: BLE001 - classified below
                caught = exc
            if caught is None:
                return f"{entry} accepted {what}; it is refused typed, never sent"
            if not exact_isinstance(caught, Exception):
                raise caught
            if not exact_isinstance(caught, expected):
                return (
                    f"{entry} refused {what} with {_failure_text(caught)}; the "
                    f"contract is {expected.__name__}"
                )
            if hook is not None:
                after = await _off_loop(case, lambda: exact_str(repr(hook())))
                if after != before:
                    return (
                        f"{entry} reached the transport with {what} before refusing it"
                    )
            if requests:
                return (
                    f"{entry} published a ModelRequestEvent for {what} it refused; "
                    "a refused request publishes none"
                )
    return None


# A distinctive text per turn, so each turn is found in the recorded payload.
_ORDER_SYSTEM = "fairlib-conformance-order-system"
_ORDER_TURNS = (
    ("user", "fairlib-conformance-order-user-one"),
    ("assistant", "fairlib-conformance-order-assistant-one"),
    ("user", "fairlib-conformance-order-user-two"),
)
_SECOND_SYSTEM = "fairlib-conformance-order-system-two"


async def _check_message_order_delivery(
    case: ChatModelConformanceCase,
) -> ConformanceFinding:
    """Pin the message-role contract: turns reach the provider as given, in order.

    A request [system, user, assistant, user] must reach the payload with
    the three non-system turns in input order, each once, and publish a
    ModelRequestEvent whose roles are the input roles; a leading run of two
    system messages must reach the payload in order.
    """
    check = "message_order_delivery"
    hook = case.recorded_request
    if hook is None:
        return _skipped(check, "no recorded_request hook to observe the payload")
    sample = [Message(role="system", content=_ORDER_SYSTEM)] + [
        Message(role=role, content=text)  # type: ignore[arg-type]
        for role, text in _ORDER_TURNS
    ]
    requests: List[ModelRequestEvent] = []
    try:
        async with _private_bus(case, requests):
            await _acall(case, lambda: case.model.ainvoke(sample))
    except Exception as exc:
        return _failed(check, f"ainvoke raised {_failure_text(exc)}")
    payload = await _off_loop(case, lambda: exact_str(repr(hook())))
    positions = []
    for role, text in _ORDER_TURNS:
        count = payload.count(text)
        if count != 1:
            return _failed(
                check,
                f"the {role} turn {text!r} reaches the payload {count} time(s); each "
                "turn is sent once, in place, never moved into the system instruction",
            )
        positions.append(payload.index(text))
    if positions != sorted(positions):
        return _failed(check, "the non-system turns reach the payload out of order")
    if _ORDER_SYSTEM not in payload:
        return _failed(check, "the leading system text does not reach the payload")
    expected_roles = ("system",) + tuple(role for role, _ in _ORDER_TURNS)
    if len(requests) == 1 and requests[0].roles != expected_roles:
        return _failed(
            check,
            f"the request event reports roles {requests[0].roles!r}; the provider "
            f"receives {expected_roles!r}",
        )
    run = [
        Message(role="system", content=_ORDER_SYSTEM),
        Message(role="system", content=_SECOND_SYSTEM),
        Message(role="user", content=_ORDER_TURNS[0][1]),
    ]
    try:
        await _acall(case, lambda: case.model.ainvoke(run))
    except Exception as exc:
        return _failed(
            check, f"a leading run of two system messages raised {_failure_text(exc)}"
        )
    payload = await _off_loop(case, lambda: exact_str(repr(hook())))
    first, second = payload.find(_ORDER_SYSTEM), payload.find(_SECOND_SYSTEM)
    if first < 0 or second < 0 or second < first:
        return _failed(
            check,
            "a leading run of two system messages does not reach the payload in order",
        )
    return _passed(check, "every turn reaches the payload once, in order")


async def _check_non_leading_system_refusal(
    case: ChatModelConformanceCase,
) -> ConformanceFinding:
    """Pin the refusals of the role contract on every entry.

    A system message after a non-system message, and a role outside the
    Role vocabulary, are refused with ConfigurationError before any
    transport call, never hoisted, moved or sent in place.
    """
    check = "non_leading_system_refusal"
    late = [
        Message(role="system", content=_ORDER_SYSTEM),
        Message(role="user", content=_ORDER_TURNS[0][1]),
        Message(role="assistant", content=_ORDER_TURNS[1][1]),
        Message(role="system", content="fairlib-conformance-late-system"),
    ]
    foreign = [
        Message(role="user", content=_ORDER_TURNS[0][1]),
        Message(role="developer", content="fairlib-conformance-foreign-role"),  # type: ignore[arg-type]
    ]
    for sample, what in (
        (late, "a system message after a non-system message"),
        (foreign, "a role outside the Role vocabulary"),
    ):
        problem = await _refused_on_every_entry(
            case, sample, {}, ConfigurationError, what
        )
        if problem is not None:
            return _failed(check, problem)
    return _passed(
        check, "a late system message and a foreign role are refused on every entry"
    )


_PROBE_CALL_ID = "fcprobe01"
_PROBE_TOOL = "fairlib_conformance_probe"
_PROBE_RESULT = "fairlib-conformance-tool-result"


def _tool_entry(arguments: Any) -> Dict[str, Any]:
    return {
        "id": _PROBE_CALL_ID,
        "type": "function",
        "function": {"name": _PROBE_TOOL, "arguments": arguments},
    }


def _tool_samples() -> Tuple[List[Message], List[Tuple[List[Message], str]]]:
    """The paired carry sample and the three samples every model refuses."""
    head = [
        Message(role="system", content=_ORDER_SYSTEM),
        Message(role="user", content=_ORDER_TURNS[0][1]),
    ]
    paired = head + [
        Message(role="assistant", content="", tool_calls=(_tool_entry({"x": 1}),)),
        Message(role="tool", content=_PROBE_RESULT, tool_call_id=_PROBE_CALL_ID),
        Message(role="user", content=_ORDER_TURNS[2][1]),
    ]
    refused = [
        (
            head
            + [
                Message(role="assistant", content=_ORDER_TURNS[1][1]),
                Message(role="tool", content=_PROBE_RESULT),
            ],
            "an unkeyed tool message",
        ),
        (
            head
            + [
                Message(
                    role="assistant", content="", tool_calls=(_tool_entry({"x": 1}),)
                ),
                Message(role="tool", content=_PROBE_RESULT, tool_call_id="fcother01"),
            ],
            "a tool message that answers no call",
        ),
        (
            head
            + [Message(role="assistant", content="", tool_calls=(_tool_entry("{}"),))],
            "a tool_calls entry whose arguments are not a mapping",
        ),
    ]
    return paired, refused


async def _check_tool_result_handling(
    case: ChatModelConformanceCase,
) -> ConformanceFinding:
    """Pin the tool-turn contract: carried when declared, refused otherwise.

    The paired sample (an assistant turn carrying one tool call, the tool
    turn keyed to it, then a user turn) is sent once; the tool_results flag
    is read after that call, because a model may settle it at its first
    call. A model that declares True carries it (the tool content reaches
    the payload after the call, and the request event reports the tool
    turn in place); a model that declares False refuses it with
    ConfigurationError. Every model refuses an unkeyed tool message, a tool
    message that answers no call, and a malformed tool_calls entry, on
    every entry.
    """
    check = "tool_result_handling"
    paired, refused = _tool_samples()
    hook = case.recorded_request
    requests: List[ModelRequestEvent] = []
    caught: Optional[BaseException] = None
    async with _private_bus(case, requests):
        try:
            await _acall(case, lambda: case.model.ainvoke(paired))
        except BaseException as exc:  # noqa: BLE001 - classified below
            caught = exc
    if caught is not None and not exact_isinstance(caught, Exception):
        raise caught
    declares = await _off_loop(case, _declares(case, "tool_results"))
    if declares:
        if caught is not None:
            return _failed(
                check,
                "the model declares tool_results but refused a paired tool turn: "
                f"{_failure_text(caught)}",
            )
        if hook is not None:
            payload = await _off_loop(case, lambda: exact_str(repr(hook())))
            call, result = payload.find(_PROBE_TOOL), payload.find(_PROBE_RESULT)
            if call < 0 or result < call:
                return _failed(
                    check,
                    "the paired tool turn does not reach the payload after its call",
                )
        roles = tuple(message.role for message in paired)
        if len(requests) == 1 and requests[0].roles != roles:
            return _failed(
                check,
                f"the request event reports roles {requests[0].roles!r} for a "
                f"paired tool turn; the provider receives {roles!r} in place",
            )
    else:
        if caught is None:
            return _failed(
                check,
                "the model does not declare tool_results but accepted a paired "
                "tool turn; it is refused typed, never dropped or sent as text",
            )
        if not exact_isinstance(caught, ConfigurationError):
            return _failed(
                check,
                f"the refusal of a paired tool turn surfaced as "
                f"{_failure_text(caught)}; the contract is ConfigurationError",
            )
    for sample, what in refused:
        problem = await _refused_on_every_entry(
            case, sample, {}, ConfigurationError, what
        )
        if problem is not None:
            return _failed(check, problem)
    verdict = "carries a paired tool turn" if declares else "refuses tool turns"
    return _passed(check, f"{verdict}; malformed tool turns are refused on every entry")


async def _check_tool_calls_role_refusal(
    case: ChatModelConformanceCase,
) -> ConformanceFinding:
    """Pin that only an assistant message carries tool_calls.

    A user message carrying a well-formed tool_calls entry is refused with
    ConfigurationError on every entry before any transport call, whatever
    the model declares about tool turns, never sent with the calls or
    without them.
    """
    check = "tool_calls_role_refusal"
    sample = [
        Message(role="system", content=_ORDER_SYSTEM),
        Message(
            role="user",
            content=_ORDER_TURNS[0][1],
            tool_calls=(_tool_entry({"x": 1}),),
        ),
    ]
    problem = await _refused_on_every_entry(
        case, sample, {}, ConfigurationError, "a user message carrying tool_calls"
    )
    if problem is not None:
        return _failed(check, problem)
    return _passed(
        check, "a user message carrying tool_calls is refused on every entry"
    )


async def _check_bus_fan_out(case: ChatModelConformanceCase) -> ConformanceFinding:
    """Pin the bind contract: every bound bus hears each event once.

    Two buses bound together hear the same events of one call, each event
    once; a bus bound twice and unbound once stays bound and hears each
    event of the next call once; an unbound bus hears nothing; unbinding a
    bus never bound does nothing. The events counted are the model's
    request and invocation events, whichever it publishes. The check
    unbinds every bus it bound.
    """
    check = "bus_fan_out"
    first, second, stranger = AgentEventBus(), AgentEventBus(), AgentEventBus()
    heard: Dict[int, List[object]] = {id(first): [], id(second): []}
    for bus in (first, second):
        for kind in (ModelRequestEvent, ModelInvocationEvent):
            bus.subscribe(kind, heard[id(bus)].append)
    bound: List[AgentEventBus] = []

    async def _bind(bus: AgentEventBus) -> None:
        await _off_loop(case, lambda: case.model.bind_event_bus(bus))
        bound.append(bus)

    async def _unbind(bus: AgentEventBus) -> None:
        await _off_loop(case, lambda: case.model.unbind_event_bus(bus))
        bound.remove(bus)

    def _once_each(events: List[object]) -> bool:
        return len({id(event) for event in events}) == len(events)

    try:
        try:
            await _bind(first)
            await _bind(second)
        except Exception as exc:
            return _failed(check, f"bind_event_bus raised {_failure_text(exc)}")
        try:
            await _acall(case, lambda: case.model.ainvoke(case.messages))
        except Exception as exc:
            return _failed(check, f"ainvoke raised {_failure_text(exc)}")
        one, two = heard[id(first)], heard[id(second)]
        if not one and not two:
            return _skipped(check, "the model published no event to observe")
        if [id(e) for e in one] != [id(e) for e in two]:
            return _failed(
                check,
                f"two bound buses heard {len(one)} and {len(two)} event(s) of one "
                "call; binding adds a bus, and every bound bus hears each event",
            )
        if not _once_each(one):
            return _failed(check, "a bound bus heard the same event more than once")
        try:
            await _unbind(second)
            await _bind(first)
            await _unbind(first)
            await _off_loop(case, lambda: case.model.unbind_event_bus(stranger))
        except Exception as exc:
            return _failed(check, f"unbind_event_bus raised {_failure_text(exc)}")
        expected = len(one)
        for events in heard.values():
            events.clear()
        try:
            await _acall(case, lambda: case.model.ainvoke(case.messages))
        except Exception as exc:
            return _failed(check, f"ainvoke raised {_failure_text(exc)}")
        if heard[id(second)]:
            return _failed(check, "an unbound bus still heard the model's events")
        if len(heard[id(first)]) != expected or not _once_each(heard[id(first)]):
            return _failed(
                check,
                f"a bus bound twice and unbound once heard {len(heard[id(first)])} "
                f"event(s) of one call, not {expected}; it stays bound and hears "
                "each event once",
            )
        return _passed(
            check,
            "each bound bus hears every event once; unbind removes one binding",
        )
    finally:
        for bus in list(bound):
            with contextlib.suppress(Exception):
                await _off_loop(case, lambda b=bus: case.model.unbind_event_bus(b))


# The token counts a partial stream Usage carries, in _token_counts order.
_USAGE_COUNTS = ("prompt_tokens", "completion_tokens")


def _partial_usage_problem(
    name: str,
    usage: Usage,
    previous: Optional[Tuple[Optional[int], Optional[int]]],
) -> str:
    """What is wrong with one partial stream Usage, or the empty str."""
    if usage.done_reason is not None:
        return (
            f"{name} yielded a partial Usage that names a done_reason; only "
            "the last chunk's Usage does"
        )
    counts = _token_counts(usage)
    if counts == (None, None):
        return f"{name} yielded a partial Usage with no token count"
    if previous is not None:
        for field, now, before in zip(_USAGE_COUNTS, counts, previous):
            if before is not None and (now is None or now < before):
                return (
                    f"{name} yielded a partial Usage whose {field} went from "
                    f"{before} to {now}; partial usage is cumulative"
                )
    return ""


async def _check_streaming_usage(case: ChatModelConformanceCase) -> ConformanceFinding:
    """Pin the stream usage contract: the last chunk carries the Usage.

    A model that declares streaming reports its usage record, with a
    done_reason, on the last chunk of stream and of astream, so a consumer
    reads cost and truncation off one place. An earlier chunk carries a
    Usage only as a partial: empty content, no done_reason, at least one
    token count, and cumulative - a count that was an int stays an int and
    never decreases, and the final Usage is no smaller on every count the
    two share.
    """
    check = "streaming_usage"
    if not await _off_loop(case, _declares(case, "streaming")):
        return _skipped(check, "the model declares no streaming")

    def _drain_sync() -> List[Message]:
        return list(case.model.stream(case.messages))

    async def _drain_async() -> List[Message]:
        chunks: List[Message] = []
        stream = await _off_loop(case, lambda: case.model.astream(case.messages))
        async for chunk in stream:
            chunks.append(chunk)
        return chunks

    def _problem(name: str, chunks: List[Message]) -> str:
        if not chunks:
            return f"{name} yielded no chunks"
        for chunk in chunks:
            if not exact_isinstance(chunk, Message):
                return f"{name} yielded {type_name(chunk)}, not a Message"
        previous: Optional[Tuple[Optional[int], Optional[int]]] = None
        for chunk in chunks[:-1]:
            if chunk.usage is None:
                continue
            if chunk.content != "" or not exact_isinstance(chunk.usage, Usage):
                return f"{name} carried a Usage before its last chunk"
            problem = _partial_usage_problem(name, chunk.usage, previous)
            if problem:
                return problem
            previous = _token_counts(chunk.usage)
        usage = chunks[-1].usage
        if not exact_isinstance(usage, Usage):
            return f"the last chunk of {name} carries no Usage"
        if usage.done_reason is None:
            return f"the Usage on the last chunk of {name} names no done_reason"
        if previous is not None:
            for field, final, partial in zip(
                _USAGE_COUNTS, _token_counts(usage), previous
            ):
                if final is not None and partial is not None and final < partial:
                    return (
                        f"the last chunk of {name} reports {field} {final}, "
                        f"below the {partial} a partial reported"
                    )
        return ""

    try:
        sync_chunks = await _off_loop(case, _drain_sync)
        async_chunks = await case.call(_drain_async())
    except Exception as exc:
        return _failed(check, f"streaming raised {_failure_text(exc)}")
    for name, chunks in (("stream", sync_chunks), ("astream", async_chunks)):
        problem = await _off_loop(case, lambda n=name, c=chunks: _problem(n, c))
        if problem:
            return _failed(check, problem)
    return _passed(check, "the last chunk of each stream carries its Usage")


# The calls per entry concurrent_calls sends, without and with a gate. 64 is
# above the default executor's worker count (at most 32), so a hidden
# executor shows whatever the host.
_CONCURRENT_CALLS = 8
_GATED_CONCURRENT_CALLS = 64
# How long a gate holds a batch's calls before it expires.
_GATE_WAIT_SECONDS = 10.0


def _concurrent_requests(
    case: ChatModelConformanceCase, count: int
) -> List[List[Message]]:
    """count distinct requests: the sample with one numbered user turn added."""
    return [
        case.messages + [Message(role="user", content=f"concurrent call {index}")]
        for index in range(count)
    ]


async def _concurrent_batch(
    case: ChatModelConformanceCase, entry: str, requests: List[List[Message]]
) -> List[object]:
    """Send every request at once on one entry: ainvoke from tasks, invoke from threads."""
    if entry == "ainvoke":
        calls = [
            _acall(case, lambda request=request: case.model.ainvoke(request))
            for request in requests
        ]
    else:
        calls = [
            _off_loop(case, lambda request=request: case.model.invoke(request))
            for request in requests
        ]
    return list(await asyncio.gather(*calls, return_exceptions=True))


def _event_digests(events: List[ModelInvocationEvent]) -> List[str]:
    """The request_digest of each event, read by exact type; anything else reads as empty."""
    return sorted(
        exact_str(event.request_digest)
        if exact_isinstance(event.request_digest, str)
        else ""
        for event in events
    )


async def _check_concurrent_calls(case: ChatModelConformanceCase) -> ConformanceFinding:
    """Pin how one instance serves concurrent calls on invoke and ainvoke.

    The check sends distinct requests at once, first on ainvoke from tasks
    on the suite's loop, then on invoke from as many threads. Each call
    must end in a reply or an AdapterError, each must publish exactly one
    ModelInvocationEvent carrying its own request's digest, and a
    CostBudget the check binds (when the case bound none) must hold no
    reservation after. Under the case's concurrency_gate the fake holds
    every reply until the model's declared guaranteed_concurrent_calls are
    in flight together (all of them when it declares None); a gate that
    never opens is a bound below the declared floor. The gate sees bounds
    in the adapter's own code, not a pool inside the transport the fake
    replaces. A declaration that is neither a positive int nor None is a
    finding.
    """
    check = "concurrent_calls"
    hook = case.concurrency_gate
    count = _GATED_CONCURRENT_CALLS if hook is not None else _CONCURRENT_CALLS
    try:
        capabilities = await _off_loop(
            case, lambda: case.model.get_model_capabilities()
        )
        bound = await _off_loop(case, lambda: case.model.cost_budget)
    except Exception as exc:
        return _failed(check, f"reading the model raised {_failure_text(exc)}")
    try:
        floor = await _off_loop(case, lambda: _concurrency_floor(capabilities))
    except ConfigurationError as exc:
        return _failed(check, exception_text(exc))
    except Exception as exc:
        return _failed(
            check,
            f"reading guaranteed_concurrent_calls raised {_failure_text(exc)}",
        )
    target = count if floor is None else min(count, floor)
    bus = AgentEventBus()
    heard: List[ModelInvocationEvent] = []
    lock = threading.Lock()

    def _hear(event: ModelInvocationEvent) -> None:
        with lock:
            heard.append(event)

    bus.subscribe(ModelInvocationEvent, _hear)
    budget = CostBudget(rates=_BILLED_RATES) if bound is None else None
    try:
        await _off_loop(case, lambda: case.model.bind_event_bus(bus))
    except Exception as exc:
        return _failed(check, f"bind_event_bus raised {_failure_text(exc)}")
    try:
        if budget is not None:
            await _off_loop(case, lambda: case.model.bind_cost_budget(budget))
        for entry in ("ainvoke", "invoke"):
            with lock:
                heard.clear()
            requests = _concurrent_requests(case, count)
            expected = sorted(request_digest(request) for request in requests)
            gate = (
                ConcurrencyGate(target, _GATE_WAIT_SECONDS)
                if hook is not None
                else None
            )
            installed: Optional[ContextManager[None]] = None
            if hook is not None and gate is not None:
                # The hook is the case's code, wired to the fake transport,
                # so each stage of its protocol is a touch off the loop.
                built = gate
                entering = await _off_loop(case, lambda: hook(built))
                await _off_loop(case, lambda: entering.__enter__())
                installed = entering
            try:
                outcomes = await _concurrent_batch(case, entry, requests)
            finally:
                if installed is not None:
                    leaving = installed
                    await _off_loop(case, lambda: leaving.__exit__(None, None, None))
            for outcome in outcomes:
                if exact_isinstance(outcome, BaseException) and not exact_isinstance(
                    outcome, Exception
                ):
                    raise cast(BaseException, outcome)
                if exact_isinstance(outcome, Exception) and not exact_isinstance(
                    outcome, AdapterError
                ):
                    return _failed(
                        check,
                        f"a concurrent {entry} call raised "
                        f"{_failure_text(cast(Exception, outcome))}",
                    )
            replies = [
                outcome
                for outcome in outcomes
                if not exact_isinstance(outcome, BaseException)
            ]
            problems = await _off_loop(
                case, lambda: [e for e in map(_reply_error, replies) if e]
            )
            if problems:
                return _failed(
                    check,
                    f"a concurrent {entry} call {bounded(problems[0], _SNIPPET_CHARS)}",
                )
            with lock:
                events = list(heard)
            if len(events) != count:
                return _failed(
                    check,
                    f"{count} concurrent {entry} calls emitted {len(events)} "
                    "ModelInvocationEvent(s); exactly one per call is the contract",
                )
            if await _off_loop(case, lambda: _event_digests(events)) != expected:
                return _failed(
                    check,
                    f"the events of {count} concurrent {entry} calls do not carry "
                    "each request's digest once",
                )
            if gate is not None and not gate.opened:
                return _failed(
                    check,
                    f"only {gate.peak} of {target} {entry} calls were in flight "
                    "together",
                )
        if budget is not None and budget.reserved_usd != 0.0:
            return _failed(
                check, "the bound CostBudget holds a reservation after the calls"
            )
    except Exception as exc:
        return _failed(check, f"the concurrent calls raised {_failure_text(exc)}")
    finally:
        await _off_loop(case, lambda: case.model.unbind_event_bus(bus))
        if budget is not None:
            await _off_loop(case, lambda: case.model.bind_cost_budget(None))
    if hook is None:
        return _passed(
            check,
            f"{count} concurrent calls per entry, each with one event; floor not "
            "checked: no concurrency_gate",
        )
    declared = "None" if floor is None else str(floor)
    return _passed(
        check,
        f"{count} concurrent calls per entry, each with one event; {target} in "
        f"flight together (guaranteed_concurrent_calls {declared})",
    )


_CHECKS: Tuple[Tuple[str, _Check], ...] = (
    ("declared_surface", _check_declared_surface),
    ("describe_config", _check_describe_config),
    ("construction", _check_construction),
    ("capabilities", _check_capabilities),
    ("token_estimate", _check_token_estimate),
    ("control_token_texts_declared", _check_control_token_texts_declared),
    ("control_token_text_inert", _check_control_token_text_inert),
    ("ainvoke_returns_assistant_message", _check_ainvoke_reply),
    ("system_message_delivery", _check_system_delivery),
    ("message_order_delivery", _check_message_order_delivery),
    ("non_leading_system_refusal", _check_non_leading_system_refusal),
    ("tool_result_handling", _check_tool_result_handling),
    ("tool_calls_role_refusal", _check_tool_calls_role_refusal),
    ("stateless_calls", _check_stateless_calls),
    ("vision_image_handling", _check_vision_handling),
    ("usage_reporting", _check_usage_reporting),
    ("output_budget_accepted", _check_output_budget),
    ("generation_option_handling", _check_generation_option_handling),
    ("stop_sequence_limit", _check_stop_sequence_limit),
    ("construction_stop_merge", _check_construction_stop_merge),
    ("option_synonym_handling", _check_option_synonym_handling),
    ("response_schema_handling", _check_response_schema_handling),
    ("model_invocation_event", _check_model_invocation_event),
    ("billed_failure_accounting", _check_billed_failure),
    ("request_event", _check_request_event),
    ("bus_fan_out", _check_bus_fan_out),
    ("sync_async_parity", _check_sync_async_parity),
    ("streaming_consistency", _check_streaming),
    ("streaming_usage", _check_streaming_usage),
    ("typed_failure", _check_typed_failure),
    ("model_capability_gating", _check_model_capability_gating),
    ("ainvoke_cooperates_with_the_loop", _check_cooperates_with_loop),
    ("ainvoke_budget_steps_off_loop", _check_budget_steps_off_loop),
    ("concurrent_calls", _check_concurrent_calls),
)

CHAT_MODEL_CHECKS: Tuple[str, ...] = tuple(name for name, _ in _CHECKS)
"""The check names, in the order a report lists them."""


async def acheck_chat_model_conformance(
    case: ChatModelConformanceCase,
) -> ConformanceReport:
    """Run every check over the case and return the report.

    Nothing the adapter throws escapes, whatever its base class; only the
    caller's own interrupts (KeyboardInterrupt, SystemExit, a cancellation
    of the suite's task) propagate.
    """
    findings: List[ConformanceFinding] = []
    for name, check in _CHECKS:
        try:
            findings.append(await check(case))
        except (KeyboardInterrupt, SystemExit):
            raise
        except asyncio.CancelledError:
            if _suite_cancelled():
                # The suite's own task is being cancelled; that is the caller's.
                raise
            findings.append(
                _failed(
                    name,
                    "the adapter let a cancellation escape that was not the suite's",
                )
            )
        except BaseException as exc:
            findings.append(_failed(name, f"check raised {_failure_text(exc)}"))
    try:
        # The name read touches describe_config on an untrusted model, so it
        # runs off the loop thread under the same bound as every other read.
        subject = await _off_loop(case, lambda: case.report_name)
    except (KeyboardInterrupt, SystemExit):
        raise
    except asyncio.CancelledError:
        if _suite_cancelled():
            raise
        subject = type(case.model).__name__
    except BaseException:
        subject = type(case.model).__name__
    return ConformanceReport(subject, tuple(findings))


def check_chat_model_conformance(case: ChatModelConformanceCase) -> ConformanceReport:
    """Synchronous form of acheck_chat_model_conformance for a caller with no event loop.

    Raises:
        ConfigurationError: when called from inside a running event loop;
            await acheck_chat_model_conformance there instead.
    """
    from fairlib.core.errors import ConfigurationError

    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(acheck_chat_model_conformance(case))
    raise ConfigurationError(
        "check_chat_model_conformance was called inside a running event loop; "
        "await acheck_chat_model_conformance instead."
    )
