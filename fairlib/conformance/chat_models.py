# <NOT_REVIEWED>
"""The chat-model (adapter) conformance suite.

Every check is written against the AbstractChatModel contract in
fairlib.core.interfaces.llm, never against a particular provider. A check
never raises: its verdict is a ConformanceFinding, and the findings for one
adapter form a ConformanceReport, so a failing adapter is described rather
than thrown. The suite is pytest-free so it can be imported from any test
runner, a notebook, or a demo. It proves what an implementer must do; a gate
fairlib runs for every model is proven once, in fairlib's own tests, and no
case takes a hook for one.

Static checks read the declared surface: the call methods, the capability
dict, the config description, and the token estimator. Behavioral checks
call the adapter on the sample messages a ChatModelConformanceCase supplies
and are reported as not observed when the case supplies no way to observe
them, so an adapter without a recording transport still gets its declaration
checked. A check that could not observe the property it names reports not
observed, never passed, so a green line is always evidence and a report
holding one is not proven. A check the model's own declaration rules out
reports not applicable.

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
the loop check finds the shape when the call returns.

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
import threading
import time
from dataclasses import dataclass, fields
from enum import Enum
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

from fairlib.conformance._bounded import (
    bounded_await,
    largest_loop_gap,
    loop_cooperation,
    off_loop,
)
from fairlib.conformance._report import (
    ConformanceFinding,
    ConformanceReport,
    failed,
    not_applicable,
    not_observed,
    passed,
)
from fairlib.conformance._runner import failure_words
from fairlib.core._model_gates import (
    concurrency_floor,
    provider_option_aliases,
    provider_option_names,
)
from fairlib.core.budget import CostBudget, CostRates, cost_budget_scope
from fairlib.core.errors import (
    AdapterError,
    ConfigurationError,
    DegradedResponse,
    FairlibError,
)
from fairlib.core.event_bus import AgentEventBus
from fairlib.core.events import (
    ModelInvocationEvent,
    ModelRequestEvent,
)
from fairlib.core.generation_options import (
    GENERATION_OPTION_NAMES,
)
from fairlib.core.interfaces.llm import AbstractChatModel, declares_response_schema
from fairlib.core.limits import (
    bounded,
    exact_isinstance,
    exact_str,
    exception_text,
    exception_type_name,
    type_name,
)
from fairlib.core.message import (
    Message,
    TextBlock,
    ToolCallBlock,
    Usage,
)
from fairlib.core.model_invocation import (
    failure_usage,
    request_digest,
    response_schema_digest,
)
from fairlib.core.types import ModelCapabilities, ModelDescription

_SNIPPET_CHARS = 80

_T = TypeVar("_T")


def default_sample_messages() -> List[Message]:
    """A two-message sample with a system turn the delivery check can trace."""
    return [
        Message.system("You are a conformance fixture."),
        Message.user("Reply with one short word."),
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

    The behavioral checks call the model up to fifty-nine times per report
    (invoke 13, ainvoke 34, stream 6 and astream 6 when the case supplies a
    recorded request, a failure mode, a billed failure mode and a vision
    sample, and the model declares streaming, tool_results and the neutral
    generation options and no response_schema). declared_option_carried
    spends one call per option the model declares but max_tokens and stop,
    and output_budget_accepted and stop_carried one each for those two.
    Sixteen of the calls are refusals that never reach the wire: the three
    malformed tool turns of tool_result_handling on every entry, and the
    four response_schema_handling spends on every entry for a model that
    does not declare response_schema. A model that declares it spends six
    on ainvoke instead, one plain schema and five probe schemas, each
    carried or refused by the model's own verdict, and six more per synonym
    of response_schema. control_token_texts_declared spends one ainvoke
    only when the declaration answers after a request (an adapter that
    reads its vocabulary from its server). concurrent_calls spends 16 calls
    (8 ainvoke, 8 invoke), or 128 under a concurrency_gate. The sample must be
    safe to repeat; a case pointed at a paid live endpoint spends real money per
    report. The suite's own tests pin the count.

    Attributes:
        model: The chat model under test, fully constructed.
        sample_messages: The conversation every behavioral check sends.
            None uses default_sample_messages(). The system-message
            delivery check traces the first system turn's content, and is
            not observed when the sample has no system turn or that turn's
            content is empty.
        recorded_request: Returns the transport-level payload of the most
            recent call, however the case's transport records it. None
            leaves the wire-level checks (delivery, statelessness) not
            observed.
        failure_mode: A context manager under which every transport call
            fails with the provider's native error, so the typed-failure
            check can observe the error channel. None leaves that check not
            observed.
        billed_failure_mode: A context manager under which every transport
            call answers with a reply the provider billed and the model
            must refuse (a refusal, or a body with no text); entering it
            yields the Usage that reply reports. The billed-failure check
            requires the raised DegradedResponse to carry that usage. None, or
            a model with no such refusal, leaves that check not observed.
        vision_sample: A user Message carrying at least one image, sent
            by the vision image-handling check. A model declaring the
            vision capability must carry the images into its payload; a
            model not declaring it must refuse them on the typed channel.
            None or an image-free sample leaves the check not observed. The
            sample is case-author data, like sample_messages.
        deterministic: Whether identical calls produce identical response
            text on this transport. A recording fake is; a live model is
            not, and the parity and streaming-content comparisons are not
            observed.
        timeout_seconds: Wall-clock bound on each call of the model; a
            call that overruns it is a failed finding. 0 means unbounded.
        label: A name for the report; the described model_name when None.
        expected_control_texts: The model's real control-token texts (from
            its tokenizer or its server), which the model's declaration must
            hold; control_token_texts_complete fails a declaration that misses
            one. None takes an empty declaration as the adapter author's word,
            so it goes unchecked for a templated model, and leaves any other
            declaration not observed. It is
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
    """

    model: AbstractChatModel
    sample_messages: Optional[List[Message]] = None
    recorded_request: Optional[Callable[[], object]] = None
    failure_mode: Optional[Callable[[], ContextManager[None]]] = None
    vision_sample: Optional[Message] = None
    deterministic: bool = True
    timeout_seconds: float = 0
    label: Optional[str] = None
    billed_failure_mode: Optional[Callable[[], ContextManager[Usage]]] = None
    expected_control_texts: Optional[frozenset[str]] = None
    concurrency_gate: Optional[Callable[[ConcurrencyGate], ContextManager[None]]] = None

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
        if exact_str(message.role) == "system" and exact_isinstance(message.text, str):
            return exact_str(message.text)
    return None


def _reply_error(reply: object) -> str:
    """Why an object is not the assistant Message the contract requires; empty when it is.

    Reads the reply's attributes, which a Message subclass controls, so
    callers run it inside an _off_loop closure like any other touch.
    """
    if not exact_isinstance(reply, Message):
        return f"returned {type(reply).__name__}, not a Message"
    if not exact_isinstance(reply.text, str):
        return f"reply text is {type(reply.text).__name__}, not a str"
    if exact_str(reply.role) != "assistant":
        return f"reply role is {exact_str(str(reply.role))!r}, not 'assistant'"
    return ""


def _reply_summary(reply: object) -> Tuple[str, str]:
    """The reply's contract error and its content text, as one touch."""
    error = _reply_error(reply)
    if error:
        return error, ""
    return "", exact_str(cast(Message, reply).text)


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
        return failed(check, f"missing or not callable: {', '.join(missing)}")
    return passed(check, "all seven contract methods present")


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
        return failed(check, error)
    return passed(check, detail)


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
        return failed(check, problem)
    return passed(check, "takes model_name, timeout and options by keyword")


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
        return failed(check, error)
    return passed(check, detail)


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
        return failed(check, error)
    return passed(check, detail)


# The request the declared check sends when the declaration is not ready:
# its text could spell a control token, so a model that reads its
# vocabulary when a request needs it reads it here.
_CONTROL_PROBE = "<probe>"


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
        return failed(
            check, "undeclared: control_token_texts is the AbstractChatModel default"
        )
    value, raised, problem = await _off_loop(
        case, lambda: _read_declaration(case.model)
    )
    if raised:
        try:
            await _acall(
                case,
                lambda: case.model.ainvoke([Message.user(_CONTROL_PROBE)]),
            )
        except Exception:  # noqa: BLE001 - only the declaration after it is judged
            pass
        value, raised, problem = await _off_loop(
            case, lambda: _read_declaration(case.model)
        )
        if raised:
            return failed(
                check,
                f"control_token_texts raised {raised} after a request that could "
                "read the model's vocabulary",
            )
    if problem or value is None:
        return failed(check, problem or "control_token_texts returned nothing")
    return passed(check, f"declares {len(value)} control-token text(s)")


async def _check_control_token_texts_complete(
    case: ChatModelConformanceCase,
) -> ConformanceFinding:
    """Pin that the declared texts cover what the model treats as control tokens.

    The case states the model's real control-token texts (from its tokenizer or
    its server), and a declaration that misses one fails. With none stated, an
    empty declaration is the adapter author's word that the model takes roles
    as structure, and any other declaration cannot be checked.
    """
    check = "control_token_texts_complete"
    declared, raised, problem = await _off_loop(
        case, lambda: _read_declaration(case.model)
    )
    if raised:
        return failed(check, f"control_token_texts raised {raised}")
    if problem or declared is None:
        return failed(check, problem or "control_token_texts returned nothing")
    expected = case.expected_control_texts
    if expected is None:
        if not declared:
            return not_applicable(
                check,
                "the model declares no control-token texts and the case expects none",
            )
        return not_observed(
            check, "the case states no expected_control_texts to compare with"
        )
    missing = sorted(text for text in expected if text not in declared)
    if missing:
        return failed(
            check,
            f"the declaration misses {len(missing)} of the model's control-token "
            f"texts, such as {bounded(repr(missing[0]), 80)}",
        )
    return passed(
        check,
        f"the declaration holds the model's {len(expected)} control-token text(s)",
    )


# The behavioral contract.


async def _check_ainvoke_reply(case: ChatModelConformanceCase) -> ConformanceFinding:
    check = "ainvoke_returns_assistant_message"
    try:
        reply = await _acall(case, lambda: case.model.ainvoke(case.messages))
    except Exception as exc:
        return failed(check, f"ainvoke raised {failure_words(exc)}")
    error, content = await _off_loop(case, lambda: _reply_summary(reply))
    if error:
        return failed(check, error)
    return passed(check, f"{len(content)} chars of content")


async def _check_system_delivery(case: ChatModelConformanceCase) -> ConformanceFinding:
    check = "system_message_delivery"
    needle = _system_needle(case)
    if needle is None:
        return not_observed(check, "the sample has no system turn to trace")
    if not needle.strip():
        # An empty needle is found in every payload, so searching for it
        # would report delivery that was never observed.
        return not_observed(check, "the sample's system turn has no content to trace")
    hook = case.recorded_request
    if hook is None:
        return not_observed(check, "no recorded_request hook to observe the payload")
    try:
        await _acall(case, lambda: case.model.ainvoke(case.messages))
    except Exception as exc:
        return failed(check, f"ainvoke raised {failure_words(exc)}")
    # The hook and the payload's repr are wired to the transport under
    # test, so both run off the loop like any other touch; exact_str
    # normalizes the result to a plain str inside the closure, so a
    # hostile repr() returning a str subclass cannot carry a blocking
    # __contains__ back onto the loop for the membership test below.
    payload = await _off_loop(case, lambda: exact_str(repr(hook())))
    if needle not in payload:
        return failed(
            check,
            "the system turn's content does not reach the provider payload; "
            f"looked for {bounded(needle, _SNIPPET_CHARS)!r}",
        )
    return passed(check, "the system turn's content reaches the provider payload")


async def _check_stateless_calls(case: ChatModelConformanceCase) -> ConformanceFinding:
    check = "stateless_calls"
    hook = case.recorded_request
    if hook is None:
        return not_observed(check, "no recorded_request hook to observe the payload")
    # exact_str normalizes each payload's repr to a plain str inside the
    # closure, so a hostile str subclass cannot carry a blocking __eq__ or
    # __ne__ back onto the loop for the comparison below.
    try:
        await _acall(case, lambda: case.model.ainvoke(case.messages))
        first = await _off_loop(case, lambda: exact_str(repr(hook())))
        await _acall(case, lambda: case.model.ainvoke(case.messages))
        second = await _off_loop(case, lambda: exact_str(repr(hook())))
    except Exception as exc:
        return failed(check, f"a call raised {failure_words(exc)}")
    if first != second:
        return failed(
            check,
            "two identical calls sent different payloads; the adapter is "
            "carrying state between calls",
        )
    return passed(check, "identical calls send identical payloads")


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
        return not_observed(check, "no vision sample to send")
    # The sample is case-author data; its images are read on the loop the
    # way sample_messages are. An image with no bytes would match every
    # payload, so an image-free sample is not observed rather than passed.
    images = tuple(image for image in sample.images if image)
    if not images:
        return not_observed(check, "the vision sample carries no image bytes")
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
            return failed(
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
                return failed(check, problem)
            return passed(
                check,
                "images the model cannot carry are refused on the typed "
                f"channel on every entry ({exception_type_name(caught)})",
            )
        if exact_isinstance(caught, FairlibError):
            return failed(
                check,
                f"the refusal surfaced as {exception_type_name(caught)}; a "
                "model that does not declare vision refuses images with a "
                "ConfigurationError, never a provider degradation",
            )
        if exact_isinstance(caught, Exception):
            return failed(
                check,
                f"the refusal escaped as {failure_words(caught)}; the "
                "contract is a ConfigurationError",
            )
        raise caught
    hook = case.recorded_request
    if hook is None:
        return not_observed(check, "no recorded_request hook to observe the payload")
    try:
        await _acall(case, lambda: case.model.ainvoke([sample]))
    except Exception as exc:
        return failed(check, f"ainvoke raised {failure_words(exc)}")
    payload = await _off_loop(case, lambda: exact_str(repr(hook())))
    for image in images:
        # Provider payloads carry an image as base64 text (an HTTP JSON
        # body) or as the raw bytes an SDK accepts; either is evidence.
        encoded = base64.b64encode(image).decode("ascii")
        if encoded not in payload and repr(image) not in payload:
            return failed(
                check,
                "the sample's image bytes do not reach the provider payload; "
                f"looked for base64 {bounded(encoded, _SNIPPET_CHARS)!r}",
            )
    return passed(check, "every sample image reaches the provider payload")


# A distinctive value per option name, so a match in the recorded payload
# is this check's own value and not an unrelated field.
_OPTION_SENTINELS: Dict[str, float] = {
    "frequency_penalty": 0.4242,
    "presence_penalty": 0.4242,
    "seed": 424242,
    "temperature": 0.4242,
    "top_k": 4242,
    "top_p": 0.9242,
}


async def _check_declared_option_carried(
    case: ChatModelConformanceCase,
) -> ConformanceFinding:
    """Pin that a generation option the model declares reaches its payload.

    A model declares the provider-neutral generation options it carries in
    the generation_options field of its capabilities. Each one is sent with a
    distinctive value, which must show in the recorded request, aliased onto
    the provider's own name where it differs. max_tokens and stop are not sent
    here, since output_budget_accepted and stop_carried prove them under the
    same recording hook.
    """
    check = "declared_option_carried"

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
        return failed(check, error)
    probed = carried - {"max_tokens", "stop"}
    if not probed:
        return not_applicable(
            check, "the model declares no generation option but max_tokens and stop"
        )
    hook = case.recorded_request
    if hook is None:
        return not_observed(check, "no recorded_request hook to observe the payload")
    for name in sorted(probed):
        sentinel = _OPTION_SENTINELS[name]

        def _call(n: str = name, v: Any = sentinel) -> Awaitable[Message]:
            return case.model.ainvoke(case.messages, **{n: v})

        try:
            await _acall(case, _call)
        except Exception as exc:
            return failed(
                check,
                f"{name} is declared but the call raised {failure_words(exc)}",
            )
        payload = await _off_loop(case, lambda: exact_str(repr(hook())))
        if str(sentinel) not in payload:
            return failed(
                check,
                f"{name} is declared but {sentinel!r} does not reach the "
                "request payload; a declared option is carried, aliased "
                "onto the provider's own name where it differs",
            )
    return passed(check, f"carries {', '.join(sorted(probed))}")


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


# The largest declared stop-count limit the check probes; a list that long is
# built and sent, so a larger declaration is not observed, never allocated.
_MAX_PROBED_STOP_LIMIT = 256


async def _check_stop_carried(case: ChatModelConformanceCase) -> ConformanceFinding:
    """Pin that stop sequences reach the payload, as many as the model declares it takes.

    A model that carries stop and declares max_stop_sequences N carries a list
    of N to the request, and one that declares no limit carries a list of two.
    A model that does not carry stop has nothing to prove here, and a limit too
    large to probe is not observed.
    """
    check = "stop_carried"
    error, limit, carries = await _off_loop(case, lambda: _stop_declaration(case.model))
    if error:
        return failed(check, error)
    if not carries:
        return not_applicable(check, "the model does not carry stop")
    hook = case.recorded_request
    if hook is None:
        return not_observed(check, "no recorded_request hook to observe the payload")
    if limit is not None and limit > _MAX_PROBED_STOP_LIMIT:
        return not_observed(
            check,
            f"the declared limit is too large to probe (over {_MAX_PROBED_STOP_LIMIT})",
        )
    count = 2 if limit is None else limit
    stops = [f"fairlib-conformance-stop-{index}" for index in range(count)]
    try:
        await _acall(case, lambda: case.model.ainvoke(case.messages, stop=stops))
    except Exception as exc:
        return failed(check, f"{count} stop sequences raised {failure_words(exc)}")
    payload = await _off_loop(case, lambda: exact_str(repr(hook())))
    missing = [stop for stop in stops if stop not in payload]
    if missing:
        return failed(
            check,
            f"{len(missing)} of {count} stop sequences were accepted but do not "
            "reach the request payload",
        )
    return passed(check, f"carries {count} stop sequences to the request")


async def _check_sync_async_parity(
    case: ChatModelConformanceCase,
) -> ConformanceFinding:
    check = "sync_async_parity"
    try:
        sync_reply = await _off_loop(case, lambda: case.model.invoke(case.messages))
        async_reply = await _acall(case, lambda: case.model.ainvoke(case.messages))
    except Exception as exc:
        return failed(check, f"a call raised {failure_words(exc)}")
    sync_error, sync_content = await _off_loop(case, lambda: _reply_summary(sync_reply))
    if sync_error:
        return failed(check, f"invoke {sync_error}")
    async_error, async_content = await _off_loop(
        case, lambda: _reply_summary(async_reply)
    )
    if async_error:
        return failed(check, f"ainvoke {async_error}")
    if not case.deterministic:
        return not_observed(check, "responses are not deterministic on this transport")
    if sync_content != async_content:
        return failed(check, "invoke and ainvoke return different content")
    return passed(check, "invoke and ainvoke agree")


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
        return failed(check, f"streaming raised {failure_words(exc)}")
    for chunks, name in ((sync_chunks, "stream"), (async_chunks, "astream")):
        if not chunks:
            return failed(check, f"{name} yielded no chunks")
        for chunk in chunks:
            if not exact_isinstance(chunk, Message):
                return failed(
                    check,
                    f"{name} yielded {type(chunk).__name__}, not a Message",
                )
    if not case.deterministic:
        return not_observed(check, "responses are not deterministic on this transport")
    joined = await _off_loop(
        case, lambda: "".join(exact_str(chunk.text) for chunk in async_chunks)
    )
    try:
        reply = await _acall(case, lambda: case.model.ainvoke(case.messages))
    except Exception as exc:
        return failed(check, f"ainvoke raised {failure_words(exc)}")
    error, content = await _off_loop(case, lambda: _reply_summary(reply))
    if error:
        return failed(check, f"ainvoke {error}")
    if joined != content:
        return failed(
            check,
            "astream chunks do not concatenate to ainvoke's content: "
            f"{bounded(joined, _SNIPPET_CHARS)!r} vs "
            f"{bounded(content, _SNIPPET_CHARS)!r}",
        )
    return passed(
        check,
        f"{len(sync_chunks)} sync / {len(async_chunks)} async chunk(s), "
        "concatenating to ainvoke's content",
    )


async def _check_typed_failure(case: ChatModelConformanceCase) -> ConformanceFinding:
    check = "typed_failure"
    hook = case.failure_mode
    if hook is None:
        return not_observed(check, "no failure_mode hook to observe the error channel")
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
        return failed(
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
        return passed(check, detail)
    if exact_isinstance(caught, Exception):
        return failed(
            check,
            "a transport failure escaped as "
            f"{failure_words(caught)}; the contract is a provider-tagged "
            "AdapterError (DegradedResponse carries the recovery policy)",
        )
    raise caught


async def _check_cooperates_with_loop(
    case: ChatModelConformanceCase,
) -> ConformanceFinding:
    check = "ainvoke_cooperates_with_the_loop"
    # The coroutine is constructed off the loop first, so the measure is of
    # the await itself.
    awaitable = await _off_loop(case, lambda: case.model.ainvoke(case.messages))
    try:
        gap = await largest_loop_gap(case.call(awaitable))
    except Exception as exc:
        return failed(check, f"ainvoke raised {failure_words(exc)}")
    return loop_cooperation(check, "ainvoke", gap)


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
        return not_observed(check, "no recorded_request hook to observe the payload")
    # An unusual value so a match in the payload is the budget and not
    # some unrelated field that happens to carry a round number.
    budget = 4242
    try:
        await _acall(case, lambda: case.model.ainvoke(case.messages, max_tokens=budget))
    except Exception as exc:
        return failed(check, f"ainvoke raised {failure_words(exc)}")
    payload = await _off_loop(case, lambda: exact_str(repr(hook())))
    if str(budget) not in payload:
        return failed(
            check,
            f"max_tokens={budget} did not reach the request; every "
            "implementation honors the output budget under that one "
            "name, aliasing it onto its own request",
        )
    return passed(check, f"max_tokens={budget} reaches the request")


async def _check_usage_reporting(case: ChatModelConformanceCase) -> ConformanceFinding:
    """Pin the usage contract: every one-shot reply carries the provider's Usage."""
    check = "usage_reporting"
    try:
        reply = await _acall(case, lambda: case.model.ainvoke(case.messages))
    except Exception as exc:
        return failed(check, f"ainvoke raised {failure_words(exc)}")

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
        return failed(check, "ainvoke did not return a Message")
    if usage_absent:
        return failed(
            check,
            "the returned message carries no Usage; every adapter surfaces "
            "the provider's usage record (a local runtime measures its own)",
        )
    if not described:
        return failed(check, "the returned Usage carries no provider-reported field")
    return passed(check, f"usage surfaced on the reply ({described})")


def _token_counts(usage: Usage) -> Tuple[Optional[int], Optional[int]]:
    prompt = usage.prompt_tokens
    completion = usage.completion_tokens
    return (
        int(prompt) if exact_isinstance(prompt, int) else None,
        int(completion) if exact_isinstance(completion, int) else None,
    )


async def _check_billed_refusal_carries_usage(
    case: ChatModelConformanceCase,
) -> ConformanceFinding:
    """Pin that a billed reply the model refuses raises a failure carrying its usage.

    Under the case's billed_failure_mode the transport answers with a reply
    the provider billed that the model refuses; the call must raise a
    DegradedResponse whose usage carries the reply's token counts
    (DegradedResponse.usage), since that usage is how the call is charged.
    """
    check = "billed_refusal_carries_usage"
    hook = case.billed_failure_mode
    if hook is None:
        return not_observed(
            check, "no billed_failure_mode hook to answer with a billed reply"
        )
    # The hook is wired to the transport under test, so each stage of its
    # context-manager protocol is a touch and runs off the loop.
    entering = await _off_loop(case, hook)
    expected = await _off_loop(case, lambda: entering.__enter__())
    caught: Optional[BaseException] = None
    try:
        await _acall(case, lambda: case.model.ainvoke(case.messages))
    except BaseException as exc:
        caught = exc
    handled = await _off_loop(
        case,
        lambda: bool(
            entering.__exit__(
                type(caught) if caught is not None else None,
                caught,
                caught.__traceback__ if caught is not None else None,
            )
        ),
    )
    if caught is not None and not exact_isinstance(caught, Exception):
        raise caught
    if not exact_isinstance(expected, Usage):
        return failed(check, "the billed_failure_mode hook yielded no Usage to compare")
    billed = _token_counts(expected)
    if not (billed[0] or billed[1]):
        return not_observed(check, "the billed reply reports no tokens to charge")
    if caught is None or handled:
        return failed(
            check, "the billed refusal produced a reply instead of a typed error"
        )
    if not exact_isinstance(caught, DegradedResponse):
        return failed(
            check,
            f"the billed refusal raised {failure_words(caught)}; the contract "
            "is a DegradedResponse carrying the reply's usage",
        )
    usage = failure_usage(caught)
    if usage is None:
        return failed(
            check,
            "the DegradedResponse carries no usage; a reply the provider "
            "billed is charged through DegradedResponse.usage",
        )
    carried = _token_counts(usage)
    if carried != billed:
        return failed(
            check,
            f"the failure carries {carried[0]}/{carried[1]} prompt/completion "
            f"tokens; the billed reply reported {billed[0]}/{billed[1]}",
        )
    return passed(
        check,
        f"{exception_type_name(caught)} carries {billed[0]}/{billed[1]} "
        "prompt/completion tokens",
    )


def _count_problem(name: str, count: int) -> str:
    """The detail for a call that published other than one request event."""
    return (
        f"{name} published {count} ModelRequestEvent(s); exactly one per call "
        "is the contract (AbstractChatModel._emit_request)"
    )


# The schemas response_schema_handling drives: a plain closed object every
# dialect expresses, then a fixed probe set of shapes some dialects cannot
# express. Each holds one distinctive property name, the needle its carriage
# is looked for by in the recorded request.
_SCHEMA_SENTINEL: Dict[str, Any] = {
    "type": "object",
    "properties": {"fairlib_conformance_answer": {"type": "string"}},
    "required": ["fairlib_conformance_answer"],
    "additionalProperties": False,
}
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
            aliases = provider_option_aliases(model, provider_option_names(model))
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
        return failed(check, error)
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
            return failed(
                check,
                f"{label} is accepted as a construction option; a schema is one "
                "call's, refused by _checked_persisted_options",
            )
        if not exact_isinstance(caught, Exception):
            raise caught
        if not exact_isinstance(caught, ConfigurationError):
            return failed(
                check,
                f"the construction refusal of {label} surfaced as "
                f"{failure_words(caught)}; the contract is ConfigurationError",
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
            return f"response_schema_refusal raised {failure_words(exc)}", None
        if not ok:
            return "response_schema_refusal returned neither None nor a str", None
        return "", reason

    if not declared:
        problem, reason = await _judged(dict(_SCHEMA_SENTINEL))
        if problem:
            return failed(check, problem)
        if reason is None:
            return failed(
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
            return failed(check, problem_text)
        return passed(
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
                return failed(check, problem)
            if what == "plain closed object" and reason is not None:
                return failed(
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
                    return failed(check, f"{label}: {problem_text}")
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
                return failed(
                    check,
                    f"{label} carrying the {what} schema, which the model's verdict "
                    f"accepts, raised {failure_words(exc)}",
                )
            if len(requests) != 1:
                return failed(check, _count_problem("ainvoke", len(requests)))
            if requests[0].response_schema_digest != response_schema_digest(schema):
                return failed(
                    check,
                    f"the request event of a call carrying the {what} schema under "
                    f"{label} does not state its digest; pass the schema to "
                    "_emit_request (response_schema=)",
                )
            if hook is not None:
                payload = await _off_loop(case, lambda: exact_str(repr(hook())))
                if needle not in payload:
                    return failed(
                        check,
                        f"the {what} schema carried under {label} does not reach "
                        "the request payload; a schema the model accepts is sent",
                    )
            verdicts.append(f"{what} carried")
    probes = ", ".join(verdicts[: len(_SCHEMA_PROBES) + 1])
    if hook is None and any(verdict.endswith("carried") for verdict in verdicts):
        # The request events state the digest, but the payload half of the
        # check cannot run, so the check does not pass on half its evidence.
        return not_observed(
            check,
            f"the request events state the digest under {len(spellings)} "
            f"spelling(s) ({probes}); no recorded_request hook to observe the "
            "payload",
        )
    return passed(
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
                    f"{entry} refused {what} with {failure_words(caught)}; the "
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
        return not_observed(check, "no recorded_request hook to observe the payload")
    sample = [Message.system(_ORDER_SYSTEM)] + [
        Message(role=role, content=(TextBlock(text),))  # type: ignore[arg-type]
        for role, text in _ORDER_TURNS
    ]
    requests: List[ModelRequestEvent] = []
    try:
        async with _private_bus(case, requests):
            await _acall(case, lambda: case.model.ainvoke(sample))
    except Exception as exc:
        return failed(check, f"ainvoke raised {failure_words(exc)}")
    payload = await _off_loop(case, lambda: exact_str(repr(hook())))
    positions = []
    for role, text in _ORDER_TURNS:
        count = payload.count(text)
        if count != 1:
            return failed(
                check,
                f"the {role} turn {text!r} reaches the payload {count} time(s); each "
                "turn is sent once, in place, never moved into the system instruction",
            )
        positions.append(payload.index(text))
    if positions != sorted(positions):
        return failed(check, "the non-system turns reach the payload out of order")
    if _ORDER_SYSTEM not in payload:
        return failed(check, "the leading system text does not reach the payload")
    expected_roles = ("system",) + tuple(role for role, _ in _ORDER_TURNS)
    if len(requests) == 1 and requests[0].roles != expected_roles:
        return failed(
            check,
            f"the request event reports roles {requests[0].roles!r}; the provider "
            f"receives {expected_roles!r}",
        )
    run = [
        Message.system(_ORDER_SYSTEM),
        Message.system(_SECOND_SYSTEM),
        Message.user(_ORDER_TURNS[0][1]),
    ]
    try:
        await _acall(case, lambda: case.model.ainvoke(run))
    except Exception as exc:
        return failed(
            check, f"a leading run of two system messages raised {failure_words(exc)}"
        )
    payload = await _off_loop(case, lambda: exact_str(repr(hook())))
    first, second = payload.find(_ORDER_SYSTEM), payload.find(_SECOND_SYSTEM)
    if first < 0 or second < 0 or second < first:
        return failed(
            check,
            "a leading run of two system messages does not reach the payload in order",
        )
    return passed(check, "every turn reaches the payload once, in order")


_PROBE_CALL_ID = "fcprobe01"
_PROBE_TOOL = "fairlib_conformance_probe"
_PROBE_RESULT = "fairlib-conformance-tool-result"


def _tool_call(arguments: Any) -> ToolCallBlock:
    return ToolCallBlock(_PROBE_CALL_ID, _PROBE_TOOL, arguments)


def _tool_samples() -> Tuple[List[Message], List[Tuple[List[Message], str]]]:
    """The paired carry sample and the three samples every model refuses."""
    head = [
        Message.system(_ORDER_SYSTEM),
        Message.user(_ORDER_TURNS[0][1]),
    ]
    paired = head + [
        Message(role="assistant", content=(_tool_call({"x": 1}),)),
        Message.tool_result(_PROBE_CALL_ID, _PROBE_RESULT),
        Message.user(_ORDER_TURNS[2][1]),
    ]
    refused = [
        (
            head
            + [
                Message.assistant(_ORDER_TURNS[1][1]),
                Message(role="tool", content=(TextBlock(_PROBE_RESULT),)),
            ],
            "an unkeyed tool message",
        ),
        (
            head
            + [
                Message(role="assistant", content=(_tool_call({"x": 1}),)),
                Message.tool_result("fcother01", _PROBE_RESULT),
            ],
            "a tool message that answers no call",
        ),
        (
            head + [Message(role="assistant", content=(_tool_call("{}"),))],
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
            return failed(
                check,
                "the model declares tool_results but refused a paired tool turn: "
                f"{failure_words(caught)}",
            )
        if hook is not None:
            payload = await _off_loop(case, lambda: exact_str(repr(hook())))
            call, result = payload.find(_PROBE_TOOL), payload.find(_PROBE_RESULT)
            if call < 0 or result < call:
                return failed(
                    check,
                    "the paired tool turn does not reach the payload after its call",
                )
        roles = tuple(message.role for message in paired)
        if len(requests) == 1 and requests[0].roles != roles:
            return failed(
                check,
                f"the request event reports roles {requests[0].roles!r} for a "
                f"paired tool turn; the provider receives {roles!r} in place",
            )
    else:
        if caught is None:
            return failed(
                check,
                "the model does not declare tool_results but accepted a paired "
                "tool turn; it is refused typed, never dropped or sent as text",
            )
        if not exact_isinstance(caught, ConfigurationError):
            return failed(
                check,
                f"the refusal of a paired tool turn surfaced as "
                f"{failure_words(caught)}; the contract is ConfigurationError",
            )
    for sample, what in refused:
        problem = await _refused_on_every_entry(
            case, sample, {}, ConfigurationError, what
        )
        if problem is not None:
            return failed(check, problem)
    verdict = "carries a paired tool turn" if declares else "refuses tool turns"
    return passed(check, f"{verdict}; malformed tool turns are refused on every entry")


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
        return not_applicable(check, "the model declares no streaming")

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
            if chunk.text != "" or not exact_isinstance(chunk.usage, Usage):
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
        return failed(check, f"streaming raised {failure_words(exc)}")
    for name, chunks in (("stream", sync_chunks), ("astream", async_chunks)):
        problem = await _off_loop(case, lambda n=name, c=chunks: _problem(n, c))
        if problem:
            return failed(check, problem)
    return passed(check, "the last chunk of each stream carries its Usage")


# The calls per entry concurrent_calls sends, without and with a gate. 64 is
# above the default executor's worker count (at most 32), so a hidden
# executor shows whatever the host.
_CONCURRENT_CALLS = 8
_GATED_CONCURRENT_CALLS = 64
# How long a gate holds a batch's calls before it expires.
_GATE_WAIT_SECONDS = 10.0
# The rates of the budget concurrent_calls puts in force; any positive rates do.
_CONCURRENT_RATES = CostRates(
    usd_per_prompt_token=0.001, usd_per_completion_token=0.002
)


def _concurrent_requests(
    case: ChatModelConformanceCase, count: int
) -> List[List[Message]]:
    """count distinct requests: the sample with one numbered user turn added."""
    return [
        case.messages + [Message.user(f"concurrent call {index}")]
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
    CostBudget the check puts in force must hold no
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
    except Exception as exc:
        return failed(check, f"reading the model raised {failure_words(exc)}")
    try:
        floor = await _off_loop(case, lambda: concurrency_floor(capabilities))
    except ConfigurationError as exc:
        return failed(check, exception_text(exc))
    except Exception as exc:
        return failed(
            check,
            f"reading guaranteed_concurrent_calls raised {failure_words(exc)}",
        )
    target = count if floor is None else min(count, floor)
    bus = AgentEventBus()
    heard: List[ModelInvocationEvent] = []
    lock = threading.Lock()

    def _hear(event: ModelInvocationEvent) -> None:
        with lock:
            heard.append(event)

    bus.subscribe(ModelInvocationEvent, _hear)
    budget = CostBudget(rates=_CONCURRENT_RATES)
    try:
        await _off_loop(case, lambda: case.model.bind_event_bus(bus))
    except Exception as exc:
        return failed(check, f"bind_event_bus raised {failure_words(exc)}")
    try:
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
                with cost_budget_scope(budget):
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
                    return failed(
                        check,
                        f"a concurrent {entry} call raised "
                        f"{failure_words(cast(Exception, outcome))}",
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
                return failed(
                    check,
                    f"a concurrent {entry} call {bounded(problems[0], _SNIPPET_CHARS)}",
                )
            with lock:
                events = list(heard)
            if len(events) != count:
                return failed(
                    check,
                    f"{count} concurrent {entry} calls emitted {len(events)} "
                    "ModelInvocationEvent(s); exactly one per call is the contract",
                )
            if await _off_loop(case, lambda: _event_digests(events)) != expected:
                return failed(
                    check,
                    f"the events of {count} concurrent {entry} calls do not carry "
                    "each request's digest once",
                )
            if gate is not None and not gate.opened:
                return failed(
                    check,
                    f"only {gate.peak} of {target} {entry} calls were in flight "
                    "together",
                )
        if budget.reserved_usd != 0.0:
            return failed(
                check, "the CostBudget in force holds a reservation after the calls"
            )
    except Exception as exc:
        return failed(check, f"the concurrent calls raised {failure_words(exc)}")
    finally:
        await _off_loop(case, lambda: case.model.unbind_event_bus(bus))
    if hook is None:
        return passed(
            check,
            f"{count} concurrent calls per entry, each with one event; floor not "
            "checked: no concurrency_gate",
        )
    declared = "None" if floor is None else str(floor)
    return passed(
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
    ("control_token_texts_complete", _check_control_token_texts_complete),
    ("ainvoke_returns_assistant_message", _check_ainvoke_reply),
    ("system_message_delivery", _check_system_delivery),
    ("message_order_delivery", _check_message_order_delivery),
    ("tool_result_handling", _check_tool_result_handling),
    ("stateless_calls", _check_stateless_calls),
    ("vision_image_handling", _check_vision_handling),
    ("usage_reporting", _check_usage_reporting),
    ("output_budget_accepted", _check_output_budget),
    ("declared_option_carried", _check_declared_option_carried),
    ("stop_carried", _check_stop_carried),
    ("response_schema_handling", _check_response_schema_handling),
    ("billed_refusal_carries_usage", _check_billed_refusal_carries_usage),
    ("sync_async_parity", _check_sync_async_parity),
    ("streaming_consistency", _check_streaming),
    ("streaming_usage", _check_streaming_usage),
    ("typed_failure", _check_typed_failure),
    ("ainvoke_cooperates_with_the_loop", _check_cooperates_with_loop),
    ("concurrent_calls", _check_concurrent_calls),
)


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
                failed(
                    name,
                    "the adapter let a cancellation escape that was not the suite's",
                )
            )
        except BaseException as exc:
            findings.append(failed(name, f"check raised {failure_words(exc)}"))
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
    return ConformanceReport("AbstractChatModel", subject, tuple(findings))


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
