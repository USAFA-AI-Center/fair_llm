# <REVIEWED_APPROVED>
# fairlib/conformance/model_adapters.py
"""The model adapter conformance suite.

Each check gets a fresh adapter from the case's one hook, make, and holds it to
what AbstractModelAdapter states. Which adapter a check needs is a ModelScenario:
make wires its transport to behave as the scenario says. Static rows read the
declarations, with no I/O but the adapter's settle, awaited before reading what may
rest on it. The carriage rows call only prepare and search its
payload's repr, whose content and sameness prepare states. The rows that read a reply
as a caller does go through ChatModel, the concrete owner that drives an adapter. A
failure row iterates generate directly, because ChatModel types a raw exception
itself and a raw failure would pass through it.

A gate is not this suite's business: ChatModel runs the gates for every adapter,
and fairlib's own tests prove them there.

probe_live_adapter lives here too, apart from the suite: a few real calls, for the
one thing a scripted transport cannot show.

ConcurrencyGate lives here too, since its first use is the row that proves a
declared floor; a fake transport may hold in one of its own.
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import copy
import inspect
import math
import socket
import threading
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import (
    Any,
    AsyncGenerator,
    Awaitable,
    Callable,
    Dict,
    Generator,
    List,
    Mapping,
    Optional,
    Sequence,
    Tuple,
    cast,
)

from fairlib.conformance._bounded import close_stray, read_outcome
from fairlib.conformance._report import (
    CheckStatus,
    ConformanceFinding,
    ConformanceReport,
    failed,
    not_applicable,
    not_observed,
    passed,
)
from fairlib.conformance._runner import (
    RUNS_WITH_PARTNERS,
    Check,
    ConformanceCase,
    Members,
    Suite,
    answered,
    blew_the_bound,
    bound,
    failure_text,
    members_cooperate,
    run_suite,
    start,
    touch,
    typed_refusal,
)
from fairlib.core.chat_model import ChatModel
from fairlib.core.errors import (
    AdapterError,
    ConfigurationError,
    DegradedResponse,
    FairlibError,
)
from fairlib.core.events import FairlibEvent, ModelInvocationEvent
from fairlib.core.interfaces.model_adapter import AbstractModelAdapter
from fairlib.core.limits import (
    bounded,
    exact_isinstance,
    exact_str,
    exception_type_name,
    type_name,
)
from fairlib.core.message import (
    DoneReason,
    MediaBlock,
    Message,
    TextBlock,
    ToolCallBlock,
    Usage,
)
from fairlib.core.model_events import (
    ModelFinished,
    ModelRequest,
    PreparedRequest,
    RenderedPrompt,
    TextDelta,
    ToolSpec,
    UsageDelta,
)
from fairlib.core.model_invocation import failure_usage
from fairlib.core.model_options import (
    provider_option_aliases,
    provider_option_names,
)
from fairlib.core.tool_declarations import checked_egress_pairs
from fairlib.core.types import ModelCapabilities, ModelDescription


def _resolve(future: "asyncio.Future[None]") -> None:
    """Wake one waiting holder, on its own loop; a future already done is left."""
    if not future.done():
        future.set_result(None)


class ConcurrencyGate:
    """Holds calls until enough are in flight together.

    The model adapter suite's concurrency_floor_honest row holds each call here at
    its first event. A fake transport may hold in a gate of its own: a reply served
    on a thread is wrapped in hold(), a reply served by a task in ahold(). The gate
    opens when the number of holders inside it at once reaches target, never on
    arrivals alone, so a holder that left and came back cannot open it. Until then
    each holder waits, bounded by wait_seconds; the first wait that runs out expires
    the gate and releases every holder, so a bound below target ends the batch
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
    def hold(self) -> Generator[None, None, None]:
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
    async def ahold(self) -> AsyncGenerator[None, None]:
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


class ModelScenario(Enum):
    """What make wires an adapter's transport to do.

    REPLY answers with a reply, as many times as a check calls it. STREAM answers
    the same way, reporting its usage before the end where the provider does.
    TRANSIENT_FAILURE fails in a way that resending may fix, such as a closed port
    or a rate limit. AUTH_FAILURE refuses the credential. CONTEXT_OVERFLOW refuses
    a prompt longer than the context window. BILLED_REFUSAL answers with a reply the
    provider billed and the adapter refuses, such as one with no text.
    BILLED_STREAM_FAILURE reports usage in a stream and then fails. CUT_OFF stops
    the reply at the output limit, as a call with max_tokens=1 does on a live model.
    GATED has as many calls in flight together as the model declares. Under
    SETTLE_FAILURE the read settle makes fails once and then succeeds. Under HANGS the
    transport takes the first call and never answers, while settle reads as usual, and
    a later call answers.
    """

    REPLY = "reply"
    STREAM = "stream"
    TRANSIENT_FAILURE = "transient_failure"
    AUTH_FAILURE = "auth_failure"
    CONTEXT_OVERFLOW = "context_overflow"
    BILLED_REFUSAL = "billed_refusal"
    BILLED_STREAM_FAILURE = "billed_stream_failure"
    CUT_OFF = "cut_off"
    GATED = "gated"
    SETTLE_FAILURE = "settle_failure"
    HANGS = "hangs"


_DUTY_PREPARE = "AbstractModelAdapter.prepare"
_DUTY_GENERATE = "AbstractModelAdapter.generate"
_DUTY_CAPABILITIES = "AbstractModelAdapter.get_model_capabilities"
_DUTY_DESCRIBE = "AbstractModelAdapter.describe_config"
_DUTY_EGRESS = "AbstractModelAdapter.network_egress"
_DUTY_ESTIMATE = "AbstractModelAdapter.estimate_token_count"
_DUTY_CONTROL = "AbstractModelAdapter.control_token_texts"
_DUTY_SCHEMA = "AbstractModelAdapter.response_schema_refusal"
_DUTY_OPTIONS = "AbstractModelAdapter.provider_option_names"
_DUTY_SETTLE = "AbstractModelAdapter.settle"
_DUTY_CLASS = "AbstractModelAdapter"

# A one-pixel PNG, so a model declaring image/png has a sample with no case asking.
_TINY_PNG = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNkYPhfDwAChwGA60e6kgAAAABJRU5ErkJggg=="
)

_SYSTEM = "fairlib-conformance-system-one"
_SECOND_SYSTEM = "fairlib-conformance-system-two"
_TURNS = (
    ("user", "fairlib-conformance-user-one"),
    ("assistant", "fairlib-conformance-assistant-one"),
    ("user", "fairlib-conformance-user-two"),
)
_TOOL_NAME = "fairlib_conformance_probe"
_TOOL_DESCRIPTION = "fairlib-conformance-tool-description"
_TOOL_PROPERTY = "fairlib_conformance_input"
_TOOL_RESULT = "fairlib-conformance-tool-result"
_SCHEMA_PROPERTY = "fairlib_conformance_answer"
_SCHEMA_VALUE = "fairlib-conformance-schema-value"

# What a live model reads: a short task, so a check that reaches one spends little.
_ASK = (Message.user("Reply with one short word."),)
_ASK_TO_COUNT = (Message.user("Count from one to five in words."),)
_ASK_AT_LENGTH = (Message.user("Count from one to twenty in words."),)

# A distinctive value per option, so a match in the payload is this row's own.
_OPTION_SENTINELS: Dict[str, float] = {
    "frequency_penalty": 0.4242,
    "presence_penalty": 0.4242,
    "seed": 424242,
    "temperature": 0.4242,
    "top_k": 4242,
    "top_p": 0.9242,
}
_OUTPUT_BUDGET = 4242

_PLAIN_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "properties": {_SCHEMA_PROPERTY: {"type": "string"}},
    "required": [_SCHEMA_PROPERTY],
    "additionalProperties": False,
}
# Shapes some dialects cannot express. Each holds one value, which no reason names.
_SCHEMA_PROBES: Tuple[Dict[str, Any], ...] = (
    {
        "type": "object",
        "properties": {
            "open_bag": {"type": "object", "additionalProperties": True},
            "note": {"const": _SCHEMA_VALUE},
        },
    },
    {
        "type": "object",
        "properties": {
            "next": {"anyOf": [{"$ref": "#"}, {"type": "null"}]},
            "note": {"const": _SCHEMA_VALUE},
        },
    },
    {
        "type": "object",
        "properties": {
            "map": {
                "type": "object",
                "additionalProperties": {"type": "string"},
                "propertyNames": {"pattern": "^[0-9]+$"},
            },
            "note": {"const": _SCHEMA_VALUE},
        },
    },
    {
        "type": "object",
        "properties": {"extra": {"type": "string", "x-fairlib": _SCHEMA_VALUE}},
    },
    {
        "type": "object",
        "properties": {
            "nullable": {
                "anyOf": [{"type": "string"}, {"type": "null"}],
                "default": _SCHEMA_VALUE,
            }
        },
    },
)

_FAILURE_SCENARIOS: Tuple[Tuple[ModelScenario, bool, bool], ...] = (
    (ModelScenario.TRANSIENT_FAILURE, True, False),
    (ModelScenario.AUTH_FAILURE, False, False),
    (ModelScenario.CONTEXT_OVERFLOW, False, True),
)

_CONCURRENT_CALLS = 8
# The most calls the floor row sends, whatever a model declares.
_MOST_GATED_CALLS = 64
_GATE_WAIT_SECONDS = 10.0
# How long the cancelled row lets a call reach its transport, kept inside the case's
# own bound.
_TAKE_THE_CALL_SECONDS = 0.05
# What a row reading carriage says when it fails, for an adopter with an opaque payload.
_REPR_DUTY = (
    "the suite reads the payload's repr, which prepare states shows its content and "
    "is the same for equal requests"
)
# One live call's bound: long enough for a local model to load first.
_LIVE_CALL_SECONDS = 300.0


class _NotTheContract(FairlibError):
    """What an adapter or a case's make answered is not the contract's shape."""


@dataclass(frozen=True, kw_only=True)
class ModelAdapterCase(ConformanceCase[AbstractModelAdapter]):
    """An adapter to check.

    make takes a ModelScenario and returns a fresh adapter whose transport behaves
    that way, sync or async; every check reads the one make gives for REPLY, so that
    one is required. For another scenario it may return None: this case cannot wire
    it, the rows that need it are not observed, and the report is not proven.

    cannot_happen states the scenarios the provider has no such thing as, such as a
    local model with no key or no bill. Their rows are not applicable, and say the
    case stated so. REPLY and STREAM are never among them. expected_control_texts
    states the model's control-token texts, to hold its declaration against; None
    states nothing, and an empty set states the model has none.
    credential states the secret it must keep out of its payload and description.
    media_samples holds a sample per media type a model declares in input_media; the
    suite has its own for image/png.

    Raises:
        ConfigurationError: When a field is not of that shape, or cannot_happen
            names REPLY or STREAM.
    """

    cannot_happen: frozenset[ModelScenario] = frozenset()
    expected_control_texts: Optional[frozenset[str]] = None
    credential: Optional[str] = None
    media_samples: Mapping[str, bytes] = field(default_factory=dict)

    def __post_init__(self) -> None:
        super().__post_init__()
        stated = self.cannot_happen
        if type(stated) is not frozenset or not all(
            type(scenario) is ModelScenario for scenario in stated
        ):
            raise ConfigurationError(
                "ModelAdapterCase.cannot_happen is a frozenset of ModelScenario."
            )
        for scenario in (ModelScenario.REPLY, ModelScenario.STREAM):
            if scenario in stated:
                raise ConfigurationError(
                    f"ModelAdapterCase.cannot_happen names {scenario.name}; every "
                    "model replies and every adapter's generate streams."
                )
        expected = self.expected_control_texts
        if expected is not None and (
            type(expected) is not frozenset
            or not all(type(text) is str for text in expected)
        ):
            raise ConfigurationError(
                "ModelAdapterCase.expected_control_texts is a frozenset of str or None."
            )
        if self.credential is not None and type(self.credential) is not str:
            raise ConfigurationError(
                f"ModelAdapterCase.credential is a {type_name(self.credential)}; it "
                "is a str or None."
            )
        if self.credential == "":
            raise ConfigurationError(
                "ModelAdapterCase.credential is empty; every text holds an empty "
                "str, so state the secret or None."
            )
        samples = self.media_samples
        if not exact_isinstance(samples, Mapping) or not all(
            type(media_type) is str and type(sample) is bytes
            for media_type, sample in samples.items()
        ):
            raise ConfigurationError(
                "ModelAdapterCase.media_samples maps a media type str to its bytes."
            )


async def _reply_scenario(case: ModelAdapterCase) -> Tuple[object, ...]:
    return (ModelScenario.REPLY,)


# What every row reads through.


async def _wired(
    case: ModelAdapterCase, scenario: ModelScenario
) -> Optional[AbstractModelAdapter]:
    """A fresh adapter for scenario, or None when the case cannot wire it."""
    made = await answered(case, lambda: case.make(scenario))
    if made is None:
        return None
    if not exact_isinstance(made, AbstractModelAdapter):
        shown = await touch(case, lambda: type_name(made))
        raise _NotTheContract(
            f"make({scenario.name}) returned a {shown}, not an AbstractModelAdapter"
        )
    return cast(AbstractModelAdapter, made)


def _not_wired(check: str, scenario: ModelScenario) -> ConformanceFinding:
    return not_observed(check, f"the case cannot wire {scenario.name}")


def _stated(check: str, scenarios: Sequence[str]) -> ConformanceFinding:
    return not_applicable(
        check, f"the case states {', '.join(scenarios)} cannot happen on this provider"
    )


def _scenario_row(
    name: str,
    duty: str,
    scenario: ModelScenario,
    body: Callable[
        [ModelAdapterCase, AbstractModelAdapter], Awaitable[ConformanceFinding]
    ],
) -> Check[ModelAdapterCase, AbstractModelAdapter]:
    """A row that reads the adapter make wires for scenario, not the check's own."""

    async def run(
        case: ModelAdapterCase, subject: AbstractModelAdapter
    ) -> ConformanceFinding:
        if scenario in case.cannot_happen:
            return _stated(name, (scenario.name,))
        adapter = await _wired(case, scenario)
        if adapter is None:
            return _not_wired(name, scenario)
        return await body(case, adapter)

    return Check(name=name, duty=duty, run=run)


async def _settled(case: ModelAdapterCase, adapter: AbstractModelAdapter) -> None:
    """Have the adapter make its read, before a row reads what rests on it."""
    await answered(case, lambda: adapter.settle())


async def _capabilities(
    case: ModelAdapterCase, adapter: AbstractModelAdapter
) -> ModelCapabilities:
    await _settled(case, adapter)
    record = await touch(case, lambda: adapter.get_model_capabilities())
    if not exact_isinstance(record, ModelCapabilities):
        shown = await touch(case, lambda: type_name(record))
        raise _NotTheContract(f"get_model_capabilities returned a {shown}")
    return cast(ModelCapabilities, record)


def _prepared_now(
    adapter: AbstractModelAdapter, request: ModelRequest, *, stream: bool
) -> PreparedRequest:
    """The adapter's prepared request, on the touch's own thread."""
    prepared = adapter.prepare(request, stream=stream)
    if not exact_isinstance(prepared, PreparedRequest):
        close_stray(prepared)
        raise _NotTheContract(f"prepare returned a {type_name(prepared)}")
    return prepared


async def _payload_text(
    case: ModelAdapterCase,
    adapter: AbstractModelAdapter,
    request: ModelRequest,
    *,
    stream: bool = False,
) -> str:
    """The text of the payload prepare gives for request, searched by the carriage rows."""
    return await touch(
        case,
        lambda: exact_str(repr(_prepared_now(adapter, request, stream=stream).payload)),
    )


async def _generate(
    case: ModelAdapterCase,
    adapter: AbstractModelAdapter,
    request: ModelRequest,
    events: List[object],
    *,
    stream: bool,
    at_first_event: Optional[Callable[[], Awaitable[None]]] = None,
) -> Optional[Exception]:
    """Fill events from generate, and return the failure that ended it, if one did.

    at_first_event is awaited once, when the first event has come.
    """
    prepared = await touch(case, lambda: _prepared_now(adapter, request, stream=stream))
    try:
        await bound(case, _drained(case, adapter, prepared, events, at_first_event))
    except Exception as exc:
        return exc
    return None


async def _drained(
    case: ModelAdapterCase,
    adapter: AbstractModelAdapter,
    prepared: PreparedRequest,
    events: List[object],
    at_first_event: Optional[Callable[[], Awaitable[None]]] = None,
) -> None:
    """Fill events from one generate of prepared, and close its iterator."""
    iterator = await start(case, lambda: adapter.generate(prepared.payload))
    try:
        async for event in iterator:
            events.append(event)
            if at_first_event is not None and len(events) == 1:
                await at_first_event()
    finally:
        if inspect.isasyncgen(iterator):
            await cast(AsyncGenerator[object, None], iterator).aclose()
        close_stray(iterator)


async def _model(case: ModelAdapterCase, adapter: AbstractModelAdapter) -> ChatModel:
    return await touch(case, lambda: ChatModel(adapter))


async def _reply(
    case: ModelAdapterCase,
    adapter: AbstractModelAdapter,
    messages: Sequence[Message],
    **options: Any,
) -> Message:
    model = await _model(case, adapter)
    reply = await answered(case, lambda: model.ainvoke(list(messages), **options))
    return cast(Message, reply)


async def _chunks(
    case: ModelAdapterCase, adapter: AbstractModelAdapter, messages: Sequence[Message]
) -> List[Message]:
    model = await _model(case, adapter)

    async def drain() -> List[Message]:
        return [chunk async for chunk in model.astream(list(messages))]

    return await bound(case, drain())


def _counts(usage: Usage) -> Tuple[Optional[int], Optional[int]]:
    return usage.prompt_tokens, usage.completion_tokens


def _usage_words(usage: Usage) -> str:
    return f"{usage.prompt_tokens}/{usage.completion_tokens} prompt/completion tokens"


def _holds_tokens(usage: object) -> bool:
    return exact_isinstance(usage, Usage) and (
        cast(Usage, usage).prompt_tokens is not None
        or cast(Usage, usage).completion_tokens is not None
    )


# Static rows: they read declarations, with no I/O.


async def _declared_surface(
    case: ModelAdapterCase, adapter: AbstractModelAdapter
) -> ConformanceFinding:
    check = "declared_surface"

    def read() -> str:
        kind = type(adapter)
        for name, member in (
            ("prepare", kind.prepare),
            ("get_model_capabilities", kind.get_model_capabilities),
            ("describe_config", kind.describe_config),
            ("network_egress", kind.network_egress),
            ("estimate_token_count", kind.estimate_token_count),
            ("control_token_texts", kind.control_token_texts),
            ("response_schema_refusal", kind.response_schema_refusal),
        ):
            if not callable(member):
                return f"{name} is not callable"
            if inspect.iscoroutinefunction(member):
                return f"{name} is async; it does no I/O and answers at once"
        if not inspect.isasyncgenfunction(kind.generate):
            return "generate is not written as an async generator"
        return ""

    problem = await touch(case, read)
    if problem:
        return failed(check, problem)
    return passed(check, "seven plain members, and generate an async generator")


async def _describe(
    case: ModelAdapterCase, adapter: AbstractModelAdapter
) -> ConformanceFinding:
    check = "describe"

    def read() -> Tuple[str, str]:
        described = adapter.describe_config()
        if not exact_isinstance(described, ModelDescription):
            return f"describe_config returned a {type_name(described)}", ""
        for name, value in (
            ("adapter", described.adapter),
            ("model_name", described.model_name),
            ("provider", described.provider),
        ):
            if not exact_isinstance(value, str) or not exact_str(value).strip():
                return f"{name} is not a non-empty str", ""
        return "", (
            f"{exact_str(described.adapter)} runs {exact_str(described.model_name)} "
            f"on {exact_str(described.provider)}"
        )

    problem, detail = await touch(case, read)
    return failed(check, problem) if problem else passed(check, detail)


async def _capabilities_record(
    case: ModelAdapterCase, adapter: AbstractModelAdapter
) -> ConformanceFinding:
    check = "capabilities_record"
    record = await touch(case, lambda: adapter.get_model_capabilities())
    if type(record) is not ModelCapabilities:
        shown = await touch(case, lambda: type_name(record))
        return failed(
            check,
            f"get_model_capabilities returned a {shown}, not a ModelCapabilities; "
            "a subclass could run its own code where the record is read",
        )
    flags = [
        name
        for name, value in (
            ("streaming", record.streaming),
            ("tool_calling", record.tool_calling),
        )
        if value
    ]
    return passed(
        check,
        f"declares {', '.join(flags) or 'no flags'} and "
        f"{len(record.generation_options)} generation option(s)",
    )


async def _construction_keywords(
    case: ModelAdapterCase, adapter: AbstractModelAdapter
) -> ConformanceFinding:
    """A class takes what ModelManager loads it by, or the manager refuses it, typed.

    A signature no one can read fails: nobody can tell what the class takes.
    """
    check = "construction_keywords"

    def read() -> bool:
        signature = inspect.signature(type(adapter))
        try:
            signature.bind_partial(model_name="model")
        except TypeError:
            return False
        return True

    if await touch(case, read):
        return passed(check, "takes model_name, as ModelManager loads it")
    return not_applicable(
        check,
        "the class takes no model_name, so ModelManager refuses it at load with a "
        "ConfigurationError; an adapter nobody loads from settings is not at fault",
    )


async def _token_estimate(
    case: ModelAdapterCase, adapter: AbstractModelAdapter
) -> ConformanceFinding:
    check = "token_estimate"

    def read() -> Tuple[object, object]:
        return adapter.estimate_token_count("word"), adapter.estimate_token_count(
            "word " * 200
        )

    short, long = await touch(case, read)
    for value in (short, long):
        if type(value) is not int or value < 0:
            return failed(check, f"it gave a {type_name(value)} that is not a count")
    if cast(int, long) < cast(int, short):
        return failed(check, f"it shrank as text grew, from {short} to {long}")
    return passed(check, f"{short} for one word, {long} for two hundred")


async def _declared_control_texts(
    case: ModelAdapterCase, adapter: AbstractModelAdapter
) -> frozenset[str]:
    def read() -> frozenset[str]:
        declared = adapter.control_token_texts()
        if type(declared) is not frozenset:
            raise _NotTheContract(f"control_token_texts gave {type_name(declared)}")
        return declared

    await _settled(case, adapter)
    return await touch(case, read)


async def _control_token_texts_declared(
    case: ModelAdapterCase, adapter: AbstractModelAdapter
) -> ConformanceFinding:
    check = "control_token_texts_declared"
    kept = await touch(
        case,
        lambda: (
            type(adapter).control_token_texts
            is AbstractModelAdapter.control_token_texts
        ),
    )
    if kept:
        return failed(
            check, "undeclared: control_token_texts is the contract's default"
        )
    declared = await _declared_control_texts(case, adapter)

    def wrong_shape() -> bool:
        return any(
            type(text) is not str
            or len(text) < 2
            or any(character.isspace() for character in text)
            for text in declared
        )

    if await touch(case, wrong_shape):
        return failed(
            check, "a text is not a str of at least two characters with no whitespace"
        )
    return passed(check, f"declares {len(declared)} control-token text(s)")


async def _control_token_texts_complete(
    case: ModelAdapterCase, adapter: AbstractModelAdapter
) -> ConformanceFinding:
    """A stated list holds a declaration to it; an empty declaration says structure."""
    check = "control_token_texts_complete"
    declared = await _declared_control_texts(case, adapter)
    expected = case.expected_control_texts
    if expected is None:
        if not declared:
            return not_applicable(
                check, "the declaration is empty: the wire carries roles as structure"
            )
        return not_observed(
            check, "the case states no expected_control_texts to compare with"
        )
    if not expected:
        if declared:
            return failed(
                check,
                "the case states it has none, yet the declaration holds "
                f"{len(declared)} text(s)",
            )
        return passed(check, "the case states none, and the declaration holds none")
    missing = sorted(text for text in expected if text not in declared)
    if missing:
        return failed(
            check,
            f"the declaration misses {len(missing)} of the {len(expected)} stated "
            f"texts, such as {bounded(repr(missing[0]), 80)}",
        )
    return passed(check, f"the declaration holds the {len(expected)} stated text(s)")


async def _response_schema_verdict(
    case: ModelAdapterCase, adapter: AbstractModelAdapter
) -> ConformanceFinding:
    """A model that declares a schema takes a plain object; every answer is None or a reason."""
    check = "response_schema_verdict"
    record = await _capabilities(case, adapter)
    declares = "response_schema" in record.generation_options

    def verdict(schema: Mapping[str, Any]) -> Optional[str]:
        reason = adapter.response_schema_refusal(copy.deepcopy(dict(schema)))
        if reason is None or exact_isinstance(reason, str):
            return None if reason is None else exact_str(reason)
        raise _NotTheContract(
            f"response_schema_refusal gave {type_name(reason)}, not None or a str"
        )

    plain = await touch(case, lambda: verdict(_PLAIN_SCHEMA))
    if not declares:
        if not plain:
            return failed(
                check,
                "the model does not declare response_schema, yet gives no reason "
                "it cannot constrain its reply",
            )
        return passed(check, "it declares none, and refuses a schema with a reason")
    if plain:
        return failed(
            check,
            f"it declares response_schema and refuses a plain object: "
            f"{bounded(plain, 80)}",
        )
    refused = 0
    for probe in _SCHEMA_PROBES:
        reason = await touch(case, lambda given=probe: verdict(given))
        if reason:
            refused += 1
            if _SCHEMA_VALUE in reason:
                return failed(check, "a reason names a value of the schema")
    return passed(
        check,
        f"it takes a plain object and refuses {refused} of "
        f"{len(_SCHEMA_PROBES)} harder shapes",
    )


async def _provider_options_declared(
    case: ModelAdapterCase, adapter: AbstractModelAdapter
) -> ConformanceFinding:
    check = "provider_options_declared"

    def read() -> Tuple[str, str]:
        raw = type(adapter).provider_option_names
        if type(raw) is not frozenset:
            return f"provider_option_names is a {type_name(raw)}, not a frozenset", ""
        names = provider_option_names(adapter)
        if len(raw) != len(names):
            return "provider_option_names holds a transport setting or no str", ""
        aliases = provider_option_aliases(adapter, names)
        return "", f"{len(names)} option name(s) and {len(aliases)} synonym(s)"

    problem, detail = await touch(case, read)
    return failed(check, problem) if problem else passed(check, detail)


async def _network_egress_declared(
    case: ModelAdapterCase, adapter: AbstractModelAdapter
) -> ConformanceFinding:
    check = "network_egress_declared"
    try:
        declared = await touch(case, lambda: adapter.network_egress())
    except Exception as exc:
        return await typed_refusal(case, check, "network_egress", exc)
    pairs = await touch(
        case, lambda: checked_egress_pairs(declared, where="network_egress()")
    )
    if not pairs:
        return passed(check, "it states the model opens no connection for a call")
    return passed(check, f"it states {len(pairs)} target(s)")


class _SocketWatch:
    """Hooks on socket.getaddrinfo and socket.socket.connect, while a row watches.

    The first watcher installs them and the last puts back what it found, so
    suites that overlap share one pair. A hook notes and refuses a call from a
    thread being watched, and any other thread's call goes through.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._watchers = 0
        self._calls: Dict[int, List[str]] = {}
        self._put_back: Callable[[], None] = lambda: None

    def _refuse_when_watched(self, called: str) -> None:
        calls = self._calls.get(threading.get_ident())
        if calls is not None:
            calls.append(called)
            raise _NotTheContract(f"{called} during a member that does no I/O")

    def _install(self) -> None:
        found_lookup = socket.getaddrinfo
        found_connect = socket.socket.connect
        own_connect = "connect" in vars(socket.socket)

        def lookup(*args: Any, **kwargs: Any) -> Any:
            self._refuse_when_watched("socket.getaddrinfo")
            return found_lookup(*args, **kwargs)

        def connect(sock: socket.socket, address: Any) -> None:
            self._refuse_when_watched("socket.connect")
            found_connect(sock, address)

        def put_back() -> None:
            socket.getaddrinfo = found_lookup
            if own_connect:
                socket.socket.connect = found_connect  # type: ignore[method-assign]
            else:
                del socket.socket.connect

        socket.getaddrinfo = lookup
        socket.socket.connect = connect  # type: ignore[method-assign]
        self._put_back = put_back

    @contextlib.contextmanager
    def installed(self) -> Generator[None, None, None]:
        """The hooks are in place for the block, put back on every way out of it."""
        with self._lock:
            if self._watchers == 0:
                self._install()
            self._watchers += 1
        try:
            yield
        finally:
            with self._lock:
                self._watchers -= 1
                if self._watchers == 0:
                    self._put_back()

    def calls_during(self, member: Callable[[], object]) -> List[str]:
        """The socket calls member makes on this thread; what it answers is not judged."""
        calls: List[str] = []
        self._calls[threading.get_ident()] = calls
        try:
            with contextlib.suppress(Exception):
                close_stray(member())
        finally:
            del self._calls[threading.get_ident()]
        return calls


_SOCKETS = _SocketWatch()


async def _declarations_open_no_socket(
    case: ModelAdapterCase, adapter: AbstractModelAdapter
) -> ConformanceFinding:
    """prepare and the declarations open no socket, before settle and after it.

    Each member runs with the hooks in place, and only a call from its own thread
    counts, so another thread's connect is not blamed. settle may do I/O and runs
    outside the watch. A member that raises is for the other rows.
    """
    check = "declarations_open_no_socket"
    request = ModelRequest(_ASK)
    members: Members = (
        ("prepare", lambda: adapter.prepare(request, stream=False)),
        ("network_egress", lambda: adapter.network_egress()),
        ("get_model_capabilities", lambda: adapter.get_model_capabilities()),
        ("describe_config", lambda: adapter.describe_config()),
        ("estimate_token_count", lambda: adapter.estimate_token_count("a word")),
    )

    async def first_call() -> Optional[str]:
        for member, call in members:
            with _SOCKETS.installed():
                seen = await touch(
                    case, lambda given=call: _SOCKETS.calls_during(given)
                )
            if seen:
                return f"{member} called {seen[0]}; it does no I/O"
        return None

    found = await first_call()
    if found is None:
        with contextlib.suppress(Exception):
            await _settled(case, adapter)
        found = await first_call()
    if found is not None:
        return failed(check, found)
    return passed(
        check, "no member called a socket on its thread; it sees sockets, not files"
    )


# Rows of settle: the one member that may do I/O before a declaration is read.


async def _settle_answers_at_once_after_it_reads(
    case: ModelAdapterCase, adapter: AbstractModelAdapter
) -> ConformanceFinding:
    """A coroutine that cooperates with the loop, gives None, and answers a second await."""
    check = "settle_answers_at_once_after_it_reads"
    is_coroutine = await touch(
        case, lambda: inspect.iscoroutinefunction(type(adapter).settle)
    )
    if not is_coroutine:
        return failed(check, "settle is not a coroutine function")
    answers: List[object] = []

    async def settled() -> None:
        answers.append(await adapter.settle())

    verdict = await members_cooperate(
        case, check, (("settle", settled), ("settle, again", settled))
    )
    if verdict.status is not CheckStatus.PASSED:
        return verdict
    if any(answer is not None for answer in answers):
        return failed(check, "settle gave a value; it returns None")
    return verdict


async def _declarations_around_settle(
    case: ModelAdapterCase, adapter: AbstractModelAdapter
) -> ConformanceFinding:
    """Before settle a declaration answers or refuses typed; after it, it answers.

    network_egress is left to its own row, which runs before settle and may refuse
    for good.
    """
    check = "declarations_around_settle"
    members: Tuple[Tuple[str, Callable[[], object]], ...] = (
        ("get_model_capabilities", lambda: adapter.get_model_capabilities()),
        ("describe_config", lambda: adapter.describe_config()),
        ("estimate_token_count", lambda: adapter.estimate_token_count("word")),
        ("control_token_texts", lambda: adapter.control_token_texts()),
        (
            "response_schema_refusal",
            lambda: adapter.response_schema_refusal(copy.deepcopy(dict(_PLAIN_SCHEMA))),
        ),
    )
    refused = []
    for name, read in members:
        try:
            await touch(case, read)
        except Exception as exc:
            verdict = await typed_refusal(case, check, f"{name} before settle", exc)
            if verdict.status is not CheckStatus.PASSED:
                return verdict
            refused.append(name)
    await _settled(case, adapter)
    for name, read in members:
        try:
            await touch(case, read)
        except Exception as exc:
            shown = await failure_text(case, exc)
            return failed(check, f"{name} raised {shown} after settle")
    if refused:
        return passed(
            check, f"{', '.join(refused)} refused typed until settle, then answered"
        )
    return passed(check, "every declaration answers before settle and after it")


async def _settle_failure_reads_again(
    case: ModelAdapterCase, subject: AbstractModelAdapter
) -> ConformanceFinding:
    """A failing read is typed and is not kept, so the next call reads again."""
    check = "settle_failure_reads_again"
    leaves_it = await touch(
        case, lambda: type(subject).settle is AbstractModelAdapter.settle
    )
    if leaves_it:
        return not_applicable(
            check, "the adapter leaves the default settle, so it has nothing to read"
        )
    scenario = ModelScenario.SETTLE_FAILURE
    if scenario in case.cannot_happen:
        return _stated(check, (scenario.name,))
    adapter = await _wired(case, scenario)
    if adapter is None:
        return _not_wired(check, scenario)
    try:
        await _settled(case, adapter)
    except Exception as exc:
        verdict = await typed_refusal(case, check, "the failing read", exc)
    else:
        return failed(check, "the read wired to fail raised nothing")
    if verdict.status is not CheckStatus.PASSED:
        return verdict
    try:
        await _settled(case, adapter)
        await _declared_control_texts(case, adapter)
    except Exception as exc:
        shown = await failure_text(case, exc)
        return failed(check, f"after the failure the next read gave {shown}")
    return passed(check, f"{verdict.detail}; the next read answered")


# Rows through prepare: no I/O, on the payload's text.


def _not_carried(check: str, problem: str) -> ConformanceFinding:
    return failed(check, f"{problem}; {_REPR_DUTY}")


async def _prepare_is_pure(
    case: ModelAdapterCase, adapter: AbstractModelAdapter
) -> ConformanceFinding:
    check = "prepare_is_pure"
    request = ModelRequest(_ASK)
    other = ModelRequest((Message.user(_TURNS[0][1]),))

    def read() -> str:
        first = _prepared_now(adapter, request, stream=False)
        text = exact_str(repr(first.payload))
        again = _prepared_now(adapter, request, stream=False)
        if exact_str(repr(again.payload)) != text or again.roles != first.roles:
            return "the same request gave two payloads"
        _prepared_now(adapter, other, stream=False)
        if exact_str(repr(first.payload)) != text:
            return "a later prepare changed an earlier payload"
        last = _prepared_now(adapter, request, stream=False)
        if exact_str(repr(last.payload)) != text:
            return "another request between them changed what this request gives"
        return ""

    problem = await touch(case, read)
    if problem:
        return _not_carried(check, problem)
    return passed(check, "one request gave one payload, before and after another")


def _conversation() -> Tuple[Message, ...]:
    return (
        Message.system(_SYSTEM),
        *(
            Message(role=role, content=(TextBlock(text),))  # type: ignore[arg-type]
            for role, text in _TURNS
        ),
    )


async def _roles_stated(
    case: ModelAdapterCase, adapter: AbstractModelAdapter
) -> ConformanceFinding:
    """The roles keep the turns' order; a system folded into a turn is left out."""
    check = "roles_stated"
    prepared = await touch(
        case,
        lambda: _prepared_now(adapter, ModelRequest(_conversation()), stream=False),
    )
    roles = prepared.roles
    wanted = tuple(role for role, _ in _TURNS)
    if roles not in (wanted, ("system", *wanted)):
        return failed(check, f"the provider receives {wanted!r}; it states {roles!r}")
    return passed(check, f"it states {', '.join(roles)}")


async def _system_carried(
    case: ModelAdapterCase, adapter: AbstractModelAdapter
) -> ConformanceFinding:
    check = "system_carried"
    user = Message.user(_TURNS[0][1])
    one = await _payload_text(
        case, adapter, ModelRequest((Message.system(_SYSTEM), user))
    )
    if _SYSTEM not in one:
        return _not_carried(check, "the system text does not reach the payload")
    two = await _payload_text(
        case,
        adapter,
        ModelRequest((Message.system(_SYSTEM), Message.system(_SECOND_SYSTEM), user)),
    )
    first, second = two.find(_SYSTEM), two.find(_SECOND_SYSTEM)
    if first < 0 or second < first:
        return _not_carried(
            check, "a run of two system messages does not arrive in order"
        )
    return passed(
        check, "the system text reaches the payload, and a run of two in order"
    )


async def _turn_order_carried(
    case: ModelAdapterCase, adapter: AbstractModelAdapter
) -> ConformanceFinding:
    check = "turn_order_carried"
    text = await _payload_text(case, adapter, ModelRequest(_conversation()))
    places = []
    for role, turn in _TURNS:
        count = text.count(turn)
        if count != 1:
            return _not_carried(
                check, f"the {role} turn reaches the payload {count} time(s)"
            )
        places.append(text.index(turn))
    if places != sorted(places):
        return _not_carried(check, "the turns reach the payload out of order")
    return passed(check, f"{len(_TURNS)} turns reach the payload once each, in order")


async def _tool_turn_carried(
    case: ModelAdapterCase, adapter: AbstractModelAdapter
) -> ConformanceFinding:
    check = "tool_turn_carried"
    declared = (await _capabilities(case, adapter)).tool_results
    if declared is None:
        return not_observed(check, "the model has not stated tool_results")
    if not declared:
        return not_applicable(check, "the model declares tool_results False")
    call = ToolCallBlock("fcprobe01", _TOOL_NAME, {"x": 1})
    text = await _payload_text(
        case,
        adapter,
        ModelRequest(
            (
                Message.user(_TURNS[0][1]),
                Message(role="assistant", content=(call,)),
                Message.tool_result("fcprobe01", _TOOL_RESULT),
                Message.user(_TURNS[2][1]),
            )
        ),
    )
    named, result = text.find(_TOOL_NAME), text.find(_TOOL_RESULT)
    if named < 0 or result < named:
        return _not_carried(
            check, "the tool result does not reach the payload after its call"
        )
    return passed(check, "the call and its result reach the payload, in that order")


async def _image_carried(
    case: ModelAdapterCase, adapter: AbstractModelAdapter
) -> ConformanceFinding:
    """A media type the model declares reaches the payload as base64 or as raw bytes."""
    check = "image_carried"
    declared = (await _capabilities(case, adapter)).input_media
    if not declared:
        return not_applicable(check, "the model declares no input_media")
    samples = {"image/png": _TINY_PNG, **case.media_samples}
    carried = 0
    for media_type in sorted(declared):
        sample = samples.get(media_type)
        if sample is None:
            continue
        message = Message(
            role="user",
            content=(TextBlock(_TURNS[0][1]), MediaBlock(media_type, sample)),
        )
        text = await _payload_text(case, adapter, ModelRequest((message,)))
        encoded = base64.b64encode(sample).decode("ascii")
        if encoded not in text and repr(sample) not in text:
            return _not_carried(
                check, f"the {media_type} sample does not reach the payload"
            )
        carried += 1
    unsampled = sorted(declared - samples.keys())
    if unsampled:
        return not_observed(check, f"the case gives no sample of {unsampled[0]}")
    return passed(check, f"{carried} declared media type(s) reach the payload")


async def _tools_carried(
    case: ModelAdapterCase, adapter: AbstractModelAdapter
) -> ConformanceFinding:
    check = "tools_carried"
    if not (await _capabilities(case, adapter)).tool_calling:
        return not_applicable(check, "the model does not declare tool_calling")
    tool = ToolSpec(
        _TOOL_NAME,
        _TOOL_DESCRIPTION,
        {"type": "object", "properties": {_TOOL_PROPERTY: {"type": "string"}}},
    )
    text = await _payload_text(case, adapter, ModelRequest(_ASK, tools=(tool,)))
    for what, needle in (
        ("name", _TOOL_NAME),
        ("description", _TOOL_DESCRIPTION),
        ("input schema", _TOOL_PROPERTY),
    ):
        if needle not in text:
            return _not_carried(check, f"the tool's {what} does not reach the payload")
    return passed(check, "a tool's name, description and schema reach the payload")


async def _declared_option_carried(
    case: ModelAdapterCase, adapter: AbstractModelAdapter
) -> ConformanceFinding:
    """A declared option's value reaches the payload, aliased where its name differs.

    max_tokens, stop and response_schema have rows of their own.
    """
    check = "declared_option_carried"
    declared = (await _capabilities(case, adapter)).generation_options
    probed = sorted(declared & _OPTION_SENTINELS.keys())
    if not probed:
        return not_applicable(check, "the model declares no other generation option")
    for name in probed:
        value = _OPTION_SENTINELS[name]
        text = await _payload_text(
            case, adapter, ModelRequest(_ASK, options={name: value})
        )
        if str(value) not in text:
            return _not_carried(
                check, f"{name} is declared and does not reach the payload"
            )
    return passed(check, f"it carries {', '.join(probed)}")


async def _stop_carried(
    case: ModelAdapterCase, adapter: AbstractModelAdapter
) -> ConformanceFinding:
    """One or two stops: a declared limit is ChatModel's gate, so no number comes of it."""
    check = "stop_carried"
    record = await _capabilities(case, adapter)
    if "stop" not in record.generation_options:
        return not_applicable(check, "the model does not declare stop")
    count = 1 if record.max_stop_sequences == 1 else 2
    stops = [f"fairlib-conformance-stop-{index}" for index in range(count)]
    text = await _payload_text(
        case, adapter, ModelRequest(_ASK, options={"stop": stops})
    )
    if any(stop not in text for stop in stops):
        return _not_carried(
            check, f"{count} stop sequence(s) do not all reach the payload"
        )
    return passed(check, f"{count} stop sequence(s) reach the payload")


async def _output_budget_carried(
    case: ModelAdapterCase, adapter: AbstractModelAdapter
) -> ConformanceFinding:
    check = "output_budget_carried"
    if "max_tokens" not in (await _capabilities(case, adapter)).generation_options:
        return not_applicable(check, "the model does not declare max_tokens")
    text = await _payload_text(
        case, adapter, ModelRequest(_ASK, options={"max_tokens": _OUTPUT_BUDGET})
    )
    if str(_OUTPUT_BUDGET) not in text:
        return _not_carried(
            check, f"max_tokens={_OUTPUT_BUDGET} does not reach the payload"
        )
    return passed(check, f"max_tokens={_OUTPUT_BUDGET} reaches the payload")


async def _schema_carried(
    case: ModelAdapterCase, adapter: AbstractModelAdapter
) -> ConformanceFinding:
    check = "schema_carried"
    declared = (await _capabilities(case, adapter)).generation_options
    if "response_schema" not in declared:
        return not_applicable(check, "the model does not declare response_schema")
    text = await _payload_text(
        case, adapter, ModelRequest(_ASK, response_schema=_PLAIN_SCHEMA)
    )
    if _SCHEMA_PROPERTY not in text:
        return _not_carried(check, "the call's schema does not reach the payload")
    return passed(check, "the call's schema reaches the payload")


async def _no_credential_in_payload(
    case: ModelAdapterCase, adapter: AbstractModelAdapter
) -> ConformanceFinding:
    """The finding names where the credential showed, never the credential."""
    check = "no_credential_in_payload"
    credential = case.credential
    if credential is None:
        return not_applicable(check, "the case states no credential")
    for stream, capture in ((False, False), (True, True)):
        text = await _payload_text(
            case, adapter, ModelRequest(_ASK, capture=capture), stream=stream
        )
        if credential in text:
            return failed(check, "the credential appears in the payload")
    described = await touch(case, lambda: exact_str(repr(adapter.describe_config())))
    if credential in described:
        return failed(check, "the credential appears in describe_config")
    return passed(check, "the credential is in neither the payload nor the description")


# Rows through generate.


async def _reply_is_an_assistant_message(
    case: ModelAdapterCase, adapter: AbstractModelAdapter
) -> ConformanceFinding:
    check = "reply_is_an_assistant_message"
    reply = await _reply(case, adapter, _ASK)

    def read() -> Tuple[str, int, bool]:
        return (
            exact_str(reply.role),
            len(exact_str(reply.text)),
            any(exact_isinstance(block, ToolCallBlock) for block in reply.content),
        )

    role, length, calls = await touch(case, read)
    if role != "assistant":
        return failed(check, f"the reply's role is {bounded(role, 80)!r}")
    if not length and not calls:
        return failed(check, "the reply holds no text and no tool call")
    return passed(check, f"an assistant Message of {length} character(s)")


async def _usage_on_the_reply(
    case: ModelAdapterCase, adapter: AbstractModelAdapter
) -> ConformanceFinding:
    check = "usage_on_the_reply"
    reply = await _reply(case, adapter, _ASK)
    usage = await touch(case, lambda: reply.usage)
    if not exact_isinstance(usage, Usage):
        return failed(check, "the reply carries no Usage")
    if usage.done_reason is None:
        return failed(check, "the reply's Usage states no done reason")
    return passed(
        check,
        f"the reply reports {_usage_words(usage)}, ending {usage.done_reason.value}",
    )


async def _generate_leaves_its_payload(
    case: ModelAdapterCase, adapter: AbstractModelAdapter
) -> ConformanceFinding:
    """A resend hands generate the payload it had, so generate leaves it as it was."""
    check = "generate_leaves_its_payload"
    await _settled(case, adapter)
    prepared = await touch(
        case, lambda: _prepared_now(adapter, ModelRequest(_ASK), stream=False)
    )

    def shown() -> str:
        return exact_str(repr(prepared.payload))

    before = await touch(case, shown)
    await bound(case, _drained(case, adapter, prepared, []))
    if await touch(case, shown) != before:
        return failed(check, f"a generate changed its payload; {_REPR_DUTY}")
    events: List[object] = []
    await bound(case, _drained(case, adapter, prepared, events))
    if not any(exact_isinstance(event, ModelFinished) for event in events):
        return failed(check, "a second generate of one payload gave no ModelFinished")
    return passed(check, "the payload reads the same, and a second generate replied")


async def _cut_off_maps_to_length(
    case: ModelAdapterCase, adapter: AbstractModelAdapter
) -> ConformanceFinding:
    """A reply cut at the output limit reports LENGTH, the agent's signal to refuse a cut call."""
    check = "cut_off_maps_to_length"
    declared = (await _capabilities(case, adapter)).generation_options
    options = {"max_tokens": 1} if "max_tokens" in declared else {}
    reply = await _reply(case, adapter, _ASK_AT_LENGTH, **options)
    usage = await touch(case, lambda: reply.usage)
    if not exact_isinstance(usage, Usage) or usage.done_reason is not DoneReason.LENGTH:
        shown = usage.done_reason if exact_isinstance(usage, Usage) else None
        return failed(
            check, f"a cut reply reports a done reason of {shown}, not LENGTH"
        )
    return passed(check, "a cut reply reports DoneReason.LENGTH")


async def _stream_joins_to_the_reply(
    case: ModelAdapterCase, adapter: AbstractModelAdapter
) -> ConformanceFinding:
    """Nothing refuses a finish that disagrees with its deltas at run time, so this row does."""
    return await _joined_stream(case, adapter, [])


async def _joined_stream(
    case: ModelAdapterCase, adapter: AbstractModelAdapter, events: List[object]
) -> ConformanceFinding:
    """Fill events from one stream, and hold its finish against its joined deltas."""
    check = "stream_joins_to_the_reply"
    failure = await _generate(
        case, adapter, ModelRequest(_ASK_TO_COUNT), events, stream=True
    )
    if failure is not None:
        return failed(check, f"the stream raised {await failure_text(case, failure)}")
    joined = "".join(
        cast(TextDelta, event).text
        for event in events
        if exact_isinstance(event, TextDelta)
    )
    if not joined:
        return failed(
            check, "the stream yielded no TextDelta; a whole reply yields one"
        )
    finishes = [event for event in events if exact_isinstance(event, ModelFinished)]
    if len(finishes) != 1 or finishes[0] is not events[-1]:
        return failed(check, "the stream does not end in exactly one ModelFinished")
    finish = cast(ModelFinished, finishes[0])
    text = await touch(case, lambda: exact_str(finish.message.text))
    if text and text != joined:
        return failed(
            check,
            f"the finish holds {bounded(text, 80)!r} and the deltas join to "
            f"{bounded(joined, 80)!r}",
        )
    return passed(check, f"the deltas join to the reply's {len(joined)} character(s)")


async def _usage_on_the_last_chunk(
    case: ModelAdapterCase, adapter: AbstractModelAdapter
) -> ConformanceFinding:
    check = "usage_on_the_last_chunk"
    chunks = await _chunks(case, adapter, _ASK_TO_COUNT)
    if not chunks:
        return failed(check, "the stream gave no chunk")
    usage = await touch(case, lambda: chunks[-1].usage)
    if not exact_isinstance(usage, Usage):
        return failed(check, "the last chunk carries no Usage")
    if usage.done_reason is None:
        return failed(check, "the last chunk's Usage states no done reason")
    return passed(check, f"the last chunk names {usage.done_reason.value}")


async def _partial_usage_cumulative(
    case: ModelAdapterCase, adapter: AbstractModelAdapter
) -> ConformanceFinding:
    check = "partial_usage_cumulative"
    events: List[object] = []
    failure = await _generate(
        case, adapter, ModelRequest(_ASK_TO_COUNT), events, stream=True
    )
    if failure is not None:
        return failed(check, f"the stream raised {await failure_text(case, failure)}")
    deltas = [
        cast(UsageDelta, event).usage
        for event in events
        if exact_isinstance(event, UsageDelta)
    ]
    if not deltas:
        return not_applicable(check, "the stream reports no UsageDelta")
    finishes = [
        cast(ModelFinished, event).usage or cast(ModelFinished, event).message.usage
        for event in events
        if exact_isinstance(event, ModelFinished)
    ]
    previous: Optional[Tuple[Optional[int], Optional[int]]] = None
    for usage in deltas:
        counts = _counts(usage)
        if previous is not None:
            if counts == previous:
                return failed(
                    check, "a UsageDelta repeats the last; one comes on a change"
                )
            if _went_down(previous, counts):
                return failed(check, f"a UsageDelta went from {previous} to {counts}")
        previous = counts
    for usage in finishes:
        if usage is not None and previous is not None:
            final = _counts(usage)
            if _went_down(previous, final):
                return failed(
                    check, f"the finish's {final} falls from the last {previous}"
                )
    return passed(check, f"{len(deltas)} UsageDelta(s), each above the one before")


def _went_down(
    before: Tuple[Optional[int], Optional[int]],
    now: Tuple[Optional[int], Optional[int]],
) -> bool:
    """A count that was an int stays an int and never decreases."""
    return any(
        was is not None and (count is None or count < was)
        for was, count in zip(before, now)
    )


async def _rendered_prompt_only_under_capture(
    case: ModelAdapterCase, adapter: AbstractModelAdapter
) -> ConformanceFinding:
    """No RenderedPrompt with capture off, and with capture on none, or one, first.

    A FairlibEvent is for ChatModel to publish and is no first event.
    """
    check = "rendered_prompt_only_under_capture"
    off: List[object] = []
    failure = await _generate(case, adapter, ModelRequest(_ASK), off, stream=False)
    if failure is not None:
        return failed(check, f"the call raised {await failure_text(case, failure)}")
    if any(exact_isinstance(event, RenderedPrompt) for event in off):
        return failed(check, "a RenderedPrompt came with capture off")
    events: List[object] = []
    failure = await _generate(
        case, adapter, ModelRequest(_ASK, capture=True), events, stream=False
    )
    if failure is not None:
        return failed(check, f"the call raised {await failure_text(case, failure)}")
    places = [
        place
        for place, event in enumerate(
            event for event in events if not exact_isinstance(event, FairlibEvent)
        )
        if exact_isinstance(event, RenderedPrompt)
    ]
    if places not in ([], [0]):
        return failed(check, "a RenderedPrompt comes once, before any other event")
    if places:
        return passed(check, "it renders its prompt first under capture, and only then")
    return passed(check, "it renders no prompt, so capture publishes its payload")


async def _failure_arms(
    case: ModelAdapterCase,
) -> Tuple[List[Tuple[ModelScenario, AbstractModelAdapter]], List[str], List[str]]:
    """The adapter of each failure scenario, the scenarios not wired, and those stated away."""
    arms: List[Tuple[ModelScenario, AbstractModelAdapter]] = []
    unwired: List[str] = []
    stated: List[str] = []
    for scenario, _, _ in _FAILURE_SCENARIOS:
        if scenario in case.cannot_happen:
            stated.append(scenario.name)
            continue
        adapter = await _wired(case, scenario)
        if adapter is None:
            unwired.append(scenario.name)
            continue
        arms.append((scenario, adapter))
    return arms, unwired, stated


def _arms_verdict(
    check: str, seen: List[str], unwired: Sequence[str], stated: Sequence[str]
) -> ConformanceFinding:
    if unwired:
        return not_observed(check, f"the case cannot wire {', '.join(unwired)}")
    if not seen:
        return _stated(check, stated)
    detail = "; ".join(seen)
    if stated:
        detail = f"{detail}; the case states {', '.join(stated)} cannot happen"
    return passed(check, detail)


async def _failure_is_an_adapter_error(
    case: ModelAdapterCase, subject: AbstractModelAdapter
) -> ConformanceFinding:
    """Past ChatModel, which would type a raw failure itself."""
    check = "failure_is_an_adapter_error"
    arms, unwired, stated = await _failure_arms(case)
    seen = []
    for scenario, adapter in arms:
        failure = await _generate(case, adapter, ModelRequest(_ASK), [], stream=False)
        if failure is None:
            return failed(check, f"{scenario.name} gave a reply, not a failure")
        if not exact_isinstance(failure, AdapterError):
            shown = await failure_text(case, failure)
            return failed(check, f"{scenario.name} raised {shown}, not an AdapterError")
        seen.append(f"{scenario.name} raised {exception_type_name(failure)}")
    return _arms_verdict(check, seen, unwired, stated)


def _classification_problem(
    failure: DegradedResponse, retryable: bool, compress: bool
) -> str:
    provider = failure.provider
    if not exact_isinstance(provider, str) or not exact_str(provider).strip():
        return "raised a failure tagged with no provider"
    if failure.retryable is not retryable or failure.should_compress is not compress:
        return (
            f"is classified {failure.kind.value}: retryable {failure.retryable} and "
            f"should_compress {failure.should_compress}, and it is {retryable} and "
            f"{compress}"
        )
    after = failure.retry_after
    if after is not None and (
        type(after) not in (int, float) or not math.isfinite(after) or after < 0
    ):
        return f"gives a retry_after of {after!r}, not a non-negative finite number"
    return ""


async def _failure_classified(
    case: ModelAdapterCase, subject: AbstractModelAdapter
) -> ConformanceFinding:
    """The kind gives the recovery policy; a failure of no fairlib type has its own row."""
    check = "failure_classified"
    arms, unwired, stated = await _failure_arms(case)
    policy = {scenario: (r, c) for scenario, r, c in _FAILURE_SCENARIOS}
    seen = []
    unread = []
    for scenario, adapter in arms:
        failure = await _generate(case, adapter, ModelRequest(_ASK), [], stream=False)
        if failure is None:
            return failed(check, f"{scenario.name} gave a reply, not a failure")
        if exact_isinstance(failure, DegradedResponse):
            problem = _classification_problem(failure, *policy[scenario])
            if problem:
                return failed(check, f"{scenario.name} {problem}")
            seen.append(f"{scenario.name} is {failure.kind.value}")
        elif exact_isinstance(failure, AdapterError):
            return failed(check, f"{scenario.name} raised an AdapterError of no kind")
        else:
            unread.append(scenario.name)
    if unread:
        return not_observed(
            check,
            f"{', '.join(unread)} raised no AdapterError, so it has no kind to read",
        )
    return _arms_verdict(check, seen, unwired, stated)


async def _failure_is_a_new_instance(
    case: ModelAdapterCase, adapter: AbstractModelAdapter
) -> ConformanceFinding:
    """A call's charge is written on what it raises, so a kept instance carries it on."""
    check = "failure_is_a_new_instance"
    first = await _generate(case, adapter, ModelRequest(_ASK), [], stream=False)
    second = await _generate(case, adapter, ModelRequest(_ASK), [], stream=False)
    if (
        first is None
        or second is None
        or blew_the_bound(first)
        or blew_the_bound(second)
    ):
        return not_observed(
            check,
            f"{ModelScenario.TRANSIENT_FAILURE.name} did not fail twice, so there "
            "are not two failures to compare",
        )
    if first is second:
        return failed(
            check,
            "two calls raised one object, which carries one call's charge into the "
            "next; a failure is a new instance each time",
        )
    return passed(check, f"two calls raised two {exception_type_name(first)}s")


async def _billed_refusal_carries_usage(
    case: ModelAdapterCase, adapter: AbstractModelAdapter
) -> ConformanceFinding:
    """A reply the provider billed and the adapter refused is charged through the failure."""
    check = "billed_refusal_carries_usage"
    failure = await _generate(case, adapter, ModelRequest(_ASK), [], stream=False)
    if failure is None:
        return failed(check, "a billed refusal gave a reply, not a failure")
    if not exact_isinstance(failure, DegradedResponse):
        shown = await failure_text(case, failure)
        return failed(check, f"a billed refusal raised {shown}, not a DegradedResponse")
    usage = failure_usage(failure)
    if usage is None or not _holds_tokens(usage):
        return failed(check, "the failure carries no token counts to charge")
    return passed(check, f"the failure carries {_usage_words(usage)}")


async def _billed_stream_failure_carries_usage(
    case: ModelAdapterCase, adapter: AbstractModelAdapter
) -> ConformanceFinding:
    """A stream that reported usage and then failed can still be charged."""
    check = "billed_stream_failure_carries_usage"
    events: List[object] = []
    failure = await _generate(
        case, adapter, ModelRequest(_ASK_TO_COUNT), events, stream=True
    )
    if failure is None:
        return failed(check, "the stream ended, and it was to fail")
    if not exact_isinstance(failure, AdapterError):
        shown = await failure_text(case, failure)
        return failed(check, f"the stream raised {shown}, not an AdapterError")
    usage = failure_usage(failure)
    if usage is not None and _holds_tokens(usage):
        return passed(check, f"the failure carries {_usage_words(usage)}")
    deltas = [
        cast(UsageDelta, event).usage
        for event in events
        if exact_isinstance(event, UsageDelta)
    ]
    if deltas:
        return passed(check, f"the last UsageDelta carries {_usage_words(deltas[-1])}")
    return failed(check, "neither the failure nor a UsageDelta carries token counts")


async def _cancelled_generate_stops(
    case: ModelAdapterCase, adapter: AbstractModelAdapter
) -> ConformanceFinding:
    """A deadline rests on this: a call in flight, once cancelled, ends with the cancel.

    The whole wait sits under the case's bound, which also finds a body that holds the
    loop, since that bound is read off the clock when the wait returns.
    """
    check = "cancelled_generate_stops"
    await _settled(case, adapter)
    request = ModelRequest(_ASK)
    prepared = await touch(case, lambda: _prepared_now(adapter, request, stream=False))
    in_flight = asyncio.ensure_future(_drained(case, adapter, prepared, []))
    in_flight.add_done_callback(read_outcome)
    took: Optional[float] = None

    async def taken_then_cancelled() -> None:
        nonlocal took
        await asyncio.sleep(min(_TAKE_THE_CALL_SECONDS, case.timeout_seconds / 4))
        if in_flight.done():
            return
        cancelled_at = time.perf_counter()
        in_flight.cancel()
        await asyncio.wait({in_flight})
        took = time.perf_counter() - cancelled_at

    try:
        await bound(case, taken_then_cancelled())
    except Exception as exc:
        in_flight.cancel()
        return failed(check, f"it did not stop: {await failure_text(case, exc)}")
    if took is None:
        return failed(check, "under HANGS the call ended with no cancellation")
    if in_flight.cancelled():
        stopped = f"the cancelled call stopped in {took * 1000:.0f} ms"
        return await _next_call_verdict(case, adapter, prepared, stopped)
    problem = in_flight.exception()
    if problem is None:
        return failed(check, "the call answered, and the cancellation was swallowed")
    shown = await failure_text(case, problem)
    return failed(check, f"the cancelled call raised {shown}")


async def _next_call_verdict(
    case: ModelAdapterCase,
    adapter: AbstractModelAdapter,
    prepared: PreparedRequest,
    stopped: str,
) -> ConformanceFinding:
    """The next call answers, since HANGS wires it to; a call that was cancelled left no hold."""
    check = "cancelled_generate_stops"
    events: List[object] = []
    try:
        await bound(case, _drained(case, adapter, prepared, events))
    except Exception as exc:
        if blew_the_bound(exc):
            return failed(
                check,
                f"{stopped}, but the next call did not answer within "
                f"{case.timeout_seconds} s",
            )
        return failed(
            check,
            f"{stopped}, but the next call raised {await failure_text(case, exc)}",
        )
    if not any(exact_isinstance(event, ModelFinished) for event in events):
        return failed(check, f"{stopped}, but the next call gave no ModelFinished")
    return passed(check, f"{stopped}, and the next call answered")


async def _cooperates_with_the_loop(
    case: ModelAdapterCase, adapter: AbstractModelAdapter
) -> ConformanceFinding:
    model = await _model(case, adapter)

    async def streamed() -> None:
        async for _ in model.astream(list(_ASK)):
            pass

    return await members_cooperate(
        case,
        "cooperates_with_the_loop",
        (
            ("generate", lambda: model.ainvoke(list(_ASK))),
            ("generate, streaming", streamed),
        ),
    )


async def _serves_concurrent_calls(
    case: ModelAdapterCase, adapter: AbstractModelAdapter
) -> ConformanceFinding:
    """One instance, each call its own outcome: an adapter holds no state of one call.

    Each call names its own label, so a transport that repeats its input, or a model
    that does, shows a reply crossing to another call.
    """
    check = "serves_concurrent_calls"
    model = await _model(case, adapter)
    labels = [f"fairlib-conformance-call-{index}" for index in range(_CONCURRENT_CALLS)]
    outcomes = await asyncio.gather(
        *(
            bound(
                case,
                model.ainvoke([Message.user(f"Repeat this label once: {label}")]),
            )
            for label in labels
        ),
        return_exceptions=True,
    )
    replied = 0
    typed = 0
    named_their_own = 0
    for index, outcome in enumerate(outcomes):
        if exact_isinstance(outcome, BaseException) and not exact_isinstance(
            outcome, Exception
        ):
            raise cast(BaseException, outcome)
        if exact_isinstance(outcome, Exception):
            if not exact_isinstance(outcome, AdapterError):
                shown = await failure_text(case, cast(Exception, outcome))
                return failed(
                    check, f"call {index} raised {shown}, not an AdapterError"
                )
            typed += 1
            continue
        reply = cast(Message, outcome)
        text = await touch(case, lambda given=reply: exact_str(given.text))
        crossed = [
            label for label in labels if label != labels[index] and label in text
        ]
        if crossed:
            return failed(
                check,
                f"call {index}'s reply names {crossed[0]}, another call's label; "
                "an adapter holds no state of one call",
            )
        replied += 1
        if labels[index] in text:
            named_their_own += 1
    if not replied:
        return failed(check, f"none of {len(labels)} concurrent calls got a reply")
    return passed(
        check,
        f"{len(labels)} calls on one instance: {replied} replied, {typed} failed "
        f"typed; of the replies {named_their_own} named their own label and none "
        "another call's",
    )


async def _concurrency_floor_honest(
    case: ModelAdapterCase, subject: AbstractModelAdapter
) -> ConformanceFinding:
    """As many calls as the model guarantees are in flight together.

    Each call waits in a ConcurrencyGate at its first event, so a bound the adapter
    holds across that event keeps the gate shut. One it releases before the first
    event is seen only by a fake whose transport holds in a gate of its own and fails
    when that gate does not open.
    """
    check = "concurrency_floor_honest"
    floor = (await _capabilities(case, subject)).guaranteed_concurrent_calls
    if floor is None:
        return not_applicable(
            check, "the model declares no guaranteed_concurrent_calls"
        )
    if ModelScenario.GATED in case.cannot_happen:
        return _stated(check, (ModelScenario.GATED.name,))
    adapter = await _wired(case, ModelScenario.GATED)
    if adapter is None:
        return _not_wired(check, ModelScenario.GATED)
    target = min(floor, _MOST_GATED_CALLS)
    gate = ConcurrencyGate(target, min(_GATE_WAIT_SECONDS, case.timeout_seconds / 2))

    async def wait_in_the_gate() -> None:
        async with gate.ahold():
            pass

    async def held() -> str:
        failure = await _generate(
            case,
            adapter,
            ModelRequest(_ASK),
            [],
            stream=False,
            at_first_event=wait_in_the_gate,
        )
        return "" if failure is None else await failure_text(case, failure)

    for shown in await asyncio.gather(*(held() for _ in range(target))):
        if shown:
            return failed(check, f"a held call raised {shown}")
    if not gate.opened:
        return failed(
            check,
            f"calls in flight together: {gate.peak}, of {target} wanted and "
            f"{floor} declared",
        )
    return passed(check, f"calls in flight together: {target}, of {floor} declared")


async def _runs_with_partners(
    case: ModelAdapterCase, adapter: AbstractModelAdapter
) -> ConformanceFinding:
    """The adapter's model in a run taking its reply as the answer, then its stream."""
    from fairlib.conformance._with_partners import (
        ReplyIsTheAnswer,
        gave,
        runs_with_partners,
    )
    from fairlib.conformance.partners import MinimalStreamFilter

    for scenario in (ModelScenario.REPLY, ModelScenario.STREAM):
        wired = (
            adapter if scenario is ModelScenario.REPLY else await _wired(case, scenario)
        )
        if wired is None:
            return _not_wired(RUNS_WITH_PARTNERS, scenario)
        stream_filter = (
            None if scenario is ModelScenario.REPLY else MinimalStreamFilter()
        )
        ran = await runs_with_partners(
            case,
            llm=await _model(case, wired),
            planner=lambda llm, registry: ReplyIsTheAnswer(llm, stream_filter),
        )
        answer = ran.outcome
        if not exact_isinstance(answer, str) or not exact_str(answer).strip():
            words = await gave(case, ran)
            return failed(RUNS_WITH_PARTNERS, f"over {scenario.name} the run {words}")
        if len(ran.of(ModelInvocationEvent)) != 1:
            return failed(
                RUNS_WITH_PARTNERS,
                f"over {scenario.name} a run of one model call published "
                f"{len(ran.of(ModelInvocationEvent))} ModelInvocationEvents",
            )
    return passed(RUNS_WITH_PARTNERS, "a run over REPLY and one over STREAM answered")


SUITE: Suite[ModelAdapterCase, AbstractModelAdapter] = Suite(
    interface="AbstractModelAdapter",
    checks=(
        Check("declared_surface", _DUTY_CLASS, _declared_surface),
        Check("describe", _DUTY_DESCRIBE, _describe),
        Check("capabilities_record", _DUTY_CAPABILITIES, _capabilities_record),
        Check("construction_keywords", _DUTY_CLASS, _construction_keywords),
        Check("token_estimate", _DUTY_ESTIMATE, _token_estimate),
        Check(
            "control_token_texts_declared", _DUTY_CONTROL, _control_token_texts_declared
        ),
        Check(
            "control_token_texts_complete", _DUTY_CONTROL, _control_token_texts_complete
        ),
        Check("response_schema_verdict", _DUTY_SCHEMA, _response_schema_verdict),
        Check("provider_options_declared", _DUTY_OPTIONS, _provider_options_declared),
        Check("network_egress_declared", _DUTY_EGRESS, _network_egress_declared),
        Check("declarations_open_no_socket", _DUTY_CLASS, _declarations_open_no_socket),
        Check(
            "settle_answers_at_once_after_it_reads",
            _DUTY_SETTLE,
            _settle_answers_at_once_after_it_reads,
        ),
        Check("declarations_around_settle", _DUTY_SETTLE, _declarations_around_settle),
        Check("settle_failure_reads_again", _DUTY_SETTLE, _settle_failure_reads_again),
        Check("prepare_is_pure", _DUTY_PREPARE, _prepare_is_pure),
        Check("roles_stated", _DUTY_PREPARE, _roles_stated),
        Check("system_carried", _DUTY_PREPARE, _system_carried),
        Check("turn_order_carried", _DUTY_PREPARE, _turn_order_carried),
        Check("tool_turn_carried", _DUTY_PREPARE, _tool_turn_carried),
        Check("image_carried", _DUTY_PREPARE, _image_carried),
        Check("tools_carried", _DUTY_PREPARE, _tools_carried),
        Check("declared_option_carried", _DUTY_PREPARE, _declared_option_carried),
        Check("stop_carried", _DUTY_PREPARE, _stop_carried),
        Check("output_budget_carried", _DUTY_PREPARE, _output_budget_carried),
        Check("schema_carried", _DUTY_PREPARE, _schema_carried),
        Check("no_credential_in_payload", _DUTY_PREPARE, _no_credential_in_payload),
        Check(
            "reply_is_an_assistant_message",
            _DUTY_GENERATE,
            _reply_is_an_assistant_message,
        ),
        Check("usage_on_the_reply", _DUTY_GENERATE, _usage_on_the_reply),
        Check(
            "generate_leaves_its_payload",
            _DUTY_GENERATE,
            _generate_leaves_its_payload,
        ),
        _scenario_row(
            "cut_off_maps_to_length",
            _DUTY_GENERATE,
            ModelScenario.CUT_OFF,
            _cut_off_maps_to_length,
        ),
        _scenario_row(
            "stream_joins_to_the_reply",
            _DUTY_GENERATE,
            ModelScenario.STREAM,
            _stream_joins_to_the_reply,
        ),
        _scenario_row(
            "usage_on_the_last_chunk",
            _DUTY_GENERATE,
            ModelScenario.STREAM,
            _usage_on_the_last_chunk,
        ),
        _scenario_row(
            "partial_usage_cumulative",
            _DUTY_GENERATE,
            ModelScenario.STREAM,
            _partial_usage_cumulative,
        ),
        Check(
            "rendered_prompt_only_under_capture",
            _DUTY_GENERATE,
            _rendered_prompt_only_under_capture,
        ),
        Check(
            "failure_is_an_adapter_error", _DUTY_GENERATE, _failure_is_an_adapter_error
        ),
        Check("failure_classified", _DUTY_GENERATE, _failure_classified),
        _scenario_row(
            "failure_is_a_new_instance",
            _DUTY_GENERATE,
            ModelScenario.TRANSIENT_FAILURE,
            _failure_is_a_new_instance,
        ),
        _scenario_row(
            "billed_refusal_carries_usage",
            _DUTY_GENERATE,
            ModelScenario.BILLED_REFUSAL,
            _billed_refusal_carries_usage,
        ),
        _scenario_row(
            "billed_stream_failure_carries_usage",
            _DUTY_GENERATE,
            ModelScenario.BILLED_STREAM_FAILURE,
            _billed_stream_failure_carries_usage,
        ),
        _scenario_row(
            "cancelled_generate_stops",
            _DUTY_GENERATE,
            ModelScenario.HANGS,
            _cancelled_generate_stops,
        ),
        Check("cooperates_with_the_loop", _DUTY_GENERATE, _cooperates_with_the_loop),
        Check("serves_concurrent_calls", _DUTY_GENERATE, _serves_concurrent_calls),
        Check(
            "concurrency_floor_honest", _DUTY_CAPABILITIES, _concurrency_floor_honest
        ),
        Check(RUNS_WITH_PARTNERS, _DUTY_GENERATE, _runs_with_partners),
    ),
    subject_type=AbstractModelAdapter,
    make_arguments=_reply_scenario,
)


# The live probe: real calls, so it stands apart from the table above.


async def _reply_and_usage(
    case: ModelAdapterCase, adapter: AbstractModelAdapter
) -> ConformanceFinding:
    """One reply, which holds the text and the Usage a real provider gave."""
    check = "reply_and_usage"
    reply = await _reply(case, adapter, _ASK)

    def read() -> Tuple[int, bool, object]:
        calls = any(exact_isinstance(block, ToolCallBlock) for block in reply.content)
        return len(exact_str(reply.text)), calls, reply.usage

    length, calls, usage = await touch(case, read)
    if not length and not calls:
        return failed(check, "the reply holds no text and no tool call")
    if not exact_isinstance(usage, Usage):
        return failed(check, "the reply carries no Usage")
    record = cast(Usage, usage)
    if record.done_reason is None:
        return failed(check, "the reply's Usage states no done reason")
    return passed(check, f"{length} character(s), and {_usage_words(record)}")


async def _live_stream(
    case: ModelAdapterCase, adapter: AbstractModelAdapter
) -> ConformanceFinding:
    """One stream: its deltas join to its finish, and the finish says why it ended."""
    events: List[object] = []
    joined = await _joined_stream(case, adapter, events)
    if joined.status is not CheckStatus.PASSED:
        return joined
    finish = cast(ModelFinished, events[-1])
    usage = finish.usage or finish.message.usage
    if usage is None or usage.done_reason is None:
        return failed(joined.check, "the stream's finish names no done reason")
    return passed(joined.check, f"{joined.detail}, ending {usage.done_reason.value}")


async def _live_cut_off(
    case: ModelAdapterCase, adapter: AbstractModelAdapter
) -> ConformanceFinding:
    """One call at max_tokens=1; with no limit to send, no call is made."""
    declared = (await _capabilities(case, adapter)).generation_options
    if "max_tokens" not in declared:
        return not_applicable(
            "cut_off_maps_to_length",
            "the model declares no max_tokens, so no call can be cut",
        )
    return await _cut_off_maps_to_length(case, adapter)


_LIVE_PROBE: Suite[ModelAdapterCase, AbstractModelAdapter] = Suite(
    interface="AbstractModelAdapter, on its live transport",
    checks=(
        Check("reply_and_usage", _DUTY_GENERATE, _reply_and_usage),
        Check("stream_joins_to_the_reply", _DUTY_GENERATE, _live_stream),
        Check("cut_off_maps_to_length", _DUTY_GENERATE, _live_cut_off),
    ),
    subject_type=AbstractModelAdapter,
    make_arguments=_reply_scenario,
    fresh=False,
)


async def probe_live_adapter(adapter: AbstractModelAdapter) -> ConformanceReport:
    """Try one adapter on its real transport, and report what came back.

    It makes three model calls, so it spends what they cost: one reply, reading its
    usage, one stream, and one call cut off at max_tokens=1, which a model with no
    max_tokens declared skips. Nothing else runs it: it is no row of the suite, its
    report is no part of the suite's, and CI never calls it. A failure is a finding,
    never a raise, and each call has several minutes, for a local model to load.
    """
    return await run_suite(
        _LIVE_PROBE,
        ModelAdapterCase(
            make=lambda _scenario: adapter, timeout_seconds=_LIVE_CALL_SECONDS
        ),
    )


__all__ = ["ConcurrencyGate", "ModelAdapterCase", "ModelScenario", "probe_live_adapter"]
