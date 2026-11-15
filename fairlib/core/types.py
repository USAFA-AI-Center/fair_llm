# <REVIEWED_APPROVED>
# fairlib/core/types.py
"""The value types the interfaces and the modules share.

An interface in core/interfaces/ holds contract only and imports from here the
values its signatures name. This module imports nothing from core/interfaces/ at
run time. It holds the RAG Document, what a tool declares and returns, the outcome
of a tool call and of its verification, what a model declares about itself, a
planner's reply format with the labels of a key-value reply, an evaluation task
with what its checker reads and answers, a queued job, a session's status, a
response pool's cursor, and the structured grading output.
"""

import asyncio
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import Enum
from functools import total_ordering
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple, cast

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ModelWrapValidatorHandler,
    TypeAdapter,
    ValidationError,
    computed_field,
    field_validator,
    model_validator,
)
from pydantic_core import PydanticCustomError

from fairlib.core.errors import (
    CapabilityAttenuationError,
    ConfigurationError,
    FairlibError,
    ToolInvocationError,
)
from fairlib.core.generation_options import CALL_OPTION_NAMES, option_name_labels
from fairlib.core.limits import bounded, exact_isinstance, exact_str, type_name
from fairlib.core.message import MediaBlock
from fairlib.core.safe_files import read_regular
from fairlib.core.security_context import is_security_refusal

if TYPE_CHECKING:
    from fairlib.core.interfaces.evaluation import Checker
    from fairlib.core.managed_workspace import ManagedWorkspace
    from fairlib.core.sandbox import JsonValue
    from fairlib.core.security_manager import SecurityManager
    from fairlib.core.session_records import CallPause, InputRequest, InputResponse
    from fairlib.core.trace import AgentRunTrace


class Document:
    """One chunk of text plus metadata, the unit of retrieval in RAG pipelines.

    Attributes:
        page_content: The text of the chunk.
        metadata: Arbitrary metadata such as the source file or page number.
    """

    def __init__(self, page_content: str, metadata: Optional[Dict[str, Any]] = None):
        """Store the content; a missing metadata mapping becomes an empty dict."""
        self.page_content = page_content
        self.metadata = metadata or {}

    def __str__(self) -> str:
        """Short representation for logs: the first 50 characters plus metadata."""
        return (
            f"Document(content='{self.page_content[:50]}...', metadata={self.metadata})"
        )


# What a tool declares, takes and returns.


class SideEffect(Enum):
    """The class of side effect a tool has, used to decide how to dispatch it.

    A tool declares exactly one value, the most restrictive that applies. The
    value is the dispatch-safety summary, not an enumeration of everything
    the tool touches (that is the domain of required_capability). READ_ONLY
    and EXTERNAL_READ are safe to run in parallel (parallel_safe is the one
    predicate that says so); only READ_ONLY may be cached. MUTATING and
    EXTERNAL both run sequentially and are never cached; they differ only in
    whether the effect lands on local state or on a remote service, which
    informs capability and security reasoning rather than dispatch.
    EXTERNAL_READ reaches the network like EXTERNAL but is idempotent.
    Session-stateful device tools (a PLC connection that mutates remote
    state across calls) use EXTERNAL, not EXTERNAL_READ, even when
    individual calls look like reads.

    The rule for picking a value: if the tool mutates local state at all it
    is MUTATING; otherwise if it reaches outward and is idempotent read-only
    it is EXTERNAL_READ; otherwise if it only reaches outward (network, an
    LLM, an external service) it is EXTERNAL; otherwise it is READ_ONLY.

    Parallel dispatch is cooperative: the executor gathers a READ_ONLY or
    EXTERNAL_READ group on one event loop, so an acall that blocks
    (time.sleep, subprocess calls, synchronous HTTP or file I/O) holds the
    loop and the group degrades to sequential cost with no error and no
    event to say so. A tool whose body blocks must hand the blocking work to
    a thread (asyncio.to_thread) to run in parallel with its siblings, and a
    body handed to a thread owns every piece of state it touches: state a
    library keeps for the whole process (a global figure stack, a shared
    HTTP session) gets one serialization point in the tool.
    """

    READ_ONLY = "read_only"
    MUTATING = "mutating"
    EXTERNAL = "external"
    EXTERNAL_READ = "external_read"

    @property
    def parallel_safe(self) -> bool:
        """Whether calls with this side effect may run at the same time.

        True for READ_ONLY and EXTERNAL_READ, False for MUTATING and EXTERNAL.
        This is the one predicate an executor schedules by and a prompt
        catalog renders from.
        """
        return self in (SideEffect.READ_ONLY, SideEffect.EXTERNAL_READ)


@total_ordering
class Taint(Enum):
    """How far the text a run's context holds can be trusted, ordered CLEAN below UNKNOWN below UNTRUSTED.

    CLEAN is text the caller vouches for, UNTRUSTED is text nothing vouches
    for, and UNKNOWN is what a loop that says nothing reads as. Members
    compare by that order, so max(a, b) is the stronger of two and a policy
    writes taint > Taint.CLEAN. A Taint compared with anything else is
    refused with TypeError, as Python refuses an unordered comparison.
    """

    CLEAN = "clean"
    UNKNOWN = "unknown"
    UNTRUSTED = "untrusted"

    def __lt__(self, other: object) -> bool:
        if type(other) is not Taint:
            return NotImplemented
        order = (Taint.CLEAN, Taint.UNKNOWN, Taint.UNTRUSTED)
        return order.index(self) < order.index(other)


class ToolOutput(BaseModel):
    """Base class for every tool's typed output.

    A tool returns an instance of its declared output_schema, which is a
    subclass of this; an instance of a subclass of output_schema is one too.
    The executor refuses any other result with ToolInvocationError, as the
    bounded child path does. The executor turns
    that instance into the observation string by calling render(). The
    default rendering is the JSON form of the model, which is readable by
    the planner and round-trips for any consumer that wants the structured
    value back.
    """

    def render(self) -> str:
        """Return the observation string the planner sees for this output."""
        return self.model_dump_json()

    def media(self) -> Tuple[MediaBlock, ...]:
        """Return the media blocks the model reads after the rendered text, in order.

        Each block's media type must be one the tool's output_media declares;
        the executor refuses any other answer as a failed call.
        """
        return ()


class TextResult(ToolOutput):
    """The shared output schema for a tool whose result is plain text. Its
    rendering is the text verbatim."""

    result: str

    def render(self) -> str:
        return self.result


class MediaResult(TextResult):
    """The shared output schema for a tool whose result is text and media blocks.

    blocks reach the model after the text, each named in the observation. The
    JSON form writes each block's bytes as base64, so the result crosses a
    bounded child whole.
    """

    model_config = ConfigDict(ser_json_bytes="base64", val_json_bytes="base64")

    blocks: Tuple[MediaBlock, ...] = ()

    def media(self) -> Tuple[MediaBlock, ...]:
        return self.blocks


@dataclass(frozen=True)
class FailedCall:
    """One failed tool call of a worker run, as WorkerSummaryResult.failed_calls holds it.

    Attributes:
        tool_name: The tool's registered name.
        kind: The kind of the call's ToolInvocationError.
        retryable: Whether resending the same call unchanged may succeed.
    """

    tool_name: str
    kind: ToolInvocationError.Kind
    retryable: bool


# The refusals that turn on a policy, not on the call's wording.
_POLICY_REFUSALS = frozenset(
    {
        ToolInvocationError.Kind.CAPABILITY_DENIED,
        ToolInvocationError.Kind.EGRESS_DENIED,
        ToolInvocationError.Kind.REFUSED,
    }
)


class WorkerSummaryResult(ToolOutput):
    """Provenance-tagged final answer from a worker delegation.

    The manager observes the summary via render(), followed by a note when ok
    is False; provenance fields travel on the typed object (and optionally via
    the communicator). The worker's internal transcript is cleared and never
    enters the parent's context; summary is the worker's final answer string
    (not a transcript). failed_calls holds the failed calls of the worker's
    run, in order, when the run made tool calls and none succeeded, and is
    empty otherwise; a call waiting for a person's input is not one, and a
    call whose result the worker's loop withheld, or its verifier rejected,
    succeeded (the tool ran). ok is True when failed_calls is empty.
    """

    summary: str
    worker_name: str
    failed_calls: Tuple[FailedCall, ...] = ()
    parent_agent_id: str = ""
    worker_agent_id: str = ""
    delegation_id: str = ""

    @property
    def ok(self) -> bool:
        """Whether a successful tool call, or no call, stands behind the answer."""
        return not self.failed_calls

    def render(self) -> str:
        calls = self.failed_calls
        if not calls:
            return self.summary
        if all(c.kind in _POLICY_REFUSALS and not c.retryable for c in calls):
            tools = ", ".join(
                f"'{n}'" for n in dict.fromkeys(c.tool_name for c in calls)
            )
            note = (
                f"was refused calling {tools}. A refusal does not depend on how "
                "the subtask is worded, so delegating it again is refused again."
            )
        elif all(c.retryable for c in calls):
            note = (
                "finished with no successful tool call, and its calls failed for a "
                "reason a retry may fix, so delegating it again may succeed."
            )
        else:
            note = (
                "finished with no successful tool call, so no tool result stands "
                "behind this answer."
            )
        return f"{self.summary}\n(Worker '{self.worker_name}' {note})"


class StringInput(BaseModel):
    """The shared input schema for a tool that takes a single string.

    Declare StringInput for a tool that parses its own payload: a JSON object
    sent to it arrives in input as text.
    """

    input: str


@dataclass(frozen=True)
class ToolRunContext:
    """What a tool is told when an agent run starts; the argument of AbstractTool.on_run_start.

    Attributes:
        run_id: The id ToolExecutor.run was given, or the uuid4 hex string it
            minted, the same for every tool of that run, for a tool that keys
            its run-scoped state per run.
    """

    run_id: str


@dataclass(frozen=True)
class ToolCallContext:
    """What one call of a tool holds; the second argument of AbstractTool.acall.

    One is built per dispatch, so two calls at once hold two and share nothing.
    In a bounded child the two ids are the dispatch's. Each field is
    required: a test that calls a tool directly builds one,
    ToolCallContext("t", "c", ManagedWorkspace(None, tool), None, Taint.UNKNOWN,
    (), None).

    Attributes:
        run_id: The id of the run this dispatch happens in, the one
            ToolRunContext.run_id held when on_run_start was awaited for that run.
        call_id: The id of the call this dispatch runs, always a str: the
            Action's call_id, or an id minted for this dispatch when the
            Action holds none.
        workspace: The driver a tool runs a program through. It is never None:
            where no run can start, its members refuse, typed.
        security: The SecurityManager the dispatch runs under, or None with
            no manager bound and in a bounded child. A tool that learns a host
            while running holds it to the manager with
            security.check_egress(host, port), and one that may run where
            this is None checks for it. It is never a way to a workspace: a
            tool runs a program through workspace, not through the manager's.
        taint: How far the text the run's context holds can be trusted, the
            stronger of what the loop passed and what an enclosing run holds;
            UNKNOWN in a bounded child, which the taint does not cross. A tool
            weighs it before acting on that text, and passes nothing on for a
            loop it runs, which reads no weaker a taint.
        responses: On a re-call of a pause the tool raised InputRequired for,
            every answer to its own requests so far, in the order given;
            empty on any other call.
        state: On that re-call, the state the tool raised InputRequired
            with; None on any other call.
    """

    run_id: str
    call_id: str
    workspace: "ManagedWorkspace"
    security: Optional["SecurityManager"]
    taint: Taint
    responses: "tuple[InputResponse, ...]"
    state: "JsonValue"


@dataclass(frozen=True)
class ToolSourceContext:
    """What a ToolSource is told when it is opened and when its tools are read.

    Attributes:
        run_id: The id of the run asking, as ToolExecutor.run holds it.
        step: The agent loop step the read is for, counted from 0. An open
            and the read at the start of a run carry 0.
    """

    run_id: str
    step: int


# The outcome of one tool call, and of the check made on it.


@dataclass(frozen=True)
class ToolCallResult:
    """The outcome of one tool call within a batch, in original call order.

    A batch never raises for an individual call's failure: a failed call is a
    result with succeeded False whose error carries the typed
    ToolInvocationError, so one call's failure cannot abort another and the
    returned list stays aligned 1:1 with the input calls.

    The observation is the rendered string the model reads; output is the
    typed value it was rendered from. ToolCallPostEvent carries both, so a
    caller or a subscriber that needs the tool's result reads output and
    never parses the observation.

    Attributes:
        tool_name: The registered name of the tool this result is for.
        observation: The rendered observation string - the tool's output on
            success, or the human-readable failure text on failure.
        succeeded: True iff the tool returned without raising.
        side_effect: The side-effect member used to schedule this call: a
            member whose SideEffect.parallel_safe holds may run with its
            neighbours, every other member is a sequential barrier. An unknown
            tool is MUTATING.
        error: The typed ToolInvocationError when succeeded is False, else None.
        call_id: The id of the call that produced this result: the Action's
            call_id, or the id ToolExecutor minted for the dispatch of an
            Action that holds none. In the agent's loop it is the id fairlib
            minted for the call, never the provider's; None stands for a
            result built by hand.
        output: The ToolOutput the call returned, an instance of the tool's
            output_schema (validated in the parent when the call ran in a
            child), from which the observation was rendered; it is whole when
            the observation is cut to the executor's cap. Set when succeeded
            is True, None when it is False; the pairing is checked at
            construction, so an executor cannot report a success without
            the value it succeeded with.
        tool_input: The input that ran: the Action's own input object,
            unchanged, when no authorizer rewrote it, the rewriting
            authorizer's arguments when one did, and the model's input for a
            call that did not run. ToolExecutor always sets it; None, the
            default, stands for a result built by hand.
        dispatched: Whether the call reached its tool. False for a call
            refused or failed before the tool ran (an unknown tool, an input
            that did not validate, a Deny, a refusal of the manager's checks,
            a child run refused before any child starts); True, the default,
            for a call whose tool ran or may have run, a child run refused
            after its child started included, so a result built by hand for
            a tool's outcome stands. A succeeded result is always dispatched,
            which is checked at construction.
        taint: How far the text this result puts before the model can be
            trusted. ToolExecutor sets the output_taint the tool's class
            declares for a call that reached its tool, and Taint.CLEAN for
            one that did not, whose text is fairlib's or a policy's.
            Taint.UNTRUSTED, the default, stands for a result built by hand.
            A value other than a Taint is refused at construction.
        pause: The CallPause of a call that waits for a person's input,
            else None. A paused result failed, and its error is the
            ToolInvocationError of kind PAUSED, which no other result carries,
            so a loop that reads no pause sees a failed call and never a
            silent success. Its call reached its tool when the tool raised
            InputRequired, and did not when an authorizer asked.
        not_dispatched: True for a call the batch did not start because an
            earlier call in it paused: it met no check and no tool, so it is
            never dispatched and never paused. False, the default, for every
            call the batch started, refused or not.
        media: The MediaBlocks output.media() returned, which the
            observation's text names and the model reads after it; empty for
            a failed call and for an output that returns none.

    A call refused for security settles like any failed call, with the
    refusal as its error's __cause__; security_refusal reads it. That is a
    CapabilityAttenuationError (a manager bound wider than the bag already
    bound, a nested agent's refusal, a worker bag wider than its parent),
    or a FairlibError fairlib marked as a security refusal: the
    ConfigurationError a security manager's bag answer was refused with (a
    read that raised or answered something other than a CapabilityBag),
    wherever the dispatch or the tool read it, the ConfigurationError of a
    tool whose declarations can never work on the dispatch's workspace, and
    an authorizer's refusal that ends the run (an AuthorizationDeniedError,
    an authorizer's raise or wrong return), and an input channel's raise or
    wrong return. An Ask nobody answered is not one: it pauses its call, or
    denies it in a delegated run.
    """

    tool_name: str
    observation: str
    succeeded: bool
    side_effect: SideEffect
    error: Optional[ToolInvocationError] = None
    call_id: Optional[str] = None
    output: Optional[ToolOutput] = None
    tool_input: object = None
    dispatched: bool = True
    taint: Taint = Taint.UNTRUSTED
    pause: Optional["CallPause"] = None
    not_dispatched: bool = False
    media: Tuple[MediaBlock, ...] = ()

    def __post_init__(self) -> None:
        if not exact_isinstance(self.taint, Taint):
            raise ConfigurationError(
                f"ToolCallResult.taint is a Taint, not a {type_name(self.taint)}."
            )
        self._check_pause()
        if type(self.dispatched) is not bool:
            raise ConfigurationError(
                "ToolCallResult.dispatched is a bool, not a "
                f"{type_name(self.dispatched)}."
            )
        if self.succeeded and not self.dispatched:
            raise ConfigurationError(
                "A succeeded ToolCallResult reached its tool; dispatched is True."
            )
        if self.succeeded:
            if not exact_isinstance(self.output, ToolOutput):
                raise ConfigurationError(
                    "A succeeded ToolCallResult carries the call's ToolOutput "
                    f"as output, not a {type_name(self.output)}."
                )
        elif self.output is not None:
            raise ConfigurationError(
                "A failed ToolCallResult carries no output; it carries a "
                f"{type_name(self.output)}."
            )

    def _check_pause(self) -> None:
        """Refuse a pause or a not-dispatched flag the rest of the result contradicts."""
        if type(self.not_dispatched) is not bool:
            raise ConfigurationError(
                "ToolCallResult.not_dispatched is a bool, not a "
                f"{type_name(self.not_dispatched)}."
            )
        paused_error = (
            self.error is not None
            and self.error.kind is ToolInvocationError.Kind.PAUSED
        )
        if self.pause is None:
            if paused_error:
                raise ConfigurationError(
                    "A ToolCallResult whose error is PAUSED holds its CallPause "
                    "as pause."
                )
        else:
            from fairlib.core.session_records import CallPause

            if not exact_isinstance(self.pause, CallPause):
                raise ConfigurationError(
                    "ToolCallResult.pause is a CallPause or None, not a "
                    f"{type_name(self.pause)}."
                )
            if self.succeeded:
                raise ConfigurationError("A paused ToolCallResult has not succeeded.")
            if not paused_error:
                raise ConfigurationError(
                    "A paused ToolCallResult carries a ToolInvocationError of "
                    "kind PAUSED as its error."
                )
        if self.not_dispatched and (self.dispatched or self.pause is not None):
            raise ConfigurationError(
                "A ToolCallResult with not_dispatched never started: dispatched "
                "is False and pause is None."
            )

    @property
    def security_refusal(self) -> Optional[FairlibError]:
        """The security refusal this call was refused with, else None.

        It is the error's __cause__ when that is a CapabilityAttenuationError
        by its real type, or a FairlibError fairlib marked as a security
        refusal for this call (the typed bag reader, the dispatch's refused
        security snapshot, its check of the tool's declarations, an
        authorizer's run-ending refusal), read by identity, so an error the
        tool raises for itself is not one. An agent loop that dispatches
        through aexecute_batch raises it before it renders any observation of
        the batch, so the refusal never reaches the model or the session log.
        """
        if self.error is None:
            return None
        cause = self.error.__cause__
        if exact_isinstance(cause, CapabilityAttenuationError):
            return cast(CapabilityAttenuationError, cause)
        if exact_isinstance(cause, FairlibError):
            refusal = cast(FairlibError, cause)
            if is_security_refusal(refusal):
                return refusal
        return None


@dataclass(frozen=True)
class VerificationContext:
    """Inputs for verifying one tool outcome before the session log stores it.

    output is a copy of the ToolOutput the tool returned, an instance of its
    output_schema, whole even when the observation was cut to the
    executor's cap. observation is the text the model reads, after any
    post-tool hook rewrote it. A verifier that checks the tool's result
    reads output and never parses the observation.
    """

    step: int
    tool_name: str
    tool_input: Any
    observation: str
    output: ToolOutput
    call_id: Optional[str] = None


@dataclass(frozen=True)
class VerificationResult:
    """Outcome of a post-action verification check."""

    passed: bool
    feedback: str = ""

    @classmethod
    def approve(cls) -> "VerificationResult":
        """Return a passing result with no feedback."""
        return cls(passed=True, feedback="")

    @classmethod
    def reject(cls, feedback: str = "") -> "VerificationResult":
        """Return a failing result carrying feedback for the model."""
        return cls(passed=False, feedback=feedback)


# What a model declares about itself.


@dataclass(frozen=True)
class ModelDescription:
    """Serializable model identity for agent config export."""

    adapter: str
    model_name: str
    provider: str
    adapter_kwargs: Dict[str, Any]


_CAPABILITY_FLAGS = ("streaming", "tool_calling")


@dataclass(frozen=True)
class ModelCapabilities:
    """What a chat model can do, declared by its adapter in provider-neutral terms.

    Every field but input_media is required, so an adapter states the whole
    vocabulary and a consumer branches on the record without knowing which
    provider it holds. streaming is whether astream delivers the reply as it
    is generated rather than in one piece; tool_calling whether the
    provider takes native tool definitions; max_context_window the model's
    context length in tokens, or None when the adapter cannot know it;
    generation_options the provider-neutral option names the adapter
    carries to the provider (a subset of GENERATION_OPTION_NAMES and
    CALL_ONLY_OPTION_NAMES; a model declares response_schema only when it
    constrains its reply to the schema a call passes).

    tool_results is whether the model carries a native tool-result turn.
    True means a role "tool" message whose tool_call_id equals the id of a
    tool_calls entry on the nearest preceding assistant message (with only
    role "tool" messages between them) reaches the provider as its
    tool-result turn in position, after that assistant turn rendered with
    its calls. False means the model refuses a role "tool" message and an
    assistant message carrying tool_calls: such a message is never dropped
    and never sent as text. None means the model has not yet stated it, and
    such a message is refused as it is under False, by a refusal that says so.
    The field has no default, so an adapter decides it.

    A value may settle while the model is in use, so a caller reads the record
    for each decision and never caches it. A local server's template is read by
    the adapter's settle, which ChatModel awaits on every call. Until that read,
    a check made outside a request, such as the agent's check of a planner's
    observation, reads the value as it stands and refuses a tool turn.

    max_stop_sequences is the most stop sequences the provider takes in one
    request, or None when it states no limit. The field has no default, so
    an adapter decides it; a model that carries stop and declares a limit
    refuses a longer stop list with ConfigurationError before any transport
    call (the option check every entry runs), never sends it for the
    provider to reject. The list counted is the stops configured on the
    model, the run's and the call's combined. A
    caller that adds stops of its own, as the text planners add their
    action boundary, reads the limit first.

    guaranteed_concurrent_calls is a floor: ainvoke serves
    at least that many calls in flight at once (the largest count so
    guaranteed) before any call can wait on a bound of the adapter's client
    side, such as a local model's one generation at a time or a transport's
    connection pool; more may run. None declares no such bound. The field
    has no default, so an adapter decides it, and a call that waits on the
    bound ends in a typed outcome within its timeout.

    input_media is the media types the payload path carries, such as image/png,
    each a non-empty str. A record that names none declares none, and a message
    carrying media the record does not name is refused before any transport call.

    A value of the wrong type, a window, a stop limit or a concurrency
    floor that is not a positive int, or an option name outside the neutral
    vocabulary is refused with ConfigurationError at construction; an
    unknown field is refused by the dataclass itself. Each field must be
    exactly its declared type (a subclass is refused), so the record never
    runs a value's own methods while it is checked or rendered.
    """

    streaming: bool
    tool_calling: bool
    max_context_window: Optional[int]
    generation_options: frozenset[str]
    tool_results: Optional[bool]
    max_stop_sequences: Optional[int]
    guaranteed_concurrent_calls: Optional[int]
    input_media: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        for name in _CAPABILITY_FLAGS:
            value = getattr(self, name)
            if type(value) is not bool:
                raise ConfigurationError(
                    f"ModelCapabilities.{name} must be a bool, got {type_name(value)}"
                )
        results = self.tool_results
        if results is not None and type(results) is not bool:
            raise ConfigurationError(
                "ModelCapabilities.tool_results must be a bool or None, got "
                f"{type_name(results)}"
            )
        media = self.input_media
        if type(media) is not frozenset or not all(
            type(name) is str and name for name in media
        ):
            raise ConfigurationError(
                "ModelCapabilities.input_media must be a frozenset of non-empty str "
                f"media types, got {type_name(media)}"
            )
        window = self.max_context_window
        if window is not None and type(window) is not int:
            raise ConfigurationError(
                "ModelCapabilities.max_context_window must be a positive int or "
                f"None, got {type_name(window)}"
            )
        # The magnitude is read through int's own bit_length, as optional_int
        # does, so a window a later render could not format is refused here;
        # the refusal names the size, never the value, for the same reason.
        if window is not None and (window <= 0 or int.bit_length(window) > 64):
            raise ConfigurationError(
                "ModelCapabilities.max_context_window must be a positive int of "
                f"at most 64 bits or None, got a {int.bit_length(window)}-bit "
                f"{'negative' if window < 0 else 'non-negative'} int"
            )
        limit = self.max_stop_sequences
        if limit is not None and type(limit) is not int:
            raise ConfigurationError(
                "ModelCapabilities.max_stop_sequences must be a positive int or "
                f"None, got {type_name(limit)}"
            )
        # Bounded and named by size like the window, never by value.
        if limit is not None and (limit <= 0 or int.bit_length(limit) > 64):
            raise ConfigurationError(
                "ModelCapabilities.max_stop_sequences must be a positive int of "
                f"at most 64 bits or None, got a {int.bit_length(limit)}-bit "
                f"{'negative' if limit < 0 else 'non-negative'} int"
            )
        floor = self.guaranteed_concurrent_calls
        if floor is not None and type(floor) is not int:
            raise ConfigurationError(
                "ModelCapabilities.guaranteed_concurrent_calls must be a positive "
                f"int or None, got {type_name(floor)}"
            )
        # Bounded and named by size like the window, never by value.
        if floor is not None and (floor <= 0 or int.bit_length(floor) > 64):
            raise ConfigurationError(
                "ModelCapabilities.guaranteed_concurrent_calls must be a positive "
                f"int of at most 64 bits or None, got a {int.bit_length(floor)}-bit "
                f"{'negative' if floor < 0 else 'non-negative'} int"
            )
        options = self.generation_options
        if type(options) is not frozenset:
            raise ConfigurationError(
                "ModelCapabilities.generation_options must be a frozenset of "
                f"str, got {type_name(options)}"
            )
        unknown = [
            name
            for name in options
            if type(name) is not str or name not in CALL_OPTION_NAMES
        ]
        if unknown:
            raise ConfigurationError(
                "ModelCapabilities.generation_options names outside the neutral "
                f"vocabulary ({', '.join(sorted(CALL_OPTION_NAMES))}): "
                f"{option_name_labels(unknown)}"
            )


_NEED_FLAGS = ("tool_calling", "tool_results")


@dataclass(frozen=True)
class ModelNeeds:
    """What a planner requires of its model, in the terms of ModelCapabilities.

    tool_calling is whether the planner passes native tool definitions, so it
    needs a model whose capabilities declare tool_calling True; tool_results
    whether it renders observations as native tool-result turns, so it needs
    tool_results True; generation_options the provider-neutral option names
    its own calls carry, which the model must declare (a subset of
    GENERATION_OPTION_NAMES and CALL_ONLY_OPTION_NAMES). A planner that only
    reads and writes text, and adds an option only when the model declares
    it, needs nothing and declares ModelNeeds().

    A flag that is not exactly a bool, or option names that are not a
    frozenset of names in the neutral vocabulary, are refused with
    ConfigurationError at construction; an unknown field is refused by the
    dataclass itself.
    """

    tool_calling: bool = False
    tool_results: bool = False
    generation_options: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        for name in _NEED_FLAGS:
            value = getattr(self, name)
            if type(value) is not bool:
                raise ConfigurationError(
                    f"ModelNeeds.{name} must be a bool, got {type_name(value)}"
                )
        options = self.generation_options
        if type(options) is not frozenset:
            raise ConfigurationError(
                "ModelNeeds.generation_options must be a frozenset of str, got "
                f"{type_name(options)}"
            )
        unknown = [
            name
            for name in options
            if type(name) is not str or name not in CALL_OPTION_NAMES
        ]
        if unknown:
            raise ConfigurationError(
                "ModelNeeds.generation_options names outside the neutral "
                f"vocabulary ({', '.join(sorted(CALL_OPTION_NAMES))}): "
                f"{option_name_labels(unknown)}"
            )


# The task an evaluation runs.

_PLAIN_NAME_CHARS = 128
"""The longest plain name: one path component, well inside every file system's limit."""


def plain_name(value: object, what: str) -> str:
    """value as an exact str when it is a plain name, refused otherwise.

    A plain name is 1 to 128 letters, digits, '.', '-' and '_', starting
    with a letter or digit and not ending with '.'. It names an evidence
    file or directory, so it is stricter than core.sandbox.is_plain_name,
    which allows '|', whitespace, newlines and a leading dot; a trailing
    dot is refused because some file systems drop it, so two names would
    share a path.

    Raises:
        ConfigurationError: When value is not a str or not a plain name; the
            message names what and a bounded echo of value.
    """
    name = exact_str(value) if exact_isinstance(value, str) else None
    if (
        name is None
        or len(name) > _PLAIN_NAME_CHARS
        or not re.fullmatch(r"[A-Za-z0-9]([A-Za-z0-9._-]*[A-Za-z0-9_-])?", name)
    ):
        shown = type_name(value) if name is None else bounded(repr(name), 80)
        raise ConfigurationError(
            f"{what} must be a plain name (1 to {_PLAIN_NAME_CHARS} letters, "
            "digits, '.', '-' and '_', starting with a letter or digit and not "
            f"ending with '.'); got {shown}."
        )
    return name


@dataclass(frozen=True)
class CheckContext:
    """What a checker reads about one finished run.

    The workspace is untrusted when the checker reads it: the agent's tools
    wrote it, so a checked path may have become a link, a directory or a pipe.
    read_text is how a checker reads a file there.

    Attributes:
        answer: The run's final answer.
        workspace: The directory the run's file tools were rooted at.
        trace: The run's record, with every event it published.
    """

    answer: str
    workspace: Path
    trace: "AgentRunTrace"

    async def read_text(self, relative: str) -> Optional[str]:
        """The text of the file at relative under the workspace, read off the loop.

        No link on the way to it is followed. None answers a miss: nothing there, a
        link, a directory, a pipe, a path that leaves the workspace, a file over 1 MiB
        or one that is not UTF-8.

        Raises:
            ConfigurationError: When relative is not a str.
        """
        if not exact_isinstance(relative, str):
            raise ConfigurationError(
                f"CheckContext.read_text takes a str path; got {type_name(relative)}."
            )
        return await asyncio.to_thread(
            read_regular, self.workspace, exact_str(relative)
        )


@dataclass(frozen=True)
class CheckResult:
    """A checker's verdict on one run.

    Attributes:
        passed: Whether the run succeeded, the verdict the evaluation counts.
        score: A finer measure to keep as evidence, or None.
        reason: Why, for the person reading the evidence.

    Raises:
        ConfigurationError: When passed is not a bool, score is neither None
            nor a finite float, or reason is not a str.
    """

    passed: bool
    score: Optional[float] = None
    reason: str = ""

    def __post_init__(self) -> None:
        if type(self.passed) is not bool:
            raise ConfigurationError(
                f"A CheckResult's passed must be a bool; got {type_name(self.passed)}."
            )
        if self.score is not None and (
            type(self.score) is not float or not math.isfinite(self.score)
        ):
            raise ConfigurationError(
                "A CheckResult's score must be a finite float or None; got a "
                f"{type_name(self.score)} that is not."
            )
        if not exact_isinstance(self.reason, str):
            raise ConfigurationError(
                f"A CheckResult's reason must be a str; got {type_name(self.reason)}."
            )
        object.__setattr__(self, "reason", exact_str(self.reason))


@dataclass(frozen=True, kw_only=True)
class TaskSpec:
    """One task an agent is evaluated on.

    The checker is awaited once per run, after the run ends, and the agent
    never sees it. It reads a CheckContext and returns a CheckResult. The
    workspace is untrusted when the checker reads it: the agent's tools wrote
    it, so a checked path may have become a link, a directory or a pipe.

    The fixture tree is the adopter's declaration, not something an agent
    writes. The runner copies it into a fresh workspace for every run, and
    refuses a tree holding a link or anything but regular files and
    directories before any agent is built. fixtures itself, and any
    directory above it, may be a link: it is resolved first, and only the
    tree under it must hold no link.

    Attributes:
        task_id: A plain name (1 to 128 letters, digits, '.', '-' and
            '_', starting with a letter or digit and not ending with '.'),
            unique within a cell: evidence is keyed by it.
        prompt: The user request the agent receives.
        check: Decides success after the run, from a CheckContext.
        tools: The tool names the task may use, held as a tuple; a
            builder reads them to build the task's agent.
        fixtures: The directory each run's workspace is copied from, or
            None for a workspace that starts empty.

    Raises:
        ConfigurationError: When a field does not have the type above, or
            task_id is not a plain name.
    """

    task_id: str
    prompt: str
    check: "Checker"
    tools: Sequence[str] = ()
    fixtures: Optional[Path] = None

    def __post_init__(self) -> None:
        # Held as an exact str: it names evidence files and table rows.
        object.__setattr__(
            self, "task_id", plain_name(self.task_id, "An evaluation task_id")
        )
        if not exact_isinstance(self.prompt, str):
            raise ConfigurationError(
                f"Task {self.task_id} needs a str prompt; got {type_name(self.prompt)}."
            )
        object.__setattr__(self, "prompt", exact_str(self.prompt))
        if not callable(self.check):
            raise ConfigurationError(
                f"Task {self.task_id} needs a callable check; got "
                f"{type_name(self.check)}."
            )
        if exact_isinstance(self.tools, str) or not exact_isinstance(
            self.tools, Sequence
        ):
            raise ConfigurationError(
                f"Task {self.task_id} needs tools as a sequence of tool names; got "
                f"{type_name(self.tools)}."
            )
        # Read once: a sequence may yield different items on a second read.
        names = tuple(self.tools)
        for index, name in enumerate(names):
            if not exact_isinstance(name, str):
                raise ConfigurationError(
                    f"Task {self.task_id} needs tools as a sequence of tool names; "
                    f"item {index} is {type_name(name)}."
                )
        object.__setattr__(self, "tools", tuple(exact_str(name) for name in names))
        if self.fixtures is not None and not exact_isinstance(self.fixtures, Path):
            raise ConfigurationError(
                f"Task {self.task_id} needs fixtures as a Path or None; got "
                f"{type_name(self.fixtures)}."
            )


# What the work queue, the session store and the response pool hold.


class JobStatus(Enum):
    """Lifecycle of one queued job.

    WAITING is a job a worker parked while its run waits on a person's
    answers; it holds no lease, and resume returns it to PENDING.
    """

    PENDING = "pending"
    CLAIMED = "claimed"
    WAITING = "waiting"
    SUCCEEDED = "succeeded"
    FAILED = "failed"


@dataclass(frozen=True)
class JobRecord:
    """One durable work item in the orchestration queue.

    result is the answer the run returned when the job succeeded; it is None
    while the job is pending or claimed and on every failed record, so a
    caller reads what a finished job produced from the queue, not from the
    agent that ran it.

    requests are the questions the run was parked on, responses the answers
    resume took for them, and resumed marks the record resume returns and
    the first claim after it. WorkQueue.claim states how long each holds.

    revision counts the writes of the record, 0 when it is added. Every
    write WorkQueue makes adds one: a claim, each renew, a complete, release
    or park, a reclaim and a resume, so a claim's revision grows with its
    renewals. A job store swaps a record only at the revision it holds.
    lease_expires_at is the wall time, in seconds since the epoch, at which
    the live claim's lease runs out, and None when no claim is live.
    """

    job_id: str
    payload: Mapping[str, Any]
    status: JobStatus = JobStatus.PENDING
    attempt: int = 0
    worker_id: Optional[str] = None
    last_error: Optional[str] = None
    lineage: tuple[str, ...] = ()
    # Claim fence: each claim issues a new token, and WorkQueue refuses a
    # renew, complete, release or park that names an earlier one.
    lease_token: Optional[str] = None
    # Set when the job returns to pending after a crash/reclaim; consumed once.
    restart_reason: Optional[str] = None
    restart_backoff_seconds: Optional[float] = None
    result: Optional[str] = None
    requests: "tuple[InputRequest, ...]" = ()
    responses: "tuple[InputResponse, ...]" = ()
    resumed: bool = False
    revision: int = 0
    lease_expires_at: Optional[float] = None


class SessionStatus(Enum):
    """Lifecycle status for a persisted session.

    PAUSED is read from the log's records, a step with a request no answer
    has met, so no Status record holds it.
    """

    IDLE = "idle"
    RUNNING = "running"
    PAUSED = "paused"
    COMPLETED = "completed"
    FAILED = "failed"
    INTERRUPTED = "interrupted"


@dataclass(frozen=True)
class ResponsePoolState:
    """Serializable cursor state for a ResponsePool."""

    index: int


# Structured grading output for the autograder tools.

# Marks a FinalGrade validated without a supplied total.
_NO_TOTAL = object()

# Reads a supplied final_score by the rule GradingCriterion.score is read.
_WHOLE_NUMBER = TypeAdapter(int)


class GradingCriterion(BaseModel):
    """One criterion in a grading rubric.

    Validation holds 0 <= score <= max_score, both whole numbers (8.0 and
    "8" read as 8, a bool is refused); a score outside that range is a
    validation error, never clamped.
    """

    criterion: str = Field(
        ...,
        description="The name of the grading criterion (e.g., 'Thesis Statement', 'Code Correctness').",
    )
    score: int = Field(
        ..., description="The score awarded for this criterion (out of the max score)."
    )
    max_score: int = Field(
        ..., description="The maximum possible score for this criterion."
    )
    justification: str = Field(
        ...,
        description="A detailed justification for the score, citing specific examples from the submission.",
    )

    @field_validator("score", "max_score", mode="before")
    @classmethod
    def _not_a_bool(cls, value: Any) -> Any:
        """Refuse a bool: True and False are not scores."""
        if isinstance(value, bool):
            raise PydanticCustomError(
                "grading_score_not_whole",
                "A score is a whole number, not a bool ({value}).",
                {"value": value},
            )
        return value

    @model_validator(mode="after")
    def _score_within_bounds(self) -> "GradingCriterion":
        """Refuse a negative score or one above max_score."""
        if self.score < 0:
            raise PydanticCustomError(
                "grading_score_negative",
                "The score {score} is negative; a score lies between 0 and max_score.",
                {"score": self.score},
            )
        if self.score > self.max_score:
            raise PydanticCustomError(
                "grading_score_above_max",
                "The score {score} is above its max_score {max_score}; a "
                "score lies between 0 and max_score.",
                {"score": self.score, "max_score": self.max_score},
            )
        return self


class FinalGrade(BaseModel):
    """The complete structured grade for a submission.

    The total, final_score, is computed from the criterion scores; a grader
    writes the criteria and the overall feedback, never the total. A grade
    grades at least one criterion, and each criterion name appears once: an
    empty graded_criteria and a repeated name are refused. A final_score supplied at validation, such as one read
    back from a serialized grade, is read as a whole number the way a
    criterion score is (8.0 and "8" read as 8) and must equal that sum
    exactly or the grade is refused; a bool or any value that does not read
    as a whole number is refused naming its type.
    """

    graded_criteria: List[GradingCriterion] = Field(
        ..., description="A list of all graded criteria from the rubric."
    )
    overall_feedback: str = Field(
        ...,
        description="A high-level summary of the submission's strengths and areas for improvement.",
    )

    @field_validator("graded_criteria", mode="after")
    @classmethod
    def _each_criterion_once(
        cls, criteria: List[GradingCriterion]
    ) -> List[GradingCriterion]:
        """Refuse a grade with no criteria or a name that appears more than once."""
        if not criteria:
            raise PydanticCustomError(
                "grading_no_criteria",
                "The grade has no criteria; grade each criterion of the rubric.",
            )
        seen: set[str] = set()
        for item in criteria:
            if item.criterion in seen:
                raise PydanticCustomError(
                    "grading_criterion_repeated",
                    "The criterion {criterion} is graded more than once; "
                    "grade each criterion once.",
                    {"criterion": repr(item.criterion)},
                )
            seen.add(item.criterion)
        return criteria

    @model_validator(mode="wrap")
    @classmethod
    def _supplied_total_is_the_criteria_sum(
        cls, data: Any, handler: ModelWrapValidatorHandler["FinalGrade"]
    ) -> "FinalGrade":
        """Refuse a supplied final_score that is not the criteria sum."""
        supplied: Any = _NO_TOTAL
        if isinstance(data, Mapping) and "final_score" in data:
            data = dict(data)
            supplied = data.pop("final_score")
        grade = handler(data)
        if supplied is _NO_TOTAL:
            return grade
        total = grade.final_score
        whole: Optional[int] = None
        if not isinstance(supplied, bool):
            try:
                whole = _WHOLE_NUMBER.validate_python(supplied)
            except ValidationError:
                whole = None
        if whole is None:
            raise PydanticCustomError(
                "grading_total_not_whole",
                "final_score is a {type_name}, not a whole number; "
                "final_score must equal the sum of the criterion scores "
                "({total}).",
                {"type_name": type(supplied).__name__, "total": total},
            )
        if whole != total:
            raise PydanticCustomError(
                "grading_total_mismatch",
                "final_score {final_score} is not the sum of the criterion "
                "scores ({total}); final_score must equal that sum.",
                {"final_score": whole, "total": total},
            )
        return grade

    @computed_field
    @property
    def final_score(self) -> int:
        """The sum of the criterion scores."""
        return sum(item.score for item in self.graded_criteria)
