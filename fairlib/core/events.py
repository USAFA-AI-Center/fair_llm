# fairlib/core/events.py
"""Typed event payloads emitted on the agent event bus.

Events are frozen dataclasses subclassing FairlibEvent directly, so a
subscriber cannot mutate what other subscribers see and exact-type dispatch
cannot miss an event. Verdict, the validator return
type, lives here next to the validator-retry event.
SubscriptionHandle, what a bus returns from subscribe, lives here too.
"""

import copy
from dataclasses import dataclass
from enum import Enum
from typing import TYPE_CHECKING, Any, Literal, Optional, Tuple, Union

from fairlib.core.errors import EventBusError, ToolInvocationError
from fairlib.core.limits import exact_isinstance, type_name
from fairlib.core.message import Message, Role, Usage
from fairlib.core.prompts.models import PromptContent
from fairlib.core.sandbox import (
    Bound,
    ComputeBounds,
    IsolationLevel,
    isolation_satisfies,
)
from fairlib.core.types import (
    SessionStatus,
    SideEffect,
    Taint,
    ToolOutput,
)

if TYPE_CHECKING:
    from fairlib.core.budget import BudgetScope
    from fairlib.core.session_records import LogRecord, ResumeInput

__all__ = [
    "SubscriptionHandle",
    "ChatTemplateFallbackEvent",
    "ChatTemplateFallbackReason",
    "ActionVerificationEvent",
    "AgentRunEndEvent",
    "AgentRunStartEvent",
    "AgentStepEvent",
    "DraftRejectedEvent",
    "ContextContributedEvent",
    "CitationVerificationEvent",
    "GroundingAppliedEvent",
    "BreakerStateChangeEvent",
    "DegradedResponseEvent",
    "FairlibEvent",
    "LifecycleHookAction",
    "LifecycleHookEvent",
    "LifecycleHookPoint",
    "LoopGuardTrippedEvent",
    "MemorySummarizedEvent",
    "CompactionFailedEvent",
    "ModelInvocationEvent",
    "ModelInvocationOutcome",
    "ModelRequestEvent",
    "ModelRetryEvent",
    "ModelStreamAnswerEvent",
    "ModelStreamChunkEvent",
    "ModelStreamEndEvent",
    "ModelStreamStartEvent",
    "PlannerParseErrorEvent",
    "PromptsReloadedEvent",
    "ResponseRepeatEvent",
    "ScheduledGroup",
    "StreamFinishReason",
    "StreamSource",
    "ConstrainedDecodingDeclinedEvent",
    "AddedNullsRemovedEvent",
    "ToolBatchScheduledEvent",
    "NetworkEgressDeniedEvent",
    "AuthorizationEvent",
    "AuthorizerChainChangedEvent",
    "ToolRunStateIgnoredEvent",
    "ObservationWithheldEvent",
    "BudgetExceededEvent",
    "BoundedRunEvent",
    "JobClaimedEvent",
    "JobReclaimedEvent",
    "JobDeadLetterEvent",
    "JobRestartEvent",
    "JobQuarantinedEvent",
    "JobReleasedEvent",
    "JobCompletedEvent",
    "JobParkedEvent",
    "JobResumedEvent",
    "CapabilityDeniedEvent",
    "ToolCallPostEvent",
    "ToolCallPreEvent",
    "ToolCallRetryEvent",
    "TruncatedFinalAnswerEvent",
    "UnverifiedCompletionEvent",
    "Verdict",
    "defensive_copy",
]


def defensive_copy(value: object) -> object:
    """Deep-copy a payload value so subscribers cannot mutate it; values that cannot be copied pass by reference."""
    try:
        return copy.deepcopy(value)
    except Exception:
        return value


class LifecycleHookPoint(Enum):
    """Which lifecycle transition a hook ran on."""

    PRE_MODEL = "pre_model"
    POST_TOOL = "post_tool"


class LifecycleHookAction(Enum):
    """What a lifecycle hook decided to do."""

    PROCEED = "proceed"
    MODIFY = "modify"
    VETO = "veto"


class SubscriptionHandle:
    """Opaque token returned from AgentEventBus.subscribe.

    Handles are equality-comparable and hashable, so they can be stored in
    sets or dict keys. The internal representation and printable form belong
    to the concrete bus; do not parse repr or depend on the underlying id
    value.
    """

    __slots__ = ("_id",)

    def __init__(self, id_: int) -> None:
        self._id = id_

    def __repr__(self) -> str:
        return f"SubscriptionHandle({self._id})"

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, SubscriptionHandle):
            return NotImplemented
        return self._id == other._id

    def __hash__(self) -> int:
        return hash(self._id)


@dataclass(frozen=True)
class FairlibEvent:
    """Marker base class for event payloads.

    Dispatch is by exact type, so an event subclasses FairlibEvent directly and
    no other event. A class that does otherwise raises EventBusError where it
    is defined. A base that is not an event, such as a mixin, is fine.
    """

    def __init_subclass__(cls, **kwargs: object) -> None:
        super().__init_subclass__(**kwargs)
        for base in cls.__bases__:
            if base is not FairlibEvent and issubclass(base, FairlibEvent):
                raise EventBusError(
                    f"{cls.__name__} subclasses the event {base.__name__}. An "
                    "event subclasses FairlibEvent directly and nothing else, "
                    "since dispatch is by exact type; declare its fields on a "
                    "class of its own."
                )


@dataclass(frozen=True)
class MemorySummarizedEvent(FairlibEvent):
    """Fired by SessionLog.compact after each compaction it records, a trim included.

    The Range record it follows is published just before it.

    Attributes:
        compactor_id: The id of the compactor that asked for the change.
        cause: The Range's cause: "trim", "compaction" or "snip".
        dropped: The messages the view read that it no longer reads.
        messages: The messages the Range holds, which the view reads in the
            span's place.
    """

    compactor_id: str
    cause: str
    dropped: Tuple[Message, ...]
    messages: Tuple[Message, ...]


@dataclass(frozen=True)
class CompactionFailedEvent(FairlibEvent):
    """Fired by SessionLog.compact when it records nothing for a compaction.

    The compactor raised, returned what the log refuses, or the log moved
    while it ran; the view reads as it did.

    Attributes:
        compactor_id: The id of the compactor that was asked.
        error_type: The type name of what the compactor raised, or of the
            typed error the refusal stands for.
        reason: That error's text.
    """

    compactor_id: str
    error_type: str
    reason: str


@dataclass(frozen=True)
class Verdict:
    """The return type of a Validator and of an InputScreen.

    Construct with Verdict.approve() or Verdict.reject(feedback). Feedback is
    empty when approved. A Validator's rejection feedback is fed back to the
    model on retry, so actionable feedback is recommended; an InputScreen's is
    a reason for the log, never shown to the model.
    """

    approved: bool
    feedback: str = ""

    @classmethod
    def approve(cls) -> "Verdict":
        """Construct an approved verdict with no feedback."""
        return cls(approved=True, feedback="")

    @classmethod
    def reject(cls, feedback: str = "") -> "Verdict":
        """Construct a rejected verdict; feedback should say why so the retry has context."""
        return cls(approved=False, feedback=feedback)


@dataclass(frozen=True)
class ResponseRepeatEvent(FairlibEvent):
    """Fired when the similarity of two consecutive validator-retry responses is at or above the threshold.

    Detection only; the loop continues. previous and current carry verbatim
    model output and may be sensitive.

    Attributes:
        previous: The earlier response.
        current: The response that triggered the detection.
        similarity: difflib SequenceMatcher ratio, 0.0 to 1.0.
        threshold: The similarity_threshold passed to arun.
        attempt: The retry attempt that produced current; 2 is the first retry.
    """

    previous: str
    current: str
    similarity: float
    threshold: float
    attempt: int


@dataclass(frozen=True)
class ActionVerificationEvent(FairlibEvent):
    """Fired when the post-action verifier returns a decision.

    A verifier that raises or returns no VerificationResult fires none; the
    run ends with its error.

    Attributes:
        step: Agent loop step when verification ran.
        tool_name: Tool whose observation was verified.
        passed: True when the verifier approved the observation.
        feedback: Verifier feedback when passed is False (truncated).
        call_id: fairlib's id for the call the agent minted when the step
            entered its loop; distinguishes duplicate tool names in a batch.
    """

    step: int
    tool_name: str
    passed: bool
    feedback: str
    call_id: str


@dataclass(frozen=True)
class LifecycleHookEvent(FairlibEvent):
    """Fired after a lifecycle hook runs.

    Attributes:
        step: Agent loop step when the hook ran.
        hook_point: Which lifecycle transition was intercepted.
        action: Whether the hook let the step go on, rewrote the observation, or vetoed the step.
        reason: Optional explanation from the hook.
        tool_name: Tool involved on post_tool hooks.
        call_id: fairlib's id for the call on post_tool hooks; None on
            pre_model hooks, which run on no call.
        batch_index: Index of the call within the turn's batch; None for pre-model hooks.
        original_value: Pre-hook value, truncated.
        modified_value: Replacement value when action is MODIFY, truncated.
    """

    step: int
    hook_point: LifecycleHookPoint
    action: LifecycleHookAction
    reason: str = ""
    tool_name: str = ""
    call_id: Optional[str] = None
    batch_index: Optional[int] = None
    original_value: str = ""
    modified_value: str = ""


@dataclass(frozen=True)
class AgentStepEvent(FairlibEvent):
    """Fired at the start of every agent loop step, before the planner runs.

    Attributes:
        step: Zero-indexed step position.
        max_steps: The configured ceiling for this run.
        history_length: Messages in the transcript when the step begins.
    """

    step: int
    max_steps: int
    history_length: int


@dataclass(frozen=True)
class AgentRunStartEvent(FairlibEvent):
    """Fired once a run's entry records are in its log, before its first step.

    The records published after it fold, with view, to the view each later
    step reads, so a run is reproducible from its events.

    Attributes:
        run_id: The id of the executor run the agent runs in.
        input: The user's turn as the run took it.
        view: The records of the session the view reads at the start, in log
            order: the commits no Range in effect covers, the Ranges in
            effect, and the Status, Pending and Answered records.
        resume: The answers a resumed run took, None for a run that starts
            a turn.
    """

    run_id: str
    input: Message
    view: Tuple["LogRecord", ...]
    resume: Optional["ResumeInput"] = None


@dataclass(frozen=True)
class AgentRunEndEvent(FairlibEvent):
    """Fired once as every run that published an AgentRunStartEvent ends.

    The run's answer is the last Commit published before it.

    Attributes:
        run_id: The id the start event carried.
        status: COMPLETED for a run that answered, PAUSED for one that returned
            NeedsInput, FAILED for one that raised a FairlibError, INTERRUPTED
            for one cancelled or ended by any other raise.
        error_type: The type name of what ended the run; None when it answered
            or paused.
    """

    run_id: str
    status: SessionStatus
    error_type: Optional[str] = None


@dataclass(frozen=True)
class DraftRejectedEvent(FairlibEvent):
    """Fired each time the run's validator rejects an answer, before the rewrite or the final raise.

    Attributes:
        run_id: The id of the executor run.
        step: The step whose final answer the drafts answer.
        attempt: 1 for the planner's answer, 2 and on for each rewrite.
        draft: The answer the validator rejected.
        feedback: The validator's feedback, which the next rewrite reads.
    """

    run_id: str
    step: int
    attempt: int
    draft: str
    feedback: str


@dataclass(frozen=True)
class ContextContributedEvent(FairlibEvent):
    """Fired for each context provider that adds messages to a model request.

    The agent asks each ContextProvider for each model request sent: the
    step's planner request and each validator rewrite. A validator rewrite
    the agent sends again after a cut-off reply asks again and fires again
    under the same step and attempt; a planner retry is a step of its own.
    The agent places what one answers just before the turn's request and
    keeps none of it in the session log, so this event is how a trace
    records what that request read. A provider that answers nothing fires
    none.

    Attributes:
        run_id: The id of the executor run.
        step: The agent step the request belongs to.
        attempt: 1 for the step's planner request, 2 and on for each validator
            rewrite, numbered as DraftRejectedEvent numbers the answer it asks
            for.
        provider_id: The id of the provider that answered.
        messages: What the model read, stamped Provenance.CONTEXT, with the
            text of withheld_context in place of a message the input screen
            withheld.
        reason: The screen's reason when it withheld a message, else None;
            never the withheld text.
    """

    run_id: str
    step: int
    attempt: int
    provider_id: str
    messages: Tuple[Message, ...]
    reason: Optional[str] = None


@dataclass(frozen=True)
class PlannerParseErrorEvent(FairlibEvent):
    """Fired on every PlannerParseError inside the agent loop or a cut validator rewrite, including the retry.

    Attributes:
        attempt: 1 on the first consecutive parse failure of the turn, 2 on the second.
        raw_output: The unparsed planner output, truncated; may contain
            verbatim model output, so treat as sensitive. None when not supplied.
        will_retry: True when the framework will reprompt and run the planner again.
        step: The agent loop step of the failed plan call; None outside a loop.
        truncated: True when the model call that produced the text stopped
            on LENGTH, so the failure is an output budget cut off, not a
            format the model failed to follow.
        retry_max_tokens: The max_tokens the retry runs with when the
            length-retry policy raised the budget; None when the budget is
            unchanged (policy off, no known budget, or ceiling reached).
    """

    attempt: int
    raw_output: Optional[str]
    will_retry: bool
    step: Optional[int] = None
    truncated: bool = False
    retry_max_tokens: Optional[int] = None


@dataclass(frozen=True)
class DegradedResponseEvent(FairlibEvent):
    """Fired when a model call inside the agent raises DegradedResponse; the exception still propagates.

    Attributes:
        kind: The DegradedResponse.Kind value as a string.
        provider: Short adapter name, when supplied.
        retryable: Whether resending the same call unchanged may succeed.
        should_compress: Whether the caller should compress the context and retry.
        retry_after: Server-suggested back-off in seconds, when provided.
        status_code: The HTTP status behind the failure, when available.
        message: The exception message; may contain provider error text.
    """

    kind: str
    provider: Optional[str]
    retryable: bool
    should_compress: bool
    retry_after: Optional[float]
    status_code: Optional[int]
    message: str


@dataclass(frozen=True)
class BreakerStateChangeEvent(FairlibEvent):
    """Fired on a circuit-breaker state transition when breakers are enabled.

    Attributes:
        provider: Short adapter name.
        old_state: The state left: "closed", "open" or "half_open".
        new_state: The state entered, from the same three.
        failure_count: Failures in the rolling window at transition time.
    """

    provider: str
    old_state: str
    new_state: str
    failure_count: int


class StreamSource(Enum):
    """Which model call produced a stream.

    PLANNER streams carry the planner's raw reply, and the answer text the
    planner's stream filter recovers from it arrives as ModelStreamAnswerEvent;
    VALIDATOR_REWRITE streams are plain answer text and are not filtered.
    """

    PLANNER = "planner"
    VALIDATOR_REWRITE = "validator_rewrite"


class StreamFinishReason(Enum):
    """How a model stream terminated.

    COMPLETED: consumed to exhaustion. DEGRADED: DegradedResponse raised
    mid-stream and the partial text was discarded. CANCELLED: asyncio
    cancellation reached the loop. ERROR: any other exception escaped.
    """

    COMPLETED = "completed"
    DEGRADED = "degraded"
    CANCELLED = "cancelled"
    ERROR = "error"


@dataclass(frozen=True)
class ModelStreamStartEvent(FairlibEvent):
    """A model call began streaming; at most one ModelStreamEndEvent with the same stream_id follows.

    A call that raises a DegradedResponse before its first chunk publishes this and
    its DEGRADED end. One refused before anything was sent publishes neither. A
    BaseException can leave a start with no end; consume_model_stream states when.

    Attributes:
        stream_id: Process-unique id shared by every event of this stream.
            A step can carry several streams, so group by stream_id.
        source: Which model call produced the stream.
        step: The agent loop step when known; None otherwise.
        model_name: The model the adapter reports in describe_config, when
            a bus observes the stream; None otherwise.
        provider: The adapter's provider label, alike.
        request_digest: Hex digest of the request messages, equal to the
            stream's ModelRequestEvent digest, alike.
    """

    stream_id: int
    source: StreamSource
    step: Optional[int] = None
    model_name: Optional[str] = None
    provider: Optional[str] = None
    request_digest: Optional[str] = None


@dataclass(frozen=True)
class ModelStreamChunkEvent(FairlibEvent):
    """One incremental text delta; concatenating deltas in chunk_index order rebuilds the response.

    Subscribers run synchronously on the consumption hot path, so a
    blocking callback stalls the stream: enqueue and return.

    Attributes:
        stream_id: The stream this delta belongs to.
        source: Which model call produced the stream.
        text: The delta, always non-empty.
        chunk_index: 0-based contiguous position within the stream.
        step: The agent loop step when known; None otherwise.
    """

    stream_id: int
    source: StreamSource
    text: str
    chunk_index: int
    step: Optional[int] = None


@dataclass(frozen=True)
class ModelStreamAnswerEvent(FairlibEvent):
    """Answer text the stream's filter confirmed; joining a stream's texts in order gives its answer.

    It fires only for a stream run with the filter its planner supplies, right
    after the chunk that confirmed the text, and once more before the end of a
    COMPLETED stream for the tail the filter released. A stream that ends any
    other way stops short of its answer, so a chat surface drops what it showed.
    It is kept out of the run trace, as the chunks are.

    Attributes:
        stream_id: The stream this text belongs to.
        source: Which model call produced the stream.
        text: The confirmed answer text, always non-empty.
        step: The agent loop step when known; None otherwise.
    """

    stream_id: int
    source: StreamSource
    text: str
    step: Optional[int] = None


@dataclass(frozen=True)
class ModelStreamEndEvent(FairlibEvent):
    """A model stream terminated; carries counts, not content.

    What the stream was charged is on the ModelInvocationEvent the model
    publishes for the same call on each bus bound to it, under the same
    request_digest.

    Attributes:
        stream_id: The stream that ended.
        source: Which model call produced the stream.
        finish_reason: How the stream terminated.
        chunk_count: Number of chunk events emitted.
        total_chars: Length of the accumulated text; 0 unless COMPLETED.
        step: The agent loop step when known; None otherwise.
        model_name: The model the adapter reports in describe_config, when
            a bus observes the stream; None otherwise.
        provider: The adapter's provider label, alike.
        request_digest: Hex digest of the request messages, alike.
    """

    stream_id: int
    source: StreamSource
    finish_reason: StreamFinishReason
    chunk_count: int
    total_chars: int
    step: Optional[int] = None
    model_name: Optional[str] = None
    provider: Optional[str] = None
    request_digest: Optional[str] = None


class ModelInvocationOutcome(Enum):
    """How a model call ended.

    COMPLETED: the adapter returned a reply, or a stream ran to its end. FAILED:
    an exception left the call, a stream's close or cancellation among them;
    error_type on the event names its type.
    """

    COMPLETED = "completed"
    FAILED = "failed"


@dataclass(frozen=True)
class ModelInvocationEvent(FairlibEvent):
    """One model call finished; carries accounting, never content.

    Every model publishes exactly one of these per call, an ainvoke or a
    stream, wherever the call started: a planner turn, a validator rewrite, a
    summarizer or a direct call.
    The request is represented by a digest so a subscriber can correlate
    calls without seeing what was sent. The event names the model, not the
    agent or pipeline stage that called it: it reaches the bus of the agent
    run that made the call and every bus bound to the model, so two agents
    on one model each hear only their own calls, and a bus bound to the
    model hears them all.

    Attributes:
        model_name: The model the adapter reports in describe_config.
        provider: The adapter's provider label (the MAL boundary string).
        duration_ms: Wall-clock milliseconds fairlib measured around the
            adapter's transport call, retries included. Distinct from
            usage.total_duration_ms, which is the provider's own figure.
        outcome: COMPLETED or FAILED.
        request_digest: Hex digest of the request messages, or DIGEST_UNAVAILABLE
            when they cannot be serialized or the call failed before its request
            was built.
        message_count: Number of messages in the request; 0 when none was built.
        usage: What the call was charged. The reply's provider usage record,
            None when the provider reports none. On a failure, the usage of a
            reply the provider billed (DegradedResponse.usage), else None,
            except a stream a chunk reached, which is charged however it ends:
            the last usage its chunks carried, a usage with no token count when
            a budget charged its reservation, and None only when no budget was
            in force and no chunk carried a usage.
        error_type: The typed error class name on failure; None otherwise.
    """

    model_name: str
    provider: str
    duration_ms: float
    outcome: ModelInvocationOutcome
    request_digest: str
    message_count: int
    usage: Optional[Usage] = None
    error_type: Optional[str] = None
    reserved_usd: float = 0.0
    """USD reserved for this call until CostBudget.consume_reservation settles it."""


@dataclass(frozen=True)
class ModelRequestEvent(FairlibEvent):
    """One request a model sent to its provider.

    Every model publishes exactly one of these per call it sends (a one-shot
    call or a stream), after fairlib's messages became the provider's payload.
    ChatModel publishes it from its adapter's prepared roles, never twice: with
    capture off before generate runs, and under capture with any RenderedPrompt
    at the first event generate yields, or when generate fails before yielding
    one. A prepare that fails sends nothing, so it publishes none. The event
    carries the order of roles as the provider
    receives them, in fairlib's Role vocabulary (system, user, assistant,
    tool): a provider's own name for a role is mapped back (Gemini's model
    is assistant), a system instruction the provider takes outside its
    message list counts as one leading system turn, and a message the
    adapter folded into another does not appear. request_digest equals the
    ModelInvocationEvent digest of the same call, so a subscriber joins the
    two.

    rendered is what the provider receives, filled only under capture
    (capture_rendered_prompt=True, off by default: the text carries tool
    output and user data to every subscriber and to any trace export); it
    is bounded by limits.mal.max_rendered_prompt_chars (0 = unlimited). On
    ChatModel, remote adapters included, it is the text of a RenderedPrompt
    the adapter yields, or else the prepared payload written as JSON text with
    a value JSON cannot hold shown as its type name, and None when the payload
    cannot be written (ChatModel logs why). A render an adapter asks its server
    for is part of the call's ModelInvocationEvent duration.

    response_schema_digest states that the call carried a response_schema
    option: a hex digest of the schema as the caller passed it, before any
    adapter rewrote it for its provider, so two calls that carried the same
    schema share it. It is None when the call carried no schema. The event
    never carries the schema itself.

    Attributes:
        model_name: The model the adapter reports in describe_config.
        provider: The adapter's provider label.
        request_digest: Hex digest of the request messages.
        roles: The provider-side role sequence, in fairlib's vocabulary.
        rendered: The rendered prompt text, or None when not captured.
        response_schema_digest: Hex digest of the carried response_schema,
            or None when the call carried none.
    """

    model_name: str
    provider: str
    request_digest: str
    roles: tuple[Role, ...]
    rendered: Optional[str] = None
    response_schema_digest: Optional[str] = None


class ChatTemplateFallbackReason(Enum):
    """Why an adapter rendered a plain transcript instead of a chat template.

    Compare against the member; .value is the plain string for the wire.
    """

    NO_CHAT_TEMPLATE = "no_chat_template"


@dataclass(frozen=True)
class ChatTemplateFallbackEvent(FairlibEvent):
    """A local model read a plain role: content transcript, not its chat template.

    HuggingFaceAdapter yields one per call it sends when the tokenizer has
    no chat template, and ChatModel publishes it, so the fallback is observable
    rather than silent; a tokenizer whose template refuses the conversation
    raises ConfigurationError instead and yields nothing. The transcript gives the
    model no role separation. The event carries no prompt text.

    Attributes:
        model_name: The model the adapter reports in describe_config.
        provider: The adapter's provider label.
        request_digest: Hex digest of the request messages, equal to the
            call's ModelRequestEvent digest.
        reason: Why the transcript was sent.
    """

    model_name: str
    provider: str
    request_digest: str
    reason: ChatTemplateFallbackReason


@dataclass(frozen=True)
class NetworkEgressDeniedEvent(FairlibEvent):
    """Emitted when the executor or security manager denies network egress.

    A network-host denial from the capability bag surfaces as
    CapabilityDeniedEvent instead; subscribe to both when auditing all
    host denials.
    """

    tool_name: str
    host: Optional[str] = None
    port: Optional[int] = None
    reason: str = ""


@dataclass(frozen=True)
class AuthorizationEvent(FairlibEvent):
    """The final verdict on one dispatch of a tool call, and who decided it.

    The executor emits one for each dispatch that reaches the chain (its tool
    found, its input validated, its route read), in a run with no authorizer
    too, between the call's ToolCallPreEvent and ToolCallPostEvent, once the
    verdict is final: a deny when an authorizer's Deny stops the pass, or when
    one of the manager's checks refuses the call, beside that check's own
    event, or when a person said No; an ask when nobody denied, an authorizer
    asked and the call waits for a person; else an allow once the checks
    pass. It is one per dispatch, not one per call id: a retry
    of a call whose verdict is held emits its own, carrying that verdict,
    since the manager's checks judge every dispatch again; and a call refused
    before the chain (an unknown tool, an input that does not validate or is
    not JSON data, a refused security snapshot, a wiring refusal, a route no
    child can run) has none, its ToolCallPreEvent and failed ToolCallPostEvent
    saying what happened. An allow means the call was dispatched; the tool may
    still refuse inside it (a rooted tool's path grant), which settles as a
    refusal with no second event.

    Attributes:
        tool_name: The tool the call names.
        call_id: The id of the call, always a str, as AuthorizationRequest.call_id
            holds it.
        kind: "allow", "deny" or "ask".
        decided_by: The name of the authorizer that denied or asked, or of the
            manager's check that refused ("capability", "budget",
            "input_scan", "egress"); "person" when a person's answer decided
            it; "channel" when the input channel failed; empty for an allow
            the chain gave. A resumed call's allow names who decided it when
            its decision was recorded.
        arguments: The input as JSON data in wire form at the verdict: after
            any rewrite, and as the denier read it.
        tool_input: A defensive copy of the model's own input to the call.
        reason: Why: a Deny's reason, an Ask's prompt, the refusal's text;
            empty for an allow.
        taint: The taint the call was decided under.
    """

    tool_name: str
    call_id: str
    kind: Literal["allow", "deny", "ask"]
    decided_by: str
    arguments: Any
    tool_input: object
    reason: str
    taint: Taint


@dataclass(frozen=True)
class AuthorizerChainChangedEvent(FairlibEvent):
    """Fired when a resumed run's authorizer names differ from those its run last saved.

    Only names are compared. A call decided before the pause keeps its
    recorded decision, so a policy added since does not judge it.

    Attributes:
        saved: The names of the chain in force when the run last saved its state.
        current: The names of the chain the resumed run holds.
    """

    saved: Tuple[str, ...]
    current: Tuple[str, ...]


@dataclass(frozen=True)
class ToolRunStateIgnoredEvent(FairlibEvent):
    """Fired when a resumed run holds saved state for a tool no longer registered.

    Attributes:
        tool_name: The name the state was saved under.
    """

    tool_name: str


@dataclass(frozen=True)
class ObservationWithheldEvent(FairlibEvent):
    """Fired when the input screen withholds a tool result from the model.

    SimpleAgent hands each dispatched result's observation text, the text the
    model would read, to the input screen the run's security manager was
    passed, before the post-tool hook and the action verifier read it. On a
    rejection the model reads, in the result's place, the text of
    withheld_tool_observation: the call ran, but its result is withheld. The
    call is not a refusal, since its tool was reached. Neither the hook, the
    verifier nor the session log sees the text. The event carries the screen's
    reason and never the text; the observation the tool gave is on the call's
    ToolCallPostEvent. A call that never reached its tool is not screened, so
    none is fired for it, and a run with no screen passed fires none.

    Attributes:
        step: The agent step the call was dispatched in.
        tool_name: The tool whose result was withheld.
        call_id: fairlib's id for the call, the one the agent minted when the
            step entered its loop and its observation record carries.
        reason: The screen's reason, as its Verdict gave it.
    """

    step: int
    tool_name: str
    call_id: str
    reason: str


@dataclass(frozen=True)
class BudgetExceededEvent(FairlibEvent):
    """Fired the first time a spend or EXTERNAL tool-call ceiling is crossed.

    Attributes:
        scope: BudgetScope member naming the crossed ceiling.
        limit: The configured ceiling: USD (a float) for SESSION and DAY, a
            call count (an int) for EXTERNAL_TOOL.
        observed: Spend or call count already recorded, in the same unit.
        estimate: Estimated additional cost of the refused call, or None for
            hard EXTERNAL call counts.
    """

    scope: "BudgetScope"
    limit: Union[int, float]
    observed: Union[int, float]
    estimate: Optional[float] = None


@dataclass(frozen=True)
class BoundedRunEvent(FairlibEvent):
    """One bounded run ended: it completed, raised, tripped a bound, was refused, or failed.

    A security manager that holds a bus emits exactly one of these per
    bounded run it accepted, on the caller's side of the process boundary,
    whatever asked for the run. A manager with no bus bound emits on the bus
    its caller passes as events, as the executor passes its own for a
    dispatch run in a child, and emits nothing with neither.
    A request the manager refuses to accept at all, because
    its bounds cannot be computed or an argument has the wrong type, raises
    ConfigurationError before a run exists and emits nothing. A
    ManagedWorkspace that holds a bus emits exactly one per call of exec or
    run_entry_point, on every outcome from the point the call has a level and
    bounds to name; a call with no level and bounds that cannot be computed
    emits nothing.
    The event names the entry point and never carries its arguments or its
    result.

    Attributes:
        entry_point: The package.module:function string the run named. For a
            ManagedWorkspace.exec it is exec: followed by the program name, the
            name cut to 200 characters.
        required: The isolation level the caller required of the run.
        achieved: The level the run reached, which satisfies required. A
            COMPLETED or RAISED run always names it; a BOUND_TRIPPED run
            names it when the backend answered with one, and an output
            bound the backend raised has none. A REFUSED or FAILED run
            names none, because the parent then holds no level it trusts.
        bounds: The effective bounds the run was held to, after the
            per-call value was clamped to the settings ceiling.
        outcome: How the run ended.
        duration_seconds: Wall-clock seconds from spawn to the end of the
            run; 0.0 for a refused run, whose entry point never ran: refused
            before any child was spawned, by an isolated child that could
            not confine itself, or by a task scope that did not start. An
            exec whose reached level is refused is 0.0 as well, its audit
            line holding what the run took.
        tool_name: The name of the tool this run was a dispatch of, when the
            executor ran a tool bounded; None for a run of compute that is
            not a tool. Every bounded tool dispatch runs the same shipped
            entry point, so this field is what names the tool.
        bound: The bound that stopped a BOUND_TRIPPED run; None otherwise.
            An event whose bound disagrees with its outcome is refused with
            ConfigurationError.
    """

    class Outcome(Enum):
        """How a bounded run ended.

        COMPLETED: the entry point returned, or an exec's command ran to its
        end, whatever its exit code. RAISED: the entry point raised inside
        the child. BOUND_TRIPPED: a resource bound stopped the run, an exec's
        own timeout reading the wall bound. REFUSED: the run was refused
        before its entry point was called, or an exec answered with a weaker
        level or a wrong type. FAILED: the child failed for a reason that is
        neither a bound nor a refusal; it could not be spawned, it died, or
        its reply was missing, malformed or over its cap (a
        SandboxWorkerError), or an exec was cancelled, queued or running, or
        its backend raised outside its contract.
        """

        COMPLETED = "completed"
        RAISED = "raised"
        BOUND_TRIPPED = "bound_tripped"
        REFUSED = "refused"
        FAILED = "failed"

    entry_point: str
    required: IsolationLevel
    achieved: Optional[IsolationLevel]
    bounds: ComputeBounds
    outcome: Outcome
    duration_seconds: float
    bound: Optional[Bound] = None
    tool_name: Optional[str] = None

    def __post_init__(self) -> None:
        from fairlib.core.errors import ConfigurationError

        if self.tool_name is not None and type(self.tool_name) is not str:
            raise ConfigurationError(
                "A BoundedRunEvent's tool_name must be a str or None, not a "
                f"{type_name(self.tool_name)}."
            )
        if type(self.outcome) is not BoundedRunEvent.Outcome:
            raise ConfigurationError(
                "A BoundedRunEvent's outcome must be a BoundedRunEvent.Outcome, not "
                f"a {type_name(self.outcome)}."
            )
        if type(self.bounds) is not ComputeBounds:
            raise ConfigurationError(
                "A BoundedRunEvent's bounds must be a ComputeBounds, not a "
                f"{type_name(self.bounds)}."
            )
        if type(self.required) is not IsolationLevel:
            raise ConfigurationError(
                "A BoundedRunEvent's required must be an IsolationLevel, not a "
                f"{type_name(self.required)}."
            )
        if self.achieved is not None:
            if type(self.achieved) is not IsolationLevel:
                raise ConfigurationError(
                    "A BoundedRunEvent's achieved must be an IsolationLevel or None, "
                    f"not a {type_name(self.achieved)}."
                )
            if not isolation_satisfies(self.achieved, self.required):
                raise ConfigurationError(
                    f"A BoundedRunEvent's achieved level {self.achieved.value} does "
                    f"not satisfy its required level {self.required.value}."
                )
        ran = self.outcome in (
            BoundedRunEvent.Outcome.COMPLETED,
            BoundedRunEvent.Outcome.RAISED,
        )
        if ran and self.achieved is None:
            raise ConfigurationError(
                f"A {self.outcome.value} BoundedRunEvent names the achieved level "
                "the child attested."
            )
        stopped = self.outcome in (
            BoundedRunEvent.Outcome.REFUSED,
            BoundedRunEvent.Outcome.FAILED,
        )
        if stopped and self.achieved is not None:
            raise ConfigurationError(
                f"A {self.outcome.value} BoundedRunEvent carries no achieved level; "
                "only a run that reached a level names one."
            )
        tripped = self.outcome is BoundedRunEvent.Outcome.BOUND_TRIPPED
        if tripped and self.bound is None:
            raise ConfigurationError(
                "A BOUND_TRIPPED BoundedRunEvent must name the bound that tripped."
            )
        if not tripped and self.bound is not None:
            raise ConfigurationError(
                f"A {self.outcome.value} BoundedRunEvent carries no bound; "
                "only BOUND_TRIPPED does."
            )


@dataclass(frozen=True)
class JobClaimedEvent(FairlibEvent):
    """Fired when a worker atomically claims a pending job."""

    job_id: str
    worker_id: str
    attempt: int


@dataclass(frozen=True)
class JobReclaimedEvent(FairlibEvent):
    """Fired when an expired claim is returned to pending for another worker."""

    job_id: str
    previous_worker_id: Optional[str]
    attempt: int


@dataclass(frozen=True)
class JobDeadLetterEvent(FairlibEvent):
    """Fired when a job exceeds max_attempts and is marked failed."""

    job_id: str
    attempt: int
    reason: str


@dataclass(frozen=True)
class JobRestartEvent(FairlibEvent):
    """Fired once when a job returns to pending for another attempt."""

    job_id: str
    attempt: int
    reason: str
    backoff_seconds: float


@dataclass(frozen=True)
class JobQuarantinedEvent(FairlibEvent):
    """Fired when a corrupt job file is moved aside so the queue can continue.

    job_id is the file's stem as displayed: on one visible line and bounded
    to 255 characters, so two hostile stems can display alike. path is the
    quarantined file itself, the exact key to the job; the reason note
    beside it names the original file.
    """

    job_id: str
    path: str
    reason: str


@dataclass(frozen=True)
class JobReleasedEvent(FairlibEvent):
    """Fired when a live claim is returned to pending (or dead-lettered on cap)."""

    job_id: str
    worker_id: str
    attempt: int
    error: Optional[str] = None


@dataclass(frozen=True)
class JobCompletedEvent(FairlibEvent):
    """Fired when a claimed job is marked succeeded or failed.

    result is the answer a succeeded run returned, the same value the
    finished JobRecord stores; None on a failed completion.
    """

    job_id: str
    worker_id: Optional[str]
    attempt: int
    succeeded: bool
    error: Optional[str] = None
    result: Optional[str] = None


@dataclass(frozen=True)
class JobParkedEvent(FairlibEvent):
    """Fired when a worker parks its live claim to wait on a person's answers.

    request_count is how many questions the job waits on; the questions
    themselves are on the WAITING record, not on the event.
    """

    job_id: str
    worker_id: str
    attempt: int
    request_count: int


@dataclass(frozen=True)
class JobResumedEvent(FairlibEvent):
    """Fired when resume returns a waiting job to pending with its answers.

    response_count is how many answers resume took; the answers themselves
    are on the pending record, not on the event.
    """

    job_id: str
    attempt: int
    response_count: int


@dataclass(frozen=True)
class CapabilityDeniedEvent(FairlibEvent):
    """Emitted when a capability bag denies a tool, path, host, or model grant.

    A bag denial of a network host is this event (grant_kind="host"), not
    NetworkEgressDeniedEvent; the egress event covers allowlist denials.
    """

    grant_kind: str
    resource: str
    tool_name: str
    reason: str = ""


@dataclass(frozen=True)
class ToolCallPreEvent(FairlibEvent):
    """Fired immediately before a tool is dispatched; exactly one ToolCallPostEvent follows, even on failure.

    Attributes:
        run_id: The id of the executor run the call is dispatched in.
        call_id: The call's id: the Action's own, or the one minted for this
            dispatch of an Action that holds none. The paired post event and
            any retry event of the call carry the same id, so a subscriber
            pairs them by it when calls run at once.
        step: The agent loop step; None when the executor is driven directly.
        tool_name: The tool's registered name.
        tool_input: A defensive copy of the model's own input, fired before
            any authorizer decides on the call, on a retry too; a string,
            dict, or Pydantic model depending on the tool's schema.
        call_index: The call's position within the turn's batch. With tool
            retries enabled the same (step, call_index) can recur; pair with
            ToolCallRetryEvent.retry_attempt to tell attempts apart.
    """

    run_id: str
    call_id: str
    step: Optional[int]
    tool_name: str
    tool_input: object
    call_index: int


@dataclass(frozen=True)
class ToolCallPostEvent(FairlibEvent):
    """Fired immediately after a tool dispatch returns or raises; pairs 1:1 with ToolCallPreEvent.

    A subscriber that wants a tool's result reads output, the typed value,
    never the observation text: the observation is what the model reads,
    and it may be cut to the executor's observation cap.

    Attributes:
        run_id: The id of the executor run, matching the paired pre event.
        call_id: The call's id, matching the paired pre event.
        step: The agent loop step, matching the paired pre event.
        tool_name: The tool's registered name.
        tool_input: A defensive copy of the input that ran
            (ToolCallResult.tool_input): the model's own input when no
            authorizer rewrote it, the rewritten arguments when one did, and
            the model's input for a call that did not run.
        succeeded: True iff the tool returned without raising.
        observation: The result text the executor returned for the call. The
            input screen, a post-tool hook and the action verifier run after
            this event, and each can change the text the session log commits.
        call_index: The call's position within the turn's batch, matching the pre event.
        error: The typed ToolInvocationError when succeeded is False; None otherwise.
        paused: True when the call waits for a person's input
            (ToolCallResult.pause is set). succeeded is then False, which
            means not finished, not failed; the call's re-call is a pair of
            its own.
        output: When succeeded is True, a defensive copy of the ToolOutput the
            call returned (an instance of the tool's output_schema, validated
            in the parent when the call ran in a child) that the observation
            was rendered from, so a subscriber cannot change the value the
            executor returned; None when succeeded is False. The pairing is
            checked at construction.
    """

    run_id: str
    call_id: str
    step: Optional[int]
    tool_name: str
    tool_input: object
    succeeded: bool
    observation: str
    call_index: int
    error: Optional[ToolInvocationError] = None
    paused: bool = False
    output: Optional[ToolOutput] = None

    def __post_init__(self) -> None:
        from fairlib.core.errors import ConfigurationError

        if type(self.paused) is not bool:
            raise ConfigurationError(
                f"ToolCallPostEvent.paused is a bool, not a {type_name(self.paused)}."
            )
        if self.paused and self.succeeded:
            raise ConfigurationError("A paused ToolCallPostEvent has not succeeded.")
        if self.succeeded:
            if not exact_isinstance(self.output, ToolOutput):
                raise ConfigurationError(
                    "A succeeded ToolCallPostEvent carries the call's ToolOutput "
                    f"as output, not a {type_name(self.output)}."
                )
        elif self.output is not None:
            raise ConfigurationError(
                "A failed ToolCallPostEvent carries no output; it carries a "
                f"{type_name(self.output)}."
            )


@dataclass(frozen=True)
class ToolCallRetryEvent(FairlibEvent):
    """Fired when the agent re-dispatches a retryable tool failure.

    Attributes:
        run_id: The id of the executor run the call is retried in.
        call_id: The id of the call being retried, the one its pre and post
            events carry.
        step: The agent loop step for the retried call.
        tool_name: The tool's registered name.
        tool_input: The input being re-dispatched (defensive copy).
        call_index: The call's position within its turn's batch.
        retry_attempt: 1-based retry attempt number for this call.
        max_tool_retries: The agent's configured retry budget.
        retry_after: Clamped server-suggested back-off for this call, when
            present; the round sleeps for the maximum across its pending calls.
    """

    run_id: str
    call_id: str
    step: int
    tool_name: str
    tool_input: object
    call_index: int
    retry_attempt: int
    max_tool_retries: int
    retry_after: Optional[float] = None


@dataclass(frozen=True)
class ModelRetryEvent(FairlibEvent):
    """Fired when ChatModel is about to resend a model call that failed, before its wait.

    Attributes:
        provider: The model's provider.
        model: The model's name.
        retry_attempt: 1-based number of this resend within the call.
        max_retries: The model's configured number of resends.
        kind: The DegradedResponse kind value of the failure being resent.
        delay_seconds: How long the call waits before it goes out again.
    """

    provider: str
    model: str
    retry_attempt: int
    max_retries: int
    kind: str
    delay_seconds: float


@dataclass(frozen=True)
class ScheduledGroup:
    """One scheduling group within a tool batch: a parallel run of read-only calls or a single sequential barrier.

    Attributes:
        side_effect: The side-effect class of the group's first call.
        parallel: True iff the group's members run concurrently.
        tool_names: The tool names in the group, in original call order.
    """

    side_effect: SideEffect
    parallel: bool
    tool_names: tuple[str, ...]


@dataclass(frozen=True)
class ToolBatchScheduledEvent(FairlibEvent):
    """Fired by a bus-bearing executor once per batch dispatch, including retry rounds, before any call runs.

    Attributes:
        batch_size: The number of tool calls in the turn; a retry round's groups may sum to fewer.
        max_parallel_tools: The concurrency ceiling applied to parallel groups.
        groups: The scheduling groups, in execution order.
        step: The agent loop step; None when the executor is driven directly.
    """

    batch_size: int
    max_parallel_tools: int
    groups: tuple[ScheduledGroup, ...]
    step: Optional[int] = None


@dataclass(frozen=True)
class LoopGuardTrippedEvent(FairlibEvent):
    """Fired when SimpleAgent's loop guard trips on a repeated call.

    The guard trips on a call whose tool, input and result equal an earlier
    call of the run, once that call has been made threshold times, and again
    at every later repeat, so each such call has its own event. Every call
    the model asked for counts, a refused one the same as one that ran, and
    the input compared is the model's own, never a hook's or an authorizer's
    rewrite. The result compared is the observation text before the
    post-tool hook and the action verifier.

    While the run goes on, a tripped turn ends with one correction turn
    after its observations, holding one sentence per repeated call, so the
    model reads that the call and its result are not new. The event
    signals, and max_steps is the hard stop. With
    agent.loop_guard.stop_on_trip on, the run raises LoopGuardStoppedError
    right after the first trip's event, and no note is committed.

    Attributes:
        count: The times this call has been made in the run so far, this one
            included; threshold or more.
        threshold: The configured trip threshold,
            agent.loop_guard.repeated_call_threshold or the agent's keyword.
        step: The agent step at which the guard tripped.
    """

    count: int
    threshold: int
    step: int


@dataclass(frozen=True)
class PromptsReloadedEvent(FairlibEvent):
    """Fired after prompt content is hot-reloaded into a running agent."""

    agent_type: str
    agent_role: str
    source_path: str
    content: PromptContent


@dataclass(frozen=True)
class GroundingAppliedEvent(FairlibEvent):
    """Fired when retrieved hits get their markers and reach the model as sources.

    Attributes:
        source_count: How many sources the builder returned.
        markers: The markers assigned, in order (for example [S1], [S2]).
    """

    source_count: int
    markers: tuple[str, ...]


@dataclass(frozen=True)
class CitationVerificationEvent(FairlibEvent):
    """Fired after generated text is checked against a grounded context.

    Attributes:
        citation_count: How many citation spans were extracted.
        verified_count: Citations with status verified.
        not_found_count: Citations with status not_found.
        could_not_check_count: Citations with status could_not_check.
        source_unreachable_count: Citations whose injected source link
            was looked up and does not exist.
        fabrication_rate: not_found / (verified + not_found), or None
            when nothing was checkable. Excludes could_not_check and
            source_unreachable.
    """

    citation_count: int
    verified_count: int
    not_found_count: int
    could_not_check_count: int
    source_unreachable_count: int
    fabrication_rate: Optional[float]


@dataclass(frozen=True)
class ConstrainedDecodingDeclinedEvent(FairlibEvent):
    """Fired when a planner's call takes the text path because the model cannot express its action schema.

    Detection only: the call is still made, on the text path, so a
    consumer can count the calls a route that declares response_schema
    did not constrain. A route that does not declare response_schema
    fires nothing; it has no constrained path to decline.

    Attributes:
        model_name: The model the adapter reports in describe_config.
        provider: The adapter's provider label.
        reason: The model's own reason (response_schema_refusal), bounded.
        step: The agent loop step when known; None otherwise.
    """

    model_name: str
    provider: str
    reason: str
    step: Optional[int] = None


@dataclass(frozen=True)
class AddedNullsRemovedEvent(FairlibEvent):
    """Fired when an adapter removes from a reply the nulls its strict schema dialect added.

    OpenAI strict mode makes every optional field required and nullable; a
    model writes null for one it leaves unset, and the adapter removes that
    key so validation applies the field's default. The reply the call
    returns is the rewritten text; the model wrote null at each path.

    Attributes:
        provider: The adapter's provider label.
        paths: The JSON pointers of the keys removed, in reply order.
    """

    provider: str
    paths: tuple[str, ...]


@dataclass(frozen=True)
class TruncatedFinalAnswerEvent(FairlibEvent):
    """Fired when the agent returns a final answer whose model call stopped on LENGTH.

    Detection only: with the length-retry policy off (the
    limits.agent.length_retry_* settings at 0) the answer is still returned,
    so a consumer can flag or discard it. A planner that reads its answer as
    plain text (a native tool-calling planner's text reply, a line format)
    may return an answer cut mid-sentence. ReActPlanner's answer sits inside
    a JSON object, so a cut inside the answer is a PlannerParseError, which
    PlannerParseErrorEvent reports with truncated True; this event fires for
    it only when the reply was whole and the budget ran out on its end. With
    the policy on the answer is re-planned (a validator rewrite is asked
    again) instead and this event does not fire. An approved validator
    rewrite that stopped the same way fires it too.

    Attributes:
        step: The step at which the final answer was produced; for a
            validator rewrite, the step of the answer it rewrote.
        output: The final answer text, as returned.
        usage: The usage record of the model call that wrote it.
    """

    step: int
    output: str
    usage: Usage


@dataclass(frozen=True)
class UnverifiedCompletionEvent(FairlibEvent):
    """Fired when the agent returns a FinalAnswer after every tool attempt failed.

    Detection only: the answer is still returned, so a consumer can flag or
    discard a result no tool ever produced. A call whose result the input
    screen withheld counts as a failed one, since the model got no result.

    Attributes:
        run_id: The id of the executor run the agent runs in.
        tool_attempts: How many tool calls the run dispatched.
        tool_failures: How many failed; equal to tool_attempts when this fires.
        step: The step at which the final answer was produced.
        output: The final answer text.
    """

    run_id: str
    tool_attempts: int
    tool_failures: int
    step: int
    output: str
