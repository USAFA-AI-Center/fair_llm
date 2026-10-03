"""Typed event payloads emitted on the agent event bus.

Events are frozen dataclasses subclassing FairlibEvent, so a subscriber
cannot mutate what other subscribers see. Verdict, the validator return
type, lives here next to the validator-retry event.
"""

import copy
from dataclasses import dataclass
from enum import Enum
from typing import TYPE_CHECKING, Awaitable, Callable, Optional

from fairlib.core.errors import FairlibError
from fairlib.core.interfaces.tools import SideEffect
from fairlib.core.limits import type_name
from fairlib.core.message import Message, Role, Usage
from fairlib.core.prompts.models import PromptContent
from fairlib.core.sandbox import (
    Bound,
    ComputeBounds,
    IsolationLevel,
    isolation_satisfies,
)

if TYPE_CHECKING:
    from fairlib.core.budget import BudgetScope

__all__ = [
    "ChatTemplateFallbackEvent",
    "ChatTemplateFallbackReason",
    "ActionVerificationEvent",
    "AgentStepEvent",
    "CitationVerificationEvent",
    "GroundingAppliedEvent",
    "BreakerStateChangeEvent",
    "DegradedResponseEvent",
    "FairlibEvent",
    "GuardType",
    "LifecycleHookAction",
    "LifecycleHookEvent",
    "LifecycleHookPoint",
    "LoopGuardTrippedEvent",
    "LeadingJsonRecoveredEvent",
    "MarkdownFenceStrippedEvent",
    "MemorySummarizedEvent",
    "ModelInvocationEvent",
    "ModelInvocationOutcome",
    "ModelRequestEvent",
    "DegenerateOutputTrimmedEvent",
    "PlannerKvFallbackEvent",
    "ToolInputRepairedEvent",
    "ModelStreamChunkEvent",
    "ModelStreamEndEvent",
    "ModelStreamStartEvent",
    "PlannerParseErrorEvent",
    "PromptsReloadedEvent",
    "ResponseRepeatEvent",
    "ScheduledGroup",
    "StreamFinishReason",
    "StreamSource",
    "ReplyFormat",
    "ConstrainedDecodingDeclinedEvent",
    "AddedNullsRemovedEvent",
    "SummarizationReason",
    "ToolBatchScheduledEvent",
    "NetworkEgressDeniedEvent",
    "BudgetExceededEvent",
    "BoundedRunEvent",
    "JobClaimedEvent",
    "JobReclaimedEvent",
    "JobDeadLetterEvent",
    "JobRestartEvent",
    "JobQuarantinedEvent",
    "JobReleasedEvent",
    "JobCompletedEvent",
    "CapabilityDeniedEvent",
    "ToolCallPostEvent",
    "ToolCallPreEvent",
    "ToolCallRetryEvent",
    "TruncatedFinalAnswerEvent",
    "UnverifiedCompletionEvent",
    "Validator",
    "Verdict",
    "defensive_copy",
]


def defensive_copy(value: object) -> object:
    """Deep-copy a payload value so subscribers cannot mutate it; values that cannot be copied pass by reference."""
    try:
        return copy.deepcopy(value)
    except Exception:
        return value


class GuardType(Enum):
    """Which SimpleAgent loop guard tripped; compare against the member, read .value for the string."""

    REPEAT_SIGNATURE = "repeat_signature"
    CONSECUTIVE_ERROR = "consecutive_error"


class SummarizationReason(Enum):
    """Why a MemorySummarizedEvent fired."""

    MAX_HISTORY_LENGTH_EXCEEDED = "max_history_length_exceeded"
    ADAPTER_FAILURE_FALLBACK = "adapter_failure_fallback"
    CAPABILITY_DENIED = "capability_denied"
    TOKEN_BUDGET_EXCEEDED = "token_budget_exceeded"
    CHEAP_PASS_SUFFICIENT = "cheap_pass_sufficient"
    PINNED_OBSERVATION_SNIPPED = "pinned_observation_snipped"
    PLUGIN_DEGRADED = "plugin_degraded"


class LifecycleHookPoint(Enum):
    """Which lifecycle transition a hook ran on."""

    PRE_MODEL = "pre_model"
    PRE_TOOL = "pre_tool"
    POST_TOOL = "post_tool"


class LifecycleHookAction(Enum):
    """What a lifecycle hook decided to do."""

    PROCEED = "proceed"
    MODIFY = "modify"
    VETO = "veto"


@dataclass(frozen=True)
class FairlibEvent:
    """Marker base class for event payloads; dispatch is by exact type, so events are leaf types."""


@dataclass(frozen=True)
class MemorySummarizedEvent(FairlibEvent):
    """One summarization pass: the messages dropped, the messages kept, and the summary."""

    dropped: tuple[Message, ...]
    kept: tuple[Message, ...]
    summary: Message
    reason: SummarizationReason = SummarizationReason.MAX_HISTORY_LENGTH_EXCEEDED


@dataclass(frozen=True)
class Verdict:
    """The return type of a validator handed to SimpleAgent.arun(validator=).

    Construct with Verdict.approve() or Verdict.reject(feedback). Feedback is
    empty when approved; on reject it is fed back to the model on retry, so
    actionable feedback is recommended.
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


# The validator contract handed to SimpleAgent.arun.
Validator = Callable[[str], Awaitable[Verdict]]


@dataclass(frozen=True)
class ResponseRepeatEvent(FairlibEvent):
    """Fired when two consecutive validator-retry responses exceed the similarity threshold.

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
    """Fired after a post-action verification check runs.

    Attributes:
        step: Agent loop step when verification ran.
        tool_name: Tool whose observation was verified.
        passed: True when the verifier approved the observation.
        feedback: Verifier feedback when passed is False (truncated).
        call_id: Tool call id when known; distinguishes duplicate tool names in a batch.
    """

    step: int
    tool_name: str
    passed: bool
    feedback: str
    call_id: Optional[str] = None


@dataclass(frozen=True)
class LifecycleHookEvent(FairlibEvent):
    """Fired after a lifecycle hook runs.

    Attributes:
        step: Agent loop step when the hook ran.
        hook_point: Which lifecycle transition was intercepted.
        action: Whether the hook proceeded, modified, or vetoed.
        reason: Optional explanation from the hook.
        tool_name: Tool involved on pre_tool and post_tool hooks.
        call_id: Provider call id on tool transitions, when known.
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
        history_length: Messages in memory when the step begins.
    """

    step: int
    max_steps: int
    history_length: int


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
        missing_labels: The wire-format labels the planner found the
            response omitted, in contract order; empty when the planner
            made no line-level diagnosis.
    """

    attempt: int
    raw_output: Optional[str]
    will_retry: bool
    step: Optional[int] = None
    truncated: bool = False
    retry_max_tokens: Optional[int] = None
    missing_labels: tuple[str, ...] = ()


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
class DegenerateOutputTrimmedEvent(FairlibEvent):
    """Fired when a planner parse succeeds only after degenerate trim.

    Attributes:
        provider: Short adapter or provider label.
        original_length: Character length of the raw completion.
        retained_length: Character length after trim.
        original_text: Raw completion text (truncated for event fan-out).
    """

    provider: str
    original_length: int
    retained_length: int
    original_text: str


@dataclass(frozen=True)
class MarkdownFenceStrippedEvent(FairlibEvent):
    """Fired when planner parsing unwrapped a markdown code fence, so the rescue stays visible in monitoring.

    Attributes:
        provider: Short adapter or provider label.
        original_length: Character length of the raw completion.
        retained_length: Character length after unwrapping.
        original_text: Raw completion text (truncated for event fan-out).
    """

    provider: str
    original_length: int
    retained_length: int
    original_text: str


@dataclass(frozen=True)
class LeadingJsonRecoveredEvent(FairlibEvent):
    """Fired when a planner kept only the first JSON value and discarded trailing text.

    Attributes:
        provider: Short adapter or provider label.
        original_length: Character length of the raw completion.
        retained_length: Character length of the text used for the parse.
        original_text: Raw completion text (truncated for event fan-out).
    """

    provider: str
    original_length: int
    retained_length: int
    original_text: str


@dataclass(frozen=True)
class ToolInputRepairedEvent(FairlibEvent):
    """Fired when a text planner read tool_input written as field=value pairs into a dict.

    The text was field=value or field: value pairs (space, comma or newline
    separated) naming the tool's declared fields.

    Attributes:
        provider: Short adapter or provider label.
        tool_name: Tool whose input was read.
        original_text: Raw tool_input string before it was read (truncated).
        repaired_text: JSON serialization of the dict it was read into (truncated).
    """

    provider: str
    tool_name: str
    original_text: str
    repaired_text: str


@dataclass(frozen=True)
class PlannerKvFallbackEvent(FairlibEvent):
    """Fired when ReActPlanner accepted SimpleReAct-style key-value text after JSON parsing failed.

    Attributes:
        provider: Short adapter or provider label.
        original_length: Character length of the raw completion.
        tool_name: Parsed tool_name from the KV block.
        original_text: Raw completion text (truncated for event fan-out).
    """

    provider: str
    original_length: int
    tool_name: str
    original_text: str


@dataclass(frozen=True)
class BreakerStateChangeEvent(FairlibEvent):
    """Fired on a circuit-breaker state transition when breakers are enabled.

    Attributes:
        provider: Short adapter name.
        old_state: Previous BreakerState value string.
        new_state: New BreakerState value string.
        failure_count: Failures in the rolling window at transition time.
    """

    provider: str
    old_state: str
    new_state: str
    failure_count: int


class StreamSource(Enum):
    """Which model call produced a stream.

    PLANNER streams carry the planner's raw wire format and need a format
    filter such as KVFinalAnswerStreamFilter; VALIDATOR_REWRITE streams are
    plain answer text and must not be filtered.
    """

    PLANNER = "planner"
    VALIDATOR_REWRITE = "validator_rewrite"


class ReplyFormat(Enum):
    """The wire format a planner's model call is asked to write.

    The planner that opens a PLANNER stream states it on the start event,
    so a consumer chooses the stream filter for that stream from the event
    (final_answer_stream_filter) rather than from the planner's class.
    KEY_VALUE: the Thought / Action / tool_name / tool_input lines.
    JSON_ACTION: one JSON object holding a thought and the action, or the
    actions, the planner parses.
    """

    KEY_VALUE = "key_value"
    JSON_ACTION = "json_action"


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
    """A model call began streaming; exactly one ModelStreamEndEvent with the same stream_id follows.

    Attributes:
        stream_id: Process-unique id shared by every event of this stream.
            A step can carry several streams, so group by stream_id.
        source: Which model call produced the stream.
        step: The agent loop step when known; None otherwise.
        simulated: True when the adapter does not stream and the buffered
            response is replayed as a single chunk.
        model_name: The model the adapter reports in describe_config, when
            a bus observes the stream; None otherwise.
        provider: The adapter's provider label, alike.
        request_digest: Hex digest of the request messages, equal to the
            stream's ModelRequestEvent digest, alike.
        reply_format: The wire format the call asked for, stated by the
            planner that opened the stream; None for a stream whose
            producer states none (every VALIDATOR_REWRITE stream).
    """

    stream_id: int
    source: StreamSource
    step: Optional[int] = None
    simulated: bool = False
    model_name: Optional[str] = None
    provider: Optional[str] = None
    request_digest: Optional[str] = None
    reply_format: Optional[ReplyFormat] = None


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
class ModelStreamEndEvent(FairlibEvent):
    """A model stream terminated; carries counts, not content.

    Attributes:
        stream_id: The stream that ended.
        source: Which model call produced the stream.
        finish_reason: How the stream terminated.
        chunk_count: Number of chunk events emitted.
        total_chars: Length of the accumulated text; 0 unless COMPLETED.
        step: The agent loop step when known; None otherwise.
        simulated: Mirrors the start event's flag.
        usage: The provider usage record when the stream's final chunk
            (or the replayed reply, when simulated) carried one, or the
            billed reply's usage a DEGRADED stream's failure carries
            (DegradedResponse.usage); None for a stream that reports no
            usage or did not complete otherwise.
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
    simulated: bool = False
    usage: Optional[Usage] = None
    model_name: Optional[str] = None
    provider: Optional[str] = None
    request_digest: Optional[str] = None


class ModelInvocationOutcome(Enum):
    """How a one-shot model call ended.

    COMPLETED: the adapter returned a reply. FAILED: an exception left the
    adapter; error_type on the event names its type.
    """

    COMPLETED = "completed"
    FAILED = "failed"


@dataclass(frozen=True)
class ModelInvocationEvent(FairlibEvent):
    """One one-shot model call (invoke or ainvoke) finished; carries accounting, never content.

    Every adapter emits exactly one of these per one-shot provider call,
    wherever the call started: a planner turn, a validator rewrite, a
    summarizer, a direct call, or the replay behind a simulated stream.
    The request is represented by a digest so a subscriber can correlate
    calls without seeing what was sent. The event names the model, not the
    agent or pipeline stage that called it: it reaches every bus bound to
    the adapter instance at the time (an agent binds its bus for its run),
    so two runs in progress on one shared model both see it, and a
    subscriber that needs per-stage attribution binds one adapter per stage.

    Attributes:
        model_name: The model the adapter reports in describe_config.
        provider: The adapter's provider label (the MAL boundary string).
        duration_ms: Wall-clock milliseconds fairlib measured around the
            adapter's transport call, retries included. Distinct from
            usage.total_duration_ms, which is the provider's own figure.
        outcome: COMPLETED or FAILED.
        request_digest: Hex digest of the request messages.
        message_count: Number of messages in the request.
        usage: The reply's provider usage record; None when the provider
            reports none, and on a failure unless it carries the usage of a
            reply the provider billed (DegradedResponse.usage).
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
    """One request an adapter built for its provider, published before it is sent.

    Every adapter publishes exactly one of these per call it sends (a
    one-shot call or a stream), after it has turned fairlib's messages into
    the provider's payload. It carries the order of roles as the provider
    receives them, in fairlib's Role vocabulary (system, user, assistant,
    tool): a provider's own name for a role is mapped back (Gemini's model
    is assistant), a system instruction the provider takes outside its
    message list counts as one leading system turn, and a message the
    adapter folded into another does not appear. request_digest equals the
    ModelInvocationEvent digest of the same one-shot call, so a subscriber
    joins the two.

    rendered is the exact text a local model reads, filled only when the
    adapter was constructed with capture_rendered_prompt=True (off by
    default: the text carries tool output and user data to every
    subscriber and to any trace export); it is bounded by
    limits.mal.max_rendered_prompt_chars (0 = unlimited). A remote API
    adapter never fills it. Under capture it is None when the render was
    unavailable (an Ollama server that refused or could not answer the
    render request), and the adapter logs why; OllamaAdapter's render round
    trip is part of the call's ModelInvocationEvent duration.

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

    HuggingFaceAdapter emits one per call it sends when the tokenizer has
    no chat template, so the fallback is observable rather than silent; a
    tokenizer whose template refuses the conversation raises
    ConfigurationError instead and emits nothing. The transcript gives the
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
class BudgetExceededEvent(FairlibEvent):
    """Fired the first time a spend or EXTERNAL tool-call ceiling is crossed.

    Attributes:
        scope: BudgetScope member naming the crossed ceiling.
        limit: The configured ceiling.
        observed: Spend or call count already recorded.
        estimate: Estimated additional cost of the refused call, or None for
            hard EXTERNAL call counts.
    """

    scope: "BudgetScope"
    limit: float
    observed: float
    estimate: Optional[float] = None


@dataclass(frozen=True)
class BoundedRunEvent(FairlibEvent):
    """One bounded run ended: it completed, raised, tripped a bound, was refused, or failed.

    A security manager that holds a bus emits exactly one of these per
    bounded run it accepted, on the caller's side of the process boundary,
    whatever asked for the run; a manager with no bus bound emits nothing.
    A request the manager refuses to accept at all, because
    its bounds cannot be computed or an argument has the wrong type, raises
    ConfigurationError before a run exists and emits nothing. The event
    names the entry point and never carries its arguments or its result.

    Attributes:
        entry_point: The package.module:function string the run named.
        required: The isolation level the caller required of the run.
        achieved: The level the child attested in its handshake, which
            satisfies required; None when the run produced no result
            (refused, a tripped bound, or a failed child), because the
            parent then holds no attested level it trusts. A COMPLETED or
            RAISED run always names it.
        bounds: The effective bounds the run was held to, after the
            per-call value was clamped to the settings ceiling.
        outcome: How the run ended.
        duration_seconds: Wall-clock seconds from spawn to the end of the
            run; 0.0 for a refused run, whose entry point never ran: refused
            before any child was spawned, by an isolated child that could
            not confine itself, or by a task scope that did not start.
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

        COMPLETED: the entry point returned. RAISED: the entry point
        raised inside the child. BOUND_TRIPPED: a resource bound stopped
        the run. REFUSED: the run was refused before its entry point was
        called. FAILED: the child failed for a reason that is neither a
        bound nor a refusal; it could not be spawned, it died, or its reply
        was missing, malformed or over its cap (a SandboxWorkerError).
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
        if not ran and self.achieved is not None:
            raise ConfigurationError(
                f"A {self.outcome.value} BoundedRunEvent carries no achieved level; "
                "only a run that produced a result names one."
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
    """Fired when a corrupt job file is moved aside so the queue can continue."""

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
        step: The agent loop step; None when the executor is driven directly.
        tool_name: The tool's registered name.
        tool_input: A defensive copy of the planner's input; a string, dict,
            or Pydantic model depending on the tool's schema.
        call_index: The call's position within the turn's batch. With tool
            retries enabled the same (step, call_index) can recur; pair with
            ToolCallRetryEvent.retry_attempt to tell attempts apart.
    """

    step: Optional[int]
    tool_name: str
    tool_input: object
    call_index: int


@dataclass(frozen=True)
class ToolCallPostEvent(FairlibEvent):
    """Fired immediately after a tool dispatch returns or raises; pairs 1:1 with ToolCallPreEvent.

    When a batch dispatch itself fails before per-call results exist, every
    pre event is closed with a failed post whose observation carries the
    dispatch failure text and whose error is None.

    Attributes:
        step: The agent loop step, matching the paired pre event.
        tool_name: The tool's registered name.
        tool_input: The same input passed to the paired pre event.
        succeeded: True iff the tool returned without raising.
        observation: The result text the memory commit wraps for the next planner step.
        call_index: The call's position within the turn's batch, matching the pre event.
        error: The typed ToolInvocationError when succeeded is False; None otherwise.
    """

    step: Optional[int]
    tool_name: str
    tool_input: object
    succeeded: bool
    observation: str
    call_index: int
    error: Optional[FairlibError] = None


@dataclass(frozen=True)
class ToolCallRetryEvent(FairlibEvent):
    """Fired when the agent re-dispatches a retryable tool failure.

    Attributes:
        step: The agent loop step for the retried call.
        tool_name: The tool's registered name.
        tool_input: The input being re-dispatched (defensive copy).
        call_index: The call's position within its turn's batch.
        retry_attempt: 1-based retry attempt number for this call.
        max_tool_retries: The agent's configured retry budget.
        retry_after: Clamped server-suggested back-off for this call, when
            present; the round sleeps for the maximum across its pending calls.
    """

    step: int
    tool_name: str
    tool_input: object
    call_index: int
    retry_attempt: int
    max_tool_retries: int
    retry_after: Optional[float] = None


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
    """Fired when a SimpleAgent loop guard crosses its threshold; detection only, max_steps is the hard stop.

    Attributes:
        guard_type: REPEAT_SIGNATURE for repeated identical tool calls,
            CONSECUTIVE_ERROR for repeated tool failures.
        count: The count at the moment the guard tripped, equal to threshold.
        threshold: The configured trip threshold.
        step: The agent step at which the guard tripped.
    """

    guard_type: GuardType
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
    """Fired when retrieved hits are numbered and injected as cite-only context.

    Attributes:
        source_count: How many sources were numbered.
        markers: The markers assigned, in order (for example S1, S2).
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
    limits.agent.length_retry_* settings at 0) the answer the output budget
    cut off is still returned, so a consumer can flag or discard an answer
    that may end mid-sentence. With the policy on the answer is re-planned
    (a validator rewrite is asked again) instead and this event does not
    fire. An approved validator rewrite cut off the same way fires it too.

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
    discard a result no tool ever produced.

    Attributes:
        tool_attempts: How many tool calls the run dispatched.
        tool_failures: How many failed; equal to tool_attempts when this fires.
        step: The step at which the final answer was produced.
        output: The final answer text.
    """

    tool_attempts: int
    tool_failures: int
    step: int
    output: str
