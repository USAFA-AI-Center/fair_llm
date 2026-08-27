"""
Typed event payloads.

Events are frozen dataclasses inheriting from FairlibEvent. Subscribers
receive a value type they cannot mutate, so a misbehaving subscriber
cannot affect what other subscribers see or what the framework does on
subsequent calls. The bus that carries these events lives in
fairlib.core.event_bus; the abstract contract is in
fairlib.core.interfaces.event_bus.

Verdict is the one non-event value type that lives here too. It is the
return type from validators handed to SimpleAgent.arun via the optional
validator= kwarg; keeping it next to ResponseRepeatEvent (the event
arun emits on validator retries) avoids a separate one-class module and
keeps the validation surface in a single import location.
"""

import copy
from dataclasses import dataclass
from enum import Enum
from typing import Awaitable, Callable, Optional

from fairlib.core.errors import FairlibError
from fairlib.core.interfaces.tools import SideEffect
from fairlib.core.message import Message
from fairlib.core.prompts.models import PromptContent

__all__ = [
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
    "SummarizationReason",
    "ToolBatchScheduledEvent",
    "NetworkEgressDeniedEvent",
    "ToolCallPostEvent",
    "ToolCallPreEvent",
    "UnverifiedCompletionEvent",
    "Validator",
    "Verdict",
    "defensive_copy",
]


def defensive_copy(value: object) -> object:
    """Deep-copy a value for an event or hook-context payload, best effort.

    Event payloads and hook contexts carry copies so a subscriber or hook
    cannot mutate the value being dispatched. A value that cannot be
    deep-copied (e.g. a model carrying a lock or socket) is passed by
    reference instead: an audit copy failure must never abort a run or
    raise across the batch boundary and orphan sibling calls in the same
    gather.
    """
    try:
        return copy.deepcopy(value)
    except Exception:
        return value


class GuardType(str, Enum):
    """Identifies which SimpleAgent loop guard tripped.

    Subclasses str so a LoopGuardTrippedEvent.guard_type compares equal
    to its plain string value.
    """

    REPEAT_SIGNATURE = "repeat_signature"
    CONSECUTIVE_ERROR = "consecutive_error"


class SummarizationReason(str, Enum):
    """Why a MemorySummarizedEvent fired."""

    MAX_HISTORY_LENGTH_EXCEEDED = "max_history_length_exceeded"
    ADAPTER_FAILURE_FALLBACK = "adapter_failure_fallback"
    TOKEN_BUDGET_EXCEEDED = "token_budget_exceeded"
    CHEAP_PASS_SUFFICIENT = "cheap_pass_sufficient"
    PINNED_OBSERVATION_SNIPPED = "pinned_observation_snipped"
    PLUGIN_DEGRADED = "plugin_degraded"


class LifecycleHookPoint(str, Enum):
    """Which lifecycle transition a hook ran on."""

    PRE_MODEL = "pre_model"
    PRE_TOOL = "pre_tool"
    POST_TOOL = "post_tool"


class LifecycleHookAction(str, Enum):
    """What a lifecycle hook decided to do."""

    PROCEED = "proceed"
    MODIFY = "modify"
    VETO = "veto"


@dataclass(frozen=True)
class FairlibEvent:
    """Base class for typed event payloads emitted on the agent event bus.

    Marker class - carries no fields. Concrete events are frozen
    dataclasses subclassing FairlibEvent that declare their own payload
    fields. The base exists so the bus can type-check what it accepts
    and so future cross-cutting concerns (timestamps, monotonic
    counters) have one place to live without changing every subclass.

    Inheritance is intentionally shallow - events are leaf types, not
    a hierarchy. Dispatch is by exact type; a subscriber to a parent
    event does not receive subclass events.
    """


@dataclass(frozen=True)
class MemorySummarizedEvent(FairlibEvent):
    """Payload describing a single summarization pass on a memory implementation."""

    dropped: tuple[Message, ...]
    kept: tuple[Message, ...]
    summary: Message
    reason: SummarizationReason = SummarizationReason.MAX_HISTORY_LENGTH_EXCEEDED


@dataclass(frozen=True)
class Verdict:
    """The return type from a validator handed to SimpleAgent.arun(validator=).

    Boolean-discriminated frozen value. Construct via the factory
    classmethods Verdict.approve() and Verdict.reject(feedback) rather
    than the raw constructor; the factories make consumer code read like
    prose and document the contract.

    feedback is empty when approved=True. On reject, providing actionable
    feedback is recommended but not required - Verdict.reject("") is
    valid for validators that intentionally decline to explain. The
    framework still wraps an empty-feedback rejection in its standard
    corrective system message and retries; the LLM is given less to work
    with, which is the validator author's choice.

    Frozen so a subscriber that captures a Verdict cannot mutate it to
    affect later checks or framework state.
    """

    approved: bool
    feedback: str = ""

    @classmethod
    def approve(cls) -> "Verdict":
        """Construct an approved verdict. Approved verdicts carry no feedback."""
        return cls(approved=True, feedback="")

    @classmethod
    def reject(cls, feedback: str = "") -> "Verdict":
        """Construct a rejected verdict.

        feedback should describe why the response was rejected so the
        agent's retry attempt has actionable context. Empty feedback is
        permitted but discouraged.
        """
        return cls(approved=False, feedback=feedback)


# Public type alias for the validator contract handed to SimpleAgent.arun.
Validator = Callable[[str], Awaitable[Verdict]]


@dataclass(frozen=True)
class ResponseRepeatEvent(FairlibEvent):
    """Payload fired when arun() detects two consecutive responses across
    validator retries above the configured similarity threshold.

    Detection-only: the framework does not abort the loop when this fires.
    Consumers decide what to do with it - typical handling is to record the
    event in the per-turn trace so a downstream telemetry layer can flag
    sessions where the agent is stuck producing near-duplicate output.

    previous and current carry verbatim model output, which may include
    session content. A subscriber that forwards them outside a trusted
    boundary should treat them as potentially sensitive.

    Attributes:
        previous: The earlier response.
        current: The just-produced response that triggered the detection.
        similarity: difflib.SequenceMatcher(None, previous, current).ratio(),
            in the closed interval [0.0, 1.0].
        threshold: The similarity_threshold passed to arun(), carried so
            subscribers know how the comparison was made.
        attempt: Which retry attempt produced current. attempt=2 means the
            duplicate appeared on the first retry after the original
            response.
    """

    previous: str
    current: str
    similarity: float
    threshold: float
    attempt: int


@dataclass(frozen=True)
class ActionVerificationEvent(FairlibEvent):
    """Payload fired after a post-action verification check runs.

    Attributes:
        step: Agent loop step when verification ran.
        tool_name: Tool whose observation was verified.
        passed: True when the verifier approved the observation.
        feedback: Verifier feedback when passed is False (truncated).
        call_id: Provider/tool call id for the verified outcome, when
            known. Distinguishes duplicate tool names in a batch turn.
    """

    step: int
    tool_name: str
    passed: bool
    feedback: str
    call_id: Optional[str] = None


@dataclass(frozen=True)
class LifecycleHookEvent(FairlibEvent):
    """Payload fired after a lifecycle hook runs.

    Attributes:
        step: Agent loop step when the hook ran.
        hook_point: Which lifecycle transition was intercepted.
        action: Whether the hook proceeded, modified, or vetoed.
        reason: Optional human-readable explanation from the hook.
        tool_name: Tool involved when hook_point is pre_tool or post_tool.
        call_id: Provider call id when the hook ran on a tool transition.
        batch_index: Index of the call within a multi-action turn batch.
            None for pre-model hooks; 0 for single-action turns.
        original_value: Pre-hook value (request, tool_input, or observation),
            truncated for audit storage.
        modified_value: Post-hook replacement when action is MODIFY,
            truncated for audit storage.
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
    """Payload fired once at the start of every iteration of the agent's
    ReAct loop.

    Carries the loop's position so a subscriber can build a per-turn
    trace without inspecting framework internals. Fires before the
    planner is invoked for the step, so consumers see every step the
    agent attempts - including the step that ultimately raises
    PlannerParseError or yields a FinalAnswer.

    Attributes:
        step: Zero-indexed position within the loop. step=0 is the
            first step, step=max_steps-1 is the last possible step.
        max_steps: The configured ceiling for this run. Carried so
            subscribers know how close to exhaustion the agent is
            without reading SimpleAgent state.
        history_length: Number of messages in memory at the moment the
            step begins, after any prior step's commits have settled.
    """

    step: int
    max_steps: int
    history_length: int


@dataclass(frozen=True)
class PlannerParseErrorEvent(FairlibEvent):
    """Payload fired when the planner raises PlannerParseError inside the
    agent loop.

    Fires for every parse failure, including the framework's automatic
    single-retry attempt. Consumers should not treat this as a terminal
    signal - read will_retry to know whether the framework will retry
    once more with a corrective system message or propagate the typed
    error to the caller.

    Attributes:
        attempt: 1 on the first consecutive parse failure of this turn,
            2 on the second. The framework propagates on attempt=2;
            consumers see both attempts.
        raw_output: The unparsed planner output preserved on the
            exception, if any. None when the raiser did not pass one.
            Truncated to a bounded length before the event is built; may
            still contain verbatim model output (including system or user
            context that triggered the parse failure), so a subscriber
            that forwards it to external telemetry should treat it as
            potentially sensitive.
        will_retry: True when the framework will reprompt with a
            corrective system message and run the planner again; False
            when this attempt was terminal and the typed
            PlannerParseError is about to propagate to the caller.
        step: The agent loop step the failed plan call belongs to, so
            TraceRecorder buckets the parse error under its causal step.
            None when the emitter runs outside an agent loop.
    """

    attempt: int
    raw_output: Optional[str]
    will_retry: bool
    step: Optional[int] = None


@dataclass(frozen=True)
class DegradedResponseEvent(FairlibEvent):
    """Payload fired when an LLM call inside the agent raises DegradedResponse.

    Emitted at the agent's LLM call sites before the typed exception
    propagates to the caller, so telemetry and monitoring see every
    provider degradation as an event - the "no silent fallbacks" half of
    the degraded-response contract that catching alone does not provide.
    The exception still propagates; this event is observability, not
    control flow.

    Attributes:
        kind: The DegradedResponse.Kind classification value (its string
            form, e.g. "rate_limit"), so subscribers do not need to
            import the errors module to route on it.
        provider: Short adapter name that raised (e.g. "openai"), when
            the adapter supplied one.
        retryable: Whether resending the same call unchanged may succeed.
        should_compress: Whether the caller should compress the context
            and retry.
        retry_after: Server-suggested back-off in seconds, when provided.
        status_code: The HTTP status behind the failure, when available.
        message: The exception message. May contain provider error text;
            treat as potentially sensitive when forwarding to external
            telemetry.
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
    """Payload fired when a planner parse succeeds only after degenerate trim.

    Attributes:
        provider: Short adapter or provider label (e.g. ollama).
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
    """Payload fired when planner parsing unwrapped a markdown code fence.

    The model was instructed not to fence its JSON; unwrapping rescues the
    turn, and this event keeps the intervention visible so a model that
    fences every response surfaces in monitoring instead of silently
    depending on the rewrite.

    Attributes:
        provider: Short adapter or provider label (e.g. huggingface).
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
    """Payload fired when a planner kept only the first JSON value.

    Role-prefix strip, leading-fence unwrap, or raw_decode that discards a
    trailing sibling object / prose must stay visible so a failed run is
    reproducible from the event stream.

    Attributes:
        provider: Short adapter or provider label (e.g. ollama).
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
    """Payload fired when comma-KV tool_input text was rewritten to a dict.

    Attributes:
        provider: Short adapter or provider label (e.g. ollama).
        tool_name: Tool whose input was repaired (may be empty when unknown).
        original_text: Raw tool_input string before repair (truncated).
        repaired_text: JSON serialization of the repaired dict (truncated).
    """

    provider: str
    tool_name: str
    original_text: str
    repaired_text: str


@dataclass(frozen=True)
class PlannerKvFallbackEvent(FairlibEvent):
    """Payload fired when ReActPlanner accepted SimpleReAct-style KV text.

    Accepting a different wire format after JSON failure is a contract drift
    signal; consumers monitoring format compliance need a typed event, not
    only a log line.

    Attributes:
        provider: Short adapter or provider label (e.g. ollama).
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
    """Payload for optional circuit-breaker observability.

    SimpleAgent wires the agent event bus into MAL adapters via bind_event_bus
    so subscribers receive transitions when breakers are enabled.

    Attributes:
        provider: Short adapter name (e.g. openai).
        old_state: Previous BreakerState value string.
        new_state: New BreakerState value string.
        failure_count: Failures in the rolling window at transition time.
    """

    provider: str
    old_state: str
    new_state: str
    failure_count: int


class StreamSource(str, Enum):
    """Which model call produced a stream of ModelStream events.

    Consumers must route streams by source: PLANNER streams carry the
    planner's raw wire format (Thought and Action scaffolding included),
    which a chat surface passes through a format filter such as
    KVFinalAnswerStreamFilter; VALIDATOR_REWRITE streams are already
    plain answer text and must NOT be passed through a format filter -
    filter one and it yields nothing.

    Subclasses str so a subscriber can compare against the plain string
    value, matching the GuardType pattern.
    """

    PLANNER = "planner"
    VALIDATOR_REWRITE = "validator_rewrite"


class StreamFinishReason(str, Enum):
    """How a model stream terminated.

    COMPLETED: the stream was consumed to exhaustion; the accumulated
        text went on to the normal parse or return path.
    DEGRADED: the adapter raised DegradedResponse mid-stream; the
        partial accumulation was discarded and the typed error
        propagated to the caller.
    CANCELLED: asyncio cancellation reached the consuming loop (for
        example the user interrupted the run); the cancellation
        propagated after the end event was emitted.
    ERROR: any other exception escaped mid-stream. Emitted so a start
        event is never left dangling; the exception propagates unwrapped.
    """

    COMPLETED = "completed"
    DEGRADED = "degraded"
    CANCELLED = "cancelled"
    ERROR = "error"


@dataclass(frozen=True)
class ModelStreamStartEvent(FairlibEvent):
    """A model call began streaming and chunk events may follow.

    Emitted once per stream, after the first chunk attempt resolves
    whether the adapter streams natively or the framework is replaying
    a buffered completion. Every start is followed by exactly one
    ModelStreamEndEvent with the same stream_id. A model call that
    fails before its first chunk emits neither start nor end - the
    stream never opened.

    Attributes:
        stream_id: Process-unique monotonically increasing id shared by
            every event of this stream. The correlation key: a step can
            legitimately carry several streams (a parse-error retry
            re-invokes the planner within the same step), so subscribers
            must group by stream_id, never by arrival order.
        source: Which model call produced the stream.
        step: The agent loop step when known; None when the model call
            happens outside a loop step (the validator rewrite) or the
            planner is driven directly.
        simulated: True when the adapter does not stream (astream raised
            NotImplementedError before the first chunk) and the full
            buffered response is replayed as a single chunk event. The
            consumption mode is preserved and the event stream says so.
    """

    stream_id: int
    source: StreamSource
    step: Optional[int] = None
    simulated: bool = False


@dataclass(frozen=True)
class ModelStreamChunkEvent(FairlibEvent):
    """One incremental text DELTA of a streaming model call - never
    cumulative: concatenating chunk texts in chunk_index order
    reconstructs the response seen by the parser.

    Subscribers run synchronously on the model-consumption hot path:
    a callback that blocks (network writes, disk flushes) stalls token
    consumption and can trip an adapter's per-chunk liveness deadline.
    Enqueue and return; do I/O elsewhere. Empty and non-text deltas are
    skipped, so chunk_index stays contiguous over emitted events. All
    fields are immutable values; no defensive copy is taken.

    Attributes:
        stream_id: The stream this delta belongs to.
        source: Which model call produced the stream.
        text: The incremental delta, always non-empty.
        chunk_index: 0-based position within this stream_id, contiguous.
        step: The agent loop step when known; None otherwise.
    """

    stream_id: int
    source: StreamSource
    text: str
    chunk_index: int
    step: Optional[int] = None


@dataclass(frozen=True)
class ModelStreamEndEvent(FairlibEvent):
    """A model stream terminated; exactly one per start, same stream_id.

    Carries counts, not content: trace consumers get stream accounting
    without duplicating model output (chunk events are deliberately
    excluded from the structured trace).

    Attributes:
        stream_id: The stream that ended.
        source: Which model call produced the stream.
        finish_reason: How the stream terminated.
        chunk_count: Number of chunk events actually emitted (empty and
            non-text deltas are skipped and not counted).
        total_chars: Length of the accumulated text handed to the parse
            or return path; 0 unless finish_reason is COMPLETED.
        step: The agent loop step when known; None otherwise.
        simulated: Mirrors the start event's simulated flag.
    """

    stream_id: int
    source: StreamSource
    finish_reason: StreamFinishReason
    chunk_count: int
    total_chars: int
    step: Optional[int] = None
    simulated: bool = False


@dataclass(frozen=True)
class NetworkEgressDeniedEvent(FairlibEvent):
    """Emitted when the executor or security manager denies network egress."""

    tool_name: str
    host: Optional[str] = None
    port: Optional[int] = None
    reason: str = ""


@dataclass(frozen=True)
class ToolCallPreEvent(FairlibEvent):
    """Payload fired immediately before a tool is dispatched.

    Pairs with ToolCallPostEvent - every pre is followed by exactly
    one post on the same (tool_name, tool_input). The pairing holds
    even when the tool raises; the post event carries the failure.

    Attributes:
        step: The agent loop step this tool call belongs to, on every
            emission - single-call and batch dispatch alike. None means
            the executor was driven directly, outside any agent loop.
        tool_name: The tool's registered name in the executor.
        tool_input: The input the planner produced for this call. The
            field type is intentionally permissive: planners may emit
            strings, dicts, or Pydantic models depending on the tool's
            input schema. Subscribers that need a specific shape should
            isinstance-check before unpacking. The framework hands the
            event a defensive deep copy, so a subscriber that mutates a
            mutable input in place cannot change the input the tool is
            actually dispatched with, nor the loop-guard signature.
        call_index: The call's position within its turn's batch, in
            original call order. Emitters must stamp it explicitly;
            together (step, call_index) addresses a call uniquely within
            a run when max_tool_retries is 0. When max_tool_retries > 0,
            the same (step, call_index) may appear on multiple dispatch
            attempts; pair with ToolCallRetryEvent.retry_attempt to
            disambiguate retries from the initial call.
    """

    step: Optional[int]
    tool_name: str
    tool_input: object
    call_index: int


@dataclass(frozen=True)
class ToolCallPostEvent(FairlibEvent):
    """Payload fired immediately after a tool dispatch returns or
    raises.

    Pairs 1:1 with ToolCallPreEvent. On success, succeeded=True and
    error=None. On failure, succeeded=False and error carries the
    typed ToolInvocationError (wrapped from any untyped raise the
    executor surfaced). The observation string is the result text the
    agent feeds back to the planner on the next step - same content
    for both success and failure paths; the planner's memory commit
    then wraps it with the Observation: marker and any planner tag.

    One exception to both rules: when a batch dispatch itself fails
    before per-call results exist (a broken executor raised, or
    returned a misaligned result list), the agent closes every pre
    event with a failed post whose observation carries the dispatch
    failure text and whose error is None - no per-call typed error
    ever existed, and the turn raises instead of committing to memory.

    Attributes:
        step: The agent loop step this tool call belongs to, matching the
            paired ToolCallPreEvent. None means a direct executor drive
            outside any agent loop.
        tool_name: The tool's registered name. On wrapped failures
            this is the name the executor reported, identical to the
            paired ToolCallPreEvent.tool_name.
        tool_input: The same input passed to the paired pre event.
        succeeded: True iff the tool returned without raising.
        observation: The result text the memory commit wraps into the
            Observation: ... message for the next planner step (or the
            dispatch failure text on the batch-abort path above).
        call_index: The call's position within its turn's batch, matching
            the paired ToolCallPreEvent.call_index. When max_tool_retries > 0,
            the same (step, call_index) may appear on multiple attempts;
            pair with ToolCallRetryEvent.retry_attempt to disambiguate.
        error: The typed ToolInvocationError when succeeded=False,
            None on success and on the batch-abort path above.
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
    """Emitted when the agent re-dispatches a retryable tool failure.

    Attributes:
        step: The agent loop step for the retried call.
        tool_name: The tool's registered name.
        tool_input: The input being re-dispatched (defensive copy).
        call_index: The call's position within its turn's batch.
        retry_attempt: 1-based retry attempt number for this call.
        max_tool_retries: The agent's configured retry budget.
        retry_after: Clamped back-off seconds attributed to this call's
            server-suggested delay, when present. The pre-dispatch sleep for
            a retry round uses the maximum across that round's pending calls,
            so a call stamped None may still be delayed by a sibling's
            back-off.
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
    """One scheduling group within a tool batch.

    A group is either a parallel run of contiguous READ_ONLY / EXTERNAL_READ
    calls or a single sequential barrier (a MUTATING or EXTERNAL call, or a lone
    parallel-safe call when parallelism is disabled).

    Attributes:
        side_effect: The side-effect class of the first call in the group.
            Mixed parallel groups (READ_ONLY with EXTERNAL_READ) report the
            first member's class; inspect per-call events for each call's class.
        parallel: True iff the group's members run concurrently.
        tool_names: The tool names in the group, in original call order.
    """

    side_effect: SideEffect
    parallel: bool
    tool_names: tuple[str, ...]


@dataclass(frozen=True)
class ToolBatchScheduledEvent(FairlibEvent):
    """Payload fired when a batch of tool calls is scheduled.

    Emitted once per dispatch, including automatic tool retries when
    max_tool_retries is enabled (up to 1 + max_tool_retries schedules
    per agent step). Makes the parallel-versus-sequential decision observable
    directly rather than inferred: a subscriber sees how the turn's calls were
    grouped before any of them run. Per-call execution still rides the
    ToolCallPreEvent and ToolCallPostEvent pair, so a failed or degraded
    member is observed there.

    Emitted only by a bus-bearing executor: the payload is the executor's
    own scheduling decision. An agent binds its bus into the executor at
    construction, so an agent-driven batch turn through a bus-bearing
    executor (the shipped ToolExecutor) carries this schedule event; a
    minimal executor that emits no events (see AbstractToolExecutor) stays
    silent and never fires it.

    Attributes:
        batch_size: The number of tool calls in the batch. On a partial-retry
            dispatch this reports the turn's true size while groups may sum
            to fewer calls.
        max_parallel_tools: The concurrency ceiling applied to parallel groups.
        groups: The scheduling groups, in execution (original call) order.
        step: The agent loop step that dispatched the batch, or None for
            a direct executor drive outside any agent loop.
    """

    batch_size: int
    max_parallel_tools: int
    groups: tuple[ScheduledGroup, ...]
    step: Optional[int] = None


@dataclass(frozen=True)
class LoopGuardTrippedEvent(FairlibEvent):
    """Payload fired when a SimpleAgent loop guard counter crosses its
    configured threshold.

    Detection-only, same contract as ResponseRepeatEvent - the
    framework does not abort the loop when this fires. max_steps is
    the hard backstop; the loop guards are early-warning signals so
    consumers can log, alert, or escalate before the hard ceiling.

    Attributes:
        guard_type: GuardType.REPEAT_SIGNATURE when the planner has
            emitted the same (tool_name, tool_input) signature a
            threshold number of consecutive times.
            GuardType.CONSECUTIVE_ERROR when tool dispatch has failed a
            threshold number of consecutive times. The value subclasses
            str, so plain-string equality comparisons hold.
        count: The current count at the moment the guard tripped,
            equal to threshold.
        threshold: The configured trip threshold. Carried so
            subscribers can format messages or telemetry tags without
            reading SimpleAgent state.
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
class UnverifiedCompletionEvent(FairlibEvent):
    """Fired when the agent emits a FinalAnswer after every tool attempt failed.

    The agent dispatched at least one tool and none succeeded, yet it produced a
    final answer - so the answer asserts a result no tool ever returned, the
    classic weak-model hallucinated success. Detection-only, like the loop
    guards: the framework does not block or rewrite the answer, it still returns.
    The signal exists so a consumer can flag, discard, or escalate the answer
    instead of trusting it - the degraded state is observable rather than silent.

    Attributes:
        tool_attempts: How many tool calls the run dispatched.
        tool_failures: How many of those failed. Equal to tool_attempts here,
            since the event only fires when none succeeded; carried explicitly
            so a subscriber need not assume the invariant.
        step: The step at which the final answer was produced.
        output: The final answer text returned despite no tool success.
    """

    tool_attempts: int
    tool_failures: int
    step: int
    output: str
