# fairlib.modules.agent/simple_agent.py

"""
The Simple Agent module.

This module contains SimpleAgent, the primary concrete implementation of a
reasoning agent in the FAIR-LLM framework. It is the core workhorse that
powers most single-agent and worker-agent systems.

SimpleAgent orchestrates the fundamental cognitive cycle of an AI agent. It
connects the brain (the Planner), the hands (the Tool Executor), and the
memory into a cohesive loop, allowing the agent to perform multi-step
reasoning to solve problems. This loop is commonly known as the ReAct
(Reason + Act) pattern.

arun() is the single entry point. Without a validator it runs one ReAct
cycle and returns the final answer. With a validator set it runs the cycle,
hands the response to the consumer-supplied async validator, and on
rejection rewrites the response via a direct llm.ainvoke call carrying
the full history. The retry preserves context (tool observations and
intermediate reasoning persist in memory) but does NOT re-enter the
planner - the contract is "your work was correct, only the wrap-up
needs to change." Rejected responses are never committed to memory;
validator feedback is ephemeral retry context, not session state.
"""

import asyncio
import dataclasses
import difflib
import logging
import math
from typing import List, NamedTuple, Optional, Tuple, Union

from fairlib.core.base_agent import BaseAgent
from fairlib.core.errors import (
    ActionVerificationError,
    ConfigurationError,
    DegradedResponse,
    FairlibError,
    InvalidAgentInputError,
    LifecycleHookError,
    MaxStepsExceeded,
    PlannerParseError,
    ToolInvocationError,
    ValidatorError,
    ValidatorRejectedError,
)
from fairlib.core.tool_observations import synthetic_tool_observation
from fairlib.core.event_bus import AgentEventBus
from fairlib.core.events import (
    ActionVerificationEvent,
    AgentStepEvent,
    DegradedResponseEvent,
    GuardType,
    LifecycleHookPoint,
    LoopGuardTrippedEvent,
    PlannerParseErrorEvent,
    ResponseRepeatEvent,
    StreamSource,
    ToolCallRetryEvent,
    UnverifiedCompletionEvent,
    Validator,
    Verdict,
    defensive_copy,
)
from fairlib.core.interfaces.action_verifier import (
    AbstractActionVerifier,
    ActionVerifier,
    CallableActionVerifier,
    VerificationContext,
    VerificationResult,
)
from fairlib.core.interfaces.lifecycle_hooks import (
    POST_TOOL_SPEC,
    PRE_MODEL_SPEC,
    PRE_TOOL_SPEC,
    AbstractLifecycleHooks,
    LifecycleHookRunner,
    PostToolHookContext,
    PreModelHookContext,
    PreToolHookContext,
)
from fairlib.core.interfaces.event_bus import AbstractEventBus
from fairlib.core.interfaces.executor import (
    AbstractToolExecutor,
    ToolCallResult,
)
from fairlib.core.interfaces.llm import AbstractChatModel
from fairlib.core.interfaces.memory import AbstractMemory
from fairlib.core.interfaces.planner import AbstractPlanner
from fairlib.core.interfaces.tools import SideEffect
from fairlib.core.message import Action, FinalAnswer, Message, Thought, ToolCallBatch
from fairlib.core.streaming import consume_model_stream
from fairlib.core.text_hygiene import log_safe
from fairlib.core.capabilities import AgentCapability

logger = logging.getLogger(__name__)


# Upper bound on the raw planner output carried on PlannerParseErrorEvent.
# The verbatim model output can be large and may echo system or user
# context that triggered the parse failure; truncating before the event
# fans out to subscribers bounds both payload size and exposure. The full
# output remains on the raised PlannerParseError for in-process handling.
_RAW_OUTPUT_EVENT_MAX = 500
_VERIFICATION_FEEDBACK_EVENT_MAX = 500
_MAX_TOOL_RETRY_AFTER_SECONDS = 60.0
_RETRYABLE_SIDE_EFFECTS = frozenset({SideEffect.READ_ONLY, SideEffect.EXTERNAL_READ})
_BARRIER_SIDE_EFFECTS = frozenset({SideEffect.MUTATING, SideEffect.EXTERNAL})


def _clamp_tool_retry_after(retry_after: Optional[float]) -> Optional[float]:
    if retry_after is None:
        return None
    if not math.isfinite(retry_after) or retry_after <= 0:
        return None
    return min(retry_after, _MAX_TOOL_RETRY_AFTER_SECONDS)


def _warn_if_hooks_register_no_points(
    hooks: Optional[AbstractLifecycleHooks],
) -> None:
    # A hooks object that registers no points is silently inert: the agent
    # skips unregistered points entirely, so a policy or security hook that
    # never registered is indistinguishable from a working one. The usual
    # cause is overriding an a-prefixed method name (apost_tool) when the
    # interface names are pre_model, pre_tool, and post_tool.
    if hooks is None or hooks.registered_points():
        return
    logger.warning(
        "Lifecycle hooks object %s registers no hook points, so it will "
        "never be invoked. The hook method names are pre_model, pre_tool, "
        "and post_tool (no 'a' prefix). Override those exact names, or "
        "override registered_points() if the object dispatches dynamically.",
        type(hooks).__name__,
    )


class _ToolCallScreeningOutcome(NamedTuple):
    """One tool call's outcome in the shape the screening pipeline consumes.

    Batch dispatch yields a ToolCallResult per call; a lifecycle-hook veto
    synthesizes an outcome for a call that never dispatched. Both convert to
    this shape (carrying the action's tool_input for hook and verifier
    contexts) so the screening steps that follow dispatch - the post-tool
    hook, verification, observation build, loop guards, tallies, and memory
    commit - are written exactly once.
    """

    tool_name: str
    observation: str
    succeeded: bool
    tool_input: object
    call_id: Optional[str] = None
    dispatched: bool = True
    batch_index: Optional[int] = None


class SimpleAgent(BaseAgent):
    """
    An agent that uses a planner to reason and act in a loop. It can be
    configured to be stateful (for conversations) or stateless (for
    single-task execution as a worker).
    """

    # ======================================================================
    # Construction
    # ======================================================================

    def __init__(
        self,
        llm: AbstractChatModel,
        planner: AbstractPlanner,
        tool_executor: AbstractToolExecutor,
        memory: AbstractMemory,
        max_steps: int = 10,
        stateless: bool = False,
        capability: Optional["AgentCapability"] = None,
        role_description: Optional[str] = None,
        *,
        events: Optional[AbstractEventBus] = None,
        repeat_signature_threshold: int = 3,
        consecutive_error_threshold: int = 3,
        max_actions_per_turn: Optional[int] = None,
        max_parse_attempts: int = 2,
        max_tool_retries: int = 0,
        action_verifier: Optional[Union[AbstractActionVerifier, ActionVerifier]] = None,
        lifecycle_hooks: Optional[AbstractLifecycleHooks] = None,
        stream: Optional[bool] = None,
    ):
        """
        Initializes the SimpleAgent.

        Args:
            llm: The language model that powers the agent's planner.
            planner: The planning component that decides the next action.
            tool_executor: The component that executes tool actions.
                Required: a toolless agent still passes a ToolExecutor over
                an empty ToolRegistry; None raises ConfigurationError.
            memory: The memory system for storing conversation history.
            max_steps: The maximum number of reasoning steps to prevent loops.
            stateless: If True, the agent clears its memory before each run,
                       making it suitable as a worker agent. Defaults to False.
            events: Optional event bus. When None, a fresh AgentEventBus
                is constructed and assigned to self.events. Provided so
                callers that build several agents in one trace can share
                a bus, or hand in an instrumented subclass without
                subclassing SimpleAgent. The bus is the single
                observability substrate for the agent loop; to keep that
                claim true, the agent binds this bus into the executor
                (and llm and planner) at construction so batch dispatch
                emits on it, and an executor that was already wired with a
                DIFFERENT bus is rejected (ConfigurationError). Because an
                executor emits to one bus, sharing a single executor
                instance across agents requires those agents to share a
                bus; otherwise give each agent its own executor.
            repeat_signature_threshold: How many times the same
                (tool_name, tool_input) signature may be emitted by the
                planner in consecutive steps before a
                LoopGuardTrippedEvent fires. Default 3. Set to 0 to
                disable the guard. Detection only - the agent does not
                abort the loop when the guard trips; max_steps remains
                the hard ceiling on steps. Because a multi-action turn
                may dispatch several tool calls in one step, the true
                per-run ceiling on tool calls is max_steps times the
                configured tool_dispatch.max_actions_per_turn.
            consecutive_error_threshold: How many consecutive tool
                dispatch failures may occur before a
                LoopGuardTrippedEvent fires. Default 3. Set to 0 to
                disable the guard. Detection only.
            max_actions_per_turn: Upper bound on how many tool calls one
                planner turn may dispatch. None (the default) reads
                tool_dispatch.max_actions_per_turn from central config.
                Enforced here at the dispatch boundary so it covers every
                ToolCallBatch producer, not only the planners this repo
                ships; an oversized turn raises PlannerParseError on the
                corrective re-prompt path.
            max_parse_attempts: Maximum planner parse attempts before
                propagating PlannerParseError (includes the first try).
                Default 2 means one failure is tolerated, then propagate on
                the second consecutive failure.
            max_tool_retries: Opt-in automatic re-dispatch budget for
                retryable tool failures within a single planner turn.
                Default 0 disables retries. When > 0, each failed call
                whose ToolInvocationError.retryable is True (derived from
                exception kind TIMEOUT / CONNECTION / RATE_LIMIT, not a
                tool-declared flag) and whose side_effect is READ_ONLY or
                EXTERNAL_READ may be re-dispatched up to this many times
                after the initial batch dispatch. EXTERNAL failures are
                never auto-retried: a timeout on a non-idempotent remote
                call is outcome-unknown, so re-firing risks duplicate
                actuation. Idempotent network tools should declare
                EXTERNAL_READ. Retries trust the executor-reported
                side_effect; they bypass pre_tool lifecycle hooks (no
                second veto or rewrite). Retries are skipped when a
                MUTATING or EXTERNAL call later in the same turn already
                ran (barrier ordering). MUTATING failures are never
                retried. Retries emit ToolCallRetryEvent and re-enter
                aexecute_batch so ToolCallPreEvent/PostEvent pairs remain
                observable.
            action_verifier: Optional post-action check run after each
                successful tool dispatch, before the observation is
                committed to memory. Accepts an AbstractActionVerifier
                or an async callable(VerificationContext) ->
                VerificationResult. Rejected checks append structured
                feedback to the observation and emit
                ActionVerificationEvent. Runs after lifecycle post-tool
                hooks on the final observation. Use the verifier for
                deterministic post-dispatch checks on real tool output;
                use lifecycle_hooks for policy intercept/modify/veto
                before dispatch. None (the default) disables
                verification unless overridden per call on arun().
            lifecycle_hooks: Optional intercept/modify/veto hooks at
                pre-model, pre-tool, and post-tool lifecycle points.
                Distinct from the event bus (observability-only). Hooks
                run before the action_verifier and may block or rewrite
                planner input, tool input, or observations. None
                (the default) disables hooks unless overridden per call
                on arun().
            stream: Whether the agent's own LLM calls (the validator
                rewrite) consume the model via astream and emit
                ModelStream events on the bus. None (the default) falls
                back to the streaming.enabled config setting. The
                planner streams its own calls, governed by its own
                stream flag, so a consumer may stream one path and not
                the other. The run's return value is identical either
                way; streaming changes how the call is consumed and
                observed, not the result. With a validator, note that
                planner streams render an answer BEFORE the validator
                judges it: a rejected answer will already have streamed,
                and the rewrite then streams a superseding one - a
                surface that speaks as it streams should hold or retract
                on rejection.
        """
        # An executor is required even for a toolless agent; failing typed
        # before any wiring beats an AttributeError from the event-bus
        # binding below.
        if tool_executor is None:
            raise ConfigurationError(
                "SimpleAgent requires a tool executor. For an agent that "
                "uses no tools, construct a ToolExecutor over an empty "
                "ToolRegistry."
            )
        self.llm = llm
        self.planner = planner
        self.tool_executor = tool_executor
        self.memory = memory
        self.max_steps = max_steps
        self.stateless = stateless
        self.capability = capability
        self.role_description: str = (
            role_description
            if role_description is not None
            else "A helpful AI assistant."
        )
        self.events: AbstractEventBus = (
            events if events is not None else AgentEventBus()
        )
        # The agent owns event-bus wiring: it binds its bus into every
        # collaborator it drives (llm, planner, and the executor) so all of
        # them emit where this agent's subscribers listen. An executor wired
        # to a DIFFERENT bus is a real conflict - reject it loudly here
        # rather than losing audit events on a bus no consumer sees. The
        # isinstance gate (not a truthiness check) keeps spec'd mocks in
        # tests from tripping this: a MagicMock attribute is not a bus.
        #
        # A tool executor emits to exactly one bus, so an executor instance
        # belongs to one agent (or to agents that share a bus). Binding is a
        # mutation: the first agent to receive a busless executor binds its
        # bus in, and a second agent that reuses that same executor instance
        # with a different bus fails here. To share one executor across
        # agents, pass those agents the same bus; otherwise give each agent
        # its own executor.
        exec_bus = getattr(tool_executor, "event_bus", None)
        if isinstance(exec_bus, AbstractEventBus) and exec_bus is not self.events:
            raise ConfigurationError(
                "SimpleAgent and its ToolExecutor were constructed with "
                "different event buses; per-call tool events from batch "
                "dispatch would land on a bus no subscriber sees. A tool "
                "executor serves one bus: pass the bus to the agent only, "
                "pass the same bus to both, or - if this executor is shared "
                "across agents - give those agents the same bus (or one "
                "executor each)."
            )
        if exec_bus is not self.events:
            # The executor has no bus of its own (or a non-bus mock
            # attribute): bind this agent's bus in so batch dispatch emits on
            # it. bind_event_bus is on the AbstractToolExecutor contract (a
            # default no-op), so the agent binds unconditionally without a
            # hasattr probe - the interface is the API. An executor that emits
            # tool events (the real ToolExecutor) adopts the bus and its batch
            # turns are observable; an executor that emits nothing keeps the
            # no-op default and has nothing to make observable.
            self.tool_executor.bind_event_bus(self.events)
        self.llm.bind_event_bus(self.events)
        # bind_event_bus is on the AbstractPlanner contract (default no-op),
        # so the agent binds unconditionally without a hasattr probe.
        self.planner.bind_event_bus(self.events)

        # Loop-safety thresholds. These are framework-owned and always-on:
        # they protect every agent, including the majority that configure no
        # action_verifier. The verifier checks domain correctness of one
        # observation; these detect loop pathologies (repetition, a run of
        # failures) across turns. They compose - a verification rejection
        # counts toward the consecutive-error tally - rather than substitute.
        self.repeat_signature_threshold = repeat_signature_threshold
        self.consecutive_error_threshold = consecutive_error_threshold
        # Fall back to the centralized config so the ceiling lives in the
        # Pydantic schema, not in ad-hoc call sites. The dispatch loop needs a
        # concrete ceiling to int(), so required=True turns a missing value
        # into a typed ConfigurationError rather than an int(None) TypeError.
        from fairlib.core.config import resolve_setting

        max_actions_per_turn = resolve_setting(
            max_actions_per_turn,
            "tool_dispatch",
            "max_actions_per_turn",
            required=True,
        )
        self._max_actions_per_turn = max(1, int(max_actions_per_turn))
        self._max_parse_attempts = max(1, int(max_parse_attempts))
        self.max_tool_retries = max(0, int(max_tool_retries))
        self._stream = bool(
            resolve_setting(stream, "streaming", "enabled", required=True)
        )
        self._action_verifier = self._coerce_action_verifier(action_verifier)
        _warn_if_hooks_register_no_points(lifecycle_hooks)
        self._lifecycle_hooks = lifecycle_hooks
        self._checkpoints = []

    # ======================================================================
    # Public API - the single entry point
    # ======================================================================

    async def arun(
        self,
        user_input: Union[str, Message],
        *,
        validator: Optional[Validator] = None,
        action_verifier: Optional[Union[AbstractActionVerifier, ActionVerifier]] = None,
        lifecycle_hooks: Optional[AbstractLifecycleHooks] = None,
        max_retries: int = 2,
        similarity_threshold: float = 0.95,
    ) -> str:
        """Run the agent and return the final answer.

        Without a validator, runs one ReAct cycle: plan, act, observe,
        repeat until the planner returns a FinalAnswer or max_steps is
        reached.

        With validator= set, runs the cycle and hands the final answer
        text to the validator. If approved, returns immediately. If
        rejected, the rejected answer is dropped (never committed to
        memory), and the agent retries up to max_retries times by
        calling the LLM directly - preserving the full conversation
        history (user turn, intermediate Thought/Action/Observation,
        tool results) and passing the rejected response plus the
        validator's feedback as ephemeral context. The retry does NOT
        re-enter the planner or re-run tools; the contract is "your
        work was correct, only the wrap-up needs to change." Validator
        feedback strings are never committed to memory.

        Args:
            user_input: Either a plain string (the agent constructs a
                default user Message internally) or a pre-built Message
                with role="user". The Message form lets callers attach
                importance="pinned" or metadata to the user turn so
                those signals survive summarization in SummarizingMemory.
            validator: Optional async callable receiving the final
                answer string and returning a Verdict. Pure pass/fail
                oracle on the response; extra context is the consumer's
                closure. A validator that raises is treated as a
                consumer bug and surfaces as ValidatorError. Default
                None means no validation and no retries.
            action_verifier: Optional post-action check for this call.
                Same type as the constructor argument. When None (the
                default), falls back to the verifier configured on the
                constructor - it does NOT disable a ctor-configured
                verifier. To skip verification for one call when a
                ctor verifier is set, pass an always-approve callable
                (e.g. lambda ctx: VerificationResult.approve()).
            lifecycle_hooks: Optional lifecycle interceptors for this call.
                Same type as the constructor argument. When None (the
                default), falls back to hooks configured on the constructor.
            max_retries: When validator is set, how many corrective
                retries to attempt after the first rejection.
                max_retries=0 means a single attempt with no retry on
                rejection. Default 2 (total: 1 original + 2 corrective).
                Ignored (and not validated) when validator is None - the
                kwarg has no effect on the no-validator path.
            similarity_threshold: Threshold (0.0 to 1.0) above which
                consecutive responses are considered near-duplicates.
                Default 0.95 catches near-identical output without
                false-positives on genuine variation. Uses
                difflib.SequenceMatcher.ratio(). When a near-duplicate is
                detected across validator retries, a ResponseRepeatEvent
                is emitted on the agent's event bus. Ignored when validator
                is None.

        Raises:
            InvalidAgentInputError: when user_input is a Message whose
                role is not "user", or when validator is set and
                max_retries < 0. max_retries is not validated when
                validator is None.
            PlannerParseError: when the planner fails to produce a
                parsable response on two consecutive attempts during
                the first ReAct cycle. Not raised from validator
                retries - those bypass the planner.
            AdapterError: when the LLM provider itself fails (timeout,
                quota, malformed response) on any attempt.
            MaxStepsExceeded: when the first ReAct cycle reaches
                max_steps without the planner producing a FinalAnswer.
            ConfigurationError: when the wired tool executor breaks the
                batch contract - it returned a result list not aligned
                1:1 with the turn's actions, or raised from
                aexecute_batch (a tool's own failure never raises here;
                it becomes a failure observation on the typed result).
            ValidatorRejectedError: when every attempt under validator=
                was rejected. Carries last_response, last_feedback,
                attempt_count.
            ValidatorError: when the consumer-supplied validator itself
                raises. Original exception preserved on __cause__.
            ActionVerificationError: when the consumer-supplied action
                verifier itself raises a non-FairlibError exception, or
                returns a malformed VerificationResult. Original
                exception preserved on __cause__ when wrapping. A
                verifier that raises a FairlibError subtype propagates
                unwrapped (same carve-out as ValidatorError /
                _safe_validate). Aborts the run without further steps.
            LifecycleHookError: when the consumer-supplied lifecycle hook
                itself raises a non-FairlibError exception, or returns a
                malformed HookResult. A hook that raises a FairlibError
                subtype propagates unwrapped. A post-tool hook raising
                aborts the run AFTER the turn's batch dispatched but
                BEFORE the turn commits to memory: side effects already
                executed in that turn are real and on the event bus but
                unrecorded in memory, so rerunning after catching this
                may re-issue an already-executed mutating call.

        Returns:
            The agent's final answer as a string. Never returns a
            placeholder or apology copy on failure; failures raise.
        """
        # For stateless worker agents, clear memory at the start of each task.
        if self.stateless:
            self.memory.clear()

        user_msg, current_request = self._normalize_user_input(user_input)
        active_verifier = self._coerce_action_verifier(action_verifier)
        if active_verifier is None:
            active_verifier = self._action_verifier
        active_hooks = lifecycle_hooks
        if active_hooks is None:
            active_hooks = self._lifecycle_hooks
        else:
            _warn_if_hooks_register_no_points(active_hooks)

        # Fast path: no validator.
        if validator is None:
            response, _ = await self._arun_loop(
                initial_turn_messages=[user_msg],
                initial_request=current_request,
                commit_final_answer=True,
                action_verifier=active_verifier,
                lifecycle_hooks=active_hooks,
            )
            return response

        # Validator path.
        if max_retries < 0:
            raise InvalidAgentInputError(
                f"max_retries must be >= 0, got {max_retries}."
            )

        # Pre-commit the user message. Rejected attempts add nothing to
        # memory beyond intermediate tool observations from the first
        # ReAct cycle, which _arun_loop persists as it goes.
        self.memory.add_message(user_msg)

        # First attempt: full ReAct cycle. Intermediate steps commit;
        # the final answer is deferred so a rejection drops it cleanly.
        response, final_msg = await self._arun_loop(
            initial_turn_messages=[],
            initial_request=current_request,
            commit_final_answer=False,
            action_verifier=active_verifier,
            lifecycle_hooks=active_hooks,
        )

        verdict = await self._safe_validate(validator, response, attempt=1)
        if verdict.approved:
            self.memory.add_message(final_msg)
            return response

        last_response = response
        last_feedback = verdict.feedback
        total_attempts = max_retries + 1

        # Retries 2..N: direct LLM rewrites preserving history context.
        # The planner is bypassed; tools do not re-run. Only AdapterError
        # is plausible from these calls.
        for attempt in range(2, total_attempts + 1):
            retry_response = await self._retry_via_direct_llm(
                previous_response=last_response,
                feedback=last_feedback,
            )

            self._maybe_emit_response_repeat(
                previous=last_response,
                current=retry_response,
                attempt=attempt,
                threshold=similarity_threshold,
            )

            verdict = await self._safe_validate(
                validator, retry_response, attempt=attempt
            )
            if verdict.approved:
                # Serialize through the planner's memory format so the
                # next turn's planner sees a history shape consistent
                # with what its parser expects.
                approved_msg = self.planner.format_turn_for_memory(
                    FinalAnswer(text=retry_response)
                )
                self.memory.add_message(approved_msg)
                return retry_response

            last_response = retry_response
            last_feedback = verdict.feedback

        # All attempts rejected. Raise so the caller can route on the
        # typed cause and substitute its own fallback if appropriate.
        raise ValidatorRejectedError(
            last_response=last_response,
            last_feedback=last_feedback,
            attempt_count=total_attempts,
        )

    # ======================================================================
    # The ReAct loop - what arun drives
    # ======================================================================

    async def _arun_loop(
        self,
        *,
        initial_turn_messages: List[Message],
        initial_request: str,
        commit_final_answer: bool,
        action_verifier: Optional[AbstractActionVerifier] = None,
        lifecycle_hooks: Optional[AbstractLifecycleHooks] = None,
    ) -> Tuple[str, Optional[Message]]:
        """Core ReAct loop. Used by both arun() entry paths internally.

        initial_turn_messages is the pending-commit buffer at loop start.
        For the no-validator path the buffer holds the user message; for
        the validator path's first attempt it is empty (the user message
        has already been pre-committed to memory by arun()).

        commit_final_answer controls whether the FinalAnswer planner
        message is added to memory before return. The no-validator path
        commits it (the public contract is "this is the final answer");
        the validator path defers the commit until after the validator
        approves so a rejected attempt leaves no trace beyond intermediate
        tool observations (which must persist for subsequent steps to
        read them).

        Returns:
            (response_text, final_answer_msg). final_answer_msg is None
            when commit_final_answer was True (the caller does not need
            it; the framework already committed it).
        """
        turn_messages: List[Message] = list(initial_turn_messages)
        current_request = initial_request

        # The runner owns lifecycle-hook invoke/emit/serialize; the agent
        # builds contexts and applies HookResults. active_points is the set
        # the hooks object services, so an unregistered point is skipped
        # entirely - no context, no invocation, no spurious PROCEED event.
        hook_runner = LifecycleHookRunner(
            emit=self.events.emit,
            audit_max_len=_VERIFICATION_FEEDBACK_EVENT_MAX,
        )
        active_points: "frozenset[LifecycleHookPoint]" = (
            lifecycle_hooks.registered_points()
            if lifecycle_hooks is not None
            else frozenset()
        )

        _consecutive_parse_failures = 0

        # Loop-guard state. Detection only - these never break the loop;
        # max_steps remains the hard ceiling. Thresholds <= 0 disable.
        # The signature keys on the whole turn's batch, so it is a tuple of
        # (tool_name, tool_input) pairs (a single-action turn is a batch of
        # one pair), not a single pair.
        _last_action_signature: Optional[Tuple[Tuple[str, object], ...]] = None
        _repeat_signature_count = 0
        _consecutive_tool_errors = 0
        _repeat_signature_tripped = False
        _consecutive_error_tripped = False
        # Run-level tallies for the unverified-completion check: an agent that
        # tries tools, never succeeds, and then declares a final answer is
        # asserting a result no tool produced.
        _tool_attempts = 0
        _tool_successes = 0

        for step in range(self.max_steps):
            logger.info(f"--- Step {step + 1}/{self.max_steps} ---")

            history = await self.memory.aget_history()

            self.events.emit(
                AgentStepEvent(
                    step=step,
                    max_steps=self.max_steps,
                    history_length=len(history),
                )
            )

            current_request, blocked_answer = await self._run_pre_model_hook(
                lifecycle_hooks=lifecycle_hooks,
                hook_runner=hook_runner,
                active_points=active_points,
                step=step,
                history=history,
                current_request=current_request,
            )
            if blocked_answer is not None:
                return self._finalize_answer(
                    final_answer=blocked_answer,
                    step=step,
                    tool_attempts=_tool_attempts,
                    tool_successes=_tool_successes,
                    commit_final_answer=commit_final_answer,
                    turn_messages=turn_messages,
                    veto=True,
                )

            # Parse errors are recoverable once via re-prompt; adapter
            # errors are not, and propagate immediately. After two
            # consecutive parse failures we give up and propagate too,
            # so the caller can route on the typed cause.
            try:
                # step rides the aplan kwargs (reserved for implementation-
                # specific arguments) so stream events can be bucketed by
                # loop step without widening the planner contract.
                plan_result = await self.planner.aplan(
                    history, current_request, step=step
                )
                # Normalize inside the retry scope: a malformed plan SHAPE
                # (or an over-ceiling batch) takes the same corrective
                # re-prompt path as unparseable planner text, instead of
                # aborting the run with an uncaught typed error.
                if isinstance(plan_result, FinalAnswer):
                    normalized_step = None
                else:
                    normalized_step = self._normalize_step(plan_result)
                _consecutive_parse_failures = 0
            except DegradedResponse as exc:
                # Typed degradation from the LLM behind the planner: emit
                # the event so the failure is observable, then propagate -
                # adapter errors are not recoverable by re-prompting.
                self._emit_degraded_response(exc)
                raise
            except PlannerParseError as exc:
                _consecutive_parse_failures += 1
                # Control flow is governed by the retry budget alone, so
                # the existing behavior (re-prompt within budget, else
                # propagate) is unchanged. The event's will_retry field is
                # narrower: the retry budget is necessary but not
                # sufficient, because a parse error on the final step has
                # no next iteration to retry into - the loop's continue
                # falls out and MaxStepsExceeded propagates. Reporting
                # will_retry on the budget alone would promise a replan
                # the loop cannot honor, so the event also checks that a
                # step remains.
                retry_budget_remaining = (
                    _consecutive_parse_failures < self._max_parse_attempts
                )
                will_retry = retry_budget_remaining and step < self.max_steps - 1
                raw_output = getattr(exc, "raw_output", None)
                if raw_output is not None and len(raw_output) > _RAW_OUTPUT_EVENT_MAX:
                    raw_output = raw_output[:_RAW_OUTPUT_EVENT_MAX]
                self.events.emit(
                    PlannerParseErrorEvent(
                        attempt=_consecutive_parse_failures,
                        raw_output=raw_output,
                        will_retry=will_retry,
                        step=step,
                    )
                )
                if retry_budget_remaining:
                    logger.warning(
                        "Planner returned empty/unparseable response "
                        "(attempt %d). Retrying.",
                        _consecutive_parse_failures,
                    )
                    # The corrective message carries the parse error's own
                    # wording (bounded), not a generic complaint: an
                    # over-ceiling turn or a shape violation can only be
                    # self-corrected if the model is told what was wrong.
                    # raw_output is deliberately NOT echoed here - the error
                    # message describes the problem without replaying the
                    # response.
                    retry_msg = Message(
                        role="system",
                        content=(
                            "Your previous response could not be used: "
                            f"{str(exc)[:500]} Restate your thought process "
                            "and try again. You MUST adhere to formatting "
                            "instructions!"
                        ),
                    )
                    # Flush the pending turn buffer (the not-yet-committed
                    # user turn on a run's first step) BEFORE the corrective
                    # message, so persisted history keeps conversational
                    # order: user turn first, then the correction that
                    # references it. The retry step then runs as a normal
                    # continuation step - the user turn is in history, so
                    # current_request drops to None exactly as it does after
                    # a successful turn commit.
                    for pending in turn_messages:
                        self.memory.add_message(pending)
                    turn_messages = []
                    current_request = None
                    self.memory.add_message(retry_msg)
                    continue
                logger.error(
                    "Planner failed %d consecutive times. Propagating "
                    "PlannerParseError to caller.",
                    _consecutive_parse_failures,
                )
                raise

            if isinstance(plan_result, FinalAnswer):
                return self._finalize_answer(
                    final_answer=plan_result,
                    step=step,
                    tool_attempts=_tool_attempts,
                    tool_successes=_tool_successes,
                    commit_final_answer=commit_final_answer,
                    turn_messages=turn_messages,
                    veto=False,
                )

            # Every non-final step runs one body: the thought plus ordered
            # actions tuple normalized above, batch dispatch, then build
            # observations, update guards, and commit exactly once. A
            # single-action turn is a batch of one; there is no separate
            # single-call dispatch path.
            thought, actions = normalized_step
            # Thought text and the model-declared tool names are model
            # output, and a tool name is not yet validated here; both are
            # log_safe'd so neither can forge a spoofed log record.
            logger.info("Thought: %s", log_safe(thought.text))
            logger.info(
                "Action: %d tool call(s) [%s]",
                len(actions),
                ", ".join(log_safe(a.tool_name) for a in actions),
            )

            # Repeat-signature guard: detect when the planner asks for the
            # same turn signature step after step. The signature is the
            # ordered tuple of every (tool, input) in the turn, so it covers
            # a repeated single call and a repeated batch identically. The
            # guard is edge-triggered - it fires once on the step the counter
            # reaches the threshold, then stays armed but quiet on subsequent
            # repeats until the signature changes and resets.
            current_signature = tuple((a.tool_name, a.tool_input) for a in actions)
            if _last_action_signature == current_signature:
                _repeat_signature_count += 1
            else:
                _repeat_signature_count = 1
                _repeat_signature_tripped = False
            _last_action_signature = current_signature
            if (
                self.repeat_signature_threshold > 0
                and _repeat_signature_count == self.repeat_signature_threshold
                and not _repeat_signature_tripped
            ):
                _repeat_signature_tripped = True
                self.events.emit(
                    LoopGuardTrippedEvent(
                        guard_type=GuardType.REPEAT_SIGNATURE,
                        count=_repeat_signature_count,
                        threshold=self.repeat_signature_threshold,
                        step=step,
                    )
                )

            # Memory format is owned by the planner - the agent hands the
            # ORIGINAL plan_result back to be serialized, so each planner
            # round-trips its native batch shape through its own parser.
            turn_messages.append(self.planner.format_turn_for_memory(plan_result))

            # Pre-tool lifecycle hooks run over the whole turn before any
            # dispatch: a hook may rewrite a call's input (the modified
            # action re-enters the executor's normalize/validate path) or
            # veto it, which synthesizes a failed outcome without dispatch.
            resolved_actions: List[Action] = []
            veto_by_index: dict[int, str] = {}
            for idx, act in enumerate(actions):
                resolved, veto_observation = await self._run_pre_tool_hook(
                    lifecycle_hooks=lifecycle_hooks,
                    hook_runner=hook_runner,
                    active_points=active_points,
                    step=step,
                    action=act,
                    batch_index=idx,
                )
                resolved_actions.append(resolved)
                if veto_observation is not None:
                    veto_by_index[idx] = veto_observation

            dispatch_indices = [
                idx for idx in range(len(resolved_actions)) if idx not in veto_by_index
            ]
            dispatch_actions = [resolved_actions[idx] for idx in dispatch_indices]

            # Side-effect-aware batch dispatch, the one dispatch path. The
            # executor schedules read-only calls in parallel and
            # mutating/external ones as barriers, never raises per call, and
            # returns one result per action in original order (failure
            # observations, schema hint included, are rendered by
            # ToolInvocationError.render_observation at the executor
            # boundary). The executor owns per-call event emission: the agent
            # bound its bus into the executor at construction, so the executor
            # emits ToolCallPreEvent/ToolCallPostEvent (plus
            # ToolBatchScheduledEvent) at actual call time. A hook-vetoed call
            # gets NO pre/post pair - the tool never ran, and the honest
            # record is the LifecycleHookEvent plus the synthetic observation
            # committed below; call_indices keeps the surviving calls' original
            # turn positions on the executor's events.
            dispatch_failure: Optional[Exception] = None
            results: List[ToolCallResult] = []
            if dispatch_actions:
                try:
                    # An asyncio.CancelledError raised during dispatch is a
                    # BaseException and passes this except untouched, so task
                    # cancellation is never swallowed into a failed turn.
                    results = await self.tool_executor.aexecute_batch(
                        dispatch_actions,
                        step=step,
                        call_indices=(dispatch_indices if veto_by_index else None),
                        original_batch_size=(len(actions) if veto_by_index else None),
                    )
                except Exception as exc:
                    # The batch contract says a call's failure becomes a
                    # failed result, never an exception - so anything raised
                    # here is a broken executor, not a failed tool.
                    dispatch_failure = exc
            if dispatch_failure is None and len(results) != len(dispatch_actions):
                # The 1:1 alignment is the batch contract every consumer
                # below relies on: balanced call/observation pairing in
                # history, event pairing, and guard tallies. A short or
                # long result list is a broken executor - fail loudly
                # rather than silently committing an unbalanced turn.
                dispatch_failure = ConfigurationError(
                    f"Tool executor returned {len(results)} results for "
                    f"{len(dispatch_actions)} actions; aexecute_batch must "
                    "return exactly one result per action, in order."
                )
            if dispatch_failure is not None:
                # The executor owns pre/post emission; on a broken executor it
                # already emitted whatever pairs it chose before raising, so
                # the agent does not fabricate pairing here.
                if isinstance(dispatch_failure, FairlibError):
                    raise dispatch_failure
                raise ConfigurationError(
                    "Tool executor raised an untyped error during batch "
                    f"dispatch: {dispatch_failure}"
                ) from dispatch_failure
            if self.max_tool_retries > 0 and dispatch_actions:
                results = await self._retry_retryable_tool_failures(
                    dispatch_actions=dispatch_actions,
                    dispatch_indices=dispatch_indices,
                    results=results,
                    step=step,
                    original_batch_size=len(actions),
                )
            # Normalize each call into a _ToolCallScreeningOutcome in original turn
            # order: a hook-vetoed call becomes a synthetic failed outcome
            # (dispatched False), a missing observation becomes a
            # synthesized failure (a resultless call never reads as a
            # success), and the outcome carries the action's tool_input so
            # post-tool hook and verifier contexts see what was dispatched.
            dispatch_result_by_index = dict(zip(dispatch_indices, results))
            outcomes: List[_ToolCallScreeningOutcome] = []
            for idx, act in enumerate(resolved_actions):
                if idx in veto_by_index:
                    outcomes.append(
                        _ToolCallScreeningOutcome(
                            tool_name=act.tool_name,
                            observation=veto_by_index[idx],
                            succeeded=False,
                            tool_input=act.tool_input,
                            call_id=act.call_id,
                            dispatched=False,
                            batch_index=idx,
                        )
                    )
                    continue
                result = dispatch_result_by_index[idx]
                if result.observation is None:
                    error = result.error or ToolInvocationError(
                        synthetic_tool_observation(
                            result.tool_name,
                            "batch result missing observation",
                        ),
                        tool_name=result.tool_name,
                    )
                    result = dataclasses.replace(
                        result,
                        observation=error.render_observation(),
                        succeeded=False,
                        error=error,
                    )
                elif not isinstance(result.observation, str):
                    result = dataclasses.replace(
                        result, observation=str(result.observation)
                    )
                outcomes.append(
                    _ToolCallScreeningOutcome(
                        tool_name=result.tool_name,
                        observation=result.observation,
                        succeeded=result.succeeded,
                        tool_input=act.tool_input,
                        call_id=result.call_id,
                        dispatched=True,
                        batch_index=idx,
                    )
                )

            # One Observation per outcome, in original call order, so the
            # call/observation pairing in history stays balanced and the turn
            # is safe to summarize/resume. The planner owns the format: the
            # planner that defines the prompt defines how results read back.
            # verification_failed tracks post-dispatch rejects so loop guards
            # and unverified-completion tallies treat them like tool failures.
            verification_failed_flags: List[bool] = []
            adjusted_outcomes: List[_ToolCallScreeningOutcome] = []
            for outcome in outcomes:
                outcome = await self._apply_post_tool_hook(
                    lifecycle_hooks=lifecycle_hooks,
                    hook_runner=hook_runner,
                    active_points=active_points,
                    step=step,
                    outcome=outcome,
                    batch_index=outcome.batch_index,
                )
                adjusted_outcomes.append(outcome)
                if action_verifier is None:
                    observation, verification_failed = outcome.observation, False
                else:
                    observation, verification_failed = await self._verify_observation(
                        action_verifier=action_verifier,
                        step=step,
                        outcome=outcome,
                    )
                verification_failed_flags.append(verification_failed)
                # The observation is tool- or document-derived text. On the
                # success path it carries the tool result verbatim (newlines
                # preserved for the model by strip_invisible_text), so it must
                # be log_safe'd before the log sink or a hostile server or
                # poisoned document could forge a spoofed log record. The
                # failure path is already collapsed by render_observation, but
                # routing both through log_safe keeps the invariant local.
                if outcome.succeeded and not verification_failed:
                    logger.info("Observation: %s", log_safe(observation))
                else:
                    logger.error(log_safe(observation))
                turn_messages.append(
                    self.planner.format_observation_for_memory(
                        outcome.tool_name,
                        observation,
                        call_id=outcome.call_id,
                    )
                )

            # Tally each call for the unverified-completion check. A tool
            # dispatch that succeeded but failed verification does not count
            # as a verified success.
            _tool_attempts += len(adjusted_outcomes)
            _tool_successes += sum(
                1
                for o, vf in zip(adjusted_outcomes, verification_failed_flags)
                if o.succeeded and not vf
            )

            # Consecutive-error guard: a turn with ANY failed call or
            # verification rejection counts as one error crossing; a fully
            # clean turn resets. For a one-action turn this is exactly the
            # old per-call rule, and for a batch it closes the blind spot
            # where one trivial success per turn hid a persistently failing
            # call. Edge-triggered; one fire per crossing.
            turn_failed = any(
                (not o.succeeded) or vf
                for o, vf in zip(adjusted_outcomes, verification_failed_flags)
            )
            if not turn_failed:
                _consecutive_tool_errors = 0
                _consecutive_error_tripped = False
            else:
                _consecutive_tool_errors += 1
                if (
                    self.consecutive_error_threshold > 0
                    and _consecutive_tool_errors == self.consecutive_error_threshold
                    and not _consecutive_error_tripped
                ):
                    _consecutive_error_tripped = True
                    self.events.emit(
                        LoopGuardTrippedEvent(
                            guard_type=GuardType.CONSECUTIVE_ERROR,
                            count=_consecutive_tool_errors,
                            threshold=self.consecutive_error_threshold,
                            step=step,
                        )
                    )

            # Commit the whole turn and clear the buffer.
            for msg in turn_messages:
                self.memory.add_message(msg)
            turn_messages = []

            # Clear the user request after the first turn.
            # None is the continuation signal on the planner contract: the
            # real driver of a follow-up step is the observation already in
            # history, and a planner may synthesize a continuation nudge
            # when it sees None.
            current_request = None

        # Loop ended without a FinalAnswer. Raise so the caller can
        # route on cause and inspect partial_history if desired.
        exc = MaxStepsExceeded(
            self.max_steps,
            partial_history=await self.memory.aget_history(),
        )
        logger.warning(str(exc))
        raise exc

    def _finalize_answer(
        self,
        *,
        final_answer: FinalAnswer,
        step: int,
        tool_attempts: int,
        tool_successes: int,
        commit_final_answer: bool,
        turn_messages: List[Message],
        veto: bool = False,
    ) -> Tuple[str, Optional[Message]]:
        """Complete a turn that ends in a FinalAnswer.

        Both the pre-model lifecycle-hook veto and the planner's own
        FinalAnswer converge here: emit the unverified-completion event when
        the run attempted tools and none succeeded, serialize the answer
        through the planner's memory format, flush the pending turn buffer,
        and return (text, final_msg). commit_final_answer decides whether the
        final message is committed now (second element None) or handed back to
        the validator path to commit on approval. veto only changes the log
        line; the completion sequence is identical.
        """
        final_answer_text = final_answer.text
        # Model-authored final-answer text into the log: log_safe'd so an
        # injected newline cannot forge a spoofed log record.
        logger.info("Thought: %s", log_safe(final_answer_text))
        logger.info(
            "Action: Final Answer (lifecycle hook veto)"
            if veto
            else "Action: Final Answer"
        )
        # The agent is declaring completion. If it attempted tools and none
        # ever succeeded, the answer asserts a result no tool produced - a
        # likely hallucinated success. Emit a typed event so consumers can
        # flag it rather than trust it. Detection only, like the loop guards.
        if tool_attempts > 0 and tool_successes == 0:
            self.events.emit(
                UnverifiedCompletionEvent(
                    tool_attempts=tool_attempts,
                    tool_failures=tool_attempts,
                    step=step,
                    output=final_answer_text,
                )
            )
        # Memory serialization is owned by the planner: it decides how its own
        # output must look in history so the next turn's prompt is consistent
        # with its parser.
        final_msg = self.planner.format_turn_for_memory(final_answer)
        if commit_final_answer:
            turn_messages.append(final_msg)
            for msg in turn_messages:
                self.memory.add_message(msg)
            return final_answer_text, None
        # Commit the pending buffer except the final answer (tool observations
        # already committed in-loop must persist; the final answer is returned
        # for the caller to commit on validator approval).
        for msg in turn_messages:
            self.memory.add_message(msg)
        return final_answer_text, final_msg

    # ======================================================================
    # Input and plan-shape normalization
    # ======================================================================

    def _normalize_user_input(
        self, user_input: Union[str, Message]
    ) -> Tuple[Message, str]:
        """Normalize the public user_input to (Message, current_request).

        Same role contract for both the no-validator and validator paths
        of arun(): only Messages with role="user" are accepted at the
        public entry point. Empty or whitespace-only input is rejected:
        None is the continuation signal on the planner contract (the loop
        passes it on follow-up steps), and an empty user turn would build
        a prompt with neither a user message nor the continuation nudge -
        a silent degradation, so it fails loudly here instead.
        """
        if isinstance(user_input, Message):
            if user_input.role != "user":
                raise InvalidAgentInputError(
                    f"SimpleAgent received a Message with role="
                    f"{user_input.role!r}; the user-turn entry point "
                    f"requires role='user'."
                )
            content = user_input.content
            if not isinstance(content, str) or not content.strip():
                raise InvalidAgentInputError(
                    "SimpleAgent received a user Message with empty "
                    "content; a user turn requires non-empty text."
                )
            return user_input, content
        if not isinstance(user_input, str) or not user_input.strip():
            raise InvalidAgentInputError(
                "SimpleAgent received empty user input; a user turn "
                "requires non-empty text."
            )
        return Message(role="user", content=user_input), user_input

    def _normalize_step(
        self, plan_result: object
    ) -> Tuple[Thought, Tuple[Action, ...]]:
        """Normalize a non-final plan step to (thought, actions).

        The planner contract is batch-only: every tool-calling turn is a
        ToolCallBatch (a single-action turn is a batch of one). Anything
        else is a malformed plan and raises the typed error the retry path
        routes on.
        """
        if isinstance(plan_result, ToolCallBatch):
            actions = plan_result.actions
            # Enforced at the dispatch boundary so the per-turn ceiling
            # covers every ToolCallBatch producer, not just the planners
            # this repo ships; the shipped multi-action planner also
            # rejects an oversized turn at parse time with model-facing
            # wording.
            if len(actions) > self._max_actions_per_turn:
                raise PlannerParseError(
                    f"Turn issued {len(actions)} tool calls; the configured "
                    f"ceiling is tool_dispatch.max_actions_per_turn="
                    f"{self._max_actions_per_turn}. Issue at most "
                    f"{self._max_actions_per_turn} calls in one turn.",
                    raw_output=", ".join(a.tool_name for a in actions),
                )
            return plan_result.thought, actions
        logger.error(
            "Planner returned a value that is neither a FinalAnswer nor a "
            "ToolCallBatch: %r",
            plan_result,
        )
        raise PlannerParseError(
            "Planner returned a malformed plan_result. The planner contract "
            "requires a FinalAnswer or a ToolCallBatch (a single-action "
            "turn is a batch of one).",
            raw_output=repr(plan_result),
        )

    # ======================================================================
    # Lifecycle hooks - the three interception points and their machinery
    # ======================================================================

    async def _run_pre_model_hook(
        self,
        *,
        lifecycle_hooks: Optional[AbstractLifecycleHooks],
        hook_runner: LifecycleHookRunner,
        active_points: "frozenset[LifecycleHookPoint]",
        step: int,
        history: List[Message],
        current_request: Optional[str],
    ) -> Tuple[Optional[str], Optional[FinalAnswer]]:
        if lifecycle_hooks is None or LifecycleHookPoint.PRE_MODEL not in active_points:
            return current_request, None
        context = PreModelHookContext(
            step=step,
            history=tuple(history),
            current_request=current_request,
        )
        result = await hook_runner.run(
            lifecycle_hooks,
            PRE_MODEL_SPEC,
            context,
            step=step,
            original_source=current_request,
        )
        if not result.proceed:
            blocked = (result.reason or "Blocked by lifecycle hook")[
                :_VERIFICATION_FEEDBACK_EVENT_MAX
            ]
            return current_request, FinalAnswer(text=blocked)
        # override_request is honored only on a step that carries a real
        # user request. current_request is None on continuation steps (the
        # batch-only contract's continuation signal, which the planner needs
        # verbatim to synthesize its wrap-up prompt), so a hook rewriting
        # requests uniformly cannot clobber the mid-run sentinel.
        if result.override_request is not None and current_request:
            # An empty or whitespace-only override is a consumer bug: the
            # public boundary rejects empty input loudly, and an empty
            # request smuggled past it here would suppress both the user
            # message and the continuation nudge in the prompt.
            if not result.override_request.strip():
                raise LifecycleHookError(
                    "pre_model hook returned an empty override_request; "
                    "override with real text or veto the step instead.",
                    step=step,
                    hook_point=PRE_MODEL_SPEC.point.value,
                )
            return result.override_request, None
        return current_request, None

    async def _retry_retryable_tool_failures(
        self,
        *,
        dispatch_actions: List[Action],
        dispatch_indices: List[int],
        results: List[ToolCallResult],
        step: int,
        original_batch_size: int,
    ) -> List[ToolCallResult]:
        """Re-dispatch retryable tool failures up to max_tool_retries."""
        updated = list(results)
        for retry_attempt in range(1, self.max_tool_retries + 1):
            pending: List[Tuple[int, Action]] = []
            for pos, (action, result) in enumerate(zip(dispatch_actions, updated)):
                if (
                    result.succeeded
                    or result.error is None
                    or not result.error.retryable
                    or result.side_effect not in _RETRYABLE_SIDE_EFFECTS
                ):
                    continue
                if any(
                    # side_effect only: a failed barrier may still have
                    # partially mutated state, so retrying an earlier read
                    # would reorder relative to that barrier.
                    later.side_effect in _BARRIER_SIDE_EFFECTS
                    for later in updated[pos + 1 :]
                ):
                    continue
                pending.append((pos, action))
            if not pending:
                break

            retry_actions = [action for _, action in pending]
            retry_call_indices = [dispatch_indices[pos] for pos, _ in pending]
            per_call_retry_afters = [
                _clamp_tool_retry_after(
                    updated[pos].error.retry_after
                    if updated[pos].error is not None
                    else None
                )
                for pos, _ in pending
            ]
            clamped_retry_after = max(
                (value for value in per_call_retry_afters if value is not None),
                default=None,
            )
            for (pos, action), call_index, per_call_retry_after in zip(
                pending, retry_call_indices, per_call_retry_afters
            ):
                self.events.emit(
                    ToolCallRetryEvent(
                        step=step,
                        tool_name=action.tool_name,
                        tool_input=defensive_copy(action.tool_input),
                        call_index=call_index,
                        retry_attempt=retry_attempt,
                        max_tool_retries=self.max_tool_retries,
                        retry_after=per_call_retry_after,
                    )
                )

            if clamped_retry_after is not None:
                await asyncio.sleep(clamped_retry_after)

            try:
                retry_results = await self.tool_executor.aexecute_batch(
                    retry_actions,
                    step=step,
                    call_indices=retry_call_indices,
                    original_batch_size=original_batch_size,
                )
            except Exception as exc:
                if isinstance(exc, FairlibError):
                    raise
                raise ConfigurationError(
                    "Tool executor raised an untyped error during batch "
                    f"dispatch: {exc}"
                ) from exc
            if len(retry_results) != len(retry_actions):
                raise ConfigurationError(
                    f"Tool executor returned {len(retry_results)} results for "
                    f"{len(retry_actions)} retry actions; aexecute_batch must "
                    "return exactly one result per action, in order."
                )
            for (pos, _), new_result in zip(pending, retry_results):
                updated[pos] = new_result
        return updated

    async def _run_pre_tool_hook(
        self,
        *,
        lifecycle_hooks: Optional[AbstractLifecycleHooks],
        hook_runner: LifecycleHookRunner,
        active_points: "frozenset[LifecycleHookPoint]",
        step: int,
        action: Action,
        batch_index: Optional[int] = None,
    ) -> Tuple[Action, Optional[str]]:
        if lifecycle_hooks is None or LifecycleHookPoint.PRE_TOOL not in active_points:
            return action, None
        context = PreToolHookContext(
            step=step,
            tool_name=action.tool_name,
            tool_input=defensive_copy(action.tool_input),
            call_id=action.call_id,
        )
        result = await hook_runner.run(
            lifecycle_hooks,
            PRE_TOOL_SPEC,
            context,
            step=step,
            original_source=action.tool_input,
            tool_name=action.tool_name,
            call_id=action.call_id,
            batch_index=batch_index,
        )
        if not result.proceed:
            reason = (result.reason or "blocked by lifecycle hook")[
                :_VERIFICATION_FEEDBACK_EVENT_MAX
            ]
            return action, synthetic_tool_observation(action.tool_name, reason)
        if result.override_tool_input is not None:
            return Action(
                tool_name=action.tool_name,
                tool_input=defensive_copy(result.override_tool_input),
                call_id=action.call_id,
            ), None
        return action, None

    async def _apply_post_tool_hook(
        self,
        *,
        lifecycle_hooks: Optional[AbstractLifecycleHooks],
        hook_runner: LifecycleHookRunner,
        active_points: "frozenset[LifecycleHookPoint]",
        step: int,
        outcome: _ToolCallScreeningOutcome,
        batch_index: Optional[int] = None,
    ) -> _ToolCallScreeningOutcome:
        if lifecycle_hooks is None or LifecycleHookPoint.POST_TOOL not in active_points:
            return outcome
        context = PostToolHookContext(
            step=step,
            tool_name=outcome.tool_name,
            tool_input=defensive_copy(outcome.tool_input),
            observation=outcome.observation,
            succeeded=outcome.succeeded,
            call_id=outcome.call_id,
            dispatched=outcome.dispatched,
        )
        result = await hook_runner.run(
            lifecycle_hooks,
            POST_TOOL_SPEC,
            context,
            step=step,
            original_source=outcome.observation,
            tool_name=outcome.tool_name,
            call_id=outcome.call_id,
            batch_index=batch_index,
        )
        if not result.proceed:
            reason = (result.reason or "blocked by lifecycle hook")[
                :_VERIFICATION_FEEDBACK_EVENT_MAX
            ]
            observation = synthetic_tool_observation(outcome.tool_name, reason)
            return _ToolCallScreeningOutcome(
                tool_name=outcome.tool_name,
                observation=observation,
                succeeded=False,
                tool_input=outcome.tool_input,
                call_id=outcome.call_id,
                dispatched=outcome.dispatched,
                batch_index=outcome.batch_index,
            )
        if result.override_observation is not None:
            return _ToolCallScreeningOutcome(
                tool_name=outcome.tool_name,
                observation=result.override_observation,
                succeeded=outcome.succeeded,
                tool_input=outcome.tool_input,
                call_id=outcome.call_id,
                dispatched=outcome.dispatched,
                batch_index=outcome.batch_index,
            )
        return outcome

    # ======================================================================
    # Action verification - per-observation correctness checks
    # ======================================================================

    @staticmethod
    def _coerce_action_verifier(
        verifier: Optional[Union[AbstractActionVerifier, ActionVerifier]],
    ) -> Optional[AbstractActionVerifier]:
        if verifier is None:
            return None
        if isinstance(verifier, AbstractActionVerifier):
            return verifier
        return CallableActionVerifier(verifier)

    async def _verify_observation(
        self,
        *,
        action_verifier: AbstractActionVerifier,
        step: int,
        outcome: _ToolCallScreeningOutcome,
    ) -> Tuple[str, bool]:
        """Return (observation, verification_failed).

        verification_failed is True only when a verifier ran and rejected.
        The caller gates on action_verifier being non-None, so this is only
        entered when a verifier exists; a failed outcome is still skipped
        here because there is no successful output to verify.

        Events may emit for a call whose turn later aborts before memory
        commit (e.g. batch dispatch failure after a prior outcome was
        verified); subscribers should treat emission as per-call audit,
        not as a guarantee that the turn was committed.
        """
        observation = outcome.observation
        if not outcome.succeeded:
            return observation, False

        context = VerificationContext(
            step=step,
            tool_name=outcome.tool_name,
            tool_input=defensive_copy(outcome.tool_input),
            observation=observation,
            succeeded=True,
            call_id=outcome.call_id,
        )
        try:
            result = await self._safe_action_verify(action_verifier, context, step=step)
        except Exception as exc:
            # Emit before raising so a trace can distinguish "verifier
            # rejected" from "verifier raised and killed the run."
            self.events.emit(
                ActionVerificationEvent(
                    step=step,
                    tool_name=outcome.tool_name,
                    passed=False,
                    feedback=str(exc)[:_VERIFICATION_FEEDBACK_EVENT_MAX],
                    call_id=outcome.call_id,
                )
            )
            raise
        feedback = result.feedback[:_VERIFICATION_FEEDBACK_EVENT_MAX]
        self.events.emit(
            ActionVerificationEvent(
                step=step,
                tool_name=outcome.tool_name,
                passed=result.passed,
                feedback=feedback,
                call_id=outcome.call_id,
            )
        )
        if not result.passed:
            observation = f"{observation}\n\nVerification failed: {feedback}"
            return observation, True
        return observation, False

    async def _safe_action_verify(
        self,
        verifier: AbstractActionVerifier,
        context: VerificationContext,
        *,
        step: int,
    ) -> VerificationResult:
        """Invoke the action verifier and wrap consumer bugs.

        A verifier that raises a FairlibError (e.g. a nested adapter
        call that failed) propagates uncaught - the framework's typed-
        error contract takes precedence. Any other exception, or a
        return that is not a VerificationResult with str feedback, is
        treated as a consumer bug and wrapped in ActionVerificationError.
        """
        try:
            result = await verifier.averify(context)
            if not isinstance(result, VerificationResult):
                raise ActionVerificationError(
                    f"Action verifier returned {type(result).__name__} on "
                    f"step {step} for tool '{context.tool_name}'; "
                    f"expected VerificationResult.",
                    step=step,
                    tool_name=context.tool_name,
                )
            if not isinstance(result.feedback, str):
                raise ActionVerificationError(
                    f"Action verifier returned non-str feedback "
                    f"({type(result.feedback).__name__}) on step {step} "
                    f"for tool '{context.tool_name}'.",
                    step=step,
                    tool_name=context.tool_name,
                )
            return result
        except FairlibError:
            raise
        except Exception as exc:
            raise ActionVerificationError(
                f"Action verifier raised on step {step} for tool "
                f"'{context.tool_name}': {exc!r}.",
                step=step,
                tool_name=context.tool_name,
            ) from exc

    # ======================================================================
    # Final-answer validation and corrective retry
    # ======================================================================

    async def _safe_validate(
        self, validator: Validator, response: str, *, attempt: int
    ) -> Verdict:
        """Invoke the validator and wrap non-FairlibError exceptions in
        ValidatorError.

        A validator that raises a FairlibError (e.g., a nested adapter
        call that failed) propagates uncaught - the framework's typed-
        error contract takes precedence over the validator's "I errored"
        signal. Any other exception is treated as a consumer bug and
        wrapped in ValidatorError, which aborts the retry loop.
        """
        try:
            return await validator(response)
        except FairlibError:
            raise
        except Exception as exc:
            raise ValidatorError(
                f"Validator raised on attempt {attempt}: {exc!r}.",
                attempt=attempt,
            ) from exc

    async def _retry_via_direct_llm(
        self, *, previous_response: str, feedback: str
    ) -> str:
        """Direct LLM rewrite of a rejected final answer.

        Assembles a message list of [role system, *history, rejected
        assistant turn, feedback user turn] and invokes the model - via
        ainvoke, or via the streaming consumption path (source
        VALIDATOR_REWRITE, no step) when the agent's stream flag is on;
        the returned text is identical either way. The planner is
        bypassed; tools do not re-run. The rejected response is shown
        ephemerally - passed to this call but never committed to
        memory. The framing tells the LLM that the reasoning and tool
        observations earlier in history are correct and only the
        wrap-up should change.
        """
        history = await self.memory.aget_history()
        system_msg = Message(
            role="system",
            content=self.role_description,
        )
        rejected_turn = Message(
            role="assistant",
            content=previous_response,
        )
        feedback_msg = Message(
            role="user",
            content=(
                f"Your previous response was rejected. Reason: {feedback}\n\n"
                "Keep the work and reasoning above intact - they are correct. "
                "Only the way you presented your answer to the user needs to "
                "change. Address the user directly and apply the rejection "
                "reason above."
            ),
        )
        rewrite_messages = [system_msg, *history, rejected_turn, feedback_msg]
        try:
            if self._stream:
                # Streaming consumption of the same call: the rewrite is
                # pure final-answer text, emitted as ModelStream events
                # with source VALIDATOR_REWRITE and no step (the rewrite
                # happens after the loop).
                return await consume_model_stream(
                    self.llm,
                    rewrite_messages,
                    events=self.events,
                    source=StreamSource.VALIDATOR_REWRITE,
                )
            response_msg = await self.llm.ainvoke(rewrite_messages)
        except DegradedResponse as exc:
            # Same contract as the planner path: every degraded LLM call
            # is emitted as an event before the typed error propagates.
            self._emit_degraded_response(exc)
            raise
        content = response_msg.content
        # Parity with the streaming branch: consume_model_stream
        # accumulates non-text content as "", so the ainvoke path returns
        # the same rather than leaking a non-string object into the
        # str-typed validator retry loop.
        return content if isinstance(content, str) else ""

    # ======================================================================
    # Event emission helpers
    # ======================================================================

    def _emit_degraded_response(self, exc: DegradedResponse) -> None:
        """Emit a DegradedResponseEvent for a degraded LLM call.

        Observability only, not control flow: the caller re-raises the
        exception right after. Emitting here (the agent owns the bus)
        keeps adapters bus-free while ensuring no degradation is silent.
        """
        self.events.emit(
            DegradedResponseEvent(
                kind=exc.kind.value,
                provider=exc.provider,
                retryable=exc.retryable,
                should_compress=exc.should_compress,
                retry_after=exc.retry_after,
                status_code=exc.status_code,
                message=str(exc),
            )
        )

    def _maybe_emit_response_repeat(
        self,
        *,
        previous: str,
        current: str,
        attempt: int,
        threshold: float,
    ) -> None:
        """Emit a ResponseRepeatEvent on the agent's bus when consecutive
        validator-retry responses cross the similarity threshold.

        Detection-only: the event fires; the framework does not abort. The
        bus handles subscriber-exception isolation on its own.
        """
        similarity = difflib.SequenceMatcher(None, previous, current).ratio()
        if similarity < threshold:
            return

        event = ResponseRepeatEvent(
            previous=previous,
            current=current,
            similarity=similarity,
            threshold=threshold,
            attempt=attempt,
        )
        self.events.emit(event)
