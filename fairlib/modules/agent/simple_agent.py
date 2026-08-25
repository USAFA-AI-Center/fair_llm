# fairlib.modules.agent/simple_agent.py

"""SimpleAgent, the framework's reasoning agent.

SimpleAgent composes a planner, a tool executor, and a memory into the ReAct
loop: plan, act, observe, repeat until the planner returns a final answer.
arun() is the single entry point. With a validator, the final answer is
handed to the consumer's async validator and, on rejection, rewritten by a
direct model call that keeps the run's history; the planner and tools do
not re-run, and rejected answers never reach memory.

The per-step machinery lives in sibling modules: turn_normalize (input and
plan shapes), hooks (lifecycle interception), tool_retry (re-dispatch),
verification (post-action checks), and screening (the shared outcome shape).
"""

import dataclasses
import difflib
from typing import List, Optional, Tuple, Union

from fairlib.core.base_agent import BaseAgent
from fairlib.core.errors import (
    ConfigurationError,
    DegradedResponse,
    FairlibError,
    InvalidAgentInputError,
    MaxStepsExceeded,
    PlannerParseError,
    ToolInvocationError,
    ValidatorError,
    ValidatorRejectedError,
)
from fairlib.core.tool_observations import synthetic_tool_observation
from fairlib.core.event_bus import AgentEventBus
from fairlib.core.events import (
    AgentStepEvent,
    DegradedResponseEvent,
    GuardType,
    LifecycleHookPoint,
    LoopGuardTrippedEvent,
    PlannerParseErrorEvent,
    ResponseRepeatEvent,
    StreamSource,
    UnverifiedCompletionEvent,
    Validator,
    Verdict,
)
from fairlib.core.interfaces.action_verifier import (
    AbstractActionVerifier,
    ActionVerifier,
)
from fairlib.core.interfaces.lifecycle_hooks import (
    AbstractLifecycleHooks,
    LifecycleHookRunner,
)
from fairlib.core.interfaces.event_bus import AbstractEventBus
from fairlib.core.interfaces.executor import (
    AbstractToolExecutor,
    ToolCallResult,
)
from fairlib.core.interfaces.llm import AbstractChatModel
from fairlib.core.interfaces.memory import AbstractMemory
from fairlib.core.interfaces.planner import AbstractPlanner
from fairlib.core.message import Action, FinalAnswer, Message
from fairlib.core.streaming import consume_model_stream
from fairlib.core.capabilities import AgentCapability
from fairlib.core.limits import bounded, limit
from fairlib.core.log import get_logger
from fairlib.modules.agent.hooks import (
    apply_post_tool_hook,
    run_pre_model_hook,
    run_pre_tool_hook,
    warn_if_hooks_register_no_points,
)
from fairlib.modules.agent.screening import ToolCallScreeningOutcome, feedback_cap
from fairlib.modules.agent.tool_retry import retry_retryable_tool_failures
from fairlib.modules.agent.turn_normalize import normalize_step, normalize_user_input
from fairlib.modules.agent.verification import coerce_action_verifier, verify_observation

logger = get_logger(__name__)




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
        # A toolless agent still needs an executor over an empty registry.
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
        # The agent binds its bus into the llm, planner, and executor so every
        # collaborator emits where this agent's subscribers listen. An executor
        # already bound to a different bus is a conflict, not a fallback: its
        # tool events would land where no subscriber sees them.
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
            self.tool_executor.bind_event_bus(self.events)
        self.llm.bind_event_bus(self.events)
        self.planner.bind_event_bus(self.events)

        # Loop guards are always on; they detect repetition and runs of
        # failures across turns, and a verification rejection counts as a
        # failure.
        self.repeat_signature_threshold = repeat_signature_threshold
        self.consecutive_error_threshold = consecutive_error_threshold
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
        self._action_verifier = coerce_action_verifier(action_verifier)
        warn_if_hooks_register_no_points(lifecycle_hooks)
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

        user_msg, current_request = normalize_user_input(user_input)
        active_verifier = coerce_action_verifier(action_verifier)
        if active_verifier is None:
            active_verifier = self._action_verifier
        active_hooks = lifecycle_hooks
        if active_hooks is None:
            active_hooks = self._lifecycle_hooks
        else:
            warn_if_hooks_register_no_points(active_hooks)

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

        # The user message is committed up front; the first cycle commits its
        # tool observations as it goes and hands back the final answer so a
        # rejection drops it cleanly.
        self.memory.add_message(user_msg)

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

        # Retries are direct model rewrites over the same history; the
        # planner is bypassed and tools do not re-run.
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

        # The runner owns hook invocation and audit events; the agent builds
        # contexts and applies results. Unregistered points are skipped.
        hook_runner = LifecycleHookRunner(
            emit=self.events.emit,
            audit_max_len=feedback_cap(),
        )
        active_points: "frozenset[LifecycleHookPoint]" = (
            lifecycle_hooks.registered_points()
            if lifecycle_hooks is not None
            else frozenset()
        )

        _consecutive_parse_failures = 0

        # Loop-guard state (detection only; max_steps is the hard ceiling).
        # A turn's signature is the tuple of its (tool_name, tool_input) pairs.
        _last_action_signature: Optional[Tuple[Tuple[str, object], ...]] = None
        _repeat_signature_count = 0
        _consecutive_tool_errors = 0
        _repeat_signature_tripped = False
        _consecutive_error_tripped = False
        # Tallies for the unverified-completion check.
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

            current_request, blocked_answer = await run_pre_model_hook(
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

            # A parse error is re-prompted within max_parse_attempts; a
            # degraded model call propagates at once. A malformed plan shape
            # takes the same re-prompt path as unparseable text.
            try:
                plan_result = await self.planner.aplan(
                    history, current_request, step=step
                )
                if isinstance(plan_result, FinalAnswer):
                    normalized_step = None
                else:
                    normalized_step = normalize_step(
                        plan_result, max_actions_per_turn=self._max_actions_per_turn
                    )
                _consecutive_parse_failures = 0
            except DegradedResponse as exc:
                self._emit_degraded_response(exc)
                raise
            except PlannerParseError as exc:
                _consecutive_parse_failures += 1
                # will_retry also needs a step left to retry into; a parse
                # error on the final step ends in MaxStepsExceeded.
                retry_budget_remaining = (
                    _consecutive_parse_failures < self._max_parse_attempts
                )
                will_retry = retry_budget_remaining and step < self.max_steps - 1
                raw_output = getattr(exc, "raw_output", None)
                if raw_output is not None:
                    raw_output = bounded(
                        raw_output, limit("limits", "agent", "max_event_raw_output_chars")
                    )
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
                    # The correction carries the parse error's wording so the
                    # model can fix the specific problem; the raw response is
                    # not replayed.
                    retry_msg = Message(
                        role="system",
                        content=(
                            "Your previous response could not be used: "
                            f"{str(exc)[:500]} Restate your thought process "
                            "and try again. You MUST adhere to formatting "
                            "instructions!"
                        ),
                    )
                    # Commit the pending user turn before the correction so
                    # history keeps conversational order; the retry then runs
                    # as a continuation step.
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

            # Every non-final step: dispatch the batch, build observations,
            # update guards, commit once. A single call is a batch of one.
            thought, actions = normalized_step
            logger.info("Thought: %s", thought.text)
            logger.info(
                "Action: %d tool call(s) [%s]",
                len(actions),
                ", ".join(a.tool_name for a in actions),
            )

            # Repeat-signature guard, edge-triggered: fires once when the same
            # turn signature reaches the threshold, resets when it changes.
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

            # The planner owns its memory format, so it serializes its own plan.
            turn_messages.append(self.planner.format_turn_for_memory(plan_result))

            # Pre-tool hooks run over the whole turn before dispatch; a veto
            # becomes a synthetic failed outcome without dispatch.
            resolved_actions: List[Action] = []
            veto_by_index: dict[int, str] = {}
            for idx, act in enumerate(actions):
                resolved, veto_observation = await run_pre_tool_hook(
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

            # The one dispatch path. The executor schedules the batch by side
            # effect, returns one result per action in order, and emits the
            # per-call events; a vetoed call never reaches it, so call_indices
            # keeps the survivors' original turn positions on those events.
            dispatch_failure: Optional[Exception] = None
            results: List[ToolCallResult] = []
            if dispatch_actions:
                try:
                    results = await self.tool_executor.aexecute_batch(
                        dispatch_actions,
                        step=step,
                        call_indices=(dispatch_indices if veto_by_index else None),
                        original_batch_size=(len(actions) if veto_by_index else None),
                    )
                except Exception as exc:
                    # A tool failure is a failed result by contract, so a
                    # raise here means a broken executor.
                    dispatch_failure = exc
            if dispatch_failure is None and len(results) != len(dispatch_actions):
                dispatch_failure = ConfigurationError(
                    f"Tool executor returned {len(results)} results for "
                    f"{len(dispatch_actions)} actions; aexecute_batch must "
                    "return exactly one result per action, in order."
                )
            if dispatch_failure is not None:
                if isinstance(dispatch_failure, FairlibError):
                    raise dispatch_failure
                raise ConfigurationError(
                    "Tool executor raised an untyped error during batch "
                    f"dispatch: {dispatch_failure}"
                ) from dispatch_failure
            if self.max_tool_retries > 0 and dispatch_actions:
                results = await retry_retryable_tool_failures(
                    tool_executor=self.tool_executor,
                    events=self.events,
                    max_tool_retries=self.max_tool_retries,
                    dispatch_actions=dispatch_actions,
                    dispatch_indices=dispatch_indices,
                    results=results,
                    step=step,
                    original_batch_size=len(actions),
                )
            # One ToolCallScreeningOutcome per call in turn order: a vetoed
            # call is a synthetic failure that never dispatched, and a missing
            # observation is a synthesized failure.
            dispatch_result_by_index = dict(zip(dispatch_indices, results))
            outcomes: List[ToolCallScreeningOutcome] = []
            for idx, act in enumerate(resolved_actions):
                if idx in veto_by_index:
                    outcomes.append(
                        ToolCallScreeningOutcome(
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
                    ToolCallScreeningOutcome(
                        tool_name=result.tool_name,
                        observation=result.observation,
                        succeeded=result.succeeded,
                        tool_input=act.tool_input,
                        call_id=result.call_id,
                        dispatched=True,
                        batch_index=idx,
                    )
                )

            # One observation per outcome, in call order, formatted by the
            # planner. A verification rejection counts as a failure for the
            # guards and tallies.
            verification_failed_flags: List[bool] = []
            adjusted_outcomes: List[ToolCallScreeningOutcome] = []
            for outcome in outcomes:
                outcome = await apply_post_tool_hook(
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
                    observation, verification_failed = await verify_observation(
                        events=self.events,
                        action_verifier=action_verifier,
                        step=step,
                        outcome=outcome,
                    )
                verification_failed_flags.append(verification_failed)
                if outcome.succeeded and not verification_failed:
                    logger.info("Observation: %s", observation)
                else:
                    logger.error(observation)
                turn_messages.append(
                    self.planner.format_observation_for_memory(
                        outcome.tool_name,
                        observation,
                        call_id=outcome.call_id,
                    )
                )

            _tool_attempts += len(adjusted_outcomes)
            _tool_successes += sum(
                1
                for o, vf in zip(adjusted_outcomes, verification_failed_flags)
                if o.succeeded and not vf
            )

            # Consecutive-error guard, edge-triggered: a turn with any failed
            # or rejected call counts as one error, a clean turn resets.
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

            # None is the planner's continuation signal for follow-up steps.
            current_request = None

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
        logger.info("Thought: %s", final_answer_text)
        logger.info(
            "Action: Final Answer (lifecycle hook veto)"
            if veto
            else "Action: Final Answer"
        )
        # An answer after tool attempts with no success asserts a result no
        # tool produced; the event lets consumers flag it.
        if tool_attempts > 0 and tool_successes == 0:
            self.events.emit(
                UnverifiedCompletionEvent(
                    tool_attempts=tool_attempts,
                    tool_failures=tool_attempts,
                    step=step,
                    output=final_answer_text,
                )
            )
        final_msg = self.planner.format_turn_for_memory(final_answer)
        if commit_final_answer:
            turn_messages.append(final_msg)
            for msg in turn_messages:
                self.memory.add_message(msg)
            return final_answer_text, None
        # The final answer is handed back for the caller to commit on approval.
        for msg in turn_messages:
            self.memory.add_message(msg)
        return final_answer_text, final_msg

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
                return await consume_model_stream(
                    self.llm,
                    rewrite_messages,
                    events=self.events,
                    source=StreamSource.VALIDATOR_REWRITE,
                )
            response_msg = await self.llm.ainvoke(rewrite_messages)
        except DegradedResponse as exc:
            self._emit_degraded_response(exc)
            raise
        content = response_msg.content
        # Non-text content is "" here, matching the streaming branch.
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
