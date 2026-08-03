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
import copy
import difflib
import logging
from typing import Any, List, NamedTuple, Optional, Tuple, Union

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
    LifecycleHookAction,
    LifecycleHookEvent,
    LifecycleHookPoint,
    LoopGuardTrippedEvent,
    PlannerParseErrorEvent,
    ResponseRepeatEvent,
    ToolCallPostEvent,
    ToolCallPreEvent,
    UnverifiedCompletionEvent,
    Validator,
    Verdict,
)
from fairlib.core.interfaces.action_verifier import (
    AbstractActionVerifier,
    ActionVerifier,
    CallableActionVerifier,
    VerificationContext,
    VerificationResult,
)
from fairlib.core.interfaces.lifecycle_hooks import (
    AbstractLifecycleHooks,
    HookResult,
    PostToolHookContext,
    PreModelHookContext,
    PreToolHookContext,
    serialize_hook_audit_value,
)
from fairlib.core.interfaces.event_bus import AbstractEventBus
from fairlib.core.interfaces.executor import AbstractToolExecutor, ToolCallResult
from fairlib.core.interfaces.llm import AbstractChatModel
from fairlib.core.interfaces.memory import AbstractMemory
from fairlib.core.interfaces.planner import AbstractPlanner
from fairlib.core.message import Action, FinalAnswer, Message, Thought, ToolCallBatch
from fairlib.core.capabilities import AgentCapability

logger = logging.getLogger(__name__)


class _CallOutcome(NamedTuple):
    """One dispatched call's outcome, normalized across the two dispatch prongs.

    The single-call prong (aexecute) and the batch prong (aexecute_batch)
    surface failures differently - a raised typed error versus a ToolCallResult
    with succeeded False. Both prongs convert to this shape so the observation
    build, loop guards, tallies, and memory commit are written exactly once.
    """

    tool_name: str
    observation: str
    succeeded: bool
    tool_input: object
    call_id: Optional[str] = None
    dispatched: bool = True
    batch_index: Optional[int] = None


# Upper bound on the raw planner output carried on PlannerParseErrorEvent.
# The verbatim model output can be large and may echo system or user
# context that triggered the parse failure; truncating before the event
# fans out to subscribers bounds both payload size and exposure. The full
# output remains on the raised PlannerParseError for in-process handling.
_RAW_OUTPUT_EVENT_MAX = 500
_VERIFICATION_FEEDBACK_EVENT_MAX = 500


class SimpleAgent(BaseAgent):
    """
    An agent that uses a planner to reason and act in a loop. It can be
    configured to be stateful (for conversations) or stateless (for
    single-task execution as a worker).
    """
    def __init__(
        self,
        llm: AbstractChatModel,
        planner: AbstractPlanner,
        tool_executor: AbstractToolExecutor,
        memory: AbstractMemory,
        max_steps: int = 10,
        stateless: bool = False,
        capability: Optional['AgentCapability'] = None,
        role_description: Optional[str] = None,
        *,
        events: Optional[AbstractEventBus] = None,
        repeat_signature_threshold: int = 3,
        consecutive_error_threshold: int = 3,
        max_actions_per_turn: Optional[int] = None,
        max_parse_retries: int = 2,
        action_verifier: Optional[Union[AbstractActionVerifier, ActionVerifier]] = None,
        lifecycle_hooks: Optional[AbstractLifecycleHooks] = None,
    ):
        """
        Initializes the SimpleAgent.

        Args:
            llm: The language model that powers the agent's planner.
            planner: The planning component that decides the next action.
            tool_executor: The component that executes tool actions.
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
                claim true, an executor that was wired with a DIFFERENT
                bus is rejected at construction (ConfigurationError), and
                when the executor has no bus of its own the agent emits
                the per-call tool events for batch turns itself.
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
            max_parse_retries: Maximum consecutive PlannerParseError failures
                allowed before propagating the error (not the number of
                re-prompts). Default 2 means one re-prompt, then propagate on
                the second consecutive failure.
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
        """
        self.llm = llm
        self.planner = planner
        self.tool_executor = tool_executor
        self.memory = memory
        self.max_steps = max_steps
        self.stateless = stateless
        self.capability = capability
        self.role_description: str = "A helpful AI assistant."
        self.events: AbstractEventBus = events if events is not None else AgentEventBus()
        # Tool events from batch dispatch must land where this agent's
        # subscribers listen. An executor wired to a different bus would emit
        # them somewhere no consumer sees - reject that loudly here rather
        # than losing audit events silently at runtime. The isinstance gate
        # (not a truthiness check) keeps spec'd mocks in tests from tripping
        # this: a MagicMock attribute is not an AbstractEventBus.
        exec_bus = getattr(tool_executor, "event_bus", None)
        if isinstance(exec_bus, AbstractEventBus) and exec_bus is not self.events:
            raise ConfigurationError(
                "SimpleAgent and its ToolExecutor were constructed with "
                "different event buses; per-call tool events from batch "
                "dispatch would land on a bus no subscriber sees. Pass the "
                "same bus to both, or omit events on the executor."
            )
        self._executor_owns_tool_events = (
            isinstance(exec_bus, AbstractEventBus) and exec_bus is self.events
        )
        self.llm.bind_event_bus(self.events)
        if hasattr(self.planner, "bind_event_bus"):
            self.planner.bind_event_bus(self.events)
        self.repeat_signature_threshold = repeat_signature_threshold
        self.consecutive_error_threshold = consecutive_error_threshold
        if max_actions_per_turn is None:
            # Fall back to the centralized config so the ceiling lives in the
            # Pydantic schema. Imported lazily so the agent stays
            # constructable without loading settings when the knob is passed
            # explicitly.
            from fairlib.core.config import settings

            max_actions_per_turn = settings.tool_dispatch.max_actions_per_turn
        self._max_actions_per_turn = max(1, int(max_actions_per_turn))
        self._max_parse_retries = max(1, int(max_parse_retries))
        self._action_verifier = self._coerce_action_verifier(action_verifier)
        self._lifecycle_hooks = lifecycle_hooks
        self._checkpoints = []

    def _normalize_user_input(
        self, user_input: Union[str, Message]
    ) -> Tuple[Message, str]:
        """Normalize the public user_input to (Message, current_request).

        Same role contract for both the no-validator and validator paths
        of arun(): only Messages with role="user" are accepted at the
        public entry point.
        """
        if isinstance(user_input, Message):
            if user_input.role != "user":
                raise InvalidAgentInputError(
                    f"SimpleAgent received a Message with role="
                    f"{user_input.role!r}; the user-turn entry point "
                    f"requires role='user'."
                )
            return user_input, user_input.content
        return Message(role="user", content=user_input), user_input

    def _normalize_step(
        self, plan_result: object
    ) -> Tuple[Thought, Tuple[Action, ...]]:
        """Normalize any non-final plan step to (thought, actions).

        A bare (Thought, Action) tuple becomes a one-action turn and a
        ToolCallBatch passes its actions through, so the loop runs one body
        for both shapes. Anything else is a malformed plan and raises the
        typed error the retry path routes on.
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
        try:
            thought, action = plan_result
        except (ValueError, TypeError) as exc:
            logger.error(
                "Planner returned a value that is neither a FinalAnswer, a "
                "(Thought, Action) tuple, nor a ToolCallBatch: %r",
                plan_result,
            )
            raise PlannerParseError(
                "Planner returned a malformed plan_result. The planner "
                "contract requires a FinalAnswer, a (Thought, Action) tuple, "
                "or a ToolCallBatch.",
                raw_output=repr(plan_result),
            ) from exc
        return thought, (action,)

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
        reached. This matches v0.3.2 behavior exactly.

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
                None preserves the v0.3.2 arun() contract - no
                validation, no retries.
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
                kwarg has no effect on the v0.3.2 fast path.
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
            ToolInvocationError: when a tool's use() or ause() method
                fails during the first ReAct cycle. Not raised from
                validator retries - those do not invoke tools.
            MaxStepsExceeded: when the first ReAct cycle reaches
                max_steps without the planner producing a FinalAnswer.
            ConfigurationError: when the wired tool executor breaks the
                batch contract during a multi-action turn - it returned a
                result list not aligned 1:1 with the actions, or raised
                an untyped error from aexecute_batch.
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
                subtype propagates unwrapped.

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

        # Fast path: no validator, byte-identical to v0.3.2 arun().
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

    @staticmethod
    def _coerce_action_verifier(
        verifier: Optional[Union[AbstractActionVerifier, ActionVerifier]],
    ) -> Optional[AbstractActionVerifier]:
        if verifier is None:
            return None
        if isinstance(verifier, AbstractActionVerifier):
            return verifier
        return CallableActionVerifier(verifier)

    @staticmethod
    def _truncate_hook_text(text: str) -> str:
        return text[:_VERIFICATION_FEEDBACK_EVENT_MAX]

    @staticmethod
    def _serialize_hook_audit_value(value: Any) -> str:
        return serialize_hook_audit_value(value, max_len=_VERIFICATION_FEEDBACK_EVENT_MAX)

    @staticmethod
    def _lifecycle_hook_action(
        hook_point: LifecycleHookPoint, result: HookResult
    ) -> LifecycleHookAction:
        if not result.proceed:
            return LifecycleHookAction.VETO
        if (
            hook_point is LifecycleHookPoint.PRE_MODEL
            and result.override_request is not None
        ):
            return LifecycleHookAction.MODIFY
        if (
            hook_point is LifecycleHookPoint.PRE_TOOL
            and result.override_tool_input is not None
        ):
            return LifecycleHookAction.MODIFY
        if (
            hook_point is LifecycleHookPoint.POST_TOOL
            and result.override_observation is not None
        ):
            return LifecycleHookAction.MODIFY
        return LifecycleHookAction.PROCEED

    @staticmethod
    def _hook_modified_audit_value(
        hook_point: LifecycleHookPoint, result: HookResult
    ) -> str:
        if (
            hook_point is LifecycleHookPoint.PRE_MODEL
            and result.override_request is not None
        ):
            return SimpleAgent._serialize_hook_audit_value(result.override_request)
        if (
            hook_point is LifecycleHookPoint.PRE_TOOL
            and result.override_tool_input is not None
        ):
            return SimpleAgent._serialize_hook_audit_value(
                result.override_tool_input
            )
        if (
            hook_point is LifecycleHookPoint.POST_TOOL
            and result.override_observation is not None
        ):
            return SimpleAgent._serialize_hook_audit_value(
                result.override_observation
            )
        return ""

    def _emit_lifecycle_hook_event(
        self,
        *,
        step: int,
        hook_point: LifecycleHookPoint,
        result: HookResult,
        tool_name: str = "",
        call_id: Optional[str] = None,
        original_value: str = "",
        modified_value: str = "",
        batch_index: Optional[int] = None,
    ) -> None:
        self.events.emit(
            LifecycleHookEvent(
                step=step,
                hook_point=hook_point,
                action=self._lifecycle_hook_action(hook_point, result),
                reason=self._truncate_hook_text(result.reason),
                tool_name=tool_name,
                call_id=call_id,
                batch_index=batch_index,
                original_value=original_value,
                modified_value=modified_value,
            )
        )

    async def _safe_lifecycle_hook(
        self,
        hooks: AbstractLifecycleHooks,
        hook_point: LifecycleHookPoint,
        context: PreModelHookContext | PreToolHookContext | PostToolHookContext,
        *,
        step: int,
        tool_name: str = "",
    ) -> HookResult:
        try:
            if hook_point is LifecycleHookPoint.PRE_MODEL:
                assert isinstance(context, PreModelHookContext)
                result = await hooks.pre_model(context)
            elif hook_point is LifecycleHookPoint.PRE_TOOL:
                assert isinstance(context, PreToolHookContext)
                result = await hooks.pre_tool(context)
            else:
                assert isinstance(context, PostToolHookContext)
                result = await hooks.post_tool(context)
            if not isinstance(result, HookResult):
                raise LifecycleHookError(
                    f"Lifecycle hook returned {type(result).__name__} on "
                    f"step {step} at {hook_point.value}; expected HookResult.",
                    step=step,
                    hook_point=hook_point.value,
                )
            self._validate_hook_result_fields(
                result, step=step, hook_point=hook_point
            )
            return result
        except FairlibError:
            raise
        except Exception as exc:
            raise LifecycleHookError(
                f"Lifecycle hook raised on step {step} at "
                f"{hook_point.value}: {exc!r}.",
                step=step,
                hook_point=hook_point.value,
            ) from exc

    @staticmethod
    def _validate_hook_result_fields(
        result: HookResult, *, step: int, hook_point: LifecycleHookPoint
    ) -> None:
        if not isinstance(result.reason, str):
            raise LifecycleHookError(
                f"Lifecycle hook returned non-str reason "
                f"({type(result.reason).__name__}) on step {step} at "
                f"{hook_point.value}.",
                step=step,
                hook_point=hook_point.value,
            )
        if result.override_request is not None and not isinstance(
            result.override_request, str
        ):
            raise LifecycleHookError(
                f"Lifecycle hook returned non-str override_request on step "
                f"{step} at {hook_point.value}.",
                step=step,
                hook_point=hook_point.value,
            )
        if result.override_observation is not None and not isinstance(
            result.override_observation, str
        ):
            raise LifecycleHookError(
                f"Lifecycle hook returned non-str override_observation on "
                f"step {step} at {hook_point.value}.",
                step=step,
                hook_point=hook_point.value,
            )

    async def _invoke_lifecycle_hook(
        self,
        *,
        lifecycle_hooks: AbstractLifecycleHooks,
        hook_point: LifecycleHookPoint,
        context: PreModelHookContext | PreToolHookContext | PostToolHookContext,
        step: int,
        tool_name: str = "",
        call_id: Optional[str] = None,
        original_value: str = "",
        batch_index: Optional[int] = None,
    ) -> HookResult:
        try:
            result = await self._safe_lifecycle_hook(
                lifecycle_hooks,
                hook_point,
                context,
                step=step,
                tool_name=tool_name,
            )
        except Exception as exc:
            self._emit_lifecycle_hook_event(
                step=step,
                hook_point=hook_point,
                result=HookResult.veto(str(exc)),
                tool_name=tool_name,
                call_id=call_id,
                original_value=original_value,
                batch_index=batch_index,
            )
            raise
        modified_value = self._hook_modified_audit_value(hook_point, result)
        self._emit_lifecycle_hook_event(
            step=step,
            hook_point=hook_point,
            result=result,
            tool_name=tool_name,
            call_id=call_id,
            original_value=original_value,
            modified_value=modified_value,
            batch_index=batch_index,
        )
        return result

    async def _run_pre_model_hook(
        self,
        *,
        lifecycle_hooks: Optional[AbstractLifecycleHooks],
        step: int,
        history: List[Message],
        current_request: str,
    ) -> Tuple[str, Optional[FinalAnswer]]:
        if lifecycle_hooks is None:
            return current_request, None
        context = PreModelHookContext(
            step=step,
            history=tuple(history),
            current_request=current_request,
        )
        result = await self._invoke_lifecycle_hook(
            lifecycle_hooks=lifecycle_hooks,
            hook_point=LifecycleHookPoint.PRE_MODEL,
            context=context,
            step=step,
            original_value=self._serialize_hook_audit_value(current_request),
        )
        if not result.proceed:
            blocked = self._truncate_hook_text(
                result.reason or "Blocked by lifecycle hook"
            )
            return current_request, FinalAnswer(text=blocked)
        if result.override_request is not None and current_request:
            return result.override_request, None
        return current_request, None

    async def _run_pre_tool_hook(
        self,
        *,
        lifecycle_hooks: Optional[AbstractLifecycleHooks],
        step: int,
        action: Action,
        batch_index: Optional[int] = None,
    ) -> Tuple[Action, Optional[str]]:
        if lifecycle_hooks is None:
            return action, None
        context = PreToolHookContext(
            step=step,
            tool_name=action.tool_name,
            tool_input=copy.deepcopy(action.tool_input),
            call_id=action.call_id,
        )
        original_value = self._serialize_hook_audit_value(action.tool_input)
        result = await self._invoke_lifecycle_hook(
            lifecycle_hooks=lifecycle_hooks,
            hook_point=LifecycleHookPoint.PRE_TOOL,
            context=context,
            step=step,
            tool_name=action.tool_name,
            call_id=action.call_id,
            original_value=original_value,
            batch_index=batch_index,
        )
        if not result.proceed:
            reason = self._truncate_hook_text(
                result.reason or "blocked by lifecycle hook"
            )
            return action, synthetic_tool_observation(action.tool_name, reason)
        if result.override_tool_input is not None:
            return Action(
                tool_name=action.tool_name,
                tool_input=copy.deepcopy(result.override_tool_input),
                call_id=action.call_id,
            ), None
        return action, None

    async def _apply_post_tool_hook(
        self,
        *,
        lifecycle_hooks: Optional[AbstractLifecycleHooks],
        step: int,
        outcome: _CallOutcome,
        batch_index: Optional[int] = None,
    ) -> _CallOutcome:
        if lifecycle_hooks is None:
            return outcome
        context = PostToolHookContext(
            step=step,
            tool_name=outcome.tool_name,
            tool_input=copy.deepcopy(outcome.tool_input),
            observation=outcome.observation,
            succeeded=outcome.succeeded,
            call_id=outcome.call_id,
            dispatched=outcome.dispatched,
        )
        original_value = self._serialize_hook_audit_value(outcome.observation)
        result = await self._invoke_lifecycle_hook(
            lifecycle_hooks=lifecycle_hooks,
            hook_point=LifecycleHookPoint.POST_TOOL,
            context=context,
            step=step,
            tool_name=outcome.tool_name,
            call_id=outcome.call_id,
            original_value=original_value,
            batch_index=batch_index,
        )
        if not result.proceed:
            reason = self._truncate_hook_text(
                result.reason or "blocked by lifecycle hook"
            )
            observation = synthetic_tool_observation(outcome.tool_name, reason)
            return _CallOutcome(
                tool_name=outcome.tool_name,
                observation=observation,
                succeeded=False,
                tool_input=outcome.tool_input,
                call_id=outcome.call_id,
                dispatched=outcome.dispatched,
                batch_index=outcome.batch_index,
            )
        if result.override_observation is not None:
            return _CallOutcome(
                tool_name=outcome.tool_name,
                observation=result.override_observation,
                succeeded=outcome.succeeded,
                tool_input=outcome.tool_input,
                call_id=outcome.call_id,
                dispatched=outcome.dispatched,
                batch_index=outcome.batch_index,
            )
        return outcome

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

    async def _maybe_verify_observation(
        self,
        *,
        action_verifier: Optional[AbstractActionVerifier],
        step: int,
        outcome: _CallOutcome,
    ) -> Tuple[str, bool]:
        """Return (observation, verification_failed).

        verification_failed is True only when a verifier ran and rejected.

        Events may emit for a call whose turn later aborts before memory
        commit (e.g. batch dispatch failure after a prior outcome was
        verified); subscribers should treat emission as per-call audit,
        not as a guarantee that the turn was committed.
        """
        observation = outcome.observation
        if action_verifier is None or not outcome.succeeded:
            return observation, False

        context = VerificationContext(
            step=step,
            tool_name=outcome.tool_name,
            tool_input=copy.deepcopy(outcome.tool_input),
            observation=observation,
            succeeded=True,
            call_id=outcome.call_id,
        )
        try:
            result = await self._safe_action_verify(
                action_verifier, context, step=step
            )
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
            observation = (
                f"{observation}\n\nVerification failed: {feedback}"
            )
            return observation, True
        return observation, False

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
        assistant turn, feedback user turn] and calls llm.ainvoke. The
        planner is bypassed; tools do not re-run. The rejected response
        is shown ephemerally - passed to this call but never committed
        to memory. The framing tells the LLM that the reasoning and
        tool observations earlier in history are correct and only the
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
        try:
            response_msg = await self.llm.ainvoke(
                [system_msg, *history, rejected_turn, feedback_msg]
            )
        except DegradedResponse as exc:
            # Same contract as the planner path: every degraded LLM call
            # is emitted as an event before the typed error propagates.
            self._emit_degraded_response(exc)
            raise
        return response_msg.content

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

        _consecutive_parse_failures = 0

        # Loop-guard state. Detection only - these never break the loop;
        # max_steps remains the hard ceiling. Thresholds <= 0 disable.
        _last_action_signature: Optional[Tuple[str, object]] = None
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
                step=step,
                history=history,
                current_request=current_request,
            )
            if blocked_answer is not None:
                final_answer_text = blocked_answer.text
                logger.info(f"Thought: {final_answer_text}")
                logger.info("Action: Final Answer (lifecycle hook veto)")
                if _tool_attempts > 0 and _tool_successes == 0:
                    self.events.emit(
                        UnverifiedCompletionEvent(
                            tool_attempts=_tool_attempts,
                            tool_failures=_tool_attempts,
                            step=step,
                            output=final_answer_text,
                        )
                    )
                final_msg = self.planner.format_turn_for_memory(blocked_answer)
                if commit_final_answer:
                    turn_messages.append(final_msg)
                    for msg in turn_messages:
                        self.memory.add_message(msg)
                    return final_answer_text, None
                for msg in turn_messages:
                    self.memory.add_message(msg)
                return final_answer_text, final_msg

            # Parse errors are recoverable once via re-prompt; adapter
            # errors are not, and propagate immediately. After two
            # consecutive parse failures we give up and propagate too,
            # so the caller can route on the typed cause.
            try:
                plan_result = await self.planner.aplan(history, current_request)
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
                    _consecutive_parse_failures < self._max_parse_retries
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
                    self.memory.add_message(retry_msg)
                    continue
                logger.error(
                    "Planner failed %d consecutive times. Propagating "
                    "PlannerParseError to caller.",
                    _consecutive_parse_failures,
                )
                raise

            if isinstance(plan_result, FinalAnswer):
                final_answer_text = plan_result.text
                logger.info(f"Thought: {final_answer_text}")
                logger.info("Action: Final Answer")
                # The agent is declaring completion. If it attempted tools and
                # none ever succeeded, the answer asserts a result no tool
                # produced - a likely hallucinated success. Emit a typed event so
                # consumers can flag the answer rather than trust it. Detection
                # only, consistent with the loop guards: the loop still returns
                # the answer, but the degraded state is observable, not silent.
                if _tool_attempts > 0 and _tool_successes == 0:
                    self.events.emit(
                        UnverifiedCompletionEvent(
                            tool_attempts=_tool_attempts,
                            tool_failures=_tool_attempts,
                            step=step,
                            output=final_answer_text,
                        )
                    )
                # Dispatch memory serialization through the abstract
                # planner contract. The planner decides how its own
                # output must look in history so that the next turn's
                # prompt is consistent with its parser.
                final_msg = self.planner.format_turn_for_memory(plan_result)

                if commit_final_answer:
                    turn_messages.append(final_msg)
                    for msg in turn_messages:
                        self.memory.add_message(msg)
                    return final_answer_text, None

                # Commit everything in the pending buffer except the final
                # answer. Tool observations must persist (later steps in
                # this same loop already committed them); the user message
                # if present in the buffer also persists. The final answer
                # is returned to the caller for it to commit on validator
                # approval.
                for msg in turn_messages:
                    self.memory.add_message(msg)
                return final_answer_text, final_msg

            # Every non-final step runs one body: the thought plus ordered
            # actions tuple normalized above, dispatch, then build
            # observations, update guards, and commit exactly once. A
            # one-action turn keeps the plain aexecute path; only a turn
            # with several actions takes the batch scheduler.
            thought, actions = normalized_step
            logger.info(f"Thought: {thought.text}")
            if len(actions) == 1:
                logger.info(
                    f"Action: Using tool '{actions[0].tool_name}' "
                    f"with input '{actions[0].tool_input}'"
                )
            else:
                logger.info(
                    "Action: batch of %d tool calls [%s]",
                    len(actions),
                    ", ".join(a.tool_name for a in actions),
                )

            # Repeat-signature guard: detect when the planner asks for the
            # same turn signature step after step. The signature is the
            # ordered tuple of every (tool, input) in the turn, so it covers
            # a repeated single call and a repeated batch identically. The
            # guard is edge-triggered - it fires once on the step the counter
            # reaches the threshold, then stays armed but quiet on subsequent
            # repeats until the signature changes and resets.
            current_signature = tuple(
                (a.tool_name, a.tool_input) for a in actions
            )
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
            # round-trips its native shape (tuple stays tuple, batch stays
            # batch) through its own parser.
            turn_messages.append(
                self.planner.format_turn_for_memory(plan_result)
            )

            outcomes: List[_CallOutcome] = []
            if len(actions) == 1:
                action, veto_observation = await self._run_pre_tool_hook(
                    lifecycle_hooks=lifecycle_hooks,
                    step=step,
                    action=actions[0],
                    batch_index=0,
                )
                if veto_observation is not None:
                    outcomes.append(
                        _CallOutcome(
                            tool_name=action.tool_name,
                            observation=veto_observation,
                            succeeded=False,
                            tool_input=action.tool_input,
                            call_id=action.call_id,
                            dispatched=False,
                            batch_index=0,
                        )
                    )
                else:
                    # Hand the event a deep copy of the input. frozen=True blocks
                    # rebinding the event's field but not in-place mutation of a
                    # mutable input; without the copy a ToolCallPreEvent
                    # subscriber could mutate the dict the very next line
                    # dispatches to the tool.
                    self.events.emit(
                        ToolCallPreEvent(
                            step=step,
                            tool_name=action.tool_name,
                            tool_input=copy.deepcopy(action.tool_input),
                        )
                    )
                    _tool_error: Optional[ToolInvocationError] = None
                    observation_output: Optional[str] = None
                    try:
                        observation_output = await self.tool_executor.aexecute(
                            action.tool_name, action.tool_input
                        )
                    except asyncio.CancelledError:
                        # BaseException sibling; re-raise so task cancel is never swallowed.
                        raise
                    except ToolInvocationError as exc:
                        # Executor already typed the failure. render_observation
                        # is the single owner of the failure format (schema hint
                        # included for a validation rejection), so the stored
                        # text matches what any batch path produces for the same
                        # error.
                        observation_output = exc.render_observation()
                        _tool_error = exc
                    except Exception as exc:
                        # Executor raised an untyped error. Wrap it so the
                        # tool-failure channel is uniform regardless of which
                        # executor implementation is plugged in.
                        wrapped = ToolInvocationError.wrap(action.tool_name, exc)
                        observation_output = wrapped.render_observation()
                        _tool_error = wrapped

                    if observation_output is None:
                        _tool_error = _tool_error or ToolInvocationError(
                            synthetic_tool_observation(
                                action.tool_name,
                                "dispatch ended without a tool result",
                            ),
                            tool_name=action.tool_name,
                        )
                        observation_output = _tool_error.render_observation()

                    observation_str = observation_output
                    self.events.emit(
                        ToolCallPostEvent(
                            step=step,
                            tool_name=action.tool_name,
                            # Deep copy for the same reason as the pre event: a
                            # subscriber must not be able to reach back into the
                            # live action input through the event payload.
                            tool_input=copy.deepcopy(action.tool_input),
                            succeeded=_tool_error is None,
                            observation=observation_str,
                            error=_tool_error,
                            retryable=(
                                _tool_error.retryable
                                if _tool_error is not None
                                else None
                            ),
                        )
                    )
                    outcomes.append(
                        _CallOutcome(
                            tool_name=action.tool_name,
                            observation=observation_str,
                            succeeded=_tool_error is None,
                            tool_input=action.tool_input,
                            call_id=action.call_id,
                            batch_index=0,
                        )
                    )
            else:
                # Side-effect-aware batch dispatch. The executor schedules
                # read-only calls in parallel and mutating/external ones as
                # barriers, never raises per call, and returns one result per
                # action in original order (failure observations, schema hint
                # included, are rendered by ToolInvocationError.
                # render_observation at the executor boundary). When the
                # executor was wired with this agent's bus it emits the
                # per-call ToolCallPreEvent and ToolCallPostEvent (plus
                # ToolBatchScheduledEvent) at actual call time and emitting
                # here too would double-count; when it has no bus, the agent
                # emits the per-call pairs itself under the same payload
                # contract the executor follows: step carries the call's
                # index within the turn's batch (see core/events.py), pre
                # fires before dispatch, post carries the same result text
                # the memory commit wraps (the planner then prepends its
                # Observation: marker and any tool tag).
                veto_by_index: dict[int, str] = {}
                resolved_actions: List[Action] = []
                for idx, act in enumerate(actions):
                    resolved_action, veto_observation = await self._run_pre_tool_hook(
                        lifecycle_hooks=lifecycle_hooks,
                        step=step,
                        action=act,
                        batch_index=idx,
                    )
                    resolved_actions.append(resolved_action)
                    if veto_observation is not None:
                        veto_by_index[len(resolved_actions) - 1] = veto_observation

                dispatch_indices = [
                    idx
                    for idx in range(len(resolved_actions))
                    if idx not in veto_by_index
                ]
                dispatch_actions = [
                    resolved_actions[idx] for idx in dispatch_indices
                ]

                for idx, act in enumerate(resolved_actions):
                    if idx not in veto_by_index and not self._executor_owns_tool_events:
                        self.events.emit(
                            ToolCallPreEvent(
                                step=idx,
                                tool_name=act.tool_name,
                                tool_input=copy.deepcopy(act.tool_input),
                            )
                        )

                dispatch_failure: Optional[Exception] = None
                results: List[ToolCallResult] = []
                if dispatch_actions:
                    batch_kwargs: dict[str, object] = {}
                    if veto_by_index:
                        batch_kwargs["batch_step_indices"] = dispatch_indices
                        batch_kwargs["original_batch_size"] = len(resolved_actions)
                    try:
                        results = await self.tool_executor.aexecute_batch(
                            dispatch_actions,
                            **batch_kwargs,
                        )
                    except Exception as exc:
                        dispatch_failure = exc
                if dispatch_failure is None and dispatch_actions and len(
                    results
                ) != len(dispatch_actions):
                    # The 1:1 alignment is the batch contract every consumer
                    # below relies on: balanced call/observation pairing in
                    # history, event pairing, and guard tallies. A short or
                    # long result list is a broken executor - fail loudly
                    # rather than silently committing an unbalanced turn.
                    dispatch_failure = ConfigurationError(
                        f"Tool executor returned {len(results)} results for "
                        f"{len(dispatch_actions)} actions; aexecute_batch must return "
                        "exactly one result per action, in order."
                    )
                if dispatch_failure is not None:
                    # The turn is aborting, but the fallback pre events above
                    # already announced every call: close each pair with a
                    # failed post so the documented one-post-per-pre pairing
                    # holds for subscribers even on a broken executor.
                    if not self._executor_owns_tool_events:
                        failure_text = (
                            "Batch dispatch failed before results were "
                            f"returned: {dispatch_failure}"
                        )
                        for idx, act in enumerate(resolved_actions):
                            if idx in veto_by_index:
                                continue
                            self.events.emit(
                                ToolCallPostEvent(
                                    step=idx,
                                    tool_name=act.tool_name,
                                    tool_input=copy.deepcopy(act.tool_input),
                                    succeeded=False,
                                    observation=failure_text,
                                    error=None,
                                )
                            )
                    if isinstance(dispatch_failure, FairlibError):
                        raise dispatch_failure
                    raise ConfigurationError(
                        "Tool executor raised an untyped error during batch "
                        f"dispatch: {dispatch_failure}"
                    ) from dispatch_failure
                dispatch_result_by_index: dict[int, ToolCallResult] = {}
                for dispatch_idx, result_idx in enumerate(dispatch_indices):
                    dispatch_result_by_index[result_idx] = results[dispatch_idx]
                for idx, act in enumerate(resolved_actions):
                    if idx in veto_by_index:
                        outcomes.append(
                            _CallOutcome(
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
                        observation_str = error.render_observation()
                        succeeded = False
                    else:
                        observation_str = str(result.observation)
                        succeeded = result.succeeded
                        error = result.error
                    if not self._executor_owns_tool_events:
                        self.events.emit(
                            ToolCallPostEvent(
                                step=idx,
                                tool_name=result.tool_name,
                                tool_input=copy.deepcopy(
                                    act.tool_input
                                ),
                                succeeded=succeeded,
                                observation=observation_str,
                                error=error,
                                retryable=(
                                    error.retryable if error is not None else None
                                ),
                            )
                        )
                    outcomes.append(
                        _CallOutcome(
                            tool_name=result.tool_name,
                            observation=observation_str,
                            # succeeded is the value computed above: False when
                            # the observation was synthesized for a missing
                            # result, so a synthetic result never reads as a
                            # success. call_id carries the provider id through
                            # even that synthetic path.
                            succeeded=succeeded,
                            tool_input=act.tool_input,
                            call_id=result.call_id,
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
            adjusted_outcomes: List[_CallOutcome] = []
            for outcome in outcomes:
                outcome = await self._apply_post_tool_hook(
                    lifecycle_hooks=lifecycle_hooks,
                    step=step,
                    outcome=outcome,
                    batch_index=outcome.batch_index,
                )
                adjusted_outcomes.append(outcome)
                observation, verification_failed = await self._maybe_verify_observation(
                    action_verifier=action_verifier,
                    step=step,
                    outcome=outcome,
                )
                verification_failed_flags.append(verification_failed)
                if outcome.succeeded and not verification_failed:
                    logger.info(f"Observation: {observation}")
                else:
                    logger.error(observation)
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
            current_request = ""

        # Loop ended without a FinalAnswer. Raise so the caller can
        # route on cause and inspect partial_history if desired.
        exc = MaxStepsExceeded(
            self.max_steps,
            partial_history=await self.memory.aget_history(),
        )
        logger.warning(str(exc))
        raise exc
