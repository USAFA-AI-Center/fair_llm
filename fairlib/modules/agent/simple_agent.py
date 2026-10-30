# <NOT_REVIEWED>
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
import uuid
from typing import (
    Any,
    Dict,
    List,
    Mapping,
    NamedTuple,
    NoReturn,
    Optional,
    Sequence,
    Tuple,
    Union,
)

from fairlib.core.base_agent import BaseAgent
from fairlib.core.budget import CostBudget, require_cost_budget
from fairlib.core.errors import (
    ConfigurationError,
    DegradedResponse,
    FairlibError,
    InvalidAgentInputError,
    LoopGuardStoppedError,
    MaxStepsExceeded,
    PlannerParseError,
    PromptConfigurationUnsupportedError,
    ToolInvocationError,
    ValidatorError,
    ValidatorRejectedError,
)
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
    TruncatedFinalAnswerEvent,
    UnverifiedCompletionEvent,
    Validator,
    Verdict,
)
from fairlib.core.generation_options import checked_generation_options
from fairlib.core.interfaces.action_verifier import ActionVerifier
from fairlib.core.interfaces.event_bus import AbstractEventBus
from fairlib.core.interfaces.executor import (
    AbstractToolExecutor,
    ToolCallResult,
)
from fairlib.core.interfaces.lifecycle_hooks import (
    AbstractLifecycleHooks,
    LifecycleHookRunner,
)
from fairlib.core.interfaces.llm import AbstractChatModel
from fairlib.core.interfaces.memory import AbstractMemory
from fairlib.core.interfaces.planner import AbstractPlanner
from fairlib.core.interfaces.security import AbstractSecurityManager
from fairlib.core.interfaces.tools import ToolRunContext
from fairlib.core.limits import (
    bounded,
    exact_int,
    exact_isinstance,
    exact_str,
    exception_text,
    exception_type_name,
    limit,
    optional_int,
    type_name,
)
from fairlib.core.log import get_logger
from fairlib.core.message import (
    CORRECTION_MARKER_KEY,
    OBSERVATION_MARKER_KEY,
    Action,
    DoneReason,
    FinalAnswer,
    Message,
    ToolCallBatch,
    Usage,
    coalesce_user_turns,
    has_marker,
    tool_turn_violation,
)
from fairlib.core.model_invocation import reply_usage
from fairlib.core.security_context import (
    _manager_method,
    current_security_manager,
    reset_security_manager,
    set_security_manager,
)
from fairlib.core.streaming import consume_model_stream
from fairlib.core.tool_observations import (
    repeated_call_note,
    synthetic_tool_observation,
)
from fairlib.modules.action.executor import ToolExecutor
from fairlib.modules.action.tools.registry import ToolRegistry
from fairlib.modules.agent.hooks import (
    apply_post_tool_hook,
    run_pre_model_hook,
    run_pre_tool_hook,
    warn_if_hooks_register_no_points,
)
from fairlib.modules.agent.screening import ToolCallScreeningOutcome, feedback_cap
from fairlib.modules.agent.tool_retry import retry_retryable_tool_failures
from fairlib.modules.agent.turn_normalize import normalize_step, normalize_user_input
from fairlib.modules.agent.verification import verify_observation

logger = get_logger(__name__)

# The rewrite's system message when neither role_description nor the
# planner's role_definition names a role.
_DEFAULT_REWRITE_ROLE = "A helpful AI assistant."


class _TurnEnd(NamedTuple):
    """How a run's loop ended: the answer text, its memory message, and its step."""

    text: str
    message: Message
    step: int


def _validator_rewrite_request(feedback: str) -> str:
    """The user turn that asks the model to rewrite a rejected final answer.

    The agent owns this text because the validator rewrite is its own
    mechanism: the call bypasses the planner, so no PromptBuilder section
    reaches it. It states the reason and asks for the answer alone; it
    carries no framing sentence a model could narrate back into the answer.
    """
    return (
        f"Your previous response was not accepted. Reason: {feedback}\n\n"
        "Write the reply to the user again so that it satisfies that reason, "
        "keeping the facts and results from the conversation above. Reply "
        "with only the rewritten answer for the user. Do not mention the "
        "previous response, the reason, or this request."
    )


def _planner_member(planner: AbstractPlanner, member: str) -> Any:
    """The planner member the agent's checks read, with a foreign failure of the read typed.

    A planner is plugin code, so its property may raise anything.

    Raises:
        ConfigurationError: Naming the planner class and the member,
            chained, when the read raises an exception that is not a
            fairlib error; a fairlib error passes through unchanged.
    """
    try:
        return getattr(planner, member)
    except Exception as exc:  # noqa: BLE001 - a planner property is plugin code
        if exact_isinstance(exc, FairlibError):
            raise
        raise ConfigurationError(
            f"SimpleAgent could not read {type_name(planner)}.{member}: "
            f"{exception_type_name(exc)}: {exception_text(exc)}"
        ) from exc


def require_shared_tool_registry(
    planner: AbstractPlanner, tool_executor: AbstractToolExecutor
) -> None:
    """Require the planner's optional catalog to share the executor's registry."""
    planner_reg = _planner_member(planner, "tool_registry")
    if planner_reg is not None and planner_reg is not tool_executor.tool_registry:
        raise ConfigurationError(
            "SimpleAgent planner.tool_registry and "
            "tool_executor.tool_registry are different objects; the "
            "model would be offered tools dispatch can never find. "
            "Pass the same registry to both the planner and the "
            "executor."
        )


def _checked_count(value: object, name: str, minimum: int) -> int:
    """value as an exact int of at least minimum (0 or 1), or ConfigurationError naming name.

    The value is never converted: a str, a bool, a float or an int subclass
    is refused by type, an int below minimum by value.
    """
    return exact_int(value, f"SimpleAgent {name}", minimum=minimum)


def _checked_max_tool_retries(value: object) -> int:
    """The retry budget as an exact non-negative int, or ConfigurationError."""
    return _checked_count(value, "max_tool_retries", 0)


def _planner_ceiling(planner: AbstractPlanner, ceiling_limit: int) -> Optional[int]:
    """The per-turn ceiling planner gives an agent under ceiling_limit (0 = no limit).

    A stated count that is not an exact int of at least 1, or that is above
    a set limit, is refused with ConfigurationError, and so is a read of the
    count that raises (_planner_member). A planner that states None gives
    the limit when it is set, else None.
    """
    stated = _planner_member(planner, "max_actions_per_turn")
    if stated is None:
        return ceiling_limit or None
    name = f"SimpleAgent planner {type_name(planner)}.max_actions_per_turn"
    count = exact_int(stated, name, minimum=1)
    if ceiling_limit and count > ceiling_limit:
        raise ConfigurationError(
            f"SimpleAgent planner {type_name(planner)} states "
            f"max_actions_per_turn={count}, above "
            f"limits.agent.max_actions_per_turn_ceiling={ceiling_limit}. Give "
            "the planner a count of at most the limit, or raise the limit."
        )
    return count


def require_shared_llm(planner: AbstractPlanner, llm: AbstractChatModel) -> None:
    """Require the planner's optional model to be the agent's llm object."""
    planner_llm = _planner_member(planner, "llm")
    if planner_llm is not None and planner_llm is not llm:
        raise ConfigurationError(
            "SimpleAgent llm and planner.llm are different objects; "
            "planner steps would run on one model while validator "
            "rewrites and adapter events ride another. Pass the same "
            "model to both the agent and the planner."
        )


class SimpleAgent(BaseAgent):
    """
    An agent that uses a planner to reason and act in a loop. It can be
    configured to be stateful (for conversations) or stateless (for
    single-task execution as a worker).
    """

    # Construction

    def __init__(
        self,
        llm: AbstractChatModel,
        planner: AbstractPlanner,
        memory: AbstractMemory,
        max_steps: int = 10,
        stateless: bool = False,
        *,
        role_description: Optional[str] = None,
        tool_executor: Optional[AbstractToolExecutor] = None,
        events: Optional[AbstractEventBus] = None,
        repeat_signature_threshold: Optional[int] = None,
        consecutive_error_threshold: Optional[int] = None,
        repeated_call_threshold: Optional[int] = None,
        max_parse_attempts: Optional[int] = None,
        max_tool_retries: Optional[int] = None,
        action_verifier: Optional[ActionVerifier] = None,
        lifecycle_hooks: Optional[AbstractLifecycleHooks] = None,
        stream: Optional[bool] = None,
        budget: Optional[CostBudget] = None,
    ):
        """Assemble the agent.

        Args:
            llm: The language model behind the planner and the validator rewrite.
            planner: Decides the next step from history and the current
                request. The count it states through max_actions_per_turn
                is the agent's per-turn ceiling. Assigning planner later
                runs the same checks.
            memory: Conversation history, an AbstractMemory. Anything else
                is refused with ConfigurationError naming its type, before
                anything is bound.
            max_steps: Hard ceiling on reasoning steps per run.
            stateless: If True, memory is cleared before each run (worker use).
            role_description: The agent's role, one text in three places:
                the planner's role definition (written through
                apply_prompt_configuration), the system message of the
                validator rewrite, and the description a manager sees for
                this agent as a worker when no other is given. None leaves
                the planner's role as it is; role_description then reads it,
                or "A helpful AI assistant." when the planner has none. A
                planner whose prompt configuration cannot be captured holds
                no role, and the agent keeps the value itself. Pass a
                PromptBuilder to the planner instead to give the planner a
                role the rewrite does not share.
            tool_executor: Runs tool calls. None gives a ToolExecutor over
                planner.tool_registry, or over a fresh empty ToolRegistry
                when the planner offers none, with no security manager; it
                passes the same checks and bus binding as a given executor.
                A tool that needs a security manager is refused under it, so
                such an agent passes its own executor.
            events: The event bus every collaborator emits on, read back as
                agent.events. None creates a fresh AgentEventBus; anything
                that is not an AbstractEventBus is refused with
                ConfigurationError before anything is bound. The bus is set
                once: assigning agent.events a different bus later is
                refused the same way. The agent binds this bus into the llm,
                planner, and executor; an executor already bound to a
                different bus is rejected with ConfigurationError, so agents
                that share an executor must share a bus. Assigning
                tool_executor later runs the same checks.
            repeat_signature_threshold: Consecutive turns with the same
                (tool_name, tool_input) signature before a
                LoopGuardTrippedEvent fires. 0 disables; None reads
                agent.loop_guard.repeat_signature_threshold.
            consecutive_error_threshold: Consecutive turns with a failed or
                rejected call before a LoopGuardTrippedEvent fires. 0
                disables; None reads
                agent.loop_guard.consecutive_error_threshold.
            repeated_call_threshold: Times one call is made in a run, the
                same tool, the same input and the same result, before a
                LoopGuardTrippedEvent fires; every later repeat fires one
                too. The result is the tool's own observation text, before
                the post-tool hook and the action verifier. 0 disables; None
                reads agent.loop_guard.repeated_call_threshold. A trip of any
                of the three guards signals with its event. A repeated-call
                trip also ends its turn with one correction turn, after the
                observations, holding one sentence per repeated call, so the
                model reads that the call and its result are not new: every
                note has an event, not every event a note. With
                agent.loop_guard.stop_on_trip on, any trip raises
                LoopGuardStoppedError after its event, and no note is
                committed.
            max_parse_attempts: Planner parse attempts before
                PlannerParseError propagates, counting the first, an int of
                at least 1; None reads agent.max_parse_attempts. Every count
                here that is not an exact int in range is refused with
                ConfigurationError.
            max_tool_retries: Re-dispatch budget for retryable READ_ONLY and
                EXTERNAL_READ failures within one turn (kinds TIMEOUT,
                CONNECTION, RATE_LIMIT). 0 disables; None reads
                tool_dispatch.max_tool_retries. A value that is not an exact
                non-negative int is refused with ConfigurationError. EXTERNAL and MUTATING
                calls are never retried, and nothing before a later barrier
                is either. Retries emit ToolCallRetryEvent and skip pre-tool
                hooks.
            action_verifier: Post-action check on each successful
                observation, an async callable from VerificationContext to
                VerificationResult. Rejections
                append feedback to the observation and emit
                ActionVerificationEvent. Runs after the post-tool hook.
            lifecycle_hooks: Intercept, rewrite, or veto at the pre-model,
                pre-tool, and post-tool points. Runs before the verifier.
            stream: Whether the validator rewrite consumes the model via
                astream and emits ModelStream events; None reads
                streaming.enabled. The planner streams its own calls. With
                a validator, a rejected answer has already streamed before
                the rewrite streams its replacement.
            budget: Optional CostBudget bound to this agent's LLM via
                bind_cost_budget so every billable ModelInvocation /
                stream call is reserved and settled. Agents that share one
                model must share one CostBudget; attaching a second budget
                to the same model raises ConfigurationError, and so does a
                budget that is not a CostBudget, before it is bound or
                attached.
        """
        from fairlib.core.config import resolve_setting

        if not exact_isinstance(memory, AbstractMemory):
            raise ConfigurationError(
                f"memory must be an AbstractMemory; got {type_name(memory)}."
            )
        # The events setter refuses a non-bus here, before anything binds.
        self.events = events if events is not None else AgentEventBus()
        self.llm = llm
        # The planner's count is checked against the operator's limit, so the
        # limit is resolved before the first planner.
        self._max_actions_per_turn_limit = exact_int(
            resolve_setting(
                None, "limits", "agent", "max_actions_per_turn_ceiling", required=True
            ),
            "limits.agent.max_actions_per_turn_ceiling",
        )
        # The agent binds its bus into the planner and executor here, and into
        # the llm for the duration of each run (arun), so every collaborator
        # emits where this agent's subscribers listen while the agent runs and
        # a model shared with other agents does not keep this bus. The planner
        # is checked here and bound after the executor and the budget, once
        # every construction check has passed, so a refused construction
        # leaves it unbound; the
        # tool_executor setter runs the executor's checks and binds it.
        self._max_actions_per_turn = self._checked_planner_ceiling(planner)
        self._planner = planner
        self.memory = memory
        self.max_steps = max_steps
        self.stateless = stateless
        self.tool_executor = tool_executor
        self.role_description = role_description

        # The budget is checked first, then bound to the model (which
        # refuses a second budget), and only then attached to the bus, so a
        # refused budget never subscribes.
        self.budget = require_cost_budget(budget)
        if self.budget is not None:
            self.llm.bind_cost_budget(self.budget)
            self.budget.attach(self.events)
            # EXTERNAL ceilings come from limits.budget.max_external_calls or
            # the security manager constructor; spend budgets do not invent one.
        planner.bind_event_bus(self.events)

        # Loop guards are always on; they detect repetition and runs of
        # failures across turns, and a verification rejection counts as a
        # failure. Whether a trip stops the run is settings policy.
        self.repeat_signature_threshold = _checked_count(
            resolve_setting(
                repeat_signature_threshold,
                "agent",
                "loop_guard",
                "repeat_signature_threshold",
                required=True,
            ),
            "repeat_signature_threshold",
            0,
        )
        self.consecutive_error_threshold = _checked_count(
            resolve_setting(
                consecutive_error_threshold,
                "agent",
                "loop_guard",
                "consecutive_error_threshold",
                required=True,
            ),
            "consecutive_error_threshold",
            0,
        )
        self.repeated_call_threshold = _checked_count(
            resolve_setting(
                repeated_call_threshold,
                "agent",
                "loop_guard",
                "repeated_call_threshold",
                required=True,
            ),
            "repeated_call_threshold",
            0,
        )
        self._stop_on_loop_guard_trip = bool(
            resolve_setting(None, "agent", "loop_guard", "stop_on_trip", required=True)
        )
        self._max_parse_attempts = _checked_count(
            resolve_setting(
                max_parse_attempts, "agent", "max_parse_attempts", required=True
            ),
            "max_parse_attempts",
            1,
        )
        self.max_tool_retries = _checked_max_tool_retries(
            resolve_setting(
                max_tool_retries, "tool_dispatch", "max_tool_retries", required=True
            )
        )
        self._stream = bool(
            resolve_setting(stream, "streaming", "enabled", required=True)
        )
        self._action_verifier = action_verifier
        warn_if_hooks_register_no_points(lifecycle_hooks)
        self._lifecycle_hooks = lifecycle_hooks

    @property
    def max_actions_per_turn(self) -> Optional[int]:
        """The most tool calls the agent accepts in one turn, or None for no bound.

        It is the count the planner stated when it was installed; for a
        planner that states None it is limits.agent.max_actions_per_turn_ceiling
        when that limit is above 0, and otherwise None. A turn over it takes
        the corrective re-prompt path.
        """
        return self._max_actions_per_turn

    @property
    def planner(self) -> AbstractPlanner:
        """The planner that decides each step of this agent."""
        return self._planner

    @planner.setter
    def planner(self, planner: AbstractPlanner) -> None:
        """Install a planner, at construction or later, under the construction checks.

        The planner must share the agent's llm and the installed executor's
        registry, and a count it states must be an exact int of at least 1
        and not above limits.agent.max_actions_per_turn_ceiling when that
        limit is set; each is refused with ConfigurationError before
        anything changes, so a refused assignment keeps the current planner.
        An accepted planner is bound to this agent's bus, and its count is
        the agent's per-turn ceiling.
        """
        ceiling = self._checked_planner_ceiling(planner)
        planner.bind_event_bus(self.events)
        self._planner = planner
        self._max_actions_per_turn = ceiling

    def _checked_planner_ceiling(self, planner: AbstractPlanner) -> Optional[int]:
        """The per-turn ceiling planner gives this agent, after the planner checks; changes nothing.

        Refuses with ConfigurationError a planner whose llm is not the
        agent's, whose registry is not the installed executor's, or whose
        count _planner_ceiling refuses.
        """
        require_shared_llm(planner, self.llm)
        # During construction no executor is installed yet; the
        # tool_executor setter then checks the pair.
        executor = getattr(self, "_tool_executor", None)
        if executor is not None:
            require_shared_tool_registry(planner, executor)
        return _planner_ceiling(planner, self._max_actions_per_turn_limit)

    @property
    def tool_executor(self) -> AbstractToolExecutor:
        """The executor that runs this agent's tool calls."""
        return self._tool_executor

    @tool_executor.setter
    def tool_executor(self, executor: Optional[AbstractToolExecutor]) -> None:
        """Install an executor, at construction or later, under the construction checks.

        None installs a ToolExecutor over the planner's registry, or over a
        fresh empty ToolRegistry when the planner offers none, with no
        security manager. The executor must serve the planner's registry
        and must not be bound to a bus other than this agent's; each is
        refused with ConfigurationError before anything changes, so a
        refused assignment leaves the current executor in place. An
        accepted executor is bound to this agent's bus, and so is its
        security manager.
        """
        if executor is None:
            planner_reg = _planner_member(self.planner, "tool_registry")
            executor = ToolExecutor(
                planner_reg if planner_reg is not None else ToolRegistry()
            )
        # An executor already bound to a different bus is a conflict, not a
        # fallback: its tool events would land where no subscriber sees them.
        exec_bus = getattr(executor, "event_bus", None)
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
        require_shared_tool_registry(self.planner, executor)
        if exec_bus is not self.events:
            executor.bind_event_bus(self.events)
        security = getattr(executor, "security_manager", None)
        if isinstance(security, AbstractSecurityManager):
            security.bind_event_bus(self.events)
        self._tool_executor = executor

    @BaseAgent.role_description.setter
    def role_description(self, value: Optional[str]) -> None:
        """Set the agent's role: the planner's role definition and the rewrite's system message.

        The text is written onto the planner through its prompt
        configuration (capture_prompt_configuration, then
        apply_prompt_configuration with the role replaced), so the role the
        model is prompted with and the role the validator rewrite runs under
        are one value; an empty text clears the planner's role. None leaves
        the planner's role as it is. A planner with no prompt configuration
        (its capture refuses with PromptConfigurationUnsupportedError) has no
        role to write, and the agent holds the value itself.

        Raises:
            ConfigurationError: When value is not a str or None, or the
                planner's prompt configuration cannot be captured or applied
                (any refusal other than PromptConfigurationUnsupportedError).
        """
        if value is None:
            self._role_description = None
            return
        if not exact_isinstance(value, str):
            raise ConfigurationError(
                "SimpleAgent role_description must be a str or None; got "
                f"{type_name(value)}."
            )
        try:
            capture = self.planner.capture_prompt_configuration()
        except PromptConfigurationUnsupportedError:
            self._role_description = exact_str(value)
            return
        self.planner.apply_prompt_configuration(
            capture.content.model_copy(update={"role_definition": exact_str(value)})
        )
        self._role_description = None

    # Public API - the single entry point

    async def arun(
        self,
        user_input: Union[str, Message],
        *,
        resume: bool = False,
        validator: Optional[Validator] = None,
        action_verifier: Optional[ActionVerifier] = None,
        lifecycle_hooks: Optional[AbstractLifecycleHooks] = None,
        max_retries: int = 2,
        similarity_threshold: float = 0.95,
        generation_options: Optional[Mapping[str, Any]] = None,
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
            resume: When True, continue from existing memory without
                appending another user turn (orchestration crash resume).
            validator: Optional async callable receiving the final
                answer string and returning a Verdict. Pure pass/fail
                oracle on the response; extra context is the consumer's
                closure. A validator that raises is treated as a
                consumer bug and surfaces as ValidatorError. Default
                None means no validation and no retries.
            action_verifier: Optional post-action check for this call, an
                async callable from VerificationContext to
                VerificationResult. When None (the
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
            generation_options: Provider-neutral generation options for
                every model call of this run (max_tokens, temperature,
                top_p, stop, seed, ...), forwarded to the planner's model
                call and to a validator rewrite; each adapter aliases the
                names onto its own request. max_tokens is the output
                budget the length-retry policy (limits.agent) may raise when
                a planner turn is cut off on LENGTH. A name outside that
                vocabulary is refused before any model call.

        Raises:
            InvalidAgentInputError: when user_input is a Message whose
                role is not "user", or when validator is set and
                max_retries < 0. max_retries is not validated when
                validator is None.
            PlannerParseError: when the planner fails to produce a
                parsable response on two consecutive attempts during
                the first ReAct cycle. Not raised from validator
                retries - those bypass the planner. A tool-calling step
                whose model call reports done_reason LENGTH counts as
                such a failure and is never dispatched; so does a final
                answer cut off that way while the length-retry policy
                (limits.agent.length_retry_*) is on. With the policy off a
                cut final answer is returned and TruncatedFinalAnswerEvent
                fires. A step whose model call reports no usage cannot be
                judged.
            AdapterError: when the LLM provider itself fails (timeout,
                quota, malformed response) on any attempt.
            MaxStepsExceeded: when the first ReAct cycle reaches
                max_steps without the planner producing a FinalAnswer.
            LoopGuardStoppedError: when agent.loop_guard.stop_on_trip is
                on and the loop guard trips (repeated tool calls or
                consecutive failed calls), after LoopGuardTrippedEvent.
            ToolInvocationError: when a registered tool's on_run_start
                raises something other than a FairlibError at the start of
                the run, before the first step (a FairlibError it raises
                propagates as it is).
            CapabilityAttenuationError: when the executor's security
                manager carries no bag, or a bag wider than the enclosing
                security_manager_scope's (raised before any model call), or
                when a call of a turn was refused so (a nested agent's
                refusal, a worker bag wider than its parent, a delegation's
                child manager bound wider than the run's bag): the batch
                settles, no retry is dispatched, and the refusal is raised
                before any observation of it reaches the model or memory.
            ConfigurationError: when generation_options carries a name
                outside the provider-neutral vocabulary, raised at the
                run's entry before any model call; when a security
                manager's bag answer is refused (the read raises, answers
                something other than a CapabilityBag or None, or the
                manager holds get_capability_bag or a method the dispatch
                reads as something not callable), at the run's start or at
                any dispatch or tool read of the run, raised as a refusal
                of a call is; when the executor's own manager holds
                begin_run as something not callable, or reading it raises,
                raised before any model call; or when the wired tool
                executor breaks the
                batch contract - it returned a result list not aligned 1:1
                with the turn's actions, or raised from aexecute_batch (a
                tool's own failure never raises here; it becomes a failure
                observation on the typed result).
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
        # The model delivers its events to this agent's bus for the run only:
        # bound on entry, unbound on every exit, so an idle agent's bus hears
        # nothing from another agent's run on a shared model.
        self.llm.bind_event_bus(self.events)
        try:
            # The run's security manager: the executor's own, which the seam
            # holds under the enclosing scope's bag, or the enclosing one when
            # it has none.
            _own_manager = self.tool_executor.security_manager
            _sec_token = set_security_manager(
                current_security_manager() if _own_manager is None else _own_manager
            )
            try:
                return await self._arun_with_security_bound(
                    user_input,
                    resume=resume,
                    validator=validator,
                    action_verifier=action_verifier,
                    lifecycle_hooks=lifecycle_hooks,
                    max_retries=max_retries,
                    similarity_threshold=similarity_threshold,
                    generation_options=generation_options,
                )
            finally:
                reset_security_manager(_sec_token)
        finally:
            self.llm.unbind_event_bus(self.events)

    async def _arun_with_security_bound(
        self,
        user_input: Union[str, Message],
        *,
        resume: bool = False,
        validator: Optional[Validator] = None,
        action_verifier: Optional[ActionVerifier] = None,
        lifecycle_hooks: Optional[AbstractLifecycleHooks] = None,
        max_retries: int = 2,
        similarity_threshold: float = 0.95,
        generation_options: Optional[Mapping[str, Any]] = None,
    ) -> str:
        # The run's generation options are a provider-neutral contract of the
        # agent channel; a name outside it is refused here.
        generation_options = checked_generation_options(generation_options)
        # The executor's own manager begins the run (its per-run EXTERNAL
        # counter), read by the strict reader: a begin_run held as a value,
        # or one whose read raises, ends the run typed before any model call.
        security_manager = getattr(self.tool_executor, "security_manager", None)
        begin = (
            None
            if security_manager is None
            else _manager_method(security_manager, "begin_run")
        )
        if begin is not None:
            begin()
        # For stateless worker agents, clear memory at the start of each task.
        if self.stateless and not resume:
            self.memory.clear()

        user_msg, current_request = normalize_user_input(user_input)
        active_verifier = (
            action_verifier if action_verifier is not None else self._action_verifier
        )
        active_hooks = lifecycle_hooks
        if active_hooks is None:
            active_hooks = self._lifecycle_hooks
        else:
            warn_if_hooks_register_no_points(active_hooks)

        # Every registered tool starts its run-scoped state, once per run and
        # resumed runs included, before the run's first model call.
        self.tool_executor.start_run(ToolRunContext(run_id=uuid.uuid4().hex))

        # Fast path: no validator.
        if validator is None:
            initial_turn = [] if resume else [user_msg]
            ended = await self._arun_loop(
                initial_turn_messages=initial_turn,
                initial_request=current_request,
                commit_final_answer=True,
                generation_options=generation_options,
                action_verifier=active_verifier,
                lifecycle_hooks=active_hooks,
            )
            return ended.text

        # Validator path.
        if max_retries < 0:
            raise InvalidAgentInputError(
                f"max_retries must be >= 0, got {max_retries}."
            )

        # The user message is committed up front; the first cycle commits its
        # tool observations as it goes and hands back the final answer so a
        # rejection drops it cleanly.
        if not resume:
            self.memory.add_message(user_msg)

        ended = await self._arun_loop(
            initial_turn_messages=[],
            initial_request=current_request,
            commit_final_answer=False,
            generation_options=generation_options,
            action_verifier=active_verifier,
            lifecycle_hooks=active_hooks,
        )

        response = ended.text
        verdict = await self._safe_validate(validator, response, attempt=1)
        if verdict.approved:
            self.memory.add_message(ended.message)
            return response

        last_response = response
        last_feedback = verdict.feedback
        total_attempts = max_retries + 1

        # Retries are direct model rewrites over the same history; the
        # planner is bypassed and tools do not re-run.
        for attempt in range(2, total_attempts + 1):
            retry_response, retry_usage = await self._whole_rewrite(
                previous_response=last_response,
                feedback=last_feedback,
                step=ended.step,
                generation_options=generation_options,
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
                approved = FinalAnswer(text=retry_response, usage=retry_usage)
                self._report_length_cut_final_answer(approved, ended.step)
                # Serialize through the planner's memory format so the
                # next turn's planner sees a history shape consistent
                # with what its parser expects.
                approved_msg = self.planner.format_turn_for_memory(approved)
                self.memory.add_message(approved_msg)
                return retry_response

            last_response = retry_response
            last_feedback = verdict.feedback

        raise ValidatorRejectedError(
            last_response=last_response,
            last_feedback=last_feedback,
            attempt_count=total_attempts,
        )

    # The ReAct loop - what arun drives

    async def _arun_loop(
        self,
        *,
        initial_turn_messages: List[Message],
        initial_request: str,
        commit_final_answer: bool,
        generation_options: Optional[Mapping[str, Any]] = None,
        action_verifier: Optional[ActionVerifier] = None,
        lifecycle_hooks: Optional[AbstractLifecycleHooks] = None,
    ) -> _TurnEnd:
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
            (response_text, final_answer_msg). final_answer_msg is already
            in memory when commit_final_answer was True; otherwise the
            caller commits it on approval.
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
        # The run's generation options; the length-retry policy may raise
        # max_tokens here when a planner turn is cut off on LENGTH.
        run_options: Dict[str, Any] = dict(generation_options or {})

        # Loop-guard state: a trip signals, and stops the run only under
        # agent.loop_guard.stop_on_trip; max_steps is the hard ceiling.
        # A turn's signature is the tuple of its (tool_name, tool_input) pairs.
        _last_action_signature: Optional[Tuple[Tuple[str, object], ...]] = None
        _repeat_signature_count = 0
        _consecutive_tool_errors = 0
        _repeat_signature_tripped = False
        _consecutive_error_tripped = False
        # Every dispatched call of the run as (tool_name, tool_input, the
        # tool's own observation), compared by equality as the signature is.
        _dispatched_calls: List[Tuple[str, object, str]] = []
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
                    history,
                    current_request,
                    step=step,
                    generation_options=run_options,
                )
                self._refuse_length_cut_batch(plan_result)
                self._refuse_length_cut_final_answer(plan_result)
                # A final answer ends the turn as it is; any other plan is
                # normalized to its thought and its batch of actions.
                turn_outcome = (
                    plan_result
                    if isinstance(plan_result, FinalAnswer)
                    else normalize_step(
                        plan_result, max_actions_per_turn=self.max_actions_per_turn
                    )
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
                # A turn cut off on LENGTH is a budget failure, not a format
                # failure: the event says so, the correction says so, and
                # the opt-in policy raises the budget for the retry.
                truncated = self._turn_was_truncated(exc)
                retry_max_tokens = self._report_parse_error(
                    exc,
                    attempt=_consecutive_parse_failures,
                    will_retry=will_retry,
                    step=step,
                    run_options=run_options,
                )
                if retry_budget_remaining:
                    if truncated:
                        logger.warning(
                            "Planner turn was cut off by the output budget "
                            "(attempt %d). Retrying%s.",
                            _consecutive_parse_failures,
                            (
                                f" with max_tokens={retry_max_tokens}"
                                if retry_max_tokens is not None
                                else " with the same budget"
                            ),
                        )
                        retry_msg = Message(
                            role="user",
                            metadata={CORRECTION_MARKER_KEY: True},
                            content=(
                                "Your previous response was cut off by the "
                                "output budget before it was complete. Restate "
                                "your thought process concisely and finish the "
                                "Action block."
                            ),
                        )
                    else:
                        logger.warning(
                            "Planner returned empty/unparseable response "
                            "(attempt %d). Retrying.",
                            _consecutive_parse_failures,
                        )
                        # The correction carries the parse error's wording so
                        # the model can fix the specific problem; the raw
                        # response is not replayed.
                        wording = bounded(
                            str(exc), limit("limits", "agent", "max_correction_chars")
                        )
                        retry_msg = Message(
                            role="user",
                            metadata={CORRECTION_MARKER_KEY: True},
                            content=(
                                f"Your previous response could not be used: {wording} "
                                "Restate your thought process and try again. You MUST "
                                "adhere to formatting instructions!"
                            ),
                        )
                    # Commit the pending user turn before the correction so
                    # history keeps conversational order; the retry then runs
                    # as a continuation step. The correction is a user turn in
                    # position carrying CORRECTION_MARKER_KEY, so it is never
                    # read as the conversation's own request.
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

            if isinstance(turn_outcome, FinalAnswer):
                self._report_length_cut_final_answer(turn_outcome, step)
                return self._finalize_answer(
                    final_answer=turn_outcome,
                    step=step,
                    tool_attempts=_tool_attempts,
                    tool_successes=_tool_successes,
                    commit_final_answer=commit_final_answer,
                    turn_messages=turn_messages,
                    veto=False,
                )

            # Every non-final step: dispatch the batch, build observations,
            # update guards, commit once. A single call is a batch of one.
            thought, actions = turn_outcome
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
                if self._stop_on_loop_guard_trip:
                    # The repeated calls are not dispatched again.
                    await self._stop_on_trip(
                        GuardType.REPEAT_SIGNATURE,
                        count=_repeat_signature_count,
                        threshold=self.repeat_signature_threshold,
                        step=step,
                    )

            # The planner owns its memory format, so it serializes its own plan.
            step_turn = self.planner.format_turn_for_memory(plan_result)
            turn_messages.append(step_turn)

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
                if exact_isinstance(dispatch_failure, FairlibError):
                    raise dispatch_failure
                raise ConfigurationError(
                    "Tool executor raised an untyped error during batch "
                    f"dispatch: {exception_text(dispatch_failure)}"
                ) from dispatch_failure
            self._raise_security_refusal(results)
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
                self._raise_security_refusal(results)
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
                            dispatched=True,
                        ),
                        tool_name=result.tool_name,
                    )
                    result = dataclasses.replace(
                        result,
                        observation=error.render_observation(),
                        succeeded=False,
                        error=error,
                        output=None,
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
                        output=result.output,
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
                # Every observation, a failed call's included, is a handled
                # outcome the model reads and ToolCallPostEvent (or
                # ActionVerificationEvent) carries, so it logs at INFO. A tool
                # defect, an untyped exception, is logged loudly where the
                # executor wraps it.
                logger.info("Observation: %s", observation)
                turn_messages.append(
                    self._checked_observation(
                        step_turn,
                        self.planner.format_observation_for_memory(
                            outcome.tool_name,
                            observation,
                            call_id=outcome.call_id,
                        ),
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
            stop_error_trip = False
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
                    stop_error_trip = self._stop_on_loop_guard_trip

            # Repeated-call guard: a dispatched call whose tool, input and
            # result equal an earlier call of the run trips once it has been
            # made threshold times, and again at every later repeat, one event
            # each. The result is the tool's own observation, before the
            # post-tool hook and the verifier, as ToolCallPostEvent carries it.
            # While the run goes on, the turn ends with one correction turn
            # holding a sentence per repeated call, after its observations.
            stop_repeat_count = 0
            repeated_tool_names: List[str] = []
            if self.repeated_call_threshold > 0 and not stop_error_trip:
                for outcome in outcomes:
                    if not outcome.dispatched:
                        continue
                    call = (
                        outcome.tool_name,
                        outcome.tool_input,
                        outcome.observation,
                    )
                    count = _dispatched_calls.count(call) + 1
                    _dispatched_calls.append(call)
                    if count < self.repeated_call_threshold:
                        continue
                    self.events.emit(
                        LoopGuardTrippedEvent(
                            guard_type=GuardType.REPEATED_CALL,
                            count=count,
                            threshold=self.repeated_call_threshold,
                            step=step,
                        )
                    )
                    if self._stop_on_loop_guard_trip:
                        stop_repeat_count = count
                        break
                    repeated_tool_names.append(outcome.tool_name)
            if repeated_tool_names:
                turn_messages.append(
                    Message(
                        role="user",
                        metadata={CORRECTION_MARKER_KEY: True},
                        content=repeated_call_note(repeated_tool_names),
                    )
                )

            # Commit the whole turn and clear the buffer.
            for msg in turn_messages:
                self.memory.add_message(msg)
            turn_messages = []
            if stop_error_trip:
                # The failing turn is committed, so the history ends with it.
                await self._stop_on_trip(
                    GuardType.CONSECUTIVE_ERROR,
                    count=_consecutive_tool_errors,
                    threshold=self.consecutive_error_threshold,
                    step=step,
                )
            if stop_repeat_count:
                # The repeated call ran and its turn is committed, with no note.
                await self._stop_on_trip(
                    GuardType.REPEATED_CALL,
                    count=stop_repeat_count,
                    threshold=self.repeated_call_threshold,
                    step=step,
                )

            # None is the planner's continuation signal for follow-up steps.
            current_request = None

        exc = MaxStepsExceeded(
            self.max_steps,
            partial_history=await self.memory.aget_history(),
        )
        logger.warning(str(exc))
        raise exc

    async def _stop_on_trip(
        self, guard_type: GuardType, *, count: int, threshold: int, step: int
    ) -> NoReturn:
        """End the run after a loop guard tripped under agent.loop_guard.stop_on_trip.

        The guard's LoopGuardTrippedEvent has already fired; the error
        carries the trip and the history read so far, as MaxStepsExceeded
        carries it at the step ceiling.
        """
        exc = LoopGuardStoppedError(
            guard_type,
            count=count,
            threshold=threshold,
            step=step,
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
    ) -> _TurnEnd:
        """Complete a turn that ends in a FinalAnswer.

        Both the pre-model lifecycle-hook veto and the planner's own
        FinalAnswer converge here: emit the unverified-completion event when
        the run attempted tools and none succeeded, serialize the answer
        through the planner's memory format, flush the pending turn buffer,
        and return the text, the message and the step (_TurnEnd).
        commit_final_answer decides whether the final message is committed
        here or left for the validator path to commit on approval; it is
        returned either way. veto only changes the log line; the completion
        sequence is identical.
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
            return _TurnEnd(final_answer_text, final_msg, step)
        # The final answer is handed back for the caller to commit on approval.
        for msg in turn_messages:
            self.memory.add_message(msg)
        return _TurnEnd(final_answer_text, final_msg, step)

    # Final-answer validation and corrective retry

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
                f"Validator raised on attempt {attempt}: "
                f"{exception_type_name(exc)}: {exception_text(exc)}.",
                attempt=attempt,
            ) from exc

    @staticmethod
    def _refuse_length_cut_batch(plan_result: object) -> None:
        """Refuse a tool-calling step whose model call reports done_reason LENGTH.

        A reply the output budget cut off is not a complete tool call: its
        last value runs to where the model was stopped, not to where it ended
        the call. The step is never dispatched; the PlannerParseError carries
        the step's usage, so the length-retry path treats it as a truncated
        turn, and the reply text the step was parsed from (raw_text; None when
        the planner gave none). A step with no usage cannot be judged and is
        dispatched. A final answer cut off the same way is judged by
        _refuse_length_cut_final_answer.
        """
        if not isinstance(plan_result, ToolCallBatch):
            return
        # ToolCallBatch and Usage are fairlib's own frozen records.
        usage = plan_result.usage
        if usage is None or usage.done_reason is not DoneReason.LENGTH:
            return
        raise PlannerParseError(
            "The model's reply was cut off by the output budget inside a tool "
            "call, so the call is incomplete and is not run.",
            raw_output=plan_result.raw_text,
            usage=usage,
        )

    @staticmethod
    def _length_retry_policy_on() -> bool:
        """Whether limits.agent.length_retry_max_tokens_step turns the length-retry policy on."""
        return limit("limits", "agent", "length_retry_max_tokens_step") > 0

    @classmethod
    def _refuse_length_cut_final_answer(cls, plan_result: object) -> None:
        """Re-plan a final answer whose model call reports done_reason LENGTH, under the policy.

        A final answer the output budget cut off is not complete. With the
        length-retry policy on it takes the cut tool call's path: a
        PlannerParseError carrying the usage and the reply text, so the
        retry raises max_tokens and asks again. With the policy off it is
        returned, and _report_length_cut_final_answer makes that visible. A
        final answer with no usage cannot be judged and is returned.
        """
        if not isinstance(plan_result, FinalAnswer):
            return
        # FinalAnswer and Usage are fairlib's own frozen records.
        usage = plan_result.usage
        if usage is None or usage.done_reason is not DoneReason.LENGTH:
            return
        if not cls._length_retry_policy_on():
            return
        raise PlannerParseError(
            "The model's final answer was cut off by the output budget, so the "
            "answer is incomplete.",
            raw_output=plan_result.raw_text,
            usage=usage,
        )

    def _report_length_cut_final_answer(self, answer: FinalAnswer, step: int) -> None:
        """Fire TruncatedFinalAnswerEvent for a cut final answer the policy lets through.

        Reached only when _refuse_length_cut_final_answer (or, for a
        validator rewrite, _whole_rewrite) returned, so a final answer cut
        off on LENGTH here is returned with the policy off; the event says
        so, never silently. A rewrite reports the step of the answer it
        rewrote.
        """
        usage = answer.usage
        if usage is None or usage.done_reason is not DoneReason.LENGTH:
            return
        logger.warning(
            "The final answer was cut off by the output budget and is returned "
            "as written; set limits.agent.length_retry_max_tokens_step to "
            "re-plan it."
        )
        self.events.emit(
            TruncatedFinalAnswerEvent(step=step, output=answer.text, usage=usage)
        )

    def _report_parse_error(
        self,
        exc: PlannerParseError,
        *,
        attempt: int,
        will_retry: bool,
        step: int,
        run_options: Dict[str, Any],
    ) -> Optional[int]:
        """Fire PlannerParseErrorEvent for a failed turn, raising the budget of a cut one's retry.

        A turn cut off on LENGTH that will be retried has its max_tokens
        raised under the length-retry policy (_raise_length_budget). Shared
        by the agent loop and the validator rewrite, so a cut turn reads
        alike on the bus wherever it was written. Returns the budget the
        retry runs with, or None when it is unchanged.
        """
        raw_output = getattr(exc, "raw_output", None)
        if raw_output is not None:
            raw_output = bounded(
                raw_output, limit("limits", "agent", "max_event_raw_output_chars")
            )
        truncated = self._turn_was_truncated(exc)
        retry_max_tokens: Optional[int] = None
        if truncated and will_retry:
            retry_max_tokens = self._raise_length_budget(run_options)
        self.events.emit(
            PlannerParseErrorEvent(
                attempt=attempt,
                raw_output=raw_output,
                will_retry=will_retry,
                step=step,
                truncated=truncated,
                retry_max_tokens=retry_max_tokens,
                missing_labels=getattr(exc, "missing_labels", ()),
            )
        )
        return retry_max_tokens

    @staticmethod
    def _turn_was_truncated(exc: PlannerParseError) -> bool:
        """True when the failed turn's model call stopped on LENGTH.

        The planner attaches the usage of the call that produced the text
        it could not parse; the typed done_reason is the signal, never the
        text.
        """
        # exc is fairlib's own typed error and Usage is fairlib's own record;
        # both are trusted to carry their fields.
        usage = exc.usage
        return usage is not None and usage.done_reason is DoneReason.LENGTH

    @staticmethod
    def _raise_length_budget(run_options: Dict[str, Any]) -> Optional[int]:
        """Raise the run's max_tokens for a length retry under the configured policy.

        The policy is off unless limits.agent.length_retry_max_tokens_step
        is set; it acts only on a budget the run set itself (an adapter's
        own default is not known here), and never past
        limits.agent.length_retry_max_tokens_ceiling when that is set.
        Returns the new budget, or None when the budget is unchanged.
        """
        step = limit("limits", "agent", "length_retry_max_tokens_step")
        if step <= 0:
            return None
        # The budget is caller data: read it drop-not-coerce, so a value that
        # is not a plain positive int leaves the retry's budget unchanged.
        current = optional_int(run_options.get("max_tokens"))
        if current is None or current <= 0:
            logger.warning(
                "length-retry policy is on but the run set no max_tokens; "
                "the retry keeps the adapter's own budget."
            )
            return None
        # The arithmetic runs on the base int value: optional_int admits an
        # int subclass, whose own operators must never run here.
        current = int.__index__(current)
        raised = current + step
        ceiling = limit("limits", "agent", "length_retry_max_tokens_ceiling")
        if ceiling > 0:
            raised = min(raised, ceiling)
        if raised <= current:
            logger.warning(
                "length-retry policy has reached its ceiling of %d tokens; "
                "the retry keeps max_tokens=%d.",
                ceiling,
                current,
            )
            return None
        run_options["max_tokens"] = raised
        return raised

    def _default_role_description(self) -> str:
        """What role_description reads as while the agent holds no value.

        role_description is the planner's role_definition, the system
        message of the validator rewrite (which calls the model directly and
        bypasses the planner), and the description the factory gives a
        manager when this agent is loaded as a worker and its config gives
        none. It reads the role_definition the planner's prompt capture
        reports, so a rewrite runs under the role the agent answered under;
        a planner with no role_definition gives "A helpful AI assistant.".
        The agent holds a value only beside a planner that captures no
        prompt configuration.
        """
        planner_role = self._planner_role_definition()
        return planner_role if planner_role else _DEFAULT_REWRITE_ROLE

    def _planner_role_definition(self) -> Optional[str]:
        """The planner's role_definition text, or None when it has none.

        Read through AbstractPlanner.capture_prompt_configuration, whose
        default refuses with PromptConfigurationUnsupportedError for a
        planner that has no prompt configuration.

        Raises:
            ConfigurationError: When the planner has a prompt configuration
                that cannot be captured.
        """
        try:
            capture = self.planner.capture_prompt_configuration()
        except PromptConfigurationUnsupportedError:
            return None
        role = getattr(getattr(capture, "content", None), "role_definition", None)
        return exact_str(role) if exact_isinstance(role, str) else None

    async def _whole_rewrite(
        self,
        *,
        previous_response: str,
        feedback: str,
        step: int,
        generation_options: Optional[Mapping[str, Any]] = None,
    ) -> Tuple[str, Optional[Usage]]:
        """A validator rewrite (_retry_via_direct_llm) judged by the final answer's LENGTH rule.

        A rewrite whose model call reports done_reason LENGTH is not
        complete. With the length-retry policy on it takes the agent loop's
        path for a cut final answer: each cut fires PlannerParseErrorEvent
        (truncated, with the step of the answer it rewrites), and it is
        asked again within max_parse_attempts calls, at a larger max_tokens
        when the run set one and at the adapter's own budget otherwise. With
        the policy off it is returned, and an approved one fires
        TruncatedFinalAnswerEvent.

        Raises:
            PlannerParseError: When the policy is on and the rewrite is still
                cut off after max_parse_attempts calls, carrying its usage and
                text.
        """
        options = dict(generation_options or {})
        calls = 0
        while True:
            text, usage = await self._retry_via_direct_llm(
                previous_response=previous_response,
                feedback=feedback,
                generation_options=options,
            )
            calls += 1
            cut = usage is not None and usage.done_reason is DoneReason.LENGTH
            if not cut or not self._length_retry_policy_on():
                return text, usage
            error = PlannerParseError(
                "The validator rewrite was cut off by the output budget, "
                "so the answer is incomplete.",
                raw_output=text,
                usage=usage,
            )
            will_retry = calls < self._max_parse_attempts
            self._report_parse_error(
                error,
                attempt=calls,
                will_retry=will_retry,
                step=step,
                run_options=options,
            )
            if not will_retry:
                raise error

    async def _retry_via_direct_llm(
        self,
        *,
        previous_response: str,
        feedback: str,
        generation_options: Optional[Mapping[str, Any]] = None,
    ) -> Tuple[str, Optional[Usage]]:
        """Direct LLM rewrite of a rejected final answer, with its usage.

        Assembles a message list of [role system, *history, rejected
        assistant turn, feedback user turn] and invokes the model - via
        ainvoke, or via the streaming consumption path (source
        VALIDATOR_REWRITE, no step) when the agent's stream flag is on;
        the returned text is identical either way. The planner is
        bypassed; tools do not re-run. The rejected response is shown
        ephemerally - passed to this call but never committed to
        memory. The system message is role_description; the user turn
        states the rejection reason and asks for only the rewritten
        answer, without mention of the rejection or the request.

        Returns the rewritten text and the usage record of the model call
        that wrote it (None when the model reports none), so an approved
        rewrite is stored with its own usage.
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
            role="user", content=_validator_rewrite_request(feedback)
        )
        # Adjacent user turns are joined, and the one list goes to both the
        # stream and the one-shot call, so the request and invocation
        # digests of the rewrite agree.
        rewrite_messages = coalesce_user_turns(
            [system_msg, *history, rejected_turn, feedback_msg]
        )
        try:
            if self._stream:
                streamed = await consume_model_stream(
                    self.llm,
                    rewrite_messages,
                    events=self.events,
                    source=StreamSource.VALIDATOR_REWRITE,
                    generation_options=generation_options,
                )
                return streamed.text, streamed.usage
            response_msg = await self.llm.ainvoke(
                rewrite_messages, **dict(generation_options or {})
            )
        except DegradedResponse as exc:
            self._emit_degraded_response(exc)
            raise
        content = response_msg.content
        # Non-text content is "" here, matching the streaming branch.
        text = content if isinstance(content, str) else ""
        return text, reply_usage(response_msg)

    def _checked_observation(self, step_turn: Message, observation: Any) -> Message:
        """Return the planner's observation when it has a shape every model carries.

        The accepted shapes are a role "user" message carrying
        OBSERVATION_MARKER_KEY, and a role "tool" message carrying the
        marker when the model declares tool_results and the message answers
        a tool_calls entry of this step's assistant turn
        (tool_turn_violation). Anything else would reach the model as a turn
        it refuses or misreads, so it is refused before it is committed.

        Raises:
            ConfigurationError: Naming the planner class and the rule, when
                the observation has any other shape; nothing is committed.
        """
        planner_name = type_name(self.planner)
        if not exact_isinstance(observation, Message):
            raise ConfigurationError(
                f"{planner_name}.format_observation_for_memory returned "
                f"{type_name(observation)}; it must return a Message."
            )
        if not has_marker(observation, OBSERVATION_MARKER_KEY):
            raise ConfigurationError(
                f"{planner_name}.format_observation_for_memory returned a message "
                "without OBSERVATION_MARKER_KEY; an observation carries the marker."
            )
        if observation.role == "user":
            return observation
        if observation.role == "tool":
            if self.llm.get_model_capabilities().tool_results is not True:
                raise ConfigurationError(
                    f"{planner_name}.format_observation_for_memory returned a role "
                    f"'tool' observation, but {type_name(self.llm)} does not "
                    "declare tool_results; return a role 'user' observation."
                )
            violation = tool_turn_violation([step_turn, observation])
            if violation is not None:
                raise ConfigurationError(
                    f"{planner_name}.format_observation_for_memory returned a role "
                    f"'tool' observation that breaks the tool-turn rule: {violation}."
                )
            return observation
        role = observation.role
        shown = repr(role) if type(role) is str else type_name(role)
        raise ConfigurationError(
            f"{planner_name}.format_observation_for_memory returned a role "
            f"{shown} observation; an observation is a role 'user' "
            "turn, or a keyed role 'tool' turn on a model that declares tool_results."
        )

    @staticmethod
    def _raise_security_refusal(results: Sequence[ToolCallResult]) -> None:
        """Raise the first security refusal a settled batch carries.

        A call refused for security (ToolCallResult.security_refusal: a
        CapabilityAttenuationError, or the ConfigurationError of a refused
        bag answer) settles in the batch like any failure; the run ends here
        with the refusal, typed, before any observation, hook, verifier or
        memory append sees it, so the model never reads it.
        """
        for result in results:
            refusal = result.security_refusal
            if refusal is not None:
                raise refusal

    # Event emission helpers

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
