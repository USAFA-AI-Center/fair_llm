# <NOT_REVIEWED>
# fairlib.modules.agent/simple_agent.py

"""SimpleAgent, the framework's reasoning agent.

SimpleAgent composes a planner, a tool executor, and a session log into the
ReAct loop: plan, act, observe, repeat until the planner returns a final
answer. arun() is the single entry point. With a validator, the final answer
is handed to the consumer's async validator and, on rejection, rewritten by a
direct model call that keeps the run's history; the planner and tools do
not re-run, and rejected answers never reach the log.

The per-step machinery lives in sibling modules: turn_normalize (plan
shapes), hooks (lifecycle interception), tool_retry (re-dispatch),
verification (post-action checks), and screening (the shared outcome shape).
"""

import collections.abc
import dataclasses
import difflib
import inspect
from contextlib import contextmanager
from typing import (
    Any,
    Awaitable,
    Callable,
    Dict,
    Iterator,
    List,
    Mapping,
    NamedTuple,
    Optional,
    Sequence,
    Tuple,
    TypeVar,
    Union,
    cast,
)

from fairlib.core.budget import CostBudget, cost_budget_scope, require_cost_budget
from fairlib.core.chat_model import ChatModel, checked_chat_model
from fairlib.core.errors import (
    ConfigurationError,
    ContextProviderError,
    DegradedResponse,
    FairlibError,
    InvalidAgentInputError,
    LoopGuardStoppedError,
    MaxStepsExceeded,
    PlannerParseError,
    PromptConfigurationUnsupportedError,
    ToolInputValidationError,
    ToolInvocationError,
    ValidatorError,
    ValidatorRejectedError,
)
from fairlib.core.event_bus import AgentEventBus
from fairlib.core.events import (
    AgentRunEndEvent,
    AgentRunStartEvent,
    AgentStepEvent,
    AuthorizerChainChangedEvent,
    ContextContributedEvent,
    DegradedResponseEvent,
    DraftRejectedEvent,
    LoopGuardTrippedEvent,
    ObservationWithheldEvent,
    PlannerParseErrorEvent,
    ResponseRepeatEvent,
    StreamSource,
    ToolCallPostEvent,
    ToolCallPreEvent,
    ToolRunStateIgnoredEvent,
    TruncatedFinalAnswerEvent,
    UnverifiedCompletionEvent,
    Verdict,
    defensive_copy,
)
from fairlib.core.generation_options import (
    checked_generation_options,
    generation_options_scope,
    option_name_labels,
)
from fairlib.core.interfaces.action_verifier import ActionVerifier
from fairlib.core.interfaces.agent import AbstractAgent
from fairlib.core.interfaces.authorizer import Authorizer
from fairlib.core.interfaces.compactor import Compactor
from fairlib.core.interfaces.context_provider import ContextProvider
from fairlib.core.interfaces.durable_executor import AbstractDurableExecutor
from fairlib.core.interfaces.perception import Perception
from fairlib.core.interfaces.planner import AbstractPlanner
from fairlib.core.interfaces.validator import Validator
from fairlib.core.lifecycle_hooks import LifecycleHooks
from fairlib.core.limits import (
    bounded,
    checked,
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
    Action,
    DoneReason,
    FinalAnswer,
    Message,
    Observation,
    Provenance,
    ToolCallBatch,
    Usage,
    coalesce_user_turns,
    contribution_problem,
    current_request_index,
    normalize_user_input,
    with_context,
)
from fairlib.core.model_invocation import reply_usage
from fairlib.core.persistence import plain_containers
from fairlib.core.security_context import current_security_manager
from fairlib.core.session_log import (
    SessionLog,
    TranscriptView,
    TurnFold,
    checked_observation,
    checked_planner,
    rendered_observation,
    rendered_step,
)
from fairlib.core.session_records import (
    Answered,
    Commit,
    LogRecord,
    NeedsInput,
    Pending,
    PendingCall,
    ResumeInput,
    RunState,
    Status,
    guard_digest,
)
from fairlib.core.streaming import consume_model_stream
from fairlib.core.tool_executor import (
    ToolExecutor,
    authorizer_name,
    checked_tool_executor,
    current_run_id,
)
from fairlib.core.tool_observations import (
    repeated_call_note,
    synthetic_tool_observation,
    withheld_context,
    withheld_tool_observation,
)
from fairlib.core.tool_registry import ToolRegistry
from fairlib.core.types import ModelNeeds, SessionStatus, Taint, ToolCallResult
from fairlib.modules.agent.hooks import (
    apply_post_tool_hook,
    checked_hooks,
    run_pre_model_hook,
)
from fairlib.modules.agent.screening import ToolCallScreeningOutcome
from fairlib.modules.agent.tool_retry import retry_retryable_tool_failures
from fairlib.modules.agent.turn_normalize import normalize_step, step_to_store
from fairlib.modules.agent.verification import verify_observation

logger = get_logger(__name__)

_T = TypeVar("_T")

# The rewrite's system message when neither role_description nor the
# planner's role_definition names a role.
_DEFAULT_REWRITE_ROLE = "A helpful AI assistant."

# The correction after a reply the planner refused; the planner's error message
# follows it on the next line and closes the turn.
_CORRECTION_FRAME = "Your previous response could not be used:\n"

# The correction after a reply cut off by the output budget. It names the
# budget and no reply format, so it holds for every planner.
_TRUNCATED_CORRECTION = (
    "Your previous response was cut off by the output budget before it was "
    "complete. Reply again, more briefly."
)


def _checked_context_providers(
    value: object,
) -> Tuple[Tuple[str, ContextProvider], ...]:
    """Each provider with the id it names, refused unless a sequence of ContextProviders with distinct ids.

    Each id is read once, here; the contract keeps it the same.
    """
    if exact_isinstance(value, (str, bytes, bytearray)) or not exact_isinstance(
        value, collections.abc.Sequence
    ):
        raise ConfigurationError(
            "SimpleAgent context_providers must be a sequence of ContextProviders; "
            f"got {type_name(value)}."
        )
    providers: List[Tuple[str, ContextProvider]] = []
    for provider in tuple(value):
        checked(provider, ContextProvider, "SimpleAgent context_providers")
        try:
            provider_id = provider.id
        except FairlibError:
            raise
        except Exception as exc:
            raise ConfigurationError(
                "SimpleAgent context_providers holds a provider whose id raised "
                f"{exception_type_name(exc)}: {exception_text(exc)}."
            ) from exc
        if not exact_isinstance(provider_id, str) or not provider_id:
            raise ConfigurationError(
                "SimpleAgent context_providers holds a provider whose id is not "
                f"a non-empty str; got {type_name(provider_id)}."
            )
        provider_id = exact_str(provider_id)
        if any(provider_id == seen for seen, _ in providers):
            raise ConfigurationError(
                f"SimpleAgent context_providers holds two providers with the id "
                f"'{provider_id}'; each names its own events and errors, so ids "
                "are distinct."
            )
        providers.append((provider_id, provider))
    return tuple(providers)


def _checked_contribution(provider_id: str, answer: object) -> List[Message]:
    """The messages a provider answered, each a user Message holding only text and media.

    Raises:
        ConfigurationError: When the answer is not such a sequence.
    """
    problem = contribution_problem(answer)
    if problem:
        raise ConfigurationError(f"Context provider '{provider_id}' {problem}.")
    return list(cast(Sequence[Message], answer))


class _TurnEnd(NamedTuple):
    """How a run's loop ended: the answer text, the answer, its step and its taint.

    taint is the taint of the view the answer was planned from.
    """

    text: str
    answer: FinalAnswer
    step: int
    taint: Taint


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


@contextmanager
def _planner_read(planner: AbstractPlanner, member: str) -> Iterator[None]:
    """Type a foreign failure of the contract member read inside the block.

    A planner is plugin code, so its property may raise anything.

    Raises:
        ConfigurationError: Naming the planner class and the member,
            chained, when the read raises an exception that is not a
            fairlib error; a fairlib error passes through unchanged.
    """
    try:
        yield
    except Exception as exc:  # noqa: BLE001 - a planner property is plugin code
        if exact_isinstance(exc, FairlibError):
            raise
        raise ConfigurationError(
            f"SimpleAgent could not read {type_name(planner)}.{member}: "
            f"{exception_type_name(exc)}: {exception_text(exc)}"
        ) from exc


def require_shared_tool_registry(
    planner: AbstractPlanner, tool_executor: ToolExecutor
) -> None:
    """Require the planner's optional catalog to share the executor's registry."""
    with _planner_read(planner, "tool_registry"):
        planner_reg = planner.tool_registry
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


def _planner_counts(
    planner: AbstractPlanner, ceiling_limit: int
) -> Tuple[Optional[int], Optional[int]]:
    """The count planner states and the per-turn ceiling it gives an agent under ceiling_limit.

    ceiling_limit 0 is no limit. A stated count that is not an exact int of
    at least 1, or that is above a set limit, is refused with
    ConfigurationError, and so is a read of the count that raises
    (_planner_read). A planner that states None gives the limit when it is
    set, else None.
    """
    with _planner_read(planner, "max_actions_per_turn"):
        stated = planner.max_actions_per_turn
    if stated is None:
        return None, ceiling_limit or None
    name = f"SimpleAgent planner {type_name(planner)}.max_actions_per_turn"
    count = exact_int(stated, name, minimum=1)
    if ceiling_limit and count > ceiling_limit:
        raise ConfigurationError(
            f"SimpleAgent planner {type_name(planner)} states "
            f"max_actions_per_turn={count}, above "
            f"limits.agent.max_actions_per_turn_ceiling={ceiling_limit}. Give "
            "the planner a count of at most the limit, or raise the limit."
        )
    return count, count


def _check_stored_steps(
    planner: AbstractPlanner, stated: Optional[int], log: SessionLog
) -> None:
    """Refuse planner when a step in log's view holds more calls than stated; render the view.

    stated is the count planner stated when it was installed; None states no
    bound. A Range's messages are literal and hold no step. Rendering the
    whole view once refuses, as a read of it would, a stored step or
    observation planner cannot render, before anything is written.

    Raises:
        ConfigurationError: Naming the planner, its count, the step's position
            and session and the calls it holds, and saying to reset or fork
            the log first; or what rendering the view raises.
    """
    view = TranscriptView(log, planner)
    if stated is not None:
        largest: Optional[Commit] = None
        for record in view.records:
            if not isinstance(record, Commit) or record.kind != "step":
                continue
            if len(record.call_ids) > max(
                stated, 0 if largest is None else len(largest.call_ids)
            ):
                largest = record
        if largest is not None:
            held = len(largest.call_ids)
            raise ConfigurationError(
                f"SimpleAgent planner {type_name(planner)} states "
                f"max_actions_per_turn={stated}, but the step at position "
                f"{largest.position} of session {bounded(log.session_id, 80)!r} "
                f"holds {held} calls; install a planner that states at least "
                f"{held}, or reset or fork the log first."
            )
    _ = view.messages


def _check_model_needs(planner: AbstractPlanner, llm: ChatModel) -> None:
    """Refuse a planner whose model_needs llm does not declare.

    A model_needs that cannot be read or is not a ModelNeeds is refused too. A model
    that has not yet stated tool_results is accepted here, and its first role "tool"
    observation is refused.
    """
    with _planner_read(planner, "model_needs"):
        needs = planner.model_needs
    if type(needs) is not ModelNeeds:
        raise ConfigurationError(
            f"SimpleAgent planner {type_name(planner)}.model_needs must be a "
            f"ModelNeeds, got {type_name(needs)}. A planner declares what it "
            "requires of its model as model_needs; one that reads and writes "
            "text declares ModelNeeds()."
        )
    declared = llm.get_model_capabilities()
    lacking = [
        name
        for name in ("tool_calling", "tool_results")
        if getattr(needs, name) and getattr(declared, name) is False
    ]
    options = needs.generation_options - declared.generation_options
    if options:
        lacking.append(f"the options {option_name_labels(list(options))}")
    if lacking:
        raise ConfigurationError(
            f"SimpleAgent planner {type_name(planner)}.model_needs asks for "
            f"{' and '.join(lacking)}, which {type_name(llm)} does not declare; "
            "use a model that declares them or a planner that needs less."
        )


def _check_resumed(
    saved: RunState, callables: Tuple[str, ...], options: Mapping[str, Any]
) -> None:
    """Refuse a resume that passes generation options or leaves out a callable its run was given.

    Raises:
        InvalidAgentInputError: Naming what to leave out or pass again.
    """
    if options:
        raise InvalidAgentInputError(
            "A resumed run keeps the generation options it paused with; pass none."
        )
    missing = [name for name in saved.callables if name not in callables]
    if missing:
        raise InvalidAgentInputError(
            f"The paused run was given {', '.join(missing)}; pass them again to "
            "resume it."
        )


async def _of_tool(name: str, member: Awaitable[_T]) -> _T:
    """Await a tool's member, wrapping a raise that is not a FairlibError as the tool's failure."""
    try:
        return await member
    except Exception as exc:
        if exact_isinstance(exc, FairlibError):
            raise
        raise ToolInvocationError.wrap(name, exc) from exc


def require_shared_llm(planner: AbstractPlanner, llm: ChatModel) -> None:
    """Require the planner's optional model to be the agent's llm object."""
    with _planner_read(planner, "llm"):
        planner_llm = planner.llm
    if planner_llm is not None and planner_llm is not llm:
        raise ConfigurationError(
            "SimpleAgent llm and planner.llm are different objects; "
            "planner steps would run on one model while validator "
            "rewrites and adapter events ride another. Pass the same "
            "model to both the agent and the planner."
        )


class SimpleAgent(AbstractAgent):
    """
    An agent that uses a planner to reason and act in a loop.

    Its session lives in session_log: every run appends to it and every step
    plans from its view, so a conversation carries from one run to the next
    until the log is reset (await agent.session_log.reset()). A compactor
    bounds the view; with none, the model reads the whole session.
    """

    # The bus the events property holds, set once by the constructor.
    _events: AgentEventBus

    # The value set on this agent, or None while unset; role_description
    # reads it, and falls back to _default_role_description when unset.
    _role_description: Optional[str] = None

    # The log the session_log property holds.
    _session_log: SessionLog

    # Construction

    def __init__(
        self,
        llm: ChatModel,
        planner: AbstractPlanner,
        *,
        max_steps: int = 10,
        role_description: Optional[str] = None,
        tool_executor: Optional[ToolExecutor] = None,
        events: Optional[AgentEventBus] = None,
        repeated_call_threshold: Optional[int] = None,
        max_parse_attempts: Optional[int] = None,
        max_tool_retries: Optional[int] = None,
        perception: Optional[Perception] = None,
        action_verifier: Optional[ActionVerifier] = None,
        lifecycle_hooks: Optional[LifecycleHooks] = None,
        stream: Optional[bool] = None,
        budget: Optional[CostBudget] = None,
        session_log: Optional[SessionLog] = None,
        compactor: Optional[Compactor] = None,
        context_providers: Sequence[ContextProvider] = (),
        durable_executor: Optional[AbstractDurableExecutor] = None,
    ):
        """Assemble the agent.

        Args:
            llm: The language model behind the planner and the validator rewrite.
            planner: Decides the next step from history and the current
                request. It declares model_needs as a ModelNeeds, and the
                count it states through max_actions_per_turn is the agent's
                per-turn ceiling. Assigning planner later runs the same
                checks.
            max_steps: Hard ceiling on reasoning steps per run, an exact int
                of at least 1; anything else is refused with
                ConfigurationError. Every argument after planner is passed
                by keyword.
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
                that is not an AgentEventBus is refused with
                ConfigurationError before anything is bound. The bus is set
                once: assigning agent.events a different bus later is
                refused the same way. The agent binds this bus into the llm,
                planner, and executor; an executor already bound to a
                different bus is rejected with ConfigurationError, so agents
                that share an executor must share a bus. Assigning
                tool_executor later runs the same checks.
            repeated_call_threshold: Times one call is made in a run, the
                same tool, the same input and the same result, before the
                loop guard trips and LoopGuardTrippedEvent fires; every
                later repeat fires one too. Every call the model asked for
                counts, a refused one included, with the model's own input;
                the result is the observation text before the post-tool hook
                and the action verifier. 0 disables; otherwise at least 2, and 1 is
                refused with ConfigurationError, since one call is not a
                repeat. None reads
                agent.loop_guard.repeated_call_threshold. A trip ends its
                turn with one correction turn, after the observations,
                holding one sentence per repeated call, so the model reads
                that the call and its result are not new. With
                agent.loop_guard.stop_on_trip on, the first trip raises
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
                is either. Retries emit ToolCallRetryEvent.
            perception: Turns what arun is given into the user turn, an async
                callable from the input to a user Message. It runs before the
                input screen and before anything is written, so what it
                returns is all the log, the model and the trace keep of the
                input. None takes a str or a user Message as the turn.
                Anything not callable is refused with ConfigurationError.
            action_verifier: Post-action check on each successful
                observation, an async callable from VerificationContext to
                VerificationResult. Rejections
                append feedback to the observation and emit
                ActionVerificationEvent. Runs after the post-tool hook.
            lifecycle_hooks: A LifecycleHooks record: a pre-model hook that
                may veto a step, and a post-tool hook that may rewrite an
                observation before the verifier reads it. Anything else is
                refused with ConfigurationError.
            stream: Whether the validator rewrite consumes the model via
                astream and emits ModelStream events; None reads
                streaming.enabled. The planner streams its own calls. With
                a validator, a rejected answer has already streamed before
                the rewrite streams its replacement.
            budget: Optional CostBudget in force for each run of this agent,
                so every billable model call the run causes (a planner's, a
                tool's, a compactor's) is reserved and settled against it.
                Agents sharing one model may hold different budgets; each is
                charged only its own runs. With None, a run delegated from
                another agent's is charged to that agent's budget, and any
                other run to none. A budget that is not a CostBudget raises
                ConfigurationError, before it is attached.
            session_log: A log the agent takes as its own at once, as a runner
                sets one on agent.session_log, and whose records the agent's
                bus publishes. A log opened on a store with SessionLog.open
                persists every record a run appends, so a log opened later on
                the same store and id reads the same session. None gives the
                agent a fresh SessionLog() of its own, held in this process
                under a new id. Anything else is refused with
                ConfigurationError.
            compactor: Asked for one change to the view once per step,
                before the planner reads it, through SessionLog.compact, and
                bound to the agent's bus for each run so its own model calls
                publish there, so one compactor serves one agent's run at
                a time. None compacts nothing. Anything but a Compactor is
                refused with ConfigurationError.
            context_providers: Asked in order, once for every model request
                the run sends (each step's planner request and each
                validator rewrite), with the view and the turn's stored
                request, and bound to the agent's bus for each run. What one
                answers is stamped Provenance.CONTEXT, screened by a passed
                input screen as a tool's result is, placed just before the
                request, counted as untrusted toward the step's taint and
                published on ContextContributedEvent; none of it reaches the
                log, so a resume asks again. A provider that raises fails the
                run: a FairlibError as raised, anything else as
                ContextProviderError, and an answer that is not user messages
                as ConfigurationError. Anything but a sequence of
                ContextProviders with distinct ids is refused with
                ConfigurationError.
            durable_executor: Runs each model request of a step or a
                validator rewrite and the effect of each tool call of this
                agent's runs, never of a run it delegates to. None awaits each
                directly. Anything but an AbstractDurableExecutor is refused
                with ConfigurationError.
        """
        from fairlib.core.config import resolve_setting

        max_steps = _checked_count(max_steps, "max_steps", 1)
        # The contract declares each of these four as optional, as plain
        # attributes; this agent always has them, behind properties whose
        # setters check what they are given.
        # The events setter refuses a non-bus here, before anything binds.
        self.events = (  # pyright: ignore[reportIncompatibleVariableOverride]
            events if events is not None else AgentEventBus()
        )
        self.llm = llm  # pyright: ignore[reportIncompatibleVariableOverride]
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
        self._planner_count, self._max_actions_per_turn = self._checked_planner(planner)
        self._planner = planner
        self._take_log(SessionLog() if session_log is None else session_log)
        self.compactor: Optional[Compactor] = (
            None if compactor is None else checked(compactor, Compactor, "SimpleAgent")
        )
        self._durable_executor: Optional[AbstractDurableExecutor] = (
            None
            if durable_executor is None
            else checked(durable_executor, AbstractDurableExecutor, "SimpleAgent")
        )
        # How many model requests each step of the run in flight has made.
        self._model_attempts: Dict[int, int] = {}
        self._in_flight = False
        self._checkpoints = False
        self._context_providers = _checked_context_providers(context_providers)
        self.max_steps = max_steps
        self.tool_executor = tool_executor  # pyright: ignore[reportIncompatibleVariableOverride]
        self.role_description = role_description  # pyright: ignore[reportIncompatibleVariableOverride]

        # The budget is checked first and only then attached to the bus, so a
        # refused budget never subscribes. arun puts it in force for each run.
        self.budget = require_cost_budget(budget)
        if self.budget is not None:
            self.budget.attach(self.events)
            # EXTERNAL ceilings come from limits.budget.max_external_calls or
            # the security manager constructor; spend budgets do not invent one.
        planner.bind_event_bus(self.events)

        # The loop guard catches a call repeated with the same result anywhere
        # in the run. Whether a trip stops the run is settings policy.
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
        if self.repeated_call_threshold == 1:
            raise ConfigurationError(
                "SimpleAgent repeated_call_threshold=1 is refused: one call is "
                "not a repeat, so the loop guard would trip on the first call "
                "of every tool. Pass 0 to turn the guard off, or at least 2."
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
        if perception is not None and not callable(perception):
            raise ConfigurationError(
                f"SimpleAgent perception must be callable; got {type_name(perception)}."
            )
        self._perception = perception
        self._action_verifier = action_verifier
        self._lifecycle_hooks = checked_hooks(lifecycle_hooks)

    @property
    def session_log(self) -> SessionLog:
        """The log this agent's session is held in."""
        return self._session_log

    @session_log.setter
    def session_log(self, log: SessionLog) -> None:  # pyright: ignore[reportIncompatibleVariableOverride]
        """Take log as this agent's session; this agent's bus publishes its records.

        Raises:
            ConfigurationError: When log is not a SessionLog, or while a run
                is in flight; the agent keeps its log.
        """
        self._refuse_in_flight()
        self._take_log(log)

    def _refuse_in_flight(self) -> None:
        """Refuse what would change the agent under the run in flight."""
        if self._in_flight:
            raise ConfigurationError(
                "SimpleAgent runs one run at a time, and one is in flight; build "
                "an agent for each run that runs at once."
            )

    def _take_log(self, log: SessionLog) -> None:
        """Do what the session_log setter does, for it and for the constructor."""
        self._session_log = checked(log, SessionLog, "SimpleAgent.session_log")
        log.bind_event_bus(self.events)

    @property
    def transcript(self) -> TranscriptView:
        """The view of session_log, rendered by planner, read with no model call."""
        return TranscriptView(self.session_log, self.planner)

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

        The planner's real type must be an AbstractPlanner, it must declare
        model_needs as a ModelNeeds that the agent's llm declares (one that has
        not yet stated tool_results is accepted), must share that llm and the
        installed executor's registry, and a count it states must be an exact
        int of at least 1 and not above
        limits.agent.max_actions_per_turn_ceiling when that limit is set.
        Assigned after construction, it must also state at least the calls of
        every step the session log's view reads, and render that view. Each
        is refused with ConfigurationError before anything changes, so a
        refused assignment keeps the current planner; reset or fork the log
        to start over under a planner stating fewer calls.
        An accepted planner is bound to this agent's bus, and its count is
        the agent's per-turn ceiling.
        """
        stated, ceiling = self._checked_planner(planner)
        _check_stored_steps(planner, stated, self.session_log)
        planner.bind_event_bus(self.events)
        self._planner = planner
        self._planner_count = stated
        self._max_actions_per_turn = ceiling

    @property
    def llm(self) -> ChatModel:
        """The model this agent's steps and validator rewrites run on."""
        return self._llm

    @llm.setter
    def llm(self, llm: ChatModel) -> None:
        """Install a model, at construction or later, under the planner's checks.

        A bare adapter is refused with how to wrap it. The model must declare
        the installed planner's model_needs and be the planner's llm when it
        holds one; each is refused with ConfigurationError before anything
        changes, so a refused assignment keeps the current model.
        """
        llm = checked_chat_model(llm, "SimpleAgent")
        # During construction no planner is installed yet; _checked_planner
        # then checks the pair.
        planner = getattr(self, "_planner", None)
        if planner is not None:
            _check_model_needs(planner, llm)
            require_shared_llm(planner, llm)
        self._llm = llm

    def _checked_planner(
        self, planner: AbstractPlanner
    ) -> Tuple[Optional[int], Optional[int]]:
        """The count planner states and its per-turn ceiling here, after the checks.

        It changes nothing. Refuses with ConfigurationError a planner whose real
        type is not an AbstractPlanner, whose model_needs is not a ModelNeeds or
        asks for what the agent's llm does not declare, whose llm is not the
        agent's, whose registry is not the installed executor's, or whose count
        _planner_counts refuses.
        """
        checked_planner(planner, "SimpleAgent")
        _check_model_needs(planner, self.llm)
        require_shared_llm(planner, self.llm)
        # During construction no executor is installed yet; the
        # tool_executor setter then checks the pair.
        executor = getattr(self, "_tool_executor", None)
        if executor is not None:
            require_shared_tool_registry(planner, executor)
        return _planner_counts(planner, self._max_actions_per_turn_limit)

    @property
    def tool_executor(self) -> ToolExecutor:
        """The executor that runs this agent's tool calls."""
        return self._tool_executor

    @tool_executor.setter
    def tool_executor(self, executor: Optional[ToolExecutor]) -> None:
        """Install an executor, at construction or later, under the construction checks.

        None installs a ToolExecutor over the planner's registry, or over a
        fresh empty ToolRegistry when the planner offers none, with no
        security manager. The executor must be a ToolExecutor, must serve the
        planner's registry and must not be bound to a bus other than this
        agent's; each is refused with ConfigurationError before anything
        changes, so a refused assignment leaves the current executor in place. An
        accepted executor is bound to this agent's bus, and so is its
        security manager.
        """
        if executor is None:
            with _planner_read(self.planner, "tool_registry"):
                planner_reg = self.planner.tool_registry
            executor = ToolExecutor(
                planner_reg if planner_reg is not None else ToolRegistry()
            )
        executor = checked_tool_executor(executor, "SimpleAgent")
        # An executor already bound to a different bus is a conflict, not a
        # fallback: its tool events would land where no subscriber sees them.
        exec_bus = executor.event_bus
        if exec_bus is not None and exec_bus is not self.events:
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
        security = executor.security_manager
        if security is not None:
            security.bind_event_bus(self.events)
        self._tool_executor = executor

    @property
    def events(self) -> AgentEventBus:
        """The bus the agent's run publishes on, which its collaborators bind to.

        It is set once, to an AgentEventBus, since a second bus would leave the
        collaborators publishing where its subscribers no longer listen.
        """
        return self._events

    @events.setter
    def events(self, bus: AgentEventBus) -> None:
        """Set the agent's bus once; setting the same bus again changes nothing.

        Raises:
            ConfigurationError: When bus is not an AgentEventBus, or when the
                agent already has a different bus; the agent keeps the bus it had.
        """
        checked(bus, AgentEventBus, "SimpleAgent.events")
        held = getattr(self, "_events", None)
        if held is bus:
            return
        if held is not None:
            raise ConfigurationError(
                f"{type_name(self)} already has an event bus; its events is set "
                "once and cannot be replaced by another bus."
            )
        self._events = bus

    @property
    def role_description(self) -> str:
        """The agent's description of itself, shown to a manager for a worker.

        A value the agent holds wins; otherwise it is _default_role_description.
        """
        if self._role_description is not None:
            return self._role_description
        return self._default_role_description()

    @role_description.setter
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
        user_input: object,
        *,
        resume: bool = False,
        validator: Optional[Validator] = None,
        action_verifier: Optional[ActionVerifier] = None,
        lifecycle_hooks: Optional[LifecycleHooks] = None,
        max_retries: int = 2,
        similarity_threshold: float = 0.95,
        generation_options: Optional[Mapping[str, Any]] = None,
        authorizers: Sequence[Authorizer] = (),
    ) -> Union[str, NeedsInput]:
        """Run the agent and return the final answer, or NeedsInput when a call waits.

        The run starts with one append to session_log: Status running and the
        user turn, which every step's planner call then reads from the history.
        Before them, a bare user turn left by an earlier run that committed
        nothing after it is dropped by a Rewound, and a request whose last step
        settled with no final answer is followed by a correction saying it
        ended without an answer, so the new request is read as its own. The
        final answer commits with Status completed, and a run that raises a
        FairlibError appends Status failed. An entry refused before the run
        starts writes nothing.

        Without a validator, runs one ReAct cycle: plan, act, observe,
        repeat until the planner returns a FinalAnswer or max_steps is
        reached.

        With validator= set, runs the cycle and hands the final answer
        text to the validator. If approved, returns immediately. If
        rejected, the agent retries up to max_retries times by calling the
        LLM directly with the full conversation history and the rejected
        response plus the validator's feedback as ephemeral context; neither
        the rejected answer nor the feedback is committed to the session log.
        The retry does NOT re-enter the planner or re-run tools; the contract
        is "your work was correct, only the wrap-up needs to change."

        Args:
            user_input: What the perception turns into the user turn, of any
                type. With no perception it is a plain string (the agent
                constructs a default user Message internally) or a pre-built
                Message with role="user". The Message form lets callers attach
                importance="pinned" or metadata to the user turn so
                those signals survive compaction (a shipped compactor keeps
                a pinned turn verbatim). A ResumeInput answers what a paused
                run waits on and resumes it, as resume does, its answers
                appended with Status running.
            resume: When True, continue the recorded turn while the log's
                last user turn has no final answer (session_log.turn.answered
                is False), whether its last step's calls have settled or not
                and when it has no step yet: no user turn is appended and the
                recorded turn is the request (orchestration crash resume). On
                a log whose last turn is answered, or with no user turn, the
                run reads user_input as a plain arun does, so a retried job
                on a finished log plans again. A continued turn, like a
                ResumeInput, reads no user_input, so nothing is perceived or
                screened. On a log whose last step has a call waiting for a
                person's input, it returns that NeedsInput again with no model
                call and nothing written. Otherwise the last step's unsettled
                calls run first, without a model call or a second
                AgentStepEvent, and the loop goes on at the next step. A
                top-level run saves its state with each tool step it commits and
                at a pause, and a resume after a pause or a crash goes on from
                the latest: its run id, its counters, max_retries,
                similarity_threshold and its generation options, each saved
                tool state given back to its tool and the EXTERNAL count to
                the executor's manager; AuthorizerChainChangedEvent fires when
                the chain's names differ from the saved ones, and
                ToolRunStateIgnoredEvent for a saved state whose tool is not
                registered. A turn whose run ended failed with every call
                settled, or that saved none, is continued by a new run.
            validator: Optional async callable receiving the final
                answer string and returning a Verdict. Pure pass/fail
                oracle on the response; extra context is the consumer's
                closure. A validator that raises is treated as a
                consumer bug and surfaces as ValidatorError.
            action_verifier: Optional post-action check for this call, an
                async callable from VerificationContext to
                VerificationResult. When None (the default), falls back to
                the verifier configured on the constructor. To skip
                verification for one call when a ctor verifier is set, pass
                an always-approve callable (e.g. lambda ctx:
                VerificationResult.approve()).
            lifecycle_hooks: Optional LifecycleHooks for this call, in place
                of the constructor's. When None (the default), falls back to
                the hooks configured on the constructor.
            max_retries: When validator is set, how many corrective
                retries to attempt after the first rejection.
                max_retries=0 means a single attempt with no retry on
                rejection. Default 2 (total: 1 original + 2 corrective).
                Ignored, and not validated, when validator is None and on a
                resumed run.
            similarity_threshold: Threshold (0.0 to 1.0) above which
                consecutive responses are considered near-duplicates.
                Default 0.95 catches near-identical output without
                false-positives on genuine variation. Uses
                difflib.SequenceMatcher.ratio(). When a near-duplicate is
                detected across validator retries, a ResponseRepeatEvent
                is emitted on the agent's event bus; None detects none. Ignored
                when validator is None and on a resumed run; with a validator,
                a value that is not a finite number is refused with
                ConfigurationError before anything is written.
            generation_options: Provider-neutral generation options for
                every model call of this run (max_tokens, temperature,
                top_p, stop, seed, ...), forwarded to the planner's model
                call and to a validator rewrite; each adapter aliases the
                names onto its own request. max_tokens is the output
                budget the length-retry policy (limits.agent) may raise when
                a planner turn is cut off on LENGTH. A name outside that
                vocabulary is refused before any model call.
            authorizers: Authorizers that join the chain of every tool call
                of this run, after the security manager's and after those a
                run delegating to this one passed down, and that reach the
                runs this run's tools open, a worker's included
                (ToolExecutor.run). They hold for this run only, so a resume
                passes them again if they were set. Anything but a list or
                tuple of named Authorizer is refused with ConfigurationError
                before any model call.

        Raises:
            InvalidAgentInputError: when resume is False on a log whose last
                step has calls that have not settled (it names
                session_log.abandon, rewind and reset, and writes nothing),
                when a resumed run is passed generation_options or is not
                passed a validator, action_verifier or lifecycle_hooks its run
                was given (nothing is written), when
                the turn the perception made (or user_input, with none) is not
                a non-empty str or a user Message with no provenance, or when
                the perception refuses the input, or when validator is set and
                max_retries is not a non-negative int. Also when the security
                manager's input screen rejects the user turn, before any run
                starts and before anything is written.
            PauseRefused: when a ResumeInput is refused, with nothing written:
                the log has nothing unfinished, an answer names no request of
                the turn or conflicts with one given, two answers on one call
                carry different arguments, or a person's rewrite does not
                validate against its tool's schema.
            PlannerParseError: when the planner fails to produce a
                parsable response on two consecutive attempts during
                the first ReAct cycle, never from validator retries. A
                tool-calling step whose model call reports done_reason LENGTH
                counts as such a failure and is never dispatched; so does a
                final answer cut off that way while the length-retry policy
                (limits.agent.length_retry_*) is on. With the policy off a cut
                final answer is returned and TruncatedFinalAnswerEvent fires.
                A step whose model call reports no usage cannot be judged.
            AdapterError: when the LLM provider itself fails (timeout,
                quota, malformed response) on any attempt.
            MaxStepsExceeded: when the first ReAct cycle reaches
                max_steps without the planner producing a FinalAnswer.
            LoopGuardStoppedError: when agent.loop_guard.stop_on_trip is
                on and the loop guard trips on a repeated call, after
                LoopGuardTrippedEvent.
            ToolInvocationError: when a tool's on_run_start raises something
                other than a FairlibError when the tool first becomes visible
                in the run, at its start or before a later step's planner call,
                or its restore_run_state does on a resume, before anything is
                written (a FairlibError it raises propagates as it is).
            CapabilityAttenuationError: when the executor's security
                manager carries no bag, or a bag wider than the enclosing
                security_manager_scope's (raised before any model call), or
                when a call of a turn was refused so (a nested agent's
                refusal, a worker bag wider than its parent, a delegation's
                child manager bound wider than the run's bag): the batch
                settles, no retry is dispatched, and the refusal is raised
                before any observation of it reaches the model or the session log.
            ConfigurationError: while a run of this agent is in flight,
                with nothing written; when generation_options carries a name
                outside the provider-neutral vocabulary, raised at the
                run's entry before any model call; when a security
                manager's bag answer is refused (the read raises, answers
                something other than a CapabilityBag or None, or the
                manager holds get_capability_bag or a method the dispatch
                reads as something not callable), at the run's start or at
                any dispatch or tool read of the run, raised as a refusal
                of a call is; when the executor's own manager holds
                begin_run as something not callable, or reading it raises,
                raised before any model call; when the run's state cannot be
                saved at a pause or a committed tool step, a generation option or
                a tool's run_state not being JSON:
                the step and its settled calls' observations are appended
                with no Pending, then Status failed, and a call that had not
                settled reads as may have started. A tool's run_state that
                raises anything but a FairlibError ends it the same way with
                ToolInvocationError.
            FairlibError: the perception's own, as it raised it, and a
                perception that raises anything else or answers anything but
                a Message ends the call with ConfigurationError; either way
                no run starts. The input screen's own, as it raised it, when it
                cannot judge the user turn or a tool result's text; at the
                user turn no run starts. A screen that raises anything else,
                answers anything but a Verdict, or an input_screen that cannot
                be read ends the run the same way with ConfigurationError.
            AuthorizationDeniedError: when an authorizer denied a call of
                the run, or of a run it delegated to, with ends_run True. An
                authorizer that raised a FairlibError ends the run with that
                error, and one that raised anything else, returned something
                other than a Decision, or asked for a person's approval ends it
                with ConfigurationError. Either is raised before any
                observation of it reaches the model or the session log.
                On a resumed step the observations of the calls that settled
                are appended first, then Status failed, and the step stays
                unfinished until session_log.abandon, rewind or reset; a
                security refusal of a call is raised the same way.
            ValidatorRejectedError: when every attempt under validator=
                was rejected. Carries last_response, last_feedback,
                attempt_count.
            ValidatorError: when the consumer-supplied validator itself
                raises a non-FairlibError exception, which ends the retry
                loop. Original exception preserved on __cause__. A validator
                that raises a FairlibError subtype propagates unwrapped.
            ActionVerificationError: when the consumer-supplied action
                verifier itself raises a non-FairlibError exception, or
                returns a malformed VerificationResult. Original
                exception preserved on __cause__ when wrapping. A
                verifier that raises a FairlibError subtype propagates
                unwrapped. Aborts the run without further steps.
            LifecycleHookError: when a lifecycle hook raises a
                non-FairlibError exception, or answers what its point does not
                allow. A hook that raises a FairlibError
                subtype propagates unwrapped. A post-tool hook raising
                aborts the run AFTER the turn's batch dispatched but
                BEFORE the turn commits to the session log: side effects
                already executed in that turn are real and on the event bus
                but unrecorded in the log, so rerunning after catching this
                may re-issue an already-executed mutating call.

        Returns:
            The agent's final answer as a string, or NeedsInput when a call
            waits for a person's input: an authorizer's Ask nobody could
            answer, or a tool's own InputRequired. The step is then appended
            in one store call with its settled calls' observations (the input
            screen, the post-tool hook and the verifier read those only), an
            Answered for each answer a channel gave, and a Pending holding
            the run's state; no end status is written, and session_log.status
            reads PAUSED. A resume pass that pauses again appends its new
            observations and a fresh Pending in one store call, and returns
            what still waits. A delegated run never pauses. Never returns a
            placeholder or apology copy on failure; failures raise.
        """
        # Every model call the run causes reads its options and its budget from
        # these scopes, a delegated worker's and a tool's own included.
        with (
            generation_options_scope(generation_options),
            cost_budget_scope(self.budget),
        ):
            # The model delivers its events to this agent's bus for the run only:
            # bound on entry, unbound on every exit, so an idle agent's bus hears
            # nothing from another agent's run on a shared model.
            self._refuse_in_flight()
            self.llm.bind_event_bus(self.events)
            try:
                self._in_flight = True
                if self.compactor is not None:
                    self.compactor.bind_event_bus(self.events)
                for _, provider in self._context_providers:
                    provider.bind_event_bus(self.events)
                # What the run's entry refuses starts no run: no begin_run, no
                # source opened and no on_run_start for a call that never got to run.
                generation_options = checked_generation_options(generation_options)
                # A planner stating fewer calls than a stored step, or one that
                # cannot render the view, is refused before anything is written.
                _check_stored_steps(self.planner, self._planner_count, self.session_log)
                # A step with a call that has not settled waits: answers continue
                # it, a resume with none reads what waits, and a new goal is
                # refused, so the last two call no model and write nothing.
                # One log handed between agents publishes on the bus of the
                # agent that runs it.
                log = self.session_log
                log.bind_event_bus(self.events)
                fold = log.turn
                answers: Tuple[Answered, ...] = ()
                resume_input = (
                    cast(ResumeInput, user_input)
                    if type(user_input) is ResumeInput
                    else None
                )
                if resume_input is not None:
                    answers = log.answered(resume_input.responses)
                    resume = True
                elif resume and fold.pending:
                    return NeedsInput(fold.pending)
                elif not resume and fold.unfinished:
                    raise InvalidAgentInputError(
                        "The session log's last step has calls that have not "
                        "settled. Resume it, or end it with session_log.abandon, "
                        "rewind or reset."
                    )
                callables = tuple(
                    name
                    for name, held in (
                        ("validator", validator),
                        ("action_verifier", action_verifier),
                        ("lifecycle_hooks", lifecycle_hooks),
                    )
                    if held is not None
                )
                unfinished = fold if resume and fold.unfinished else None
                # A resume goes on from the state its run last saved, at a
                # pause or a settled tool step, unless that run ended failed.
                continues = resume and log.resume_continues_turn
                failed = log.status is SessionStatus.FAILED
                saved = (
                    fold.run_state
                    if unfinished is not None or (continues and not failed)
                    else None
                )
                if saved is not None:
                    _check_resumed(saved, callables, generation_options)
                # A resume that continues an unanswered turn reads no input:
                # the recorded turn is the request, so nothing is perceived or
                # screened. Otherwise the perception makes the turn, and a
                # screen passed to the run's security manager judges it here,
                # before the run starts, so a refused turn starts no run,
                # reaches no log and publishes no event.
                if resume and self.session_log.resume_continues_turn:
                    messages = self.transcript.messages
                    user_msg = messages[current_request_index(messages) or 0]
                else:
                    user_msg, request_text = normalize_user_input(
                        await self._perceived(user_input)
                    )
                    await self._screen_user_turn(request_text)
                # The executor owns the run's duties: its id, the security
                # binding, begin_run, the tool sources and every tool's
                # on_run_start. A resumed run keeps its id and runs under the
                # options it paused with. Only a run no other run holds saves
                # its state at each settled tool step, as only such a run pauses.
                self._checkpoints = current_run_id() is None
                with generation_options_scope(
                    None
                    if saved is None
                    else plain_containers(saved.generation_options, what="RunState")
                ):
                    async with self.tool_executor.run(
                        run_id=None if saved is None else saved.run_id,
                        authorizers=authorizers,
                        resume=None if unfinished is None else log.resume_map(answers),
                        durable_executor=self._durable_executor,
                    ) as run_id:
                        self._refuse_unread_media()
                        return await self._arun_in_run(
                            run_id,
                            user_msg,
                            resume=resume,
                            validator=validator,
                            action_verifier=action_verifier,
                            lifecycle_hooks=lifecycle_hooks,
                            max_retries=max_retries,
                            similarity_threshold=similarity_threshold,
                            generation_options=generation_options,
                            authorizers=authorizers,
                            callables=callables,
                            unfinished=unfinished,
                            saved=saved,
                            answers=answers,
                            resume_input=resume_input,
                        )
            finally:
                self._in_flight = False
                for _, provider in self._context_providers:
                    provider.bind_event_bus(None)
                if self.compactor is not None:
                    self.compactor.bind_event_bus(None)
                self.llm.unbind_event_bus(self.events)

    async def _perceived(self, user_input: object) -> object:
        """The turn the perception makes of user_input, or user_input with none.

        Raises:
            ConfigurationError: When the perception raises anything but a
                FairlibError, or answers anything but a Message.
        """
        if self._perception is None:
            return user_input
        try:
            turn = await self._perception(user_input)
        except Exception as exc:
            if exact_isinstance(exc, FairlibError):
                raise
            raise ConfigurationError(
                f"The perception raised {exception_type_name(exc)}."
            ) from exc
        if not exact_isinstance(turn, Message):
            raise ConfigurationError(
                f"The perception answered a {type_name(turn)}, not a Message."
            )
        return turn

    async def _commit(self, records: Sequence[LogRecord]) -> None:
        """Append one turn's records to the log."""
        if not records:
            return
        await self.session_log.append(records)

    async def _arun_in_run(
        self,
        run_id: str,
        user_msg: Message,
        *,
        resume: bool = False,
        validator: Optional[Validator] = None,
        action_verifier: Optional[ActionVerifier] = None,
        lifecycle_hooks: Optional[LifecycleHooks] = None,
        max_retries: int = 2,
        similarity_threshold: float = 0.95,
        generation_options: Optional[Mapping[str, Any]] = None,
        authorizers: Sequence[Authorizer] = (),
        callables: Tuple[str, ...] = (),
        unfinished: Optional[TurnFold] = None,
        saved: Optional[RunState] = None,
        answers: Tuple[Answered, ...] = (),
        resume_input: Optional[ResumeInput] = None,
    ) -> Union[str, NeedsInput]:
        # The run's counters, frozen: the loop reads and replaces them. A pause
        # saves the names of the per-run callables passed and of the chain every
        # call of the run meets, the manager's and then the run's own, each read
        # as the executor reads it.
        manager = current_security_manager()
        chain = (*(() if manager is None else manager.authorizers), *authorizers)
        names = tuple(authorizer_name(authorizer) for authorizer in chain)
        if saved is None:
            # The validator's keywords are read only with a validator.
            checked = validator is not None
            if checked and (type(max_retries) is not int or max_retries < 0):
                raise InvalidAgentInputError(
                    "max_retries must be a non-negative int, got a value of type "
                    f"{type_name(max_retries)}."
                )
            state = RunState(
                run_id,
                generation_options=generation_options or {},
                max_retries=max_retries if checked else 0,
                similarity_threshold=similarity_threshold if checked else None,
                callables=callables,
                authorizers=names,
            )
        else:
            # A resumed run goes on from what it saved.
            await self._restore(saved, names)
            state = dataclasses.replace(saved, callables=callables, authorizers=names)
        active_verifier = (
            action_verifier if action_verifier is not None else self._action_verifier
        )
        active_hooks = (
            self._lifecycle_hooks
            if lifecycle_hooks is None
            else checked_hooks(lifecycle_hooks)
        )

        # A resume that continues the recorded turn plans it as a continuation,
        # so its first step does not send the request again.
        request = (
            None if resume and self.session_log.resume_continues_turn else user_msg
        )
        # The run starts with one append: what the last request left behind
        # settled, Status running and the user turn, or a resume's answers,
        # which every path then reads from the history. A typed end appends
        # Status failed on its own.
        taint = self.tool_executor.effective_taint(Taint.CLEAN)
        entry = self.session_log.entry_records(user_msg, resume=resume, taint=taint)
        await self._commit([*entry, *answers])
        # The start names the records the view reads once the entry is in, so
        # those and every record published after it fold to each step's view.
        self.events.emit(
            AgentRunStartEvent(
                run_id=run_id,
                input=user_msg,
                view=self.transcript.records,
                resume=resume_input,
            )
        )
        status = SessionStatus.INTERRUPTED
        error_type: Optional[str] = None
        # The end states the raise that leaves the run, so a cancel while the
        # failed status is written reads as the cancel.
        try:
            try:
                answer = await self._run_turns(
                    request,
                    state=state,
                    validator=validator,
                    action_verifier=active_verifier,
                    lifecycle_hooks=active_hooks,
                    unfinished=unfinished,
                )
            except FairlibError:
                await self.session_log.append([Status(SessionStatus.FAILED)])
                raise
            # A pause writes no end status: the fold says paused.
            paused = isinstance(answer, NeedsInput)
            status = SessionStatus.PAUSED if paused else SessionStatus.COMPLETED
            return answer
        except FairlibError as exc:
            status = SessionStatus.FAILED
            error_type = exception_type_name(exc)
            raise
        except BaseException as exc:
            # A cancel, or a raise that is not fairlib's, interrupts the run.
            error_type = exception_type_name(exc)
            raise
        finally:
            self._model_attempts.clear()
            self.events.emit(
                AgentRunEndEvent(run_id=run_id, status=status, error_type=error_type)
            )

    async def _run_turns(
        self,
        request: Optional[Message],
        *,
        state: RunState,
        validator: Optional[Validator],
        action_verifier: Optional[ActionVerifier],
        lifecycle_hooks: Optional[LifecycleHooks],
        unfinished: Optional[TurnFold] = None,
    ) -> Union[str, NeedsInput]:
        """Run the ReAct cycle, then the validator's retries when one is set.

        A resumed run first finishes the unfinished step. A cycle that pauses
        returns its NeedsInput, and nothing is validated.

        The retries read max_retries, similarity_threshold and the options from
        state, the run's state as the loop starts.
        """
        if unfinished is not None:
            finished = await self._resume_pass(
                state, unfinished, action_verifier, lifecycle_hooks
            )
            if isinstance(finished, NeedsInput):
                return finished
            state = finished
        # Fast path: no validator.
        if validator is None:
            ended = await self._arun_loop(
                state=state,
                initial_request=request,
                commit_final_answer=True,
                action_verifier=action_verifier,
                lifecycle_hooks=lifecycle_hooks,
            )
            return ended if isinstance(ended, NeedsInput) else ended.text

        # Validator path: the first cycle commits its tool observations as it
        # goes and hands back the final answer, so a rejection drops it cleanly.
        ended = await self._arun_loop(
            state=state,
            initial_request=request,
            commit_final_answer=False,
            action_verifier=action_verifier,
            lifecycle_hooks=lifecycle_hooks,
        )
        if isinstance(ended, NeedsInput):
            return ended

        response = ended.text
        verdict = await self._safe_validate(validator, response, attempt=1)
        if verdict.approved:
            await self._commit(
                [
                    Commit("step", ended.answer, taint=ended.taint),
                    Status(SessionStatus.COMPLETED),
                ]
            )
            return response

        last_response = response
        last_feedback = verdict.feedback
        run_id = state.run_id
        total_attempts = state.max_retries + 1
        self._publish_rejection(run_id, ended.step, 1, response, last_feedback)

        # Retries are direct model rewrites over the same history; the
        # planner is bypassed and tools do not re-run.
        for attempt in range(2, total_attempts + 1):
            retry_response, retry_usage, retry_taint = await self._whole_rewrite(
                run_id=run_id,
                previous_response=last_response,
                feedback=last_feedback,
                step=ended.step,
                attempt=attempt,
                generation_options=state.generation_options,
            )

            self._maybe_emit_response_repeat(
                previous=last_response,
                current=retry_response,
                attempt=attempt,
                threshold=state.similarity_threshold,
            )

            verdict = await self._safe_validate(
                validator, retry_response, attempt=attempt
            )
            if verdict.approved:
                approved = FinalAnswer(text=retry_response, usage=retry_usage)
                self._report_length_cut_final_answer(approved, ended.step)
                # The planner renders the stored answer in its own format on
                # every read, so it must be able to render this one.
                rendered_step(self.planner, approved)
                # The rewrite reads the view the rejected answer was planned
                # from, which no turn has changed since, and what the
                # providers added to it.
                await self._commit(
                    [
                        Commit("step", approved, taint=max(ended.taint, retry_taint)),
                        Status(SessionStatus.COMPLETED),
                    ]
                )
                return retry_response

            last_response = retry_response
            last_feedback = verdict.feedback
            self._publish_rejection(
                run_id, ended.step, attempt, retry_response, last_feedback
            )

        raise ValidatorRejectedError(
            last_response=last_response,
            last_feedback=last_feedback,
            attempt_count=total_attempts,
        )

    # The ReAct loop - what arun drives

    async def _arun_loop(
        self,
        *,
        state: RunState,
        initial_request: Optional[Message],
        commit_final_answer: bool,
        action_verifier: Optional[ActionVerifier] = None,
        lifecycle_hooks: Optional[LifecycleHooks] = None,
    ) -> Union[_TurnEnd, NeedsInput]:
        """Core ReAct loop. Used by both arun() entry paths internally.

        The user turn is already in the log, so each step commits only its own
        records. initial_request is the stored user turn the first step
        answers, or None when the first step continues a recorded turn; every
        later step, and the step after a correction, is a continuation the
        planner gets with no request.

        state holds the run's counters, its options and its guard; the loop
        reads it and replaces it, and keeps no counter of its own. A step's
        settled calls go to state.in_step, with the retries they spent, and
        the guard and the tallies read them when the step is whole.

        commit_final_answer controls whether the planner's FinalAnswer
        is committed to the session log before return. The no-validator path
        commits it (the public contract is "this is the final answer");
        the validator path defers the commit until after the validator
        approves so a rejected attempt leaves no trace beyond intermediate
        tool observations (which must persist for subsequent steps to
        read them).

        Returns:
            The _TurnEnd of the answer, which is already in the session log
            when commit_final_answer was True; otherwise the caller commits it
            on approval. NeedsInput when a call of a step waits, the step then
            in the log with its Pending.
        """
        request = initial_request

        hooks = lifecycle_hooks or LifecycleHooks()

        for step in range(state.step, self.max_steps):
            state = dataclasses.replace(state, step=step)
            logger.info(f"--- Step {step + 1}/{self.max_steps} ---")

            # One view serves the step: the compactor reads it, and the history
            # and the taint read it after any change, so each read path renders
            # the log once.
            view = self.transcript
            if self.compactor is not None:
                await self.session_log.compact(self.compactor, view)
            history = list(view.messages)
            # The taint of the view this step plans from: its step, its
            # dispatch and any retry of it run under it.
            view_taint = view.taint

            self.events.emit(
                AgentStepEvent(
                    step=step,
                    max_steps=self.max_steps,
                    history_length=len(history),
                )
            )

            blocked_answer = await run_pre_model_hook(
                hooks.pre_model,
                emit=self.events.emit,
                step=step,
                history=history,
                current_request=None if request is None else request.text,
            )
            if blocked_answer is not None:
                return await self._finalize_answer(
                    final_answer=blocked_answer,
                    state=state,
                    taint=view_taint,
                    commit_final_answer=commit_final_answer,
                    veto=True,
                )

            # The providers add to the request this step sends, and what they
            # add is text nothing vouches for.
            contributions = await self._contributions(
                view, history, run_id=state.run_id, step=step, attempt=1
            )
            planner_messages = history
            if contributions:
                view_taint = max(view_taint, Taint.UNTRUSTED)
                planner_messages = with_context(history, contributions)

            # What this step plans over and dispatches: a tool source may
            # answer differently per step.
            await self.tool_executor.refresh_tools(step)
            self._refuse_unread_media()

            # The plan and the call ids normalization mints are one model
            # request, so an executor that replays answers both from its record.
            async def plan() -> Any:
                plan_result = await self.planner.aplan(
                    planner_messages,
                    request,
                    step=step,
                    generation_options=plain_containers(
                        state.generation_options, what="The run's options"
                    ),
                )
                self._refuse_length_cut_batch(plan_result)
                self._refuse_length_cut_final_answer(plan_result)
                # A final answer ends the turn as it is; any other plan is
                # normalized to its thought and its batch of actions.
                if isinstance(plan_result, FinalAnswer):
                    return plan_result
                return normalize_step(
                    plan_result, max_actions_per_turn=self.max_actions_per_turn
                )

            # A parse error is re-prompted within max_parse_attempts; a
            # degraded model call propagates at once. A malformed plan shape
            # takes the same re-prompt path as unparseable text.
            try:
                turn_outcome = await self._model_call(plan, state.run_id, step)
                state = dataclasses.replace(state, parse_failures=0)
            except DegradedResponse as exc:
                self._emit_degraded_response(exc)
                raise
            except PlannerParseError as exc:
                failures = state.parse_failures + 1
                # will_retry also needs a step left to retry into; a parse
                # error on the final step ends in MaxStepsExceeded.
                retry_budget_remaining = failures < self._max_parse_attempts
                will_retry = retry_budget_remaining and step < self.max_steps - 1
                # A turn cut off on LENGTH is a budget failure, not a format
                # failure: the event says so, the correction says so, and
                # the opt-in policy raises the budget for the retry.
                truncated = self._turn_was_truncated(exc)
                # The length-retry policy may raise max_tokens in the options.
                options = dict(state.generation_options)
                retry_max_tokens = self._report_parse_error(
                    exc,
                    attempt=failures,
                    will_retry=will_retry,
                    step=step,
                    run_options=options,
                )
                state = dataclasses.replace(
                    state, parse_failures=failures, generation_options=options
                )
                if retry_budget_remaining:
                    if truncated:
                        logger.warning(
                            "Planner turn was cut off by the output budget "
                            "(attempt %d). Retrying%s.",
                            failures,
                            (
                                f" with max_tokens={retry_max_tokens}"
                                if retry_max_tokens is not None
                                else " with the same budget"
                            ),
                        )
                        retry_msg = Message.user(
                            _TRUNCATED_CORRECTION, provenance=Provenance.CORRECTION
                        )
                    else:
                        logger.warning(
                            "Planner returned empty/unparseable response "
                            "(attempt %d). Retrying.",
                            failures,
                        )
                        # The parse error's message is the planner's own
                        # correction, in its own reply format, so the frame
                        # adds nothing after it; the raw response is not
                        # replayed.
                        wording = bounded(
                            str(exc), limit("limits", "agent", "max_correction_chars")
                        )
                        retry_msg = Message.user(
                            _CORRECTION_FRAME + wording,
                            provenance=Provenance.CORRECTION,
                        )
                    # The retry runs as a continuation step. The correction is
                    # a user turn in position with a provenance, so it is never
                    # read as the conversation's own request.
                    await self._commit(
                        [Commit("correction", retry_msg, taint=Taint.CLEAN)]
                    )
                    request = None
                    continue
                logger.error(
                    "Planner failed %d consecutive times. Propagating "
                    "PlannerParseError to caller.",
                    failures,
                )
                raise

            if isinstance(turn_outcome, FinalAnswer):
                self._report_length_cut_final_answer(turn_outcome, step)
                return await self._finalize_answer(
                    final_answer=turn_outcome,
                    state=state,
                    taint=view_taint,
                    commit_final_answer=commit_final_answer,
                    veto=False,
                )

            # Every non-final step: dispatch the batch, build observations,
            # update the loop guard, commit once. A single call is a batch of
            # one. Each action holds the call id minted at normalization; a
            # call whose input is not JSON data settles as a failed call that
            # never runs.
            batch, call_ids, refusals = turn_outcome
            actions = batch.actions
            logger.info("Thought: %s", batch.thought.text)
            logger.info(
                "Action: %d tool call(s) [%s]",
                len(actions),
                ", ".join(a.tool_name for a in actions),
            )

            acted = await self._act(
                state,
                batch,
                step_to_store(batch, refusals),
                call_ids,
                refusals,
                taint=view_taint,
                hooks=hooks,
                action_verifier=action_verifier,
            )
            if isinstance(acted, NeedsInput):
                return acted
            state = acted

            # None is the planner's continuation signal for follow-up steps.
            request = None

        exc = MaxStepsExceeded(
            self.max_steps,
            partial_history=list(self.transcript.messages),
        )
        logger.warning(str(exc))
        raise exc

    async def _resume_pass(
        self,
        state: RunState,
        unfinished: TurnFold,
        action_verifier: Optional[ActionVerifier],
        lifecycle_hooks: Optional[LifecycleHooks],
    ) -> Union[RunState, NeedsInput]:
        """Run the unsettled calls of the unfinished step, and return the state of the step after it.

        The step finishes whatever max_steps now says, with no model call and
        no second AgentStepEvent, and its calls settled at the pause keep their
        in_step entries, matched by call id. A call settled by a refused pass
        has none, since a refusal writes no Pending.
        """
        begun = cast(Commit, unfinished.step)
        stored = cast(ToolCallBatch, begun.content)
        # The log holds read-only inputs; a call dispatches plain JSON data.
        batch = dataclasses.replace(
            stored,
            actions=tuple(
                dataclasses.replace(
                    a,
                    tool_input=plain_containers(a.tool_input, what="Action.tool_input"),
                )
                for a in stored.actions
            ),
        )
        states = [call.state for call in unfinished.calls]
        settled = [index for index, held in enumerate(states) if held == "settled"]
        await self.tool_executor.refresh_tools(state.step)
        self._refuse_unread_media()
        acted = await self._act(
            state,
            batch,
            stored,
            begun.call_ids,
            {},
            taint=begun.taint,
            hooks=lifecycle_hooks or LifecycleHooks(),
            action_verifier=action_verifier,
            only=[index for index in range(len(states)) if index not in settled],
            earlier={
                index: entry
                for entry in state.in_step
                for index, call_id in enumerate(begun.call_ids)
                if call_id == entry["call_id"]
            },
        )
        if isinstance(acted, NeedsInput):
            return acted
        return dataclasses.replace(acted, step=state.step + 1)

    async def _restore(self, saved: RunState, names: Tuple[str, ...]) -> None:
        """Give the resumed run what it last saved, and say what changed since.

        The EXTERNAL count goes back to the executor's own manager, each saved
        tool state to its tool, and a name the registry no longer holds emits
        ToolRunStateIgnoredEvent. Chain names other than the saved ones emit
        AuthorizerChainChangedEvent.
        """
        manager = self.tool_executor.security_manager
        if manager is not None:
            manager.restore_external_tool_count(saved.external_count)
        tools = self.tool_executor.tool_registry.get_all_tools()
        for name, held in saved.tool_state.items():
            if name not in tools:
                self.events.emit(ToolRunStateIgnoredEvent(tool_name=name))
                continue
            state = plain_containers(held, what=f"The saved state of tool '{name}'")
            await _of_tool(name, tools[name].restore_run_state(state))
        if saved.authorizers != names:
            self.events.emit(
                AuthorizerChainChangedEvent(saved=saved.authorizers, current=names)
            )

    async def _act(
        self,
        state: RunState,
        batch: ToolCallBatch,
        stored_step: ToolCallBatch,
        call_ids: Tuple[str, ...],
        refusals: Mapping[int, ToolInputValidationError],
        *,
        taint: Taint,
        hooks: LifecycleHooks,
        action_verifier: Optional[ActionVerifier],
        only: Optional[Sequence[int]] = None,
        earlier: Optional[Mapping[int, Mapping[str, Any]]] = None,
    ) -> Union[RunState, NeedsInput]:
        """Dispatch a step's calls, write what settled, and return the state after it.

        batch is the step as planned, stored_step as the log holds it, and
        refusals its inputs refused at normalization. only names the calls a
        resume pass runs, by turn position, its step already in the log, and
        earlier the in_step entries of the calls settled before its pause.
        Returns NeedsInput when a call waits, the step then in the log with
        its Pending.
        """
        # The stored step holds the minted call ids and a stand-in for each
        # refused input. The planner renders it, and each observation
        # against it, on every read; each is rendered once here and the
        # turn discarded, so a turn the planner cannot render never
        # reaches the log.
        step = state.step
        actions = batch.actions
        step_turn = rendered_step(self.planner, stored_step)
        # The step's records, appended together when the step commits; a
        # resume pass's step is in the log already.
        resuming = only is not None
        turn_records: List[Commit] = (
            []
            if resuming
            else [Commit("step", stored_step, call_ids=call_ids, taint=taint)]
        )

        # A refused input becomes a failed outcome that never dispatches.
        refused_by_index: dict[int, str] = {
            idx: refusal.failure_text() for idx, refusal in refusals.items()
        }
        # A refused input publishes the tool events any input refused before
        # dispatch does, holding the stand-in, never the value. It reaches
        # no authorizer, so it has no AuthorizationEvent.
        for idx, refusal in sorted(refusals.items()):
            self._publish_refused_input(
                state.run_id,
                call_ids[idx],
                stored_step.actions[idx],
                refusal,
                refused_by_index[idx],
                idx,
                step,
            )

        dispatch_indices = (
            list(only)
            if only is not None
            else [idx for idx in range(len(actions)) if idx not in refused_by_index]
        )
        dispatch_actions = [actions[idx] for idx in dispatch_indices]
        part = len(dispatch_indices) < len(actions)

        # The one dispatch path. The executor schedules the batch by side
        # effect, returns one result per action in order, and emits the
        # per-call events; a refused input never reaches it, so call_indices
        # keeps the survivors' original turn positions on those events.
        results: List[ToolCallResult] = []
        if dispatch_actions:
            results = await self.tool_executor.aexecute_batch(
                dispatch_actions,
                step=step,
                call_indices=(dispatch_indices if part else None),
                original_batch_size=(len(actions) if part else None),
                taint=taint,
            )
        refusal = self._security_refusal(results)
        if refusal is None and self.max_tool_retries > 0 and dispatch_actions:
            results, retries = await retry_retryable_tool_failures(
                run_id=state.run_id,
                tool_executor=self.tool_executor,
                events=self.events,
                max_tool_retries=self.max_tool_retries,
                dispatch_actions=dispatch_actions,
                dispatch_indices=dispatch_indices,
                results=results,
                step=step,
                original_batch_size=len(actions),
                taint=taint,
                spent=state.retries,
            )
            state = dataclasses.replace(state, retries={**state.retries, **retries})
            refusal = self._security_refusal(results)
        # A refusal ends the run before any observation of it is read; a
        # resume pass first keeps what else settled.
        if refusal is not None and not resuming:
            raise refusal
        # One ToolCallScreeningOutcome per settled call in turn order: a
        # refused input is a failure that never dispatched, and a missing
        # observation is a synthesized failure. A call waiting for a
        # person's input, one the batch did not start after it, or a refused
        # one, has not settled, so no screen, hook or verifier reads it.
        dispatch_result_by_index = dict(zip(dispatch_indices, results))
        unsettled = {
            idx: result
            for idx, result in dispatch_result_by_index.items()
            if result.pause is not None
            or result.not_dispatched
            or result.security_refusal is not None
        }
        settled = [
            idx
            for idx in sorted({*refused_by_index, *dispatch_indices})
            if idx not in unsettled
        ]
        outcomes: List[ToolCallScreeningOutcome] = []
        for idx in settled:
            act = actions[idx]
            if idx in refused_by_index:
                outcomes.append(
                    ToolCallScreeningOutcome(
                        tool_name=act.tool_name,
                        observation=refused_by_index[idx],
                        succeeded=False,
                        tool_input=act.tool_input,
                        call_id=call_ids[idx],
                        dispatched=False,
                        batch_index=idx,
                        taint=Taint.CLEAN,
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
                    observation=error.failure_text(),
                    succeeded=False,
                    error=error,
                    output=None,
                )
            elif not isinstance(result.observation, str):
                result = dataclasses.replace(
                    result, observation=str(result.observation)
                )
            # The post-tool hook and the verifier read the input that ran,
            # which is the Action's own input unless an authorizer rewrote it.
            outcomes.append(
                ToolCallScreeningOutcome(
                    tool_name=result.tool_name,
                    observation=result.observation,
                    succeeded=result.succeeded,
                    tool_input=result.tool_input,
                    call_id=call_ids[idx],
                    dispatched=result.dispatched,
                    batch_index=idx,
                    output=result.output,
                    taint=result.taint,
                    media=result.media,
                )
            )
        # A screen passed to the run's security manager judges each
        # dispatched result's text, the text the model would read, before
        # the post-tool hook and the verifier: a hit withholds it, so the
        # hook, the verifier, the session log and the model read that the call
        # ran and its result is withheld. A call that never reached its tool holds fairlib's
        # or a policy's text and is not screened.
        outcomes = [await self._screened(outcome, step) for outcome in outcomes]

        # One observation per outcome, in call order, formatted by the
        # planner, and one in_step entry: the call's guard digest, read as
        # the model asked for it with the observation before the hook and
        # the verifier, and whether it succeeded, a verification rejection
        # counting as a failure for the tallies. Entries of calls settled
        # before a pause are earlier's.
        entries: Dict[int, Mapping[str, Any]] = dict(earlier or {})
        for index, outcome in zip(settled, outcomes):
            asked = stored_step.actions[index]
            digest = guard_digest(
                asked.tool_name, asked.tool_input, outcome.observation
            )
            outcome = await apply_post_tool_hook(
                hooks.post_tool,
                emit=self.events.emit,
                step=step,
                outcome=outcome,
            )
            if action_verifier is None:
                observation, verification_failed = outcome.observation, False
            else:
                observation, verification_failed = await verify_observation(
                    events=self.events,
                    action_verifier=action_verifier,
                    step=step,
                    outcome=outcome,
                )
            entries[index] = {
                "call_id": call_ids[index],
                "digest": digest,
                "succeeded": outcome.succeeded,
                "verification_failed": verification_failed,
            }
            # Every observation, a failed call's included, is a handled
            # outcome the model reads and ToolCallPostEvent (or
            # ActionVerificationEvent) carries, so it logs at INFO. A tool
            # defect, an untyped exception, is logged loudly where the
            # executor wraps it.
            logger.info("Observation: %s", observation)
            # The planner renders the result for the wire, so it reads the
            # provider's id where the planner set one, else fairlib's. The
            # stored text is the text as it stands now.
            stored = Observation(outcome.tool_name, observation, media=outcome.media)
            self._checked_observation(
                step_turn,
                rendered_observation(
                    self.planner,
                    stored,
                    actions[index].provider_call_id or call_ids[index],
                ),
            )
            turn_records.append(
                Commit(
                    "observation",
                    stored,
                    call_ids=(call_ids[index],),
                    taint=outcome.taint,
                )
            )

        state = dataclasses.replace(
            state, in_step=[entries[index] for index in sorted(entries)]
        )
        if refusal is not None:
            await self._commit(turn_records)
            raise refusal
        if unsettled:
            return await self._paused(
                state,
                turn_records,
                {call_ids[idx]: result for idx, result in unsettled.items()},
            )
        # The step is whole: the tallies and the guard read its entries.
        state = dataclasses.replace(
            state,
            tool_attempts=state.tool_attempts + len(state.in_step),
            tool_successes=state.tool_successes
            + sum(
                1
                for e in state.in_step
                if e["succeeded"] and not e["verification_failed"]
            ),
            guard=state.guard + tuple(str(e["digest"]) for e in state.in_step),
            in_step=(),
            retries={},
        )

        # Repeated-call guard: a call whose tool, input and result equal an
        # earlier call of the run, by guard digest, trips once it has been
        # made threshold times, and again at every later repeat, one event
        # each. Every call the model asked for counts, a refused one the
        # same as one that ran, and each is read as the model asked for
        # it: never an authorizer's rewrite, and a refused input as the
        # stand-in the stored step holds. While the run goes on, the turn
        # ends with one correction turn holding a sentence per repeated
        # call, after its observations.
        stop_run = False
        repeated_tool_names: List[str] = []
        if self.repeated_call_threshold > 0:
            names = [stored_step.actions[index].tool_name for index in sorted(entries)]
            start = len(state.guard) - len(names)
            for index, name in enumerate(names, start):
                count = state.guard[: index + 1].count(state.guard[index])
                if count < self.repeated_call_threshold:
                    continue
                self.events.emit(
                    LoopGuardTrippedEvent(
                        count=count,
                        threshold=self.repeated_call_threshold,
                        step=step,
                    )
                )
                if self._stop_on_loop_guard_trip:
                    stop_run = True
                    break
                repeated_tool_names.append(name)
        if repeated_tool_names:
            turn_records.append(
                Commit(
                    "correction",
                    Message.user(
                        repeated_call_note(repeated_tool_names),
                        provenance=Provenance.CORRECTION,
                    ),
                    taint=Taint.CLEAN,
                )
            )

        # Commit the whole turn, with the state the next step starts from.
        if self._checkpoints:
            await self._saved(turn_records, dataclasses.replace(state, step=step + 1))
        else:
            await self._commit(turn_records)
        if stop_run:
            # The repeated call ran and its turn is committed, with no
            # note. The trip's LoopGuardTrippedEvent has already fired.
            exc = LoopGuardStoppedError(
                threshold=self.repeated_call_threshold,
                step=step,
                partial_history=list(self.transcript.messages),
            )
            logger.warning(str(exc))
            raise exc
        return state

    async def _paused(
        self,
        state: RunState,
        records: List[Commit],
        unsettled: Mapping[str, ToolCallResult],
    ) -> NeedsInput:
        """Write a paused step in one append, and return what it waits on.

        The append holds the step and its settled calls' observations, an
        Answered for each answer a channel gave on a call still paused, and the
        Pending _saved writes, with per unsettled call its decision, requests
        and state, or nothing for a call the batch did not start.
        """
        answered: List[LogRecord] = []
        calls: List[PendingCall] = []
        for call_id, result in unsettled.items():
            pause = result.pause
            if pause is None:
                calls.append(PendingCall(call_id))
                continue
            calls.append(
                PendingCall(call_id, pause.decision, pause.requests, pause.state)
            )
            answered.extend(Answered(response) for _, response in pause.answered)
        await self._saved(records, state, calls, answered)
        return NeedsInput(self.session_log.pending)

    async def _saved(
        self,
        records: Sequence[LogRecord],
        state: RunState,
        calls: Sequence[PendingCall] = (),
        between: Sequence[LogRecord] = (),
    ) -> None:
        """Append records, between and a Pending of calls holding the run's state, together.

        The state carries the EXTERNAL count of the executor's own manager and
        each tool's run_state. What stops the Pending being built, a value of
        the run's state that is not JSON or a run_state that raises, appends
        records alone, so settled work is kept, and the run ends typed.
        """
        manager = self.tool_executor.security_manager
        try:
            tool_state: Dict[str, Any] = {}
            for name, tool in self.tool_executor.tool_registry.get_all_tools().items():
                held = await _of_tool(name, tool.run_state())
                if held is not None:
                    tool_state[name] = held
            saved = dataclasses.replace(
                state,
                external_count=0
                if manager is None
                else manager.get_external_tool_count(),
                tool_state=tool_state,
            )
            pending = Pending(saved, tuple(calls))
        except FairlibError:
            await self._commit(records)
            raise
        await self._commit([*records, *between, pending])

    async def _finalize_answer(
        self,
        *,
        final_answer: FinalAnswer,
        state: RunState,
        taint: Taint,
        commit_final_answer: bool,
        veto: bool = False,
    ) -> _TurnEnd:
        """Complete a turn that ends in a FinalAnswer.

        Both the pre-model lifecycle-hook veto and the planner's own
        FinalAnswer converge here: emit the unverified-completion event when
        the run attempted tools and none succeeded, render the answer once
        through the planner's own format, so one the planner cannot render is
        refused before it is stored, and return the text, the answer, the step
        and taint, the taint of the view it was planned from (_TurnEnd). The
        step and the tallies are state's.
        commit_final_answer decides whether the final
        answer is committed here, with Status completed, or left for the
        validator path to commit on approval; it is returned either way. veto
        only changes the log line; the completion sequence is identical.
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
        step = state.step
        if state.tool_attempts > 0 and state.tool_successes == 0:
            self.events.emit(
                UnverifiedCompletionEvent(
                    tool_attempts=state.tool_attempts,
                    tool_failures=state.tool_attempts,
                    step=step,
                    output=final_answer_text,
                )
            )
        rendered_step(self.planner, final_answer)
        if commit_final_answer:
            await self._commit(
                [
                    Commit("step", final_answer, taint=taint),
                    Status(SessionStatus.COMPLETED),
                ]
            )
        # Otherwise the final answer is handed back for the caller to commit on
        # approval.
        return _TurnEnd(final_answer_text, final_answer, step, taint)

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
        run_id: str,
        previous_response: str,
        feedback: str,
        step: int,
        attempt: int,
        generation_options: Optional[Mapping[str, Any]] = None,
    ) -> Tuple[str, Optional[Usage], Taint]:
        """A validator rewrite (_retry_via_direct_llm) judged by the final answer's LENGTH rule.

        A rewrite whose model call reports done_reason LENGTH is not
        complete. With the length-retry policy on it takes the agent loop's
        path for a cut final answer: each cut fires PlannerParseErrorEvent
        (truncated, with the step of the answer it rewrites), and it is
        asked again within max_parse_attempts calls, at a larger max_tokens
        when the run set one and at the adapter's own budget otherwise. With
        the policy off it is returned, and an approved one fires
        TruncatedFinalAnswerEvent. The taint returned is UNTRUSTED when a
        provider added to any of its calls, else CLEAN.

        Raises:
            PlannerParseError: When the policy is on and the rewrite is still
                cut off after max_parse_attempts calls, carrying its usage and
                text.
        """
        options = plain_containers(generation_options or {}, what="The run's options")
        calls = 0
        taint = Taint.CLEAN
        while True:
            text, usage, call_taint = await self._retry_via_direct_llm(
                run_id=run_id,
                previous_response=previous_response,
                feedback=feedback,
                step=step,
                attempt=attempt,
                generation_options=options,
            )
            taint = max(taint, call_taint)
            calls += 1
            cut = usage is not None and usage.done_reason is DoneReason.LENGTH
            if not cut or not self._length_retry_policy_on():
                return text, usage, taint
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
        run_id: str,
        previous_response: str,
        feedback: str,
        step: int,
        attempt: int,
        generation_options: Optional[Mapping[str, Any]] = None,
    ) -> Tuple[str, Optional[Usage], Taint]:
        """Direct LLM rewrite of a rejected final answer, with its usage.

        Assembles a message list of [role system, *history, rejected
        assistant turn, feedback user turn] and invokes the model - via
        ainvoke, or via the streaming consumption path (source
        VALIDATOR_REWRITE, no step) when the agent's stream flag is on;
        the returned text is identical either way. The planner is
        bypassed; tools do not re-run. The rejected response is shown
        ephemerally - passed to this call but never committed to
        the session log. The system message is role_description; the user turn
        states the rejection reason and asks for only the rewritten
        answer, without mention of the rejection or the request.

        The context providers are asked for this call as for a step, under
        the step and attempt of the answer it asks for, and what they add is
        placed in history just before the request.

        Returns the rewritten text, the usage record of the model call that
        wrote it (None when the model reports none), so an approved rewrite
        is stored with its own usage, and UNTRUSTED when a provider added to
        the call, else CLEAN.
        """
        view = self.transcript
        history = list(view.messages)
        contributions = await self._contributions(
            view, history, run_id=run_id, step=step, attempt=attempt
        )
        taint = Taint.UNTRUSTED if contributions else Taint.CLEAN
        if contributions:
            history = with_context(history, contributions)
        system_msg = Message.system(self.role_description)
        rejected_turn = Message.assistant(previous_response)
        feedback_msg = Message.user(_validator_rewrite_request(feedback))
        # Adjacent user turns are joined, and the one list goes to both the
        # stream and the one-shot call, so the request and invocation
        # digests of the rewrite agree.
        rewrite_messages = coalesce_user_turns(
            [system_msg, *history, rejected_turn, feedback_msg]
        )

        async def rewrite() -> Tuple[str, Optional[Usage]]:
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
            return response_msg.text, reply_usage(response_msg)

        try:
            text, usage = await self._model_call(rewrite, run_id, step)
        except DegradedResponse as exc:
            self._emit_degraded_response(exc)
            raise
        return text, usage, taint

    async def _model_call(
        self, call: Callable[[], Awaitable[_T]], run_id: str, step: int
    ) -> _T:
        """One model request of step, through the durable executor when there is one."""
        attempt = self._model_attempts[step] = self._model_attempts.get(step, 0) + 1
        if self._durable_executor is None:
            return await call()
        return await self._durable_executor.model_call(
            call, run_id=run_id, step=step, attempt=attempt
        )

    async def _contributions(
        self,
        view: TranscriptView,
        history: Sequence[Message],
        *,
        run_id: str,
        step: int,
        attempt: int,
    ) -> List[Message]:
        """What the context providers add to one model request, in provider order.

        Each provider is asked with view, the view history was read from, and
        the stored request history holds, or None when it holds none. What one
        answers is stamped Provenance.CONTEXT, screened, and published on one
        ContextContributedEvent when it is not empty.

        Raises:
            FairlibError: A provider's own, as it raised it.
            ContextProviderError: When a provider raises anything else.
            ConfigurationError: When provide gives nothing to await, or its
                answer is not a sequence of user Messages holding only text
                and media.
        """
        if not self._context_providers:
            return []
        at = current_request_index(history)
        request = None if at is None else history[at]
        added: List[Message] = []
        for provider_id, provider in self._context_providers:
            answer = await self._provided(provider_id, provider, view, request)
            if not answer:
                continue
            stamped = [
                dataclasses.replace(message, provenance=Provenance.CONTEXT)
                for message in answer
            ]
            messages, reason = await self._screened_context(provider_id, stamped, step)
            self.events.emit(
                ContextContributedEvent(
                    run_id=run_id,
                    step=step,
                    attempt=attempt,
                    provider_id=provider_id,
                    messages=tuple(messages),
                    reason=reason,
                )
            )
            added.extend(messages)
        return added

    @staticmethod
    async def _provided(
        provider_id: str,
        provider: ContextProvider,
        view: TranscriptView,
        request: Optional[Message],
    ) -> List[Message]:
        """One provider's answer, checked, with a raise that is not fairlib's wrapped."""
        try:
            pending = provider.provide(view, request)
            if not inspect.isawaitable(pending):
                raise ConfigurationError(
                    f"Context provider '{provider_id}' gave a "
                    f"{type_name(pending)} from provide, nothing to await; "
                    "provide is async."
                )
            answer = await pending
            return _checked_contribution(provider_id, answer)
        except FairlibError:
            raise
        except Exception as exc:
            raise ContextProviderError(
                f"Context provider '{provider_id}' raised "
                f"{exception_type_name(exc)}: {exception_text(exc)}.",
                provider_id=provider_id,
            ) from exc

    async def _screened_context(
        self, provider_id: str, messages: Sequence[Message], step: int
    ) -> Tuple[List[Message], Optional[str]]:
        """The messages as the model reads them, withheld on a screen hit, and the first hit's reason.

        A message the passed input screen rejects becomes withheld_context's
        text, stamped Provenance.CONTEXT. The reason goes to the log and the
        event, never to the model.
        """
        screened: List[Message] = []
        reason: Optional[str] = None
        for message in messages:
            verdict = await self.tool_executor.screen_text(message.text)
            if verdict is None or verdict.approved:
                screened.append(message)
                continue
            hit = exact_str(verdict.feedback)
            logger.warning(
                "The input screen refused a message from context provider '%s' "
                "at step %d, so the model reads that it is withheld: %s",
                provider_id,
                step,
                hit,
            )
            if reason is None:
                reason = hit
            screened.append(
                Message.user(
                    withheld_context(provider_id), provenance=Provenance.CONTEXT
                )
            )
        return screened, reason

    def _checked_observation(self, step_turn: Message, observation: Message) -> Message:
        """Return the planner's observation, stamped, when every model carries its shape.

        The shape is checked_observation's: a role "user" message, or a role
        "tool" message answering a tool_calls entry of this step's assistant
        turn, which also needs a model that declares tool_results. Anything
        else would reach the model as a turn it refuses or misreads, so it is
        refused before it is committed. The returned copy holds
        Provenance.OBSERVATION, so a planner has no provenance to write.

        Raises:
            ConfigurationError: Naming the planner class and the rule, when
                the observation has any other shape; nothing is committed.
        """
        if observation.role == "tool":
            declared = self.llm.get_model_capabilities().tool_results
            if declared is not True:
                stated = (
                    "has not yet stated whether it carries tool results"
                    if declared is None
                    else "does not declare tool_results"
                )
                raise ConfigurationError(
                    f"{type_name(self.planner)}.render_observation returned a role "
                    f"'tool' observation, but {type_name(self.llm)} {stated}; return "
                    "a role 'user' observation."
                )
        return checked_observation(self.planner, step_turn, observation)

    def _refuse_unread_media(self) -> None:
        """Refuse a visible tool that declares media this run cannot carry to the model.

        The model's input_media must name every type the tool declares, and a
        planner whose model_needs asks for tool_results renders observations as
        role "tool" turns, which carry no media. The run checks this when it
        starts and after each read of the tool sources, so such a pairing stops
        before any model call sees the tool.

        Raises:
            ConfigurationError: Naming the tool, the media types and the model,
                or the tool and the planner.
        """
        readable = self.llm.get_model_capabilities().input_media
        with _planner_read(self.planner, "model_needs"):
            native = self.planner.model_needs.tool_results
        for name, tool in self.tool_executor.tool_registry.get_all_tools().items():
            if native and tool.output_media:
                raise ConfigurationError(
                    f"Tool '{name}' returns media, but {type_name(self.planner)} "
                    "renders observations as role 'tool' turns, which carry no "
                    "media; use a planner that renders them as user turns or "
                    "leave the tool out."
                )
            unread = tool.output_media - readable
            if unread:
                raise ConfigurationError(
                    f"Tool '{name}' returns {', '.join(sorted(unread))} media, which "
                    f"{type_name(self.llm)}'s input_media does not declare; use a "
                    "model that reads it or leave the tool out."
                )

    def _publish_rejection(
        self, run_id: str, step: int, attempt: int, draft: str, feedback: str
    ) -> None:
        """Publish the DraftRejectedEvent of one answer the validator rejected."""
        self.events.emit(
            DraftRejectedEvent(
                run_id=run_id,
                step=step,
                attempt=attempt,
                draft=draft,
                feedback=feedback,
            )
        )

    def _publish_refused_input(
        self,
        run_id: str,
        call_id: str,
        stored: Action,
        refusal: ToolInputValidationError,
        observation: str,
        index: int,
        step: int,
    ) -> None:
        """Publish the ToolCallPreEvent and the failed ToolCallPostEvent of a call refused at normalization.

        stored is the call as the stored step holds it, its input the stand-in
        naming the refused input's type.
        """
        self.events.emit(
            ToolCallPreEvent(
                run_id=run_id,
                call_id=call_id,
                step=step,
                tool_name=stored.tool_name,
                tool_input=defensive_copy(stored.tool_input),
                call_index=index,
            )
        )
        self.events.emit(
            ToolCallPostEvent(
                run_id=run_id,
                call_id=call_id,
                step=step,
                tool_name=stored.tool_name,
                tool_input=defensive_copy(stored.tool_input),
                succeeded=False,
                observation=observation,
                call_index=index,
                error=refusal,
                output=None,
            )
        )

    async def _screen_user_turn(self, text: str) -> None:
        """Refuse the user turn when the passed input screen rejects it.

        The screen's reason goes to the log; the error names the refusal and
        holds neither the reason nor the text, since a delegating run's model
        may read it as a failed delegation.

        Raises:
            InvalidAgentInputError: When the screen rejects the turn.
        """
        verdict = await self.tool_executor.screen_text(text)
        if verdict is None or verdict.approved:
            return
        logger.warning(
            "The input screen refused the request, so no run starts: %s",
            exact_str(verdict.feedback),
        )
        raise InvalidAgentInputError(
            "The request holds text the security screen does not allow, so no run starts."
        )

    async def _screened(
        self, outcome: ToolCallScreeningOutcome, step: int
    ) -> ToolCallScreeningOutcome:
        """The outcome as the hook, the verifier and the model read it: withheld on a screen hit.

        A call that never reached its tool is not screened. On a hit the
        screen's reason goes to the log and to ObservationWithheldEvent, never
        to the model.
        """
        if not outcome.dispatched:
            return outcome
        verdict = await self.tool_executor.screen_text(outcome.observation)
        if verdict is None or verdict.approved:
            return outcome
        reason = exact_str(verdict.feedback)
        logger.warning(
            "The input screen refused the result of tool '%s' at step %d, so "
            "the model reads that the result is withheld: %s",
            outcome.tool_name,
            step,
            reason,
        )
        self.events.emit(
            ObservationWithheldEvent(
                step=step,
                tool_name=outcome.tool_name,
                call_id=outcome.call_id,
                reason=reason,
            )
        )
        return self._withheld(outcome)

    @staticmethod
    def _withheld(outcome: ToolCallScreeningOutcome) -> ToolCallScreeningOutcome:
        """The outcome the model reads in place of one whose text is withheld.

        The observation is withheld_tool_observation's text, saying the call
        ran and its result is withheld, since the tool was reached and any
        effect it had stands; it is not a refusal. It has no output and no
        media, and succeeded is False; dispatched and taint stay what the
        call's were, so its record keeps the result's taint.
        """
        return outcome._replace(
            observation=withheld_tool_observation(outcome.tool_name),
            succeeded=False,
            output=None,
            media=(),
        )

    @staticmethod
    def _security_refusal(results: Sequence[ToolCallResult]) -> Optional[FairlibError]:
        """The first security refusal a settled batch carries, None with none.

        A call refused for security (ToolCallResult.security_refusal: a
        CapabilityAttenuationError, the ConfigurationError of a refused bag
        answer or of a tool whose declarations can never work on the
        workspace, or an authorizer's run-ending refusal, a worker's
        included) settles in the batch like any failure; the run ends with
        the refusal, typed, before any observation of it, hook, verifier or
        log append sees it, so the model never reads it.
        """
        return next(
            (r.security_refusal for r in results if r.security_refusal is not None),
            None,
        )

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
        threshold: Optional[float],
    ) -> None:
        """Emit a ResponseRepeatEvent on the agent's bus when consecutive
        validator-retry responses cross the similarity threshold, None
        crossing nothing.

        Detection-only: the event fires; the framework does not abort. The
        bus handles subscriber-exception isolation on its own.
        """
        similarity = difflib.SequenceMatcher(None, previous, current).ratio()
        if threshold is None or similarity < threshold:
            return

        event = ResponseRepeatEvent(
            previous=previous,
            current=current,
            similarity=similarity,
            threshold=threshold,
            attempt=attempt,
        )
        self.events.emit(event)
