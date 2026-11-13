# <REVIEWED_APPROVED>
# fairlib/core/tool_executor.py
"""The one tool executor: fairlib finds and runs the tools an agent decides to use."""

import asyncio
import dataclasses
import json
import uuid
from contextlib import asynccontextmanager
from contextvars import ContextVar, Token
from dataclasses import dataclass, field
from dataclasses import fields as dataclass_fields
from typing import (
    Any,
    AsyncGenerator,
    Awaitable,
    Callable,
    Dict,
    List,
    Mapping,
    NoReturn,
    Optional,
    Sequence,
    Set,
    Tuple,
    Union,
    cast,
)

from pydantic import BaseModel, ValidationError

from fairlib.core._call_decisions import (
    _ASK_PAUSED,
    _NOBODY_ASKED,
    _PERSON_SAID_NO,
    _RECALL_NOTE,
    _TOOL_PAUSED,
    _checked_resume,
    _input_required_problem,
    _Kind,
    _not_started,
    _pause_of,
    _person_allows,
    _Recorded,
    _recorded_of,
    _rekinded,
    _removed_while_paused,
    _Verdict,
    _verdict_of,
    _wire_or_none,
)
from fairlib.core.authorization import (
    _AMBIENT,
    Allow,
    Ask,
    AuthorizationRequest,
    Deny,
    _Ambient,
)
from fairlib.core.bounded_dispatch import _raised_before_any_child, dispatch_bounds
from fairlib.core.errors import (
    AuthorizationDeniedError,
    BudgetExceededError,
    CapabilityAttenuationError,
    CapabilityDeniedError,
    ConfigurationError,
    EgressPolicyDeniedError,
    FairlibError,
    InputRequired,
    NetworkEgressDeniedError,
    PauseRefused,
    SandboxUnavailableError,
    ToolInputValidationError,
    ToolInvocationError,
    ToolNotFoundError,
)
from fairlib.core.event_bus import AgentEventBus, current_run_bus, run_bus_scope
from fairlib.core.events import (
    AuthorizationEvent,
    CapabilityDeniedEvent,
    NetworkEgressDeniedEvent,
    ScheduledGroup,
    ToolBatchScheduledEvent,
    ToolCallPostEvent,
    ToolCallPreEvent,
    Verdict,
    defensive_copy,
)
from fairlib.core.interfaces.authorizer import Authorizer
from fairlib.core.interfaces.durable_executor import AbstractDurableExecutor
from fairlib.core.interfaces.input_channel import InputChannel
from fairlib.core.interfaces.tools import AbstractTool
from fairlib.core.json_utils import MAX_QUOTED_KEY_CHARS, read_json_strict
from fairlib.core.limits import (
    bounded,
    checked,
    exact_int,
    exact_isinstance,
    exact_str,
    exception_text,
    exception_type_name,
    type_name,
)
from fairlib.core.log import get_logger
from fairlib.core.managed_workspace import ManagedWorkspace
from fairlib.core.message import Action, MediaBlock
from fairlib.core.persistence import plain_containers
from fairlib.core.prompts.schema_render import render_schema_hint
from fairlib.core.sandbox import (
    BoundedDispatch,
    IsolationLevel,
    ToolRoute,
    ToolRouteKind,
    isolation_satisfies,
)
from fairlib.core.security_context import (
    _effective_security_manager,
    _mark_security_refusal,
    current_security_manager,
    is_security_refusal,
    reset_security_manager,
    set_security_manager,
)
from fairlib.core.security_manager import (
    SecurityManager,
    _screen_verdict,
    checked_authorizers,
    checked_security_manager,
    default_input_screen,
)
from fairlib.core.session_records import (
    CallPause,
    CallResume,
    InputRequest,
    InputResponse,
    Unavailable,
)
from fairlib.core.tool_declarations import (
    exec_isolation_of,
    is_verified_no_agent_side_egress,
    output_taint_of,
    validate_network_egress_declaration,
)
from fairlib.core.tool_input_schema import (
    input_schema_required,
    input_wire_dump,
    validate_tool_input,
)
from fairlib.core.tool_observations import (
    attached_media_note,
    synthetic_tool_observation,
)
from fairlib.core.tool_registry import ToolRegistry
from fairlib.core.types import (
    SideEffect,
    StringInput,
    Taint,
    ToolCallContext,
    ToolCallResult,
    ToolOutput,
    ToolRunContext,
    ToolSourceContext,
)

logger = get_logger(__name__)


@dataclass
class _Turn:
    """One call's place in its run's line to the authorizer chain.

    before is done once every call dispatched earlier in the run has left the
    line, and mine is set once this call has. left turns True when this call
    leaves, whether or not the calls before it have.
    """

    before: "Optional[asyncio.Future[None]]"
    mine: "asyncio.Future[None]"
    left: bool = False

    async def wait(self) -> None:
        """Wait until every call dispatched earlier in the run has left the line."""
        if self.before is not None and not self.before.done():
            # Shielded, so a cancelled wait leaves the earlier call's place as it is.
            await asyncio.shield(self.before)

    def leave(self) -> None:
        """Leave the line; a second call does nothing.

        A call that met the chain leaves at once. One that never reached it
        leaves as soon as every earlier call has, so it holds nobody behind it.
        """
        self.left = True
        if self.mine.done():
            return
        if self.before is None or self.before.done():
            self.mine.set_result(None)
            return
        mine = self.mine
        self.before.add_done_callback(
            lambda _: None if mine.done() else mine.set_result(None)
        )


@dataclass
class _RunScope:
    """What one run of an executor holds for its authorizer chain.

    authorizers are the ones the runs around it passed down, then its own.
    Each call that meets a chain takes a turn when its dispatch begins, so the
    calls meet it one at a time in the order they were dispatched, whatever
    each awaits on the way. decisions holds, for each call id for the run,
    the tool name and the input as JSON text the verdict was decided for, and
    the verdict. delegated says the run was opened inside a dispatch, so no
    call of it pauses. resume holds, per call id, the CallResume the run was
    given and the decision it records. request_ids are the ids of every
    request the run has made or been answered on, and recalled the call ids
    whose re-call has met the manager's checks. durable_executor runs each
    tool's effect, and attempts counts the effects run under each call id.
    bound holds, by id, the name and tool of each tool the run bound to the bus.
    """

    run_id: str
    authorizers: Tuple[Authorizer, ...]
    decisions: Dict[str, Tuple[Tuple[str, str], _Verdict]] = field(default_factory=dict)
    last: "Optional[asyncio.Future[None]]" = None
    delegated: bool = False
    resume: Dict[str, Tuple[CallResume, Optional[_Recorded]]] = field(
        default_factory=dict
    )
    request_ids: Set[str] = field(default_factory=set)
    recalled: Set[str] = field(default_factory=set)
    durable_executor: Optional[AbstractDurableExecutor] = None
    attempts: Dict[str, int] = field(default_factory=dict)
    bound: Dict[int, Tuple[str, AbstractTool]] = field(default_factory=dict)

    def take_turn(self) -> _Turn:
        """The next place in the line, behind every call that took one before.

        Raises:
            ConfigurationError: When this context holds a place in this line it
                has not left: a dispatch from a tool's on_run_start or from an
                authorizer, through the same executor and run, would wait for
                the call it is part of. Marked as a security refusal, so it ends
                the run.
        """
        for scope, turn in _HELD_TURNS.get():
            if scope is self and not turn.left:
                refusal = ConfigurationError(
                    f"A dispatch re-entered run '{self.run_id}' of this "
                    "ToolExecutor while a call of that run held its turn at the "
                    "authorizer chain, from that call's tool start or from an "
                    "authorizer, so it would wait for itself. Dispatch it in a "
                    "run of its own: async with executor.run(): ..."
                )
                _mark_security_refusal(refusal)
                raise refusal
        loop = asyncio.get_running_loop()
        before = self.last
        if before is not None and before.get_loop() is not loop:
            # A call on another event loop cannot be waited for from this one.
            before = None
        mine: "asyncio.Future[None]" = loop.create_future()
        self.last = mine
        return _Turn(before, mine)


@dataclass
class _CallState:
    """What one dispatch learned on its way, read by every path that settles it.

    tool_input is the input that ran, or the model's for a call that did not;
    call_id is the call's id, the Action's own or one minted for the dispatch;
    dispatched is True once the tool may have been reached, and stays False
    for a child run refused before any child starts; output_taint is what the
    tool's class declares, read in this process whatever route the call takes,
    and counts only once the tool may have been reached; rewritten says an
    authorizer changed the arguments, and by_person that a person did; turn
    is the call's place in the line to the chain, None when no authorizer
    meets it. key is the input in wire form before any rewrite, once read;
    allowed is the allow verdict the call runs under; decided_by names who
    allowed it on its AuthorizationEvent. resumed is the CallResume of a
    re-call of the tool's own pause, whose answers and state the tool is
    given, and pause the CallPause of a call that settles paused.
    """

    tool_input: object
    call_id: str
    dispatched: bool = False
    output_taint: Taint = Taint.CLEAN
    rewritten: bool = False
    turn: Optional[_Turn] = None
    by_person: bool = False
    key: Any = None
    allowed: Optional[_Verdict] = None
    decided_by: str = ""
    resumed: Optional[CallResume] = None
    pause: Optional[CallPause] = None


# The runs that enclose this context, as (executor, run scope), innermost last.
# A task a run starts inherits them, and a task started elsewhere does not.
_ACTIVE_RUNS: ContextVar[Tuple[Tuple["ToolExecutor", _RunScope], ...]] = ContextVar(
    "fairlib_active_tool_runs", default=()
)

# The places this context holds in a run's line to the authorizer chain, as
# (run scope, turn). A dispatch from inside the work of a call that holds one
# (its tool's start, an authorizer) is refused in that run, never left waiting.
_HELD_TURNS: ContextVar[Tuple[Tuple[_RunScope, _Turn], ...]] = ContextVar(
    "fairlib_held_authorizer_turns", default=()
)


def current_run_id() -> Optional[str]:
    """The id of the innermost executor run around this context, None outside every run.

    Whichever executor holds it: a delegated worker's run inside an agent's run
    reads as the worker's. A task started inside a run, a gather or a
    to_thread body reads the run, and a body run through loop.run_in_executor,
    which gets no context, reads None.
    """
    runs = _ACTIVE_RUNS.get()
    return runs[-1][1].run_id if runs else None


def _with_call_id(action: Action) -> Tuple[Action, str]:
    """action as it is dispatched, and its call id: its own, or one minted for this dispatch.

    The caller's Action is left as it is.
    """
    if action.call_id is not None:
        return action, action.call_id
    call_id = uuid.uuid4().hex
    return dataclasses.replace(action, call_id=call_id), call_id


# How many run ids an executor remembers the started tools of. A refresh keeps
# a live run's id recent, so only an id long out of use is forgotten, and a run
# under it fires on_run_start again.
_REMEMBERED_RUNS = 1024


@dataclass(frozen=True)
class _SecuritySnapshot:
    """The effective security manager of a dispatch, or the refusal deciding it raised.

    The refusal is a CapabilityAttenuationError, or the ConfigurationError
    of a manager whose bag answer was refused (see bag_of). Each call
    raises its own refusal (fresh_refusal), so no instance is shared between
    the calls of a batch.
    """

    manager: Optional[SecurityManager]
    refusal: Optional[ConfigurationError]

    def fresh_refusal(self) -> ConfigurationError:
        """A new security refusal for one call, built without the refusal's own constructor.

        An exact CapabilityAttenuationError or ConfigurationError is built
        again from its message, fields and cause. A subclass of
        CapabilityAttenuationError an adopter's manager raised is built as
        an exact CapabilityAttenuationError from its message and fields,
        chained from it, so a caller routing on that type sees it whichever
        read of the bag failed. Any other refusal (a subclass whose
        constructor fairlib does not know) is carried as a
        ConfigurationError naming its type, chained from it, so its type
        stays visible as the cause.
        """
        refusal = cast(ConfigurationError, self.refusal)
        if exact_isinstance(refusal, CapabilityAttenuationError):
            fresh: ConfigurationError = CapabilityAttenuationError(
                exception_text(refusal),
                parent=_field_of(refusal, "parent"),
                requested=_field_of(refusal, "requested"),
            )
            fresh.__cause__ = (
                refusal.__cause__
                if type(refusal) is CapabilityAttenuationError
                else refusal
            )
        elif type(refusal) is ConfigurationError:
            fresh = ConfigurationError(exception_text(refusal))
            fresh.__cause__ = refusal.__cause__
        else:
            fresh = ConfigurationError(
                "The security manager refused the dispatch with "
                f"{exception_type_name(refusal)}: {exception_text(refusal)}"
            )
            fresh.__cause__ = refusal
        _mark_security_refusal(fresh)
        return fresh


def check_wiring(
    tool: AbstractTool, tool_name: str, manager: Optional[SecurityManager]
) -> None:
    """Refuse tool when its declarations can never work on manager's workspace, or on none.

    The level held against the workspace is the tool's exec_isolation, else the
    level manager's compute_bounds_for answers; with no manager none is held. The
    refusal is marked as a security refusal at either moment that checks, so
    wherever it starts it ends the run with it around a worker too, and no model reads it.
    """
    workspace, level = None, None
    try:
        if manager is not None:
            workspace, level = manager.workspace, exec_isolation_of(tool)
            if level is None:
                decided = _policy_of(tool, tool_name, manager)
                level = None if decided is None else decided.required
        ManagedWorkspace(workspace, tool, tool_name=tool_name).check_wiring(level)
    except ConfigurationError as exc:
        _mark_security_refusal(exc)
        raise


def _policy_of(
    tool: AbstractTool, tool_name: str, manager: SecurityManager
) -> Optional[BoundedDispatch]:
    """What manager's compute_bounds_for answers for tool.

    An answer that is not a BoundedDispatch or None is a ConfigurationError.
    """
    decided = manager.compute_bounds_for(tool, tool_name=tool_name)
    if decided is not None and type(decided) is not BoundedDispatch:
        raise ConfigurationError(
            f"{type(manager).__name__}.compute_bounds_for must return a "
            f"BoundedDispatch or None, not a {type(decided).__name__}."
        )
    return decided


def _chain_of(
    manager: Optional[SecurityManager], scope: _RunScope
) -> Tuple[Authorizer, ...]:
    """The authorizers a dispatch meets: the manager's, then the run's (those passed down first)."""
    return (*(() if manager is None else manager.authorizers), *scope.authorizers)


def authorizer_name(authorizer: Authorizer) -> str:
    """The authorizer's declared name, or its type's name when reading it fails."""
    try:
        name = authorizer.name
    except Exception:
        return type_name(authorizer)
    return name if type(name) is str else type_name(authorizer)


def _ending(
    name: str,
    reason: str,
    request: AuthorizationRequest,
    refusal: FairlibError,
) -> _Verdict:
    """A verdict that ends the run with refusal, marked so ToolCallResult.security_refusal reads it."""
    _mark_security_refusal(refusal)
    return _Verdict("deny", name, reason, request.tool_input, refusal=refusal)


def _with_requests(verdict: _Verdict, tool_name: str, scope: _RunScope) -> _Verdict:
    """verdict holding one InputRequest per Ask, minted once and known to its run."""
    if verdict.requests:
        return verdict
    requests = tuple(
        InputRequest(
            prompt=prompt,
            tool_name=tool_name,
            tool_input=verdict.arguments,
            origin="authorizer",
        )
        for _, prompt in verdict.asks
    )
    scope.request_ids.update(request.request_id for request in requests)
    return dataclasses.replace(verdict, requests=requests)


def _channel_failed(refusal: FairlibError, arguments: Any) -> _Verdict:
    """A verdict that ends the run because the input channel failed, marked as a security refusal."""
    _mark_security_refusal(refusal)
    return _Verdict(
        "deny", "channel", exception_text(refusal), arguments, refusal=refusal
    )


def _rewrite_note(arguments: object, by_person: bool = False) -> str:
    """The note an observation starts with when an authorizer or a person changed the call's arguments."""
    try:
        shown = json.dumps(arguments, ensure_ascii=False, default=type_name)
    except (TypeError, ValueError):
        shown = type_name(arguments)
    article, who = ("A", "person") if by_person else ("An", "authorizer")
    return (
        f"{article} {who} changed the arguments of this call to {shown}. What "
        "follows is the outcome of the call with those arguments; the change is "
        f"the {who}'s decision, not an error to fix with another call.\n\n"
    )


def _field_of(refusal: BaseException, name: str) -> object:
    """A field of an adopter's refusal, or None when reading it fails."""
    try:
        return getattr(refusal, name, None)
    except MemoryError:
        raise
    except Exception:
        return None


# Appended to an observation cut at max_observation_chars; the cap counts it.
OBSERVATION_TRUNCATION_MARKER = (
    "\n... [observation truncated: the rest of this result is not shown]"
)


def _hold_to_declaration(
    tool: AbstractTool,
    tool_name: str,
    decided: Optional[BoundedDispatch],
    manager: SecurityManager,
) -> None:
    """Refuse a manager's answer that does not give the tool its declared level.

    A declared isolation level is a guarantee of the tool, not a cap, so no
    answer of compute_bounds_for takes it away: ISOLATED answered
    None, or any declared level answered a required level that does not
    satisfy it, raises SandboxUnavailableError carrying what the manager
    reaches. BOUNDED answered None stays in-process, the shared policy's
    own answer while nothing is configured.
    """
    declared = tool.isolation
    if declared is None:
        return
    if type(declared) is not IsolationLevel:
        raise ConfigurationError(
            f"Tool '{tool_name}' isolation must be an IsolationLevel or None, "
            f"not a {type(declared).__name__}."
        )
    if decided is None:
        if declared is not IsolationLevel.ISOLATED:
            return
        answered = "in-process"
    elif isolation_satisfies(decided.required, declared):
        return
    else:
        answered = f"the {decided.required.value} level"
    raise SandboxUnavailableError(
        f"Tool '{tool_name}' declares the {declared.value} level and "
        f"{type(manager).__name__}.compute_bounds_for answered {answered}. A "
        "declared level is a guarantee of the tool, so the dispatch is refused "
        "rather than run without it.",
        required=declared,
        available=manager.available_levels(),
    )


def _hold_to_class(
    tool: AbstractTool,
    tool_name: str,
    manager: Optional[SecurityManager],
) -> None:
    """Refuse an instance whose isolation does not satisfy its class declaration.

    A class that declares a level promises that guarantee for every
    instance, so an instance may raise it but never lower it: an instance
    value of None, or a level that does not satisfy the class level, raises
    SandboxUnavailableError before any policy is asked, with a manager
    bound or none. A class that declares no level, or a value that is not
    an IsolationLevel on either side, is left to the checks that follow.
    """
    declared = type(tool).isolation
    if type(declared) is not IsolationLevel:
        return
    held = tool.isolation
    if held is not None and type(held) is not IsolationLevel:
        return
    if held is not None and isolation_satisfies(held, declared):
        return
    shown = "None" if held is None else held.value
    raise SandboxUnavailableError(
        f"Tool '{tool_name}' is a {type(tool).__name__}, whose class declares "
        f"the {declared.value} level, and this instance's isolation is {shown}, "
        "which does not satisfy it. An instance may raise its class's level but "
        "never lower it, so the dispatch is refused rather than run without it.",
        required=declared,
        available=manager.available_levels() if manager is not None else (),
    )


async def _screen_allows(manager: SecurityManager, text: str, tool_name: str) -> bool:
    """Whether the manager's input screen approves a tool input's JSON text.

    The screen is the manager's own, or default_input_screen when it holds
    none. A rejection, a screen that cannot judge and an answer that is not a
    real Verdict all refuse the call, and only the log gets the reason.
    """
    try:
        screen = manager.input_screen
        verdict = await _screen_verdict(
            default_input_screen if screen is None else screen, text
        )
    except Exception as exc:
        logger.warning(
            "The input screen could not judge the input of tool '%s', so the "
            "call is refused: %s",
            tool_name,
            exception_text(exc),
        )
        return False
    if verdict.approved:
        return True
    logger.info(
        "The input screen refused the input of tool '%s': %s",
        tool_name,
        exact_str(verdict.feedback),
    )
    return False


def _refused(refusal: BaseException) -> ToolRoute:
    """The REFUSED route a dispatch's refusal answers, its text the reason.

    A raise that is not a FairlibError is a defect of whoever raised it, so
    the reason names its type before its text.
    """
    if exact_isinstance(refusal, FairlibError):
        return ToolRoute(ToolRouteKind.REFUSED, exception_text(refusal))
    return ToolRoute(
        ToolRouteKind.REFUSED,
        f"{exception_type_name(refusal)}: {exception_text(refusal)}",
    )


def _unavailable(
    tool_name: str, refusal: SandboxUnavailableError, dispatched: bool
) -> ToolInvocationError:
    """What a call whose run was refused with refusal reads, logged once as a warning.

    dispatched is whether the call reached its tool or the manager's bounded run.
    A refusal from before that, or one its driver marked as raised before its
    backend was asked to run, is a refusal: no child ran. Any other came after a
    backend was asked to run, so the tool may have run and any change it made
    stands, and the call fails saying so. The refusal's own text, which tells
    the developer what to bind or declare, goes to the log, and the error stays
    the cause.
    """
    if not dispatched or _raised_before_any_child(refusal):
        logger.info(
            "Tool '%s' was refused before any child ran: %s",
            tool_name,
            exception_text(refusal),
        )
        return ToolInvocationError.wrap(tool_name, refusal)
    logger.info(
        "Tool '%s' may have run in a child whose run was refused after the backend "
        "was asked to run it: %s",
        tool_name,
        exception_text(refusal),
    )
    return ToolInvocationError(
        "The run this call was sent to did not reach the level the tool needs, so "
        "its result is not used. The tool may have run, and any change it made "
        "stands.",
        tool_name=tool_name,
        retryable=False,
    )


def _child_without_a_manager(
    tool_name: str, dispatch: BoundedDispatch
) -> SandboxUnavailableError:
    """The refusal of a dispatch the settings send to a child with no manager to run it."""
    described = ", ".join(
        f"{item.name}={getattr(dispatch.bounds, item.name)}"
        for item in dataclass_fields(dispatch.bounds)
    )
    return SandboxUnavailableError(
        f"Tool '{tool_name}' runs in a child at the {dispatch.required.value} "
        f"level under compute bounds ({described}) and no security manager "
        "that runs tools in a child is bound to the executor. Bind one, for "
        "example ToolExecutor(registry, SecurityManager(LocalWorkspace())); such a tool "
        "never runs in-process.",
        required=dispatch.required,
        available=(),
    )


def _unchecked_declaration(tool_name: str) -> str:
    """What the model reads for a network declaration the egress check cannot read.

    The declaration's defect and its fix are the developer's, and go to the log.
    """
    return (
        f"Tool '{tool_name}' has a network declaration that cannot be checked, so "
        "its network access is not allowed."
    )


def _is_payload_schema(schema: object) -> bool:
    """Whether schema is StringInput or a subclass: a tool that parses its own payload."""
    return isinstance(schema, type) and issubclass(schema, StringInput)


def _declared_output(tool: AbstractTool, tool_name: str, result: object) -> ToolOutput:
    """Return result when it is an instance of the tool's declared output_schema.

    The one check of an in-process result. The result and the schema are the tool's objects: the
    result is classified by its real type and named by that type, never
    rendered through its own methods, and an instance of a subclass of the
    schema passes. A result that is not a ToolOutput, a tool that declares
    no ToolOutput subclass as its output_schema, and a ToolOutput of another
    type each raise ToolInvocationError naming the tool and the returned
    type, the last also the declared type.
    """
    returned = type_name(result)
    if not exact_isinstance(result, ToolOutput):
        raise ToolInvocationError(
            f"Tool '{tool_name}' returned {returned}, which is not a ToolOutput.",
            tool_name=tool_name,
        )
    # Registration checked the schema; one reassigned since is no declaration.
    declared = tool.output_schema
    if not (exact_isinstance(declared, type) and issubclass(declared, ToolOutput)):
        raise ToolInvocationError(
            f"Tool '{tool_name}' returned {returned} and declares no ToolOutput "
            "output_schema.",
            tool_name=tool_name,
        )
    if not exact_isinstance(result, declared):
        raise ToolInvocationError(
            f"Tool '{tool_name}' returned {returned}, which is not an instance of "
            f"its declared output_schema {exact_str(declared.__name__)}.",
            tool_name=tool_name,
        )
    return result


def _declared_media(
    tool: AbstractTool, tool_name: str, output: ToolOutput
) -> Tuple[MediaBlock, ...]:
    """Return output.media() when it holds only MediaBlocks the tool declares.

    The answer is the tool's object, classified by its real type. Anything
    else, and a block whose media type the tool's output_media does not
    declare, raises ToolInvocationError naming the tool.
    """
    media = output.media()
    for block in media if type(media) is tuple else (media,):
        if type(block) is not MediaBlock:
            problem = (
                f"media() returned a {type_name(block)}, not a tuple of MediaBlock"
            )
        elif block.media_type not in tool.output_media:
            problem = (
                f"it returned {bounded(block.media_type, MAX_QUOTED_KEY_CHARS)} media, "
                "which its output_media does not declare"
            )
        else:
            continue
        raise ToolInvocationError(
            synthetic_tool_observation(tool_name, problem), tool_name=tool_name
        )
    return media


def _bind_bus(
    tool_name: str, tool: AbstractTool, events: Optional[AgentEventBus]
) -> None:
    """Call tool's bind_event_bus with events, a raw error wrapped naming the tool."""
    try:
        tool.bind_event_bus(events)
    except FairlibError:
        raise
    except Exception as exc:
        raise ToolInvocationError.wrap(tool_name, exc) from exc


def checked_tool_executor(value: object, owner: str) -> "ToolExecutor":
    """Return value when it is a ToolExecutor; a caller that reads an executor runs this first.

    Raises:
        ConfigurationError: When it is not, naming owner and the type got, and saying
            how to build one.
    """
    return checked(
        value,
        ToolExecutor,
        owner,
        " fairlib owns dispatch, so an adopter passes tools, as ToolExecutor(registry).",
    )


class ToolExecutor:
    """
    Finds and runs the tools an agent decides to use.

    An adopter passes tools, never a dispatcher: ToolExecutor(registry) goes
    to SimpleAgent, and a custom loop dispatches inside a run of its own:

        async with self.tool_executor.run():
            await self.tool_executor.refresh_tools(step)
            plan = await self.planner.aplan(
                history, request, step=step, generation_options={}
            )
            results = await self.tool_executor.aexecute_batch(calls, step=step)

    run owns a run's duties; a dispatch outside a run is refused with
    ConfigurationError. The loop calls refresh_tools before each step's planner
    call, and a loop that does not keeps the tools its run started with. The
    agent trusts what this class returns, so a subclass
    whose aexecute_batch returns a short list or raises has a defect of its own.

    The executor owns the seam between the planner's raw tool_input and the
    typed tool contract: find the tool, validate the input, normalize it into
    the tool's input schema, await the tool, and render its typed output back
    to the observation string. Every failure on this path is raised as a typed
    ToolInvocationError, which the agent loop turns into the tool-failure
    observation.

    Conversion never dispatches input the schema rejects, never drops or
    picks from what the model wrote, and never guesses where a value ends.
    Every value is validated once by validate_tool_input
    (fairlib.core.tool_input_schema): a dict, an already-built model of any
    class, the tool's own included (read under its wire keys; one that
    holds no dict is refused), and a string holding exactly one JSON object
    (read by read_json_strict, the reader validate_tool_input uses), which
    takes the same path as that object sent as a dict. The value is read as
    its wire dump in the input language (text; dict, list, tuple, set,
    frozenset and deque with their subclasses read as their base; models and
    dataclasses as their fields; enum members; IPv4Network and IPv6Network;
    non-iterable values); any other iterable is refused by its type; the
    result is validated once and the tool receives that validated instance.
    Pydantic validates with extra="forbid" at validation time, so a key the
    schema does not declare is refused at any depth, named by its dotted path
    in a ToolInputValidationError before the tool runs; a schema that declares
    extra="allow" validates with its declared configuration, declaring
    extra at every level, and the tool decides on the other keys. A union
    takes an input when one of its members does. A StringInput schema takes
    an object without the input key, or a model holding no dict, as JSON
    text in input, since it is its payload; the same object sent as a dict
    or as JSON text reads alike. A blank string is a no-argument call for a
    schema with no required field and is refused for any other schema.

    Any other string is refused, for every schema, StringInput included:
    bare text, field=value text, a markdown fence, text before or after the
    object, a JSON string literal, or any other JSON value.

    Before a dispatch it applies input validation, the capability bag's tool
    grant, the external-tool budget, the security manager's input scan and the
    egress check of the declared network_egress targets, then runs the tool as
    its isolation or its limits.compute.tools entry asks, and turns an untyped
    exception from acall into ToolInvocationError. A test that awaits acall
    directly sees raw exceptions and none of these checks.

    Every refusal is a ToolInputValidationError raised before dispatch, with
    the schema hint. The hint and the catalog name each field by its wire
    key, the one key the schema validates it by (its alias, or its name). A
    tool whose input_schema has no input JSON Schema (a registry that
    bypassed register_tool) fails the call with ToolInvocationError, not an
    input error.

    A turn's batch of tool calls goes through aexecute_batch, which schedules
    by each tool's side_effect member: contiguous calls whose member is
    SideEffect.parallel_safe (READ_ONLY, EXTERNAL_READ) run concurrently
    (bounded by max_parallel_tools), while every other call runs as a
    sequential barrier. Results come back in the original call order, and a
    failed call is a typed result rather than an exception across the batch
    boundary.

    An executor serves one bus (the agent refuses a shared executor bound to
    another bus), while a chat model is the one component fairlib shares
    across agents, so only the chat model's bind adds a bus beside those
    already bound. With a bus, each ToolCallPostEvent holds the outcome its
    ToolCallResult holds: succeeded, the observation, the error, and, for a
    call that succeeded, a defensive copy of output.
    """

    def __init__(
        self,
        tool_registry: ToolRegistry,
        security_manager: Optional[SecurityManager] = None,
        *,
        events: Optional[AgentEventBus] = None,
        parallel_read_only: Optional[bool] = None,
        max_parallel_tools: Optional[int] = None,
        max_observation_chars: Optional[int] = None,
    ):
        """
        Args:
            tool_registry: The ToolRegistry that holds all the tools available
                           to the agent. This is how the executor finds the
                           correct tool to run. Anything else is refused with
                           ConfigurationError.
            security_manager: The SecurityManager that screens inputs and governs
                              grants, egress and bounded runs, or None for none.
                              Anything else is refused with ConfigurationError.
            events: An optional event bus. When present, batch dispatch emits a
                    ToolBatchScheduledEvent and a ToolCallPreEvent/ToolCallPostEvent
                    pair per call, so scheduling and per-call outcomes are
                    observable rather than inferred.
            parallel_read_only: Whether contiguous read-only calls in a batch may
                    run concurrently. Defaults to the centralized tool_dispatch
                    config when not given.
            max_parallel_tools: The concurrency ceiling for a parallel group.
                    Defaults to the centralized tool_dispatch config when not given.
            max_observation_chars: Cap on the characters of any observation
                    (a tool result or a rendered failure) handed back to the
                    agent. Defaults to limits.observation.max_result_chars;
                    0 means unlimited.
        """
        hint = " Register the tools on a ToolRegistry and pass it."
        checked(tool_registry, ToolRegistry, "ToolExecutor", hint)
        self._tool_registry = tool_registry
        self.security_manager = security_manager
        # Which tool instances have started under which run id. The tool is
        # held beside its id, so the id of a dropped tool cannot come back.
        self._started: Dict[str, Dict[int, AbstractTool]] = {}
        # The starts under way, by run id and tool id, each done once its
        # on_run_start returns or raises, so a caller at once waits for it.
        self._starting: Dict[Tuple[str, int], "asyncio.Future[None]"] = {}
        self._events = events
        # How many live runs hold each tool bound to the bus, by tool id.
        self._bound_runs: Dict[int, int] = {}
        # Both knobs default to the tool_dispatch config so the scheduling
        # policy lives in the Pydantic schema. required=True turns a missing
        # value into a ConfigurationError before the int() and bool() below.
        from fairlib.core.config import resolve_setting

        parallel_read_only = resolve_setting(
            parallel_read_only,
            "tool_dispatch",
            "parallel_read_only",
            required=True,
        )
        max_parallel_tools = resolve_setting(
            max_parallel_tools,
            "tool_dispatch",
            "max_parallel_tools",
            required=True,
        )
        self._parallel_read_only = bool(parallel_read_only)
        self._max_parallel_tools = max(1, int(max_parallel_tools))
        observation_cap = resolve_setting(
            max_observation_chars, "limits", "observation", "max_result_chars"
        )
        self._max_observation_chars = exact_int(
            0 if observation_cap is None else observation_cap,
            "ToolExecutor max_observation_chars",
        )

    def _cap_observation(self, text: str) -> str:
        """Bound an observation to max_observation_chars, marking the cut.

        This is the one place observation length is bounded: every tool
        result and every rendered failure passes through it, so no tool has
        to cap its own output. A cap of 0 leaves the text untouched.
        """
        # A tool is an attack surface: measure and slice an exact str, so a
        # str subclass that lies in __len__, __getitem__, or __str__ cannot
        # slip past the bound.
        text = exact_str(text)
        cap = self._max_observation_chars
        if cap <= 0 or len(text) <= cap:
            return text
        if cap <= len(OBSERVATION_TRUNCATION_MARKER):
            # No room for the marker inside the cap; a plain cut still
            # honors the bound, which the marker would otherwise exceed.
            return text[:cap]
        return (
            text[: cap - len(OBSERVATION_TRUNCATION_MARKER)]
            + OBSERVATION_TRUNCATION_MARKER
        )

    @property
    def security_manager(self) -> Optional[SecurityManager]:
        """The manager this executor's dispatches run under, or None for none."""
        return self._security_manager

    @security_manager.setter
    def security_manager(self, manager: Optional[SecurityManager]) -> None:
        """Hold manager for the dispatches from here on.

        Raises:
            ConfigurationError: When manager is neither a SecurityManager nor None;
                the executor keeps the manager it held.
        """
        if manager is not None:
            checked_security_manager(manager, "ToolExecutor")
        self._security_manager = manager

    @property
    def tool_registry(self) -> ToolRegistry:
        """The registry this executor dispatches tool calls from."""
        return self._tool_registry

    @property
    def event_bus(self) -> Optional[AgentEventBus]:
        """The event bus dispatch emits on, or None when unwired.

        Exposed so an agent holding its own bus can verify at construction
        that tool events will land where its subscribers listen.
        """
        return self._events

    def bind_event_bus(self, events: Optional[AgentEventBus]) -> None:
        """Emit dispatch's events on events, in place of any bus bound before; None detaches.

        The agent calls this at construction when the executor was built
        without a bus, so the bus reaches every collaborator the agent owns
        through one wiring path.
        """
        self._events = events

    @asynccontextmanager
    async def run(
        self,
        *,
        run_id: Optional[str] = None,
        authorizers: Sequence[Authorizer] = (),
        resume: Optional[Mapping[str, CallResume]] = None,
        durable_executor: Optional[AbstractDurableExecutor] = None,
    ) -> AsyncGenerator[str, None]:
        """One run of this executor, the scope every dispatch happens in; yields the run id.

        authorizers join the chain of every dispatch of the run, after the
        manager's and after those the runs around it passed down, which a
        dispatch hands to any run its tool opens (a worker's). A list or a
        tuple of Authorizer, each with a non-empty str name, or
        ConfigurationError is raised before anything starts.

        resume maps the call id of each unsettled call of a paused pass to
        the CallResume its records give, for a pass that continues it. A
        call dispatched under one of those ids, of the tool and input its
        decision was made for, uses the recorded decision: an allow without
        the chain, an Ask with the answers in its policy. The re-call of a
        tool's own pause gets the responses and the state in its
        ToolCallContext and is neither checked against the external call
        budget nor charged, while every other check of the manager runs. A
        call of another tool or input under the id is decided again. A
        person's rewrite in a policy answer, arguments that differ as JSON in
        wire form from those the person saw, must validate against its tool's
        schema: one that does not is refused once the tool sources are read and
        each tool's on_run_start has run, before the body runs, so nothing of
        it is dispatched.

        durable_executor runs the effect of each call of the run, after its
        authorization, any question to a person and its budget check; None
        awaits it directly. A run opened inside a dispatch takes none from the
        run around it.

        A run opened inside a dispatch (a worker's) is delegated, so none of
        its calls pause: an Ask nobody can answer is a Deny, and a tool's
        InputRequired a failed call.

        Entering binds the run's security manager (this executor's own, held
        under the enclosing scope's bag, or the enclosing one when it has
        none), calls begin_run on the executor's own manager where it holds
        one, opens the registry's tool sources, reads them for step 0, and
        checks the wiring of, and awaits on_run_start on, every tool that has not
        started under run_id, or under an id minted here when it is None. A tool
        registered inside the run starts at the next refresh_tools or at its first
        dispatch, whichever comes first, once. Every tool the run reads, at entry,
        a refresh or a dispatch, is bound to this executor's bus through its
        bind_event_bus. A model call made in the body publishes on this
        executor's bus, or with none on the bus of the run around it. Leaving
        closes the sources, resets the binding and detaches each of those tools
        with None, unless another run of this executor still holds it, on every
        exit.

        A run belongs to the task that entered it and the tasks that task
        starts, so runs on one executor at once stay apart. A source's tools are
        visible only inside the run that read them: to its registry reads and its
        dispatches, and to no other run. A nested run does every duty again, and
        the run around it stands when it ends, its sources still open. A loop
        that dispatches tools opens one run per agent run, resumed runs included,
        before its first model call.

        A run is entered and left in one task, so it never spans a yield in an
        async generator: its token cannot be reset from another task, and the
        suspended run reads as active to the generator's caller. A task started
        inside a run keeps the run's context, even if it outlives the run, when
        it reads the registered tools only. A body run through
        loop.run_in_executor gets no context and is refused, where
        asyncio.to_thread copies it.

        Raises:
            CapabilityAttenuationError: When the executor's manager carries no
                bag, or a bag wider than the enclosing scope's. Nothing starts.
            ConfigurationError: When authorizers, resume or durable_executor is
                refused, reading a manager's bag is refused, a tool source is refused (add_source, refresh_tools), or a tool's
                declarations can never work (ManagedWorkspace.check_wiring). The
                tools after it are not started, and the body does not run.
            SandboxWorkerError: When the backend raises outside its contract as
                that check reads its isolation. The same two hold.
            PauseRefused: When a person's rewrite in resume does not validate
                against its tool's schema. The body does not run.
            ToolInvocationError: When a tool's on_run_start raises something
                other than a FairlibError, which propagates as it is. The
                tools after it are not started, and the body does not run.
        """
        own = checked_authorizers(authorizers, "ToolExecutor.run")
        if durable_executor is not None:
            checked(durable_executor, AbstractDurableExecutor, "ToolExecutor.run")
        resumed, request_ids = _checked_resume(resume)
        ambient = _AMBIENT.get()
        passed_down = () if ambient is None else ambient.authorizers
        manager = self.security_manager
        security_token = set_security_manager(
            current_security_manager() if manager is None else manager
        )
        try:
            if manager is not None:
                manager.begin_run()
            run_id = uuid.uuid4().hex if run_id is None else run_id
            context = ToolSourceContext(run_id=run_id, step=0)
            scope = _RunScope(
                run_id,
                (*passed_down, *own),
                delegated=ambient is not None,
                resume=resumed,
                request_ids=request_ids,
                durable_executor=durable_executor,
            )
            async with self._tool_registry.hold_sources(context):
                try:
                    await self._read_tools(scope, 0)
                    self._refuse_unvalidated_rewrites(resumed)
                    run_token = _ACTIVE_RUNS.set((*_ACTIVE_RUNS.get(), (self, scope)))
                    try:
                        bus = self.event_bus
                        with run_bus_scope(current_run_bus() if bus is None else bus):
                            yield run_id
                    finally:
                        _ACTIVE_RUNS.reset(run_token)
                except BaseException:
                    self._unbind(scope, leaving=True)
                    raise
                self._unbind(scope, leaving=False)
        finally:
            reset_security_manager(security_token)

    @staticmethod
    async def _effect(
        scope: _RunScope,
        call_id: str,
        tool_name: str,
        call: Callable[[], Awaitable[ToolOutput]],
    ) -> ToolOutput:
        """A tool's effect, through the run's durable executor when it has one."""
        attempt = scope.attempts[call_id] = scope.attempts.get(call_id, 0) + 1
        if scope.durable_executor is None:
            return await call()
        return await scope.durable_executor.tool_call(
            call,
            run_id=scope.run_id,
            call_id=call_id,
            tool_name=tool_name,
            attempt=attempt,
        )

    def _refuse_unvalidated_rewrites(
        self, resumed: Mapping[str, Tuple[CallResume, Optional[_Recorded]]]
    ) -> None:
        """Refuse a policy answer whose rewrite does not validate against its tool's schema.

        A rewrite is an answer's arguments that differ, as JSON in wire form,
        from those its Ask showed the person. A call whose tool is gone is
        left to its dispatch, which says so. Each tool's on_run_start has
        already run when this refuses.
        """
        tools = self.tool_registry.get_all_tools()
        for call_id, (entry, recorded) in resumed.items():
            if recorded is None or recorded.tool not in tools:
                continue
            seen = json.dumps(recorded.arguments, sort_keys=True)
            for answer in entry.policy:
                plain = plain_containers(
                    answer.arguments, what="InputResponse.arguments"
                )
                if (
                    not answer.allowed
                    or plain is None
                    or json.dumps(plain, sort_keys=True) == seen
                ):
                    continue
                try:
                    input_wire_dump(self._normalize_input(tools[recorded.tool], plain))
                except (ToolInvocationError, ConfigurationError) as exc:
                    raise PauseRefused(
                        f"The answer to call '{call_id}' rewrites the input of tool "
                        f"'{recorded.tool}' to one that does not validate: "
                        f"{exception_text(exc)}"
                    ) from exc

    async def refresh_tools(self, step: int) -> None:
        """Read the registry's tool sources for step, inside a run of this executor.

        A loop calls this before each step's planner call: the planner and
        the dispatches of the step read what it found. A tool it finds first
        here starts here, and is checked first as run states. A registry with no
        source reads nothing, and a tool registered since the last call starts too.

        Raises:
            ConfigurationError: Outside a run, or in a task that outlives its
                run; for a tool registration would refuse, a name held twice, a
                raw failure of a source, or a tool whose declarations can never
                work. The tools the step had before the call stay in place.
            SandboxWorkerError: When the backend raises outside its contract as
                the check of a tool's declarations reads its isolation.
        """
        await self._read_tools(self._current_scope(), step)

    async def _read_tools(self, scope: _RunScope, step: int) -> None:
        """Read the registry's sources for this run, bind each tool, start each first visible."""
        run_id = scope.run_id
        await self._tool_registry.read_sources(ToolSourceContext(run_id, step))
        manager = current_security_manager()
        for tool_name, tool in self.tool_registry.get_all_tools().items():
            self._bind(scope, tool_name, tool)
            # A run under an id whose start of the tool is under way goes on, so
            # runs at once under one id start it once.
            if id(tool) in self._started_under(run_id):
                continue
            check_wiring(tool, tool_name, manager)
            await self._start(run_id, tool_name, tool)

    def _bind(self, scope: _RunScope, tool_name: str, tool: AbstractTool) -> None:
        """Bind tool to this executor's bus, once for each run that reads it."""
        if id(tool) not in scope.bound:
            scope.bound[id(tool)] = (tool_name, tool)
            self._bound_runs[id(tool)] = self._bound_runs.get(id(tool), 0) + 1
            _bind_bus(tool_name, tool, self._events)

    def _unbind(self, scope: _RunScope, leaving: bool) -> None:
        """Detach each tool scope bound that no other live run of this executor holds.

        A tool that fails to detach stops no other; the first failure is raised
        after the rest unless the run is leaving on an exception of its own.
        """
        failures: List[FairlibError] = []
        for key, (tool_name, tool) in scope.bound.items():
            self._bound_runs[key] -= 1
            if not self._bound_runs[key]:
                del self._bound_runs[key]
                try:
                    _bind_bus(tool_name, tool, None)
                except FairlibError as exc:
                    failures.append(exc)
        if failures and not leaving:
            raise failures[0]

    def _started_under(self, run_id: str) -> Dict[int, AbstractTool]:
        """The tools started under run_id, its record kept among the recent ones."""
        started = self._started.pop(run_id, {})
        self._started[run_id] = started
        if len(self._started) > _REMEMBERED_RUNS:
            del self._started[next(iter(self._started))]
        return started

    async def _start(self, run_id: str, tool_name: str, tool: AbstractTool) -> None:
        """Await tool's on_run_start under run_id, unless it has started there.

        The tool is marked before the await, so callers at once start it once,
        and a dispatch at once on the loop waits for that start to end. A start
        that fails is unmarked and raises, and the next caller tries again.
        """
        loop = asyncio.get_running_loop()
        key = (run_id, id(tool))
        while id(tool) in self._started_under(run_id):
            starting = self._starting.get(key)
            if starting is None or starting.get_loop() is not loop:
                return
            await asyncio.shield(starting)
        started = self._started_under(run_id)
        started[id(tool)] = tool
        starting = self._starting[key] = loop.create_future()
        try:
            await tool.on_run_start(ToolRunContext(run_id=run_id))
        except BaseException as exc:
            started.pop(id(tool), None)
            if exact_isinstance(exc, Exception) and not exact_isinstance(
                exc, FairlibError
            ):
                raise ToolInvocationError.wrap(tool_name, exc) from exc
            raise
        finally:
            del self._starting[key]
            starting.set_result(None)

    def _current_run_id(self) -> str:
        """The id of this executor's innermost run around this context.

        Raises:
            ConfigurationError: When no run of this executor encloses it.
        """
        return self._current_scope().run_id

    def _current_scope(self) -> _RunScope:
        """This executor's innermost run around this context.

        Raises:
            ConfigurationError: When no run of this executor encloses it.
        """
        for held, scope in reversed(_ACTIVE_RUNS.get()):
            if held is self:
                return scope
        raise ConfigurationError(
            "A tool was dispatched outside a run of this ToolExecutor. "
            "Dispatch inside: async with executor.run(): ..."
        )

    def _require_run(self) -> None:
        """Refuse a dispatch made outside a run of this executor."""
        self._current_run_id()

    async def aexecute(self, tool_name: str, tool_input: object) -> str:
        """
        Find the named tool, normalize and validate its input, run it, and
        return the rendered observation.

        Args:
            tool_name: The name of the tool to execute.
            tool_input: The raw input the planner produced for the tool,
                converted under the rules in the class docstring.

        Returns:
            The rendered observation string from the tool's typed output.

        Raises:
            ToolInvocationError: on a missing tool, rejected input (the
                subclass ToolInputValidationError, with the schema hint), a
                refused security scan, or a failure inside the tool. It
                carries the tool name, so a caller routes on it without
                parsing the observation. A call that waits for a person's
                input raises one of kind PAUSED, whose cause is the tool's
                InputRequired when the tool asked, never the InputRequired
                itself, so a tool that dispatches through aexecute cannot
                pass an inner pause off as its own.
            BudgetExceededError: when the EXTERNAL call ceiling refuses the
                call.
            CapabilityAttenuationError: when the call was refused because
                the executor's security manager is wider than the enclosing
                scope's, or a nested agent or delegation was refused so.
            ConfigurationError: when the dispatch is outside a run of this
                executor, or when the call was refused because the tool's
                declarations can never work on the effective manager's workspace,
                or because a security manager's bag answer is not a CapabilityBag,
                or reading it raised, wherever the dispatch or the tool read it,
                or because an authorizer or the input channel raised or
                returned something other than its contract's answer, or because
                the dispatch was made in its run while a call of that run held
                its turn at the chain, from that call's tool start or from an
                authorizer (ToolCallResult.security_refusal).
            AuthorizationDeniedError: when an authorizer denied the call with
                ends_run True. An authorizer that raised a FairlibError ends
                the call with that error.
        """
        self._require_run()
        action, call_id = _with_call_id(
            Action(tool_name=tool_name, tool_input=tool_input)
        )
        security = self._security_snapshot()
        side_effect = self._scheduling_side_effect(action)
        taint = self.effective_taint(Taint.UNKNOWN)
        self._emit_tool_pre(action, call_id, 0, None)
        # One path to a typed result for both dispatch shapes: _arun_one
        # captures every failure, the tool's own or a plugin's, as a
        # ToolInvocationError, which the single-call contract raises.
        result = await self._arun_one(
            action, call_id, side_effect, security, None, taint
        )
        self._emit_tool_post(action, call_id, 0, result, None)
        if result.error is not None:
            # Single-call aexecute still surfaces BudgetExceededError and a
            # security refusal typed, after the call has settled; batch keeps
            # each as a failed ToolCallResult.
            refusal = result.security_refusal
            if refusal is not None:
                raise refusal
            cause = result.error.__cause__
            if exact_isinstance(cause, BudgetExceededError):
                raise cause
            raise result.error
        return result.observation

    async def _run_to_output(
        self,
        action: Action,
        manager: Optional[SecurityManager],
        state: _CallState,
        step: Optional[int],
        taint: Taint,
    ) -> tuple[ToolOutput, str, Tuple[MediaBlock, ...]]:
        """The single-call path: find, normalize, validate, route, decide, check, run, render.

        Returns the ToolOutput the tool returned, the capped observation
        rendered from it, and the media blocks it carries. Raises
        ToolInvocationError on any failure. The batch path runs this inside
        _arun_one, which captures the typed failure into a ToolCallResult
        instead of letting it cross the batch boundary. state records what
        ran and whether the tool was reached.
        """
        tool_name = action.tool_name
        tool_input = action.tool_input
        scope = self._current_scope()
        try:
            tool = self.tool_registry.get_by_name(tool_name)
        except ToolNotFoundError as exc:
            entry = scope.resume.get(state.call_id)
            if entry is not None:
                raise _removed_while_paused(tool_name, entry[0]) from exc
            self._refuse_unknown_tool(tool_name, exc)

        # The refusal a run's entry and refresh_tools make when a tool first becomes
        # visible, made again here because a tool can reach a dispatch past both, and
        # the manager can change between them. Whatever this call's input holds, the
        # tool could never run as declared and no grant can change that, so it comes
        # before the input, the capability check, the budget and the charge, and a
        # refused call reaches no tool and charges nothing.
        check_wiring(tool, tool_name, manager)
        state.output_taint = output_taint_of(tool)
        # A tool registered since the run's last read starts at its first dispatch.
        self._bind(scope, tool_name, tool)
        await self._start(scope.run_id, tool_name, tool)

        model = self._normalize_input(tool, tool_input)

        # The route is read once, before the chain: a call no child can run is
        # refused before any authorizer or check meets it, so an allow always
        # goes on to the run.
        dispatch = self._dispatch_for(tool, tool_name, manager)
        if dispatch is not None and manager is None:
            raise _child_without_a_manager(tool_name, dispatch)
        confinement = exec_isolation_of(tool)
        if confinement is None and dispatch is not None:
            confinement = dispatch.required

        # The authorizer chain decides first, so the manager's checks below
        # judge the arguments that will run.
        model, arguments = await self._authorize(
            tool, action, model, manager, scope, state, step, taint, confinement
        )
        # The re-call of a tool's own pause is the same call: the budget
        # neither checks nor charges it, and every other check runs.
        recall = state.resumed is not None and state.call_id not in scope.recalled

        # The manager's checks run at every dispatch, each refusal on its own
        # raising path with its own event, and an AuthorizationEvent naming
        # the check beside it.
        check = "capability"
        try:
            # Default-deny capability bag: deny tools not granted before any
            # input scan or network check runs.
            if manager is not None:
                try:
                    manager.check_tool_capability(tool_name, tool.required_capability)
                except CapabilityDeniedError as exc:
                    self._emit_capability_denied(
                        tool_name=tool_name,
                        grant_kind=exc.grant_kind,
                        resource=exc.resource,
                        reason=str(exc),
                    )
                    raise ToolInvocationError(
                        str(exc),
                        tool_name=tool_name,
                        kind=ToolInvocationError.Kind.CAPABILITY_DENIED,
                        retryable=False,
                    ) from exc

            # Per-run EXTERNAL / EXTERNAL_READ side-effect budget.
            # Checked before input scan so a spent ceiling never runs the tool;
            # recorded only after pre-dispatch checks pass so a failed scan does
            # not burn the counter.
            check = "budget"
            side_effect = tool.side_effect
            external_budgeted = side_effect in (
                SideEffect.EXTERNAL,
                SideEffect.EXTERNAL_READ,
            )
            if external_budgeted and manager is not None and not recall:
                manager.check_external_tool_budget(tool_name=tool_name)

            # The input screen reads text, so it reads the normalized model's
            # serialized form, which carries every field's text.
            check = "input_scan"
            if manager is not None:
                try:
                    serialized = model.model_dump_json()
                except Exception as exc:
                    # Serializing the input is part of the scan: a value the JSON
                    # encoder rejects (bytes that are not UTF-8 text) is an input
                    # the tool cannot be given, refused like any other input.
                    raise ToolInputValidationError(
                        f"Input for tool '{tool_name}' holds a value the security "
                        "scan cannot read as JSON text: "
                        f"{exception_type_name(exc)}",
                        tool_name=tool_name,
                        schema_hint=render_schema_hint(tool.input_schema),
                    ) from exc
                if not await _screen_allows(manager, serialized, tool_name):
                    # The log holds the screen's reason; the model reads that
                    # its input is what was refused.
                    raise ToolInvocationError(
                        "Its input holds text the security screen does not allow, "
                        "and any call whose input holds that text is refused the "
                        "same way.",
                        tool_name=tool_name,
                        kind=ToolInvocationError.Kind.REFUSED,
                        retryable=False,
                    )

            check = "egress"
            self._check_network_egress(tool, manager)

            check = "budget"
            if external_budgeted and manager is not None and not recall:
                manager.record_external_tool_call()
        except Exception as exc:
            self._emit_authorization(
                action,
                state.call_id,
                "deny",
                check,
                arguments,
                model,
                exception_text(exc),
                taint,
            )
            raise
        self._emit_authorization(
            action,
            state.call_id,
            "allow",
            state.decided_by,
            arguments,
            model,
            "",
            taint,
        )
        if recall:
            scope.recalled.add(state.call_id)
        resumed = state.resumed

        security_token = set_security_manager(manager)
        ambient_token = _AMBIENT.set(_Ambient(scope.authorizers, taint))
        try:
            context = ToolCallContext(
                scope.run_id,
                state.call_id,
                ManagedWorkspace(None, tool, events=self._events, tool_name=tool_name)
                if manager is None
                else manager.workspace_for(
                    tool, tool_name=tool_name, events=self._events
                ),
                manager,
                taint,
                () if resumed is None else resumed.responses,
                None if resumed is None else resumed.state,
            )
            state.dispatched = True
            if dispatch is None:
                result = await self._effect(
                    scope, state.call_id, tool_name, lambda: tool.acall(model, context)
                )
            else:
                # The manager decided this dispatch runs in a child and owns the
                # mechanism: the tool is rebuilt in the child and its
                # output_schema value comes back as the ToolOutput rendered
                # below like any other. The tool itself knows nothing of this.
                # Only a refusal raised before any child started reached no
                # tool; any other failure may have come after the tool ran.
                # A child dispatch with no manager was refused above.
                bounded = cast(SecurityManager, manager)
                try:
                    result = await self._effect(
                        scope,
                        state.call_id,
                        tool_name,
                        lambda: bounded.arun_tool_bounded(
                            tool,
                            model,
                            dispatch,
                            context,
                            tool_name=tool_name,
                            events=self._events,
                        ),
                    )
                except FairlibError as exc:
                    if _raised_before_any_child(exc):
                        state.dispatched = False
                    raise
        except CapabilityDeniedError as exc:
            # Path (and other in-tool) capability denials bubble as typed
            # denials. A model's guard has already published its denial on
            # the buses bound to the model; this bus hears it once.
            if not self._already_published(exc):
                self._emit_capability_denied(
                    tool_name=tool_name,
                    grant_kind=exc.grant_kind,
                    resource=exc.resource,
                    reason=str(exc),
                )
            raise ToolInvocationError(
                str(exc),
                tool_name=tool_name,
                kind=ToolInvocationError.Kind.CAPABILITY_DENIED,
                retryable=False,
            ) from exc
        except ToolInvocationError as exc:
            # resolve_within_root may already wrap path denials; recover typed
            # fields from the original CapabilityDeniedError cause when present.
            if exc.kind is ToolInvocationError.Kind.CAPABILITY_DENIED:
                cause = exc.__cause__
                if exact_isinstance(cause, CapabilityDeniedError):
                    grant_kind = cause.grant_kind
                    resource = cause.resource
                    published = self._already_published(cause)
                else:
                    grant_kind = "path"
                    resource = str(exc)
                    published = False
                if not published:
                    self._emit_capability_denied(
                        tool_name=tool_name,
                        grant_kind=grant_kind,
                        resource=resource,
                        reason=str(exc),
                    )
            elif exact_isinstance(exc, NetworkEgressDeniedError):
                # Runtime host denial from a tool that checks each host it
                # reaches: emit CapabilityDeniedEvent when the cause is a bag
                # denial.
                cause = exc.__cause__
                if exact_isinstance(cause, CapabilityDeniedError):
                    self._emit_capability_denied(
                        tool_name=tool_name,
                        grant_kind=cause.grant_kind,
                        resource=cause.resource,
                        reason=str(cause),
                    )
                else:
                    self._emit_egress_denied(
                        tool,
                        host=exc.host,
                        port=exc.port,
                        reason=str(exc),
                    )
            raise
        except InputRequired as exc:
            # A tool in this process asks a person through its own raise; one
            # of another route, or a subclass, is a failure like any other.
            if type(exc) is not InputRequired or dispatch is not None:
                raise ToolInvocationError.wrap(tool_name, exc) from exc
            raise self._tool_paused(tool_name, exc, model, scope, state) from exc
        except Exception as exc:
            if not exact_isinstance(exc, FairlibError):
                # A tool fails by raising ToolInvocationError; an untyped
                # exception is a defect in the tool, so it is logged loudly
                # here, once, with its traceback. Typed failures are handled
                # outcomes that ToolCallPostEvent carries.
                logger.error(
                    "Tool '%s' raised an untyped %s; the call fails with its text.",
                    tool_name,
                    exception_type_name(exc),
                    exc_info=exc,
                )
            elif exact_isinstance(exc, SandboxUnavailableError):
                raise _unavailable(tool_name, exc, state.dispatched) from exc
            raise ToolInvocationError.wrap(tool_name, exc) from exc
        finally:
            _AMBIENT.reset(ambient_token)
            reset_security_manager(security_token)

        # A return that is not the declared output schema breaks the contract
        # and fails the call typed, checked by _declared_output.
        result = _declared_output(tool, tool_name, result)

        # The rendered text is the tool's object too: anything but text is refused
        # by its real type, and nothing of it is converted through its own methods.
        rendered = result.render()
        if not exact_isinstance(rendered, str):
            problem = (
                "tool returned no rendered output"
                if rendered is None
                else f"tool rendered a {type_name(rendered)}, not text"
            )
            raise ToolInvocationError(
                synthetic_tool_observation(tool_name, problem),
                tool_name=tool_name,
                raw_output=type_name(result),
            )
        media = _declared_media(tool, tool_name, result)
        return result, self._cap_observation(rendered), media

    def _refuse_unknown_tool(self, tool_name: str, exc: ToolNotFoundError) -> NoReturn:
        """Raise the TOOL_NOT_FOUND refusal, listing the names the model can call.

        A name the registry did not resolve is model output, so it is quoted
        bounded to MAX_QUOTED_KEY_CHARS in the message and as the error's
        tool_name (the observation prefix), and nowhere else. A registered
        tool's name never comes here and is never altered.
        """
        quoted = bounded(tool_name, MAX_QUOTED_KEY_CHARS)
        names = ", ".join(sorted(self.tool_registry.get_all_tools()))
        listed = f"The tools are: {names}." if names else "No tools are registered."
        raise ToolInvocationError(
            f"Unknown tool {quoted!r}. {listed}",
            tool_name=quoted,
            kind=ToolInvocationError.Kind.TOOL_NOT_FOUND,
        ) from exc

    def _dispatch_for(
        self,
        tool: AbstractTool,
        tool_name: str,
        manager: Optional[SecurityManager],
    ) -> Optional[BoundedDispatch]:
        """Return how this dispatch runs in a child, or None for in-process.

        The security manager decides (compute_bounds_for: the tool's
        isolation declaration or its limits.compute.tools entry, under the
        configured ceiling) and answers the bounds and the required level
        together. With no manager bound, the same policy is read from the
        settings alone, and a dispatch it answers with cannot be run: the
        dispatch raises a SandboxUnavailableError naming the fix
        (_child_without_a_manager), never an in-process run of a tool that
        must run in a child.

        The tool's isolation declaration is held against the manager's
        answer, whoever wrote the policy: a tool that declares
        IsolationLevel.ISOLATED answered None, or any declared tool
        answered a required level that does not satisfy its declaration, is
        a SandboxUnavailableError, never an in-process or weaker run.

        Before either, an instance whose isolation does not satisfy its
        class declaration is refused with SandboxUnavailableError, with a
        manager bound or none. manager is the call's effective security
        manager.
        """
        _hold_to_class(tool, tool_name, manager)
        if manager is not None:
            decided = _policy_of(tool, tool_name, manager)
            _hold_to_declaration(tool, tool_name, decided, manager)
            return decided
        return dispatch_bounds(tool, tool_name=tool_name)

    def route_for(self, tool_name: str) -> ToolRoute:
        """Return where a dispatch of tool_name by this executor runs, decided as the dispatch decides it.

        The answer reads, through the dispatch's own code, the effective
        security manager, the wiring check, the class rule and the dispatch
        policy. REFUSED is the answer of the wiring check, which refuses a
        level the manager's workspace does not reach, or of the class rule, or
        a refusal of the policy. With no manager bound, a CHILD route carries a
        reason and is refused at dispatch, and an EXEC route carries a reason
        and runs acall, each command it starts refused. The checks a dispatch
        makes of its call (the capability, the egress declaration, the input
        scan and the budget) may still refuse a call of a route that answers
        otherwise. Nothing runs and nothing is charged. A tool a source lists
        is found only inside the run that read it.
        """
        security = self._security_snapshot()
        if security.refusal is not None:
            return _refused(security.refusal)
        manager = security.manager
        try:
            tool = self.tool_registry.get_by_name(tool_name)
            check_wiring(tool, tool_name, manager)
            decided = self._dispatch_for(tool, tool_name, manager)
            level = exec_isolation_of(tool)
        except Exception as exc:
            return _refused(exc)
        if decided is not None:
            return ToolRoute(
                ToolRouteKind.CHILD,
                ""
                if manager is not None
                else exception_text(_child_without_a_manager(tool_name, decided)),
            )
        if level is not None:
            return ToolRoute(
                ToolRouteKind.EXEC,
                ""
                if manager is not None
                else f"Tool '{tool_name}' runs its commands at the {level.value} level "
                "and no security manager is bound to the executor, so no workspace "
                "runs them. Bind one, for example ToolExecutor(registry, "
                "SecurityManager(LocalWorkspace())).",
            )
        return ToolRoute(ToolRouteKind.IN_PROCESS)

    async def aexecute_batch(
        self,
        calls: Sequence[Action],
        *,
        step: Optional[int] = None,
        call_indices: Optional[Sequence[int]] = None,
        original_batch_size: Optional[int] = None,
        taint: Taint = Taint.UNKNOWN,
    ) -> List[ToolCallResult]:
        """Schedule a turn's tool calls by side-effect class, preserving order.

        Every turn's tool calls arrive here, a single-action turn as a batch
        of one. Contiguous calls whose member is SideEffect.parallel_safe
        (READ_ONLY, EXTERNAL_READ) form a parallel group bounded by
        max_parallel_tools; each other call is a sequential barrier. Groups
        run in input order, so a barrier observes everything before it and is
        observed by everything after it. With parallel_read_only False every
        call is a barrier, and a call whose tool cannot be found is MUTATING.
        Text generated from the same two reads, such as a prompt catalog,
        does not describe an executor given an explicit override of the
        setting.

        The returned list is aligned 1:1 with calls, each result holding its
        call's call_id, or for a call whose Action holds none the id minted
        for its dispatch, and a succeeded result carries as output the ToolOutput
        its observation was rendered from. A failed call is a ToolCallResult
        with succeeded False carrying the typed error, never aborts another
        call and never raises across the batch boundary. A call refused for
        security (a CapabilityAttenuationError, or a refused bag answer)
        settles the same way, as a failed result read through
        ToolCallResult.security_refusal: this method returns it and does not
        raise it. A loop raises it before it renders any observation of the
        batch, as SimpleAgent does; a custom loop that ignores a refusal sees a
        failed result, and its observation reaches whatever the loop feeds.

        Each call whose input validates and whose route is read (a route no
        child can run is refused first) meets the authorizer chain: the
        manager's authorizers, those the runs around this one passed down, and
        this run's, one call at a time per run, in call order. The pass stops
        at the first Deny and goes on past an Ask; an Allow with arguments
        that differ in wire form rewrites the input, validated again. A
        decision is held per call id for the run, so a retry of the same call
        reuses it; a call of another tool or input under that id is decided
        again. A call whose Action holds no call_id runs under an id minted
        for each dispatch, so it is decided at each dispatch; a custom loop
        that wants a decision held across its own retry puts its own ids on
        its Actions. A Deny settles a failed call that is
        never retried; Deny(ends_run=True) and an authorizer's raise or wrong
        return settle as a security refusal, as does a dispatch through this
        executor and run made from a call's tool start or from an authorizer
        while that call holds its turn, which would otherwise wait for itself.
        When nobody denied and any authorizer asked, the call leaves the line
        and one InputRequest per Ask goes to the effective manager's
        input_channel, so parallel members ask together: any No is a Deny,
        all Yes runs the arguments the person saw, and a person's rewrite is
        validated and walks the chain again under a fresh turn. A channel
        that raises or answers anything else settles as a security refusal.
        With no channel, or Unavailable, a top-level call settles paused,
        and a call of a delegated run is a Deny saying nobody could be asked.
        A tool's own InputRequired settles paused too, or as a failed call
        in a delegated run. A paused result holds its CallPause as pause and
        an error of kind PAUSED, and every call after its group settles with
        not_dispatched True and no event of its own; a parallel group already
        running settles whole. The manager's checks (capability, budget,
        input scan, egress) then judge the arguments that will run. Each
        dispatch that reaches the chain emits one AuthorizationEvent, a retry
        of a held call too, decided by "person" when a person answered; a
        call refused before the chain emits none. The result's tool_input is
        the input that ran and dispatched says whether the tool was reached.

        Args:
            calls: The turn's tool calls.
            step: The agent loop step the batch belongs to, stamped on every
                event; None means a direct drive outside any agent loop.
            call_indices: When given, must match len(calls) and supplies each
                call's original index within the turn for the events'
                call_index field, so a batch without its refused inputs keeps
                its original positions.
            original_batch_size: The turn's true size on the
                ToolBatchScheduledEvent, when some inputs were refused before
                dispatch or a partial retry reports fewer calls than the turn
                started with.
            taint: How far the text the loop's context holds can be trusted.
                The calls are decided and run under the stronger of it and
                the taint of the run around this one, so a nested loop cannot
                lower it; it reaches AuthorizationRequest.taint and
                ToolCallContext.taint.

        Raises:
            ConfigurationError: When the dispatch is outside a run of this
                executor, call_indices does not match calls, or taint is not
                a Taint.
        """
        self._require_run()
        taint = self.effective_taint(taint)
        calls = list(calls)
        if not calls:
            return []
        if call_indices is not None and len(call_indices) != len(calls):
            raise ConfigurationError(
                "call_indices must match the number of calls when provided."
            )
        event_indices = (
            list(call_indices) if call_indices is not None else list(range(len(calls)))
        )

        side_effects = [self._scheduling_side_effect(call) for call in calls]
        groups = self._group_calls(side_effects)
        self._emit_batch_scheduled(
            calls,
            side_effects,
            groups,
            step,
            original_batch_size=original_batch_size,
        )

        # The effective security manager is decided once for the batch; a
        # refusal settles every call of it as a failed result.
        security = self._security_snapshot()
        results: List[Optional[ToolCallResult]] = [None] * len(calls)
        semaphore = asyncio.Semaphore(self._max_parallel_tools)
        paused = False
        for parallel, indices in groups:
            if paused:
                # A barrier's order is a promise, and a person's answer can take
                # hours: nothing after a paused call starts.
                for i in indices:
                    results[i] = self._not_dispatched(calls[i], side_effects[i])
                continue
            if parallel and len(indices) > 1:
                gathered = await asyncio.gather(
                    *(
                        self._dispatch_indexed(
                            calls[i],
                            side_effects[i],
                            event_indices[i],
                            semaphore,
                            step,
                            security,
                            taint,
                        )
                        for i in indices
                    )
                )
                for i, result in zip(indices, gathered):
                    results[i] = result
            else:
                for i in indices:
                    results[i] = await self._dispatch_indexed(
                        calls[i],
                        side_effects[i],
                        event_indices[i],
                        None,
                        step,
                        security,
                        taint,
                    )
            paused = any(
                cast(ToolCallResult, results[i]).pause is not None for i in indices
            )
        # Every index is assigned exactly once above; the filter is a type guard.
        return [result for result in results if result is not None]

    async def _dispatch_indexed(
        self,
        action: Action,
        side_effect: SideEffect,
        call_index: int,
        semaphore: Optional[asyncio.Semaphore],
        step: Optional[int],
        security: "_SecuritySnapshot",
        taint: Taint,
    ) -> ToolCallResult:
        """Run one batch member with its events, gated by the group semaphore.

        Events carry the caller's step, the call's original position in the
        turn as call_index, and the call id it is dispatched under, minted here
        for an Action that holds none.
        """
        action, call_id = _with_call_id(action)
        # The Pre event fires inside the semaphore gate, at actual call time,
        # so a subscriber doing in-flight accounting never sees a queued call
        # as running.
        if semaphore is not None:
            async with semaphore:
                self._emit_tool_pre(action, call_id, call_index, step)
                result = await self._arun_one(
                    action, call_id, side_effect, security, step, taint
                )
        else:
            self._emit_tool_pre(action, call_id, call_index, step)
            result = await self._arun_one(
                action, call_id, side_effect, security, step, taint
            )
        self._emit_tool_post(action, call_id, call_index, result, step)
        return result

    async def _arun_one(
        self,
        action: Action,
        call_id: str,
        side_effect: SideEffect,
        security: "_SecuritySnapshot",
        step: Optional[int],
        taint: Taint,
    ) -> ToolCallResult:
        """Run one call to a typed result, never raising across the batch boundary.

        A ToolInvocationError is captured verbatim so its subclass, tool_name,
        and schema_hint survive; any other exception is wrapped, so a sibling
        in the same gather is never cancelled by another call's failure. A
        refused security snapshot settles the call failed with the refusal as
        its error's cause, and no tool runs. Every result holds the input that
        ran and whether the tool was reached. call_id is the id the dispatch
        runs under (_with_call_id), which action holds, the same for everything
        the dispatch names its call by. A call that waits for a person settles
        paused, with its CallPause; a paused error from anywhere else, such as
        a call the tool made itself, settles as a failed call.
        """
        state = _CallState(action.tool_input, call_id)
        held_token: Optional[Token] = None
        try:
            if security.refusal is not None:
                raise security.fresh_refusal()
            # The turn is taken before anything this dispatch awaits, so the
            # calls of a run meet the chain in the order they were dispatched.
            scope = self._current_scope()
            if _chain_of(security.manager, scope):
                state.turn = scope.take_turn()
                held_token = _HELD_TURNS.set((*_HELD_TURNS.get(), (scope, state.turn)))
            output, observation, media = await self._run_to_output(
                action, security.manager, state, step, taint
            )
            return self._settled(
                action, side_effect, state, observation, output=output, media=media
            )
        except BudgetExceededError as exc:
            # The error's own text names the ceiling's scope for the
            # developer; the model reads that the run's budget is spent.
            wrapped = ToolInvocationError(
                f"This run's budget of {int(exc.limit)} external tool calls is spent.",
                tool_name=action.tool_name,
                kind=ToolInvocationError.Kind.REFUSED,
                retryable=False,
            )
            wrapped.__cause__ = exc
            return self._settled(
                action, side_effect, state, wrapped.failure_text(), error=wrapped
            )
        except ToolInvocationError as exc:
            if exc.kind is ToolInvocationError.Kind.PAUSED:
                if state.pause is not None:
                    return self._settled(
                        action,
                        side_effect,
                        state,
                        exc.failure_text(),
                        error=exc,
                        pause=state.pause,
                    )
                exc = _rekinded(action.tool_name, exc)
            return self._settled(
                action, side_effect, state, exc.failure_text(), error=exc
            )
        except Exception as exc:
            if not exact_isinstance(exc, FairlibError):
                # A raise inside the tool was logged and wrapped where acall
                # runs, so an untyped exception reaching here came from the
                # dispatch path around it (a security-manager hook, an egress
                # check): a defect, logged loudly once with its traceback.
                logger.error(
                    "Dispatching tool '%s' raised an untyped %s outside the tool; "
                    "the call fails with its text.",
                    action.tool_name,
                    exception_type_name(exc),
                    exc_info=exc,
                )
            if exact_isinstance(exc, SandboxUnavailableError):
                wrapped = _unavailable(action.tool_name, exc, state.dispatched)
            else:
                wrapped = ToolInvocationError.wrap(action.tool_name, exc)
            wrapped.__cause__ = exc
            return self._settled(
                action, side_effect, state, wrapped.failure_text(), error=wrapped
            )
        finally:
            # A call that never reached the chain, or was cancelled on its way,
            # still leaves the line, so the calls behind it are not held.
            if state.turn is not None:
                state.turn.leave()
            if held_token is not None:
                _HELD_TURNS.reset(held_token)

    def _settled(
        self,
        action: Action,
        side_effect: SideEffect,
        state: _CallState,
        observation: str,
        *,
        output: Optional[ToolOutput] = None,
        error: Optional[ToolInvocationError] = None,
        pause: Optional[CallPause] = None,
        media: Tuple[MediaBlock, ...] = (),
    ) -> ToolCallResult:
        """The result of one call: what it observed, what ran, and whether the tool was reached.

        Its taint is the tool's declaration when the tool was reached, else
        CLEAN. An observation of a call whose arguments an authorizer or a
        person changed starts with a note saying so and naming the arguments
        it ran with. One of a re-call the manager's checks refused before the
        tool ran again starts with a note that the call ran and paused before.
        One whose result carries media ends, past any cap, with a line naming
        each block.
        """
        if state.rewritten:
            observation = _rewrite_note(state.tool_input, state.by_person) + observation
        if state.resumed is not None and error is not None and not state.dispatched:
            observation = _RECALL_NOTE + observation
        if state.rewritten or error is not None:
            observation = self._cap_observation(observation)
        observation += attached_media_note(media)
        return ToolCallResult(
            tool_name=action.tool_name,
            observation=observation,
            succeeded=error is None,
            side_effect=side_effect,
            error=error,
            call_id=action.call_id,
            output=output,
            tool_input=state.tool_input,
            dispatched=state.dispatched,
            taint=state.output_taint if state.dispatched else Taint.CLEAN,
            pause=pause,
            media=media,
        )

    def _not_dispatched(
        self, action: Action, side_effect: SideEffect
    ) -> ToolCallResult:
        """The result of a call a batch did not start, behind a call that paused.

        It met no check, no authorizer and no tool, and emits no event of its
        own; the batch's ToolBatchScheduledEvent names it.
        """
        action, _ = _with_call_id(action)
        error = _not_started(action)
        return ToolCallResult(
            tool_name=action.tool_name,
            observation=self._cap_observation(error.failure_text()),
            succeeded=False,
            side_effect=side_effect,
            error=error,
            call_id=action.call_id,
            tool_input=action.tool_input,
            dispatched=False,
            taint=Taint.CLEAN,
            not_dispatched=True,
        )

    def effective_taint(self, taint: Taint) -> Taint:
        """The stronger of taint and the taint of the dispatch this code runs inside.

        Outside any dispatch it is taint. Inside a tool call it is no weaker
        than the taint that call was dispatched under, so a loop a tool runs,
        an agent's included, reads the taint of the run around it. A loop reads
        it for the taint of its own user turn, as SimpleAgent does with
        Taint.CLEAN.

        Raises:
            ConfigurationError: When taint is not a Taint.
        """
        if type(taint) is not Taint:
            raise ConfigurationError(
                f"taint is a Taint, not a {type_name(taint)}; pass Taint.UNKNOWN "
                "when the loop does not know."
            )
        ambient = _AMBIENT.get()
        return taint if ambient is None else max(taint, ambient.taint)

    async def screen_text(self, text: str) -> Optional[Verdict]:
        """The passed input screen's Verdict on text, or None when no screen was passed.

        The screen is the one on the manager this executor's runs and
        dispatches use: its own, held under the enclosing
        security_manager_scope's bag, or the enclosing scope's manager when
        it holds none. It reads None with no manager, and with a manager
        passed no screen, since default_input_screen judges tool input only:
        a user turn, an observation and a context provider's message are
        screened only by a screen passed in. SimpleAgent calls it on the user
        turn before the run starts, on each dispatched result's observation
        text before the post-tool hook and the verifier read it, and on each
        context provider message before the model reads it; a custom loop
        that screens its own user turn, observations or context calls it the
        same way and acts on the Verdict.

        A rejection of a tool call's input refuses the call in dispatch. A
        rejected user turn is refused with InvalidAgentInputError, so no run
        starts. A rejected observation is withheld: the model reads
        withheld_tool_observation's text, saying the call ran and its result
        is withheld, the hook and the verifier read that text too, and the
        call counts as one with no result. A rejected context provider
        message is withheld the same way: the model reads withheld_context's
        text in its place. A custom loop frames a rejected observation with
        withheld_tool_observation and a rejected context message with
        withheld_context.

        Raises:
            FairlibError: The screen's own, as it raised it.
            ConfigurationError: When the screen raises anything else, when
                it answers anything but a Verdict with a bool approved and a
                str feedback, when the manager's input_screen cannot be read,
                or when reading the manager's bag is refused; neither reads
                as an approval.
            CapabilityAttenuationError: When this executor's manager carries
                no bag, or one wider than the enclosing scope's.
        """
        snapshot = self._security_snapshot()
        if snapshot.refusal is not None:
            raise snapshot.refusal
        if snapshot.manager is None:
            return None
        try:
            screen = snapshot.manager.input_screen
        except Exception as exc:
            if exact_isinstance(exc, FairlibError):
                raise
            raise ConfigurationError(
                "The security manager's input_screen cannot be read: "
                f"{exception_type_name(exc)}: {exception_text(exc)}"
            ) from exc
        if screen is None:
            return None
        return await _screen_verdict(screen, text)

    async def _authorize(
        self,
        tool: AbstractTool,
        action: Action,
        model: BaseModel,
        manager: Optional[SecurityManager],
        scope: _RunScope,
        state: _CallState,
        step: Optional[int],
        taint: Taint,
        confinement: Optional[IsolationLevel],
    ) -> Tuple[BaseModel, Any]:
        """Decide one call with the chain and return the model to run and its wire form.

        With no authorizer and no recorded decision the model returns as it
        came, and its wire form is None, read only for an event. A verdict
        held for the call id answers a call of the same tool with the same
        input in wire form, and so does a decision the run's resume records;
        any other call under that id is decided again, and its verdict is
        held instead. An Ask nobody denied goes to a person once the call has
        left the line (_ask_person). A Deny raises a ToolInvocationError that
        is not retryable; a verdict that ends the run raises one whose cause
        is the marked refusal; a call that waits for a person raises one of
        kind PAUSED, with its CallPause on state.
        """
        tool_name = action.tool_name
        call_id = state.call_id
        chain = _chain_of(manager, scope)
        entry = scope.resume.get(call_id)
        if not chain and entry is None:
            return model, None
        try:
            arguments = input_wire_dump(model)
        except ConfigurationError as exc:
            if not chain:
                # An input with no wire form recorded no decision to match.
                if entry is not None and entry[0].tool_paused and entry[1] is None:
                    state.resumed = entry[0]
                return model, None
            raise ToolInputValidationError(
                f"Input for tool '{tool_name}' holds a value an authorizer cannot "
                f"read as JSON data: {exception_text(exc)}",
                tool_name=tool_name,
                schema_hint=render_schema_hint(tool.input_schema),
            ) from exc
        state.key = arguments
        recorded: Optional[_Recorded] = None
        policy: Tuple[InputResponse, ...] = ()
        if entry is not None:
            resume, recorded = entry
            if recorded is not None and (
                recorded.tool != tool_name or recorded.key != arguments
            ):
                # The records describe another call under this id.
                recorded = None
            else:
                state.resumed = resume if resume.tool_paused else None
                policy = resume.policy
        if not chain and recorded is None:
            return model, None
        request = self._request_for(
            tool, tool_name, arguments, call_id, scope, step, taint, confinement
        )
        rewritten_model: Optional[BaseModel] = None
        turn = state.turn
        if turn is not None:
            await turn.wait()
        try:
            asked = (tool_name, json.dumps(arguments, sort_keys=True))
            held = scope.decisions.get(call_id)
            verdict = held[1] if held is not None and held[0] == asked else None
            if verdict is None and recorded is not None:
                verdict = _verdict_of(recorded)
            if verdict is None:
                verdict, rewritten_model = await self._walk(chain, tool, request)
            scope.decisions[call_id] = (asked, verdict)
        finally:
            if turn is not None:
                turn.leave()
        answered: Tuple[Tuple[InputRequest, InputResponse], ...] = ()
        if verdict.kind == "ask":
            # The line is left, so parallel members ask their person together.
            verdict, rewritten_model, answered = await self._ask_person(
                tool, chain, request, verdict, rewritten_model, policy, manager, scope
            )
            scope.decisions[call_id] = (asked, verdict)
        if verdict.kind == "allow":
            state.allowed = verdict
            state.decided_by = verdict.decided_by
            if verdict.rewrite is None:
                return model, verdict.arguments
            state.tool_input = verdict.rewrite
            state.rewritten = True
            state.by_person = verdict.by_person
            if rewritten_model is None:
                rewritten_model = self._normalize_input(tool, verdict.rewrite)
            return rewritten_model, verdict.arguments
        self._emit_authorization(
            action,
            state.call_id,
            verdict.kind,
            verdict.decided_by,
            verdict.arguments,
            model,
            verdict.reason,
            taint,
        )
        if verdict.refusal is not None:
            raise ToolInvocationError(
                f"Tool '{tool_name}' was refused, and the run ends: {verdict.reason}",
                tool_name=tool_name,
                retryable=False,
            ) from verdict.refusal
        if verdict.kind == "ask":
            recorded = _recorded_of(verdict, "ask", tool_name, arguments)
            state.pause = _pause_of(verdict.requests, None, recorded, answered)
            raise ToolInvocationError(
                _ASK_PAUSED,
                tool_name=tool_name,
                kind=ToolInvocationError.Kind.PAUSED,
                retryable=False,
            )
        raise ToolInvocationError(
            verdict.reason if verdict.told is None else verdict.told,
            tool_name=tool_name,
            kind=ToolInvocationError.Kind.REFUSED,
            retryable=False,
        )

    def _request_for(
        self,
        tool: AbstractTool,
        tool_name: str,
        arguments: Any,
        call_id: str,
        scope: _RunScope,
        step: Optional[int],
        taint: Taint,
        confinement: Optional[IsolationLevel],
    ) -> AuthorizationRequest:
        """The AuthorizationRequest of one call with arguments as its input."""
        return AuthorizationRequest(
            tool_name=tool_name,
            tool_input=arguments,
            call_id=call_id,
            run_id=scope.run_id,
            step=step,
            taint=taint,
            side_effect=tool.side_effect,
            required_capability=tool.required_capability,
            reaches_network=tool.reaches_network,
            network_egress=tool.network_egress,
            confinement=confinement,
        )

    async def _ask_person(
        self,
        tool: AbstractTool,
        chain: Sequence[Authorizer],
        request: AuthorizationRequest,
        verdict: _Verdict,
        rewritten_model: Optional[BaseModel],
        policy: Tuple[InputResponse, ...],
        manager: Optional[SecurityManager],
        scope: _RunScope,
    ) -> Tuple[
        _Verdict, Optional[BaseModel], Tuple[Tuple[InputRequest, InputResponse], ...]
    ]:
        """Settle an ask verdict with a person's answers, and give the channel's answers on a call still waiting.

        One InputRequest per Ask goes to the effective manager's channel, in
        chain order, each answered from policy first; the first No is a Deny
        by the person. All Yes allows the arguments the person saw, unless
        the answers rewrite them: a rewrite is validated and goes to the
        chain as a new request under a fresh turn, and one that does not
        validate, or two that differ, read as Unavailable. Unavailable, or no
        channel, leaves the ask verdict, which pauses the call, or in a
        delegated run is a Deny saying nobody could be asked. A channel that
        raises or answers anything else gives a verdict that ends the run,
        marked as a security refusal. A cancellation propagates.
        """
        channel = None if manager is None else manager.input_channel
        given = {answer.request_id: answer for answer in policy}
        while True:
            verdict = _with_requests(verdict, request.tool_name, scope)
            answered: List[Tuple[InputRequest, InputResponse]] = []
            outcome, rewrite = await self._answers(verdict, given, channel, answered)
            if outcome is not None:
                model = rewritten_model if outcome.kind == "allow" else None
                return outcome, model, ()
            validated: Optional[BaseModel] = None
            wire: Any = None
            if rewrite is not None:
                answered = []
                try:
                    validated = self._normalize_input(tool, rewrite)
                    wire = input_wire_dump(validated)
                except (ToolInvocationError, ConfigurationError) as exc:
                    logger.warning(
                        "A person rewrote the arguments of tool '%s' to ones that "
                        "do not validate, so the call waits: %s",
                        request.tool_name,
                        exception_text(exc),
                    )
                    validated = None
            if validated is None:
                if not scope.delegated:
                    return verdict, None, tuple(answered)
                denied = _Verdict(
                    "deny", verdict.decided_by, _NOBODY_ASKED, verdict.arguments
                )
                return denied, None, ()
            if wire == verdict.arguments:
                return _person_allows(verdict), rewritten_model, ()
            # A person's rewrite is a new request: the chain judges it again.
            again = dataclasses.replace(request, tool_input=wire)
            verdict, rewritten_model = await self._walk_in_turn(
                chain, tool, again, scope
            )
            if verdict.kind == "allow":
                # The person answered, so the person decided the allow.
                if verdict.rewrite is not None:
                    return (
                        dataclasses.replace(verdict, decided_by="person"),
                        rewritten_model,
                        (),
                    )
                verdict = dataclasses.replace(
                    verdict, decided_by="person", rewrite=rewrite, by_person=True
                )
                return verdict, validated, ()
            if verdict.kind != "ask":
                return verdict, None, ()
            if verdict.rewrite is None:
                verdict = dataclasses.replace(verdict, rewrite=rewrite, by_person=True)
                rewritten_model = validated
            # An Ask's answers are the latest round's.
            given = {}

    async def _answers(
        self,
        verdict: _Verdict,
        given: Dict[str, InputResponse],
        channel: Optional[InputChannel],
        answered: List[Tuple[InputRequest, InputResponse]],
    ) -> Tuple[Optional[_Verdict], Optional[Dict[str, Any]]]:
        """The person's verdict on an ask verdict's requests, or the rewrite the answers agree on.

        Returns a deny, a verdict that ends the run, or an allow on the
        arguments the person saw, with None; None and a rewrite when every
        answer is Yes and they rewrite the arguments alike; None and None
        while any request waits, or when two answers rewrite them apart.
        Each channel answer is added to given and to answered.
        """
        yes: List[InputResponse] = []
        waiting = False
        for request in verdict.requests:
            answer: object = given.get(request.request_id)
            if answer is None and channel is not None:
                answer = await self._channel_answer(channel, request, verdict.arguments)
                if type(answer) is _Verdict:
                    return answer, None
                if type(answer) is InputResponse:
                    given[request.request_id] = answer
                    answered.append((request, answer))
            if type(answer) is not InputResponse:
                waiting = True
                continue
            response = cast(InputResponse, answer)
            if not response.allowed:
                denied = _Verdict("deny", "person", _PERSON_SAID_NO, verdict.arguments)
                return denied, None
            yes.append(response)
        if waiting:
            return None, None
        rewrites: Dict[str, Dict[str, Any]] = {}
        for response in yes:
            if response.arguments is None:
                continue
            plain = plain_containers(response.arguments, what="InputResponse.arguments")
            if plain != verdict.arguments:
                rewrites[json.dumps(plain, sort_keys=True)] = plain
        if len(rewrites) > 1:
            answered.clear()
            return None, None
        if rewrites:
            return None, next(iter(rewrites.values()))
        return _person_allows(verdict), None

    async def _channel_answer(
        self, channel: InputChannel, request: InputRequest, arguments: Any
    ) -> Union[InputResponse, Unavailable, _Verdict]:
        """The channel's answer to request, or a verdict that ends the run when the channel fails.

        A raise is taken as raised when it is a FairlibError and wrapped as a
        ConfigurationError otherwise; a return of anything but Unavailable or
        an InputResponse naming request is a ConfigurationError. Either is
        marked as a security refusal, so it never reads as an answer. A
        cancellation propagates.
        """
        try:
            answer: object = await channel.request(request)
        except Exception as exc:
            if exact_isinstance(exc, FairlibError):
                refusal = cast(FairlibError, exc)
            else:
                refusal = ConfigurationError(
                    f"The input channel raised {exception_type_name(exc)}: "
                    f"{exception_text(exc)}"
                )
                refusal.__cause__ = exc
            return _channel_failed(refusal, arguments)
        if type(answer) is Unavailable:
            return cast(Unavailable, answer)
        if (
            type(answer) is InputResponse
            and cast(InputResponse, answer).request_id == request.request_id
        ):
            return cast(InputResponse, answer)
        refusal = ConfigurationError(
            f"The input channel answered request '{request.request_id}' with "
            f"{type_name(answer)}, not an InputResponse naming it or Unavailable."
        )
        return _channel_failed(refusal, arguments)

    async def _walk_in_turn(
        self,
        chain: Sequence[Authorizer],
        tool: AbstractTool,
        request: AuthorizationRequest,
        scope: _RunScope,
    ) -> Tuple[_Verdict, Optional[BaseModel]]:
        """Walk the chain for a person's rewrite under a fresh turn, behind every call that met it since."""
        if not chain:
            return _Verdict("allow", "", "", request.tool_input), None
        turn = scope.take_turn()
        held_token = _HELD_TURNS.set((*_HELD_TURNS.get(), (scope, turn)))
        try:
            await turn.wait()
            return await self._walk(chain, tool, request)
        finally:
            turn.leave()
            _HELD_TURNS.reset(held_token)

    def _tool_paused(
        self,
        tool_name: str,
        exc: InputRequired,
        model: BaseModel,
        scope: _RunScope,
        state: _CallState,
    ) -> ToolInvocationError:
        """The error a tool's own InputRequired settles with: a pause, or a typed failed call.

        In a delegated run nobody can be asked, so it is a failed call. A
        raise with no request, a request that is not an InputRequest, two
        requests under one id, an id the run already holds, or a state that
        is not JSON is a failed call too. Otherwise each request is marked as
        the tool's own and names the call and the arguments that ran, and
        state.pause holds them with the decision the call ran under.
        """
        if scope.delegated:
            return ToolInvocationError(
                "It asked for a person's input, and nobody can be asked inside a "
                "delegation.",
                tool_name=tool_name,
                retryable=False,
            )
        allowed = state.allowed
        ran = allowed.arguments if allowed is not None else None
        if ran is None:
            ran = _wire_or_none(model)
        problem = _input_required_problem(exc, scope.request_ids)
        requests: List[InputRequest] = []
        if problem is None:
            for asked in exc.requests:
                try:
                    marked = dataclasses.replace(
                        asked, origin="tool", tool_name=tool_name, tool_input=ran
                    )
                except ConfigurationError:
                    marked = dataclasses.replace(
                        asked, origin="tool", tool_name=tool_name, tool_input=None
                    )
                requests.append(marked)
            try:
                CallPause(tuple(requests), state=exc.state)
            except ConfigurationError:
                problem = "its state is not JSON data"
        if problem is not None:
            logger.warning(
                "Tool '%s' asked for a person's input in a form the executor "
                "refuses: %s",
                tool_name,
                problem,
            )
            return ToolInvocationError(
                f"It asked for a person's input in a form the executor refuses: "
                f"{problem}.",
                tool_name=tool_name,
                retryable=False,
            )
        key = state.key if state.key is not None else ran
        decision = _recorded_of(
            allowed if allowed is not None else _Verdict("allow", "", "", ran),
            "allow",
            tool_name,
            key,
        )
        state.pause = _pause_of(tuple(requests), exc.state, decision, ())
        scope.request_ids.update(request.request_id for request in requests)
        return ToolInvocationError(
            _TOOL_PAUSED,
            tool_name=tool_name,
            kind=ToolInvocationError.Kind.PAUSED,
            retryable=False,
        )

    async def _walk(
        self,
        chain: Sequence[Authorizer],
        tool: AbstractTool,
        request: AuthorizationRequest,
    ) -> Tuple[_Verdict, Optional[BaseModel]]:
        """Ask each authorizer in turn, and return the verdict and any rewritten model.

        The pass stops at the first Deny and goes on past an Ask. A rewrite
        is validated, and the next authorizer reads it; one that does not
        validate is a Deny. Every Ask is kept, and when nobody denied the
        verdict is an ask on the arguments the call would run with, which a
        person settles. A raise or a wrong return gives a verdict holding a
        marked refusal. A cancellation propagates.
        Each authorizer is handed its own copy of the input and of the egress
        declaration, so a change it makes in place reaches nothing.
        """
        asks: List[Tuple[str, str]] = []
        rewrite: Optional[Dict[str, Any]] = None
        rewritten_model: Optional[BaseModel] = None
        for authorizer in chain:
            name = authorizer_name(authorizer)
            try:
                egress = request.network_egress
                handed = dataclasses.replace(
                    request,
                    tool_input=defensive_copy(request.tool_input),
                    network_egress=egress
                    if is_verified_no_agent_side_egress(egress)
                    else defensive_copy(egress),
                )
                decision: object = await authorizer.authorize(handed)
            except Exception as exc:
                if exact_isinstance(exc, FairlibError):
                    refusal = cast(FairlibError, exc)
                else:
                    refusal = ConfigurationError(
                        f"Authorizer '{name}' raised {exception_type_name(exc)}: "
                        f"{exception_text(exc)}"
                    )
                    refusal.__cause__ = exc
                return _ending(name, exception_text(refusal), request, refusal), None
            kind = type(decision)
            if kind is Deny:
                deny = cast(Deny, decision)
                if deny.ends_run:
                    refusal = AuthorizationDeniedError(
                        deny.reason, authorizer=name, tool_name=request.tool_name
                    )
                    return _ending(name, deny.reason, request, refusal), None
                return _Verdict("deny", name, deny.reason, request.tool_input), None
            if kind is Ask:
                asks.append((name, cast(Ask, decision).prompt))
                continue
            if kind is not Allow:
                refusal = ConfigurationError(
                    f"Authorizer '{name}' returned a {type_name(decision)}, not "
                    "an Allow, a Deny or an Ask."
                )
                return _ending(name, exception_text(refusal), request, refusal), None
            arguments = cast(Allow, decision).arguments
            if arguments is None:
                continue
            try:
                if input_wire_dump(arguments) == request.tool_input:
                    continue
                validated = self._normalize_input(tool, arguments)
                wire = input_wire_dump(validated)
            except (ToolInvocationError, ConfigurationError) as exc:
                reason = (
                    f"its rewritten arguments do not validate: {exception_text(exc)}"
                )
                logger.info(
                    "Authorizer '%s' rewrote the arguments of tool '%s' to ones "
                    "that do not validate, so the call is refused: %s",
                    name,
                    request.tool_name,
                    exception_text(exc),
                )
                told = (
                    "A policy changed its arguments to ones the tool does not accept."
                )
                verdict = _Verdict("deny", name, reason, request.tool_input, told=told)
                return verdict, None
            # Arguments that validate to the input already held, a "6" for a
            # 6 or a default left out, change nothing the tool would get.
            if wire == request.tool_input:
                continue
            rewritten_model = validated
            rewrite = arguments
            request = dataclasses.replace(request, tool_input=wire)
        model = rewritten_model if rewrite is not None else None
        if asks:
            name, prompt = asks[0]
            verdict = _Verdict(
                "ask",
                name,
                prompt,
                request.tool_input,
                rewrite=rewrite,
                asks=tuple(asks),
            )
            return verdict, model
        verdict = _Verdict("allow", "", "", request.tool_input, rewrite=rewrite)
        return verdict, model

    def _emit_authorization(
        self,
        action: Action,
        call_id: str,
        kind: _Kind,
        decided_by: str,
        arguments: Any,
        model: BaseModel,
        reason: str,
        taint: Taint,
    ) -> None:
        """Emit the AuthorizationEvent of one dispatch, if a bus is set.

        call_id is the dispatch's, the Action's own or the one minted for it.
        arguments None, a call no authorizer read, is read here from model,
        and stays None when model has no wire form.
        """
        if self._events is None:
            return
        if arguments is None:
            try:
                arguments = input_wire_dump(model)
            except ConfigurationError:
                arguments = None
        self._events.emit(
            AuthorizationEvent(
                tool_name=action.tool_name,
                call_id=call_id,
                kind=kind,
                decided_by=decided_by,
                arguments=defensive_copy(arguments),
                tool_input=defensive_copy(action.tool_input),
                reason=reason,
                taint=taint,
            )
        )

    def _security_snapshot(self) -> "_SecuritySnapshot":
        """The effective security manager for one call or one batch, or its refusal.

        Decided once, so every read of the manager during the dispatch sees
        the same answer even when a delegation swaps a shared executor's
        manager meanwhile. A CapabilityAttenuationError, and the
        ConfigurationError of a refused bag answer, become the refusal every
        call of the dispatch settles with.
        """
        try:
            return _SecuritySnapshot(
                manager=_effective_security_manager(self.security_manager),
                refusal=None,
            )
        except ConfigurationError as exc:
            return _SecuritySnapshot(manager=None, refusal=exc)

    def _scheduling_side_effect(self, action: Action) -> SideEffect:
        """The side-effect class used to schedule a call.

        An unknown tool name, a tool whose side_effect read raises, or a
        side_effect that is not a SideEffect member (one reassigned after
        registration) is scheduled as MUTATING, the most conservative class.
        Scheduling runs before _arun_one and outside its capture, so the
        failure is not raised here: it surfaces, typed, when _arun_one runs
        the call. Only an exception that is not an Exception
        (KeyboardInterrupt, SystemExit) propagates.
        """
        try:
            declared = self.tool_registry.get_by_name(action.tool_name).side_effect
        except Exception:
            return SideEffect.MUTATING
        if exact_isinstance(declared, SideEffect):
            return declared
        return SideEffect.MUTATING

    def _is_parallel_safe(self, side_effect: SideEffect) -> bool:
        return side_effect.parallel_safe

    def _emit_egress_denied(
        self,
        tool: AbstractTool,
        *,
        host: Optional[str] = None,
        port: Optional[int] = None,
        reason: str = "",
    ) -> None:
        if self._events is None:
            return
        self._events.emit(
            NetworkEgressDeniedEvent(
                tool_name=tool.name,
                host=host,
                port=port,
                reason=reason,
            )
        )

    def _already_published(self, denial: CapabilityDeniedError) -> bool:
        """Whether a model's guard already published this denial on this executor's bus."""
        return self._events is not None and denial.published_on(self._events)

    def _emit_capability_denied(
        self,
        *,
        tool_name: str,
        grant_kind: str,
        resource: str,
        reason: str = "",
    ) -> None:
        if self._events is None:
            return
        self._events.emit(
            CapabilityDeniedEvent(
                tool_name=tool_name,
                grant_kind=grant_kind,
                resource=resource,
                reason=reason,
            )
        )

    def _check_network_egress(
        self, tool: AbstractTool, manager: Optional[SecurityManager]
    ) -> None:
        """Validate static network_egress declarations against the security manager.

        This checks the tool's declared (host, port) tuples, not runtime
        destinations derived from tool_input. manager is the call's effective
        security manager. A security refusal the manager's host check raises
        (a CapabilityAttenuationError, or a refused read of its bag) is
        passed on unchanged, never logged or reported as an egress denial.
        """
        if manager is None:
            return
        reaches_network = tool.reaches_network
        egress = tool.network_egress
        if is_verified_no_agent_side_egress(egress):
            logger.info(
                "Network egress: tool '%s' verified no agent-side TCP.",
                tool.name,
            )
            return
        if egress is None:
            requires_declared = manager.requires_declared_egress()
            if requires_declared and reaches_network:
                logger.info(
                    "Network egress denied: tool '%s' reaches the network but "
                    "declares no network_egress while egress policy is restrictive.",
                    tool.name,
                )
                self._emit_egress_denied(
                    tool,
                    reason="undeclared network_egress under restrictive policy",
                )
                raise ToolInvocationError(
                    f"Tool '{tool.name}' reaches the network without naming the "
                    "hosts it reaches, and only named hosts are allowed here.",
                    tool_name=tool.name,
                    kind=ToolInvocationError.Kind.EGRESS_DENIED,
                )
            return
        if isinstance(egress, (list, tuple)) and len(egress) == 0:
            logger.info(
                "Network egress denied: tool '%s' declares empty network_egress; "
                "use VERIFIED_NO_AGENT_SIDE_EGRESS for verified no agent-side TCP.",
                tool.name,
            )
            self._emit_egress_denied(tool, reason="empty network_egress declaration")
            raise ToolInvocationError(
                _unchecked_declaration(tool.name),
                tool_name=tool.name,
                kind=ToolInvocationError.Kind.EGRESS_DENIED,
            )
        try:
            validate_network_egress_declaration(egress, tool_name=tool.name)
        except ConfigurationError as exc:
            logger.warning(
                "Network egress denied: tool '%s' has a malformed network_egress "
                "declaration: %s",
                tool.name,
                exception_text(exc),
            )
            raise ToolInvocationError(
                _unchecked_declaration(tool.name),
                tool_name=tool.name,
                kind=ToolInvocationError.Kind.EGRESS_DENIED,
            ) from exc
        for host, port in cast(Sequence[Tuple[str, int]], egress):
            try:
                manager.check_egress(host, port)
            except CapabilityDeniedError as exc:
                logger.info(
                    "Capability denied network host for tool '%s': %s",
                    tool.name,
                    exc.resource,
                )
                self._emit_capability_denied(
                    tool_name=tool.name,
                    grant_kind=exc.grant_kind,
                    resource=exc.resource,
                    reason=str(exc),
                )
                raise ToolInvocationError(
                    str(exc),
                    tool_name=tool.name,
                    kind=ToolInvocationError.Kind.CAPABILITY_DENIED,
                    retryable=False,
                ) from exc
            except ConfigurationError as exc:
                if exact_isinstance(
                    exc, CapabilityAttenuationError
                ) or is_security_refusal(exc):
                    # The manager's own refusal (a refused bag read inside
                    # the host check) decided no host: it is passed on
                    # unchanged, never reported as an egress denial.
                    raise
                # Malformed declared host (e.g. unclosed brackets) must not
                # escape as kind=UNKNOWN; match the declaration-shape wrap.
                logger.info(
                    "Malformed network_egress host for tool '%s': %s",
                    tool.name,
                    exception_text(exc),
                )
                self._emit_egress_denied(
                    tool,
                    host=host if isinstance(host, str) else None,
                    port=port if isinstance(port, int) else None,
                    reason=exception_text(exc),
                )
                raise ToolInvocationError(
                    _unchecked_declaration(tool.name),
                    tool_name=tool.name,
                    kind=ToolInvocationError.Kind.EGRESS_DENIED,
                ) from exc
            except (EgressPolicyDeniedError, NetworkEgressDeniedError) as exc:
                if exact_isinstance(exc, NetworkEgressDeniedError):
                    host = exc.host
                    port = exc.port
                    denied = (
                        exc.with_tool_name(tool.name)
                        if exc.tool_name != tool.name
                        else exc
                    )
                else:
                    denied = NetworkEgressDeniedError(
                        str(exc),
                        host=exc.host,
                        port=exc.port,
                        tool_name=tool.name,
                    )
                logger.info(
                    "Network egress denied for tool '%s': %s:%d",
                    tool.name,
                    host,
                    port,
                )
                self._emit_egress_denied(tool, host=host, port=port)
                if denied is exc:
                    raise denied
                raise denied from exc

    def _group_calls(
        self, side_effects: List[SideEffect]
    ) -> List[Tuple[bool, List[int]]]:
        """Partition call indices into ordered (parallel, indices) groups.

        A maximal contiguous run of calls whose member is
        SideEffect.parallel_safe is one parallel group; every other call is
        its own barrier. With parallel_read_only disabled every call is a
        singleton barrier.
        """
        n = len(side_effects)
        if not self._parallel_read_only:
            return [(False, [i]) for i in range(n)]
        groups: List[Tuple[bool, List[int]]] = []
        i = 0
        while i < n:
            if self._is_parallel_safe(side_effects[i]):
                j = i
                while j < n and self._is_parallel_safe(side_effects[j]):
                    j += 1
                groups.append((True, list(range(i, j))))
                i = j
            else:
                groups.append((False, [i]))
                i += 1
        return groups

    def _emit_batch_scheduled(
        self,
        calls: List[Action],
        side_effects: List[SideEffect],
        groups: List[Tuple[bool, List[int]]],
        step: Optional[int],
        *,
        original_batch_size: Optional[int] = None,
    ) -> None:
        """Emit one ToolBatchScheduledEvent describing the grouping, if a bus is set."""
        if self._events is None:
            return
        scheduled = tuple(
            ScheduledGroup(
                side_effect=side_effects[indices[0]],
                parallel=parallel and len(indices) > 1,
                tool_names=tuple(calls[i].tool_name for i in indices),
            )
            for parallel, indices in groups
        )
        self._events.emit(
            ToolBatchScheduledEvent(
                batch_size=original_batch_size
                if original_batch_size is not None
                else len(calls),
                max_parallel_tools=self._max_parallel_tools,
                groups=scheduled,
                step=step,
            )
        )

    def _emit_tool_pre(
        self, action: Action, call_id: str, index: int, step: Optional[int]
    ) -> None:
        """Emit a ToolCallPreEvent for one batch member, if a bus is set."""
        if self._events is None:
            return
        # Deep copy the input so a subscriber cannot mutate the value being
        # dispatched through the frozen event. Best effort: an uncopyable
        # input is passed by reference rather than failing the batch.
        self._events.emit(
            ToolCallPreEvent(
                run_id=self._current_run_id(),
                call_id=call_id,
                step=step,
                tool_name=action.tool_name,
                tool_input=defensive_copy(action.tool_input),
                call_index=index,
            )
        )

    def _emit_tool_post(
        self,
        action: Action,
        call_id: str,
        index: int,
        result: ToolCallResult,
        step: Optional[int],
    ) -> None:
        """Emit a ToolCallPostEvent for one batch member, if a bus is set.

        The input is the one that ran (ToolCallResult.tool_input). The input
        and the output are deep copies, so a subscriber cannot mutate the
        value being dispatched or the output the result returns.
        """
        if self._events is None:
            return
        output = result.output
        if output is not None:
            # A copy that is not a ToolOutput (a deepcopy hook of the tool's
            # own) leaves the original on the event, as an uncopyable value is.
            copied = defensive_copy(output)
            if exact_isinstance(copied, ToolOutput):
                output = cast(ToolOutput, copied)
        self._events.emit(
            ToolCallPostEvent(
                run_id=self._current_run_id(),
                call_id=call_id,
                step=step,
                tool_name=action.tool_name,
                tool_input=defensive_copy(result.tool_input),
                succeeded=result.succeeded,
                observation=result.observation,
                call_index=index,
                error=result.error,
                paused=result.pause is not None,
                output=output,
            )
        )

    def _normalize_input(self, tool: AbstractTool, tool_input: object) -> BaseModel:
        """Turn the planner's raw tool_input into an instance of the tool's input schema.

        The conversion rules are in the class docstring. Every value is validated by validate_tool_input
        (_validated, the one place a tool input is validated): a dict, a
        model instance of any class, the tool's own included (read under
        its wire keys, input_wire_dump), and a string holding exactly one
        JSON object (read_json_strict), which takes the dict path
        (_object_input), so the same object reads alike as a dict and as
        JSON text. A blank string is a no-argument call only for a schema
        with no required field; any other string is validated as written,
        and validate_tool_input refuses it. Every refusal is a
        ToolInputValidationError raised before dispatch, carrying the
        schema hint the model is coached with; this class owns only the
        wording. A schema with no input JSON Schema fails the call with
        ToolInvocationError.
        """
        schema = tool.input_schema
        try:
            required = input_schema_required(schema)
        except ConfigurationError as exc:
            raise ToolInvocationError(
                f"Tool '{tool.name}' input_schema is refused: {exception_text(exc)}",
                tool_name=tool.name,
            ) from exc

        try:
            if not required and (
                tool_input is None
                or tool_input == {}
                or (isinstance(tool_input, str) and not tool_input.strip())
            ):
                return self._validated(tool, {})
            if isinstance(tool_input, BaseModel):
                return self._model_input(tool, tool_input)

            if isinstance(tool_input, dict):
                return self._object_input(
                    tool, tool_input, lambda: json.dumps(tool_input)
                )

            if isinstance(tool_input, str):
                # Exactly one JSON object takes the dict path; any other text
                # is validated as written, and validate_tool_input refuses it
                # with the schema hint.
                text = tool_input
                try:
                    read = read_json_strict(text)
                except FairlibError:
                    return self._validated(tool, text)
                if exact_isinstance(read, dict):
                    return self._object_input(tool, read, lambda: text)
                return self._validated(tool, text)

            # Anything else (a JSON planner's list, say) is compared like a
            # dict would be before validation refuses or reads it.
            return self._validated(tool, tool_input)
        except (ValidationError, ValueError, TypeError) as exc:
            # Carry the schema's field spec so the agent loop can coach the
            # model with the same shape the catalog showed up front.
            raise ToolInputValidationError(
                f"Input for tool '{tool.name}' did not match its schema "
                f"{schema.__name__}: {exception_text(exc)}",
                tool_name=tool.name,
                raw_output=str(tool_input),
                schema_hint=render_schema_hint(schema),
            ) from exc

    def _model_input(self, tool: AbstractTool, model: BaseModel) -> BaseModel:
        """Convert a model instance, the tool's own class included: checked like the object it holds, under its wire keys (input_wire_dump)."""
        schema = tool.input_schema
        try:
            dumped = input_wire_dump(model)
        except ConfigurationError as exc:
            raise ToolInputValidationError(
                f"Input for tool '{tool.name}' is a {type(model).__name__} "
                f"that cannot be read as a tool input: {exception_text(exc)}",
                tool_name=tool.name,
                raw_output=type(model).__name__,
                schema_hint=render_schema_hint(schema),
            ) from exc
        if isinstance(dumped, dict):
            return self._object_input(
                tool, dumped, lambda: model.model_dump_json(by_alias=True)
            )
        if _is_payload_schema(schema):
            return self._validated(tool, {"input": model.model_dump_json()})
        raise ToolInputValidationError(
            f"Input for tool '{tool.name}' is a "
            f"{type(model).__name__} that holds no object of fields; "
            "send a JSON object with the fields below.",
            tool_name=tool.name,
            raw_output=model.model_dump_json(),
            schema_hint=render_schema_hint(schema),
        )

    def _object_input(
        self, tool: AbstractTool, obj: dict, payload_text: Callable[[], str]
    ) -> BaseModel:
        """Validate a JSON object the model wrote as the tool's input.

        A payload schema (StringInput, the declaration for a tool that parses
        its own payload) takes an object without the input key as JSON text
        (payload_text gives it), since the object is the payload. Otherwise
        the object itself is validated (_validated), so the tool runs only
        on what the model wrote. Raises ToolInputValidationError.
        """
        if _is_payload_schema(tool.input_schema) and "input" not in obj:
            return self._validated(tool, {"input": payload_text()})
        return self._validated(tool, obj)

    def _validated(self, tool: AbstractTool, value: object) -> BaseModel:
        """The one validation of model-written data: validate_tool_input, whose refusal is a ToolInputValidationError naming each undeclared key."""
        return validate_tool_input(tool.input_schema, value, tool_name=tool.name)
