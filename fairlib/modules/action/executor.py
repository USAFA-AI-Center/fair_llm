# <NOT_REVIEWED>
# action/executor.py

import asyncio
import json
from dataclasses import dataclass
from dataclasses import fields as dataclass_fields
from typing import (
    Callable,
    List,
    NoReturn,
    Optional,
    Sequence,
    Tuple,
    Type,
    cast,
)

from pydantic import BaseModel, ValidationError

from fairlib.core.errors import (
    BudgetExceededError,
    CapabilityAttenuationError,
    CapabilityDeniedError,
    ConfigurationError,
    EgressPolicyDeniedError,
    FairlibError,
    NetworkEgressDeniedError,
    SandboxUnavailableError,
    ToolInputValidationError,
    ToolInvocationError,
    ToolNotFoundError,
)
from fairlib.core.events import (
    CapabilityDeniedEvent,
    NetworkEgressDeniedEvent,
    ScheduledGroup,
    ToolBatchScheduledEvent,
    ToolCallPostEvent,
    ToolCallPreEvent,
    defensive_copy,
)
from fairlib.core.interfaces.event_bus import AbstractEventBus
from fairlib.core.interfaces.executor import AbstractToolExecutor
from fairlib.core.interfaces.security import AbstractSecurityManager, dispatch_bounds
from fairlib.core.interfaces.tools import AbstractTool, AbstractToolRegistry
from fairlib.core.json_utils import MAX_QUOTED_KEY_CHARS, read_json_strict
from fairlib.core.limits import (
    bounded,
    exact_int,
    exact_isinstance,
    exact_str,
    exception_text,
    exception_type_name,
    type_name,
)
from fairlib.core.log import get_logger
from fairlib.core.message import Action
from fairlib.core.prompts.schema_render import render_schema_hint
from fairlib.core.sandbox import BoundedDispatch, IsolationLevel, isolation_satisfies
from fairlib.core.security_context import (
    _effective_security_manager,
    _is_security_refusal,
    _manager_method,
    _mark_security_refusal,
    reset_security_manager,
    set_security_manager,
)
from fairlib.core.tool_declarations import (
    is_verified_no_agent_side_egress,
    scheduling_side_effect,
    validate_network_egress_declaration,
)
from fairlib.core.tool_input_schema import (
    input_schema_required,
    input_wire_dump,
    validate_tool_input,
)
from fairlib.core.tool_observations import synthetic_tool_observation
from fairlib.core.types import SideEffect, StringInput, ToolCallResult, ToolOutput

logger = get_logger(__name__)


@dataclass(frozen=True)
class _SecuritySnapshot:
    """The effective security manager of a dispatch, or the refusal deciding it raised.

    The refusal is a CapabilityAttenuationError, or the ConfigurationError
    of a manager whose bag answer was refused (see _bag_of). Each call
    raises its own refusal (fresh_refusal), so no instance is shared between
    the calls of a batch.
    """

    manager: Optional[AbstractSecurityManager]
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


def _field_of(refusal: BaseException, name: str) -> object:
    """A field of an adopter's refusal, or None when reading it fails."""
    try:
        return getattr(refusal, name, None)
    except MemoryError:
        raise
    except Exception:
        return None


# Appended to an observation cut at max_observation_chars; the cap counts it.
OBSERVATION_TRUNCATION_MARKER = "\n... [observation truncated]"


def _hold_to_declaration(
    tool: AbstractTool,
    tool_name: str,
    decided: Optional[BoundedDispatch],
    manager: AbstractSecurityManager,
) -> None:
    """Refuse a manager's answer that does not give the tool its declared level.

    A declared isolation level is a guarantee of the tool, not a cap, so a
    compute_bounds_for override cannot answer it away: ISOLATED answered
    None, or any declared level answered a required level that does not
    satisfy it, raises SandboxUnavailableError carrying what the manager
    reaches. BOUNDED answered None stays in-process, the shared policy's
    own answer while nothing is configured.
    """
    declared = getattr(tool, "isolation", None)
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
        available=_levels_of(manager),
    )


def _hold_to_class(
    tool: AbstractTool,
    tool_name: str,
    manager: Optional[AbstractSecurityManager],
) -> None:
    """Refuse an instance whose isolation does not satisfy its class declaration.

    A class that declares a level promises that guarantee for every
    instance, so an instance may raise it but never lower it: an instance
    value of None, or a level that does not satisfy the class level, raises
    SandboxUnavailableError before any policy is asked, with a manager
    bound or none. A class that declares no level, or a value that is not
    an IsolationLevel on either side, is left to the checks that follow.
    """
    declared = getattr(type(tool), "isolation", None)
    if type(declared) is not IsolationLevel:
        return
    held = getattr(tool, "isolation", None)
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
        available=_levels_of(manager) if manager is not None else (),
    )


def _levels_of(manager: AbstractSecurityManager) -> frozenset[IsolationLevel]:
    """Return what manager says it reaches, refusing an answer that is not levels.

    A manager that holds no available_levels reaches none; one that holds
    it and it is not callable is refused (_manager_method).
    """
    ask = _manager_method(manager, "available_levels")
    if ask is None:
        return frozenset()
    answer = ask()
    if type(answer) is not frozenset or any(
        type(level) is not IsolationLevel for level in answer
    ):
        raise ConfigurationError(
            f"{type(manager).__name__}.available_levels must return a frozenset "
            f"of IsolationLevel, not a {type(answer).__name__}."
        )
    return answer


def _is_payload_schema(schema: object) -> bool:
    """Whether schema is StringInput or a subclass: a tool that parses its own payload."""
    return isinstance(schema, type) and issubclass(schema, StringInput)


def _declared_output(tool: object, tool_name: str, result: object) -> ToolOutput:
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
    try:
        schema = getattr(tool, "output_schema", None)
        if exact_isinstance(schema, type) and issubclass(schema, ToolOutput):
            declared: Optional[Type[ToolOutput]] = schema
            declared_name = exact_str(schema.__name__)
        else:
            declared, declared_name = None, ""
    except FairlibError:
        raise
    except Exception:  # a schema that cannot be read is no declaration
        declared, declared_name = None, ""
    if declared is None:
        raise ToolInvocationError(
            f"Tool '{tool_name}' returned {returned} and declares no ToolOutput "
            "output_schema.",
            tool_name=tool_name,
        )
    if not exact_isinstance(result, declared):
        raise ToolInvocationError(
            f"Tool '{tool_name}' returned {returned}, which is not an instance of "
            f"its declared output_schema {declared_name}.",
            tool_name=tool_name,
        )
    return result


class ToolExecutor(AbstractToolExecutor):
    """
    Finds and runs the tools an agent decides to use.

    It owns the seam between the planner's raw tool_input and the typed tool
    contract: find the tool, validate the input, normalize it into the tool's
    input schema, await the tool, and render its typed output back to the
    observation string. Every failure on this path is raised as a typed
    ToolInvocationError, which the agent loop turns into the tool-failure
    observation.

    A turn's batch of tool calls goes through aexecute_batch, which schedules
    by each tool's side-effect member read through scheduling_side_effect:
    contiguous calls whose member is SideEffect.parallel_safe (READ_ONLY,
    EXTERNAL_READ) run concurrently (bounded by max_parallel_tools), while
    every other call runs as a sequential barrier. Results come back in the
    original call order, and a failed call is a typed result rather than an
    exception across the batch boundary.
    """

    def __init__(
        self,
        tool_registry: AbstractToolRegistry,
        security_manager: Optional[AbstractSecurityManager] = None,
        *,
        events: Optional[AbstractEventBus] = None,
        parallel_read_only: Optional[bool] = None,
        max_parallel_tools: Optional[int] = None,
        max_observation_chars: Optional[int] = None,
    ):
        """
        Args:
            tool_registry: An object that holds all the tools available to the
                           agent. This is how the executor finds the correct
                           tool to run.
            security_manager: An optional security component that can validate
                              inputs before they are passed to a tool, providing
                              a layer of protection.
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
        self._tool_registry = tool_registry
        self.security_manager = security_manager
        self._events = events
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
    def tool_registry(self) -> AbstractToolRegistry:
        """The registry this executor dispatches tool calls from."""
        return self._tool_registry

    @property
    def event_bus(self) -> Optional[AbstractEventBus]:
        """The event bus dispatch emits on, or None when unwired.

        Exposed so an agent holding its own bus can verify at construction
        that tool events will land where its subscribers listen.
        """
        return self._events

    def bind_event_bus(self, bus: AbstractEventBus) -> None:
        """Adopt the agent's event bus so dispatch emits on it.

        The agent calls this at construction when the executor was built
        without a bus, so the bus reaches every collaborator the agent owns
        through one wiring path.
        """
        self._events = bus

    async def aexecute(self, tool_name: str, tool_input: object) -> str:
        """
        Find the named tool, normalize and validate its input, run it, and
        return the rendered observation.

        Args:
            tool_name: The name of the tool to execute.
            tool_input: The raw input the planner produced for the tool.

        Returns:
            The rendered observation string from the tool's typed output.

        Raises:
            ToolInvocationError: on a missing tool, rejected input, a
                normalization failure, or a failure inside the tool.
            BudgetExceededError: when the EXTERNAL call ceiling refuses the
                call.
            CapabilityAttenuationError: when the call was refused because
                the executor's security manager is wider than the enclosing
                scope's, or a nested agent or delegation was refused so.
            ConfigurationError: when the call was refused because a
                security manager's bag answer is not a CapabilityBag, or
                reading it raised, wherever the dispatch or the tool read
                it (ToolCallResult.security_refusal).
        """
        action = Action(tool_name=tool_name, tool_input=tool_input)
        security = self._security_snapshot()
        side_effect = self._scheduling_side_effect(action)
        self._emit_tool_pre(action, 0, None)
        # One path to a typed result for both dispatch shapes: _arun_one
        # captures every failure, the tool's own or a plugin's, as a
        # ToolInvocationError, which the single-call contract raises.
        result = await self._arun_one(action, side_effect, security)
        self._emit_tool_post(action, 0, result, None)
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
        self, action: Action, manager: Optional[AbstractSecurityManager]
    ) -> tuple[ToolOutput, str]:
        """The single-call path: find, normalize, validate, run, render.

        Returns the ToolOutput the tool returned and the capped observation
        rendered from it. Raises ToolInvocationError on any failure. The
        batch path runs this inside _arun_one, which captures the typed
        failure into a ToolCallResult instead of letting it cross the batch
        boundary.
        """
        tool_name = action.tool_name
        tool_input = action.tool_input
        try:
            tool = self.tool_registry.get_by_name(tool_name)
        except Exception as exc:
            # Every lookup failure leaves through this one refusal, so a name
            # the registry did not resolve is never echoed raw.
            self._refuse_lookup(tool_name, exc)
        if tool is None:
            # A registry that answers a miss with None instead of raising has
            # still not resolved the name; it is refused as not found.
            self._refuse_lookup(
                tool_name,
                ToolNotFoundError(
                    f"Tool registry {type_name(self.tool_registry)} returned no tool."
                ),
            )

        model = self._normalize_input(tool, tool_input)

        # Default-deny capability bag: deny tools not granted before any
        # input scan or network check runs.
        if manager is not None:
            check_cap = _manager_method(manager, "check_tool_capability")
            if check_cap is not None:
                try:
                    check_cap(
                        tool_name,
                        getattr(tool, "required_capability", None),
                    )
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
        # not burn the counter. Duck-typed managers omit the hooks safely; a
        # hook a manager holds that is not callable is refused, never skipped.
        side_effect = scheduling_side_effect(tool)
        external_budgeted = side_effect in (
            SideEffect.EXTERNAL,
            SideEffect.EXTERNAL_READ,
        )
        if external_budgeted and manager is not None:
            check_budget = _manager_method(manager, "check_external_tool_budget")
            if check_budget is not None:
                check_budget(tool_name=tool_name)

        # The security scanner inspects strings, so scan the normalized model's
        # serialized form, which carries every field's text.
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
            if not manager.validate_input(serialized):
                raise ToolInvocationError(
                    f"Input validation failed for tool '{tool_name}'.",
                    tool_name=tool_name,
                )

        self._check_network_egress(tool, manager)

        if external_budgeted and manager is not None:
            record_call = _manager_method(manager, "record_external_tool_call")
            if record_call is not None:
                record_call()

        security_token = set_security_manager(manager)
        try:
            dispatch = self._dispatch_for(tool, tool_name, manager)
            if dispatch is None:
                result = await tool.acall(model)
            elif manager is None:
                # _dispatch_for refuses this case itself; the guard keeps the
                # invariant typed rather than assumed.
                raise SandboxUnavailableError(
                    f"Tool '{tool_name}' runs in a child and no security manager "
                    "is bound to the executor.",
                    required=dispatch.required,
                    available=(),
                )
            else:
                # The manager decided this dispatch runs in a child and owns the
                # mechanism: the tool is rebuilt in the child and its
                # output_schema value comes back as the ToolOutput rendered
                # below like any other. The tool itself knows nothing of this.
                result = await manager.arun_tool_bounded(
                    tool, model, dispatch, tool_name=tool_name
                )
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
            raise ToolInvocationError.wrap(tool_name, exc) from exc
        finally:
            reset_security_manager(security_token)

        # A return that is not the declared output schema breaks the contract
        # and fails the call typed, checked by _declared_output.
        result = _declared_output(tool, tool_name, result)

        rendered = result.render()
        if rendered is None:
            raise ToolInvocationError(
                synthetic_tool_observation(
                    tool_name, "tool returned no rendered output", dispatched=True
                ),
                tool_name=tool_name,
                raw_output=type_name(result),
            )
        return result, self._cap_observation(rendered)

    def _refuse_lookup(self, tool_name: str, exc: Exception) -> NoReturn:
        """Raise the typed failure for a call whose tool lookup did not succeed.

        The single exit for every lookup failure on the dispatch path. A name
        the registry did not resolve is model output, so it is quoted bounded
        to MAX_QUOTED_KEY_CHARS in the message, as the error's tool_name (the
        observation prefix), and nowhere else; log lines name only the
        registry's type and the exception's type. A registered tool's name
        never comes here and is never altered.

        A ToolNotFoundError is a TOOL_NOT_FOUND refusal listing the registered
        names the model can call, or saying none are registered; a registry
        that cannot list them breaks its contract, is logged once as a defect,
        and the refusal says the tools could not be listed. A
        CapabilityDeniedError is a CAPABILITY_DENIED refusal, not retryable,
        published as one CapabilityDeniedEvent naming the bounded name, as
        the executor's own grant check is. Any other failure
        breaks the lookup contract too: it is wrapped with the bounded name,
        so a ToolInvocationError keeps its kind and any other exception is
        classified (a ConfigurationError or RuntimeError is UNKNOWN), and an
        untyped one is logged once as a registry defect.
        """
        quoted = bounded(tool_name, MAX_QUOTED_KEY_CHARS)
        if exact_isinstance(exc, ToolNotFoundError):
            try:
                names = ", ".join(sorted(self.tool_registry.get_all_tools()))
            except Exception as list_exc:
                logger.error(
                    "Tool registry %s could not list its tools for an "
                    "unknown-tool refusal (%s).",
                    type_name(self.tool_registry),
                    exception_type_name(list_exc),
                    exc_info=list_exc,
                )
                raise ToolInvocationError(
                    f"Unknown tool {quoted!r}. The registered tools could not "
                    "be listed.",
                    tool_name=quoted,
                    kind=ToolInvocationError.Kind.TOOL_NOT_FOUND,
                ) from list_exc
            listed = f"The tools are: {names}." if names else "No tools are registered."
            raise ToolInvocationError(
                f"Unknown tool {quoted!r}. {listed}",
                tool_name=quoted,
                kind=ToolInvocationError.Kind.TOOL_NOT_FOUND,
            ) from exc
        if exact_isinstance(exc, CapabilityDeniedError):
            # The registry refused the lookup under a capability bag: the
            # same typed refusal and event as the executor's own grant check.
            self._emit_capability_denied(
                tool_name=quoted,
                grant_kind=exc.grant_kind,
                resource=bounded(exc.resource, MAX_QUOTED_KEY_CHARS),
                reason=exception_text(exc),
            )
            raise ToolInvocationError(
                exception_text(exc),
                tool_name=quoted,
                kind=ToolInvocationError.Kind.CAPABILITY_DENIED,
                retryable=False,
            ) from exc
        if not exact_isinstance(exc, FairlibError):
            logger.error(
                "Tool registry %s raised an untyped %s looking up a tool; the "
                "call fails with its text.",
                type_name(self.tool_registry),
                exception_type_name(exc),
                exc_info=exc,
            )
        wrapped = ToolInvocationError.wrap(quoted, exc)
        if wrapped is exc:
            raise wrapped
        raise wrapped from exc

    def _dispatch_for(
        self,
        tool: AbstractTool,
        tool_name: str,
        manager: Optional[AbstractSecurityManager],
    ) -> Optional[BoundedDispatch]:
        """Return how this dispatch runs in a child, or None for in-process.

        The security manager decides (compute_bounds_for: the tool's
        isolation declaration or its limits.compute.tools entry, under the
        configured ceiling) and answers the bounds and the required level
        together. With no manager bound, the same policy is read from the
        settings alone, and a dispatch it answers with cannot be run: that
        is a SandboxUnavailableError naming the fix, never an in-process
        run of a tool that must run in a child. A manager without the
        policy method is treated the same way.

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
        compute = (
            None if manager is None else _manager_method(manager, "compute_bounds_for")
        )
        if manager is not None and compute is not None:
            decided = compute(tool, tool_name=tool_name)
            if decided is not None and type(decided) is not BoundedDispatch:
                raise ConfigurationError(
                    f"{type(manager).__name__}.compute_bounds_for must return a "
                    f"BoundedDispatch or None, not a {type(decided).__name__}."
                )
            _hold_to_declaration(tool, tool_name, decided, manager)
            return decided
        dispatch = dispatch_bounds(tool, tool_name=tool_name)
        if dispatch is None:
            return None
        described = ", ".join(
            f"{item.name}={getattr(dispatch.bounds, item.name)}"
            for item in dataclass_fields(dispatch.bounds)
        )
        raise SandboxUnavailableError(
            f"Tool '{tool_name}' runs in a child at the {dispatch.required.value} "
            f"level under compute bounds ({described}) and no security manager "
            "that runs tools in a child is bound to the executor. Bind one, for "
            "example ToolExecutor(registry, BasicSecurityManager()); such a tool "
            "never runs in-process.",
            required=dispatch.required,
            available=(),
        )

    async def aexecute_batch(
        self,
        calls: Sequence[Action],
        *,
        step: Optional[int] = None,
        call_indices: Optional[Sequence[int]] = None,
        original_batch_size: Optional[int] = None,
    ) -> List[ToolCallResult]:
        """Schedule a turn's tool calls by side-effect class, preserving order.

        Contiguous calls whose member is SideEffect.parallel_safe (READ_ONLY,
        EXTERNAL_READ) form a parallel group bounded by max_parallel_tools;
        each other call is a sequential barrier. Groups run in input order,
        so a barrier observes everything before it and is observed by
        everything after it. The returned list is aligned 1:1 with calls,
        and a failed call is a ToolCallResult with succeeded False rather
        than an exception. With parallel_read_only False every call is a
        barrier.

        step is the agent loop step the batch belongs to and is stamped on
        every event; None means a direct drive outside any agent loop.
        call_indices, when given, must match len(calls) and supplies each
        call's original index within the turn for the events' call_index
        field, so a batch filtered by a lifecycle-hook veto keeps its original
        positions. original_batch_size likewise reports the turn's true size
        on the ToolBatchScheduledEvent.
        """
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
        for parallel, indices in groups:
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
    ) -> ToolCallResult:
        """Run one batch member with its events, gated by the group semaphore.

        Events carry the caller's step and the call's original position in
        the turn as call_index.
        """
        # The Pre event fires inside the semaphore gate, at actual call time,
        # so a subscriber doing in-flight accounting never sees a queued call
        # as running.
        if semaphore is not None:
            async with semaphore:
                self._emit_tool_pre(action, call_index, step)
                result = await self._arun_one(action, side_effect, security)
        else:
            self._emit_tool_pre(action, call_index, step)
            result = await self._arun_one(action, side_effect, security)
        self._emit_tool_post(action, call_index, result, step)
        return result

    async def _arun_one(
        self, action: Action, side_effect: SideEffect, security: "_SecuritySnapshot"
    ) -> ToolCallResult:
        """Run one call to a typed result, never raising across the batch boundary.

        A ToolInvocationError is captured verbatim so its subclass, tool_name,
        and schema_hint survive; any other exception is wrapped, so a sibling
        in the same gather is never cancelled by another call's failure. A
        refused security snapshot settles the call failed with the refusal as
        its error's cause, and no tool runs.
        """
        try:
            if security.refusal is not None:
                raise security.fresh_refusal()
            output, observation = await self._run_to_output(action, security.manager)
            return ToolCallResult(
                tool_name=action.tool_name,
                observation=observation,
                succeeded=True,
                side_effect=side_effect,
                call_id=action.call_id,
                output=output,
            )
        except BudgetExceededError as exc:
            wrapped = ToolInvocationError(
                str(exc),
                tool_name=action.tool_name,
                kind=ToolInvocationError.Kind.UNKNOWN,
                retryable=False,
            )
            wrapped.__cause__ = exc
            return ToolCallResult(
                tool_name=action.tool_name,
                observation=self._cap_observation(wrapped.render_observation()),
                succeeded=False,
                side_effect=side_effect,
                error=wrapped,
                call_id=action.call_id,
            )
        except ToolInvocationError as exc:
            return ToolCallResult(
                tool_name=action.tool_name,
                observation=self._cap_observation(exc.render_observation()),
                succeeded=False,
                side_effect=side_effect,
                error=exc,
                call_id=action.call_id,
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
            wrapped = ToolInvocationError.wrap(action.tool_name, exc)
            wrapped.__cause__ = exc
            return ToolCallResult(
                tool_name=action.tool_name,
                observation=self._cap_observation(wrapped.render_observation()),
                succeeded=False,
                side_effect=side_effect,
                error=wrapped,
                call_id=action.call_id,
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

        An unknown tool name, or a lookup the registry fails with any other
        exception, is scheduled as MUTATING, the most conservative class; a
        registered tool is read through scheduling_side_effect, so one that
        declares no SideEffect member (missing, None, or any other value) is
        MUTATING too and never runs concurrently. Scheduling runs before
        _arun_one and outside its capture, so the lookup's failure is not
        raised here: it surfaces, typed, when _arun_one runs the call. Only
        an exception that is not an Exception (KeyboardInterrupt, SystemExit)
        propagates.
        """
        try:
            tool = self.tool_registry.get_by_name(action.tool_name)
        except Exception:
            return SideEffect.MUTATING
        return scheduling_side_effect(tool)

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
        return self._events is not None and denial._published_on(self._events)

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
        self, tool: AbstractTool, manager: Optional[AbstractSecurityManager]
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
        duck_manager = not isinstance(manager, AbstractSecurityManager)
        if duck_manager:
            logger.warning(
                "security_manager %s does not inherit AbstractSecurityManager; "
                "undeclared-egress policy checks are skipped; declared targets "
                "are still validated.",
                type(manager).__name__,
            )
        reaches_network = getattr(tool, "reaches_network", False)
        egress = getattr(tool, "network_egress", None)
        if is_verified_no_agent_side_egress(egress):
            logger.info(
                "Network egress: tool '%s' verified no agent-side TCP (stdio MCP).",
                tool.name,
            )
            return
        if egress is None:
            if not duck_manager:
                requires_declared = manager.requires_declared_egress()
                if requires_declared and reaches_network:
                    logger.warning(
                        "Network egress denied: tool '%s' reaches the network but "
                        "declares no network_egress while egress policy is restrictive.",
                        tool.name,
                    )
                    self._emit_egress_denied(
                        tool,
                        reason="undeclared network_egress under restrictive policy",
                    )
                    raise ToolInvocationError(
                        f"Tool '{tool.name}' reaches the network but declares no "
                        "network_egress targets while egress policy is restrictive.",
                        tool_name=tool.name,
                        kind=ToolInvocationError.Kind.EGRESS_DENIED,
                    )
            return
        if isinstance(egress, (list, tuple)) and len(egress) == 0:
            self._emit_egress_denied(tool, reason="empty network_egress declaration")
            raise ToolInvocationError(
                f"Tool '{tool.name}' declares empty network_egress; use "
                "VERIFIED_NO_AGENT_SIDE_EGRESS for verified no agent-side TCP.",
                tool_name=tool.name,
                kind=ToolInvocationError.Kind.EGRESS_DENIED,
            )
        try:
            validate_network_egress_declaration(egress, tool_name=tool.name)
        except ConfigurationError as exc:
            raise ToolInvocationError(
                str(exc),
                tool_name=tool.name,
                kind=ToolInvocationError.Kind.EGRESS_DENIED,
            ) from exc
        validate_egress = _manager_method(manager, "validate_network_egress")
        if validate_egress is None:
            logger.warning(
                "security_manager %s does not implement validate_network_egress; "
                "cannot validate declared egress for tool '%s'.",
                type(manager).__name__,
                tool.name,
            )
            self._emit_egress_denied(
                tool,
                reason="security_manager missing validate_network_egress",
            )
            raise ToolInvocationError(
                f"security_manager {type(manager).__name__} does not "
                f"implement validate_network_egress but tool '{tool.name}' declares "
                "network_egress targets.",
                tool_name=tool.name,
                kind=ToolInvocationError.Kind.EGRESS_DENIED,
            )
        for host, port in egress:
            try:
                validate_egress(host, port)
            except CapabilityDeniedError as exc:
                logger.warning(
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
                ) or _is_security_refusal(exc):
                    # The manager's own refusal (a refused bag read inside
                    # the host check) decided no host: it is passed on
                    # unchanged, never reported as an egress denial.
                    raise
                # Malformed declared host (e.g. unclosed brackets) must not
                # escape as kind=UNKNOWN; match the declaration-shape wrap.
                logger.warning(
                    "Malformed network_egress host for tool '%s': %s",
                    tool.name,
                    exc,
                )
                self._emit_egress_denied(
                    tool,
                    host=host if isinstance(host, str) else None,
                    port=port if isinstance(port, int) else None,
                    reason=str(exc),
                )
                raise ToolInvocationError(
                    str(exc),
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
                logger.warning(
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

    def _emit_tool_pre(self, action: Action, index: int, step: Optional[int]) -> None:
        """Emit a ToolCallPreEvent for one batch member, if a bus is set."""
        if self._events is None:
            return
        # Deep copy the input so a subscriber cannot mutate the value being
        # dispatched through the frozen event. Best effort: an uncopyable
        # input is passed by reference rather than failing the batch.
        self._events.emit(
            ToolCallPreEvent(
                step=step,
                tool_name=action.tool_name,
                tool_input=defensive_copy(action.tool_input),
                call_index=index,
            )
        )

    def _emit_tool_post(
        self,
        action: Action,
        index: int,
        result: ToolCallResult,
        step: Optional[int],
    ) -> None:
        """Emit a ToolCallPostEvent for one batch member, if a bus is set.

        The input and the output are deep copies, so a subscriber cannot
        mutate the value being dispatched or the output the result returns.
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
                step=step,
                tool_name=action.tool_name,
                tool_input=defensive_copy(action.tool_input),
                succeeded=result.succeeded,
                observation=result.observation,
                call_index=index,
                error=result.error,
                output=output,
            )
        )

    def _normalize_input(self, tool: AbstractTool, tool_input: object) -> BaseModel:
        """Turn the planner's raw tool_input into an instance of the tool's input schema.

        The conversion rules are AbstractToolExecutor's (its class
        docstring). Every value is validated by validate_tool_input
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
