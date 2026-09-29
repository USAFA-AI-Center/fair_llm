# action/executor.py

import asyncio
import json
from collections.abc import Mapping
from collections.abc import Sequence as SequenceABC
from dataclasses import fields as dataclass_fields
from typing import (
    Callable,
    List,
    Optional,
    Sequence,
    Tuple,
    TypeGuard,
    get_args,
    get_origin,
)

from pydantic import BaseModel, ValidationError

from fairlib.core.errors import (
    BudgetExceededError,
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
from fairlib.core.interfaces.executor import AbstractToolExecutor, ToolCallResult
from fairlib.core.interfaces.security import AbstractSecurityManager, dispatch_bounds
from fairlib.core.interfaces.tools import (
    AbstractTool,
    AbstractToolRegistry,
    SideEffect,
    ToolOutput,
    accepts_undeclared_keys,
    is_payload_schema,
    is_verified_no_agent_side_egress,
    validate_network_egress_declaration,
)
from fairlib.core.json_utils import MAX_QUOTED_KEY_CHARS
from fairlib.core.limits import (
    bounded,
    exact_isinstance,
    exact_str,
    exception_text,
    exception_type_name,
)
from fairlib.core.log import get_logger
from fairlib.core.message import Action
from fairlib.core.prompts.schema_render import (
    ToolInputShape,
    read_tool_input_text,
    render_schema_hint,
    schema_key_names,
    schema_wire_keys,
)
from fairlib.core.sandbox import BoundedDispatch, IsolationLevel, isolation_satisfies
from fairlib.core.security_context import (
    reset_security_manager,
    set_security_manager,
)
from fairlib.core.tool_observations import synthetic_tool_observation

logger = get_logger(__name__)

# How many refused keys a refusal names before it counts the rest.
_KEYS_LISTED = 8


def _listed(paths: List[str]) -> str:
    """The refused key paths, each quoted and bounded, the first few named."""
    named = ", ".join(
        repr(bounded(path, MAX_QUOTED_KEY_CHARS)) for path in paths[:_KEYS_LISTED]
    )
    rest = len(paths) - _KEYS_LISTED
    return named if rest <= 0 else f"{named} and {rest} more"


def _is_model(annotation: object) -> TypeGuard[type[BaseModel]]:
    """Whether annotation is a model class."""
    return isinstance(annotation, type) and issubclass(annotation, BaseModel)


def _check_keys(
    schema: type,
    obj: dict,
    prefix: str,
    undeclared: List[str],
    repeated: List[str],
) -> None:
    """Collect the dotted paths of obj's undeclared keys and of fields written twice.

    Each value is then checked against its field's annotation
    (_check_value), so a nested model, or one held in a list, a dict's
    values, an Optional or a Union, is checked the same way.
    """
    names = schema_key_names(schema)
    open_bag = accepts_undeclared_keys(schema)
    spelled: dict = {}
    for key, value in obj.items():
        path = f"{prefix}{exact_str(key)}"
        field_name = names.get(key) if exact_isinstance(key, str) else None
        if field_name is None:
            if not open_bag:
                undeclared.append(path)
            continue
        if field_name in spelled:
            repeated.append(f"{spelled[field_name]} and {path}")
            continue
        spelled[field_name] = path
        _check_value(
            schema.model_fields[field_name].annotation,
            value,
            path,
            undeclared,
            repeated,
        )


def _check_value(
    annotation: object,
    value: object,
    path: str,
    undeclared: List[str],
    repeated: List[str],
) -> None:
    """Check a value against the annotation that describes it.

    A model checks a dict's keys; a list, tuple or set annotation checks
    each element against its element annotation; a dict annotation checks
    each value; a Union or Optional checks against the one member that fits
    the value's kind, and a dict several models could describe against
    their keys together, one level deep. Anything else holds no keys to
    check.
    """
    if _is_model(annotation):
        if exact_isinstance(value, dict):
            _check_keys(annotation, value, f"{path}.", undeclared, repeated)
        return
    origin = get_origin(annotation)
    args = get_args(annotation)
    if origin in (list, set, frozenset, tuple, SequenceABC):
        elements = [arg for arg in args if arg is not Ellipsis]
        if exact_isinstance(value, list) and len(elements) == 1:
            for index, item in enumerate(value):
                _check_value(elements[0], item, f"{path}.{index}", undeclared, repeated)
        return
    if origin in (dict, Mapping):
        if exact_isinstance(value, dict) and len(args) == 2:
            for key, item in value.items():
                _check_value(
                    args[1], item, f"{path}.{exact_str(key)}", undeclared, repeated
                )
        return
    if not args:
        return
    members = [arg for arg in args if arg is not type(None)]
    if exact_isinstance(value, dict):
        models = [member for member in members if _is_model(member)]
        mappings = [
            member for member in members if get_origin(member) in (dict, Mapping)
        ]
        if len(models) == 1 and not mappings:
            _check_value(models[0], value, path, undeclared, repeated)
        elif len(mappings) == 1 and not models:
            _check_value(mappings[0], value, path, undeclared, repeated)
        elif len(models) > 1 and not mappings:
            if not any(accepts_undeclared_keys(model) for model in models):
                known: set = set()
                for model in models:
                    known.update(schema_key_names(model))
                undeclared.extend(
                    f"{path}.{exact_str(key)}" for key in value if key not in known
                )
    elif exact_isinstance(value, list):
        sequences = [
            member
            for member in members
            if get_origin(member) in (list, set, frozenset, tuple, SequenceABC)
        ]
        if len(sequences) == 1:
            _check_value(sequences[0], value, path, undeclared, repeated)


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
    """Return what manager says it reaches, refusing an answer that is not levels."""
    ask = getattr(manager, "available_levels", None)
    if not callable(ask):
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
    by each tool's declared side-effect class: contiguous READ_ONLY and
    EXTERNAL_READ calls run concurrently (bounded by max_parallel_tools),
    while MUTATING and EXTERNAL calls run as sequential barriers. Results come
    back in the original call order, and a failed call is a typed result
    rather than an exception across the batch boundary.
    """

    _PARALLEL_SAFE = frozenset({SideEffect.READ_ONLY, SideEffect.EXTERNAL_READ})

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
        self._max_observation_chars = int(
            resolve_setting(
                max_observation_chars, "limits", "observation", "max_result_chars"
            )
            or 0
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
        """
        action = Action(tool_name=tool_name, tool_input=tool_input)
        side_effect = self._scheduling_side_effect(action)
        self._emit_tool_pre(action, 0, None)
        # One path to a typed result for both dispatch shapes: _arun_one
        # captures every failure, the tool's own or a plugin's, as a
        # ToolInvocationError, which the single-call contract raises.
        result = await self._arun_one(action, side_effect)
        self._emit_tool_post(action, 0, result, None)
        if result.error is not None:
            # Single-call aexecute still surfaces BudgetExceededError so agents
            # and demos can catch the typed budget refusal; batch keeps it as
            # a failed ToolCallResult via _arun_one.
            cause = result.error.__cause__
            if exact_isinstance(cause, BudgetExceededError):
                raise cause
            raise result.error
        return result.observation

    async def _run_to_observation(self, action: Action) -> str:
        """The single-call path: find, normalize, validate, run, render.

        Raises ToolInvocationError on any failure. The batch path runs this
        inside _arun_one, which captures the typed failure into a
        ToolCallResult instead of letting it cross the batch boundary.
        """
        tool_name = action.tool_name
        tool_input = action.tool_input
        try:
            tool = self.tool_registry.get_by_name(tool_name)
        except ToolNotFoundError as exc:
            # A hallucinated tool name is a tool failure from the agent's point of view.
            raise ToolInvocationError(
                f"Tool '{tool_name}' not found.",
                tool_name=tool_name,
                kind=ToolInvocationError.Kind.TOOL_NOT_FOUND,
            ) from exc

        model = self._normalize_input(tool, tool_input)

        # Default-deny capability bag: deny tools not granted before any
        # input scan or network check runs.
        if self.security_manager is not None:
            check_cap = getattr(self.security_manager, "check_tool_capability", None)
            if callable(check_cap):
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
        # not burn the counter. Duck-typed managers omit the hooks safely.
        side_effect = getattr(tool, "side_effect", SideEffect.MUTATING)
        external_budgeted = side_effect in (
            SideEffect.EXTERNAL,
            SideEffect.EXTERNAL_READ,
        )
        if external_budgeted and self.security_manager is not None:
            check_budget = getattr(
                self.security_manager, "check_external_tool_budget", None
            )
            if callable(check_budget):
                check_budget(tool_name=tool_name)

        # The security scanner inspects strings, so scan the normalized model's
        # serialized form, which carries every field's text.
        if self.security_manager:
            try:
                serialized = model.model_dump_json()
            except Exception as exc:
                # Serializing the input is part of the scan: a field the JSON
                # encoder rejects (a lone surrogate the model emitted) is a
                # typed tool failure, not an untyped crash out of the executor.
                raise ToolInvocationError.wrap(tool_name, exc) from exc
            if not self.security_manager.validate_input(serialized):
                raise ToolInvocationError(
                    f"Input validation failed for tool '{tool_name}'.",
                    tool_name=tool_name,
                )

        self._check_network_egress(tool)

        if external_budgeted and self.security_manager is not None:
            record_call = getattr(
                self.security_manager, "record_external_tool_call", None
            )
            if callable(record_call):
                record_call()

        security_token = set_security_manager(self.security_manager)
        try:
            dispatch = self._dispatch_for(tool, tool_name)
            manager = self.security_manager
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
            # Path (and other in-tool) capability denials bubble as typed denials.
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
                else:
                    grant_kind = "path"
                    resource = str(exc)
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

        if not isinstance(result, ToolOutput):
            # A return that is not the declared output schema breaks the contract;
            # surface it as a typed failure rather than let it reach the planner.
            raise ToolInvocationError(
                f"Tool '{tool_name}' returned {type(result).__name__}, "
                f"which is not a ToolOutput.",
                tool_name=tool_name,
            )

        rendered = result.render()
        if rendered is None:
            raise ToolInvocationError(
                synthetic_tool_observation(
                    tool_name, "tool returned no rendered output", dispatched=True
                ),
                tool_name=tool_name,
                raw_output=type(result).__name__,
            )
        return self._cap_observation(rendered)

    def _dispatch_for(
        self, tool: AbstractTool, tool_name: str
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
        manager bound or none.
        """
        manager = self.security_manager
        _hold_to_class(tool, tool_name, manager)
        if manager is not None and callable(
            getattr(manager, "compute_bounds_for", None)
        ):
            decided = manager.compute_bounds_for(tool, tool_name=tool_name)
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

        Contiguous READ_ONLY or EXTERNAL_READ calls form a parallel group
        bounded by max_parallel_tools; each MUTATING or EXTERNAL call is a
        sequential barrier. Groups run in input order, so a barrier observes
        everything before it and is observed by everything after it. The
        returned list is aligned 1:1 with calls, and a failed call is a
        ToolCallResult with succeeded False rather than an exception. With
        parallel_read_only False every call is a barrier.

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
                result = await self._arun_one(action, side_effect)
        else:
            self._emit_tool_pre(action, call_index, step)
            result = await self._arun_one(action, side_effect)
        self._emit_tool_post(action, call_index, result, step)
        return result

    async def _arun_one(
        self, action: Action, side_effect: SideEffect
    ) -> ToolCallResult:
        """Run one call to a typed result, never raising across the batch boundary.

        A ToolInvocationError is captured verbatim so its subclass, tool_name,
        and schema_hint survive; any other exception is wrapped, so a sibling
        in the same gather is never cancelled by another call's failure.
        """
        try:
            observation = await self._run_to_observation(action)
            return ToolCallResult(
                tool_name=action.tool_name,
                observation=observation,
                succeeded=True,
                side_effect=side_effect,
                call_id=action.call_id,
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

    def _scheduling_side_effect(self, action: Action) -> SideEffect:
        """The side-effect class used to schedule a call.

        An unknown tool name and a tool with no side_effect attribute are both
        scheduled as MUTATING, the most conservative class, so neither runs
        concurrently. Scheduling runs before _arun_one and outside its
        capture, so nothing raises here; the not-found failure surfaces when
        _arun_one runs the call.
        """
        try:
            tool = self.tool_registry.get_by_name(action.tool_name)
        except ToolNotFoundError:
            return SideEffect.MUTATING
        return getattr(tool, "side_effect", SideEffect.MUTATING)

    def _is_parallel_safe(self, side_effect: SideEffect) -> bool:
        return side_effect in self._PARALLEL_SAFE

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

    def _check_network_egress(self, tool: AbstractTool) -> None:
        """Validate static network_egress declarations against the security manager.

        This checks the tool's declared (host, port) tuples, not runtime
        destinations derived from tool_input. Tools that connect to hosts named
        in their input must call security_manager.validate_network_egress with
        the actual target inside acall.
        """
        if self.security_manager is None:
            return
        duck_manager = not isinstance(self.security_manager, AbstractSecurityManager)
        if duck_manager:
            logger.warning(
                "security_manager %s does not inherit AbstractSecurityManager; "
                "undeclared-egress policy checks are skipped; declared targets "
                "are still validated.",
                type(self.security_manager).__name__,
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
                requires_declared = self.security_manager.requires_declared_egress()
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
        validate_egress = getattr(
            self.security_manager, "validate_network_egress", None
        )
        if not callable(validate_egress):
            logger.warning(
                "security_manager %s does not implement validate_network_egress; "
                "cannot validate declared egress for tool '%s'.",
                type(self.security_manager).__name__,
                tool.name,
            )
            self._emit_egress_denied(
                tool,
                reason="security_manager missing validate_network_egress",
            )
            raise ToolInvocationError(
                f"security_manager {type(self.security_manager).__name__} does not "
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

        A maximal contiguous run of READ_ONLY or EXTERNAL_READ calls is one
        parallel group; every other call is its own barrier. With
        parallel_read_only disabled every call is a singleton barrier.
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
        """Emit a ToolCallPostEvent for one batch member, if a bus is set."""
        if self._events is None:
            return
        self._events.emit(
            ToolCallPostEvent(
                step=step,
                tool_name=action.tool_name,
                tool_input=defensive_copy(action.tool_input),
                succeeded=result.succeeded,
                observation=result.observation,
                call_index=index,
                error=result.error,
            )
        )

    def _normalize_input(self, tool: AbstractTool, tool_input: object) -> BaseModel:
        """Turn the planner's raw tool_input into an instance of the tool's input schema.

        The planner may hand over an already-built model, a dict, or a string.
        A schema with no required fields accepts None, {}, or a blank string
        as a no-argument call. A dict is validated against the schema
        directly; one the schema rejects is refused, unless the schema is
        StringInput (a tool that parses its own payload) and the object has
        no input key, in which case the object arrives in input as JSON text.
        A blank string for a schema with a required field is refused: the
        model gave no value. Any other string is classified by
        read_tool_input_text, the classifier the text planners share: one
        JSON object with nothing after it is validated as that dict; text
        that opens as a JSON object of the tool's fields but is not one
        (text after the object, a trailing comma, an unquoted key) or that
        the decoder refuses (a repeated key, nesting too deep, a number too
        long, literal backslashes mixed with letter escapes) is refused, as
        is a rendering of the schema's own fields as field=value or field:
        value text. Any other string is wrapped into the schema's single
        text target when it has one (one field, or one required field with
        the rest defaulted). Every refusal is a ToolInputValidationError
        raised before dispatch, carrying the schema hint the model is
        coached with.
        """
        schema = tool.input_schema

        if self._has_no_required_fields(schema) and (
            tool_input is None
            or tool_input == {}
            or (isinstance(tool_input, str) and not tool_input.strip())
        ):
            return schema.model_validate({})

        try:
            if isinstance(tool_input, schema):
                return tool_input
            if isinstance(tool_input, BaseModel):
                # A model of another class is checked like the object it
                # holds, so a field the tool does not declare is refused.
                model = tool_input
                return self._object_input(
                    tool, model.model_dump(), lambda: model.model_dump_json()
                )

            if isinstance(tool_input, dict):
                return self._object_input(
                    tool, tool_input, lambda: json.dumps(tool_input)
                )

            if isinstance(tool_input, str):
                if not tool_input.strip():
                    # A schema with no required field returned above; this
                    # one needs a value the model did not give.
                    raise ToolInputValidationError(
                        f"Input for tool '{tool.name}' is empty; send a JSON "
                        "object with the fields below.",
                        tool_name=tool.name,
                        raw_output=tool_input,
                        schema_hint=render_schema_hint(schema),
                    )
                read = read_tool_input_text(tool_input, schema)
                if read.shape is ToolInputShape.OBJECT and read.obj is not None:
                    text = tool_input
                    return self._object_input(tool, read.obj, lambda: text)
                if read.shape is ToolInputShape.BROKEN_OBJECT:
                    raise ToolInputValidationError(
                        f"Input for tool '{tool.name}' is not one JSON object the "
                        f"tool can read ({read.reason}); send one complete JSON "
                        "object with the fields below and nothing after it.",
                        tool_name=tool.name,
                        raw_output=tool_input,
                        schema_hint=render_schema_hint(schema),
                    )
                if read.shape is ToolInputShape.FIELD_TEXT:
                    raise ToolInputValidationError(
                        f"Input for tool '{tool.name}' is written as field=value "
                        "text; send a JSON object with the fields below.",
                        tool_name=tool.name,
                        raw_output=tool_input,
                        schema_hint=render_schema_hint(schema),
                    )
                target = self._single_text_target(schema)
                if target is not None:
                    key = schema_wire_keys(schema)[target]
                    return schema.model_validate({key: tool_input})
                # No single target and not a JSON object: let pydantic raise a precise error.
                return schema.model_validate_json(tool_input)

            return schema.model_validate(tool_input)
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

    def _object_input(
        self, tool: AbstractTool, obj: dict, payload_text: Callable[[], str]
    ) -> BaseModel:
        """Validate a JSON object the model wrote as the tool's input.

        A payload schema (StringInput, the declaration for a tool that parses
        its own payload) takes an object without the input key as JSON text
        (payload_text gives it), since the object is the payload. Otherwise
        every key, at every level the schema describes with a model, must be
        one that level declares (schema_key_names), and no field may be
        written under two of its spellings: an undeclared key or a field
        given twice is refused, naming the dotted path, never dropped or
        picked from, so the tool runs only on what the model wrote. A level
        whose model accepts undeclared keys (accepts_undeclared_keys) takes
        them; its tool decides on them. Raises ValidationError, or
        ToolInputValidationError for a refused key, for _normalize_input to
        report.
        """
        schema = tool.input_schema
        if is_payload_schema(schema) and "input" not in obj:
            return schema.model_validate({"input": payload_text()})
        undeclared: List[str] = []
        repeated: List[str] = []
        _check_keys(schema, obj, "", undeclared, repeated)
        if undeclared or repeated:
            problems = []
            if undeclared:
                problems.append(
                    f"has keys the tool does not declare: {_listed(undeclared)}"
                )
            if repeated:
                problems.append(
                    f"gives one field under two spellings: {_listed(repeated)}"
                )
            raise ToolInputValidationError(
                f"Input for tool '{tool.name}' {'; and '.join(problems)}; send each "
                "field below once, under one of its keys.",
                tool_name=tool.name,
                raw_output=json.dumps(obj, default=str),
                schema_hint=render_schema_hint(schema),
            )
        return schema.model_validate(obj)

    @staticmethod
    def _single_text_target(schema: type) -> Optional[str]:
        """The field name a bare string should be wrapped into, or None.

        A schema with exactly one field, or exactly one required field with
        the rest defaulted, has an unambiguous home for free text. Several
        required fields do not.
        """
        fields = schema.model_fields
        if len(fields) == 1:
            return next(iter(fields))
        required = [name for name, field in fields.items() if field.is_required()]
        if len(required) == 1:
            return required[0]
        return None

    @staticmethod
    def _has_no_required_fields(schema: type) -> bool:
        """Whether every field on schema has a default, so an empty dict satisfies it."""
        return not any(field.is_required() for field in schema.model_fields.values())
