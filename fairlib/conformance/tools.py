# <NOT_REVIEWED>
# fairlib/conformance/tools.py
"""The tool conformance suite.

Each check gets a fresh tool from the case and holds it to what AbstractTool
states. A check that runs the tool dispatches it through the concrete owners,
ToolRegistry and ToolExecutor, the way an agent does, and reads what the
executor hands back. How the executor runs the tool is the executor's own
answer, ToolExecutor.route_for: a tool it runs in a child is checked through
its child, and a route that cannot run on this host leaves the checks that
run the tool not observed, with the executor's reason. The typed-failure
check alone calls acall itself for a tool that runs in the agent's process,
since the executor wraps a raw failure and only the tool's own raise tells
which it was.

A check that runs the tool needs the case's example_input, and is not
observed without it, so a tool that needs a live service still gets its
declaration checked. Every read of the tool's own code runs off the loop
under the case's bound.

On the sandbox route the suite holds what it can see, since a tool reaching
a workspace only through its context cannot be proved: every context acall
gets holds a ManagedWorkspace, and every run on the case's workspace emits
one BoundedRunEvent. What a tool's body prints in fairlib's child lands on
the run's stderr, and no check reads a separate stdout there.

The rows that hold the executor with the suite's own tools read the same
for every case, and still run once per case, since the runner runs each row
for a case and keeps nothing from one case to the next.
"""

from __future__ import annotations

import asyncio
import copy
import inspect
import json
import os
import sys
import uuid
from contextvars import ContextVar
from dataclasses import dataclass
from pathlib import Path
from typing import (
    Any,
    Awaitable,
    Callable,
    Dict,
    FrozenSet,
    List,
    Mapping,
    Optional,
    Sequence,
    Set,
    Tuple,
    Type,
    cast,
    get_args,
)

from pydantic import BaseModel, ValidationError
from pydantic_core.core_schema import ErrorType

from fairlib.conformance._report import (
    CheckStatus,
    ConformanceFinding,
    failed,
    not_applicable,
    not_observed,
    passed,
)
from fairlib.conformance._runner import (
    RUNS_WITH_PARTNERS,
    Asker,
    Check,
    ConformanceCase,
    Delegates,
    Echo,
    Suite,
    Wrong,
    bind_takes_a_bus_and_none,
    body_check,
    bound,
    failure_text,
    failure_words,
    members_cooperate,
    started_call,
    touch,
)
from fairlib.conformance._with_partners import (
    ANSWERS,
    calls,
    missed,
    runs_with_partners,
)
from fairlib.conformance.partners import (
    MinimalToolSource,
    MinimalWorkspace,
    ScriptedAdapter,
)
from fairlib.core.bounded_request import bounded_tool_request
from fairlib.core.chat_model import ChatModel
from fairlib.core.errors import (
    CapabilityDeniedError,
    ConfigurationError,
    InputRequired,
    SandboxUnavailableError,
    ToolInputValidationError,
    ToolInvocationError,
)
from fairlib.core.event_bus import AgentEventBus
from fairlib.core.events import BoundedRunEvent, ToolCallPostEvent
from fairlib.core.interfaces.authorizer import Authorizer
from fairlib.core.interfaces.tools import AbstractTool
from fairlib.core.interfaces.workspace import AbstractWorkspace
from fairlib.core.limits import (
    bounded,
    exact_isinstance,
    exact_str,
    exception_text,
    exception_type_name,
    type_name,
)
from fairlib.core.managed_workspace import ManagedWorkspace, granted_path_refusal
from fairlib.core.message import FINAL_ANSWER_TOOL, Action
from fairlib.core.prompts.builders import PromptBuilder
from fairlib.core.prompts.schema_render import (
    render_schema_example,
    render_schema_fields,
)
from fairlib.core.sandbox import (
    IsolationLevel,
    JsonValue,
    ToolRoute,
    ToolRouteKind,
    is_json_value,
)
from fairlib.core.security_context import (
    current_security_manager,
    security_manager_scope,
)
from fairlib.core.security_manager import SecurityManager
from fairlib.core.session_records import CallResume, InputRequest, InputResponse
from fairlib.core.tool_declarations import (
    declaration_refusal,
    declares_network_reach,
    exec_isolation_of,
    is_verified_no_agent_side_egress,
    output_taint_of,
    tool_name_refusal,
    validate_network_egress_declaration,
    validate_tool_input_schema,
    validate_tool_name,
)
from fairlib.core.tool_executor import (
    OBSERVATION_TRUNCATION_MARKER,
    ToolExecutor,
    check_wiring,
)
from fairlib.core.tool_input_schema import (
    input_json_schema,
    input_schema_keys,
    input_schema_required,
    input_wire_dump,
    validate_tool_input,
)
from fairlib.core.tool_registry import ToolRegistry
from fairlib.core.types import (
    SideEffect,
    Taint,
    ToolCallContext,
    ToolCallResult,
    ToolOutput,
    ToolRunContext,
)

_SNIPPET_CHARS = 80


@dataclass(frozen=True, kw_only=True)
class ToolCase(ConformanceCase[AbstractTool]):
    """A tool to check.

    make returns a fresh, fully built tool. The checks that run it dispatch
    it up to ten times per report (the example six to nine times, the
    failing input once), so both inputs must be safe to repeat; a tool that
    spends money, sends mail, or actuates a device needs inputs that do
    none of that.

    Attributes:
        example_input: An input the tool's call succeeds on, as a planner
            sends it: a dict under the schema's wire keys, or an instance of
            the tool's input_schema. None leaves the checks that run the
            tool not observed.
        expected_fragment: Text the observation of example_input must
            contain; None leaves that out.
        failing_input: An input the tool must refuse with a
            ToolInvocationError. None leaves the typed-failure check not
            observed.
        watched_root: A directory a READ_ONLY or EXTERNAL_READ call must
            leave unchanged. None leaves out the filesystem part of the
            side-effect check. The walk is linear in the tree and runs twice
            per check.
        reset: Called before every call of the tool, so a MUTATING tool
            whose example can only be applied once (an edit that consumes
            its target) finds the state the example expects. None for a
            tool whose example can be repeated; a tool whose state is
            run-scoped needs none, since every call starts a run. The hook
            is the case's own code: it runs on a worker thread, outside
            timeout_seconds, and a hook that raises is reported as the
            case's fault, not the tool's.
        security_manager: The manager the executor that dispatches the tool
            holds, so its route, its bounds and its driver are this
            manager's; None for the one bound where the suite runs, or none.
            For one dispatch the suite watches this manager's workspace,
            shadowing its exec on the instance and restoring it after, and
            counts the events on a copy of the manager that publishes on the
            suite's own bus; the manager itself is never rebound.
        parallel_inputs: Two or more inputs, each safe to repeat, whose
            observations differ from one another. A READ_ONLY or
            EXTERNAL_READ tool, which the executor runs at once with the
            calls beside it, gets them in one batch of one instance, and
            each observation is held to the one its input gives alone.
            Empty leaves that check not observed.
    """

    example_input: object = None
    expected_fragment: Optional[str] = None
    failing_input: object = None
    parallel_inputs: Tuple[object, ...] = ()
    watched_root: Optional[Path] = None
    reset: Optional[Callable[[], None]] = None
    security_manager: Optional[SecurityManager] = None


class _ResetHookError(ConfigurationError):
    """A case's reset hook raised: the case is at fault, not the tool."""


class _NoInput(BaseModel):
    """The empty input the construction check hands bounded_tool_request.

    The request only carries the input across; the check is about the
    tool's class and construction, so no example is needed.
    """


def _name_of(tool: AbstractTool) -> str:
    """The tool's name as an exact str, or tool when it holds none."""
    name = tool.name
    return exact_str(name) if exact_isinstance(name, str) else "tool"


def _payload(example: object) -> object:
    """An input as a planner hands it to the executor: a model as its wire dump."""
    if example is None:
        return {}
    if exact_isinstance(example, BaseModel):
        return input_wire_dump(example)
    return example


def _context_without_a_backend(tool: AbstractTool) -> ToolCallContext:
    """A call's context whose driver holds no backend, as inside a bounded child."""
    return ToolCallContext(
        uuid.uuid4().hex,
        uuid.uuid4().hex,
        ManagedWorkspace(None, tool),
        None,
        Taint.UNKNOWN,
        (),
        None,
    )


def _route_now(tool: AbstractTool, manager: Optional[SecurityManager]) -> ToolRoute:
    """How an executor holding only the tool, and manager, runs it.

    Raises:
        ConfigurationError: The registry refuses the tool.
    """
    registry = ToolRegistry()
    registry.register_tool(tool)
    return ToolExecutor(registry, manager).route_for(_name_of(tool))


async def _route(case: ToolCase, tool: AbstractTool) -> ToolRoute:
    """The case's route, as the rows that dispatch the tool read it.

    A route the case's manager refuses for a level its workspace does not reach
    is the route with no manager, the refusal its reason, so those rows are not
    observed.
    """
    manager = case.security_manager
    route = await touch(case, lambda: _route_now(tool, manager))
    if manager is not None and route.kind is ToolRouteKind.REFUSED:
        try:
            await touch(case, lambda: check_wiring(tool, _name_of(tool), manager))
        except SandboxUnavailableError:
            return ToolRoute(_route_now(tool, None).kind, route.reason)
    return route


def _unreached(route: ToolRoute) -> str:
    """Why the tool cannot run on this host, or empty when it can or is refused."""
    if route.kind is ToolRouteKind.REFUSED or not route.reason:
        return ""
    return (
        f"{route.reason} Pass the case security_manager= a manager that reaches "
        "that level."
    )


# Each declaration registration checks, in its order, and the row that holds a
# tool to it.
_DECLARATION_ROWS = (
    ("name", "name"),
    ("description", "description"),
    ("input_schema", "input_schema"),
    ("output_schema", "output_schema"),
    ("side_effect", "side_effect"),
    ("reaches_network", "network_declaration"),
    ("isolation", "isolation_declaration"),
    ("exec_isolation", "exec_isolation"),
    ("reads_host", "reads_host"),
    ("executables", "executables"),
    ("path_grants", "path_grants_well_formed"),
    ("output_taint", "output_taint"),
    ("output_media", "output_media"),
)


def _egress_declaration(tool: AbstractTool) -> None:
    validate_network_egress_declaration(tool.network_egress, tool_name=tool.name)


def _refusing_row(tool: AbstractTool) -> str:
    """The row whose rule refuses the tool, or empty when none of them does.

    Registration checks the declarations first, then the name, the input
    schema and the egress declaration, so the first of those that refuses
    names the row.
    """
    for member, row in _DECLARATION_ROWS:
        if declaration_refusal(tool, member) is not None:
            return row
    for row, check in (
        ("name", validate_tool_name),
        ("input_schema", validate_tool_input_schema),
        ("network_declaration", _egress_declaration),
    ):
        try:
            check(tool)
        except ConfigurationError:
            return row
    return ""


def _registration_blocker(tool: AbstractTool) -> str:
    """Why a check that registers the tool cannot observe it, or empty when it can.

    A tool registration refuses fails the row of that rule alone, and every
    check that needs the tool registered is not observed, naming the row. A
    refusal no row checks is stated in the registry's own words.
    """
    try:
        ToolRegistry().register_tool(tool)
    except ConfigurationError as exc:
        refusal = exc
    else:
        return ""
    row = _refusing_row(tool)
    if row:
        return f"the {row} row fails, so registration refuses the tool"
    return f"registration refuses the tool: {exception_text(refusal)}"


def _dispatch_blocker(case: ToolCase, tool: AbstractTool) -> str:
    """Why a check that dispatches the tool cannot observe it, or empty when it can."""
    blocked = _registration_blocker(tool)
    if blocked:
        return blocked
    if _check_acall_signature(case, tool).status is CheckStatus.FAILED:
        return "the acall_signature row fails, so the executor cannot call acall"
    return ""


async def _blocked(case: ToolCase, tool: AbstractTool) -> str:
    return await touch(case, lambda: _dispatch_blocker(case, tool))


async def _reset(case: ToolCase) -> None:
    """Run the case's reset hook on a worker thread, outside the bound."""
    hook = case.reset
    if hook is None:
        return
    try:
        await asyncio.to_thread(hook)
    except Exception as exc:
        raise _ResetHookError(
            f"reset hook raised {exception_type_name(exc)}: {exception_text(exc)}"
        ) from exc


async def _batch(
    case: ToolCase,
    tool: AbstractTool,
    inputs: Sequence[object],
    *,
    cap: int = 0,
    through_source: bool = False,
    manager: Optional[SecurityManager] = None,
) -> List[ToolCallResult]:
    """One batch of calls of the tool in a run of its own, through an executor holding only it.

    The registry holds the tool itself, or a source that lists it when
    through_source is True; cap 0 leaves the observation uncapped. The
    executor runs the calls of a READ_ONLY or EXTERNAL_READ tool all at once.
    The executor holds manager when one is given, and the case's otherwise.
    """

    def built() -> Tuple[ToolExecutor, str]:
        registry = ToolRegistry()
        if through_source:
            registry.add_source(MinimalToolSource((tool,)))
        else:
            registry.register_tool(tool)
        executor = ToolExecutor(
            registry,
            case.security_manager if manager is None else manager,
            max_observation_chars=cap,
            parallel_read_only=True,
            max_parallel_tools=max(1, len(inputs)),
        )
        return executor, _name_of(tool)

    executor, name = await touch(case, built)
    actions = [Action(tool_name=name, tool_input=given) for given in inputs]

    async def in_a_run() -> List[ToolCallResult]:
        async with executor.run():
            return await executor.aexecute_batch(actions)

    return await bound(case, in_a_run())


async def _dispatched(
    case: ToolCase,
    tool: AbstractTool,
    tool_input: object,
    *,
    cap: int = 0,
    through_source: bool = False,
    manager: Optional[SecurityManager] = None,
) -> ToolCallResult:
    """One dispatch of the tool in a run of its own (_batch)."""
    (result,) = await _batch(
        case,
        tool,
        (tool_input,),
        cap=cap,
        through_source=through_source,
        manager=manager,
    )
    return result


async def _observed(case: ToolCase, tool: AbstractTool, tool_input: object) -> str:
    """The observation of one successful dispatch, after the reset hook.

    Raises:
        ToolInvocationError: The dispatch failed; it is the executor's error.
    """
    await _reset(case)
    result = await _dispatched(case, tool, tool_input)
    if result.error is not None:
        raise result.error
    return exact_str(result.observation)


async def _called(case: ToolCase, tool: AbstractTool, model: BaseModel) -> object:
    """One call of acall as a dispatch makes it, after the reset hook.

    The tool starts a run first, the case's manager is bound around the call,
    and the call holds the driver that manager builds for the tool.
    """
    await _reset(case)
    manager = case.security_manager
    run_id = uuid.uuid4().hex

    def built() -> ToolCallContext:
        name = _name_of(tool)
        workspace = (
            ManagedWorkspace(None, tool, tool_name=name)
            if manager is None
            else manager.workspace_for(tool, tool_name=name)
        )
        return ToolCallContext(
            run_id, uuid.uuid4().hex, workspace, manager, Taint.UNKNOWN, (), None
        )

    context = await touch(case, built)

    async def call() -> object:
        await tool.on_run_start(ToolRunContext(run_id=run_id))
        if manager is None:
            return await tool.acall(model, context)
        with security_manager_scope(manager):
            return await tool.acall(model, context)

    return await bound(case, call())


def _case_input_error(tool: AbstractTool, given: object, field: str) -> str:
    """Detail text when a case hands the tool another model; empty when the input fits."""
    schema = tool.input_schema
    if exact_isinstance(given, BaseModel) and inspect.isclass(schema):
        if issubclass(schema, BaseModel) and not exact_isinstance(given, schema):
            return (
                f"case error: {field} is {type_name(given)}, "
                f"not the tool's input_schema {schema.__name__}"
            )
    return ""


async def _dispatch_failure(case: ToolCase, error: BaseException, field: str) -> str:
    """The finding text for a dispatch that failed; an input the schema refuses is the case's."""
    shown = await failure_text(case, error)
    if exact_isinstance(error, ToolInputValidationError):
        return f"case error: {field} is refused by the tool's input_schema: {shown}"
    return f"the dispatch raised {shown}"


def _typed_error_names() -> FrozenSet[str]:
    """The names of ToolInvocationError and every subclass loaded here.

    A failure raised in a child crosses back as its type's name, so the
    typed-failure check reads the name against these.
    """
    names: Set[str] = set()
    pending: List[Type[BaseException]] = [ToolInvocationError]
    while pending:
        cls = pending.pop()
        if cls.__name__ in names:
            continue
        names.add(cls.__name__)
        pending.extend(cls.__subclasses__())
    return frozenset(names)


# The declared contract.


def _check_name(case: ToolCase, tool: AbstractTool) -> ConformanceFinding:
    name = getattr(tool, "name", None)
    if not exact_isinstance(name, str):
        return failed("name", "name must be a non-empty str")
    name = exact_str(name)
    if not name.strip():
        return failed("name", "name must be a non-empty str")
    # The registry reserves final_answer in any letter case.
    if name.strip().lower() == FINAL_ANSWER_TOOL:
        return failed("name", f"{name!r} is the planner's reserved sentinel")
    # The registry's name rule: one line, no surrounding whitespace and no
    # lone surrogate. Whitespace inside a name passes, as the registry allows
    # it.
    reason = tool_name_refusal(name)
    if reason is not None:
        return failed("name", f"name {name!r} is refused: {reason}")
    return passed("name", name)


def _check_description(case: ToolCase, tool: AbstractTool) -> ConformanceFinding:
    description = getattr(tool, "description", None)
    if not exact_isinstance(description, str) or not exact_str(description).strip():
        return failed("description", "description must be a non-empty str")
    return passed("description", f"{len(exact_str(description))} chars")


def _check_input_schema(case: ToolCase, tool: AbstractTool) -> ConformanceFinding:
    schema = getattr(tool, "input_schema", None)
    if not (inspect.isclass(schema) and issubclass(schema, BaseModel)):
        return failed(
            "input_schema", "input_schema must be a pydantic BaseModel subclass"
        )
    # The registry refuses a schema with no input JSON Schema; the check
    # asks the same question, in the same words.
    try:
        input_json_schema(schema)
    except ConfigurationError as exc:
        return failed("input_schema", exception_text(exc))
    # Pydantic's required set, named by the key validation reads each field
    # under (input_schema_required): one validation of an empty payload
    # observes every required field at once, keeping the probe linear in a
    # schema the tool under test declared. The grammar makes each field one
    # key and refuses validators that run before fields are read, so a
    # required field's missing error is at that key exactly when nothing
    # filled it.
    required = input_schema_required(schema)
    if required:
        try:
            schema.model_validate({}, extra="forbid")
        except ValidationError as exc:
            missing: Set[object] = {
                error["loc"][0]
                for error in exc.errors(include_input=False, include_url=False)
                if error.get("type") == "missing" and len(error.get("loc", ())) == 1
            }
            unenforced = [key for key in required if key not in missing]
            if unenforced:
                return failed(
                    "input_schema",
                    f"required field {unenforced[0]!r} is not enforced: "
                    "a payload without it raises no missing error for it",
                )
        else:
            return failed(
                "input_schema",
                f"required field {required[0]!r} is not enforced: "
                "a payload without it validated",
            )
    detail = f"{schema.__name__}, {len(required)} required field(s)"
    return passed("input_schema", detail)


# The key the undeclared-key check adds; no schema declares it, since a
# field's key is an identifier or its alias, and the check reports a schema
# that does as not observed.
_UNDECLARED_PROBE_KEY = "conformance probe: undeclared key"


def _check_undeclared_key(case: ToolCase, tool: AbstractTool) -> ConformanceFinding:
    """An input holding a key the schema does not declare is refused before the tool runs, naming the key."""
    check = "undeclared_key_refused"
    schema = getattr(tool, "input_schema", None)
    if not (inspect.isclass(schema) and issubclass(schema, BaseModel)):
        return failed(check, "input_schema must be a pydantic BaseModel subclass")
    try:
        declared = input_json_schema(schema)
    except ConfigurationError as exc:
        return failed(check, exception_text(exc))
    if declared.get("additionalProperties") is not False:
        return not_applicable(
            check, "the input declares extra='allow'; the tool decides on other keys"
        )
    if _UNDECLARED_PROBE_KEY in input_schema_keys(schema):
        return not_observed(check, "the input declares the probe's key")
    try:
        base = _payload(case.example_input)
    except ConfigurationError as exc:
        return failed(check, f"example_input cannot be dumped: {exception_text(exc)}")
    payload = (
        {**base, _UNDECLARED_PROBE_KEY: 1}
        if exact_isinstance(base, dict)
        else {_UNDECLARED_PROBE_KEY: 1}
    )
    name = getattr(tool, "name", "tool")
    tool_name = exact_str(name) if exact_isinstance(name, str) else "tool"
    try:
        validate_tool_input(schema, payload, tool_name=tool_name)
    except ToolInputValidationError as exc:
        if repr(_UNDECLARED_PROBE_KEY) in exception_text(exc):
            return passed(check, "refused before dispatch, naming the key")
        return failed(
            check,
            "refused, but not for the undeclared key: "
            f"{bounded(exception_text(exc), _SNIPPET_CHARS)}",
        )
    return failed(check, "an input holding an undeclared key validated")


def _check_output_schema(case: ToolCase, tool: AbstractTool) -> ConformanceFinding:
    schema = getattr(tool, "output_schema", None)
    if not (inspect.isclass(schema) and issubclass(schema, ToolOutput)):
        return failed("output_schema", "output_schema must be a ToolOutput subclass")
    return passed("output_schema", schema.__name__)


def _check_side_effect(case: ToolCase, tool: AbstractTool) -> ConformanceFinding:
    side_effect = getattr(tool, "side_effect", None)
    if not exact_isinstance(side_effect, SideEffect):
        return failed(
            "side_effect",
            f"side_effect must be a SideEffect member, got {side_effect!r}",
        )
    return passed("side_effect", side_effect.value)


def _check_capability(case: ToolCase, tool: AbstractTool) -> ConformanceFinding:
    capability = getattr(tool, "required_capability", None)
    if capability is None:
        return passed("required_capability", "none declared")
    if not exact_isinstance(capability, str) or not exact_str(capability).strip():
        return failed(
            "required_capability",
            "required_capability must be None or a non-empty str",
        )
    return passed("required_capability", exact_str(capability))


def _check_network_declaration(
    case: ToolCase, tool: AbstractTool
) -> ConformanceFinding:
    check = "network_declaration"
    refusal = declaration_refusal(tool, "reaches_network")
    if refusal is not None:
        return failed(check, exception_text(refusal))
    reaches = tool.reaches_network
    egress = getattr(tool, "network_egress", None)
    try:
        validate_network_egress_declaration(egress, tool_name=_name_of(tool))
    except ConfigurationError as exc:
        return failed(check, exception_text(exc))
    verified_none = is_verified_no_agent_side_egress(egress)
    if reaches and verified_none:
        return failed(
            check,
            "reaches_network is True but network_egress says verified no agent-side egress",
        )
    if verified_none:
        return passed(check, "verified no agent-side egress")
    if reaches:
        detail = "reaches the network; " + (
            "targets come from input"
            if egress is None
            else f"{len(egress)} declared target(s)"
        )
        return passed(check, detail)
    return passed(check, "no network")


def _check_isolation_declaration(
    case: ToolCase, tool: AbstractTool
) -> ConformanceFinding:
    check = "isolation_declaration"
    refusal = declaration_refusal(tool, "isolation")
    if refusal is not None:
        return failed(check, exception_text(refusal))
    # The network predicate and the route read a tool registration has checked.
    blocked = _registration_blocker(tool)
    if blocked:
        return not_observed(check, blocked)
    isolation = tool.isolation
    if isolation is not None and declares_network_reach(tool):
        return failed(
            check,
            "a tool that reaches the network cannot declare an isolation level: the "
            "bounded child holds no egress allowlist to validate it against",
        )
    # The executor's own answer, with no manager of its own: the class rule
    # and the wiring check refuse here what no manager could change.
    route = _route_now(tool, None)
    if route.kind is ToolRouteKind.REFUSED:
        return failed(check, route.reason)
    construct = getattr(tool, "bounded_construction", None)
    if not callable(construct):
        return failed(check, "bounded_construction must be a method")
    try:
        construction = construct()
    except Exception as exc:
        return failed(check, f"bounded_construction raised {failure_words(exc)}")
    if not isinstance(construction, Mapping) or not all(
        exact_isinstance(key, str) and is_json_value(value)
        for key, value in construction.items()
    ):
        return failed(
            check, "bounded_construction must return a mapping of str to JSON"
        )
    if isolation is None:
        return passed(check, "in-process")
    return passed(
        check, f"{isolation.value}; {len(construction)} construction argument(s)"
    )


def _check_executables(case: ToolCase, tool: AbstractTool) -> ConformanceFinding:
    """The host programs a tool declares are bare names, and only an isolated tool declares any.

    A tool is isolated when it declares isolation, or its class declares
    exec_isolation, as IsolationLevel.ISOLATED. Each name is a bare program
    name; whether it resolves is the workspace's to answer when a run starts.
    """
    check = "executables"
    refusal = declaration_refusal(tool, "executables")
    if refusal is not None:
        return failed(check, exception_text(refusal))
    declared = tool.executables
    if not declared:
        return passed(check, "none declared")
    blocked = _registration_blocker(tool)
    if blocked:
        return not_observed(check, blocked)
    isolated = IsolationLevel.ISOLATED
    if tool.isolation is not isolated and exec_isolation_of(tool) is not isolated:
        return failed(
            check,
            "executables are honored at the isolated level only; declare isolation "
            "or exec_isolation = IsolationLevel.ISOLATED, or remove them",
        )
    return passed(check, f"{len(declared)} bare program name(s)")


def _check_exec_isolation(case: ToolCase, tool: AbstractTool) -> ConformanceFinding:
    """exec_isolation is an IsolationLevel or None, as registration requires."""
    check = "exec_isolation"
    refusal = declaration_refusal(tool, "exec_isolation")
    if refusal is not None:
        return failed(check, exception_text(refusal))
    level = exec_isolation_of(tool)
    if level is None:
        return passed(check, "none declared: acall runs no command")
    return passed(check, f"its commands run at the {level.value} level")


def _check_reads_host(case: ToolCase, tool: AbstractTool) -> ConformanceFinding:
    """reads_host is a bool, as registration requires."""
    check = "reads_host"
    refusal = declaration_refusal(tool, "reads_host")
    if refusal is not None:
        return failed(check, exception_text(refusal))
    if tool.reads_host:
        return passed(
            check, "reads this host's files: runs only where fairlib is inside"
        )
    return passed(check, "reads no host file itself")


def _check_output_taint(case: ToolCase, tool: AbstractTool) -> ConformanceFinding:
    """output_taint is a Taint its class declares, as registration requires."""
    check = "output_taint"
    refusal = declaration_refusal(tool, "output_taint")
    if refusal is not None:
        return failed(check, exception_text(refusal))
    taint = output_taint_of(tool)
    if taint is Taint.UNTRUSTED:
        return passed(check, "untrusted: its results may hold text from outside")
    return passed(check, f"{taint.value}: declared on its class")


def _check_output_media(case: ToolCase, tool: AbstractTool) -> ConformanceFinding:
    """output_media is a frozenset of non-empty str, as registration requires."""
    check = "output_media"
    refusal = declaration_refusal(tool, "output_media")
    if refusal is not None:
        return failed(check, exception_text(refusal))
    declared = ", ".join(sorted(tool.output_media))
    return passed(check, f"declares {declared}" if declared else "declares no media")


def _check_path_grants(case: ToolCase, tool: AbstractTool) -> ConformanceFinding:
    """The host paths a tool declares are a PathGrants an isolated child may be given.

    Each declared path exists here, is not one an isolated child is never
    granted (the filesystem root, the interpreter, the fairlib package),
    and only a MUTATING tool declares a write path. The declaration is
    honored at the isolated level only; a tool that runs in-process by
    default may still declare its paths for an instance raised to it.
    """
    check = "path_grants_well_formed"
    refusal = declaration_refusal(tool, "path_grants")
    if refusal is not None:
        return failed(check, exception_text(refusal))
    declared = tool.path_grants
    if declared is None:
        return passed(check, "none declared")
    paths = (*declared.read, *declared.write)
    if not paths:
        return passed(check, "none declared")
    if declared.write and getattr(tool, "side_effect", None) is not (
        SideEffect.MUTATING
    ):
        return failed(
            check,
            "a tool that declares a write path is SideEffect.MUTATING; declare "
            "the path read, or the tool MUTATING",
        )
    for path in paths:
        if not os.path.exists(path):
            return failed(check, f"the declared path {path} does not exist")
    if sys.platform.startswith("linux"):
        for path in paths:
            refusal = granted_path_refusal(
                path, directory=os.path.isdir(path), writes=path in declared.write
            )
            if refusal is not None:
                return failed(
                    check,
                    f"the declared path {path} is one an isolated child is never "
                    f"granted: {refusal}",
                )
    return passed(check, f"{len(paths)} path(s) declared, honored when isolated")


def _check_child_construction(case: ToolCase, tool: AbstractTool) -> ConformanceFinding:
    """A tool that runs in a child can be rebuilt there before any child starts.

    The check is the dispatch's own pre-spawn refusal, bounded_tool_request:
    an importable module-level class, and bounded_construction() supplying
    every constructor parameter that has no default. It runs for a tool
    that declares an isolation level, on itself or its class, and for one
    the executor routes to a child (ToolExecutor.route_for: a tool named
    under limits.compute.tools, or one the case manager's compute_bounds_for
    bounds). A tool routed in-process or through its driver is never
    rebuilt and passes as in-process; a refused route fails with its
    reason, since whether the tool runs in a child is unknown.
    """
    check = "child_construction"
    blocked = _registration_blocker(tool)
    if blocked:
        return not_observed(check, blocked)
    if tool.isolation is None:
        route = _route_now(tool, case.security_manager)
        if route.kind is ToolRouteKind.REFUSED:
            return failed(
                check,
                f"{route.reason}; whether the tool runs in a child is unknown",
            )
        if route.kind is not ToolRouteKind.CHILD:
            return passed(check, "in-process: not rebuilt in a child")
    try:
        request = bounded_tool_request(
            tool, _NoInput(), _context_without_a_backend(tool)
        )
    except ConfigurationError as exc:
        return failed(check, exception_text(exc))
    except Exception as exc:
        return failed(check, f"bounded_tool_request raised {failure_words(exc)}")
    construction = request.get("construction")
    count = len(construction) if isinstance(construction, Mapping) else 0
    return passed(check, f"rebuilt in its child from {count} construction argument(s)")


def _check_catalog_from_schema(
    case: ToolCase, tool: AbstractTool
) -> ConformanceFinding:
    check = "catalog_from_schema"
    blocked = _registration_blocker(tool)
    if blocked:
        return not_observed(check, blocked)
    registry = ToolRegistry()
    registry.register_tool(tool)
    builder = PromptBuilder()
    try:
        builder.add_tool_registry(registry)
        catalog = builder.render_tool_catalog()
        entries = [
            item.render()
            for item in builder.tool_instructions
            if getattr(item, "name", None) == tool.name
        ]
    except Exception as exc:
        return failed(check, f"catalog render raised {failure_words(exc)}")
    if not entries:
        return failed(check, f"catalog entry for {tool.name!r} missing")
    entry = entries[0]
    if entry not in catalog:
        return failed(check, "the tool's catalog entry is not in the rendered catalog")
    # The renderer owns the field-line format: the entry must hold its lines
    # for this schema whole, in order, each naming the field's wire key.
    field_lines = render_schema_fields(tool.input_schema).splitlines()
    entry_lines = entry.splitlines()
    width = len(field_lines)
    if not any(
        entry_lines[start : start + width] == field_lines
        for start in range(len(entry_lines) - width + 1)
    ):
        return failed(
            check, "the schema's field lines are absent from the catalog entry"
        )
    # The entry's example input is what a model copies: sent as text, it
    # must convert and validate with no refusal, except at a placeholder,
    # the bracketed slot the model fills in, which a typed or constrained
    # leaf (a date, a UUID, a pattern, a length) refuses as written. A
    # refusal by the tool's own validator is a real one.
    keys = list(input_schema_keys(tool.input_schema))
    if keys:
        example = render_schema_example(tool.input_schema)
        try:
            validate_tool_input(tool.input_schema, example, tool_name=tool.name)
        except ToolInvocationError as exc:
            if _placeholder_refusals(tool.input_schema, example) is None:
                return failed(
                    check,
                    f"the catalog's example input {example} is refused: "
                    f"{failure_words(exc)}",
                )
    return passed(check, f"{len(keys)} field(s) rendered from the schema: {keys}")


# The error types pydantic's own type and constraint checks raise; a
# validator's own refusal is value_error, assertion_error or a custom type.
_LEAF_CHECK_ERRORS = frozenset(get_args(ErrorType)) - {"value_error", "assertion_error"}


def _is_placeholder(value: object) -> bool:
    """Whether value is the bracketed slot text an example input writes for a value to fill in."""
    if not exact_isinstance(value, str):
        return False
    text = exact_str(value)
    return len(text) > 2 and text.startswith("[") and text.endswith("]")


def _placeholder_refusals(schema: type[BaseModel], example: str) -> Optional[list[str]]:
    """The paths of an example input's refused placeholders, or None when anything else is refused.

    Each validation error is followed from the example's top level along
    its location; it is a placeholder refusal when pydantic's own type or
    constraint check raised it and the value it reaches is the bracketed
    slot text. An error a validator raised (value_error, assertion_error or
    a custom error type), any other error, or an example that validates
    here, is a real refusal.
    """
    data = json.loads(example)
    try:
        schema.model_validate(data)
    except ValidationError as exc:
        errors = exc.errors(include_input=False, include_url=False)
    else:
        return None
    found: list[str] = []
    for error in errors:
        if error.get("type") not in _LEAF_CHECK_ERRORS:
            return None
        value: object = data
        path: list[str] = []
        for step in error.get("loc", ()):
            if exact_isinstance(value, dict) and step in value:
                value = value[step]
            elif exact_isinstance(value, list) and exact_isinstance(step, int):
                if not 0 <= step < len(value):
                    return None
                value = value[step]
            else:
                break
            path.append(str(step))
        if not _is_placeholder(value):
            return None
        found.append(".".join(path))
    return found or None


def _check_acall_signature(case: ToolCase, tool: AbstractTool) -> ConformanceFinding:
    """acall takes the validated input and the call's context, as the executor calls it."""
    check = "acall_signature"
    try:
        signature = inspect.signature(tool.acall)
    except (TypeError, ValueError):
        return not_observed(check, "the signature of acall cannot be read")
    try:
        signature.bind(None, None)
    except TypeError:
        return failed(
            check,
            f"acall{signature} cannot take (tool_input, context); the executor "
            "calls acall(tool_input, context), so every dispatch fails with "
            "ToolInvocationError",
        )
    return passed(check, f"acall{signature}")


# The tool on its example input.


async def _check_on_run_start(case: ToolCase, tool: AbstractTool) -> ConformanceFinding:
    """on_run_start is the tool's run boundary: an async call that returns None."""
    check = "on_run_start"
    context = ToolRunContext(run_id=uuid.uuid4().hex)
    started = await started_call(case, lambda: tool.on_run_start(context))
    if started is None:
        return failed(
            check,
            "on_run_start gave nothing to await; it is an async method, awaited "
            "once per tool instance per run id",
        )
    answer = await bound(case, started)
    if answer is not None:
        return failed(
            check, f"on_run_start answered {type_name(answer)}; it returns None"
        )
    return passed(check, "on_run_start gave an awaitable that answered None")


async def _unrun(
    case: ToolCase, tool: AbstractTool, check: str
) -> Optional[ConformanceFinding]:
    """Why check cannot run the example, as its finding, or None when it can."""
    blocked = await _blocked(case, tool)
    if blocked:
        return not_observed(check, blocked)
    given = case.example_input
    if given is None:
        return not_observed(check, "no example_input")
    problem = await touch(case, lambda: _case_input_error(tool, given, "example_input"))
    if problem:
        return failed(check, problem)
    reason = _unreached(await _route(case, tool))
    return not_observed(check, reason) if reason else None


async def _check_runs_with_partners(
    case: ToolCase, tool: AbstractTool
) -> ConformanceFinding:
    """The example called by the model of a run, under a copy of the case's manager.

    The agent binds the copy to its bus, so the case's manager is never
    rebound. A manager that does not grant the run's model leaves it not
    observed.
    """
    unrun = await _unrun(case, tool, RUNS_WITH_PARTNERS)
    if unrun is not None:
        return unrun
    await _reset(case)
    name = await touch(case, lambda: _name_of(tool))
    llm = ChatModel(
        ScriptedAdapter([calls(name, _payload(case.example_input)), ANSWERS])
    )
    manager = (
        None if case.security_manager is None else copy.copy(case.security_manager)
    )
    try:
        if manager is not None:
            manager.check_model_capability(llm.describe_config().model_name)
    except CapabilityDeniedError:
        return not_observed(RUNS_WITH_PARTNERS, "the manager denies the run's model")
    ran = await runs_with_partners(case, llm=llm, tools=(tool,), manager=manager)
    seen = [post.observation for post in ran.of(ToolCallPostEvent)]
    fragment = case.expected_fragment
    try:
        observed = await missed(case, ran)
    except Wrong as wrong:
        return failed(RUNS_WITH_PARTNERS, exact_str(wrong.args[0]))
    if fragment is None:
        return passed(RUNS_WITH_PARTNERS, observed)
    if not any(fragment in o for o in seen):
        return failed(RUNS_WITH_PARTNERS, f"the run's observation lacks {fragment!r}")
    return passed(
        RUNS_WITH_PARTNERS, f"{observed}, its observation holding {fragment!r}"
    )


async def _check_returns_output_schema(
    case: ToolCase, tool: AbstractTool
) -> ConformanceFinding:
    check = "returns_output_schema"
    unrun = await _unrun(case, tool, check)
    if unrun is not None:
        return unrun
    await _reset(case)
    result = await _dispatched(case, tool, case.example_input)
    if result.error is not None:
        return failed(
            check, await _dispatch_failure(case, result.error, "example_input")
        )
    observation = exact_str(result.observation)
    fragment = case.expected_fragment
    if fragment is not None and fragment not in observation:
        return failed(check, f"observation lacks {fragment!r}")
    return passed(
        check, f"{type_name(result.output)}, {len(observation)} chars rendered"
    )


async def _example_result(
    case: ToolCase, tool: AbstractTool, check: str
) -> ConformanceFinding | Tuple[ToolRoute, ToolCallResult]:
    """The route and the result of one dispatch of the example, or why there is none.

    A call that reached no tool is not observed: the returns_output_schema
    row says why.
    """
    blocked = await _blocked(case, tool)
    if blocked:
        return not_observed(check, blocked)
    given = case.example_input
    if given is None:
        return not_observed(check, "no example_input")
    route = await _route(case, tool)
    reason = _unreached(route)
    if reason:
        return not_observed(check, reason)
    await _reset(case)
    result = await _dispatched(case, tool, given)
    if not result.dispatched:
        return not_observed(
            check,
            "the example_input call reached no tool; the returns_output_schema "
            "row says why",
        )
    return route, result


async def _check_result_taint(case: ToolCase, tool: AbstractTool) -> ConformanceFinding:
    """A dispatch of the example reads the taint the tool's class declares.

    The executor reads the declaration in the agent's process on every route,
    so a tool rebuilt in a child carries its class's value too.
    """
    check = "result_carries_output_taint"
    found = await _example_result(case, tool, check)
    if not isinstance(found, tuple):
        return found
    route, result = found
    declared = await touch(case, lambda: output_taint_of(tool))
    where = f"on the {route.kind.value} route"
    if result.taint is not declared:
        return failed(
            check,
            f"a dispatched call's result reads {result.taint.value} {where}; "
            f"its class declares {declared.value}",
        )
    return passed(check, f"a dispatched call reads {declared.value} {where}")


async def _check_declared_media(
    case: ToolCase, tool: AbstractTool
) -> ConformanceFinding:
    """A dispatch of the example carries media of the types output_media declares only.

    The executor refuses a result holding any other type as a failed call,
    which the returns_output_schema row reports.
    """
    check = "declared_media"
    found = await _example_result(case, tool, check)
    if not isinstance(found, tuple):
        return found
    route, result = found
    if result.output is None:
        return not_observed(
            check,
            "the example_input call failed; the returns_output_schema row says why",
        )
    kinds = {block.media_type for block in result.media}
    undeclared = kinds - await touch(case, lambda: tool.output_media)
    if undeclared:
        return failed(
            check,
            f"a result carries {', '.join(sorted(undeclared))} media, which "
            "output_media does not declare",
        )
    return passed(
        check,
        f"the example's result carries {', '.join(sorted(kinds)) or 'no'} media "
        f"on the {route.kind.value} route",
    )


async def _check_typed_failure(
    case: ToolCase, tool: AbstractTool
) -> ConformanceFinding:
    check = "typed_failure"
    blocked = await _blocked(case, tool)
    if blocked:
        return not_observed(check, blocked)
    given = case.failing_input
    if given is None:
        return not_observed(check, "no failing_input")
    problem = await touch(case, lambda: _case_input_error(tool, given, "failing_input"))
    if problem:
        return failed(check, problem)
    route = await _route(case, tool)
    reason = _unreached(route)
    if reason:
        return not_observed(check, reason)
    name = await touch(case, lambda: _name_of(tool))
    if route.kind in (ToolRouteKind.IN_PROCESS, ToolRouteKind.EXEC):
        return await _in_process_failure(case, tool, given, name)
    await _reset(case)
    result = await _dispatched(case, tool, given)
    error = result.error
    if error is None:
        return failed(
            check,
            "the failing input produced an observation instead of a "
            f"ToolInvocationError: {bounded(result.observation, _SNIPPET_CHARS)!r}",
        )
    if exact_isinstance(error, ToolInputValidationError):
        return failed(check, await _dispatch_failure(case, error, "failing_input"))
    if exact_str(error.tool_name) != name:
        return failed(
            check, f"ToolInvocationError names {error.tool_name!r}, not the tool"
        )
    cause = error.__cause__
    if cause is not None and not exact_isinstance(cause, ToolInvocationError):
        return failed(
            check,
            f"the dispatch raised {await failure_text(case, cause)} instead of the "
            "tool's ToolInvocationError",
        )
    if route.kind is ToolRouteKind.CHILD:
        raised = error.raw_output
        if not exact_isinstance(raised, str) or exact_str(raised) not in (
            _typed_error_names()
        ):
            shown = exact_str(raised) if exact_isinstance(raised, str) else "unknown"
            return failed(
                check,
                f"the tool raised {bounded(shown, _SNIPPET_CHARS)} in its child "
                "instead of ToolInvocationError; raise the typed error so the "
                "failure carries its kind and retry policy",
            )
        return passed(
            check,
            f"{exact_str(raised)} kind={error.kind.value}, raised in the tool's child",
        )
    return passed(check, f"ToolInvocationError kind={error.kind.value}, dispatched")


async def _in_process_failure(
    case: ToolCase, tool: AbstractTool, given: object, name: str
) -> ConformanceFinding:
    """The typed-failure verdict for a tool that runs in the agent's process.

    acall is called itself, not dispatched: the executor would wrap a raw
    exception at the boundary, and the tool's own typed error may chain any
    cause, so only the tool's own raise tells which it was.
    """
    check = "typed_failure"
    try:
        model = await touch(
            case, lambda: validate_tool_input(tool.input_schema, given, tool_name=name)
        )
    except ToolInputValidationError as exc:
        return failed(check, await _dispatch_failure(case, exc, "failing_input"))
    try:
        result = await _called(case, tool, model)
    except _ResetHookError:
        raise
    except ToolInvocationError as exc:
        if exact_str(exc.tool_name) != name:
            return failed(
                check, f"ToolInvocationError names {exc.tool_name!r}, not the tool"
            )
        return passed(check, f"ToolInvocationError kind={exc.kind.value}")
    except Exception as exc:
        return failed(
            check,
            f"raised {await failure_text(case, exc)} instead of ToolInvocationError; "
            "raise the typed error so the failure carries its kind and retry policy",
        )

    def shown() -> str:
        if exact_isinstance(result, ToolOutput):
            text = result.render()
            if exact_isinstance(text, str):
                return bounded(exact_str(text), _SNIPPET_CHARS)
        return type_name(result)

    return failed(
        check,
        "the failing input produced an observation instead of a "
        f"ToolInvocationError: {await touch(case, shown)!r}",
    )


def _fingerprint(root: Path) -> FrozenSet[Tuple[str, int, int]]:
    """Every entry under root as (path, size, mtime).

    An entry that cannot be read, or a directory that cannot be listed, is
    recorded as such, so a permission change is itself a change.
    """
    entries = []
    for path in root.rglob("*"):
        relative = str(path.relative_to(root))
        try:
            stat = path.stat()
        except OSError:
            entries.append((relative, -1, -1))
            continue
        if path.is_dir() and not os.access(path, os.R_OK | os.X_OK):
            entries.append((relative, -1, -1))
            continue
        entries.append((relative, stat.st_size, stat.st_mtime_ns))
    return frozenset(entries)


async def _check_side_effect_behaviour(
    case: ToolCase, tool: AbstractTool
) -> ConformanceFinding:
    check = "side_effect_matches_behaviour"
    blocked = await _blocked(case, tool)
    if blocked:
        return not_observed(check, blocked)
    side_effect = await touch(case, lambda: tool.side_effect)
    if not exact_isinstance(side_effect, SideEffect):
        return not_observed(check, "side_effect not declared")
    reaches = await touch(case, lambda: tool.reaches_network)
    if side_effect is SideEffect.READ_ONLY and reaches is True:
        return failed(
            check, "READ_ONLY but reaches_network is True; EXTERNAL_READ names that"
        )
    if side_effect in (SideEffect.MUTATING, SideEffect.EXTERNAL):
        return not_applicable(
            check, f"{side_effect.value}: idempotence is not required"
        )
    given = case.example_input
    if given is None:
        return not_observed(check, "no example_input")
    reason = _unreached(await _route(case, tool))
    if reason:
        return not_observed(check, reason)
    watched_root = case.watched_root
    before = _fingerprint(watched_root) if watched_root is not None else None
    try:
        first = await _observed(case, tool, given)
        second = await _observed(case, tool, given)
    except ToolInvocationError as exc:
        return failed(check, await _dispatch_failure(case, exc, "example_input"))
    if first != second:
        return failed(
            check,
            f"{side_effect.value} tool gave different observations for the same input",
        )
    if watched_root is not None and _fingerprint(watched_root) != before:
        return failed(
            check, f"{side_effect.value} tool changed files under {watched_root}"
        )
    detail = "idempotent"
    if before is not None:
        detail += ", watched root unchanged"
    return passed(check, detail)


async def _check_parallel_calls(
    case: ToolCase, tool: AbstractTool
) -> ConformanceFinding:
    """Calls of one instance that the executor runs at once each give their own observation.

    A call at once may read differently from the same call alone, as a tool
    numbering its calls per run does, but never as another input's call, and
    no two calls at once give one observation.
    """
    check = "parallel_safe_calls_do_not_cross"
    blocked = await _blocked(case, tool)
    if blocked:
        return not_observed(check, blocked)
    side_effect = await touch(case, lambda: tool.side_effect)
    if not exact_isinstance(side_effect, SideEffect):
        return not_observed(check, "side_effect not declared")
    if not side_effect.parallel_safe:
        return not_applicable(
            check,
            f"{side_effect.value}: the executor runs each call of it alone, never "
            "at once with another",
        )
    inputs = case.parallel_inputs
    if len(inputs) < 2:
        return not_observed(check, "fewer than two parallel_inputs")
    reason = _unreached(await _route(case, tool))
    if reason:
        return not_observed(check, reason)
    alone = []
    for given in inputs:
        try:
            alone.append(await _observed(case, tool, given))
        except ToolInvocationError as exc:
            return failed(check, await _dispatch_failure(case, exc, "parallel_inputs"))
    if len(set(alone)) < len(alone):
        return not_observed(
            check,
            "two parallel_inputs give the same observation alone, so a call that "
            "took another's result could not be told apart",
        )
    await _reset(case)
    results = await _batch(case, tool, inputs)
    observations = []
    for index, result in enumerate(results):
        if result.error is not None:
            shown = await failure_text(case, result.error)
            return failed(check, f"call {index} of the batch raised {shown}")
        observations.append(exact_str(result.observation))
    for index, observation in enumerate(observations):
        for other, expected in enumerate(alone):
            if other != index and observation == expected:
                return failed(
                    check,
                    f"call {index} of {len(inputs)} run at once gave the observation "
                    f"of call {other}; keep each call's state in the call, never on "
                    "the instance",
                )
    if len(set(observations)) < len(observations):
        return failed(
            check,
            f"two of {len(inputs)} calls run at once gave one observation; keep each "
            "call's state in the call, never on the instance",
        )
    return passed(
        check, f"{len(inputs)} calls of one instance at once each gave their own"
    )


# The step of a run at which the run-start check's source first lists the tool.
_LATE_STEP = 3


async def _check_run_start_per_run_id(
    case: ToolCase, tool: AbstractTool
) -> ConformanceFinding:
    """A tool first listed late in a run starts there once, and again when the run resumes.

    A source lists the instance from step 3 of a run, so on_run_start is
    awaited when it first becomes visible there: the example is dispatched at
    step 3 and the run goes on to step 4. The run is then resumed under its id
    on a new executor, as a new process resumes it, and the same holds. The
    harness counts the starts of the instance, and each run starts it once, at
    step 3. The case's reset hook runs before each run, outside the bound.
    """
    check = "on_run_start_per_run_id"
    blocked = await _blocked(case, tool)
    if blocked:
        return not_observed(check, blocked)
    given = case.example_input
    if given is None:
        return not_observed(check, "no example_input")
    reason = _unreached(await _route(case, tool))
    if reason:
        return not_observed(check, reason)
    starts: List[str] = []

    def counted() -> None:
        original = tool.on_run_start

        async def counting(context: ToolRunContext) -> None:
            starts.append(context.run_id)
            return await original(context)

        setattr(tool, "on_run_start", counting)

    try:
        await touch(case, counted)
    except Exception as exc:
        return not_observed(
            check,
            f"its starts cannot be counted: wrapping on_run_start raised "
            f"{failure_words(exc)}",
        )

    def built() -> Tuple[ToolExecutor, Action]:
        registry = ToolRegistry()
        registry.add_source(MinimalToolSource((tool,), from_step=_LATE_STEP))
        executor = ToolExecutor(registry, case.security_manager)
        return executor, Action(tool_name=_name_of(tool), tool_input=given)

    run_id = uuid.uuid4().hex

    async def one_run(run: int, executor: ToolExecutor, action: Action) -> str:
        before = len(starts)
        async with executor.run(run_id=run_id):
            for step in range(1, _LATE_STEP + 2):
                where = f"step {step} of run {run}"
                try:
                    await executor.refresh_tools(step)
                except Exception as exc:
                    return f"starting it at {where} raised {failure_words(exc)}"
                if step == _LATE_STEP:
                    (result,) = await executor.aexecute_batch([action], step=step)
                    if result.error is not None:
                        shown = failure_words(result.error)
                        return f"the dispatch at {where} raised {shown}"
                count = len(starts) - before
                if count != (1 if step >= _LATE_STEP else 0):
                    return (
                        f"on_run_start was awaited {count} times by {where}; it is "
                        "awaited once per instance per run id, when the instance "
                        "first becomes visible"
                    )
        return ""

    for run in (1, 2):
        executor, action = await touch(case, built)
        await _reset(case)
        problem = await bound(case, one_run(run, executor, action))
        if problem:
            return failed(check, problem)
    return passed(
        check,
        f"first listed at step {_LATE_STEP}, started once there and run, and once "
        "again when the run resumed under its id on a new executor",
    )


async def _check_cooperates_with_loop(
    case: ToolCase, tool: AbstractTool
) -> ConformanceFinding:
    check = "acall_cooperates_with_the_loop"
    blocked = await _blocked(case, tool)
    if blocked:
        return not_observed(check, blocked)
    given = case.example_input
    if given is None:
        return not_observed(check, "no example_input")
    reason = _unreached(await _route(case, tool))
    if reason:
        return not_observed(check, reason)
    await _reset(case)

    async def the_dispatch() -> None:
        result = await _dispatched(case, tool, given)
        if result.error is not None:
            raise result.error

    return await members_cooperate(case, check, (("acall", the_dispatch),))


async def _check_observation_backstop(
    case: ToolCase, tool: AbstractTool
) -> ConformanceFinding:
    check = "observation_backstop"
    blocked = await _blocked(case, tool)
    if blocked:
        return not_observed(check, blocked)
    given = case.example_input
    if given is None:
        return not_observed(check, "no example_input")
    reason = _unreached(await _route(case, tool))
    if reason:
        return not_observed(check, reason)
    # The dict shape is what a planner hands the executor, keyed by the wire
    # keys the catalog shows (input_wire_dump), so this check also proves the
    # declared input schema round-trips through normalization.
    try:
        payload = await touch(case, lambda: _payload(given))
    except ConfigurationError as exc:
        return failed(check, f"example_input cannot be dumped: {exception_text(exc)}")
    try:
        full = await _observed(case, tool, payload)
    except ToolInvocationError as exc:
        return failed(check, await _dispatch_failure(case, exc, "example_input"))
    # The executor writes the marker only when the cap leaves room for it, so
    # the cap sits above the marker's length and below the full observation.
    floor = len(OBSERVATION_TRUNCATION_MARKER) + 1
    if len(full) <= floor:
        return not_observed(
            check, f"observation of {len(full)} chars is too short to cut with a marker"
        )
    cap = max(floor, len(full) // 2)
    cut = {}
    for label, through_source in (("direct", False), ("source", True)):
        await _reset(case)
        result = await _dispatched(
            case, tool, payload, cap=cap, through_source=through_source
        )
        if result.error is not None:
            shown = await failure_text(case, result.error)
            return failed(check, f"the {label} dispatch raised {shown}")
        observation = exact_str(result.observation)
        if len(observation) > cap:
            return failed(
                check,
                f"{label} observation of {len(observation)} chars exceeds the cap of {cap}",
            )
        if not observation.endswith(OBSERVATION_TRUNCATION_MARKER):
            return failed(check, f"{label} cut observation lacks the truncation marker")
        cut[label] = observation
    side_effect = await touch(case, lambda: tool.side_effect)
    idempotent = side_effect in (SideEffect.READ_ONLY, SideEffect.EXTERNAL_READ)
    if idempotent:
        # The whole observation, uncapped, is the same whichever way the
        # registry holds the tool.
        await _reset(case)
        result = await _dispatched(case, tool, payload, through_source=True)
        if result.error is not None:
            shown = await failure_text(case, result.error)
            return failed(check, f"the source dispatch raised {shown}")
        if exact_str(result.observation) != full:
            return failed(
                check,
                "observation differs when the tool is reached through a ToolSource",
            )
    where = "identical" if idempotent else "bounded the same way"
    return passed(
        check,
        f"{len(full)} chars cut to {len(cut['direct'])} at cap {cap} from a dict "
        f"input; {where} through a ToolSource",
    )


# The sandbox route. A tool reaching a workspace only through its context
# cannot be proved, so the suite holds what it can see: the context each call
# of acall gets, and one event for each run on the case's workspace.


async def _check_context_workspace(
    case: ToolCase, tool: AbstractTool
) -> ConformanceFinding:
    """Every context the tool's acall gets holds a ManagedWorkspace, exactly.

    The executor builds that context, the driver from the case's manager
    (workspace_for) or on its own with no manager, so this row holds the
    manager and the executor; the tool cannot fail it. The example is
    dispatched once with acall watched on the instance. A tool the executor
    runs in fairlib's child gets the context fairlib's worker builds there,
    which this row does not see.
    """
    check = "context_holds_a_managed_workspace"
    blocked = await _blocked(case, tool)
    if blocked:
        return not_observed(check, blocked)
    given = case.example_input
    if given is None:
        return not_observed(check, "no example_input")
    route = await _route(case, tool)
    reason = _unreached(route)
    if reason:
        return not_observed(check, reason)
    if route.kind is ToolRouteKind.CHILD:
        return not_applicable(
            check,
            "it runs in fairlib's child, where fairlib's worker builds the context "
            "acall gets",
        )
    contexts: List[object] = []

    def watched() -> None:
        original = tool.acall

        async def recording(tool_input: BaseModel, context: ToolCallContext) -> object:
            contexts.append(context)
            return await original(tool_input, context)

        setattr(tool, "acall", recording)

    try:
        await touch(case, watched)
    except Exception as exc:
        return not_observed(
            check,
            f"the contexts it gets cannot be seen: wrapping acall raised "
            f"{failure_words(exc)}",
        )
    await _reset(case)
    await _dispatched(case, tool, given)
    if not contexts:
        return not_observed(
            check,
            "the example_input call reached no acall; the returns_output_schema "
            "row says why",
        )
    for context in contexts:
        if not exact_isinstance(context, ToolCallContext):
            return failed(
                check, f"acall got a {type_name(context)} as its ToolCallContext"
            )
        held = context.workspace
        if type(held) is not ManagedWorkspace:
            return failed(
                check,
                f"acall's context held a {type_name(held)} where a ManagedWorkspace "
                "belongs; the case's manager (workspace_for) or the executor built "
                "it, and a tool reaches a workspace only through that driver",
            )
    return passed(
        check,
        f"{len(contexts)} call(s) on the {route.kind.value} route each held a "
        "ManagedWorkspace",
    )


class _RunTally:
    """The runs the case's workspace ended and the events the suite's bus heard.

    Each run that returns or raises owes one BoundedRunEvent, and each event
    pays one; an event with nothing owed is the driver's refusal before the
    backend when it reads REFUSED, and an extra event otherwise. An event is
    taken only in a context whose _DISPATCH_TALLY holds this tally, as a run
    is counted only there, so a run started in a fresh context is neither
    owed nor paid.
    """

    def __init__(self) -> None:
        self.owed = 0
        self.paired = 0
        self.extra: List[str] = []

    def ran(self) -> None:
        self.owed += 1

    def heard(self, event: BoundedRunEvent) -> None:
        if _DISPATCH_TALLY.get() is not self:
            return
        if self.owed:
            self.owed -= 1
            self.paired += 1
        elif event.outcome is not BoundedRunEvent.Outcome.REFUSED:
            self.extra.append(event.outcome.value)


# The tally of the dispatch the event row is watching, set in that dispatch's
# context alone, so the tasks it starts and asyncio.to_thread calls it makes
# see it, and runs others start on a shared workspace do not. The bus calls
# its subscribers in the context that emits, and the driver emits in the
# context that ran, so a run and its event are seen in the same contexts.
_DISPATCH_TALLY: ContextVar[Optional[_RunTally]] = ContextVar(
    "_DISPATCH_TALLY", default=None
)


def _counting(
    manager: SecurityManager, bus: AgentEventBus
) -> Tuple[SecurityManager, AbstractWorkspace]:
    """A copy of manager publishing on bus, and the workspace both hold.

    copy.copy keeps the subclass, the bag, the authorizers, the bounds and
    the EXTERNAL run budget, which the copy still owns, so a run of the copy
    starts that budget as the manager's own run does. manager is never rebound.
    """
    derived = copy.copy(manager)
    derived.bind_event_bus(bus)
    return derived, derived.workspace


def _watch_runs(
    backend: AbstractWorkspace, tally: _RunTally
) -> Optional[Callable[[], None]]:
    """Shadow backend's exec on the instance to count each run it ends.

    A call counts only in a context whose _DISPATCH_TALLY holds tally, and
    only the outermost one: the var reads None while it runs, so an exec the
    backend calls on itself passes through uncounted, as does a run another
    caller starts on the same instance. Returns the undo, or None when the
    instance holds an exec of its own already, which is then left as it is.
    """
    if "exec" in vars(backend):
        return None
    original = backend.exec

    async def counted(*args: Any, **kwargs: Any) -> Any:
        if _DISPATCH_TALLY.get() is not tally:
            return await original(*args, **kwargs)
        outermost = _DISPATCH_TALLY.set(None)
        try:
            return await original(*args, **kwargs)
        finally:
            _DISPATCH_TALLY.reset(outermost)
            tally.ran()

    setattr(backend, "exec", counted)
    return lambda: delattr(backend, "exec")


async def _check_each_run_emits_one_event(
    case: ToolCase, tool: AbstractTool
) -> ConformanceFinding:
    """Each run on the case's workspace in one dispatch of the example emits one event.

    The suite copies the case's manager, or the one bound where it runs,
    binds its own bus on the copy, watches the workspace's exec for the one
    dispatch and pairs every run it ends with a BoundedRunEvent. It counts
    the outermost exec of each run the dispatch starts, so an exec a backend
    calls on itself, and a run another caller starts on a shared workspace,
    are not counted. A run started in a fresh context, as a thread with its
    own loop or a new contextvars.Context, is not observed by the row. A run
    that left no event went around the call's driver, as a tool reaching the
    workspace through context.security does; an extra event is a driver
    emitting twice. A tool that builds a backend of its own is not seen.
    """
    check = "each_workspace_run_emits_one_event"
    blocked = await _blocked(case, tool)
    if blocked:
        return not_observed(check, blocked)
    given = case.example_input
    if given is None:
        return not_observed(check, "no example_input")
    route = await _route(case, tool)
    reason = _unreached(route)
    if reason:
        return not_observed(check, reason)
    if route.kind is ToolRouteKind.REFUSED:
        return not_observed(
            check, f"the executor refuses the tool: {exact_str(route.reason)}"
        )
    case_manager = case.security_manager
    manager = current_security_manager() if case_manager is None else case_manager
    if manager is None:
        return not_applicable(
            check,
            "it declares no exec_isolation and runs in the agent's process, with no "
            "security manager to hold a workspace",
        )
    tally = _RunTally()
    bus = AgentEventBus()
    bus.subscribe(BoundedRunEvent, tally.heard)
    try:
        derived, backend = await touch(case, lambda: _counting(manager, bus))
    except Exception as exc:
        return not_observed(
            check,
            f"its runs cannot be counted: copying the manager raised "
            f"{failure_words(exc)}",
        )
    try:
        undo = _watch_runs(backend, tally)
    except Exception as exc:
        return not_observed(
            check,
            f"its runs cannot be counted: watching {type_name(backend)}.exec raised "
            f"{failure_words(exc)}",
        )
    if undo is None:
        return not_observed(
            check,
            f"its runs cannot be counted: the {type_name(backend)} instance already "
            "holds an exec of its own",
        )
    # The pairing rests on there being no await between a backend's exec
    # returning or raising and the driver's emit: the driver closes its record
    # on the same step, so each event follows the run it pays for. A REFUSED
    # event with nothing owed is taken for the driver's refusal before the
    # backend, so a driver emitting a second REFUSED event for one run is not
    # seen here; the workspace suite's one_bounded_run_event_names_each_outcome
    # row and the driver's own tests hold one event per outcome.
    try:
        await _reset(case)
        dispatching = _DISPATCH_TALLY.set(tally)
        try:
            result = await _dispatched(case, tool, given, manager=derived)
        finally:
            _DISPATCH_TALLY.reset(dispatching)
    finally:
        undo()
    if tally.owed:
        return failed(
            check,
            f"{tally.owed} run(s) on the case's workspace left no event: a run "
            "outside context.workspace, or a manager running without fairlib's "
            "driver",
        )
    if tally.extra:
        return failed(
            check,
            f"{len(tally.extra)} BoundedRunEvent(s) ({', '.join(tally.extra)}) "
            "paid for no run on the case's workspace: a run emitted more than one",
        )
    if not tally.paired:
        if route.kind is ToolRouteKind.IN_PROCESS:
            return not_applicable(
                check,
                "it declares no exec_isolation and runs in the agent's process, and "
                "its example ran nothing on the case's workspace",
            )
        why = (
            ""
            if result.error is None
            else f"; the dispatch raised {await failure_text(case, result.error)}"
        )
        if route.kind is ToolRouteKind.EXEC:
            return not_observed(
                check,
                "the example ran no command through its workspace in its "
                f"dispatch's context{why}",
            )
        return not_observed(
            check,
            "the dispatch started no run on the case's workspace in its "
            f"own context{why}",
        )
    return passed(
        check,
        f"{tally.paired} run(s) on the case's workspace, each with one "
        f"BoundedRunEvent, on the {route.kind.value} route",
    )


# The pause. A tool may raise InputRequired; the executor pauses a call of
# the run's own and gives the answer to its re-call, which the case's tool is
# checked through. Inside a delegation it is a failed call, and the re-call is
# the same call, so the external budget neither checks nor charges it; those
# rows, and the one on an Ask's first real run, hold the executor with the
# suite's own tools, so they read the same for every case.

_QUESTION = "Which value should the suite's call use?"
_STATE: JsonValue = {"suite": "state"}
_ANSWER = "the suite's answer"
_PAUSED_CALL = "conformance-paused-call"
_SPENDING_CALL = "conformance-spending-call"
_NEW_CALL = "conformance-new-call"


def _external(asks: bool = False) -> Echo:
    """The suite's EXTERNAL tool, which a run's external budget counts.

    With asks True a call that holds no answer asks the suite's question first.
    """
    if asks:
        return Echo("conformance_pauses", SideEffect.EXTERNAL, _QUESTION, _STATE)
    return Echo("conformance_spends", SideEffect.EXTERNAL)


def _asking(tool: AbstractTool, seen: List[ToolCallContext]) -> None:
    """Shadow the tool's acall on the instance: a call with no answer asks the suite's question.

    A call that holds an answer runs the tool's own acall, and every context
    the shadow gets is noted in seen.
    """
    original = tool.acall

    async def asking(tool_input: BaseModel, context: ToolCallContext) -> object:
        seen.append(context)
        if not context.responses:
            raise InputRequired([InputRequest(prompt=_QUESTION)], state=_STATE)
        return await original(tool_input, context)

    setattr(tool, "acall", asking)


def _recall(result: ToolCallResult) -> Optional[Dict[str, CallResume]]:
    """The resume that answers the question a paused result holds, or None when it holds none."""
    pause = result.pause
    if pause is None or len(pause.requests) != 1:
        return None
    response = InputResponse(pause.requests[0].request_id, allowed=True, answer=_ANSWER)
    return {
        _PAUSED_CALL: CallResume(
            decision=pause.decision,
            responses=(response,),
            state=pause.state,
            tool_paused=True,
        )
    }


def _answered(result: ToolCallResult) -> Optional[Dict[str, CallResume]]:
    """The resume that says Yes to every Ask a paused result holds, or None when it holds none."""
    pause = result.pause
    if pause is None:
        return None
    policy = tuple(
        InputResponse(request.request_id, allowed=True) for request in pause.requests
    )
    return {_PAUSED_CALL: CallResume(decision=pause.decision, policy=policy)}


def _pause_problem(result: ToolCallResult, name: str) -> str:
    """What is wrong with a call a tool's own question paused, or nothing."""
    pause = result.pause
    if pause is None:
        return f"the call settled {'succeeded' if result.succeeded else 'failed'}, not paused: {exact_str(result.observation)[:120]}"
    error = result.error
    if (
        result.succeeded
        or error is None
        or error.kind is not ToolInvocationError.Kind.PAUSED
    ):
        return "a paused call settled with no error of kind PAUSED"
    held = [
        (request.origin, request.tool_name, request.prompt)
        for request in pause.requests
    ]
    if held != [("tool", name, _QUESTION)]:
        return f"the pause holds {held}, not the tool's own question naming the tool"
    if pause.state != _STATE:
        return "the pause does not hold the state the tool raised with"
    return ""


async def _suite_batch(
    case: ToolCase,
    executor: ToolExecutor,
    batches: Sequence[Sequence[Action]],
    *,
    resume: Optional[Mapping[str, CallResume]] = None,
    authorizers: Sequence[Authorizer] = (),
) -> List[ToolCallResult]:
    """Each batch in turn, in one run of the executor; every result in order."""

    async def in_a_run() -> List[ToolCallResult]:
        results: List[ToolCallResult] = []
        async with executor.run(resume=resume, authorizers=authorizers):
            for batch in batches:
                results.extend(await executor.aexecute_batch(list(batch)))
        return results

    return await bound(case, in_a_run())


def _budgeted(
    *tools: AbstractTool,
) -> Tuple[ToolExecutor, SecurityManager]:
    """An executor holding the suite's tools under a manager whose run may make one EXTERNAL call."""
    manager = SecurityManager(MinimalWorkspace(), external_call_ceiling=1)
    registry = ToolRegistry()
    for tool in tools:
        registry.register_tool(tool)
    return ToolExecutor(registry, manager), manager


def _text_call(tool: AbstractTool, call_id: str) -> Action:
    return Action(tool_name=tool.name, tool_input={"text": call_id}, call_id=call_id)


async def _wrapped(
    case: ToolCase, tool: AbstractTool, check: str
) -> Tuple[Optional[ConformanceFinding], List[ToolCallContext]]:
    """The contexts the shadowed acall gets, or the finding that ends the row before it."""
    seen: List[ToolCallContext] = []
    blocked = await _blocked(case, tool)
    if blocked:
        return not_observed(check, blocked), seen
    if case.example_input is None:
        return not_observed(check, "no example_input"), seen
    problem = await touch(
        case, lambda: _case_input_error(tool, case.example_input, "example_input")
    )
    if problem:
        return failed(check, problem), seen
    route = await _route(case, tool)
    reason = _unreached(route)
    if reason:
        return not_observed(check, reason), seen
    if route.kind is ToolRouteKind.CHILD:
        return (
            not_applicable(
                check,
                "it runs in fairlib's child, where a tool's InputRequired is refused, "
                "typed, as a failed call",
            ),
            seen,
        )
    try:
        await touch(case, lambda: _asking(tool, seen))
    except Exception as exc:
        return (
            not_observed(
                check,
                f"its question cannot be planted: wrapping acall raised {failure_words(exc)}",
            ),
            seen,
        )
    return None, seen


async def _started(case: ToolCase, tool: AbstractTool) -> None:
    """The tool starts a run, as the executor starts it before the first call."""
    started = await started_call(
        case, lambda: tool.on_run_start(ToolRunContext(run_id=uuid.uuid4().hex))
    )
    if started is not None:
        await bound(case, started)


async def _read_state(case: ToolCase, tool: AbstractTool) -> Tuple[bool, object]:
    """Whether run_state gave something to await, and what it gave."""
    started = await started_call(case, tool.run_state)
    if started is None:
        return False, None
    return True, await bound(case, started)


def _same_json(first: object, second: object) -> bool:
    return json.dumps(first, sort_keys=True) == json.dumps(second, sort_keys=True)


async def _check_run_state(case: ToolCase, tool: AbstractTool) -> ConformanceFinding:
    """run_state is an async call that returns JSON, read once the tool has started a run."""
    check = "run_state_is_json"
    await _started(case, tool)
    awaited, state = await _read_state(case, tool)
    if not awaited:
        return failed(check, "run_state gave nothing to await; it is an async method")
    if not await touch(case, lambda: is_json_value(state)):
        return failed(
            check, f"run_state returned a {type_name(state)} that is not JSON"
        )
    return passed(check, "None, nothing to keep" if state is None else "a JSON value")


async def _check_restore_run_state(
    case: ToolCase, tool: AbstractTool
) -> ConformanceFinding:
    """restore_run_state takes back what run_state returned and returns None, and run_state reads the same after."""
    check = "restore_run_state_takes_its_own_state"
    await _started(case, tool)
    awaited, state = await _read_state(case, tool)
    if not awaited or not await touch(case, lambda: is_json_value(state)):
        return not_observed(
            check, "the run_state_is_json row fails, so there is no state to take back"
        )
    restoring = await started_call(
        case, lambda: tool.restore_run_state(cast(JsonValue, state))
    )
    if restoring is None:
        return failed(
            check, "restore_run_state gave nothing to await; it is an async method"
        )
    answer = await bound(case, restoring)
    if answer is not None:
        return failed(
            check, f"restore_run_state answered {type_name(answer)}; it returns None"
        )
    _, again = await _read_state(case, tool)
    if not await touch(case, lambda: _same_json(again, state)):
        return failed(
            check,
            "run_state read another value after restore_run_state took back its own",
        )
    return passed(
        check, "restore_run_state answered None, and run_state read the same after"
    )


async def _check_input_required(
    case: ToolCase, tool: AbstractTool
) -> ConformanceFinding:
    """A call whose tool raises InputRequired pauses, and its re-call reads the answer and the state.

    acall is shadowed on the instance, so the case's tool asks the suite's
    question before its own body runs; the re-call, under a run resumed with
    the answer, runs the tool's own acall on the example.
    """
    check = "input_required_pauses_and_the_re_call_reads_the_answer"
    ended, seen = await _wrapped(case, tool, check)
    if ended is not None:
        return ended
    name = await touch(case, lambda: _name_of(tool))
    executor = await touch(case, lambda: _executor_of(case, tool))
    action = Action(tool_name=name, tool_input=case.example_input, call_id=_PAUSED_CALL)
    (first,) = await _suite_batch(case, executor, [[action]])
    if not seen:
        return not_observed(
            check,
            "the example_input call reached no acall; the returns_output_schema row says why",
        )
    problem = _pause_problem(first, name)
    if problem:
        return failed(check, problem)
    resume = _recall(first)
    if resume is None:
        return failed(check, "the pause holds no one request to answer")
    await _reset(case)
    (again,) = await _suite_batch(case, executor, [[action]], resume=resume)
    if len(seen) != 2:
        return failed(
            check, f"the resumed run called acall {len(seen) - 1} times, not once"
        )
    context = seen[-1]
    answers = [response.answer for response in context.responses]
    if answers != [_ANSWER] or context.state != _STATE:
        return failed(
            check,
            "the re-call's context does not hold the answer and the state the pause held",
        )
    if again.error is not None:
        return failed(
            check, await _dispatch_failure(case, again.error, "example_input")
        )
    return passed(
        check, "the call paused, and its re-call read the answer and ran the tool"
    )


def _executor_of(
    case: ToolCase, tool: AbstractTool, *, held: bool = True
) -> ToolExecutor:
    """An executor holding only the tool, and the case's manager unless held is False."""
    registry = ToolRegistry()
    registry.register_tool(tool)
    return ToolExecutor(registry, case.security_manager if held else None)


async def _check_recall_budget(
    case: ToolCase, tool: AbstractTool
) -> ConformanceFinding:
    check = "a_re_call_is_neither_budget_checked_nor_charged"
    pauses, spends = _external(asks=True), _external()
    executor, manager = await touch(case, lambda: _budgeted(pauses, spends))
    (first,) = await _suite_batch(case, executor, [[_text_call(pauses, _PAUSED_CALL)]])
    resume = _recall(first)
    if resume is None:
        return failed(
            check, _pause_problem(first, pauses.name) or "the pause holds no request"
        )
    spend, recall = await _suite_batch(
        case,
        executor,
        [[_text_call(spends, _SPENDING_CALL)], [_text_call(pauses, _PAUSED_CALL)]],
        resume=resume,
    )
    if not spend.succeeded:
        return failed(
            check,
            f"the run's one EXTERNAL call failed: {exact_str(spend.observation)[:120]}",
        )
    if not recall.succeeded:
        return failed(
            check,
            f"the re-call, made once the run's budget was spent, failed: {exact_str(recall.observation)[:120]}",
        )
    count = manager.get_external_tool_count()
    if count != 1:
        return failed(
            check,
            f"the run counted {count} EXTERNAL calls, not 1; the re-call was charged",
        )
    return passed(
        check, "a re-call past a spent budget ran, and the count stayed at the budget"
    )


async def _check_spent_ceiling(
    case: ToolCase, tool: AbstractTool
) -> ConformanceFinding:
    check = "a_spent_budget_still_stops_a_new_call"
    pauses, spends = _external(asks=True), _external()
    executor, _ = await touch(case, lambda: _budgeted(pauses, spends))
    (first,) = await _suite_batch(case, executor, [[_text_call(pauses, _PAUSED_CALL)]])
    resume = _recall(first)
    if resume is None:
        return failed(
            check, _pause_problem(first, pauses.name) or "the pause holds no request"
        )
    recall, spend, new = await _suite_batch(
        case,
        executor,
        [
            [_text_call(pauses, _PAUSED_CALL)],
            [_text_call(spends, _SPENDING_CALL)],
            [_text_call(spends, _NEW_CALL)],
        ],
        resume=resume,
    )
    if not recall.succeeded or not spend.succeeded:
        return failed(check, "the re-call or the run's one EXTERNAL call failed")
    error = new.error
    if new.dispatched or _NEW_CALL in spends.calls:
        return failed(check, "a new call past the spent budget reached its tool")
    if error is None or not error.refused:
        return failed(check, "a new call past the spent budget was not refused")
    return passed(
        check, "a new call past the spent budget was refused beside a re-call that ran"
    )


async def _check_answered_ask_budget(
    case: ToolCase, tool: AbstractTool
) -> ConformanceFinding:
    check = "an_asks_first_real_run_is_checked_and_charged"
    for spent in (False, True):
        spends = _external()
        executor, manager = await touch(case, lambda spends=spends: _budgeted(spends))
        (first,) = await _suite_batch(
            case,
            executor,
            [[_text_call(spends, _PAUSED_CALL)]],
            authorizers=[Asker("conformance-always-asks", "May the suite's call run?")],
        )
        resume = _answered(first)
        if resume is None or first.dispatched:
            return failed(
                check, "an Ask nobody answered did not pause its call before it ran"
            )
        if manager.get_external_tool_count() != 0:
            return failed(check, "a call an Ask paused before it ran was charged")
        batches: List[List[Action]] = [[_text_call(spends, _PAUSED_CALL)]]
        if spent:
            batches.insert(0, [_text_call(spends, _SPENDING_CALL)])
        results = await _suite_batch(case, executor, batches, resume=resume)
        answered = results[-1]
        if not spent:
            if not answered.succeeded:
                return failed(
                    check,
                    f"an answered Ask's first run failed: {exact_str(answered.observation)[:120]}",
                )
            if manager.get_external_tool_count() != 1:
                return failed(check, "an answered Ask's first run was not charged")
        elif answered.dispatched or _PAUSED_CALL in spends.calls:
            return failed(
                check,
                "an answered Ask's first run past a spent budget reached its tool",
            )
    return passed(
        check,
        "an answered Ask's first run was charged, and refused past a spent budget",
    )


async def _check_delegated_input_required(
    case: ToolCase, tool: AbstractTool
) -> ConformanceFinding:
    check = "input_required_in_a_delegation_is_a_failed_call"
    pauses = _external(asks=True)
    delegate = Delegates(pauses)
    executor = await touch(case, lambda: _executor_of(case, delegate, held=False))
    (outer,) = await _suite_batch(
        case, executor, [[_text_call(delegate, "conformance-delegation")]]
    )
    if not delegate.results:
        return failed(
            check,
            "the delegating call never ran its worker: "
            f"{exact_str(outer.observation)[:120]}",
        )
    (result,) = delegate.results
    if result.pause is not None:
        return failed(
            check, "a worker's call paused; a delegation cannot wait for a person"
        )
    error = result.error
    if result.succeeded or error is None:
        return failed(check, "a worker's call that asked a question succeeded")
    if error.kind is ToolInvocationError.Kind.PAUSED or error.retryable:
        return failed(
            check,
            "a worker's call that asked a question did not settle as a failed call "
            "to give up on",
        )
    if not outer.succeeded:
        return failed(
            check, "the worker's call failed, and the delegating call did not finish"
        )
    return passed(check, "the worker's call failed, typed, and did not pause")


def _static(
    name: str, duty: str, check: Callable[[ToolCase, AbstractTool], ConformanceFinding]
) -> Check[ToolCase, AbstractTool]:
    """A check that reads only the tool's declarations, wholly off the loop under the bound."""

    async def run(case: ToolCase, tool: AbstractTool) -> ConformanceFinding:
        return await touch(case, lambda: check(case, tool))

    return Check(name=name, duty=f"AbstractTool.{duty}", run=run)


def _runs(
    name: str,
    duty: str,
    check: Callable[[ToolCase, AbstractTool], Awaitable[ConformanceFinding]],
) -> Check[ToolCase, AbstractTool]:
    """A check that runs the tool; a reset hook that raises is the case's finding."""

    async def run(case: ToolCase, tool: AbstractTool) -> ConformanceFinding:
        try:
            return await check(case, tool)
        except _ResetHookError as exc:
            return failed(name, exception_text(exc))

    return Check(name=name, duty=f"AbstractTool.{duty}", run=run)


SUITE: Suite[ToolCase, AbstractTool] = Suite(
    interface="AbstractTool",
    checks=(
        _static("name", "name", _check_name),
        _static("description", "description", _check_description),
        _static("input_schema", "input_schema", _check_input_schema),
        _static("undeclared_key_refused", "input_schema", _check_undeclared_key),
        _static("output_schema", "output_schema", _check_output_schema),
        _static("side_effect", "side_effect", _check_side_effect),
        _static("required_capability", "required_capability", _check_capability),
        _static("network_declaration", "network_egress", _check_network_declaration),
        _static("isolation_declaration", "isolation", _check_isolation_declaration),
        _static("exec_isolation", "exec_isolation", _check_exec_isolation),
        _static("reads_host", "reads_host", _check_reads_host),
        _static("executables", "executables", _check_executables),
        _static("path_grants_well_formed", "path_grants", _check_path_grants),
        _static("output_taint", "output_taint", _check_output_taint),
        _static("output_media", "output_media", _check_output_media),
        _static(
            "child_construction", "bounded_construction", _check_child_construction
        ),
        _static("catalog_from_schema", "input_schema", _check_catalog_from_schema),
        _static("acall_signature", "acall", _check_acall_signature),
        body_check(
            "bind_event_bus_takes_a_bus_and_none",
            "AbstractTool.bind_event_bus",
            bind_takes_a_bus_and_none,
        ),
        _runs("on_run_start", "on_run_start", _check_on_run_start),
        _runs("on_run_start_per_run_id", "on_run_start", _check_run_start_per_run_id),
        _runs("returns_output_schema", "acall", _check_returns_output_schema),
        _runs("typed_failure", "acall", _check_typed_failure),
        _runs(
            "side_effect_matches_behaviour", "side_effect", _check_side_effect_behaviour
        ),
        _runs("parallel_safe_calls_do_not_cross", "side_effect", _check_parallel_calls),
        _runs("acall_cooperates_with_the_loop", "acall", _check_cooperates_with_loop),
        _runs("observation_backstop", "acall", _check_observation_backstop),
        _runs("result_carries_output_taint", "output_taint", _check_result_taint),
        _runs("declared_media", "output_media", _check_declared_media),
        _runs("context_holds_a_managed_workspace", "acall", _check_context_workspace),
        _runs(
            "each_workspace_run_emits_one_event",
            "exec_isolation",
            _check_each_run_emits_one_event,
        ),
        _runs("run_state_is_json", "run_state", _check_run_state),
        _runs(
            "restore_run_state_takes_its_own_state",
            "restore_run_state",
            _check_restore_run_state,
        ),
        _runs(
            "input_required_pauses_and_the_re_call_reads_the_answer",
            "acall",
            _check_input_required,
        ),
        _runs(
            "input_required_in_a_delegation_is_a_failed_call",
            "acall",
            _check_delegated_input_required,
        ),
        _runs(
            "a_re_call_is_neither_budget_checked_nor_charged",
            "acall",
            _check_recall_budget,
        ),
        _runs("a_spent_budget_still_stops_a_new_call", "acall", _check_spent_ceiling),
        _runs(
            "an_asks_first_real_run_is_checked_and_charged",
            "acall",
            _check_answered_ask_budget,
        ),
        _runs(RUNS_WITH_PARTNERS, "acall", _check_runs_with_partners),
    ),
    subject_type=AbstractTool,
)


__all__ = ["ToolCase"]
