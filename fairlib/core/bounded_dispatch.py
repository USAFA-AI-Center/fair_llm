# <NOT_REVIEWED>
# fairlib/core/bounded_dispatch.py
"""How a dispatch of a tool runs, and what its bounded child's answer comes to.

A security manager, the tool executor and the rooted file tools ask the same
questions here: which run a dispatch needs, whether the answer reached the level
asked for, and what output or failure it is. The security manager is in
core/security_manager, which imports this module; this module reads it only as a
type. What crosses to the child is in core/bounded_request.
"""

from typing import TYPE_CHECKING, Mapping, Optional

from fairlib.core._identity_marks import IdentityMarks
from fairlib.core.capability_bag import CapabilityBag
from fairlib.core.errors import (
    CapabilityDeniedError,
    ConfigurationError,
    GrantKind,
    SandboxUnavailableError,
    ToolInvocationError,
)
from fairlib.core.limits import (
    bounded,
    exception_text,
    type_name,
)
from fairlib.core.sandbox import (
    BoundedDispatch,
    BoundedResult,
    ComputeBounds,
    DeniedGrant,
    IsolationLevel,
    isolation_satisfies,
)
from fairlib.core.tool_declarations import declares_network_reach, exec_isolation_of
from fairlib.core.types import ToolOutput

if TYPE_CHECKING:
    from fairlib.core.interfaces.tools import AbstractTool
    from fairlib.core.security_manager import SecurityManager


_REFUSAL_TEXT_CHARS = 200

# Every error that refused a bounded run before any child of it started, by
# identity while it lives: a dispatch that failed with one of them reached no
# tool. An error that is not here may have come after a child ran.
_BEFORE_ANY_CHILD = IdentityMarks()


def _mark_before_any_child(refusal: BaseException) -> None:
    """Record that refusal stopped its run before any child started."""
    _BEFORE_ANY_CHILD.mark(refusal)


def _raised_before_any_child(value: object) -> bool:
    """Whether value is a refusal _mark_before_any_child recorded, by identity."""
    return _BEFORE_ANY_CHILD.holds(value)


def require_reached_level(
    manager: "SecurityManager", result: object, required: IsolationLevel
) -> BoundedResult:
    """Return result when the level it reports satisfies required; refuse it otherwise.

    The check after a run of arun_bounded. The level a run reached is a
    security fact, so every caller that runs compute of its own through it
    passes the result here, as arun_tool_bounded does: a result whose level
    does not satisfy what was required is never passed off as the run
    required. manager is the one that ran it; the refusal carries the levels
    it reaches.

    Raises:
        ConfigurationError: required is not an IsolationLevel.
        SandboxUnavailableError: result is not a BoundedResult, or the
            level it reports is not an IsolationLevel or does not satisfy
            required.
    """
    if type(required) is not IsolationLevel:
        raise ConfigurationError(
            f"required must be an IsolationLevel, not a {type_name(required)}."
        )
    level = result.isolation if type(result) is BoundedResult else None
    if (
        type(result) is not BoundedResult
        or type(level) is not IsolationLevel
        or not isolation_satisfies(level, required)
    ):
        reported = level.value if type(level) is IsolationLevel else type_name(level)
        raise SandboxUnavailableError(
            f"{type_name(manager)} was asked for a run at the "
            f"{required.value} level and answered one at {reported}; the "
            "result is refused rather than taken for the level required.",
            required=required,
            available=manager.available_levels(),
        )
    return result


def tool_name_of(tool: "AbstractTool", tool_name: Optional[str] = None) -> str:
    """Return the name a dispatch of tool is keyed by.

    The name the registry dispatches under wins when the caller passes it,
    so the limits.compute.tools entry an adopter wrote for a registered
    name is the one that applies; otherwise the tool's own name is read,
    and a name that is not an exact str is refused rather than replaced.
    tool is one validate_tool_declarations has checked.
    """
    if tool_name is not None:
        if type(tool_name) is not str:
            raise ConfigurationError(
                f"tool_name must be a str or None, not a {type_name(tool_name)}."
            )
        return tool_name
    name = tool.name
    if type(name) is not str:
        raise ConfigurationError(
            f"A tool's name must be a str; {type_name(tool, 'tool')} has a "
            f"{type_name(name)}."
        )
    return name


def dispatch_bounds(
    tool: "AbstractTool",
    *,
    tool_name: Optional[str] = None,
    ceiling: Optional[ComputeBounds] = None,
    named: Optional[Mapping[str, ComputeBounds]] = None,
) -> Optional[BoundedDispatch]:
    """Return how one dispatch of tool runs, or None for in-process.

    The policy every manager applies (ComputeBounds.for_tool on the tool's
    declaration and name, under the ceiling and the named map, answering
    the bounds and the required level together), with one refusal: a tool
    that reaches the network is refused with ConfigurationError naming the
    fix rather than run in a child, because the child's manager holds no
    egress allowlist, so a host checked there would be held to the bag
    alone. A tool that runs in-process by the policy is never refused.

    A capability bag is not a reason to refuse. The manager's bag travels
    with the request, and the child binds a manager built from that bag
    alone around acall, so a path grant a tool checks there (the rooted
    file tools check every path) is checked against the same bag. At
    IsolationLevel.ISOLATED the tool's path_grants are kernel rules in the
    child: with no bag the declaration alone, under a bag the intersection
    of the declaration and the bag's path prefixes. A tool that declares
    none gets each bag prefix as a rule, read-only for a tool that does not
    declare SideEffect.MUTATING and read-write for one that does, and with
    no bag no path rule at all. A granted path that does not exist is
    refused with ConfigurationError before any child starts, because a rule
    needs an existing path. Those rules are the only paths an isolated tool
    reaches beyond the code it runs and its own working directory. Tool
    grants, the budget, the input scan and egress are decided in the parent
    before dispatch.

    A tool declaring exec_isolation and no isolation runs in-process whatever is
    named for it: its acall stays here, and an entry under its name bounds each
    command it runs through its workspace.

    tool is one validate_tool_declarations has checked. tool_name is the
    name the registry dispatches the tool under, which the executor passes
    so the settings entry for a registered name is the one consulted; None
    reads the tool's own name.
    """
    tool_name = tool_name_of(tool, tool_name)
    isolation = tool.isolation
    if isolation is None and exec_isolation_of(tool) is not None:
        return None
    dispatch = ComputeBounds.for_tool(
        tool_name, isolation, ceiling=ceiling, named=named
    )
    if dispatch is None:
        return None
    if declares_network_reach(tool):
        raise ConfigurationError(
            f"Tool {tool_name!r} would run bounded but reaches the network, and the "
            "bounded child holds no egress allowlist to validate it against. A "
            "network tool runs in-process: do not declare an isolation level on "
            "it or name it under limits.compute.tools."
        )
    return dispatch


def _bag_denies(bag: "CapabilityBag", denied: DeniedGrant) -> bool:
    """Whether this process's own bag denies the grant a child reported denied."""
    resource = denied.resource
    if denied.grant_kind is GrantKind.PATH:
        return not bag.allows_path(resource)
    if denied.grant_kind is GrantKind.TOOL:
        return not bag.allows_tool(resource)
    if denied.grant_kind is GrantKind.MODEL:
        return not bag.allows_model(resource)
    host, separator, port = resource.rpartition(":")
    if (
        not separator
        or not host
        or not (port.isascii() and port.isdigit() and len(port) <= 5)
    ):
        return False
    return not bag.allows_host(host.strip("[]"), int(port))


def bounded_tool_output(
    tool: "AbstractTool",
    result: BoundedResult,
    *,
    tool_name: Optional[str] = None,
    capability_bag: Optional["CapabilityBag"] = None,
) -> "ToolOutput":
    """Return the ToolOutput a bounded child produced for tool, or raise what it raised.

    A capability denial the child reports is believed only when
    capability_bag, the bag of the manager that dispatched the run, denies
    the same resource: it is then a CapabilityDeniedError, which the
    executor audits as it audits a denial in-process. Any other report of
    the capability-denied kind, and any report of the paused or
    sandbox-failed kind, is a plain tool failure of the unknown kind, so a
    child can forge neither an audited denial, a pause, nor a failure of
    the process it runs in. tool is one
    validate_tool_declarations has checked, so its output_schema is a
    ToolOutput subclass. A schema whose own model_validate answers something
    other than a ToolOutput gets that value back, and the output check in
    ToolExecutor is the final one.
    """
    tool_name = tool_name_of(tool, tool_name)
    raised = result.raised
    if raised is not None:
        denied = raised.denied
        if (
            denied is not None
            and capability_bag is not None
            and _bag_denies(capability_bag, denied)
        ):
            axis = denied.grant_kind.value
            raise CapabilityDeniedError(
                f"{axis.capitalize()} '{denied.resource}' is not granted by the "
                f"capability bag; tool {tool_name!r} was denied it in its "
                f"{result.isolation.value} child.",
                grant_kind=denied.grant_kind,
                resource=denied.resource,
            )
        kind = ToolInvocationError.Kind.UNKNOWN
        if raised.kind is not None:
            for member in ToolInvocationError.Kind:
                if member.value == raised.kind:
                    kind = member
                    break
        if kind in (
            ToolInvocationError.Kind.CAPABILITY_DENIED,
            ToolInvocationError.Kind.PAUSED,
            ToolInvocationError.Kind.SANDBOX_FAILED,
        ):
            kind = ToolInvocationError.Kind.UNKNOWN
        raise ToolInvocationError(
            raised.text, tool_name=tool_name, kind=kind, raw_output=raised.type_name
        )
    schema = tool.output_schema
    try:
        return schema.model_validate(result.value)
    except Exception as exc:
        raise ToolInvocationError(
            f"Tool {tool_name!r} returned from its bounded child a value its "
            f"output_schema refuses: {exception_text(exc)}",
            tool_name=tool_name,
            raw_output=bounded(repr(result.value), _REFUSAL_TEXT_CHARS),
        ) from exc
