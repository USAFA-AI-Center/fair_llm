# <NOT_REVIEWED>
# fairlib/modules/security/bounded_tool.py
"""The entry point that runs any tool inside the bounded child.

A tool that declares an isolation level (IsolationLevel.BOUNDED or
IsolationLevel.ISOLATED), or is named under limits.compute.tools, is
dispatched by the executor through the security manager's bounded run, and
this module is what the child calls. It rebuilds
the tool from its class and its construction arguments, validates the input
against the tool's own input_schema with validate_tool_input (the one
validation every dispatch runs), runs acall on a loop of its own with a
ToolCallContext holding the dispatch's run id and call id, and returns the
output_schema value as JSON. The tool writes none of this. That context's
workspace has no backend, since a bounded child does not start another, so its
members refuse.

The child is a clean interpreter. When the dispatching manager holds a
capability bag, the bag crosses with the request and the child binds a
manager built from that bag alone around acall: no settings are read for
it, and it holds no key, no bounds, no allowlist and no bus. A grant
checked against the bound manager inside acall, as fairlib's rooted file
tools check an input-derived path, meets the same bag it would meet
in-process; with no bag, no manager is bound. In an isolated child the
tool's declared path grants, cut to the bag's path prefixes when there is
a bag, are the only host paths it reaches beyond its code and working
directory, so a rooted file tool reaches its root. What the tool raises is
the outcome the worker reports, a ToolInvocationError keeps its kind on
the way back, and a capability denial carries the grant that was denied.
"""

import asyncio
import importlib
from typing import TYPE_CHECKING, Any, Coroutine, Mapping, Optional, Sequence

from fairlib.core.capability_bag import CapabilityBag, bag_from_wire
from fairlib.core.errors import (
    ConfigurationError,
    InputRequired,
    SandboxUnavailableError,
    ToolInputValidationError,
    ToolInvocationError,
)
from fairlib.core.interfaces.tools import AbstractTool
from fairlib.core.interfaces.workspace import AbstractWorkspace
from fairlib.core.limits import exact_str, exception_text, type_name
from fairlib.core.managed_workspace import ManagedWorkspace
from fairlib.core.sandbox import (
    ComputeBounds,
    ExecConfinement,
    ExecResult,
    Isolation,
    IsolationLevel,
    JsonValue,
    bounded_entry_point,
)
from fairlib.core.security_context import reset_security_manager, set_security_manager
from fairlib.core.tool_declarations import validate_tool_declarations
from fairlib.core.tool_input_schema import validate_tool_input
from fairlib.core.types import Taint, ToolCallContext, ToolOutput

if TYPE_CHECKING:
    from fairlib.core.security_manager import SecurityManager

__all__ = ["run_tool"]


def _tool_class(tool: str) -> "type[AbstractTool]":
    """Import the tool's class by its package.module:ClassName path."""
    if type(tool) is not str:
        raise ConfigurationError(
            f"A bounded tool is named by a str class path, not a {type_name(tool)}."
        )
    module_name, separator, class_name = tool.partition(":")
    if not separator or not module_name or not class_name:
        raise ConfigurationError(
            f"A bounded tool is named package.module:ClassName; got {tool!r}."
        )
    module = importlib.import_module(module_name)
    candidate = getattr(module, class_name, None)
    if not (isinstance(candidate, type) and issubclass(candidate, AbstractTool)):
        raise ConfigurationError(
            f"{tool} is not an AbstractTool class, so the bounded child will not run it."
        )
    return candidate


def _run_on_a_private_loop(coroutine: "Coroutine[Any, Any, object]") -> object:
    """Run the tool's coroutine to completion on a loop of this call's own.

    Not asyncio.run: its shutdown starts a helper thread to join the default
    executor, and under a memory bound that thread cannot start once the
    tool has exhausted the address space, so the RuntimeError of the failed
    thread start would replace the MemoryError the bound is there to
    report. Closing the loop directly needs no thread.
    """
    loop = asyncio.new_event_loop()
    try:
        return loop.run_until_complete(coroutine)
    finally:
        loop.close()


class _NoRunInAChild(AbstractWorkspace):
    """What a child's manager stands on: a bounded child starts no other run.

    It shares the host's filesystem and reaches no level, and no kernel is probed
    for it, since the child's manager is read for its bag alone.
    """

    @property
    def isolation(self) -> Isolation:
        """No level, on this host's filesystem."""
        return Isolation(levels=frozenset(), fairlib_inside=True)

    async def exec(
        self,
        command: Sequence[str],
        *,
        cwd: Optional[str],
        stdin: Optional[bytes],
        limits: ComputeBounds,
        required: IsolationLevel,
        confinement: ExecConfinement,
        label: str,
    ) -> ExecResult:
        """Refuse: a bounded child does not start another."""
        raise SandboxUnavailableError(
            f"{label} was asked for inside a bounded child, which does not start "
            "another.",
            required=required,
            available=(),
        )


def _child_manager(bag: CapabilityBag) -> "SecurityManager":
    """A manager that holds bag and nothing else: no settings, keys, bounds or bus."""
    from fairlib.core.security_manager import SecurityManager

    return SecurityManager(_NoRunInAChild(), capability_bag=bag)


@bounded_entry_point
def run_tool(
    tool: str,
    construction: Mapping[str, JsonValue],
    tool_input: Mapping[str, JsonValue],
    run_id: str,
    call_id: str,
    capability_bag: Optional[Mapping[str, JsonValue]] = None,
) -> JsonValue:
    """Rebuild the named tool, run it over the validated input, return its output.

    Args:
        tool: The tool's class as package.module:ClassName.
        construction: The keyword arguments that rebuild the tool, from its
            bounded_construction().
        tool_input: The validated input's wire form as JSON data;
            validate_tool_input validates it again here against the tool's
            own input_schema, so the child trusts nothing it was sent.
        run_id: The id of the run the parent's dispatch happens in.
        call_id: The id of the call the parent's dispatch runs.
        capability_bag: The dispatching manager's bag as four sorted lists,
            or None when it holds none. A manager built from it alone is
            bound around acall.

    Returns:
        The output_schema value as JSON data, for the parent to validate
        through the same schema and render as it renders every tool.

    Raises:
        ToolInvocationError: When the tool raises InputRequired; a tool in a
            child cannot ask a person, so the call fails.
    """
    if type(run_id) is not str:
        raise ConfigurationError(
            f"A bounded tool's run id is a str, not a {type_name(run_id)}."
        )
    if type(call_id) is not str:
        raise ConfigurationError(
            f"A bounded tool's call id is a str, not a {type_name(call_id)}."
        )
    cls = _tool_class(tool)
    manager = (
        None
        if capability_bag is None
        else _child_manager(bag_from_wire(capability_bag))
    )
    if not isinstance(construction, Mapping):
        raise ConfigurationError(
            f"The construction arguments of {tool} must be a mapping, not a "
            f"{type_name(construction)}."
        )
    instance = cls(**construction)
    # This instance came through no registry: its own constructor just built it.
    validate_tool_declarations(instance)
    tool_name = exact_str(instance.name)
    try:
        model = validate_tool_input(
            instance.input_schema, tool_input, tool_name=tool_name
        )
    except ToolInputValidationError as exc:
        raise ToolInputValidationError(
            f"Tool {tool_name!r} refused its input inside the bounded child: "
            f"{exception_text(exc)}",
            tool_name=tool_name,
        ) from exc
    # The child holds no security manager a tool may reach, and the run's taint
    # does not cross the process boundary, so the child's context reads as unknown.
    context = ToolCallContext(
        run_id, call_id, ManagedWorkspace(None, instance), None, Taint.UNKNOWN, (), None
    )
    token = set_security_manager(manager)
    try:
        output = _run_on_a_private_loop(instance.acall(model, context))
    except InputRequired as asked:
        # A child has nobody to ask and no way back to the parent's pause,
        # so a tool asking here is a failed call, never a pause on the wire.
        raise ToolInvocationError(
            f"Tool {tool_name!r} asked for a person's input, and a tool in a "
            f"bounded child cannot ask for it.",
            tool_name=tool_name,
            retryable=False,
        ) from asked
    finally:
        reset_security_manager(token)
    if not isinstance(output, ToolOutput):
        raise ToolInvocationError(
            f"Tool {tool_name!r} returned {type_name(output)}, which is not a ToolOutput.",
            tool_name=tool_name,
        )
    return output.model_dump(mode="json")
