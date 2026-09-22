"""The entry point that runs any tool inside the bounded child.

A tool that declares IsolationLevel.BOUNDED, or is named under
limits.compute.tools, is dispatched by the executor through the security
manager's bounded run, and this module is what the child calls. It rebuilds
the tool from its class and its construction arguments, validates the input
through the tool's own input_schema, runs acall on a loop of its own, and
returns the output_schema value as JSON. The tool writes none of this.

The child is a clean interpreter with no security manager bound, so
current_security_manager() is None inside acall here; a tool that needs the
manager while it runs is not a bounding candidate. What the tool raises is
the outcome the worker reports, and a ToolInvocationError keeps its kind on
the way back.
"""

import asyncio
import importlib
from typing import Any, Coroutine, Mapping

from fairlib.core.errors import (
    ConfigurationError,
    ToolInputValidationError,
    ToolInvocationError,
)
from fairlib.core.interfaces.tools import AbstractTool, ToolOutput
from fairlib.core.limits import exception_text, exception_type_name, type_name
from fairlib.core.sandbox import JsonValue, bounded_entry_point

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


@bounded_entry_point
def run_tool(
    tool: str,
    construction: Mapping[str, JsonValue],
    tool_input: Mapping[str, JsonValue],
) -> JsonValue:
    """Rebuild the named tool, run it over the validated input, return its output.

    Args:
        tool: The tool's class as package.module:ClassName.
        construction: The keyword arguments that rebuild the tool, from its
            bounded_construction().
        tool_input: The validated input as JSON data; the tool's own
            input_schema validates it again here, so the child trusts
            nothing it was sent.

    Returns:
        The output_schema value as JSON data, for the parent to validate
        through the same schema and render as it renders every tool.
    """
    cls = _tool_class(tool)
    if not isinstance(construction, Mapping):
        raise ConfigurationError(
            f"The construction arguments of {tool} must be a mapping, not a "
            f"{type_name(construction)}."
        )
    instance = cls(**construction)
    name = getattr(instance, "name", None)
    tool_name = name if type(name) is str else type_name(instance, "tool")
    schema = getattr(instance, "input_schema", None)
    validate = getattr(schema, "model_validate", None)
    if not callable(validate):
        raise ConfigurationError(
            f"Tool {tool_name!r} declares no input_schema the bounded child can validate with."
        )
    try:
        model = validate(tool_input)
    except Exception as exc:
        raise ToolInputValidationError(
            f"Tool {tool_name!r} refused its input inside the bounded child: "
            f"{exception_type_name(exc)}: {exception_text(exc)}",
            tool_name=tool_name,
        ) from exc
    output = _run_on_a_private_loop(instance.acall(model))
    if not isinstance(output, ToolOutput):
        raise ToolInvocationError(
            f"Tool {tool_name!r} returned {type_name(output)}, which is not a ToolOutput.",
            tool_name=tool_name,
        )
    return output.model_dump(mode="json")
