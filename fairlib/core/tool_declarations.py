# <NOT_REVIEWED>
# fairlib/core/tool_declarations.py
"""The reads and checks of what a tool declares.

A registry, an executor, a planner, a prompt catalog, a security manager and
the conformance suite all ask the same questions of a tool, so they ask them
here. The values a tool declares are in core/types and core/sandbox.
"""

import inspect
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Any, Dict, Optional, Tuple, Union, cast

from pydantic import BaseModel

from fairlib.core.errors import ConfigurationError
from fairlib.core.json_utils import MAX_QUOTED_KEY_CHARS
from fairlib.core.limits import (
    bounded,
    exact_isinstance,
    exact_str,
    exception_text,
    type_name,
)
from fairlib.core.message import FINAL_ANSWER_TOOL
from fairlib.core.sandbox import IsolationLevel, PathGrants, is_plain_name
from fairlib.core.text_hygiene import LONE_SURROGATE
from fairlib.core.tool_input_schema import input_json_schema
from fairlib.core.types import SideEffect, Taint, ToolOutput

if TYPE_CHECKING:
    from fairlib.core.interfaces.tools import AbstractTool

# Characters of a tool's own declaration quoted in a refusal of it.
_DECLARED_TEXT_CHARS = 200

# Sentinel a tool declares when it opens no TCP connection on the agent's side;
# stdio MCP is one such case.
VERIFIED_NO_AGENT_SIDE_EGRESS = object()


def is_verified_no_agent_side_egress(egress: object) -> bool:
    """True when egress is the verified-no-TCP sentinel (not an empty sequence)."""
    return egress is VERIFIED_NO_AGENT_SIDE_EGRESS


def declares_network_reach(tool: "AbstractTool") -> bool:
    """Whether a tool says it may open connections while it runs.

    True when the tool declares reaches_network, declares outbound targets
    (the verified-no-egress sentinel is the one declaration that says the
    opposite), or has an EXTERNAL or EXTERNAL_READ side effect. The bounded
    child holds no egress allowlist to validate a connection against, so
    this is the predicate that keeps such a tool out of it, asked the same
    way by the dispatch policy and by the tool conformance suite, of a tool
    validate_tool_declarations has checked.
    """
    if tool.reaches_network is True:
        return True
    egress = tool.network_egress
    if egress is not None and not is_verified_no_agent_side_egress(egress):
        return True
    return tool.side_effect in (SideEffect.EXTERNAL, SideEffect.EXTERNAL_READ)


def checked_egress_pairs(egress: object, *, where: str) -> Tuple[Tuple[str, int], ...]:
    """Return a declaration's (host, port) pairs as tuples, or refuse its shape.

    It holds what a tool's and a model's declaration share: a list or tuple of
    pairs, each a host str that is not empty or all whitespace and a port int in
    0..65535. An empty sequence passes here; what empty means is the declarer's
    to say. where names the declaration in the refusal.

    Raises:
        ConfigurationError: When egress is not of that shape.
    """
    if not exact_isinstance(egress, (list, tuple)):
        raise ConfigurationError(
            f"{where} must be a sequence of (host, port) pairs, got {type_name(egress)}"
        )
    pairs = []
    for idx, item in enumerate(cast(Sequence[Any], egress)):
        if not exact_isinstance(item, (list, tuple)) or len(item) != 2:
            raise ConfigurationError(
                f"{where}[{idx}] must be (host: str, port: int); "
                "expected Sequence[Tuple[str, int]]"
            )
        host, port = item
        if type(port) is not int or not exact_isinstance(host, str):
            raise ConfigurationError(f"{where}[{idx}] must be (host: str, port: int)")
        if not exact_str(host).strip():
            raise ConfigurationError(
                f"{where}[{idx}] host must not be empty or all whitespace"
            )
        if not (0 <= port <= 65535):
            raise ConfigurationError(
                f"{where}[{idx}] port must be in range 0..65535, got {port}"
            )
        pairs.append((exact_str(host), port))
    return tuple(pairs)


def validate_network_egress_declaration(
    egress: Optional[Union[Sequence[Tuple[str, int]], object]],
    *,
    tool_name: str,
) -> None:
    """Validate a tool's network_egress class attribute at registration time."""
    if egress is None or is_verified_no_agent_side_egress(egress):
        return
    pairs = checked_egress_pairs(egress, where=f"Tool '{tool_name}' network_egress")
    if not pairs:
        raise ConfigurationError(
            f"Tool '{tool_name}' network_egress must not be empty; use "
            f"VERIFIED_NO_AGENT_SIDE_EGRESS for verified no agent-side TCP."
        )


def tool_name_refusal(name: str) -> Optional[str]:
    """Why name cannot be written as a tool name, or None when it can.

    The registry's name rule and the tool conformance suite's name check
    read it, so the suite and the registry refuse the same names. It holds
    only what every format needs; a planner whose format cannot write a
    name the rule admits refuses it itself, as AbstractPlanner states.
    """
    text = exact_str(name)
    if text.splitlines() != [text]:
        return "it holds a line break"
    if text != text.strip():
        return "it starts or ends with whitespace"
    if LONE_SURROGATE.search(text):
        return "it holds a lone surrogate, which UTF-8 cannot encode"
    return None


def validate_tool_name(tool: object) -> None:
    """Refuse a tool whose name is missing, empty, reserved, or not writable as one line of text.

    A name is one line with no surrounding whitespace and holds no lone
    surrogate (tool_name_refusal); final_answer, in any letter case, is the
    planner final-answer sentinel.

    Raises:
        ConfigurationError: Naming the name, quoted and bounded, and the
            reason.
    """
    name = getattr(tool, "name", None)
    if not isinstance(name, str) or not name.strip():
        raise ConfigurationError("Tool must have a non-empty str name.")
    if name.strip().lower() == FINAL_ANSWER_TOOL:
        raise ConfigurationError(
            f"Tool name {name!r} is reserved; it shadows the planner "
            f"final-answer sentinel {FINAL_ANSWER_TOOL!r}."
        )
    reason = tool_name_refusal(name)
    if reason is not None:
        raise ConfigurationError(
            f"Tool name {repr(bounded(name, MAX_QUOTED_KEY_CHARS))} is "
            f"refused: {reason}. A tool name is one line with no "
            "surrounding whitespace and no lone surrogate."
        )


def validate_tool_input_schema(tool: object) -> None:
    """Refuse a tool whose input_schema has no input JSON Schema (input_json_schema).

    Raises:
        ConfigurationError: naming the tool and the reason: the schema is
            not a BaseModel with named fields (a RootModel is not), it
            uses a shape outside the tool input grammar (naming the
            class, the field and the construct), or pydantic cannot
            generate its JSON Schema.
    """
    name = getattr(tool, "name", None)
    label = exact_str(name) if exact_isinstance(name, str) else type_name(tool)
    try:
        input_json_schema(getattr(tool, "input_schema", None))
    except ConfigurationError as exc:
        raise ConfigurationError(
            f"Tool '{label}' input_schema is refused: {exception_text(exc)}"
        ) from exc


def program_names_refusal(
    value: object, sequence_types: tuple[type, ...] = (tuple,)
) -> Optional[str]:
    """Why value is not a sequence of bare program names, or None when it is one.

    value is held to one of sequence_types exactly, holding only names
    is_plain_name accepts: bare program names, which the backend looks up
    on its own search path, so a path is never a declaration. The text
    returned says what value must be, naming the first of sequence_types,
    and shows value by its repr only when it is exactly one of
    sequence_types holding only plain str; any other value is named by its
    type, since a subclass's repr may raise. Each caller puts its own
    subject in front of the text.
    """
    if type(value) not in sequence_types:
        shown = f"a {type_name(value)}"
    else:
        names = cast("tuple[object, ...] | list[object]", value)
        if all(is_plain_name(name) for name in names):
            return None
        shown = (
            bounded(repr(names), _DECLARED_TEXT_CHARS)
            if all(type(name) is str for name in names)
            else f"a {type_name(value)}"
        )
    return (
        f"must be a {sequence_types[0].__name__} of bare program names, never "
        f"paths, not {shown}. A program name holds no slash and is not empty, "
        "'.' or '..'."
    )


def _is_tool_name(value: object) -> bool:
    return exact_isinstance(value, str) and bool(exact_str(value).strip())


def _is_str(value: object) -> bool:
    return exact_isinstance(value, str)


def _is_input_schema(value: object) -> bool:
    return exact_isinstance(value, type) and issubclass(value, BaseModel)


def _is_output_schema(value: object) -> bool:
    return exact_isinstance(value, type) and issubclass(value, ToolOutput)


def _is_side_effect(value: object) -> bool:
    return exact_isinstance(value, SideEffect)


def _is_taint(value: object) -> bool:
    return exact_isinstance(value, Taint)


def _is_level(value: object) -> bool:
    return value is None or exact_isinstance(value, IsolationLevel)


def _is_bool(value: object) -> bool:
    return exact_isinstance(value, bool)


def _is_program_names(value: object) -> bool:
    return program_names_refusal(value) is None


def _is_path_grants(value: object) -> bool:
    return value is None or type(value) is PathGrants


def _is_media_types(value: object) -> bool:
    return type(value) is frozenset and all(type(n) is str and n for n in value)


# The members a tool is held to, in the order they are checked, what each must
# be, and how that is told.
_DECLARED: Dict[str, Tuple[str, Callable[[object], bool]]] = {
    "name": ("a non-empty str", _is_tool_name),
    "description": ("a str", _is_str),
    "input_schema": ("a BaseModel subclass", _is_input_schema),
    "output_schema": ("a ToolOutput subclass", _is_output_schema),
    "side_effect": ("a SideEffect member", _is_side_effect),
    "reaches_network": ("a bool", _is_bool),
    "isolation": ("an IsolationLevel member or None", _is_level),
    "exec_isolation": ("an IsolationLevel member or None", _is_level),
    "reads_host": ("a bool", _is_bool),
    "executables": ("a tuple of bare program names", _is_program_names),
    "path_grants": ("a PathGrants or None", _is_path_grants),
    "output_taint": ("a Taint member", _is_taint),
    "output_media": ("a frozenset of non-empty str", _is_media_types),
}

# The members only a tool's class declares: an instance holding its own, or a
# property computing one, is refused, so every route reads the one value.
_CLASS_HELD = frozenset({"exec_isolation", "output_taint"})


_NOT_DEFINED = object()


def _type_lacks(tool: object, member: str) -> bool:
    """Whether tool's type defines no member of this name, looked up without running it."""
    found = inspect.getattr_static(type(tool), member, _NOT_DEFINED)
    return found is _NOT_DEFINED


def exec_isolation_of(tool: object) -> Optional[IsolationLevel]:
    """The level tool's class declares for the commands acall runs, or None.

    exec_isolation is the class's declaration, read from the class statically,
    so no property runs and no value an instance holds is seen. Registration
    refuses a tool whose class holds anything else or whose instance holds its
    own, so every reader of a checked tool sees the one level.

    Raises:
        ConfigurationError: The class holds something other than an
            IsolationLevel or None.
    """
    level = inspect.getattr_static(type(tool), "exec_isolation", None)
    if level is None or type(level) is IsolationLevel:
        return level
    raise ConfigurationError(
        f"Tool {type_name(tool)} declares exec_isolation on its class as a "
        f"{type_name(level)}, not an IsolationLevel."
    )


def output_taint_of(tool: object) -> Taint:
    """The taint tool's class declares for the text its results put before the model.

    output_taint is the class's declaration, read from the class statically,
    so no property runs and no value an instance holds is seen; a class that
    declares nothing reads AbstractTool's Taint.UNTRUSTED. Registration
    refuses a tool whose class holds anything else or whose instance holds
    its own, so the executor reads the one value on every route.

    Raises:
        ConfigurationError: The class holds something other than a Taint.
    """
    taint = inspect.getattr_static(type(tool), "output_taint", Taint.UNTRUSTED)
    if _is_taint(taint):
        return cast(Taint, taint)
    raise ConfigurationError(
        f"Tool {type_name(tool)} output_taint must be a Taint member, declared on "
        f"its class, got {type_name(taint)}."
    )


def _class_declaration_refusal(
    tool: object, member: str, where: str
) -> Optional[ConfigurationError]:
    """The refusal of a member only the tool's class declares, read statically."""
    declared = inspect.getattr_static(type(tool), member, _NOT_DEFINED)
    if declared is _NOT_DEFINED:
        return ConfigurationError(f"{where}; it is missing.")
    try:
        own = object.__getattribute__(tool, "__dict__")
    except AttributeError:
        own = {}
    if member in own:
        return ConfigurationError(
            f"{where}, declared on its class; this instance holds its own."
        )
    if _DECLARED[member][1](declared):
        return None
    return ConfigurationError(f"{where}, got {type_name(declared)}.")


def declaration_refusal(tool: object, member: str) -> Optional[ConfigurationError]:
    """The refusal of tool's member validate_tool_declarations would raise, or None.

    member is one of the members validate_tool_declarations holds a tool to.
    The refusal is chained from what a read of the member raised. The tool
    conformance suite asks this of each declaration, so a row and
    registration refuse the same values in the same words.
    """
    expected, holds = _DECLARED[member]
    where = f"Tool {type_name(tool)} {member} must be {expected}"
    if member in _CLASS_HELD:
        return _class_declaration_refusal(tool, member, where)
    try:
        value = getattr(tool, member)
        held = holds(value)
    except Exception as exc:  # a read that raises is the tool author's defect
        if exact_isinstance(exc, AttributeError) and _type_lacks(tool, member):
            refusal = ConfigurationError(f"{where}; it is missing.")
        else:
            refusal = ConfigurationError(
                f"{where}; reading it raised: {exception_text(exc)}"
            )
        refusal.__cause__ = exc
        return refusal
    if held:
        return None
    if member == "executables":
        return ConfigurationError(
            f"Tool {type_name(tool)} executables {program_names_refusal(value)}"
        )
    return ConfigurationError(f"{where}, got {type_name(value)}.")


def acall_refusal(tool: object) -> Optional[ConfigurationError]:
    """The refusal of a tool whose acall cannot take (tool_input, context), or None.

    The executor calls acall(tool_input, context) on every dispatch, so a tool
    whose acall cannot be bound to two arguments would fail every call. An
    acall whose signature cannot be read is not refused. The tool conformance
    suite asks this too, so its row and registration refuse in the same words.
    """
    try:
        signature = inspect.signature(cast("AbstractTool", tool).acall)
    except (TypeError, ValueError):
        return None
    try:
        signature.bind(None, None)
    except TypeError:
        return ConfigurationError(
            f"Tool {type_name(tool)} acall{signature} cannot take "
            "(tool_input, context); the executor calls acall(tool_input, context)."
        )
    return None


def validate_tool_declarations(tool: object) -> None:
    """Refuse a tool that does not hold what AbstractTool requires of it.

    Each of name, description, input_schema, output_schema, side_effect,
    reaches_network, isolation, exec_isolation, reads_host, executables,
    path_grants, output_taint and output_media must be present and of its
    kind, so code handed a checked tool reads these members directly, and
    acall must take (tool_input, context) (acall_refusal).
    exec_isolation and output_taint are held by the class, never by an
    instance or a property (exec_isolation_of, output_taint_of). ToolRegistry
    runs this on every tool it holds, and each public entry that takes a tool
    no registry checked runs it first.
    The tool's own objects are classified by their real types. A member that
    neither the tool nor its type holds is reported as missing, and a read
    that raises, an AttributeError from inside a property included, is
    reported with what it raised.

    Raises:
        ConfigurationError: Naming the tool's type and the member, the first
            in the order above that is refused (declaration_refusal).
    """
    for member in _DECLARED:
        refusal = declaration_refusal(tool, member)
        if refusal is not None:
            raise refusal
    refusal = acall_refusal(tool)
    if refusal is not None:
        raise refusal
