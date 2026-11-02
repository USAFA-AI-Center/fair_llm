# <NOT_REVIEWED>
"""What crosses to a bounded child: the arguments of a code run or of a tool's dispatch.

Everything the child needs crosses as JSON. A code run sends its code and bindings.
A tool's dispatch sends the tool's class path, what rebuilds it, the validated
input's wire form, the run's ids, the manager's capability bag and the host
programs and paths the tool declares. What cannot cross is refused here, before
any child starts.
"""

import importlib.util
import inspect
import math
import sys
from typing import TYPE_CHECKING, Any, Mapping, Optional, cast

from pydantic import BaseModel, SecretBytes, SecretStr
from pydantic_core import to_jsonable_python

from fairlib.core.bounded_dispatch import declared_member, tool_name_of
from fairlib.core.capability_bag import CapabilityBag, bag_to_wire
from fairlib.core.errors import ConfigurationError, ToolInputValidationError
from fairlib.core.limits import (
    bounded,
    exact_isinstance,
    exception_text,
    exception_type_name,
    type_name,
)
from fairlib.core.sandbox import (
    JsonValue,
    PathGrants,
    is_json_value,
    is_plain_name,
    names_missing_module,
)
from fairlib.core.tool_input_schema import input_wire_dump
from fairlib.core.types import ToolCallContext

if TYPE_CHECKING:
    from fairlib.core.interfaces.tools import AbstractTool


_DECLARED_TEXT_CHARS = 200
"""Characters of a tool's own declaration quoted in a refusal of it."""


_MAIN_MODULE = "__main__"


_CODE_LANGUAGES = ("python",)


def code_run_arguments(
    code: object, *, language: object = "python", bindings: object = None
) -> dict[str, JsonValue]:
    """Return the arguments the code-run entry point takes, or refuse before any spawn.

    The one check of what asandbox_code_execution accepts: code is a str,
    the language is python, and the bindings are a mapping of identifiers
    that do not start with two underscores to plain JSON values.
    """
    if type(language) is not str:
        raise ConfigurationError(
            f"The language must be a str, not a {type_name(language)}."
        )
    if language not in _CODE_LANGUAGES:
        raise ConfigurationError(
            f"asandbox_code_execution runs python only, not {bounded(repr(language), 80)}."
        )
    if type(code) is not str:
        raise ConfigurationError(
            f"The code to run must be a str, not a {type_name(code)}."
        )
    names: dict[str, JsonValue] = {}
    if bindings is not None:
        if not isinstance(bindings, Mapping):
            raise ConfigurationError(
                "bindings must be a mapping of names to JSON values, not a "
                f"{type_name(bindings)}."
            )
        for name, value in bindings.items():
            if type(name) is not str:
                raise ConfigurationError(
                    f"A binding name must be a str, not a {type_name(name)}."
                )
            if not name.isidentifier() or name.startswith("__"):
                raise ConfigurationError(
                    f"The binding name {bounded(repr(name), 80)} is not an identifier "
                    "the code can read as a global."
                )
            if not is_json_value(value):
                raise ConfigurationError(
                    f"The binding {bounded(repr(name), 80)} is not plain JSON data."
                )
            names[name] = value
    return {"code": code, "bindings": names}


def bounded_tool_request(
    tool: "AbstractTool",
    tool_input: BaseModel,
    context: ToolCallContext,
    *,
    tool_name: Optional[str] = None,
    capability_bag: Optional["CapabilityBag"] = None,
) -> dict[str, JsonValue]:
    """Return the arguments the bounded-tool entry point takes, or refuse before any spawn.

    The refusals are the reach rules of a bounded child, applied to the
    tool's class instead of a function: an importable, module-level class
    in an installed package, rebuilt from JSON construction arguments that
    cover every required constructor parameter. A capability bag crosses
    as four sorted lists of its grants, already normalized in this
    process, so the child rebuilds the same bag without expanding a path
    again against its own home and working directory.

    When the tool declares host programs, the request also carries an
    executables entry: the list of the bare program names it declares,
    absent when it declares none. A declaration that is not a tuple of
    bare program names is refused here. When the tool declares path_grants,
    the request carries a path_grants entry, a mapping of read and write to
    the lists of its paths, absent when it declares none; a declaration
    that is not a PathGrants is refused here. The entry point takes
    neither argument: the backend resolves and grants them for an isolated
    dispatch and removes both entries before the entry point runs, as
    fairlib's runner does for every dispatch.

    The request's tool_input is the validated input's wire form: its wire
    dump (input_wire_dump: validation keys, a JSON text field as its text)
    with each leaf made a JSON value, which the child validates again with
    validate_tool_input, so validators run in the parent and in the child.
    A secret (SecretStr, SecretBytes) crosses as its value, since the child
    is the tool and receives it as the tool in this process would. A value
    JSON cannot carry (NaN, an infinity, an integer longer than
    sys.get_int_max_str_digits() digits, bytes that are not UTF-8 text) is
    refused with ToolInputValidationError naming its field before any
    child starts.

    The request's run_id and call_id are context's, beside tool_input and never
    inside it, so an input field of either name stays the tool's. The child
    builds its own context around them. A run id that is not a str and a call
    id that is neither a str nor None are refused here.
    """
    tool_name = tool_name_of(tool, tool_name)
    run_id, call_id = context.run_id, context.call_id
    if type(run_id) is not str:
        raise ConfigurationError(
            f"Tool {tool_name!r}: a bounded run's run id is a str, not a "
            f"{type_name(run_id)}."
        )
    if call_id is not None and type(call_id) is not str:
        raise ConfigurationError(
            f"Tool {tool_name!r}: a bounded run's call id is a str or None, not a "
            f"{type_name(call_id)}."
        )
    cls = type(tool)
    try:
        module = getattr(cls, "__module__", None)
        qualname = getattr(cls, "__qualname__", None)
    except (
        Exception
    ) as exc:  # a class attribute that raises is the tool author's defect
        raise ConfigurationError(
            f"Tool {tool_name!r}: reading its class path raised "
            f"{exception_type_name(exc)}: {exception_text(exc)}"
        ) from exc
    if type(module) is not str or type(qualname) is not str:
        raise ConfigurationError(
            f"Tool {tool_name!r} has no importable class path, so it cannot run bounded."
        )
    if module == _MAIN_MODULE or module.startswith(_MAIN_MODULE + "."):
        raise ConfigurationError(
            f"Tool {tool_name!r} is defined in {_MAIN_MODULE}, which the bounded child "
            "cannot import. Move its class into an installed package."
        )
    if "." in qualname or "<" in qualname:
        raise ConfigurationError(
            f"Tool {tool_name!r} is defined inside another definition ({qualname}), "
            "which the bounded child cannot import. Make it a module-level class."
        )
    try:
        spec = importlib.util.find_spec(module)
    except Exception as exc:  # the parent packages' imports are the tool author's code
        if not names_missing_module(exc, module):
            raise ConfigurationError(
                f"The module of tool {tool_name!r} could not be looked up: "
                f"{exception_type_name(exc)}: {exception_text(exc)}"
            ) from exc
        spec = None
    if spec is None:
        raise ConfigurationError(
            f"The module {module} of tool {tool_name!r} cannot be found. A bounded "
            "tool's class must live in an installed package."
        )
    # The path must resolve back to this very class: the child imports by
    # name, so a class whose module attribute names another class would run
    # that other class under this tool's name and schemas.
    loaded = sys.modules.get(module)
    if loaded is None or getattr(loaded, qualname, None) is not cls:
        raise ConfigurationError(
            f"Tool {tool_name!r}: {module}:{qualname} does not name its class, so "
            "the bounded child would run something else. A bounded tool's class "
            "is the module-level class its own __module__ and __qualname__ name."
        )
    construction = tool.bounded_construction()
    if not isinstance(construction, Mapping):
        raise ConfigurationError(
            f"Tool {tool_name!r}: bounded_construction() must return a mapping of "
            f"str to JSON, not {type_name(construction)}."
        )
    arguments: dict[str, JsonValue] = {}
    for key, value in construction.items():
        if type(key) is not str or not is_json_value(value):
            raise ConfigurationError(
                f"Tool {tool_name!r}: bounded_construction() must return a mapping "
                f"of str to JSON; the entry {key!r} is not."
            )
        arguments[key] = value
    try:
        parameters = list(inspect.signature(cls.__init__).parameters.values())[1:]
    except (TypeError, ValueError):
        parameters = []
    if cls.__init__ is object.__init__:
        # object.__init__ advertises variadic arguments and accepts neither kind.
        parameters = []
    takes_any = any(p.kind is p.VAR_KEYWORD for p in parameters)
    accepted = {
        p.name
        for p in parameters
        if p.kind in (p.POSITIONAL_OR_KEYWORD, p.KEYWORD_ONLY)
    }
    for parameter in parameters:
        if parameter.kind in (parameter.VAR_POSITIONAL, parameter.VAR_KEYWORD):
            continue
        if parameter.default is parameter.empty and parameter.name not in arguments:
            raise ConfigurationError(
                f"Tool {tool_name!r} takes a constructor parameter {parameter.name!r} "
                "that bounded_construction() does not supply; override it to return "
                "the arguments that rebuild this tool."
            )
    if not takes_any:
        for key in arguments:
            if key not in accepted:
                raise ConfigurationError(
                    f"Tool {tool_name!r}: bounded_construction() supplies {key!r}, "
                    "which its constructor does not take."
                )
    programs = _declared_executables(tool, tool_name)
    paths = _declared_path_grants(tool, tool_name)
    request: dict[str, JsonValue] = {
        "tool": f"{module}:{qualname}",
        "construction": arguments,
        "tool_input": tool_input_wire(tool_input, tool_name),
        "run_id": run_id,
        "call_id": call_id,
    }
    if capability_bag is not None:
        request["capability_bag"] = bag_to_wire(capability_bag)
    if programs:
        request["executables"] = programs
    if paths.read or paths.write:
        request["path_grants"] = {"read": list(paths.read), "write": list(paths.write)}
    return request


def tool_input_wire(tool_input: BaseModel, tool_name: str) -> JsonValue:
    """A validated tool input as the JSON the bounded child validates again (bounded_tool_request)."""
    try:
        dumped = input_wire_dump(tool_input)
    except ConfigurationError as exc:
        raise ToolInputValidationError(
            f"Tool {tool_name!r}: the input cannot be sent to its bounded child: "
            f"{exception_text(exc)}",
            tool_name=tool_name,
        ) from exc
    holder: dict[str, Any] = {}
    # Each entry: the path for a refusal, the dumped value, and where its
    # JSON value goes. The dump's containers are plain dicts and lists.
    pending: list[tuple[str, object, Any, Any]] = [("", dumped, holder, "root")]
    while pending:
        path, item, parent, slot = pending.pop()
        if type(item) is dict:
            made: dict[str, Any] = {}
            for key, child in item.items():
                text = _json_key_text(key)
                here = f"{path}.{text}" if path else text
                if text in made:
                    raise _key_collision(here, tool_name)
                # A placeholder claims the key now, so a later key that
                # writes the same text is refused before any value is read.
                made[text] = None
                pending.append((here, child, made, text))
            parent[slot] = made
        elif type(item) is list:
            items: list[Any] = [None] * len(item)
            for index, child in enumerate(item):
                pending.append(
                    (f"{path}.{index}" if path else str(index), child, items, index)
                )
            parent[slot] = items
        else:
            parent[slot] = _wire_leaf(item, path, tool_name)
    return cast(JsonValue, holder["root"])


def _key_collision(path: str, tool_name: str) -> ToolInputValidationError:
    """The refusal of a dict whose distinct keys JSON writes as one key."""
    return ToolInputValidationError(
        f"Tool {tool_name!r}: the input field {bounded(path, 80)!r} is written "
        "by two keys of one map that JSON writes as the same text, so an "
        "isolated dispatch cannot send the map to its child as it was "
        "validated.",
        tool_name=tool_name,
    )


def _json_key_text(key: object) -> str:
    """A dumped dict key (a JSON scalar) as the text JSON writes for it."""
    if type(key) is str:
        return key
    if key is None or type(key) is bool:
        return "null" if key is None else ("true" if key else "false")
    return repr(key)


def _wire_leaf(item: object, path: str, tool_name: str) -> JsonValue:
    """One leaf of a tool input's wire dump as a JSON value, or a refusal naming its field."""

    def refuse(what: str) -> ToolInputValidationError:
        field = repr(bounded(path, 80)) if path else "the input"
        return ToolInputValidationError(
            f"Tool {tool_name!r}: the input field {field} holds {what}, which an "
            "isolated dispatch cannot send to its child as JSON.",
            tool_name=tool_name,
        )

    if item is None or type(item) is bool:
        return cast(JsonValue, item)
    if exact_isinstance(item, (SecretStr, SecretBytes)):
        item = item.get_secret_value()  # type: ignore[union-attr]
        if exact_isinstance(item, bytes):
            try:
                return bytes.decode(item, "utf-8")  # type: ignore[arg-type]
            except UnicodeDecodeError as exc:
                raise refuse("secret bytes that are not UTF-8 text") from exc
    if exact_isinstance(item, str):
        return str.__str__(item)  # type: ignore[arg-type]
    if exact_isinstance(item, int) and not exact_isinstance(item, bool):
        number = int.__int__(item)  # type: ignore[arg-type]
        try:
            int.__repr__(number)
        except ValueError as exc:
            raise refuse(
                f"an integer longer than {sys.get_int_max_str_digits()} digits"
            ) from exc
        return number
    if exact_isinstance(item, float):
        real = float.__float__(item)  # type: ignore[arg-type]
        if not math.isfinite(real):
            raise refuse("a number that is not finite")
        return real
    if exact_isinstance(item, (bytes, bytearray)):
        try:
            return bytes.decode(bytes(item), "utf-8")  # type: ignore[arg-type]
        except UnicodeDecodeError as exc:
            raise refuse("bytes that are not UTF-8 text") from exc
    try:
        converted = to_jsonable_python(item)
    except Exception as exc:  # a leaf pydantic cannot write as JSON is refused typed
        raise refuse(f"a {type_name(item)} value") from exc
    if type(converted) is float and not math.isfinite(converted):
        raise refuse("a number that is not finite")
    if not is_json_value(converted):
        raise refuse(f"a {type_name(item)} value")
    return converted


def program_names_refusal(
    value: object, sequence_types: tuple[type, ...] = (tuple,)
) -> Optional[str]:
    """Why value is not a sequence of bare program names, or None when it is one.

    value is held to one of sequence_types exactly, holding only names
    is_plain_name accepts: bare program names, which the backend looks up
    on its own search path, so a path is never a declaration. The text
    returned says what value must be,
    naming the first of sequence_types, and shows value by its repr only
    when it is exactly one of sequence_types holding only plain str; any
    other value is named by its type, since a subclass's repr may raise.
    Each caller puts its own subject in front of the text.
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


def _declared_executables(tool: "AbstractTool", tool_name: str) -> list[JsonValue]:
    """The host programs the tool declares, as the list the request carries.

    The backend resolves them, and only for an isolated dispatch; here the
    declaration is held to its shape, a tuple of bare program names.
    """
    declared = declared_member(tool, "executables", tool_name)
    refusal = program_names_refusal(declared)
    if refusal is not None:
        raise ConfigurationError(f"Tool {tool_name!r}: executables {refusal}")
    return list(declared)


def _declared_path_grants(tool: "AbstractTool", tool_name: str) -> PathGrants:
    """The host paths the tool declares, read once for the request.

    The backend turns them into rules, and only for an isolated dispatch;
    here the declaration is held to its type, a PathGrants, and None grants
    nothing.
    """
    declared = declared_member(tool, "path_grants", tool_name)
    if declared is None:
        return PathGrants()
    if type(declared) is not PathGrants:
        raise ConfigurationError(
            f"Tool {tool_name!r}: path_grants must be a PathGrants, not a "
            f"{type_name(declared)}."
        )
    return declared
