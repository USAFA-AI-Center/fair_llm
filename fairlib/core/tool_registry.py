# <NOT_REVIEWED>
"""
The tool registry: the one class that holds the tools an agent may call.
"""

from typing import Dict, Iterable, List, Optional, Tuple, Type, TypeVar

from fairlib.core.errors import (
    AmbiguousToolError,
    ConfigurationError,
    ToolGroupNotFoundError,
    ToolNotFoundError,
)
from fairlib.core.interfaces.tools import AbstractTool
from fairlib.core.json_utils import MAX_QUOTED_KEY_CHARS
from fairlib.core.limits import (
    bounded,
    exact_isinstance,
    exact_str,
    exception_text,
    type_name,
)
from fairlib.core.log import get_logger
from fairlib.core.message import FINAL_ANSWER_TOOL
from fairlib.core.tool_declarations import (
    tool_name_refusal,
    validate_network_egress_declaration,
    validate_tool_declarations,
)
from fairlib.core.tool_input_schema import input_json_schema

logger = get_logger(__name__)

_T = TypeVar("_T", bound=AbstractTool)


class ToolRegistry:
    """A tool registry keyed by tool name, with named groups.

    Names must be unique because the planner dispatches on them. get_all_tools
    and get_by_name are the name-keyed surface; get and try_get resolve a tool
    by its class and return a correctly-typed result, so a rename surfaces at
    the type checker rather than as a runtime miss. A group is a named tag over
    registered tools; a tool may belong to several, and get_group returns a
    registry view of one group's tools.

    Tool names: a name is one line with no surrounding whitespace, no lone
    surrogate and no key-value reply label (KEY_VALUE_LABELS, in any ASCII
    letter case), so every reply format can write it, as AbstractTool states;
    final_answer (FINAL_ANSWER_TOOL) is the planner final-answer sentinel and
    must not be registered as a tool.
    """

    def __init__(self) -> None:
        """Start with no tools and no groups."""
        self._tools: Dict[str, AbstractTool] = {}
        self._groups: Dict[str, Tuple[str, ...]] = {}

    def _validate_tool_name(self, tool: AbstractTool) -> None:
        """Refuse a tool whose name is missing, empty, reserved, or not writable in every reply format.

        A name is one line with no surrounding whitespace, holds no lone
        surrogate, and holds none of KEY_VALUE_LABELS under fold_label_case,
        also inside a word, so a JSON reply and a key-value reply can both
        write it and read it back whole.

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
                "surrounding whitespace, no lone surrogate and no key-value "
                "reply label, so every reply format can write it."
            )

    def _validate_input_schema(self, tool: AbstractTool) -> None:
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

    def register_tool(self, tool: AbstractTool) -> None:
        """Add a tool to the registry, keyed by its name.

        Args:
            tool: The tool to register.

        Raises:
            ConfigurationError: if the name or the input schema is refused, the
                tool does not hold a member AbstractTool requires, a tool is
                already registered under that name, or a declaration is
                malformed.
        """
        self._validate_tool_name(tool)
        self._validate_input_schema(tool)
        self._register_tool(tool)

    def _register_tool(self, tool: AbstractTool) -> None:
        """Store a tool whose name and input schema have passed, validating its declarations.

        A second tool under an existing name would shadow the first and make
        dispatch ambiguous, so it is a ConfigurationError.
        """
        validate_tool_declarations(tool)
        if tool.name in self._tools:
            raise ConfigurationError(
                f"A tool named '{tool.name}' is already registered; tool names must be "
                f"unique so the planner can dispatch by name without ambiguity."
            )
        validate_network_egress_declaration(
            getattr(tool, "network_egress", None), tool_name=tool.name
        )
        logger.debug(f"Registering tool: {tool.name}")
        self._tools[tool.name] = tool

    def get_all_tools(self) -> Dict[str, AbstractTool]:
        """A snapshot of every tool by name; mutating it does not change the registry."""
        return dict(self._tools)

    def register_group(self, name: str, tools: Iterable[AbstractTool]) -> None:
        """Register a named group of related tools.

        A tool not yet present is registered; an already-registered instance is
        only tagged into the group, so a tool may belong to several groups. The
        whole group is validated before anything is mutated, so a failed call
        leaves the registry untouched.

        Args:
            name: The group's name.
            tools: The tools that make up the group.

        Raises:
            ConfigurationError: if the group name is already taken, the group is
                empty, a member would be refused by register_tool or collides by
                name with a different already-registered tool, or the call lists
                two different tools under one name.
        """
        if name in self._groups:
            raise ConfigurationError(
                f"A tool group named '{name}' is already registered."
            )
        registered = self.get_all_tools()
        members: List[str] = []
        to_register: List[AbstractTool] = []
        seen: Dict[str, AbstractTool] = {}
        for tool in tools:
            validate_tool_declarations(tool)
            self._validate_tool_name(tool)
            self._validate_input_schema(tool)
            validate_network_egress_declaration(
                getattr(tool, "network_egress", None), tool_name=tool.name
            )
            existing = registered.get(tool.name)
            if existing is not None and existing is not tool:
                raise ConfigurationError(
                    f"Group '{name}' includes a tool named '{tool.name}', but a "
                    f"different tool is already registered under that name."
                )
            batch = seen.get(tool.name)
            if batch is not None and batch is not tool:
                raise ConfigurationError(
                    f"Group '{name}' lists two different tools under the name "
                    f"'{tool.name}'."
                )
            if batch is not None:
                continue
            seen[tool.name] = tool
            members.append(tool.name)
            if existing is None:
                to_register.append(tool)
        if not members:
            raise ConfigurationError(
                f"Tool group '{name}' must contain at least one tool."
            )
        for tool in to_register:
            self.register_tool(tool)
        self._groups[name] = tuple(members)

    def get_group(self, name: str) -> "ToolRegistry":
        """Return a new ToolRegistry holding the same instances as the named group.

        Args:
            name: The group's name.

        Returns:
            A new ToolRegistry containing only the group's tools.

        Raises:
            ToolGroupNotFoundError: no group is registered under name.
        """
        if name not in self._groups:
            raise ToolGroupNotFoundError(
                f"No tool group is registered under the name '{name}'."
            )
        view = ToolRegistry()
        for tool_name in self._groups[name]:
            view.register_tool(self.get_by_name(tool_name))
        return view

    def _match_by_type(self, tool_type: Type[_T]) -> List[_T]:
        """Return every registered tool that is an instance of tool_type.

        Shared resolver for get and try_get: it raises on ambiguity so both
        getters reject a non-unique type identically, and they differ only in
        how they treat zero matches.
        """
        matches = [t for t in self.get_all_tools().values() if isinstance(t, tool_type)]
        if len(matches) > 1:
            names = ", ".join(sorted(t.name for t in matches))
            raise AmbiguousToolError(
                f"{len(matches)} registered tools are instances of "
                f"{tool_type.__name__} ({names}); look up by name instead."
            )
        return matches

    def get(self, tool_type: Type[_T]) -> _T:
        """Return the single registered tool that is an instance of tool_type,
        typed as tool_type.

        Raises:
            ToolNotFoundError: no registered tool is an instance of tool_type.
            AmbiguousToolError: more than one is; tool_type is not a unique key,
                so look the tool up by name instead.
        """
        matches = self._match_by_type(tool_type)
        if not matches:
            raise ToolNotFoundError(
                f"No registered tool is an instance of {tool_type.__name__}."
            )
        return matches[0]

    def try_get(self, tool_type: Type[_T]) -> Optional[_T]:
        """Like get, but return None when no tool matches tool_type.

        Still raises AmbiguousToolError when more than one matches: an ambiguous
        type is a wiring error regardless of whether the caller treated absence
        as optional.
        """
        matches = self._match_by_type(tool_type)
        return matches[0] if matches else None

    def get_by_name(self, name: str) -> AbstractTool:
        """Return the registered tool with this name, the lookup the planner
        dispatches on. Raises rather than returning None so a missing tool is
        a typed failure on the same channel as the type-safe getters.

        Raises:
            ToolNotFoundError: no tool is registered under name.
        """
        tool = self._tools.get(name)
        if tool is None:
            raise ToolNotFoundError(f"No tool is registered under the name '{name}'.")
        return tool
