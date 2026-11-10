# <NOT_REVIEWED>
# fairlib/core/mcp_specs.py
"""The prompts and resources an MCP server exposes, as plain value types.

An adopter builds these and passes them to MCPServer (prompts= and
resources=). They need no MCP package: the server reads them when it
answers prompts/list, prompts/get, resources/list and resources/read.
Each refuses a field of the wrong type with ConfigurationError when it is
built, so a bad spec fails where it is written, not at a client's request.
A placeholder in a prompt's text that does not render is left as written,
so a client's prompts/get answers rather than failing on it.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Literal, Optional, Tuple, get_args

from fairlib.core.errors import ConfigurationError
from fairlib.core.limits import type_name

# The key a fairlib MCP server sets to True in a tool error's _meta when a
# check refused the call rather than the call running and failing; a fairlib
# client reads a refusal from it and from nothing else, so another server's
# error reads as a failure.
MCP_REFUSED_META_KEY = "fairlib/refused"

# The two roles MCP allows on a prompt message.
_PromptRole = Literal["user", "assistant"]
_PROMPT_ROLES = get_args(_PromptRole)


def _require_str(owner: str, name: str, value: object, *, nonempty: bool) -> None:
    """Refuse a field that is not an exact str, or an empty one where text is required."""
    if type(value) is not str:
        raise ConfigurationError(
            f"{owner}.{name} must be a str, not a {type_name(value)}."
        )
    if nonempty and not value:
        raise ConfigurationError(f"{owner}.{name} must not be empty.")


@dataclass(frozen=True)
class MCPPromptArgument:
    """One argument a prompt accepts, advertised to the client."""

    name: str
    description: str = ""
    required: bool = False

    def __post_init__(self) -> None:
        _require_str("MCPPromptArgument", "name", self.name, nonempty=True)
        _require_str(
            "MCPPromptArgument", "description", self.description, nonempty=False
        )
        if type(self.required) is not bool:
            raise ConfigurationError(
                "MCPPromptArgument.required must be a bool, not a "
                f"{type_name(self.required)}."
            )


@dataclass(frozen=True)
class MCPPromptSpec:
    """A prompt the server exposes. messages holds (role, text) pairs with role
    "user" or "assistant"; each text may contain {name} placeholders filled
    from the arguments the client passes to prompts/get."""

    name: str
    description: str
    messages: Tuple[Tuple[_PromptRole, str], ...]
    arguments: Tuple[MCPPromptArgument, ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        _require_str("MCPPromptSpec", "name", self.name, nonempty=True)
        _require_str("MCPPromptSpec", "description", self.description, nonempty=False)
        if type(self.messages) is not tuple:
            raise ConfigurationError(
                "MCPPromptSpec.messages must be a tuple of (role, text) pairs, "
                f"not a {type_name(self.messages)}."
            )
        for index, message in enumerate(self.messages):
            where = f"MCPPromptSpec.messages[{index}]"
            if type(message) is not tuple:
                raise ConfigurationError(
                    f"{where} must be a (role, text) tuple, not a {type_name(message)}."
                )
            if len(message) != 2:
                raise ConfigurationError(
                    f"{where} must be a (role, text) pair; it holds "
                    f"{len(message)} items."
                )
            role, text = message
            if type(role) is not str:
                raise ConfigurationError(
                    f"{where} role must be a str, not a {type_name(role)}."
                )
            if role not in _PROMPT_ROLES:
                raise ConfigurationError(
                    f"{where} has role {role!r}; MCP allows 'user' or "
                    "'assistant' on a prompt message."
                )
            if type(text) is not str:
                raise ConfigurationError(
                    f"{where} text must be a str, not a {type_name(text)}."
                )
        if type(self.arguments) is not tuple:
            raise ConfigurationError(
                "MCPPromptSpec.arguments must be a tuple of MCPPromptArgument, "
                f"not a {type_name(self.arguments)}."
            )
        for index, argument in enumerate(self.arguments):
            if type(argument) is not MCPPromptArgument:
                raise ConfigurationError(
                    f"MCPPromptSpec.arguments[{index}] must be an "
                    f"MCPPromptArgument, not a {type_name(argument)}."
                )
        names: set[str] = set()
        for argument in self.arguments:
            if argument.name in names:
                raise ConfigurationError(
                    f"MCPPromptSpec.arguments names {argument.name!r} twice."
                )
            names.add(argument.name)

    def render(
        self, arguments: Optional[Dict[str, str]]
    ) -> Tuple[Tuple[_PromptRole, str], ...]:
        """Return the messages with placeholders filled from arguments.

        A placeholder with no matching argument, or one that does not render
        (an attribute or index the value lacks), leaves that text unchanged.
        """
        values = arguments or {}
        rendered: List[Tuple[_PromptRole, str]] = []
        for role, text in self.messages:
            try:
                rendered.append((role, text.format(**values)))
            except (AttributeError, IndexError, KeyError, TypeError, ValueError):
                rendered.append((role, text))
        return tuple(rendered)


@dataclass(frozen=True)
class MCPResourceSpec:
    """A text resource the server exposes. uri must include a scheme, for
    example "fairlib://policy/grading", because MCP identifies a resource by
    its URI."""

    uri: str
    name: str
    text: str
    description: str = ""
    mime_type: str = "text/plain"

    def __post_init__(self) -> None:
        _require_str("MCPResourceSpec", "uri", self.uri, nonempty=True)
        for name in ("name", "text", "description", "mime_type"):
            _require_str("MCPResourceSpec", name, getattr(self, name), nonempty=False)
