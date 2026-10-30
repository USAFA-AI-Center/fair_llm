# <NOT_REVIEWED>
"""The prompts and resources an MCP server exposes, as plain value types.

An adopter builds these and passes them to MCPServer (prompts= and
resources=). They need no MCP package: the server reads them when it
answers prompts/list, prompts/get, resources/list and resources/read.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Literal, Optional, Tuple

# The two roles MCP allows on a prompt message.
_PromptRole = Literal["user", "assistant"]


@dataclass(frozen=True)
class MCPPromptArgument:
    """One argument a prompt accepts, advertised to the client."""

    name: str
    description: str = ""
    required: bool = False


@dataclass(frozen=True)
class MCPPromptSpec:
    """A prompt the server exposes. messages holds (role, text) pairs with role
    "user" or "assistant"; each text may contain {name} placeholders filled
    from the arguments the client passes to prompts/get."""

    name: str
    description: str
    messages: Tuple[Tuple[_PromptRole, str], ...]
    arguments: Tuple[MCPPromptArgument, ...] = field(default_factory=tuple)

    def render(
        self, arguments: Optional[Dict[str, str]]
    ) -> Tuple[Tuple[_PromptRole, str], ...]:
        """Return the messages with placeholders filled from arguments. A
        placeholder with no matching argument leaves that text unchanged."""
        values = arguments or {}
        rendered: List[Tuple[_PromptRole, str]] = []
        for role, text in self.messages:
            try:
                rendered.append((role, text.format(**values)))
            except (KeyError, IndexError, ValueError):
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
