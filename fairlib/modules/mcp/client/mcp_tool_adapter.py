# fairlib/modules/mcp/client/mcp_tool_adapter.py
"""
Adapter that wraps an MCP tool as a fair_llm AbstractTool.

An MCP tool is presented to the rest of the framework through the same typed
contract as a native tool: a Pydantic input schema synthesized from the
server's JSON schema, a side-effect class, a capability hook, and an async
call. An agent cannot tell that the tool lives behind an MCP server rather
than in process. The executor owns input normalization, so this adapter no longer
parses raw strings itself; acall receives the validated input model, turns it
back into the MCP arguments dict, and calls the server.
"""

from typing import Any, Dict, Optional, Type, TYPE_CHECKING
from urllib.parse import urlparse
import logging

from pydantic import BaseModel, ConfigDict, create_model

from fairlib.core.errors import ToolInvocationError
from fairlib.core.interfaces.tools import (
    AbstractTool,
    SideEffect,
    TextResult,
    ToolOutput,
    VERIFIED_NO_AGENT_SIDE_EGRESS,
    is_verified_no_agent_side_egress,
)

if TYPE_CHECKING:
    from .mcp_client import MCPClient

logger = logging.getLogger(__name__)


# JSON-schema primitive types mapped to Python types for model synthesis.
_JSON_TYPE_MAP: Dict[str, type] = {
    "string": str,
    "integer": int,
    "number": float,
    "boolean": bool,
    "array": list,
    "object": dict,
}


def _model_from_json_schema(model_name: str, schema: Dict[str, Any]) -> Type[BaseModel]:
    """Synthesize a Pydantic model from an MCP tool's JSON input schema.

    Each declared property becomes a field; a property listed in required is a
    required field, the rest default to None. Unknown property types fall back
    to Any, and extra keys are allowed so a schema this synthesis does not
    capture exactly still round-trips. If the schema cannot be turned into a
    model (for example a property name that is not a valid identifier), a
    permissive extra-allow model is used instead, so an MCP tool is never
    stranded by an unusual schema.
    """
    properties = schema.get("properties", {}) if isinstance(schema, dict) else {}
    required = set(schema.get("required", [])) if isinstance(schema, dict) else set()
    config = ConfigDict(extra="allow")
    try:
        fields: Dict[str, Any] = {}
        for prop_name, prop_def in properties.items():
            py_type = _JSON_TYPE_MAP.get((prop_def or {}).get("type"), Any)
            if prop_name in required:
                fields[prop_name] = (py_type, ...)
            else:
                fields[prop_name] = (Optional[py_type], None)
        return create_model(model_name, __config__=config, **fields)
    except Exception:
        return create_model(model_name, __config__=config)


def _mcp_static_egress(mcp_client: "MCPClient") -> object:
    """Declare static SSE server host when known; stdio uses verified-no-TCP sentinel."""
    config = mcp_client.config
    transport = getattr(config, "transport", None)
    if transport == "stdio":
        return VERIFIED_NO_AGENT_SIDE_EGRESS
    if transport == "sse" and config.url:
        parsed = urlparse(config.url)
        if parsed.hostname:
            port = parsed.port or (443 if parsed.scheme == "https" else 80)
            return ((parsed.hostname, port),)
        return None
    return None


class MCPToolAdapter(AbstractTool):
    """
    Wraps an MCP tool to conform to the AbstractTool interface.

    This adapter allows tools discovered from MCP servers to work with
    fair_llm's existing ToolExecutor without any modifications.
    """

    output_schema = TextResult
    # An MCP tool runs on a remote server, so it is always external from the
    # agent's point of view. What it actually does to the world is the server's
    # concern; the conservative class keeps it sequential and uncached.
    side_effect = SideEffect.EXTERNAL

    def __init__(
        self,
        mcp_client: "MCPClient",
        tool_definition: Dict[str, Any],
        name_prefix: str = "",
    ):
        """
        Initialize the adapter.

        Args:
            mcp_client: The MCPClient connected to the tool's server.
            tool_definition: Tool definition from MCP (name, description, inputSchema).
            name_prefix: Optional prefix for the tool name (e.g., "mcp_filesystem_").
        """
        self._client = mcp_client
        self._mcp_tool_name = tool_definition["name"]
        self._raw_input_schema = tool_definition.get("inputSchema", {})

        # Set AbstractTool attributes
        self.name = (
            f"{name_prefix}{self._mcp_tool_name}"
            if name_prefix
            else self._mcp_tool_name
        )
        self.description = self._build_description(tool_definition)
        # The typed input schema, synthesized from the server's JSON schema.
        self.input_schema = _model_from_json_schema(
            f"MCPInput_{self.name}", self._raw_input_schema
        )
        self.network_egress = _mcp_static_egress(mcp_client)
        self.reaches_network = not is_verified_no_agent_side_egress(self.network_egress)

    def _build_description(self, tool_definition: Dict[str, Any]) -> str:
        """Build a rich description including schema info."""
        base_desc = tool_definition.get("description", "No description available.")

        # Add input schema info for better LLM understanding
        schema = tool_definition.get("inputSchema", {})
        if schema.get("properties"):
            props = schema["properties"]
            required = schema.get("required", [])

            params_desc = []
            for prop_name, prop_def in props.items():
                req = " (required)" if prop_name in required else " (optional)"
                prop_type = prop_def.get("type", "any")
                prop_desc = prop_def.get("description", "")
                params_desc.append(f"  - {prop_name}{req}: {prop_type}. {prop_desc}")

            if params_desc:
                base_desc += "\n\nInput Parameters:\n" + "\n".join(params_desc)

        base_desc += f"\n\n[MCP Server: {self._client.name}]"
        return base_desc

    async def acall(self, tool_input: BaseModel) -> ToolOutput:
        """
        Execute the MCP tool over the validated input model.

        The input model is turned back into the arguments dict the MCP server
        expects (unset optional fields are dropped). Only keys declared on the
        synthesized input schema (or, when synthesis produced an empty model,
        on the original JSON-schema properties) are forwarded, so extra=allow
        validation cannot smuggle undeclared attacker keys to the remote
        server. If neither source declares fields but the dump still has keys,
        the call is refused rather than forwarding an open bag. The server is
        then called and its result is returned as a TextResult.

        Raises:
            ToolInvocationError: when the MCP call fails or undeclared
                arguments would be forwarded for a schemaless tool.
        """
        arguments = tool_input.model_dump(exclude_none=True)
        declared = frozenset(type(tool_input).model_fields)
        raw_props = frozenset((self._raw_input_schema or {}).get("properties") or {})
        allowlist = declared or raw_props
        if allowlist:
            filtered = {
                key: value for key, value in arguments.items() if key in allowlist
            }
            dropped = sorted(set(arguments) - set(filtered))
            if dropped:
                # Key names only - values may be secrets.
                logger.warning(
                    "MCPToolAdapter: dropped undeclared argument keys for %s: %s",
                    self.name,
                    ", ".join(dropped),
                )
            arguments = filtered
        elif arguments:
            raise ToolInvocationError(
                f"MCP tool '{self._mcp_tool_name}' has no declared input "
                "fields; refusing to forward undeclared arguments.",
                tool_name=self.name,
                raw_output="undeclared keys present on schemaless tool",
            )
        try:
            result = await self._client.call_tool(self._mcp_tool_name, arguments)
        except Exception as e:
            raise ToolInvocationError(
                f"Error calling MCP tool '{self._mcp_tool_name}': {e}",
                tool_name=self.name,
                raw_output=str(e),
            ) from e
        return TextResult(result=result if isinstance(result, str) else str(result))

    @property
    def raw_input_schema(self) -> Dict[str, Any]:
        """Return the original MCP JSON schema for this tool's input."""
        return self._raw_input_schema

    @property
    def mcp_server_name(self) -> str:
        """Return the name of the MCP server this tool comes from."""
        return self._client.name

    @property
    def mcp_tool_name(self) -> str:
        """Return the original MCP tool name (without prefix)."""
        return self._mcp_tool_name
