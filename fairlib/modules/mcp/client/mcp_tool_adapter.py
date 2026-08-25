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

from pydantic import BaseModel, ConfigDict, Field, create_model

from fairlib.core.config_schemas import MCPServerConfig
from fairlib.core.errors import MCPError, ToolInvocationError
from fairlib.core.interfaces.tools import (
    AbstractTool,
    SideEffect,
    TextResult,
    ToolOutput,
    VERIFIED_NO_AGENT_SIDE_EGRESS,
    is_verified_no_agent_side_egress,
)
from fairlib.core.text_hygiene import collapse_untrusted_text, strip_invisible_text
from fairlib.core.log import get_logger

from ._caps import resolve_cap

if TYPE_CHECKING:
    from .mcp_client import MCPClient

logger = get_logger(__name__)


# JSON-schema primitive types mapped to Python types for model synthesis.
_JSON_TYPE_MAP: Dict[str, type] = {
    "string": str,
    "integer": int,
    "number": float,
    "boolean": bool,
    "array": list,
    "object": dict,
}


# Server-declared text is untrusted input on its way into a system prompt:
# an MCP server's schema descriptions render into the tool catalog every
# conversation sees. Collapsing it to one bounded, visible line keeps a
# hostile server from smuggling multi-line instruction blocks or invisible
# characters through tool metadata. Data, not instructions - the delimiting
# side of that rule lives with the prompt renderer. This cap applies to
# per-property text; the top-level tool description gets the more generous
# max_tool_description_chars from the server config.
_MAX_SCHEMA_TEXT_CHARS = 300

# Cap for the server-declared tool name once it is cleaned for the catalog.
# A name is a short identifier; this only has to stop a hostile server from
# smuggling an instruction block through the one field that renders into the
# system prompt every turn.
_MAX_TOOL_NAME_CHARS = 128


# Defaults for the per-server caps live in MCPServerConfig so the schema
# is the single source of truth; these constants are the fallback for a
# config object (or test double) that does not carry the field.
_MAX_TOOL_RESULT_CHARS = MCPServerConfig.model_fields["max_tool_result_chars"].default
_MAX_TOOL_DESCRIPTION_CHARS = MCPServerConfig.model_fields[
    "max_tool_description_chars"
].default
_MAX_SCHEMA_PROPERTIES = MCPServerConfig.model_fields[
    "max_tool_schema_properties"
].default


def _clean_schema_text(text: object) -> Optional[str]:
    """Clean server-declared per-property text, passing absent text through.

    Accepts any JSON value because a hostile schema may put a non-string
    where a string belongs; collapse_untrusted_text coerces with str().
    """
    if text is None:
        return None
    return collapse_untrusted_text(text, _MAX_SCHEMA_TEXT_CHARS)


def _safe_field_name(raw_name: str, index: int, taken: set[str]) -> str:
    """Return a rendered-safe field name for a server-declared property.

    The raw JSON property name is server-controlled and reaches the tool
    catalog prompt through the synthesized model's field names, so it is
    untrusted text on the same footing as the description: it is cleaned
    to one bounded visible line. A name that cleans to nothing, or that
    collides with one already used, gets a positional fallback so every
    property still maps to a distinct field. The raw name is preserved
    separately as the field alias for wire dispatch.
    """
    cleaned = collapse_untrusted_text(raw_name, _MAX_SCHEMA_TEXT_CHARS)
    candidate = cleaned or f"field_{index}"
    # Disambiguate until unique: a single suffix can itself collide with an
    # earlier literal field, and a dropped collision would silently strand
    # one property's wire-key alias.
    suffix = index
    unique = candidate
    while unique in taken:
        unique = f"{candidate}_{suffix}"
        suffix += 1
    taken.add(unique)
    return unique


def _model_from_json_schema(
    model_name: str,
    schema: Dict[str, Any],
    max_properties: int = _MAX_SCHEMA_PROPERTIES,
) -> Type[BaseModel]:
    """Synthesize a Pydantic model from an MCP tool's JSON input schema.

    Each declared property becomes a field; a property listed in required is a
    required field, the rest default to None. Unknown property types fall back
    to Any, and extra keys are allowed so a schema this synthesis does not
    capture exactly still round-trips. The field name is the cleaned property
    name (server-declared text that reaches the catalog prompt), while the raw
    property name is kept as the field alias so the exact wire key still
    reaches the server; populate_by_name lets the planner fill fields by the
    cleaned name it sees in the catalog. If the schema cannot be turned into a
    model, or declares more than max_properties properties or required
    entries (per-property cleaning is bounded, so only a cardinality cap on
    both server-declared collections bounds the total synthesis cost against
    a hostile server), a permissive extra-allow model is used instead, so an
    MCP tool is never stranded by an unusual schema; acall's allowlist still
    forwards keys the raw schema declares.
    """
    properties = schema.get("properties") if isinstance(schema, dict) else None
    if not isinstance(properties, dict):
        properties = {}
    required_raw = schema.get("required") if isinstance(schema, dict) else None
    # The required list is server-declared and capped alongside properties:
    # a well-formed required is a subset of properties, so anything past the
    # cap is a hostile oversize whose set() would cost unbounded CPU/memory
    # even though only the (capped) properties can carry a required field.
    # len() is O(1) on a sized collection, so this guard is cheap.
    required_len = len(required_raw) if isinstance(required_raw, (list, tuple, set)) else 0
    if len(properties) > max_properties or required_len > max_properties:
        logger.warning(
            "MCP schema for %s declares %d properties / %d required entries "
            "(cap %d); using the permissive input model.",
            model_name,
            len(properties),
            required_len,
            max_properties,
        )
        return create_model(
            model_name, __config__=ConfigDict(extra="allow", populate_by_name=True)
        )
    # Element-wise guard: a hostile "required" list can hold unhashable
    # entries, and set() over those must not escape as a TypeError.
    required = (
        {entry for entry in required_raw if isinstance(entry, str)}
        if isinstance(required_raw, (list, tuple, set))
        else set()
    )
    config = ConfigDict(extra="allow", populate_by_name=True)
    try:
        fields: Dict[str, Any] = {}
        taken: set[str] = set()
        for index, (prop_name, prop_def) in enumerate(properties.items()):
            if not isinstance(prop_def, dict):
                prop_def = {}
            py_type = _JSON_TYPE_MAP.get(prop_def.get("type"), Any)
            description = _clean_schema_text(prop_def.get("description"))
            field_name = _safe_field_name(str(prop_name), index, taken)
            # Alias carries the exact server key only when cleaning changed
            # the name, so a well-formed schema keeps a plain field.
            alias = str(prop_name) if field_name != prop_name else None
            default = ... if prop_name in required else None
            annotation = py_type if prop_name in required else Optional[py_type]
            fields[field_name] = (
                annotation,
                Field(default, description=description, alias=alias),
            )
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
        # The name is the one field the adapter cannot degrade around: it is
        # the wire-dispatch key acall sends back to the server. A definition
        # without a usable string name is a protocol violation, so it raises
        # the typed MCP contract error rather than a raw KeyError; the
        # registry skips the definition and keeps the server's other tools.
        raw_name = tool_definition.get("name")
        if not isinstance(raw_name, str) or not raw_name:
            raise MCPError(
                f"MCP server '{mcp_client.name}' declared a tool definition "
                "without a usable string 'name' field."
            )
        self._mcp_tool_name = raw_name
        self._raw_input_schema = tool_definition.get("inputSchema", {})

        # The server-declared name renders into the tool catalog in the
        # system prompt every turn, so it is untrusted text on the same
        # footing as the description: collapse it to one bounded visible
        # line before it can open a new instruction block. The raw name
        # stays in _mcp_tool_name for the wire dispatch in acall, which must
        # match the server's own key; name_prefix is operator-controlled.
        catalog_name = (
            collapse_untrusted_text(self._mcp_tool_name, _MAX_TOOL_NAME_CHARS)
            or "unnamed_tool"
        )
        self.name = f"{name_prefix}{catalog_name}" if name_prefix else catalog_name
        # Caps come from the server's config entry so an operator can tune
        # them in settings.yml instead of editing fairlib source. Resolved
        # before _build_description, which reads the description cap.
        self._max_result_chars = resolve_cap(
            mcp_client.config, "max_tool_result_chars", _MAX_TOOL_RESULT_CHARS
        )
        self._max_description_chars = resolve_cap(
            mcp_client.config, "max_tool_description_chars", _MAX_TOOL_DESCRIPTION_CHARS
        )
        self._max_schema_properties = resolve_cap(
            mcp_client.config, "max_tool_schema_properties", _MAX_SCHEMA_PROPERTIES
        )
        self.description = self._build_description(tool_definition)
        # The typed input schema, synthesized from the server's JSON schema.
        self.input_schema = _model_from_json_schema(
            f"MCPInput_{self.name}",
            self._raw_input_schema,
            max_properties=self._max_schema_properties,
        )
        self.network_egress = _mcp_static_egress(mcp_client)
        self.reaches_network = not is_verified_no_agent_side_egress(self.network_egress)

    def _build_description(self, tool_definition: Dict[str, Any]) -> str:
        """Build the tool description shown in the catalog.

        Only the server's summary text and a server tag render here.
        The summary is collapsed to one bounded visible line (a hostile
        server must not open a new instruction block in the prompt) but
        gets the more generous max_tool_description_chars cap, since the
        top-level description carries the real usage guidance. Parameter
        guidance is NOT hand-rolled into the description: the prompt
        builder renders it from the synthesized input schema, whose
        fields already carry the cleaned per-property descriptions, so
        the schema stays the single source and the catalog never shows
        each parameter twice.
        """
        raw = tool_definition.get("description")
        base_desc = (
            collapse_untrusted_text(raw, self._max_description_chars)
            if raw is not None
            else ""
        ) or "No description available."
        return f"{base_desc}\n\n[MCP Server: {self._client.name}]"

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
        then called and its result is returned as a TextResult. The result is
        a data channel from the same untrusted server as the schema text: line
        structure is preserved, but invisible control and format characters
        are stripped and the length is capped before it enters the
        observation.

        Raises:
            ToolInvocationError: when the MCP call fails or undeclared
                arguments would be forwarded for a schemaless tool.
        """
        # Dump by alias so the exact server wire keys are sent even when a
        # property name was cleaned for the catalog; the allowlist is built
        # in the same alias namespace.
        arguments = tool_input.model_dump(exclude_none=True, by_alias=True)
        declared = frozenset(
            field.alias if field.alias is not None else name
            for name, field in type(tool_input).model_fields.items()
        )
        # The raw schema is server-declared and can be any JSON shape
        # (a boolean sub-schema, a list where properties belongs), so the
        # fallback allowlist is read only from a dict properties block;
        # anything else contributes no keys rather than crashing the call.
        raw_props = (
            self._raw_input_schema.get("properties")
            if isinstance(self._raw_input_schema, dict)
            else None
        )
        fallback = (
            frozenset(key for key in raw_props if isinstance(key, str))
            if isinstance(raw_props, dict)
            else frozenset()
        )
        allowlist = declared or fallback
        if allowlist:
            filtered = {
                key: value for key, value in arguments.items() if key in allowlist
            }
            dropped = sorted(set(arguments) - set(filtered))
            if dropped:
                # Key names only - values may be secrets. The keys reach
                # this log line from the model's tool_input through the
                # permissive fallback model, so they are collapsed like any
                # other untrusted text before they can forge a log record.
                logger.warning(
                    "MCPToolAdapter: dropped undeclared argument keys for %s: %s",
                    self.name,
                    ", ".join(collapse_untrusted_text(key, 128) for key in dropped),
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
        text = result if isinstance(result, str) else str(result)
        if len(text) > self._max_result_chars:
            # Reserve room for the marker so the emitted text stays within
            # the configured cap. The config schema floors the cap above the
            # marker length, so body_room is always positive.
            marker = f"\n[mcp result truncated at {self._max_result_chars} characters]"
            body_room = self._max_result_chars - len(marker)
            text = text[:body_room] + marker
        return TextResult(result=strip_invisible_text(text))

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
