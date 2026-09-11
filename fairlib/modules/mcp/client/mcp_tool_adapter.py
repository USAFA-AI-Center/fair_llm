# fairlib/modules/mcp/client/mcp_tool_adapter.py
"""
Adapter that wraps an MCP tool as a fair_llm AbstractTool.

An MCP tool is presented through the same typed contract as a native tool: a
Pydantic input schema synthesized from the server's JSON schema, a side-effect
class, and an async call. The executor owns input normalization; acall receives
the validated input model, turns it back into the MCP arguments dict, and calls
the server.
"""

from typing import TYPE_CHECKING, Any, Dict, Optional, Type
from urllib.parse import urlparse

from pydantic import BaseModel, ConfigDict, Field, create_model

from fairlib.core.errors import MCPError, ToolInvocationError
from fairlib.core.interfaces.tools import (
    AbstractTool,
    SideEffect,
    TextResult,
    ToolOutput,
    is_verified_no_agent_side_egress,
)
from fairlib.core.limits import exception_text, limit
from fairlib.core.log import get_logger
from fairlib.core.text_hygiene import collapse_untrusted_text, strip_invisible_text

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


def _json_schema_type(type_decl: Any) -> type:
    """Map a JSON Schema type (string or union array) to a Python type.

    Type arrays such as ``["string", "null"]`` used to raise TypeError
    (unhashable list) and collapse the whole model to empty ``extra=allow``.
    Prefer the first non-null mapped type; fall back to Any.
    """
    if isinstance(type_decl, list):
        for entry in type_decl:
            if entry == "null":
                continue
            mapped = _JSON_TYPE_MAP.get(entry)
            if mapped is not None:
                return mapped
        return Any
    return _JSON_TYPE_MAP.get(type_decl, Any)


def _schema_text_cap() -> int:
    return limit("limits", "mcp", "max_schema_text_chars")


def _config_cap(config: object, field: str) -> int:
    """A positive integer cap from the server config, else 0 (unlimited)."""
    value = getattr(config, field, None)
    return value if isinstance(value, int) and value > 0 else 0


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
    cleaned = collapse_untrusted_text(raw_name, _schema_text_cap())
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
    max_properties: int = 0,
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
    required_len = (
        len(required_raw) if isinstance(required_raw, (list, tuple, set)) else 0
    )
    if max_properties > 0 and (
        len(properties) > max_properties or required_len > max_properties
    ):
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
            py_type = _json_schema_type(prop_def.get("type"))
            # Server-declared text renders into the tool catalog; one line,
            # bounded by limits.mcp.max_schema_text_chars.
            raw_description = prop_def.get("description")
            description = (
                None
                if raw_description is None
                else collapse_untrusted_text(raw_description, _schema_text_cap())
            )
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
    """Return the tool's static egress declaration.

    SSE names the remote host/port when the URL has a hostname. Stdio is
    *not* verified-no-egress: the child process keeps host agency (filesystem,
    network, env), so undeclared egress must not skip agent policy. Unknown
    transports return None.
    """
    config = mcp_client.config
    transport = getattr(config, "transport", None)
    if transport == "stdio":
        return None
    if transport == "sse" and config.url:
        parsed = urlparse(config.url)
        if parsed.hostname:
            port = parsed.port or (443 if parsed.scheme == "https" else 80)
            return ((parsed.hostname, port),)
        return None
    return None


class MCPToolAdapter(AbstractTool):
    """
    Wraps an MCP tool as an AbstractTool so ToolExecutor can run it like any
    native tool.
    """

    output_schema = TextResult
    # An MCP tool runs on a remote server, so it is external from the agent's
    # point of view; the conservative class keeps it sequential and uncached.
    side_effect = SideEffect.EXTERNAL
    required_capability = "mcp.call"

    def __init__(
        self,
        mcp_client: "MCPClient",
        tool_definition: Dict[str, Any],
        name_prefix: str = "",
    ):
        """
        Args:
            mcp_client: The MCPClient connected to the tool's server.
            tool_definition: Tool definition from MCP (name, description, inputSchema).
            name_prefix: Optional prefix for the tool name, for example "mcp_filesystem_".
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
            collapse_untrusted_text(
                self._mcp_tool_name, limit("limits", "mcp", "max_tool_name_chars")
            )
            or "unnamed_tool"
        )
        self.name = f"{name_prefix}{catalog_name}" if name_prefix else catalog_name
        # Caps come from the server's config entry so an operator can tune
        # them in settings.yml instead of editing fairlib source. Resolved
        # before _build_description, which reads the description cap.
        self._max_description_chars = _config_cap(
            mcp_client.config, "max_tool_description_chars"
        )
        self._max_schema_properties = _config_cap(
            mcp_client.config, "max_tool_schema_properties"
        )
        self.description = self._build_description(tool_definition)
        self.input_schema = _model_from_json_schema(
            f"MCPInput_{self.name}",
            self._raw_input_schema,
            max_properties=self._max_schema_properties,
        )
        self.network_egress = _mcp_static_egress(mcp_client)
        # Stdio MCP children retain host agency; treat as network-reaching so
        # restrictive allowlists cannot skip them via a no-egress label.
        transport = getattr(mcp_client.config, "transport", None)
        if transport == "stdio":
            self.reaches_network = True
        else:
            self.reaches_network = not is_verified_no_agent_side_egress(
                self.network_egress
            )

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
        Call the MCP tool with the validated input model and return its result
        as a TextResult.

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
            text = exception_text(e)
            raise ToolInvocationError(
                f"Error calling MCP tool '{self._mcp_tool_name}': {text}",
                tool_name=self.name,
                raw_output=text,
            ) from e
        text = result if isinstance(result, str) else str(result)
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
        """Return the original MCP tool name without the registry prefix."""
        return self._mcp_tool_name
