# <NOT_REVIEWED>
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

from fairlib.core.errors import (
    MCPError,
    ToolInputValidationError,
    ToolInvocationError,
)
from fairlib.core.interfaces.tools import AbstractTool
from fairlib.core.limits import (
    exact_isinstance,
    exact_str,
    exception_text,
    exception_type_name,
    limit,
)
from fairlib.core.log import get_logger
from fairlib.core.prompts.schema_render import (
    NO_FIELDS_CLOSED_LINE,
    render_schema_hint,
    undeclared_keys_message,
)
from fairlib.core.text_hygiene import LONE_SURROGATE, collapse_untrusted_text
from fairlib.core.tool_declarations import (
    VERIFIED_NO_AGENT_SIDE_EGRESS,
    is_verified_no_agent_side_egress,
)
from fairlib.core.tool_input_schema import UnlistedKeysInput
from fairlib.core.types import MediaResult, SideEffect, ToolCallContext, ToolOutput
from fairlib.modules.mcp.client.mcp_client import render_server_text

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


def _schema_text_cap() -> int:
    return limit("limits", "mcp", "max_schema_text_chars")


def _config_cap(config: object, field: str) -> int:
    """A positive integer cap from the server config, else 0 (unlimited)."""
    value = getattr(config, field, None)
    return value if isinstance(value, int) and value > 0 else 0


def _display_name(raw_name: str, index: int, taken: set[str]) -> str:
    """Return the key the catalog shows, and the model writes, for a server-declared property.

    The raw JSON property name is server-controlled and reaches the tool
    catalog prompt, so it is untrusted text on the same footing as the
    description: it is cleaned to one bounded visible line. A name that is
    already clean is its own key. Any other name gets its cleaned text, or
    a positional fallback when that is empty, suffixed until it differs
    from every raw property name and every key already chosen, so no two
    properties share a key and no key is another property's wire name.
    """
    cleaned = collapse_untrusted_text(raw_name, _schema_text_cap())
    if cleaned == raw_name and cleaned:
        return cleaned
    candidate = cleaned or f"field_{index}"
    suffix = index
    unique = candidate
    while unique in taken:
        unique = f"{candidate}_{suffix}"
        suffix += 1
    taken.add(unique)
    return unique


# Keywords that describe a schema's input outside its top-level properties,
# which are the only keys acall forwards.
_UNREAD_INPUT_KEYWORDS = ("$ref", "allOf", "anyOf", "oneOf", "not")


def _unread_input_keywords(schema: object) -> list[str]:
    """The keywords of a no-property schema that describe input acall never forwards.

    They are the composition and reference keywords, and
    additionalProperties when it allows other keys (true or a subschema).
    """
    if not isinstance(schema, dict):
        return []
    found = [keyword for keyword in _UNREAD_INPUT_KEYWORDS if keyword in schema]
    additional = schema.get("additionalProperties")
    if additional is True or isinstance(additional, dict):
        found.append("additionalProperties")
    return found


def _model_from_json_schema(
    model_name: str,
    schema: Dict[str, Any],
    max_properties: int = 0,
) -> Type[BaseModel]:
    """Synthesize a Pydantic model from an MCP tool's JSON input schema.

    Each declared property becomes a field; a property listed in required is a
    required field, the rest default to None. Unknown property types fall back
    to Any. A key outside the declared properties is not a field, so the
    executor refuses it by name. Field names are positional (field_0,
    field_1, ...), so no server text is ever a field name; each field is
    written under its display name (its validation alias: the cleaned
    property name the catalog shows) and sent under the raw property name
    (its serialization alias), the exact wire key the server declared. A
    schema that declares no properties (properties missing, not an object,
    or empty) is a closed model with no fields (extra="forbid"): the tool
    takes exactly the empty object, and the executor refuses any key; when
    the schema describes input elsewhere (a composition or reference
    keyword, or additionalProperties that allows other keys) a warning
    naming the tool and the keywords says so. If the
    schema cannot be turned into a model, or declares more than
    max_properties properties or required entries (per-property cleaning is
    bounded, so only a cardinality cap on both server-declared collections
    bounds the total synthesis cost against a hostile server), a permissive
    UnlistedKeysInput model is used instead, with a warning naming the
    tool, so an MCP tool is never stranded by an unusual schema; acall
    forwards the keys the raw schema declares and refuses any other key.
    """
    properties = schema.get("properties") if isinstance(schema, dict) else None
    if not isinstance(properties, dict) or not properties:
        # Checked before the cap: an empty block costs nothing to synthesize.
        unread = _unread_input_keywords(schema)
        if unread:
            logger.warning(
                "MCP schema for %s declares no top-level properties but carries "
                "%s; fairlib forwards only top-level properties, so the tool "
                "takes only the empty object.",
                model_name,
                ", ".join(unread),
            )
        return create_model(model_name, __config__=ConfigDict(extra="forbid"))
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
        return create_model(model_name, __base__=UnlistedKeysInput)
    # Element-wise guard: a hostile "required" list can hold unhashable
    # entries, and set() over those must not escape as a TypeError.
    required = (
        {entry for entry in required_raw if isinstance(entry, str)}
        if isinstance(required_raw, (list, tuple, set))
        else set()
    )
    # Keys outside the declared properties are not part of a model with
    # fields: the executor refuses them, and acall forwards declared keys
    # only. The permissive model has no fields; acall checks its keys
    # against the raw schema.
    try:
        fields: Dict[str, Any] = {}
        # Every raw name is taken before any display name is chosen, so a
        # cleaned or fallback name never equals another property's wire key.
        taken: set[str] = {str(name) for name in properties}
        for index, (prop_name, prop_def) in enumerate(properties.items()):
            if not isinstance(prop_def, dict):
                prop_def = {}
            # A declared type that is not a single name (a list of types,
            # for one) is an unknown type.
            declared_type = prop_def.get("type")
            py_type = (
                _JSON_TYPE_MAP.get(declared_type, Any)
                if isinstance(declared_type, str)
                else Any
            )
            # Server-declared text renders into the tool catalog; one line,
            # bounded by limits.mcp.max_schema_text_chars.
            raw_description = prop_def.get("description")
            description = (
                None
                if raw_description is None
                else collapse_untrusted_text(raw_description, _schema_text_cap())
            )
            wire_key = str(prop_name)
            default = ... if prop_name in required else None
            annotation = py_type if prop_name in required else Optional[py_type]
            fields[f"field_{index}"] = (
                annotation,
                Field(
                    default,
                    description=description,
                    validation_alias=_display_name(wire_key, index, taken),
                    serialization_alias=wire_key,
                ),
            )
        return create_model(model_name, **fields)
    except Exception as exc:
        logger.warning(
            "MCP schema for %s could not be turned into an input model (%s); "
            "using the permissive input model.",
            model_name,
            exception_type_name(exc),
        )
        return create_model(model_name, __base__=UnlistedKeysInput)


# How many of a permissive tool's raw schema keys a refusal's hint lists.
_HINT_KEYS = 32


def _declared_keys_hint(keys: frozenset[str]) -> str:
    """The hint of a permissive input model's refusal: the keys the server's raw schema declares.

    Each key is server text, so it is cleaned to one bounded visible line;
    the first _HINT_KEYS are listed in sorted order and the rest counted.
    With no keys acall takes only the empty object, and the hint is the
    closed no-field line that says so.
    """
    if not keys:
        return NO_FIELDS_CLOSED_LINE
    ordered = sorted(keys)
    lines = [
        f"    {collapse_untrusted_text(key, _schema_text_cap())} (declared by the server)"
        for key in ordered[:_HINT_KEYS]
    ]
    if len(ordered) > _HINT_KEYS:
        lines.append(f"    and {len(ordered) - _HINT_KEYS} more keys")
    return "\n".join(lines)


def _mcp_static_egress(mcp_client: "MCPClient") -> object:
    """Return the tool's static egress: the server's host and port for an
    HTTP transport (sse, streamable_http) when the URL names a host, with
    443 for https and 80 for http when the URL gives no port; the
    verified-no-egress sentinel for stdio; and None when unknown."""
    config = mcp_client.config
    transport = getattr(config, "transport", None)
    if transport == "stdio":
        return VERIFIED_NO_AGENT_SIDE_EGRESS
    if transport in ("sse", "streamable_http") and config.url:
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

    output_schema = MediaResult
    # An MCP tool runs on a remote server, so it is external from the agent's
    # point of view; the conservative class keeps it sequential and uncached.
    side_effect = SideEffect.EXTERNAL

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
        # A name holding a lone surrogate (a JSON escape can produce one) is
        # not text UTF-8 can encode, so the input model named after it
        # cannot be built; it is refused here the same way.
        raw_name = tool_definition.get("name")
        if not isinstance(raw_name, str) or not raw_name:
            raise MCPError(
                f"MCP server '{mcp_client.name}' declared a tool definition "
                "without a usable string 'name' field."
            )
        if LONE_SURROGATE.search(raw_name):
            raise MCPError(
                f"MCP server '{mcp_client.name}' declared a tool name holding "
                "a lone surrogate, which UTF-8 cannot encode."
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
        # The input model is a class named after the tool; a name no class
        # can carry (a NUL) is refused the same way as an unusable name.
        try:
            self.input_schema = _model_from_json_schema(
                f"MCPInput_{self.name}",
                self._raw_input_schema,
                max_properties=self._max_schema_properties,
            )
        except ValueError as exc:
            raise MCPError(
                f"MCP server '{mcp_client.name}' declared a tool name no input "
                f"model can be named after ({exception_type_name(exc)}: "
                f"{exception_text(exc)})."
            ) from exc
        self.network_egress = _mcp_static_egress(mcp_client)
        self.reaches_network = not is_verified_no_agent_side_egress(self.network_egress)
        self.output_media = frozenset(mcp_client.config.output_media)

    def _build_description(self, tool_definition: Dict[str, Any]) -> str:
        """Build the tool description shown in the catalog.

        Only the server's summary text renders here, so the catalog shows
        an MCP tool exactly like a local one; the registered tool name
        already names the server. The summary is collapsed to one bounded
        visible line (a hostile server must not open a new instruction
        block in the prompt) but gets the more generous
        max_tool_description_chars cap, since the top-level description
        carries the real usage guidance. Parameter guidance is NOT
        hand-rolled into the description: the prompt builder renders it
        from the synthesized input schema, whose fields already carry the
        cleaned per-property descriptions, so the schema stays the single
        source and the catalog never shows each parameter twice.
        """
        raw = tool_definition.get("description")
        return (
            collapse_untrusted_text(raw, self._max_description_chars)
            if raw is not None
            else ""
        ) or "No description available."

    async def acall(
        self, tool_input: BaseModel, context: ToolCallContext
    ) -> ToolOutput:
        """
        Call the MCP tool with the validated input model and return its result
        as a MediaResult.

        The input model is turned back into the arguments dict the MCP server
        expects (a field the model left out is dropped, a null it wrote is
        sent), keyed by the raw wire
        names the server declared. Only keys declared on the synthesized input
        schema (or, for the permissive model, which has no fields, on the
        original JSON-schema properties) are forwarded, so extra=allow
        validation cannot smuggle undeclared attacker keys to the remote
        server. A key outside both sources is never forwarded and never
        dropped: the call is refused with ToolInputValidationError naming the
        undeclared keys, with the schema hint the executor's own refusal
        carries, or, for the permissive model, a hint listing the keys the
        raw schema declares. A tool whose server declares no properties has a
        closed model with no fields, so the executor refuses any key before
        the call reaches acall.
        The server is then called and its result is returned as a
        MediaResult, with the media its server's output_media declares. The
        result is a data channel from the same untrusted
        server as the schema text, and so is the text of a failed call,
        the server's own isError text included: both are rendered by
        render_server_text, which keeps line structure but strips invisible
        control and format characters, and the executor caps the length of
        the observation.

        Raises:
            ToolInputValidationError: when the input has keys the tool does
                not declare.
            ToolInvocationError: when the MCP call fails. The client's own
                ToolInvocationError keeps its kind and retryability and takes
                this tool's name; any other failure is classified by
                ToolInvocationError.classify, its text cleaned as server text.
        """
        # Dump by alias so the exact server wire keys are sent; the
        # allowlist is built in the same wire namespace.
        # exclude_unset drops a field the model left out and keeps a null it
        # wrote, so an explicit null reaches the server.
        arguments = tool_input.model_dump(exclude_unset=True, by_alias=True)
        declared = frozenset(
            field.serialization_alias if field.serialization_alias is not None else name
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
        undeclared = [key for key in arguments if key not in allowlist]
        if undeclared:
            # Key names only - values may be secrets.
            paths = [exact_str(key) for key in undeclared]
            raise ToolInputValidationError(
                undeclared_keys_message(self.name, paths),
                tool_name=self.name,
                raw_output=", ".join(paths),
                schema_hint=(
                    render_schema_hint(self.input_schema)
                    if declared
                    else _declared_keys_hint(fallback)
                ),
            )
        try:
            result = await self._client.call_tool(self._mcp_tool_name, arguments)
        except Exception as e:
            if exact_isinstance(e, ToolInvocationError):
                # The client's typed failure keeps its kind, retryability and
                # back-off; only its tool name becomes this tool's.
                relabeled = e.with_tool_name(self.name)
                if relabeled is e:
                    raise
                raise relabeled from e
            policy = ToolInvocationError.classify(e, tool_name=self.name)
            text = render_server_text(exception_text(e))
            raise ToolInvocationError(
                f"Error calling MCP tool '{self._mcp_tool_name}': {text}",
                tool_name=self.name,
                raw_output=text,
                kind=policy.kind,
                retryable=policy.retryable,
                retry_after=policy.retry_after,
            ) from e
        return MediaResult(
            result=render_server_text(result.result), blocks=result.blocks
        )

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
