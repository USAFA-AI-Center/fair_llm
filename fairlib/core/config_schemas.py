# <NOT_REVIEWED>
# fairlib/core/config_schemas.py
import ipaddress
import os
from collections.abc import Mapping
from typing import (
    Annotated,
    Any,
    Dict,
    List,
    Literal,
    LiteralString,
    Optional,
    Tuple,
)
from urllib.parse import urlparse

from pydantic import (
    AwareDatetime,
    BaseModel,
    ConfigDict,
    Field,
    SecretStr,
    StrictBool,
    StrictInt,
    ValidationInfo,
    field_validator,
    model_validator,
)
from pydantic_core import PydanticCustomError

from fairlib.core.errors import ConfigurationError
from fairlib.core.limits import (
    _COUNT_CEILING,
    _SECONDS_CEILING,
    exception_text,
    optional_float,
)
from fairlib.core.sandbox import task_bound_refusal

"""Pydantic schemas for settings.yml; AppSettings is the validated root."""


class APIKeys(BaseModel):
    """Third-party API keys; all optional so local-only setups work."""

    openai_api_key: Optional[str] = None
    """The OpenAI API key."""

    anthropic_api_key: Optional[str] = None
    """The Anthropic API key."""

    gemini_api_key: Optional[str] = None
    """The Google Gemini API key."""


class ModelSettings(BaseModel):
    """One named model entry in the models map."""

    provider: str
    """The provider name, such as openai, anthropic, gemini, or ollama.

    Or one given in ModelManager's providers.
    """

    model_name: str
    """The provider's model identifier."""

    temperature: Optional[float] = None
    """Sampling temperature, 0.0 to 2.0. None means the adapter default applies."""

    max_tokens: Optional[int] = Field(default=None, le=_COUNT_CEILING)
    """Maximum tokens to generate. None means the adapter default applies."""

    kwargs: Dict[str, Any] = Field(default_factory=dict)
    """Keyword arguments for the adapter.

    Except options, capture_rendered_prompt, timeout and max_retries, which its
    ChatModel holds.
    """


class GrantsSettings(BaseModel):
    """The capability bag SecurityManager.from_settings attaches: what it grants, default-deny.

    Each list holds grants as CapabilityBag.from_grants reads them. A path
    prefix is absolute after a leading ~ is expanded against the loading
    process's HOME, and is stored as its absolute, symlink-resolved form; a
    relative prefix would resolve against whatever directory the process
    started in, so it is refused, and so is one holding a NUL byte. A host is
    name, name:port or [ipv6]:port. models holds model identifiers as the
    adapter reports them (describe_config().model_name), not ModelManager
    aliases: an alias grants nothing. An empty grant is refused. An empty
    block (grants: {}) is an empty bag that denies every tool, path, host and
    model; leaving grants null enforces no grants at all.
    """

    model_config = ConfigDict(extra="forbid")

    tools: List[str] = Field(default_factory=list)
    """Tool names or required_capability tags."""

    path_prefixes: List[str] = Field(default_factory=list)
    """Absolute filesystem prefixes (a leading ~ is expanded)."""

    hosts: List[str] = Field(default_factory=list)
    """Network hosts, each name, name:port or [ipv6]:port."""

    models: List[str] = Field(default_factory=list)
    """Model identifiers as the adapter reports them."""

    @field_validator("tools", "path_prefixes", "hosts", "models")
    @classmethod
    def _no_empty_grant(cls, values: List[str]) -> List[str]:
        """Refuse an empty or blank grant, which from_grants would drop silently."""
        if any(not value.strip() for value in values):
            raise PydanticCustomError(
                "empty_grant", "a grant is a non-empty name; remove the empty entry"
            )
        return values

    @field_validator("path_prefixes")
    @classmethod
    def _absolute_prefix(cls, values: List[str]) -> List[str]:
        """Refuse a relative or NUL-holding prefix; store each as its resolved absolute form."""
        from fairlib.core.capability_bag import normalize_path_grant

        resolved = []
        for value in values:
            if "\0" in value:
                raise PydanticCustomError(
                    "path_grant_holds_nul",
                    "a path prefix cannot hold a NUL byte",
                )
            if not os.path.isabs(os.path.expanduser(value)):
                raise PydanticCustomError(
                    "path_grant_relative",
                    "a path prefix is absolute (a leading ~ is expanded); a "
                    "relative one would resolve against the working directory",
                )
            resolved.append(normalize_path_grant(value))
        return resolved

    @field_validator("hosts")
    @classmethod
    def _host_grant(cls, values: List[str]) -> List[str]:
        """Refuse a host the capability bag's own parser cannot read."""
        from fairlib.core.capability_bag import CapabilityBag

        for value in values:
            try:
                CapabilityBag.from_grants(hosts=[value])
            except ConfigurationError as exc:
                raise PydanticCustomError(
                    "host_grant_malformed",
                    "a host grant is name, name:port or [ipv6]:port: {reason}",
                    {"reason": exception_text(exc)},
                ) from exc
        return values


class SecuritySettings(BaseModel):
    """The network egress allowlist and the capability grants."""

    model_config = ConfigDict(extra="forbid")

    allowed_egress: Optional[
        List[Tuple[str, Annotated[int, Field(ge=0, le=65535)]]]
    ] = None
    """Allowlist of (host, port) pairs, ports 0..65535; when set, other egress is refused."""

    grants: Optional[GrantsSettings] = None
    """The capability bag SecurityManager.from_settings attaches; None enforces no grants."""


# RAG system configuration


class RAGPathSettings(BaseModel):
    """Schema for RAG system paths."""

    files_directory: str = "./uploads"
    """Folder DocumentProcessor saves uploads into and its folder readers default to."""


class DocumentProcessingSettings(BaseModel):
    """Schema for document processing configuration."""

    supported_extensions: List[str] = Field(
        default_factory=lambda: [
            ".pdf",
            ".docx",
            ".txt",
            ".csv",
            ".xlsx",
            ".sql",
            ".pptx",
        ]
    )
    """List of supported file extensions for processing"""

    max_chunk_chars: int = Field(default=1500, ge=100, le=_COUNT_CEILING)
    """Maximum characters per chunk when splitting documents"""

    enable_ocr: bool = False
    """Enable OCR; needs the documents extra plus poppler and tesseract.

    On, OCR reads PDF pages with no text layer and the raster images embedded
    in DOCX and PPTX files, and raster image files (PNG, JPEG, GIF, BMP,
    TIFF, WebP) are documents whose text OCR reads, every frame of a
    multi-page image included; off, an image file is not a document.
    """

    ocr_dpi: int = Field(default=200, ge=72, le=600)
    """DPI setting for OCR processing"""


class RAGSystemSettings(BaseModel):
    """The upload folder and document-processing settings DocumentProcessor reads."""

    model_config = ConfigDict(extra="forbid")

    paths: RAGPathSettings = Field(default_factory=RAGPathSettings)
    """The folder DocumentProcessor saves uploads into and reads by default."""

    document_processing: DocumentProcessingSettings = Field(
        default_factory=DocumentProcessingSettings
    )
    """Document processing settings"""


# LLM configuration


class LLMSettings(BaseModel):
    """Schema for LLM-specific settings."""

    model_config = ConfigDict(extra="forbid")

    timeout: int = Field(default=120, ge=10, le=_COUNT_CEILING)
    """Timeout in seconds for LLM calls"""

    max_retries: int = Field(default=0, ge=0, le=_COUNT_CEILING)
    """How many times one model call is resent after a retryable failure; 0 disables."""

    retry_backoff_seconds: float = Field(default=0.5, gt=0)
    """The first wait before a resend, doubling each time; a failure's retry_after beats it."""


# MCP configuration


class MCPServerConfig(BaseModel):
    """One MCP server connection: a stdio subprocess, or an HTTP server over
    the SSE or the Streamable HTTP transport.

    The fields are held to the transport when the config is built: a stdio
    config names a command and no HTTP field; an HTTP config names an http or
    https URL with a host and no stdio field. A credential travels only as
    auth_token, so an Authorization header is refused, as is a header name or
    value holding a line break. A token is sent over plain http only to a
    loopback host (localhost, 127.0.0.0/8, ::1).
    """

    name: str
    """Unique identifier for this MCP server."""

    transport: Literal["stdio", "sse", "streamable_http"] = "stdio"
    """Transport type: stdio for a subprocess, sse for an HTTP server over the
    SSE transport, streamable_http for one over the Streamable HTTP transport."""

    # stdio transport
    command: Optional[str] = None
    """Command that launches the MCP server."""

    args: Optional[List[str]] = None
    """Arguments for the command."""

    env: Optional[Dict[str, str]] = None
    """Environment variables to pass to the subprocess."""

    # HTTP transports (sse, streamable_http)
    url: Optional[str] = None
    """The server's endpoint URL, http or https, for the sse and streamable_http transports."""

    headers: Optional[Dict[str, str]] = None
    """Extra request headers both HTTP transports send on every request. Never
    a credential: Authorization is refused, since a credential is auth_token."""

    auth_token: Optional[SecretStr] = None
    """A bearer token both HTTP transports send as Authorization: Bearer on
    every request. A SecretStr: repr, str and a JSON dump of the config show
    a mask, never the token."""

    # Common options
    timeout: int = Field(default=30, ge=1, le=_COUNT_CEILING)
    """Timeout in seconds for MCP operations."""

    max_tool_description_chars: int = Field(default=0, ge=0, le=_COUNT_CEILING)
    """Characters of this server's tool descriptions kept in the catalog. 0 = unlimited."""

    max_tool_schema_properties: int = Field(default=0, ge=0, le=_COUNT_CEILING)
    """Properties of a tool input schema turned into typed fields; a schema past
    this falls back to a permissive model. 0 = unlimited."""

    max_tools_per_server: int = Field(default=0, ge=0, le=_COUNT_CEILING)
    """Tools registered from this server; the overflow is dropped with a warning. 0 = unlimited."""

    output_media: frozenset[str] = frozenset()
    """The media types, such as image/png, of this server's image and audio
    results that reach the model as media; each needs a model whose
    input_media names it. Any other non-text block reaches it as a line naming
    its type and size. Empty, the default, declares none."""

    @model_validator(mode="after")
    def _fields_fit_the_transport(self) -> "MCPServerConfig":
        """Refuse a config whose fields do not fit its transport when it is built.

        A missing command or URL, a field of the other transport, a URL
        without an http or https scheme or without a host, an Authorization
        header, a header holding a line break, and a token over plain http
        to a host that is not loopback are each refused here, so a bad
        pairing never reaches connect. The refusal is a ConfigurationError
        naming the server and the rule, never a header value or the token:
        a FairlibError leaves pydantic unwrapped, with no copy of the input.
        """
        if self.transport == "stdio":
            if not self.command:
                raise self._refusal(
                    self.name,
                    "command_required",
                    "the stdio transport names the command that launches the server",
                )
            for field in ("url", "headers", "auth_token"):
                if getattr(self, field) is not None:
                    raise self._refusal(
                        self.name,
                        "http_field_on_stdio",
                        f"'{field}' belongs to the sse and streamable_http "
                        "transports; a stdio config holds command, args and env",
                    )
            return self
        for field in ("command", "args", "env"):
            if getattr(self, field) is not None:
                raise self._refusal(
                    self.name,
                    "stdio_field_on_http",
                    f"'{field}' belongs to the stdio transport; the "
                    f"{self.transport} transport holds url, headers and auth_token",
                )
        if not self.url:
            raise self._refusal(
                self.name,
                "url_required",
                f"the {self.transport} transport names the server's URL",
            )
        parsed = urlparse(self.url)
        if parsed.scheme not in ("http", "https"):
            raise self._refusal(
                self.name, "url_scheme", "the url's scheme is http or https"
            )
        if not parsed.hostname:
            raise self._refusal(self.name, "url_host", "the server URL names a host")
        for header, value in (self.headers or {}).items():
            if header.lower() == "authorization":
                raise self._refusal(
                    self.name,
                    "authorization_header",
                    "a credential is 'auth_token', which is sent as the "
                    "Authorization header; 'headers' cannot hold one",
                )
            if "\r" in header or "\n" in header or "\r" in value or "\n" in value:
                raise self._refusal(
                    self.name,
                    "header_line_break",
                    "a header name or value holds a line break",
                )
        if (
            self.auth_token is not None
            and parsed.scheme == "http"
            and not _is_loopback_host(parsed.hostname)
        ):
            raise self._refusal(
                self.name,
                "token_over_plain_http",
                "a bearer token travels over plain http only to a loopback host "
                "(localhost, 127.0.0.0/8, ::1)",
            )
        return self

    @model_validator(mode="before")
    @classmethod
    def _every_key_is_a_field(cls, data: Any) -> Any:
        """Refuse an input holding a key the config does not declare.

        A misspelt field is never dropped in silence, so a token under a
        wrong name never leaves the config connecting without it. The
        refusal names the unknown keys and no value; an input that is not a
        mapping is refused without rendering it.
        """
        if not isinstance(data, Mapping):
            raise cls._refusal(
                None,
                "not_a_mapping",
                "an MCP server config is built from a mapping of field to value",
            )
        unknown = sorted(str(key) for key in data if key not in cls.model_fields)
        if unknown:
            named = ", ".join(f"'{key}'" for key in unknown)
            raise cls._refusal(
                data.get("name"),
                "unknown_field",
                f"{named}: not a field of an MCP server config; the fields are "
                + ", ".join(cls.model_fields),
            )
        return data

    @field_validator("auth_token", mode="before")
    @classmethod
    def _auth_token_is_a_str(cls, value: Any, info: ValidationInfo) -> Any:
        """Refuse a token that is not a str or a SecretStr, naming the field
        and no value, so a config rebuilt from another's dump keeps its token."""
        if value is None or isinstance(value, (str, SecretStr)):
            return value
        raise cls._refusal(
            info.data.get("name"),
            "auth_token_type",
            "'auth_token' is a str or a SecretStr",
        )

    @field_validator("headers", mode="before")
    @classmethod
    def _headers_map_str_to_str(cls, value: Any, info: ValidationInfo) -> Any:
        """Refuse headers that are not a mapping of str to str, naming the
        field and no key or value."""
        if value is None or (
            isinstance(value, Mapping)
            and all(
                isinstance(header, str) and isinstance(content, str)
                for header, content in value.items()
            )
        ):
            return value
        raise cls._refusal(
            info.data.get("name"),
            "headers_type",
            "'headers' is a mapping of header name to value, each a str",
        )

    @staticmethod
    def _refusal(name: object, rule: str, text: str) -> ConfigurationError:
        """The construction refusal for one rule, naming the server and the rule.

        The server name is rendered only when it is a str, so the text holds
        nothing else of the input.
        """
        server = f"MCP server '{name}'" if isinstance(name, str) else "MCP server"
        return ConfigurationError(f"{server} ({rule}): {text}")


def _is_loopback_host(hostname: str) -> bool:
    """True for localhost and a loopback IP address (127.0.0.0/8, ::1)."""
    if hostname.lower() == "localhost":
        return True
    try:
        return ipaddress.ip_address(hostname).is_loopback
    except ValueError:
        return False


# Main application settings


class ToolDispatchSettings(BaseModel):
    """How a turn's batch of tool calls is scheduled.

    Controls whether calls whose side effect is SideEffect.parallel_safe
    (READ_ONLY, EXTERNAL_READ) run concurrently and how many at once. Every
    other call (MUTATING, EXTERNAL) always runs sequentially.
    """

    parallel_read_only: bool = True
    """If True, contiguous tool calls whose side effect is SideEffect.parallel_safe run concurrently."""

    max_parallel_tools: int = Field(default=8, ge=1, le=_COUNT_CEILING)
    """Maximum parallel-safe tool calls to run at once within a parallel group."""

    max_actions_per_turn: StrictInt = Field(default=16, ge=1, le=_COUNT_CEILING)
    """The batch builders' default per-turn count (a batch planner fairlib builds with no count passed); not a dispatch limit, it bounds no agent."""

    max_tool_retries: StrictInt = Field(default=0, ge=0, le=_COUNT_CEILING)
    """Re-dispatch budget for retryable read-only tool failures within one turn; 0 disables. SimpleAgent's max_tool_retries None reads it."""


class LoopGuardSettings(BaseModel):
    """SimpleAgent's loop guard on repeated calls: the trip threshold and whether a trip stops the run."""

    model_config = ConfigDict(extra="forbid")

    repeated_call_threshold: StrictInt = Field(default=2, ge=0, le=_COUNT_CEILING)
    """Times one call is made in a run, the same tool, input and result, before the guard trips, then at every later repeat; 0 disables its event and its note, otherwise at least 2, since one call is not a repeat."""

    stop_on_trip: StrictBool = False
    """If True, the first trip raises LoopGuardStoppedError after its LoopGuardTrippedEvent and commits no note; off, every trip signals and commits a note to the model's context."""

    @field_validator("repeated_call_threshold")
    @classmethod
    def _a_repeat_is_a_second_call(cls, value: int) -> int:
        """Refuse a threshold of 1, which would trip on the first call of every tool."""
        if value == 1:
            raise PydanticCustomError(
                "repeat_threshold_too_small",
                "repeated_call_threshold must be 0 (off) or at least 2: one "
                "call is not a repeat",
            )
        return value


class AgentSettings(BaseModel):
    """SimpleAgent's parse and loop-guard policy; a constructor keyword left as None reads it."""

    model_config = ConfigDict(extra="forbid")

    max_parse_attempts: StrictInt = Field(default=2, ge=1, le=_COUNT_CEILING)
    """Planner parse attempts per step before PlannerParseError propagates, counting the first."""

    loop_guard: LoopGuardSettings = Field(default_factory=LoopGuardSettings)
    """The loop guard's threshold and stop switch."""


class BreakerSettings(BaseModel):
    """Per-provider circuit breaker knobs for the MAL adapters' async paths."""

    enabled: bool = False
    """If False, breakers are not consulted on ainvoke/astream paths."""

    failure_threshold: int = Field(default=5, ge=1, le=_COUNT_CEILING)
    """Provider-health failures within the window that trip the breaker open."""

    window_seconds: float = Field(default=60.0, gt=0)
    """Rolling window for counting provider-health failures."""

    cooldown_seconds: float = Field(default=30.0, gt=0)
    """How long the breaker stays open before a single half-open probe."""


class PlannerSettings(BaseModel):
    """How the ReAct planner asks its model for the next action.

    A planner reads the switch once, when it is built, so a settings change
    reaches the planners built after it; a planner keyword given at
    construction beats the setting.
    """

    model_config = ConfigDict(extra="forbid")

    constrained_decoding: StrictBool = True
    """If True, a call on a model that declares response_schema and can express the planner's action schema is constrained to it; otherwise the call takes the text path, which reads the reply in the planner's reply format."""


class StreamingSettings(BaseModel):
    """Streaming model calls through the agent loop.

    When enabled, the planner and validator-rewrite paths consume the model
    via astream and emit ModelStream events on the agent bus. The run's
    return contract is the same either way.
    """

    enabled: bool = False
    """If False, model calls use ainvoke and no stream events are emitted."""


# Limits and hygiene switches (opt-in)


class ObservationLimits(BaseModel):
    """Caps on what one tool call may put into the agent's observation. 0 = unlimited."""

    max_result_chars: int = Field(default=0, ge=0, le=_COUNT_CEILING)
    """Characters of one tool result or failure text kept in the observation."""

    max_schema_hint_chars: int = Field(default=0, ge=0, le=_COUNT_CEILING)
    """Characters of the schema correction block appended to a validation failure."""


class PlannerLimits(BaseModel):
    """Caps on planner-side text. 0 = unlimited."""

    max_raw_output_chars: int = Field(default=0, ge=0, le=_COUNT_CEILING)
    """Characters of raw model output kept on a PlannerParseError."""

    max_stream_hold_chars: int = Field(default=0, ge=0, le=_COUNT_CEILING)
    """Characters the streaming parser may buffer while waiting for a delimiter."""

    max_kv_response_chars: int = Field(default=0, ge=0, le=_COUNT_CEILING)
    """Characters of a key-value reply the planner will parse."""


class AgentLimits(BaseModel):
    """Caps on agent-loop text and timing. 0 = unlimited."""

    max_event_raw_output_chars: int = Field(default=0, ge=0, le=_COUNT_CEILING)
    """Characters of raw output carried on agent events."""

    max_verification_feedback_chars: int = Field(default=0, ge=0, le=_COUNT_CEILING)
    """Characters of action-verifier feedback appended to an observation."""

    max_tool_retry_after_seconds: float = Field(default=0.0, ge=0)
    """Ceiling on a tool-supplied retry_after delay."""

    max_steps_ceiling: int = Field(default=0, ge=0, le=_COUNT_CEILING)
    """Largest max_steps the agent factory accepts."""

    max_actions_per_turn_ceiling: StrictInt = Field(default=0, ge=0, le=_COUNT_CEILING)
    """Largest per-turn count an agent accepts; 0 = unlimited. It is the ceiling of an agent whose planner states no count, and a planner stating a larger count is refused."""

    max_worker_raw_output_chars: int = Field(default=0, ge=0, le=_COUNT_CEILING)
    """Characters of a worker's rejected answer kept as raw_output on the error."""

    max_correction_chars: int = Field(default=0, ge=0, le=_COUNT_CEILING)
    """Characters of a parse error's wording quoted in the correction message."""

    length_retry_max_tokens_step: int = Field(default=0, ge=0, le=_COUNT_CEILING)
    """Tokens added to the run's max_tokens when a planner turn was cut off on LENGTH and is retried. 0 = the retry keeps its budget."""

    length_retry_max_tokens_ceiling: int = Field(default=0, ge=0, le=_COUNT_CEILING)
    """Largest max_tokens the length retry may reach. 0 = no ceiling."""


class LoggingLimits(BaseModel):
    """Caps on fairlib log records. 0 = unlimited."""

    max_record_chars: int = Field(default=0, ge=0, le=_COUNT_CEILING)
    """Characters of one log record when logging.safe_logs is on."""


class MemoryLimits(BaseModel):
    """Caps on text compaction writes into the session log. 0 = unlimited or off."""

    max_summary_chars: int = Field(default=0, ge=0, le=_COUNT_CEILING)
    """Characters of a model-written summary reinjected after compaction."""

    observation_snip_chars: int = Field(default=0, ge=0, le=_COUNT_CEILING)
    """Head plus tail characters kept when a long observation is snipped; 0 never snips."""

    max_file_chars: int = Field(default=0, ge=0, le=_COUNT_CEILING)
    """Characters of one file's body a FileContextProvider adds to a request."""


class MCPLimits(BaseModel):
    """Caps on text a remote MCP server may place in the tool catalog. 0 = unlimited."""

    max_schema_text_chars: int = Field(default=0, ge=0, le=_COUNT_CEILING)
    """Characters of one schema property description or field name."""

    max_tool_name_chars: int = Field(default=0, ge=0, le=_COUNT_CEILING)
    """Characters of a server-declared tool name."""


class MalLimits(BaseModel):
    """Caps on model-adapter provider traffic. 0 = unlimited."""

    max_retry_after_seconds: float = Field(default=0.0, ge=0)
    """Ceiling on a provider-supplied Retry-After delay."""

    max_rendered_prompt_chars: int = Field(default=0, ge=0, le=_COUNT_CEILING)
    """Characters of a captured rendered prompt on ModelRequestEvent."""


class DocumentLimits(BaseModel):
    """Caps on document ingestion. 0 = unlimited."""

    max_upload_name_chars: int = Field(default=0, ge=0, le=_COUNT_CEILING)
    """Characters of a stored upload filename."""

    max_upload_mb: float = Field(default=0.0, ge=0)
    """Megabytes of one uploaded file's content."""


class FileLimits(BaseModel):
    """Caps on the built-in file tools. 0 = unlimited."""

    max_read_bytes: int = Field(default=0, ge=0, le=_COUNT_CEILING)
    """Bytes a file read tool returns, and of each file a grading tool reads
    into its prompt; a grading tool refuses a larger file rather than cut it."""

    max_write_bytes: int = Field(default=0, ge=0, le=_COUNT_CEILING)
    """Bytes a file write tool accepts."""


class ShellLimits(BaseModel):
    """Timeouts for the built-in shell tool, whose commands run at the isolated level.

    The timeout is the command's wall: at the timeout the command and
    everything it started are ended and the partial output returns marked
    timed out. 0 = no timeout.
    """

    default_timeout_seconds: int = Field(default=0, ge=0, le=_SECONDS_CEILING)
    """Timeout applied when a call does not pass one; 0 = none."""

    max_timeout_seconds: int = Field(default=0, ge=0, le=_SECONDS_CEILING)
    """Largest timeout a call may request; when set, a call left with no
    timeout is refused too. 0 = no ceiling."""

    @field_validator("default_timeout_seconds", "max_timeout_seconds")
    @classmethod
    def _a_number_a_wait_can_hold(cls, value: int) -> int:
        """Refuse a value no finite float holds, which no wait can be set to."""
        if optional_float(value) is None:
            raise PydanticCustomError(
                "timeout_not_representable",
                "a shell timeout must be a number of seconds a float can hold",
            )
        return value


def _task_bound(value: int) -> int:
    """Refuse a task bound no child can start under."""
    refusal = task_bound_refusal(value)
    if refusal is not None:
        raise PydanticCustomError(
            "task_bound_too_small", "{reason}", {"reason": refusal}
        )
    return value


class ComputeToolLimits(BaseModel):
    """The bounds of one tool named under limits.compute.tools.

    Naming a tool here runs it in the bounded child, unless the tool declares
    exec_isolation and no isolation: such a tool stays in-process and the
    entry bounds each run it starts through its workspace. Each field is that
    tool's own bound, held beneath the global ceiling; 0 inherits the global
    value.
    """

    model_config = ConfigDict(extra="forbid")

    cpu_seconds: float = Field(
        default=0.0, ge=0, allow_inf_nan=False, le=_SECONDS_CEILING
    )
    """CPU seconds for this tool's child; 0 inherits limits.compute."""

    memory_bytes: int = Field(default=0, ge=0, le=_COUNT_CEILING)
    """Address-space bytes for this tool's child; 0 inherits limits.compute."""

    wall_seconds: float = Field(
        default=0.0, ge=0, allow_inf_nan=False, le=_SECONDS_CEILING
    )
    """Wall-clock seconds for this tool's child; 0 inherits limits.compute."""

    output_bytes: int = Field(default=0, ge=0, le=_COUNT_CEILING)
    """Output bytes kept for this tool's child; 0 inherits limits.compute."""

    file_bytes: int = Field(default=0, ge=0, le=_COUNT_CEILING)
    """Size each file this tool's child writes may reach; 0 inherits
    limits.compute."""

    max_tasks: int = Field(default=0, ge=0, le=_COUNT_CEILING)
    """Processes and threads this tool's child tree may hold; 0 inherits
    limits.compute."""

    @field_validator("max_tasks")
    @classmethod
    def _at_least_the_child_itself(cls, value: int) -> int:
        return _task_bound(value)


class ComputeLimits(BaseModel):
    """Ceilings on a bounded or isolated child process. 0 = unlimited on every cap.

    A bounded run is held to these values; a per-call ComputeBounds can
    tighten them and never widen them. kill_grace_seconds is a grace
    period, not a cap, and its 0 is the strictest value rather than the
    loosest.
    """

    cpu_seconds: float = Field(
        default=0.0, ge=0, allow_inf_nan=False, le=_SECONDS_CEILING
    )
    """CPU seconds the child's leader process may use; 0 = unlimited. The
    kernel counts per process, not per process tree, in whole seconds."""

    memory_bytes: int = Field(default=0, ge=0, le=_COUNT_CEILING)
    """Bytes of address space the child may map; 0 = unlimited. This bounds
    address space, not resident memory, and it requires wall_seconds: a
    child below its address-space floor can spin instead of failing."""

    wall_seconds: float = Field(
        default=0.0, ge=0, allow_inf_nan=False, le=_SECONDS_CEILING
    )
    """Wall-clock seconds from spawn until the child's whole process group
    is killed; 0 = unlimited."""

    output_bytes: int = Field(default=0, ge=0, le=_COUNT_CEILING)
    """Bytes kept from each of the child's output streams before the run is
    stopped; 0 = unlimited."""

    file_bytes: int = Field(default=0, ge=0, le=_COUNT_CEILING)
    """Size each file the child writes may reach; 0 = unlimited. The kernel
    holds every file to it, not the total, so a child that writes many files
    uses the cap once per file until another bound ends it. A write past it
    kills the child and trips the file_size bound."""

    max_tasks: int = Field(default=0, ge=0, le=_COUNT_CEILING)
    """Processes and threads the child's whole tree may hold at once; 0 =
    unlimited. A user systemd scope enforces it, so a run with it set is
    refused where no user systemd session with the pids controller is
    available. A fork or a thread past it fails inside the child. The
    child's leader, its watcher and the fork that starts the watcher are three
    tasks at once, so 1 and 2 are refused."""

    @field_validator("max_tasks")
    @classmethod
    def _at_least_the_child_itself(cls, value: int) -> int:
        return _task_bound(value)

    reply_bytes: int = Field(default=0, ge=0, le=_COUNT_CEILING)
    """Bytes of the child's reply the parent reads; 0 = up to the protocol's
    fixed ceiling of 64 MiB, which also holds any larger value."""

    request_bytes: int = Field(default=0, ge=0, le=_COUNT_CEILING)
    """Bytes of one request the parent sends to the child; 0 = unlimited."""

    kill_grace_seconds: float = Field(
        default=0.0, ge=0, allow_inf_nan=False, le=_SECONDS_CEILING
    )
    """Seconds between SIGTERM and SIGKILL when a run is stopped. 0 means
    SIGKILL at once, the strictest value, so this field does not follow
    the 0 = unlimited rule and has no per-call override."""

    tools: Dict[str, ComputeToolLimits] = Field(default_factory=dict)
    """Per-tool bounds by name, each beneath the ceiling above. A tool that
    declares IsolationLevel.BOUNDED needs no entry; an entry runs a tool that
    declares nothing in the bounded child, and bounds each run a tool
    declaring exec_isolation starts through its workspace."""


class EventLimits(BaseModel):
    """Thresholds on the event bus. 0 = off."""

    subscriber_warn_threshold: int = Field(default=0, ge=0, le=_COUNT_CEILING)
    """Subscriber count on one event type that triggers a warning."""


class BudgetLimits(BaseModel):
    """Spend and EXTERNAL tool-call ceilings. 0 = unlimited on each field."""

    session_usd_ceiling: float = Field(default=0.0, ge=0)
    """USD a single session may spend before BudgetExceededError."""

    day_usd_ceiling: float = Field(default=0.0, ge=0)
    """USD a UTC calendar day may spend before BudgetExceededError."""

    usd_per_prompt_token: float = Field(default=0.0, ge=0)
    """USD charged per prompt token for estimates and settlement."""

    usd_per_completion_token: float = Field(default=0.0, ge=0)
    """USD charged per completion token for estimates and settlement."""

    estimated_completion_tokens: int = Field(default=0, ge=0, le=_COUNT_CEILING)
    """Completion tokens assumed in the pre-call cost estimate."""

    max_external_calls: int = Field(default=0, ge=0, le=_COUNT_CEILING)
    """Per-run EXTERNAL and EXTERNAL_READ tool calls; 0 means unlimited."""

    day_ledger_path: Optional[str] = Field(default=None)
    """Optional path to a JSON day-spend ledger shared across processes."""


class OrchestrationSettings(BaseModel):
    """Leased work-queue and runner caps. 0 on max_attempts = unlimited."""

    claim_lease_seconds: float = Field(default=300.0, gt=0)
    """Seconds a claim stays live without renew(); must be > 0."""

    poll_seconds: float = Field(default=1.0, gt=0)
    """Seconds JobRunner.run waits before it looks again when no job is pending; must be > 0."""

    max_attempts: int = Field(default=0, ge=0, le=_COUNT_CEILING)
    """Claim generations before dead-letter; 0 means unlimited."""

    base_backoff_seconds: float = Field(default=0.5, ge=0)
    """Initial exponential backoff after a reclaim/restart."""

    max_backoff_seconds: float = Field(default=30.0, ge=0)
    """Cap on exponential backoff after a reclaim/restart."""


class PersistenceLimits(BaseModel):
    """Caps on the persisted files fairlib reads back. 0 = unlimited."""

    max_document_bytes: int = Field(default=0, ge=0, le=_COUNT_CEILING)
    """Bytes a persisted JSON file may hold when it is read: a session, day
    ledger and its deferred side files, a FileJobStore job, or a FAISS
    mapping. A longer file is refused with
    ConfigurationError naming it, after at most one byte past the cap is
    read. 0 = unlimited."""


class LimitsSettings(BaseModel):
    """Every cap in fairlib, grouped by the component that reads it.

    All caps default to 0 (unlimited). Hardening is opt-in: set a value to
    bound that channel.
    """

    observation: ObservationLimits = Field(default_factory=ObservationLimits)
    planner: PlannerLimits = Field(default_factory=PlannerLimits)
    agent: AgentLimits = Field(default_factory=AgentLimits)
    logging: LoggingLimits = Field(default_factory=LoggingLimits)
    memory: MemoryLimits = Field(default_factory=MemoryLimits)
    mcp: MCPLimits = Field(default_factory=MCPLimits)
    mal: MalLimits = Field(default_factory=MalLimits)
    documents: DocumentLimits = Field(default_factory=DocumentLimits)
    files: FileLimits = Field(default_factory=FileLimits)
    shell: ShellLimits = Field(default_factory=ShellLimits)
    compute: ComputeLimits = Field(default_factory=ComputeLimits)
    events: EventLimits = Field(default_factory=EventLimits)
    budget: BudgetLimits = Field(default_factory=BudgetLimits)
    orchestration: OrchestrationSettings = Field(default_factory=OrchestrationSettings)
    persistence: PersistenceLimits = Field(default_factory=PersistenceLimits)


class LoggingSettings(BaseModel):
    """How fairlib writes its own log records."""

    safe_logs: bool = False
    """If True, every fairlib log record is collapsed to one bounded visible line."""


class TextHygieneSettings(BaseModel):
    """Cleaning applied to untrusted text before it reaches a prompt or log."""

    strip_invisible: bool = False
    """If True, control, format, and other invisible characters are removed."""

    collapse_untrusted: bool = False
    """If True, untrusted text bound for a prompt line is collapsed to one visible line."""


class PromptsSettings(BaseModel):
    """Prompt features PromptBuilder renders; each is off by default."""

    model_config = ConfigDict(extra="forbid")

    temporal_context: bool = False
    """If True, the system prompt carries the current time in its own section after the role."""

    temporal_context_time: Optional[AwareDatetime] = None
    """The instant the time line states, with its UTC offset; None reads the clock at each render."""


class AppSettings(BaseModel):
    """Top-level settings schema aggregating every section."""

    api_keys: APIKeys
    """Third-party API keys."""

    models: Dict[str, ModelSettings]
    """Model settings keyed by a custom alias."""

    default_model: str
    """The models key used by default."""

    security: SecuritySettings = Field(default_factory=SecuritySettings)
    """Security settings; defaults apply when the section is absent."""

    rag_system: Optional[RAGSystemSettings] = Field(default_factory=RAGSystemSettings)
    """RAG system configuration."""

    llm: LLMSettings = Field(default_factory=LLMSettings)
    """LLM-specific settings."""

    tool_dispatch: ToolDispatchSettings = Field(default_factory=ToolDispatchSettings)
    """How a turn's batch of tool calls is scheduled (parallelism for read-only calls)."""

    agent: AgentSettings = Field(default_factory=AgentSettings)
    """SimpleAgent's parse attempts and loop guard."""

    breaker: BreakerSettings = Field(default_factory=BreakerSettings)
    """Per-provider MAL circuit breaker thresholds, for calls under the resilience guard."""

    streaming: StreamingSettings = Field(default_factory=StreamingSettings)
    """Streaming model calls through the agent loop as typed events (opt-in)."""

    planner: PlannerSettings = Field(default_factory=PlannerSettings)
    """How the ReAct planner asks for the next action (constrained decoding)."""

    limits: LimitsSettings = Field(default_factory=LimitsSettings)
    """Every cap, grouped by component; 0 means unlimited (opt-in hardening)."""

    logging: LoggingSettings = Field(default_factory=LoggingSettings)
    """Safe logging switch (opt-in)."""

    text_hygiene: TextHygieneSettings = Field(default_factory=TextHygieneSettings)
    """Untrusted-text cleaning switches (opt-in)."""

    prompts: PromptsSettings = Field(default_factory=PromptsSettings)
    """Prompt features the builder renders (opt-in)."""

    @model_validator(mode="before")
    @classmethod
    def _drop_or_refuse_the_retired_sections(cls, data: Any) -> Any:
        """Drop a retired section that turns nothing on; refuse one that enables it.

        The sanitizer section switched on the degenerate-output recovery,
        which is removed. The mcp section listed MCP servers to connect from
        settings; MCP servers are configured in code. A file recording
        enabled false (or no value) in either section still loads, the
        section dropped; one recording any other value is refused naming the
        key. A limits.planner.max_event_text_chars cap bounded only the
        removed recovery events' text and is ignored like any key the planner
        limits do not declare.
        """
        if not isinstance(data, dict):
            return data
        retired: Tuple[Tuple[str, LiteralString, str], ...] = (
            (
                "sanitizer",
                "sanitizer_removed",
                "turns on the degenerate-output recovery, which fairlib does not have",
            ),
            (
                "mcp",
                "mcp_removed",
                "connects the MCP servers the section lists, which fairlib "
                "does not read from settings; pass each MCPServerConfig to "
                "MCPToolSource and add the source to the ToolRegistry with "
                "add_source",
            ),
        )
        for key, error_type, effect in retired:
            if key not in data:
                continue
            section = data[key]
            enabled = section.get("enabled") if isinstance(section, dict) else section
            if enabled is not None and enabled is not False:
                raise PydanticCustomError(
                    error_type,
                    "'{key}.enabled' {effect}; remove the {key} section.",
                    {"key": key, "effect": effect},
                )
        retired_keys = {key for key, _, _ in retired}
        return {key: value for key, value in data.items() if key not in retired_keys}

    @model_validator(mode="after")
    def _batch_count_within_the_agent_ceiling(self) -> "AppSettings":
        """Refuse a batch builders' count above a set agent per-turn ceiling.

        A batch planner fairlib builds with tool_dispatch.max_actions_per_turn
        states that count, and an agent refuses a planner stating more than
        limits.agent.max_actions_per_turn_ceiling when it is above 0, so the
        pair is refused when the settings load; nothing is clamped.
        """
        count = self.tool_dispatch.max_actions_per_turn
        ceiling = self.limits.agent.max_actions_per_turn_ceiling
        if ceiling and count > ceiling:
            raise PydanticCustomError(
                "batch_count_above_agent_ceiling",
                "'tool_dispatch.max_actions_per_turn' is {count} and "
                "'limits.agent.max_actions_per_turn_ceiling' is {ceiling}: "
                "every agent refuses a batch planner built with a count above "
                "the ceiling. Lower the count to at most the ceiling, or raise "
                "the ceiling.",
                {"count": count, "ceiling": ceiling},
            )
        return self

    @model_validator(mode="after")
    def _default_model_names_a_configured_model(self) -> "AppSettings":
        """Refuse a default_model that names no entry of models.

        Every component that asks for the default model reads that entry,
        so a name with none is refused when the settings load, not at the
        first get_model call. An empty default_model with no models (the
        settings an isolated child writes) names nothing and validates.
        """
        if self.default_model and self.default_model not in self.models:
            raise PydanticCustomError(
                "default_model_not_configured",
                "'default_model' is '{name}', which names no entry of 'models' "
                "(configured: {configured}).",
                {
                    "name": self.default_model,
                    "configured": ", ".join(sorted(self.models)) or "none",
                },
            )
        return self
