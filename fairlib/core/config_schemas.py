# core/config_schemas.py
from pydantic import BaseModel, Field, ConfigDict
from typing import Optional, Dict, List, Literal, Tuple

"""
This module defines the canonical Pydantic schemas for the application's configuration.
By using these models, we ensure that the settings loaded from `settings.yml` are
always validated, type-safe, and have a predictable structure. This prevents
runtime errors caused by missing or malformed configuration and provides a clear,
documented reference for all available settings.
"""


class APIKeys(BaseModel):
    """
    Schema for storing API keys for various third-party services.
    Fields are marked as Optional, allowing the application to function even
    if some keys are not provided (e.g., if only using local models).
    """
    openai_api_key: Optional[str] = None
    """The API key for OpenAI services (e.g., 'sk-...')"""
    
    anthropic_api_key: Optional[str] = None
    """The API key for Anthropic services."""


class SearchEngineSettings(BaseModel):
    """
    Schema for storing search engine related data.
    """
    google_cse_search_api: Optional[str] = None
    """The API key for Google CSE Web searches."""
    
    google_cse_search_engine_id: Optional[str] = None
    """ID of Google CSE search engine."""
    
    web_search_cache_ttl: Optional[int] = 3600
    web_search_cache_max_size: Optional[int] = 1000
    web_search_max_results: Optional[int] = 10


class ModelSettings(BaseModel):
    """
    Schema for defining the settings of a single language model.
    This allows the application to configure multiple models and refer to them
    by a key in the main settings file.
    """
    provider: str
    """The name of the provider, e.g., 'openai', 'anthropic', 'ollama'."""
    
    model_name: str
    """The specific name of the model, e.g., 'gpt-4-turbo', 'claude-3-opus-20240229'."""
    
    temperature: float = 0.7
    """The sampling temperature for the model's output (0.0 to 2.0). Defaults to 0.7."""
    
    max_tokens: Optional[int] = 2000
    """Maximum number of tokens to generate. Defaults to 2000."""


class SecuritySettings(BaseModel):
    """
    Schema for configuring the framework's security features.
    """
    model_config = ConfigDict(extra="forbid")

    enable_input_validation: bool = True
    """If True, the input validator will scan user prompts for malicious patterns."""
    
    max_input_length: int = 10000
    """Maximum allowed length for user inputs."""

    allowed_egress: Optional[List[Tuple[str, int]]] = None
    """Optional allowlist of (host, port) tuples for network egress policy.

    When set, BasicSecurityManager rejects outbound connections to hosts not
    on this list and requires EXTERNAL / EXTERNAL_READ / MUTATING tools to
    declare matching network_egress targets.
    """


# RAG System Configuration Classes

class RAGPathSettings(BaseModel):
    """Schema for RAG system paths."""
    files_directory: str = "/app/docs"
    """Directory for storing uploaded documents"""
    
    vector_store_dir: str = "/app/vector_store"
    """Directory for vector store files (e.g., FAISS)"""


class DocumentProcessingSettings(BaseModel):
    """Schema for document processing configuration."""
    supported_extensions: List[str] = Field(
        default_factory=lambda: [".pdf", ".docx", ".txt", ".csv", ".xlsx", ".sql", ".pptx"]
    )
    """List of supported file extensions for processing"""
    
    max_chunk_chars: int = Field(default=1500, ge=100)
    """Maximum characters per chunk when splitting documents"""

    max_upload_bytes: int = Field(default=104_857_600, ge=1)
    """Maximum size in bytes of a single uploaded file's content.

    save_uploaded_file rejects content over this cap before decoding or
    writing, so a caller (a downstream upload endpoint) cannot force an
    unbounded in-memory allocation or disk write. Default 100 MiB. This is
    the content-size counterpart to the filename hygiene on the same path;
    the two bound the two axes of an untrusted upload."""

    enable_ocr: bool = False
    """Enable OCR for image-based PDFs and images in documents.

    Off by default: OCR needs the optional 'documents' extra plus the poppler
    and tesseract system binaries (which pip cannot install), so enabling it
    is an explicit opt-in. When set True without those libs present, the
    DocumentProcessor fails loudly at construction rather than silently
    yielding image-only pages with zero text."""
    
    ocr_dpi: int = Field(default=200, ge=72, le=600)
    """DPI setting for OCR processing"""


class EmbeddingSettings(BaseModel):
    """Schema for embedding model configuration."""
    embedding_model: str = "sentence-transformers/multi-qa-mpnet-base-dot-v1"
    """Model for generating document embeddings"""
    
    cross_encoder_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    """Model for re-ranking retrieved documents"""
    
    batch_size: int = Field(default=64, ge=1)
    """Batch size for embedding generation"""


class RetrievalSettings(BaseModel):
    """Schema for retrieval configuration."""
    default_top_k: int = Field(default=15, ge=1)
    """Default number of documents to retrieve"""
    
    pool_multiplier: int = Field(default=3, ge=1)
    """Multiplier for initial retrieval pool size"""
    
    max_initial_retrieval_docs: int = Field(default=75, ge=1)
    """Maximum documents in initial retrieval"""
    
    rerank_enabled: bool = True
    """Enable cross-encoder reranking"""


class VectorStoreSettings(BaseModel):
    """Schema for vector store configuration."""
    backend: str = Field(default="faiss", pattern="^(faiss|chroma|qdrant|pinecone)$")
    """Vector store backend to use"""
    
    use_gpu: bool = True
    """Attempt to use GPU acceleration if available"""
    
    index_type: str = "IVF"
    """FAISS index type (for FAISS backend)"""


class RAGSystemSettings(BaseModel):
    """
    Schema for the complete RAG (Retrieval-Augmented Generation) system.
    This is a generic configuration that can be used by any pipeline that needs RAG.
    """
    paths: RAGPathSettings = Field(default_factory=RAGPathSettings)
    """File and storage paths"""
    
    document_processing: DocumentProcessingSettings = Field(default_factory=DocumentProcessingSettings)
    """Document processing settings"""
    
    embeddings: EmbeddingSettings = Field(default_factory=EmbeddingSettings)
    """Embedding model configuration"""
    
    retrieval: RetrievalSettings = Field(default_factory=RetrievalSettings)
    """Retrieval parameters"""
    
    vector_store: VectorStoreSettings = Field(default_factory=VectorStoreSettings)
    """Vector store configuration"""


# Cache Configuration

class CacheSettings(BaseModel):
    """Schema for system-wide cache configuration."""
    query_cache_enabled: bool = True
    """Enable query result caching"""
    
    max_cache_size: int = Field(default=1000, ge=1)
    """Maximum number of cached items"""
    
    cache_ttl: int = Field(default=3600, ge=0)
    """Cache time-to-live in seconds (0 = no expiry)"""
    
    redis_url: Optional[str] = None
    """Redis URL for distributed caching (optional)"""


# LLM Configuration

class LLMSettings(BaseModel):
    """Schema for LLM-specific settings."""
    max_retries: int = Field(default=3, ge=0)
    """Maximum retry attempts for LLM calls"""

    timeout: int = Field(default=120, ge=10)
    """Timeout in seconds for LLM calls"""


# MCP Configuration

class MCPServerConfig(BaseModel):
    """
    Configuration for a single MCP server connection.

    MCP servers can be connected via stdio (subprocess) or SSE (HTTP) transport.
    """
    name: str
    """Unique identifier for this MCP server."""

    transport: Literal["stdio", "sse"] = "stdio"
    """Transport type: 'stdio' for subprocess, 'sse' for HTTP SSE."""

    # For stdio transport
    command: Optional[str] = None
    """Command to launch the MCP server (e.g., 'npx', 'python')."""

    args: Optional[List[str]] = None
    """Arguments for the command (e.g., ['-y', '@modelcontextprotocol/server-filesystem'])."""

    env: Optional[Dict[str, str]] = None
    """Environment variables to pass to the subprocess."""

    # For SSE transport
    url: Optional[str] = None
    """URL for SSE transport (e.g., 'http://localhost:8080/sse')."""

    # Common options
    timeout: int = Field(default=30, ge=1)
    """Timeout in seconds for MCP operations."""

    enabled: bool = True
    """Whether this server is enabled."""

    max_tool_result_chars: int = Field(default=100_000, ge=64)
    """Cap on characters of one tool result forwarded into the observation,
    counting the truncation marker. Longer results are truncated with a
    visible marker. The floor of 64 leaves room for the marker itself, so
    the emitted text never exceeds the cap."""

    max_tool_description_chars: int = Field(default=1024, ge=1)
    """Cap on characters of a server-declared tool description rendered into
    the tool catalog. The description is always collapsed to one visible line
    (a hostile server must not open a new instruction block in the prompt);
    this bounds the length of that line."""

    max_tool_schema_properties: int = Field(default=64, ge=1)
    """Cap on the number of properties in a server-declared tool input
    schema turned into typed fields. Each property costs a bounded
    text-cleaning scan during model synthesis, so a per-property length cap
    alone leaves total work proportional to the property count; a schema
    past this cap falls back to the permissive input model instead. The same
    cap bounds the schema's required list."""

    max_tools_per_server: int = Field(default=256, ge=1)
    """Cap on the number of tools registered from one server's discovery
    response. Each tool costs a model synthesis and lives in the catalog
    every prompt turn, so an uncapped tool count lets a hostile server buy
    unbounded discovery-time work and prompt-token cost; tools past this cap
    are dropped with a warning."""


class MCPSettings(BaseModel):
    """
    MCP (Model Context Protocol) configuration.

    MCP allows fair_llm to connect to external tool servers and expose
    its own tools to MCP clients like Claude Desktop.
    """
    enabled: bool = False
    """Master switch for MCP support."""

    servers: List[MCPServerConfig] = Field(default_factory=list)
    """List of MCP servers to connect to."""

    tool_prefix: str = "mcp"
    """Prefix for MCP tool names to avoid conflicts (e.g., 'mcp_filesystem_read')."""

    auto_discover: bool = True
    """Automatically discover tools from connected servers at startup."""


# Main Application Settings

class ToolDispatchSettings(BaseModel):
    """Schema for how a batch of tool calls is scheduled in one agent turn.

    These knobs drive the executor's side-effect-aware batch dispatch: whether
    independent READ_ONLY and EXTERNAL_READ calls may run concurrently, and the
    ceiling on how many run at once. MUTATING and EXTERNAL calls always run as
    sequential barriers regardless of these settings.
    """

    parallel_read_only: bool = True
    """If True, contiguous READ_ONLY and EXTERNAL_READ tool calls in a batch run concurrently."""

    max_parallel_tools: int = Field(default=8, ge=1)
    """Maximum parallel-safe tool calls to run at once within a parallel group."""

    max_actions_per_turn: int = Field(default=16, ge=1)
    """Upper bound on how many actions one planner turn may issue.

    Enforced at the agent's dispatch boundary for every ToolCallBatch
    producer: an oversized turn raises PlannerParseError before any call
    dispatches and takes the corrective re-prompt path. The shipped
    multi-action planner also rejects an oversized turn at parse time with
    model-facing wording. Together these bound the worst-case side effects
    of a run to max_steps times this value, a ceiling the model cannot
    raise from inside a completion.
    """


class BreakerSettings(BaseModel):
    """Schema for per-provider MAL circuit breaker knobs.

    Wired into Resilience when adapters construct their guard instance.
    When disabled, async calls run without breaker fail-fast.
    """

    enabled: bool = False
    """If False, breakers are not consulted on ainvoke/astream paths."""

    failure_threshold: int = Field(default=5, ge=1)
    """Provider-health failures within the window that trip the breaker open."""

    window_seconds: float = Field(default=60.0, gt=0)
    """Rolling window for counting provider-health failures."""

    cooldown_seconds: float = Field(default=30.0, gt=0)
    """How long the breaker stays open before a single half-open probe."""


class SanitizerSettings(BaseModel):
    """Schema for degenerate-output recovery on planner parse failure.

    When enabled, planners retry JSON parsing on a trimmed copy of the raw
    completion and emit DegenerateOutputTrimmedEvent on success.
    """

    enabled: bool = False
    """If False, planner parse failures do not attempt degenerate trim."""


class StreamingSettings(BaseModel):
    """Schema for streaming model calls through the agent loop.

    When enabled, the planner and the validator-rewrite path consume the
    model via astream and emit ModelStreamStartEvent, ModelStreamChunkEvent,
    and ModelStreamEndEvent on the agent event bus so a consumer can render
    tokens as they arrive. The run's return contract is unchanged: streaming
    is a consumption mode, not a different result.
    """

    enabled: bool = False
    """If False, model calls use ainvoke and no stream events are emitted."""



# Limits and hygiene switches (opt-in)

class ObservationLimits(BaseModel):
    """Caps on what one tool call may put into the agent's observation. 0 = unlimited."""

    max_result_chars: int = Field(default=0, ge=0)
    """Characters of one tool result or failure text kept in the observation."""

    max_schema_hint_chars: int = Field(default=0, ge=0)
    """Characters of the schema correction block appended to a validation failure."""


class PlannerLimits(BaseModel):
    """Caps on planner-side text. 0 = unlimited."""

    max_raw_output_chars: int = Field(default=0, ge=0)
    """Characters of raw model output kept on a PlannerParseError."""

    max_event_text_chars: int = Field(default=0, ge=0)
    """Characters of recovered text carried on planner repair events."""

    max_stream_hold_chars: int = Field(default=0, ge=0)
    """Characters the streaming parser may buffer while waiting for a delimiter."""

    max_kv_response_chars: int = Field(default=0, ge=0)
    """Characters of a completion the key-value planner will parse."""


class AgentLimits(BaseModel):
    """Caps on agent-loop text and timing. 0 = unlimited."""

    max_event_raw_output_chars: int = Field(default=0, ge=0)
    """Characters of raw output carried on agent events."""

    max_verification_feedback_chars: int = Field(default=0, ge=0)
    """Characters of action-verifier feedback appended to an observation."""

    max_tool_retry_after_seconds: float = Field(default=0.0, ge=0)
    """Ceiling on a tool-supplied retry_after delay."""

    max_steps_ceiling: int = Field(default=0, ge=0)
    """Largest max_steps the agent factory accepts."""


class LoggingLimits(BaseModel):
    """Caps on fairlib log records. 0 = unlimited."""

    max_record_chars: int = Field(default=0, ge=0)
    """Characters of one log record when logging.safe_logs is on."""


class MemoryLimits(BaseModel):
    """Caps on text that compaction writes back into memory. 0 = unlimited or off."""

    max_summary_chars: int = Field(default=0, ge=0)
    """Characters of a model-written summary reinjected after compaction."""

    observation_snip_chars: int = Field(default=0, ge=0)
    """Head plus tail characters kept when a long observation is snipped; 0 never snips."""

    max_artifact_chars: int = Field(default=0, ge=0)
    """Characters of a re-grounded artifact body."""


class MCPLimits(BaseModel):
    """Caps on text a remote MCP server may place in the tool catalog. 0 = unlimited."""

    max_schema_text_chars: int = Field(default=0, ge=0)
    """Characters of one schema property description or field name."""

    max_tool_name_chars: int = Field(default=0, ge=0)
    """Characters of a server-declared tool name."""


class DocumentLimits(BaseModel):
    """Caps on document ingestion. 0 = unlimited."""

    max_upload_name_chars: int = Field(default=0, ge=0)
    """Characters of a stored upload filename."""

    max_upload_mb: float = Field(default=0.0, ge=0)
    """Megabytes of one uploaded file's content."""


class AutograderLimits(BaseModel):
    """Caps on autograder report text. 0 = unlimited."""

    max_report_name_chars: int = Field(default=0, ge=0)
    """Characters of a student or assignment name in a report."""

    max_raw_output_chars: int = Field(default=0, ge=0)
    """Characters of raw grader output kept in a report."""


class FileLimits(BaseModel):
    """Caps on the built-in file tools. 0 = unlimited."""

    max_read_bytes: int = Field(default=0, ge=0)
    """Bytes a file read tool returns."""

    max_write_bytes: int = Field(default=0, ge=0)
    """Bytes a file write tool accepts."""


class ShellLimits(BaseModel):
    """Timeouts for the built-in shell tool. 0 = no timeout."""

    default_timeout_seconds: int = Field(default=0, ge=0)
    """Timeout applied when a call does not pass one."""

    max_timeout_seconds: int = Field(default=0, ge=0)
    """Largest timeout a call may request."""


class EventLimits(BaseModel):
    """Thresholds on the event bus. 0 = off."""

    subscriber_warn_threshold: int = Field(default=0, ge=0)
    """Subscriber count on one event type that triggers a warning."""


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
    documents: DocumentLimits = Field(default_factory=DocumentLimits)
    autograder: AutograderLimits = Field(default_factory=AutograderLimits)
    files: FileLimits = Field(default_factory=FileLimits)
    shell: ShellLimits = Field(default_factory=ShellLimits)
    events: EventLimits = Field(default_factory=EventLimits)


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


class AppSettings(BaseModel):
    """
    The main configuration schema for the entire FAIR-LLM application.
    This model aggregates all other configuration schemas and serves as the top-level
    object for application settings.
    """
    api_keys: APIKeys
    """A nested object containing all third-party API keys."""
    
    models: Dict[str, ModelSettings]
    """
    A dictionary mapping a custom alias (e.g., 'default_gpt', 'fast_claude')
    to its specific model settings.
    """
    
    default_model: str
    """
    The key (from the 'models' dictionary) of the model to be used by default
    across the application.
    """
    
    security: SecuritySettings = Field(default_factory=SecuritySettings)
    """
    Security settings. `default_factory` ensures that if this
    section is missing from the YAML file, a default `SecuritySettings` object
    is created.
    """
    
    search_engine: SearchEngineSettings = Field(default_factory=SearchEngineSettings)
    """Search engine configuration with defaults."""
    
    rag_system: Optional[RAGSystemSettings] = Field(default_factory=RAGSystemSettings)
    """
    RAG system configuration. This is generic and can be used by any pipeline
    that needs document retrieval capabilities.
    """
    
    cache: CacheSettings = Field(default_factory=CacheSettings)
    """System-wide cache configuration."""

    llm: LLMSettings = Field(default_factory=LLMSettings)
    """LLM-specific settings."""

    mcp: MCPSettings = Field(default_factory=MCPSettings)
    """MCP (Model Context Protocol) configuration for external tool servers."""

    tool_dispatch: ToolDispatchSettings = Field(default_factory=ToolDispatchSettings)
    """How a turn's batch of tool calls is scheduled (parallelism for read-only calls)."""

    breaker: BreakerSettings = Field(default_factory=BreakerSettings)
    """Per-provider MAL circuit breaker thresholds (async ainvoke/astream only)."""

    sanitizer: SanitizerSettings = Field(default_factory=SanitizerSettings)
    """Degenerate-output recovery on planner parse failure (opt-in)."""

    streaming: StreamingSettings = Field(default_factory=StreamingSettings)
    """Streaming model calls through the agent loop as typed events (opt-in)."""

    limits: LimitsSettings = Field(default_factory=LimitsSettings)
    """Every cap, grouped by component; 0 means unlimited (opt-in hardening)."""

    logging: LoggingSettings = Field(default_factory=LoggingSettings)
    """Safe logging switch (opt-in)."""

    text_hygiene: TextHygieneSettings = Field(default_factory=TextHygieneSettings)
    """Untrusted-text cleaning switches (opt-in)."""
