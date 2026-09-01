from typing import Dict, List, Literal, Optional, Tuple

from pydantic import BaseModel, ConfigDict, Field

"""Pydantic schemas for settings.yml; AppSettings is the validated root."""


class APIKeys(BaseModel):
    """Third-party API keys; all optional so local-only setups work."""

    openai_api_key: Optional[str] = None
    """The OpenAI API key."""

    anthropic_api_key: Optional[str] = None
    """The Anthropic API key."""


class SearchEngineSettings(BaseModel):
    """Web search credentials and cache knobs."""

    google_cse_search_api: Optional[str] = None
    """The Google Custom Search API key."""

    google_cse_search_engine_id: Optional[str] = None
    """The Google Custom Search engine id."""

    tavily_api_key: Optional[str] = None
    """Tavily API key; prefer TAVILY_API_KEY env at runtime."""

    web_search_cache_ttl: Optional[int] = 3600
    web_search_cache_max_size: Optional[int] = 1000
    web_search_max_results: Optional[int] = 10
    web_search_depth: str = "advanced"
    """Tavily search_depth (basic or advanced)."""

    web_search_extract_content: bool = True
    """Default for ingestion paths that request full page content."""

    exa_api_key: Optional[str] = None
    """Exa API key; prefer EXA_API_KEY env at runtime."""

    exa_search_type: str = "auto"
    exa_content_mode: str = "text"


class ModelSettings(BaseModel):
    """One named model entry in the models map."""

    provider: str
    """The provider name, such as openai, anthropic, or ollama."""

    model_name: str
    """The provider's model identifier."""

    temperature: float = 0.7
    """Sampling temperature, 0.0 to 2.0."""

    max_tokens: Optional[int] = 2000
    """Maximum number of tokens to generate."""


class SecuritySettings(BaseModel):
    """Security feature switches."""

    model_config = ConfigDict(extra="forbid")

    enable_input_validation: bool = True
    """If True, user prompts are scanned for malicious patterns."""

    max_input_length: int = 10000
    """Maximum allowed length for user inputs."""

    allowed_egress: Optional[List[Tuple[str, int]]] = None
    """Allowlist of (host, port) pairs; when set, BasicSecurityManager rejects other egress."""


# RAG system configuration


class RAGPathSettings(BaseModel):
    """Schema for RAG system paths."""

    files_directory: str = "/app/docs"
    """Directory for storing uploaded documents"""

    vector_store_dir: str = "/app/vector_store"
    """Directory for vector store files (e.g., FAISS)"""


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

    max_chunk_chars: int = Field(default=1500, ge=100)
    """Maximum characters per chunk when splitting documents"""

    enable_ocr: bool = False
    """Enable OCR for image-based PDFs; needs the documents extra plus poppler and tesseract."""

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
    """Schema for the complete RAG system, usable by any retrieval pipeline."""

    paths: RAGPathSettings = Field(default_factory=RAGPathSettings)
    """File and storage paths"""

    document_processing: DocumentProcessingSettings = Field(
        default_factory=DocumentProcessingSettings
    )
    """Document processing settings"""

    embeddings: EmbeddingSettings = Field(default_factory=EmbeddingSettings)
    """Embedding model configuration"""

    retrieval: RetrievalSettings = Field(default_factory=RetrievalSettings)
    """Retrieval parameters"""

    vector_store: VectorStoreSettings = Field(default_factory=VectorStoreSettings)
    """Vector store configuration"""


class ResearchProviderSettings(BaseModel):
    tavily: bool = True
    exa: bool = True
    google: bool = False


class ResearchExaSettings(BaseModel):
    search_type: str = "auto"
    max_results: int = 10
    content_mode: str = "text"


class ResearchAcquisitionSettings(BaseModel):
    order: List[str] = Field(
        default_factory=lambda: ["provider_content", "firecrawl", "crawl4ai"]
    )


class ResearchFirecrawlSettings(BaseModel):
    enabled: bool = False
    only_main_content: bool = True


class ResearchCrawl4AISettings(BaseModel):
    enabled: bool = False
    max_depth: int = 1
    max_pages: int = 20
    same_domain_only: bool = True


class ResearchHybridRetrievalSettings(BaseModel):
    backend: str = "qdrant"
    dense_candidates: int = 50
    sparse_candidates: int = 50
    fusion: str = "rrf"
    fused_candidates: int = 40
    dense_weight: float = 1.0
    sparse_weight: float = 1.0
    rerank_candidates: int = 40
    final_k: int = 10


class ResearchQdrantSettings(BaseModel):
    url: str = "http://localhost:6333"
    api_key: Optional[str] = None
    collection: str = "fair_llm_web_rag"


class ResearchLoopSettings(BaseModel):
    max_iterations: int = 4
    max_search_queries: int = 12
    max_sources: int = 40
    max_pages_per_source: int = 10
    max_total_pages: int = 100
    max_network_requests: int = 100


class ResearchSourceQualitySettings(BaseModel):
    max_results_per_domain: int = 3


class ResearchSettings(BaseModel):
    providers: ResearchProviderSettings = Field(
        default_factory=ResearchProviderSettings
    )
    exa: ResearchExaSettings = Field(default_factory=ResearchExaSettings)
    acquisition: ResearchAcquisitionSettings = Field(
        default_factory=ResearchAcquisitionSettings
    )
    firecrawl: ResearchFirecrawlSettings = Field(
        default_factory=ResearchFirecrawlSettings
    )
    crawl4ai: ResearchCrawl4AISettings = Field(default_factory=ResearchCrawl4AISettings)
    retrieval: ResearchHybridRetrievalSettings = Field(
        default_factory=ResearchHybridRetrievalSettings
    )
    qdrant: ResearchQdrantSettings = Field(default_factory=ResearchQdrantSettings)
    loop: ResearchLoopSettings = Field(default_factory=ResearchLoopSettings)
    source_quality: ResearchSourceQualitySettings = Field(
        default_factory=ResearchSourceQualitySettings
    )


# Cache configuration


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


# LLM configuration


class LLMSettings(BaseModel):
    """Schema for LLM-specific settings."""

    max_retries: int = Field(default=3, ge=0)
    """Maximum retry attempts for LLM calls"""

    timeout: int = Field(default=120, ge=10)
    """Timeout in seconds for LLM calls"""


# MCP configuration


class MCPServerConfig(BaseModel):
    """One MCP server connection, over stdio (subprocess) or SSE (HTTP)."""

    name: str
    """Unique identifier for this MCP server."""

    transport: Literal["stdio", "sse"] = "stdio"
    """Transport type: stdio for a subprocess, sse for HTTP SSE."""

    # stdio transport
    command: Optional[str] = None
    """Command that launches the MCP server."""

    args: Optional[List[str]] = None
    """Arguments for the command."""

    env: Optional[Dict[str, str]] = None
    """Environment variables to pass to the subprocess."""

    # SSE transport
    url: Optional[str] = None
    """URL for SSE transport."""

    # Common options
    timeout: int = Field(default=30, ge=1)
    """Timeout in seconds for MCP operations."""

    enabled: bool = True
    """Whether this server is enabled."""

    max_tool_description_chars: int = Field(default=0, ge=0)
    """Characters of this server's tool descriptions kept in the catalog. 0 = unlimited."""

    max_tool_schema_properties: int = Field(default=0, ge=0)
    """Properties of a tool input schema turned into typed fields; a schema past
    this falls back to a permissive model. 0 = unlimited."""

    max_tools_per_server: int = Field(default=0, ge=0)
    """Tools registered from this server; the overflow is dropped with a warning. 0 = unlimited."""


class MCPSettings(BaseModel):
    """Model Context Protocol configuration: external tool servers and the tool prefix."""

    enabled: bool = False
    """Master switch for MCP support."""

    servers: List[MCPServerConfig] = Field(default_factory=list)
    """MCP servers to connect to."""

    tool_prefix: str = "mcp"
    """Prefix for MCP tool names, to avoid collisions with local tools."""

    auto_discover: bool = True
    """Discover tools from connected servers at startup."""


# Main application settings


class ToolDispatchSettings(BaseModel):
    """How a turn's batch of tool calls is scheduled.

    Controls whether READ_ONLY and EXTERNAL_READ calls run concurrently and
    how many at once. MUTATING and EXTERNAL calls always run sequentially.
    """

    parallel_read_only: bool = True
    """If True, contiguous READ_ONLY and EXTERNAL_READ tool calls in a batch run concurrently."""

    max_parallel_tools: int = Field(default=8, ge=1)
    """Maximum parallel-safe tool calls to run at once within a parallel group."""

    max_actions_per_turn: int = Field(default=16, ge=1)
    """Upper bound on actions per planner turn; an oversized turn raises PlannerParseError before dispatch."""


class BreakerSettings(BaseModel):
    """Per-provider circuit breaker knobs for the MAL adapters' async paths."""

    enabled: bool = False
    """If False, breakers are not consulted on ainvoke/astream paths."""

    failure_threshold: int = Field(default=5, ge=1)
    """Provider-health failures within the window that trip the breaker open."""

    window_seconds: float = Field(default=60.0, gt=0)
    """Rolling window for counting provider-health failures."""

    cooldown_seconds: float = Field(default=30.0, gt=0)
    """How long the breaker stays open before a single half-open probe."""


class SanitizerSettings(BaseModel):
    """Degenerate-output recovery: retry the parse on a trimmed completion and emit DegenerateOutputTrimmedEvent."""

    enabled: bool = False
    """If False, planner parse failures do not attempt degenerate trim."""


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

    max_worker_raw_output_chars: int = Field(default=0, ge=0)
    """Characters of a worker's rejected answer kept as raw_output on the error."""

    max_correction_chars: int = Field(default=0, ge=0)
    """Characters of a parse error's wording quoted in the correction message."""


class ExtractionLimits(BaseModel):
    """Caps on the web data extractor's untrusted text. 0 = unlimited."""

    max_llm_text_chars: int = Field(default=0, ge=0)
    """Characters of fetched page or document text handed to the extraction model."""

    max_context_chars: int = Field(default=0, ge=0)
    """Characters of the extraction context placed in the prompt and in result metadata."""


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


class GraphingLimits(BaseModel):
    """Bounds on the built-in graphing tool. 0 = unbounded."""

    render_wait_seconds: int = Field(default=0, ge=0)
    """Seconds a render waits for the process-wide plot serialization point
    before it fails with a typed timeout; 0 waits as long as it takes."""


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
    extraction: ExtractionLimits = Field(default_factory=ExtractionLimits)
    logging: LoggingLimits = Field(default_factory=LoggingLimits)
    memory: MemoryLimits = Field(default_factory=MemoryLimits)
    mcp: MCPLimits = Field(default_factory=MCPLimits)
    documents: DocumentLimits = Field(default_factory=DocumentLimits)
    autograder: AutograderLimits = Field(default_factory=AutograderLimits)
    files: FileLimits = Field(default_factory=FileLimits)
    shell: ShellLimits = Field(default_factory=ShellLimits)
    graphing: GraphingLimits = Field(default_factory=GraphingLimits)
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
    """Top-level settings schema aggregating every section."""

    api_keys: APIKeys
    """Third-party API keys."""

    models: Dict[str, ModelSettings]
    """Model settings keyed by a custom alias."""

    default_model: str
    """The models key used by default."""

    security: SecuritySettings = Field(default_factory=SecuritySettings)
    """Security settings; defaults apply when the section is absent."""

    search_engine: SearchEngineSettings = Field(default_factory=SearchEngineSettings)
    """Search engine configuration."""

    research: ResearchSettings = Field(default_factory=ResearchSettings)
    """Deep web research configuration."""

    rag_system: Optional[RAGSystemSettings] = Field(default_factory=RAGSystemSettings)
    """RAG system configuration."""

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
