# <NOT_REVIEWED>
# fairlib/__init__.py
"""The fairlib public API: one import location for the framework's classes and tools.

Core data types, errors, and events are imported eagerly. Everything else is
loaded on first access through the module-level __getattr__ (PEP 562); the
TYPE_CHECKING block repeats those imports so IDEs and type checkers see the
full surface.
"""

import importlib
from typing import TYPE_CHECKING

# Lightweight core types with no heavy dependencies, imported eagerly.
# Hand-grouped by section so the comments stay with their imports.
# isort: off
# The distribution is fair-llm; core.version reads its metadata and reports a
# placeholder for an uninstalled source tree.
from fairlib.core.version import __version__
from fairlib.core.config import (
    configure_settings,
    load_settings,
    settings,
    settings_overlay,
)
from fairlib.core.types import Document
from fairlib.core.message import (
    Block,
    MediaBlock,
    Message,
    TextBlock,
    ThinkingBlock,
    ToolCallBlock,
    ToolResultBlock,
    Usage,
    DoneReason,
    Provenance,
    Thought,
    Action,
    Observation,
    FinalAnswer,
    ToolCallBatch,
    coalesce_user_turns,
    current_request_index,
    with_context,
    normalize_user_input,
    observation_text,
    tool_turn_violation,
)
from fairlib.core.types import SideEffect
from fairlib.core.errors import (
    FairlibError,
    PlannerParseError,
    NoJsonValueError,
    AdapterError,
    DegradedResponse,
    MCPError,
    ToolInvocationError,
    ToolInputValidationError,
    InputRequired,
    NetworkEgressDeniedError,
    EgressPolicyDeniedError,
    ResourceBoundExceededError,
    ResourceExhaustedError,
    SandboxUnavailableError,
    SandboxWorkerError,
    CapabilityDeniedError,
    CapabilityAttenuationError,
    AuthorizationDeniedError,
    PromptConfigurationUnsupportedError,
    MaxStepsExceeded,
    LoopGuardStoppedError,
    InvalidAgentInputError,
    PauseRefused,
    ValidatorRejectedError,
    ValidatorError,
    ActionVerificationError,
    LifecycleHookError,
    ContextProviderError,
    EventBusError,
    ConfigurationError,
    DocumentProcessingError,
    CitationVerificationError,
    ToolLookupError,
    ToolNotFoundError,
    AmbiguousToolError,
    ToolGroupNotFoundError,
    BudgetExceededError,
    DayLedgerBusyError,
    LeaseLostError,
    PositionConflict,
    JobConflict,
    DuplicateJobError,
    WorkQueueBusyError,
)
from fairlib.core.optional_deps import MissingExtraError
from fairlib.core.events import (
    ActionVerificationEvent,
    AgentRunEndEvent,
    AgentRunStartEvent,
    AgentStepEvent,
    DraftRejectedEvent,
    ContextContributedEvent,
    CitationVerificationEvent,
    DegradedResponseEvent,
    FairlibEvent,
    GroundingAppliedEvent,
    LifecycleHookAction,
    LifecycleHookEvent,
    LifecycleHookPoint,
    LoopGuardTrippedEvent,
    MemorySummarizedEvent,
    CompactionFailedEvent,
    ModelInvocationEvent,
    ModelInvocationOutcome,
    ModelRequestEvent,
    ChatTemplateFallbackEvent,
    ChatTemplateFallbackReason,
    ModelStreamAnswerEvent,
    ModelStreamChunkEvent,
    ModelStreamEndEvent,
    ModelStreamStartEvent,
    PlannerParseErrorEvent,
    PromptsReloadedEvent,
    ResponseRepeatEvent,
    ScheduledGroup,
    StreamFinishReason,
    StreamSource,
    ConstrainedDecodingDeclinedEvent,
    AddedNullsRemovedEvent,
    ToolBatchScheduledEvent,
    NetworkEgressDeniedEvent,
    AuthorizationEvent,
    AuthorizerChainChangedEvent,
    ObservationWithheldEvent,
    ToolRunStateIgnoredEvent,
    CapabilityDeniedEvent,
    BudgetExceededEvent,
    BoundedRunEvent,
    JobClaimedEvent,
    JobReclaimedEvent,
    JobDeadLetterEvent,
    JobRestartEvent,
    JobQuarantinedEvent,
    JobReleasedEvent,
    JobCompletedEvent,
    JobParkedEvent,
    JobResumedEvent,
    ToolCallPostEvent,
    ToolCallPreEvent,
    ToolCallRetryEvent,
    ModelRetryEvent,
    TruncatedFinalAnswerEvent,
    UnverifiedCompletionEvent,
    BreakerStateChangeEvent,
    Verdict,
    SubscriptionHandle,
)
from fairlib.core.budget import (
    BudgetScope,
    CostBudget,
    CostRates,
    cost_budget_scope,
    current_cost_budget,
)
from fairlib.core.event_bus import AgentEventBus
# isort: on

# Component name -> module path, used by __getattr__ below.
_LAZY_LOAD_MAP = {
    # Action verification
    "ActionVerifier": "fairlib.core.interfaces.action_verifier",
    # Tool-call authorization
    "Authorizer": "fairlib.core.interfaces.authorizer",
    "InputChannel": "fairlib.core.interfaces.input_channel",
    "AbstractDurableExecutor": "fairlib.core.interfaces.durable_executor",
    "Allow": "fairlib.core.authorization",
    "Deny": "fairlib.core.authorization",
    "Ask": "fairlib.core.authorization",
    "Decision": "fairlib.core.authorization",
    "AuthorizationRequest": "fairlib.core.authorization",
    "Taint": "fairlib.core.types",
    "Validator": "fairlib.core.interfaces.validator",
    "InputScreen": "fairlib.core.interfaces.input_screen",
    "Perception": "fairlib.core.interfaces.perception",
    "VerificationContext": "fairlib.core.types",
    "VerificationResult": "fairlib.core.types",
    # Two-sided RAG grounding
    "GroundedContextBuilder": "fairlib.core.interfaces.grounding",
    "SourceLookup": "fairlib.core.interfaces.grounding",
    "CitationCheck": "fairlib.core.grounding",
    "CitationCheckStatus": "fairlib.core.grounding",
    "CitationKind": "fairlib.core.grounding",
    "CitationReport": "fairlib.core.grounding",
    "ExtractedCitation": "fairlib.core.grounding",
    "GroundedContext": "fairlib.core.grounding",
    "GroundedSource": "fairlib.core.grounding",
    "SourceLookupResult": "fairlib.core.grounding",
    "SourceLookupStatus": "fairlib.core.grounding",
    "escape_grounding_delimiters": "fairlib.core.grounding",
    "extract_citations": "fairlib.core.grounding",
    "numbered_sources": "fairlib.modules.memory.grounding",
    "CitationVerifier": "fairlib.modules.memory.citation_verifier",
    # Lifecycle hooks
    "PreModelHook": "fairlib.core.interfaces.lifecycle_hooks",
    "PostToolHook": "fairlib.core.interfaces.lifecycle_hooks",
    "LifecycleHooks": "fairlib.core.lifecycle_hooks",
    "HookVeto": "fairlib.core.lifecycle_hooks",
    "ObservationRewrite": "fairlib.core.lifecycle_hooks",
    "PreModelHookContext": "fairlib.core.lifecycle_hooks",
    "PostToolHookContext": "fairlib.core.lifecycle_hooks",
    # Core Data Types (less common or more specialized)
    "FinalGrade": "fairlib.core.types",
    "GradingCriterion": "fairlib.core.types",
    "AgentRunTrace": "fairlib.core.trace",
    "FileSessionStore": "fairlib.core.file_session_store",
    "SqliteSessionStore": "fairlib.core.sqlite_session_store",
    "ResponsePool": "fairlib.utils.response_pool",
    "ResponsePoolState": "fairlib.core.types",
    "SessionRegistry": "fairlib.core.session_registry",
    "SessionStatus": "fairlib.core.types",
    # The session log
    "SessionLog": "fairlib.core.session_log",
    "TranscriptView": "fairlib.core.session_log",
    "ViewGroup": "fairlib.core.session_log",
    "Compaction": "fairlib.core.session_records",
    "NeedsInput": "fairlib.core.session_records",
    "InputRequest": "fairlib.core.session_records",
    "InputResponse": "fairlib.core.session_records",
    "ResumeInput": "fairlib.core.session_records",
    "Unavailable": "fairlib.core.session_records",
    "CallResume": "fairlib.core.session_records",
    "Commit": "fairlib.core.session_records",
    "Range": "fairlib.core.session_records",
    "Rewound": "fairlib.core.session_records",
    "Reset": "fairlib.core.session_records",
    "Status": "fairlib.core.session_records",
    "Pending": "fairlib.core.session_records",
    "Answered": "fairlib.core.session_records",
    "LogRecord": "fairlib.core.session_records",
    "record_from_dict": "fairlib.core.session_records",
    "TraceEventRecord": "fairlib.core.trace",
    "TraceRecorder": "fairlib.core.trace",
    "TraceStepRecord": "fairlib.core.trace",
    "generation_options_scope": "fairlib.core.generation_options",
    # Prompt Engineering Infrastructure
    "PromptBuilder": "fairlib.core.prompts",
    "PromptItem": "fairlib.core.prompts",
    "RoleDefinition": "fairlib.core.prompts",
    "FormatInstruction": "fairlib.core.prompts",
    "Example": "fairlib.core.prompts",
    "PromptCapture": "fairlib.core.prompts.models",
    "PromptContent": "fairlib.core.prompts.models",
    "PromptEntry": "fairlib.core.prompts.models",
    # Core Interfaces (for type hinting and custom implementations)
    "AbstractModelAdapter": "fairlib.core.interfaces.model_adapter",
    "AbstractCostLedger": "fairlib.core.interfaces.cost_ledger",
    "Pricing": "fairlib.core.interfaces.pricing",
    "FileCostLedger": "fairlib.core.file_cost_ledger",
    "ChatModel": "fairlib.core.chat_model",
    "ModelEvent": "fairlib.core.model_events",
    "ModelFinished": "fairlib.core.model_events",
    "ModelRequest": "fairlib.core.model_events",
    "PreparedRequest": "fairlib.core.model_events",
    "RenderedPrompt": "fairlib.core.model_events",
    "TextDelta": "fairlib.core.model_events",
    "ThinkingDelta": "fairlib.core.model_events",
    "ToolCallDelta": "fairlib.core.model_events",
    "ToolSpec": "fairlib.core.model_events",
    "UsageDelta": "fairlib.core.model_events",
    "ModelDescription": "fairlib.core.types",
    "ModelCapabilities": "fairlib.core.types",
    "ModelNeeds": "fairlib.core.types",
    "AbstractPlanner": "fairlib.core.interfaces.planner",
    "AbstractStreamFilter": "fairlib.core.interfaces.streaming",
    "AbstractTool": "fairlib.core.interfaces.tools",
    "ToolSource": "fairlib.core.interfaces.tool_source",
    "ToolCallContext": "fairlib.core.types",
    "ToolRunContext": "fairlib.core.types",
    "ToolSourceContext": "fairlib.core.types",
    "VERIFIED_NO_AGENT_SIDE_EGRESS": "fairlib.core.tool_declarations",
    "AbstractVectorStore": "fairlib.core.interfaces.memory",
    "AbstractRetriever": "fairlib.core.interfaces.memory",
    "CrossEncoderScorer": "fairlib.core.interfaces.memory",
    "checked_document_metadata": "fairlib.core.metadata_filter",
    "checked_metadata_filter": "fairlib.core.metadata_filter",
    "metadata_matches": "fairlib.core.metadata_filter",
    "checked_embedding_batch": "fairlib.core.vector_checks",
    "checked_vector_length": "fairlib.core.vector_checks",
    "checked_batch": "fairlib.core.session_store_checks",
    "checked_drop": "fairlib.core.session_store_checks",
    "checked_fork": "fairlib.core.session_store_checks",
    "checked_search": "fairlib.core.session_store_checks",
    "checked_start": "fairlib.core.session_store_checks",
    "search_text": "fairlib.core.session_store_checks",
    "AbstractEmbedder": "fairlib.core.interfaces.embedder",
    "AbstractCommunicator": "fairlib.core.interfaces.communicator",
    "AbstractSessionStore": "fairlib.core.interfaces.session_store",
    "Compactor": "fairlib.core.interfaces.compactor",
    "ContextProvider": "fairlib.core.interfaces.context_provider",
    "AbstractLongTermMemory": "fairlib.core.interfaces.long_term_memory",
    # Agent Primitives & Orchestrators
    "AbstractAgent": "fairlib.core.interfaces.agent",
    "SimpleAgent": "fairlib.modules.agent.simple_agent",
    "WorkerAgentTool": "fairlib.modules.agent.worker_tool",
    "WorkerSubtaskInput": "fairlib.modules.agent.worker_tool",
    "build_worker_manager": "fairlib.modules.agent.worker_manager",
    "InMemoryCommunicator": "fairlib.modules.communication.in_memory_communicator",
    "AgentFactory": "fairlib.modules.agent.factory",
    "save_agent_config": "fairlib.modules.agent.factory",
    "load_agent": "fairlib.modules.agent.factory",
    "load_prompts_into_agent": "fairlib.modules.agent.factory",
    "save_multi_agent_config": "fairlib.modules.agent.factory",
    "load_multi_agent": "fairlib.modules.agent.factory",
    "AgentConfigDocument": "fairlib.core.agent_config",
    "MultiAgentConfigDocument": "fairlib.core.agent_config",
    # Persistence
    "strict_json_data": "fairlib.core.persistence",
    "write_text_atomic": "fairlib.core.persistence",
    # Orchestration
    "AbstractJobStore": "fairlib.core.interfaces.orchestration",
    "WorkQueue": "fairlib.core.work_queue",
    "JobRecord": "fairlib.core.types",
    "JobStatus": "fairlib.core.types",
    "FileJobStore": "fairlib.modules.orchestration",
    "JobRunner": "fairlib.modules.orchestration",
    # Planners
    "ReActPlanner": "fairlib.modules.planning.react_planner",
    "ReplyFormat": "fairlib.modules.planning.react_planner",
    # Memory & RAG Components
    "WindowCompactor": "fairlib.modules.memory.compactors",
    "SummarizingCompactor": "fairlib.modules.memory.compactors",
    "FileContextProvider": "fairlib.modules.memory.file_context",
    "VectorLongTermMemory": "fairlib.modules.memory.long_term",
    "RecallContextProvider": "fairlib.modules.memory.long_term",
    "ChromaDBVectorStore": "fairlib.modules.memory.vector_chroma",
    "InMemoryVectorStore": "fairlib.modules.memory.vector_inmemory",
    "FaissVectorStore": "fairlib.modules.memory.vector_faiss",
    "SentenceTransformerEmbedder": "fairlib.modules.memory.embedder",
    "SimpleRetriever": "fairlib.modules.memory.retriever",
    "CrossEncoderRerankingRetriever": "fairlib.modules.memory.retriever_rerank",
    "fixed_size_chunks": "fairlib.utils.chunking",
    "Chunker": "fairlib.core.interfaces.chunking",
    "TextExtractor": "fairlib.core.interfaces.extraction",
    # Model Adapters (MAL)
    "OpenAIAdapter": "fairlib.modules.mal.openai_adapter",
    "AnthropicAdapter": "fairlib.modules.mal.anthropic_adapter",
    "GeminiAdapter": "fairlib.modules.mal.gemini_adapter",
    "OllamaAdapter": "fairlib.modules.mal.local_llama_adapter",
    "HuggingFaceAdapter": "fairlib.modules.mal.huggingface_adapter",
    "LoadBalancerAdapter": "fairlib.modules.mal.load_balancer_adapter",
    "ModelManager": "fairlib.modules.mal.model_manager",
    # Tool Components
    "ToolRegistry": "fairlib.core.tool_registry",
    "ToolExecutor": "fairlib.core.tool_executor",
    "ToolCallResult": "fairlib.core.types",
    "ToolOutput": "fairlib.core.types",
    "TextResult": "fairlib.core.types",
    "MediaResult": "fairlib.core.types",
    "WorkerSummaryResult": "fairlib.core.types",
    "FailedCall": "fairlib.core.types",
    "StringInput": "fairlib.core.types",
    "CapabilityBag": "fairlib.core.capability_bag",
    # Bounded subprocess seam
    "JsonValue": "fairlib.core.sandbox",
    "Bound": "fairlib.core.sandbox",
    "IsolationLevel": "fairlib.core.sandbox",
    "isolation_satisfies": "fairlib.core.sandbox",
    "ComputeBounds": "fairlib.core.sandbox",
    "BoundedDispatch": "fairlib.core.sandbox",
    "ToolRoute": "fairlib.core.sandbox",
    "ToolRouteKind": "fairlib.core.sandbox",
    "DeniedGrant": "fairlib.core.sandbox",
    "GrantKind": "fairlib.core.errors",
    "PathGrants": "fairlib.core.sandbox",
    "ExecConfinement": "fairlib.core.sandbox",
    "ExecResult": "fairlib.core.sandbox",
    "Isolation": "fairlib.core.sandbox",
    "AbstractWorkspace": "fairlib.core.interfaces.workspace",
    "LocalWorkspace": "fairlib.modules.security.local_workspace",
    "ManagedWorkspace": "fairlib.core.managed_workspace",
    "RaisedInChild": "fairlib.core.sandbox",
    "BoundedResult": "fairlib.core.sandbox",
    "bounded_entry_point": "fairlib.core.sandbox",
    "require_reached_level": "fairlib.core.bounded_dispatch",
    # Built-in Tools
    "SimpleCalculatorTool": "fairlib.modules.action.tools.builtin_tools.simple_calculator",
    "CalculatorResult": "fairlib.modules.action.tools.builtin_tools.simple_calculator",
    "AdvancedCalculusTool": "fairlib.modules.action.tools.advanced_calculus_tool",
    "CalculusResult": "fairlib.modules.action.tools.advanced_calculus_tool",
    # Standard Tools (read-only agentic search)
    "ReadFileTool": "fairlib.modules.action.tools.builtin_tools.read_file",
    "FileContent": "fairlib.modules.action.tools.builtin_tools.read_file",
    "ListDirTool": "fairlib.modules.action.tools.builtin_tools.list_dir",
    "DirListing": "fairlib.modules.action.tools.builtin_tools.list_dir",
    "GlobTool": "fairlib.modules.action.tools.builtin_tools.glob_tool",
    "GlobMatches": "fairlib.modules.action.tools.builtin_tools.glob_tool",
    "GrepTool": "fairlib.modules.action.tools.builtin_tools.grep_tool",
    "GrepResult": "fairlib.modules.action.tools.builtin_tools.grep_tool",
    # Standard Tools (mutating: write / edit / replace / shell)
    "WriteFileTool": "fairlib.modules.action.tools.builtin_tools.write_file",
    "WriteResult": "fairlib.modules.action.tools.builtin_tools.write_file",
    "EditFileTool": "fairlib.modules.action.tools.builtin_tools.edit_file",
    "EditResult": "fairlib.modules.action.tools.builtin_tools.edit_file",
    "ReplaceFileTool": "fairlib.modules.action.tools.builtin_tools.replace_file",
    "ReplaceResult": "fairlib.modules.action.tools.builtin_tools.replace_file",
    "ShellTool": "fairlib.modules.action.tools.builtin_tools.shell_tool",
    "DEFAULT_SHELL_EXECUTABLES": "fairlib.modules.action.tools.builtin_tools.shell_tool",
    "ShellResult": "fairlib.modules.action.tools.builtin_tools.shell_tool",
    # Autograder Tools
    "RAGQueryTool": "fairlib.modules.action.tools.rag_tool",
    "RememberTool": "fairlib.modules.action.tools.memory_tools",
    "RecallTool": "fairlib.modules.action.tools.memory_tools",
    "GradeEssayFromRubricTool": "fairlib.modules.action.tools.grading_tool",
    "GradeCodeFromRubricTool": "fairlib.modules.action.tools.grading_tool",
    "GradeResult": "fairlib.modules.action.tools.grading_tool",
    "CodeExecutionTool": "fairlib.modules.action.tools.code_execution_tool",
    "CodeTestReport": "fairlib.modules.action.tools.code_execution_tool",
    "RunPythonTool": "fairlib.modules.action.tools.run_python_tool",
    "PythonRunResult": "fairlib.modules.action.tools.run_python_tool",
    # Security
    "SecurityManager": "fairlib.core.security_manager",
    "default_input_screen": "fairlib.core.security_manager",
    # MCP (Model Context Protocol) Components
    "MCPToolSource": "fairlib.modules.mcp.client.mcp_tool_source",
    "MCPServer": "fairlib.modules.mcp.server.mcp_server",
    "MCPPromptArgument": "fairlib.core.mcp_specs",
    "MCPPromptSpec": "fairlib.core.mcp_specs",
    "MCPResourceSpec": "fairlib.core.mcp_specs",
    # MCP Configuration Schemas
    "MCPServerConfig": "fairlib.core.config_schemas",
    # Settings schemas
    "AppSettings": "fairlib.core.config_schemas",
    # Document ingestion
    "DocumentProcessor": "fairlib.utils.document_processor",
    # Conformance suites
    "ConcurrencyGate": "fairlib.conformance",
    "ToolCase": "fairlib.conformance",
    "ConformanceFinding": "fairlib.conformance",
    "ConformanceReport": "fairlib.conformance",
    "CheckStatus": "fairlib.conformance",
    "ConformanceCase": "fairlib.conformance",
    "VectorStoreCase": "fairlib.conformance",
    "EmbedderCase": "fairlib.conformance",
    "RetrieverCase": "fairlib.conformance",
    "CrossEncoderScorerCase": "fairlib.conformance",
    "ActionVerifierCase": "fairlib.conformance",
    "ValidatorCase": "fairlib.conformance",
    "InputScreenCase": "fairlib.conformance",
    "PerceptionCase": "fairlib.conformance",
    "PreModelHookCase": "fairlib.conformance",
    "PostToolHookCase": "fairlib.conformance",
    "CheckerCase": "fairlib.conformance",
    "ChunkerCase": "fairlib.conformance",
    "TextExtractorCase": "fairlib.conformance",
    "AgentBuilderCase": "fairlib.conformance",
    "AgentCase": "fairlib.conformance",
    "AuthorizerCase": "fairlib.conformance",
    "InputChannelCase": "fairlib.conformance",
    "DurableExecutorCase": "fairlib.conformance",
    "SourceLookupCase": "fairlib.conformance",
    "GroundedContextBuilderCase": "fairlib.conformance",
    "CommunicatorCase": "fairlib.conformance",
    "CompactorCase": "fairlib.conformance",
    "ContextProviderCase": "fairlib.conformance",
    "LongTermMemoryCase": "fairlib.conformance",
    "StreamFilterCase": "fairlib.conformance",
    "PlannerCase": "fairlib.conformance",
    "CostLedgerCase": "fairlib.conformance",
    "SessionStoreCase": "fairlib.conformance",
    "JobStoreCase": "fairlib.conformance",
    "WorkspaceCase": "fairlib.conformance",
    "PricingCase": "fairlib.conformance",
    "ModelAdapterCase": "fairlib.conformance",
    "ModelScenario": "fairlib.conformance",
    "check_conformance": "fairlib.conformance",
    "probe_live_adapter": "fairlib.conformance",
    # Evaluation
    "TaskSpec": "fairlib.core.types",
    "CheckContext": "fairlib.core.types",
    "CheckResult": "fairlib.core.types",
    "AgentBuilder": "fairlib.core.interfaces.evaluation",
    "Checker": "fairlib.core.interfaces.evaluation",
    "arun_cell": "fairlib.evaluation.runner",
    "CellResult": "fairlib.evaluation.runner",
    "TaskResult": "fairlib.evaluation.runner",
    "write_report": "fairlib.evaluation.report",
}

# A literal list rather than one computed from _LAZY_LOAD_MAP, because static
# analyzers resolve names from __all__. Section order mirrors the map.
__all__ = [
    # Eagerly loaded components
    "__version__",
    "settings",
    "configure_settings",
    "load_settings",
    "settings_overlay",
    "Document",
    "Message",
    "Block",
    "TextBlock",
    "MediaBlock",
    "ThinkingBlock",
    "ToolCallBlock",
    "ToolResultBlock",
    "Usage",
    "DoneReason",
    "Provenance",
    "Thought",
    "Action",
    "Observation",
    "FinalAnswer",
    "ToolCallBatch",
    "coalesce_user_turns",
    "current_request_index",
    "with_context",
    "observation_text",
    "tool_turn_violation",
    "SideEffect",
    "ToolOutput",
    "TextResult",
    "MediaResult",
    "WorkerSummaryResult",
    "FailedCall",
    "StringInput",
    "CapabilityBag",
    "BudgetScope",
    "CostBudget",
    "CostRates",
    "cost_budget_scope",
    "current_cost_budget",
    "FairlibError",
    "PlannerParseError",
    "NoJsonValueError",
    "AdapterError",
    "DegradedResponse",
    "MCPError",
    "ToolInvocationError",
    "ToolInputValidationError",
    "NetworkEgressDeniedError",
    "EgressPolicyDeniedError",
    "ResourceBoundExceededError",
    "ResourceExhaustedError",
    "SandboxUnavailableError",
    "SandboxWorkerError",
    "CapabilityDeniedError",
    "BudgetExceededError",
    "DayLedgerBusyError",
    "LeaseLostError",
    "PositionConflict",
    "JobConflict",
    "DuplicateJobError",
    "WorkQueueBusyError",
    "CapabilityAttenuationError",
    "AuthorizationDeniedError",
    "PromptConfigurationUnsupportedError",
    "MaxStepsExceeded",
    "LoopGuardStoppedError",
    "InvalidAgentInputError",
    "PauseRefused",
    "ValidatorRejectedError",
    "ValidatorError",
    "ActionVerificationError",
    "LifecycleHookError",
    "ContextProviderError",
    "InputRequired",
    "EventBusError",
    "ConfigurationError",
    "DocumentProcessingError",
    "CitationVerificationError",
    "ToolLookupError",
    "ToolNotFoundError",
    "AmbiguousToolError",
    "ToolGroupNotFoundError",
    "MissingExtraError",
    "ActionVerificationEvent",
    "AgentRunEndEvent",
    "AgentRunStartEvent",
    "AgentStepEvent",
    "DraftRejectedEvent",
    "ContextContributedEvent",
    "CitationVerificationEvent",
    "FairlibEvent",
    "GroundingAppliedEvent",
    "LifecycleHookAction",
    "LifecycleHookEvent",
    "LifecycleHookPoint",
    "LoopGuardTrippedEvent",
    "MemorySummarizedEvent",
    "CompactionFailedEvent",
    "DegradedResponseEvent",
    "ModelInvocationEvent",
    "ModelInvocationOutcome",
    "ModelRequestEvent",
    "ChatTemplateFallbackEvent",
    "ChatTemplateFallbackReason",
    "ModelStreamAnswerEvent",
    "ModelStreamChunkEvent",
    "ModelStreamEndEvent",
    "ModelStreamStartEvent",
    "PlannerParseErrorEvent",
    "PromptsReloadedEvent",
    "ResponseRepeatEvent",
    "ScheduledGroup",
    "StreamFinishReason",
    "StreamSource",
    "ReplyFormat",
    "ConstrainedDecodingDeclinedEvent",
    "AddedNullsRemovedEvent",
    "ToolBatchScheduledEvent",
    "ToolCallPostEvent",
    "NetworkEgressDeniedEvent",
    "AuthorizationEvent",
    "ObservationWithheldEvent",
    "AuthorizerChainChangedEvent",
    "ToolRunStateIgnoredEvent",
    "CapabilityDeniedEvent",
    "BudgetExceededEvent",
    "BoundedRunEvent",
    "JobClaimedEvent",
    "JobReclaimedEvent",
    "JobDeadLetterEvent",
    "JobRestartEvent",
    "JobQuarantinedEvent",
    "JobReleasedEvent",
    "JobCompletedEvent",
    "JobParkedEvent",
    "JobResumedEvent",
    "ToolCallPreEvent",
    "ToolCallRetryEvent",
    "ModelRetryEvent",
    "TruncatedFinalAnswerEvent",
    "UnverifiedCompletionEvent",
    "BreakerStateChangeEvent",
    "Validator",
    "InputScreen",
    "Perception",
    "Verdict",
    "ActionVerifier",
    "Authorizer",
    "InputChannel",
    "AbstractDurableExecutor",
    "Allow",
    "Deny",
    "Ask",
    "Decision",
    "AuthorizationRequest",
    "Taint",
    "VerificationContext",
    "VerificationResult",
    "GroundedContextBuilder",
    "SourceLookup",
    "CitationCheck",
    "CitationCheckStatus",
    "CitationKind",
    "CitationReport",
    "ExtractedCitation",
    "GroundedContext",
    "GroundedSource",
    "SourceLookupResult",
    "SourceLookupStatus",
    "escape_grounding_delimiters",
    "extract_citations",
    "numbered_sources",
    "CitationVerifier",
    "PreModelHook",
    "PostToolHook",
    "LifecycleHooks",
    "HookVeto",
    "ObservationRewrite",
    "PreModelHookContext",
    "PostToolHookContext",
    "AgentEventBus",
    "SubscriptionHandle",
    # Core Data Types
    "FinalGrade",
    "GradingCriterion",
    "AgentRunTrace",
    "FileSessionStore",
    "SqliteSessionStore",
    "ResponsePool",
    "ResponsePoolState",
    "SessionRegistry",
    "SessionStatus",
    "SessionLog",
    "TranscriptView",
    "ViewGroup",
    "Compaction",
    "NeedsInput",
    "InputRequest",
    "InputResponse",
    "ResumeInput",
    "Unavailable",
    "CallResume",
    "Commit",
    "Range",
    "Rewound",
    "Reset",
    "Status",
    "Pending",
    "Answered",
    "LogRecord",
    "record_from_dict",
    "TraceEventRecord",
    "TraceRecorder",
    "TraceStepRecord",
    "generation_options_scope",
    "normalize_user_input",
    # Prompt Engineering Infrastructure
    "PromptBuilder",
    "PromptItem",
    "RoleDefinition",
    "FormatInstruction",
    "Example",
    "PromptCapture",
    "PromptContent",
    "PromptEntry",
    # Core Interfaces
    "AbstractModelAdapter",
    "AbstractCostLedger",
    "Pricing",
    "FileCostLedger",
    "ChatModel",
    "ModelEvent",
    "ModelFinished",
    "ModelRequest",
    "PreparedRequest",
    "RenderedPrompt",
    "TextDelta",
    "ThinkingDelta",
    "ToolCallDelta",
    "ToolSpec",
    "UsageDelta",
    "ModelDescription",
    "ModelCapabilities",
    "ModelNeeds",
    "AbstractPlanner",
    "AbstractStreamFilter",
    "AbstractTool",
    "ToolSource",
    "ToolCallContext",
    "ToolRunContext",
    "ToolSourceContext",
    "VERIFIED_NO_AGENT_SIDE_EGRESS",
    "AbstractVectorStore",
    "AbstractRetriever",
    "CrossEncoderScorer",
    "checked_document_metadata",
    "checked_metadata_filter",
    "metadata_matches",
    "checked_embedding_batch",
    "checked_vector_length",
    "checked_batch",
    "checked_drop",
    "checked_fork",
    "checked_search",
    "checked_start",
    "search_text",
    "AbstractEmbedder",
    "AbstractCommunicator",
    "AbstractSessionStore",
    "Compactor",
    "ContextProvider",
    "AbstractLongTermMemory",
    # Agent Primitives & Orchestrators
    "AbstractAgent",
    "SimpleAgent",
    "WorkerAgentTool",
    "WorkerSubtaskInput",
    "build_worker_manager",
    "InMemoryCommunicator",
    "AgentFactory",
    "save_agent_config",
    "load_agent",
    "load_prompts_into_agent",
    "save_multi_agent_config",
    "load_multi_agent",
    "AgentConfigDocument",
    "MultiAgentConfigDocument",
    # Persistence
    "strict_json_data",
    "write_text_atomic",
    # Orchestration
    "AbstractJobStore",
    "WorkQueue",
    "JobRecord",
    "JobStatus",
    "FileJobStore",
    "JobRunner",
    # Planners
    "ReActPlanner",
    # Memory & RAG Components
    "WindowCompactor",
    "SummarizingCompactor",
    "FileContextProvider",
    "VectorLongTermMemory",
    "RecallContextProvider",
    "ChromaDBVectorStore",
    "InMemoryVectorStore",
    "FaissVectorStore",
    "SentenceTransformerEmbedder",
    "SimpleRetriever",
    "CrossEncoderRerankingRetriever",
    "fixed_size_chunks",
    "Chunker",
    "TextExtractor",
    # Model Adapters (MAL)
    "OpenAIAdapter",
    "AnthropicAdapter",
    "GeminiAdapter",
    "OllamaAdapter",
    "HuggingFaceAdapter",
    "LoadBalancerAdapter",
    "ModelManager",
    # Tool Components
    "ToolRegistry",
    "ToolExecutor",
    "ToolCallResult",
    # Bounded subprocess seam
    "JsonValue",
    "Bound",
    "IsolationLevel",
    "isolation_satisfies",
    "ComputeBounds",
    "BoundedDispatch",
    "ToolRoute",
    "ToolRouteKind",
    "DeniedGrant",
    "GrantKind",
    "PathGrants",
    "ExecConfinement",
    "ExecResult",
    "Isolation",
    "AbstractWorkspace",
    "LocalWorkspace",
    "ManagedWorkspace",
    "RaisedInChild",
    "BoundedResult",
    "bounded_entry_point",
    "require_reached_level",
    # Built-in Tools
    "SimpleCalculatorTool",
    "CalculatorResult",
    "AdvancedCalculusTool",
    "CalculusResult",
    # Standard Tools (read-only agentic search)
    "ReadFileTool",
    "FileContent",
    "ListDirTool",
    "DirListing",
    "GlobTool",
    "GlobMatches",
    "GrepTool",
    "GrepResult",
    # Standard Tools (mutating: write / edit / replace / shell)
    "WriteFileTool",
    "WriteResult",
    "EditFileTool",
    "EditResult",
    "ReplaceFileTool",
    "ReplaceResult",
    "ShellTool",
    "DEFAULT_SHELL_EXECUTABLES",
    "ShellResult",
    # Autograder Tools
    "RAGQueryTool",
    "RememberTool",
    "RecallTool",
    "GradeEssayFromRubricTool",
    "GradeCodeFromRubricTool",
    "GradeResult",
    "CodeExecutionTool",
    "CodeTestReport",
    "RunPythonTool",
    "PythonRunResult",
    # Security
    "SecurityManager",
    "default_input_screen",
    # MCP (Model Context Protocol) Components
    "MCPToolSource",
    "MCPServer",
    "MCPPromptArgument",
    "MCPPromptSpec",
    "MCPResourceSpec",
    # MCP Configuration Schemas
    "MCPServerConfig",
    # Settings schemas
    "AppSettings",
    # Document ingestion
    "DocumentProcessor",
    # Conformance suites
    "ConcurrencyGate",
    "ToolCase",
    "ConformanceFinding",
    "ConformanceReport",
    "CheckStatus",
    "ConformanceCase",
    "VectorStoreCase",
    "EmbedderCase",
    "RetrieverCase",
    "CrossEncoderScorerCase",
    "ActionVerifierCase",
    "ValidatorCase",
    "InputScreenCase",
    "PerceptionCase",
    "PreModelHookCase",
    "PostToolHookCase",
    "CheckerCase",
    "ChunkerCase",
    "TextExtractorCase",
    "AgentBuilderCase",
    "AgentCase",
    "AuthorizerCase",
    "InputChannelCase",
    "DurableExecutorCase",
    "SourceLookupCase",
    "GroundedContextBuilderCase",
    "CommunicatorCase",
    "CompactorCase",
    "ContextProviderCase",
    "LongTermMemoryCase",
    "StreamFilterCase",
    "PlannerCase",
    "CostLedgerCase",
    "SessionStoreCase",
    "JobStoreCase",
    "WorkspaceCase",
    "PricingCase",
    "ModelAdapterCase",
    "ModelScenario",
    "check_conformance",
    "probe_live_adapter",
    # Evaluation
    "TaskSpec",
    "CheckContext",
    "CheckResult",
    "AgentBuilder",
    "Checker",
    "arun_cell",
    "CellResult",
    "TaskResult",
    "write_report",
]


# Static-analysis-only imports, kept in sync with _LAZY_LOAD_MAP.
if TYPE_CHECKING:
    # Hand-grouped by section so the comments stay with their imports.
    # isort: off
    # Core Data Types
    from fairlib.core.types import Document, FinalGrade, GradingCriterion
    from fairlib.utils.response_pool import ResponsePool
    from fairlib.core.session_registry import SessionRegistry
    from fairlib.core.types import SessionStatus
    from fairlib.core.generation_options import generation_options_scope
    from fairlib.core.session_log import SessionLog, TranscriptView, ViewGroup
    from fairlib.core.session_records import (
        Answered,
        CallResume,
        Commit,
        Compaction,
        InputRequest,
        InputResponse,
        LogRecord,
        NeedsInput,
        Pending,
        Range,
        Reset,
        ResumeInput,
        Rewound,
        Status,
        Unavailable,
        record_from_dict,
    )
    from fairlib.core.trace import (
        AgentRunTrace,
        TraceEventRecord,
        TraceRecorder,
        TraceStepRecord,
    )

    # Prompt Engineering
    from fairlib.core.prompts import (
        PromptBuilder,
        PromptItem,
        RoleDefinition,
        FormatInstruction,
        Example,
    )
    from fairlib.core.prompts.models import PromptCapture, PromptContent, PromptEntry

    # Core Interfaces
    from fairlib.core.chat_model import ChatModel
    from fairlib.core.interfaces.model_adapter import AbstractModelAdapter
    from fairlib.core.interfaces.cost_ledger import AbstractCostLedger
    from fairlib.core.interfaces.pricing import Pricing
    from fairlib.core.file_cost_ledger import FileCostLedger
    from fairlib.core.model_events import (
        ModelEvent,
        ModelFinished,
        ModelRequest,
        PreparedRequest,
        RenderedPrompt,
        TextDelta,
        ThinkingDelta,
        ToolCallDelta,
        ToolSpec,
        UsageDelta,
    )
    from fairlib.core.types import ModelCapabilities, ModelDescription, ModelNeeds
    from fairlib.core.interfaces.planner import AbstractPlanner
    from fairlib.core.interfaces.streaming import AbstractStreamFilter
    from fairlib.core.interfaces.tool_source import ToolSource
    from fairlib.core.interfaces.tools import AbstractTool
    from fairlib.core.tool_declarations import VERIFIED_NO_AGENT_SIDE_EGRESS
    from fairlib.core.types import (
        ToolCallContext,
        ToolRunContext,
        ToolSourceContext,
        StringInput,
        TextResult,
        MediaResult,
        ToolOutput,
        WorkerSummaryResult,
        FailedCall,
    )
    from fairlib.core.capability_bag import CapabilityBag
    from fairlib.core.interfaces.workspace import AbstractWorkspace
    from fairlib.core.managed_workspace import ManagedWorkspace
    from fairlib.modules.security.local_workspace import LocalWorkspace
    from fairlib.core.sandbox import (
        Bound,
        BoundedDispatch,
        BoundedResult,
        ComputeBounds,
        DeniedGrant,
        ExecConfinement,
        ExecResult,
        Isolation,
        IsolationLevel,
        JsonValue,
        PathGrants,
        RaisedInChild,
        ToolRoute,
        ToolRouteKind,
        bounded_entry_point,
        isolation_satisfies,
    )
    from fairlib.core.budget import (
        BudgetScope,
        CostBudget,
        CostRates,
        cost_budget_scope,
        current_cost_budget,
    )
    from fairlib.core.errors import (
        CapabilityAttenuationError,
        CapabilityDeniedError,
        GrantKind,
        BudgetExceededError,
        DayLedgerBusyError,
        LeaseLostError,
        PositionConflict,
        JobConflict,
        DuplicateJobError,
        WorkQueueBusyError,
    )
    from fairlib.core.interfaces.memory import (
        AbstractVectorStore,
        AbstractRetriever,
        CrossEncoderScorer,
    )
    from fairlib.core.metadata_filter import (
        checked_document_metadata,
        checked_metadata_filter,
        metadata_matches,
    )
    from fairlib.core.vector_checks import (
        checked_embedding_batch,
        checked_vector_length,
    )
    from fairlib.core.session_store_checks import (
        checked_batch,
        checked_drop,
        checked_fork,
        checked_search,
        checked_start,
        search_text,
    )
    from fairlib.core.interfaces.embedder import AbstractEmbedder
    from fairlib.core.bounded_dispatch import require_reached_level
    from fairlib.core.interfaces.communicator import AbstractCommunicator
    from fairlib.core.interfaces.session_store import AbstractSessionStore
    from fairlib.core.interfaces.compactor import Compactor
    from fairlib.core.interfaces.context_provider import ContextProvider
    from fairlib.core.interfaces.long_term_memory import AbstractLongTermMemory
    from fairlib.core.interfaces.input_channel import InputChannel
    from fairlib.core.interfaces.durable_executor import AbstractDurableExecutor
    from fairlib.core.file_session_store import FileSessionStore
    from fairlib.core.sqlite_session_store import SqliteSessionStore
    from fairlib.core.interfaces.action_verifier import ActionVerifier
    from fairlib.core.interfaces.authorizer import Authorizer
    from fairlib.core.authorization import (
        Allow,
        Ask,
        AuthorizationRequest,
        Decision,
        Deny,
    )
    from fairlib.core.types import Taint
    from fairlib.core.interfaces.validator import Validator
    from fairlib.core.interfaces.input_screen import InputScreen
    from fairlib.core.interfaces.perception import Perception
    from fairlib.core.types import VerificationContext, VerificationResult
    from fairlib.core.interfaces.grounding import (
        GroundedContextBuilder,
        SourceLookup,
    )
    from fairlib.core.grounding import (
        CitationCheck,
        CitationCheckStatus,
        CitationKind,
        CitationReport,
        ExtractedCitation,
        GroundedContext,
        GroundedSource,
        SourceLookupResult,
        SourceLookupStatus,
        escape_grounding_delimiters,
        extract_citations,
    )
    from fairlib.core.interfaces.lifecycle_hooks import PostToolHook, PreModelHook
    from fairlib.core.lifecycle_hooks import (
        HookVeto,
        LifecycleHooks,
        ObservationRewrite,
        PostToolHookContext,
        PreModelHookContext,
    )
    from fairlib.core.types import ResponsePoolState

    # Agent Primitives & Orchestrators
    from fairlib.core.interfaces.agent import AbstractAgent
    from fairlib.modules.agent.simple_agent import SimpleAgent
    from fairlib.modules.agent.worker_tool import (
        WorkerAgentTool,
        WorkerSubtaskInput,
    )
    from fairlib.modules.agent.worker_manager import build_worker_manager
    from fairlib.modules.communication.in_memory_communicator import (
        InMemoryCommunicator,
    )
    from fairlib.modules.agent.factory import (
        AgentFactory,
        load_agent,
        load_multi_agent,
        load_prompts_into_agent,
        save_agent_config,
        save_multi_agent_config,
    )
    from fairlib.core.agent_config import (
        AgentConfigDocument,
        MultiAgentConfigDocument,
    )

    # Persistence
    from fairlib.core.persistence import strict_json_data, write_text_atomic

    # Orchestration
    from fairlib.core.interfaces.orchestration import AbstractJobStore
    from fairlib.core.types import JobRecord, JobStatus
    from fairlib.core.work_queue import WorkQueue
    from fairlib.modules.orchestration import FileJobStore, JobRunner

    # Planners
    from fairlib.modules.planning.react_planner import ReActPlanner, ReplyFormat

    # Memory & RAG Components
    from fairlib.modules.memory.compactors import SummarizingCompactor, WindowCompactor
    from fairlib.modules.memory.file_context import FileContextProvider
    from fairlib.modules.memory.long_term import (
        RecallContextProvider,
        VectorLongTermMemory,
    )
    from fairlib.modules.memory.embedder import SentenceTransformerEmbedder
    from fairlib.modules.memory.retriever import SimpleRetriever
    from fairlib.modules.memory.retriever_rerank import CrossEncoderRerankingRetriever
    from fairlib.modules.memory.grounding import numbered_sources
    from fairlib.modules.memory.citation_verifier import CitationVerifier
    from fairlib.utils.chunking import fixed_size_chunks
    from fairlib.core.interfaces.chunking import Chunker
    from fairlib.core.interfaces.extraction import TextExtractor
    from fairlib.modules.memory.vector_chroma import ChromaDBVectorStore
    from fairlib.modules.memory.vector_faiss import FaissVectorStore
    from fairlib.modules.memory.vector_inmemory import InMemoryVectorStore

    # Model Adapters (MAL)
    from fairlib.modules.mal.anthropic_adapter import AnthropicAdapter
    from fairlib.modules.mal.gemini_adapter import GeminiAdapter
    from fairlib.modules.mal.huggingface_adapter import HuggingFaceAdapter
    from fairlib.modules.mal.local_llama_adapter import OllamaAdapter
    from fairlib.modules.mal.openai_adapter import OpenAIAdapter
    from fairlib.modules.mal.load_balancer_adapter import LoadBalancerAdapter
    from fairlib.modules.mal.model_manager import ModelManager

    # Tool Components
    from fairlib.core.types import ToolCallResult
    from fairlib.core.tool_executor import ToolExecutor
    from fairlib.core.tool_registry import ToolRegistry

    # Built-in & Custom Tools
    from fairlib.modules.action.tools.builtin_tools.simple_calculator import (
        CalculatorResult,
        SimpleCalculatorTool,
    )
    from fairlib.modules.action.tools.advanced_calculus_tool import (
        AdvancedCalculusTool,
        CalculusResult,
    )
    from fairlib.modules.action.tools.code_execution_tool import (
        CodeExecutionTool,
        CodeTestReport,
    )
    from fairlib.modules.action.tools.run_python_tool import (
        PythonRunResult,
        RunPythonTool,
    )
    from fairlib.modules.action.tools.grading_tool import (
        GradeCodeFromRubricTool,
        GradeEssayFromRubricTool,
        GradeResult,
    )
    from fairlib.modules.action.tools.rag_tool import RAGQueryTool
    from fairlib.modules.action.tools.memory_tools import RecallTool, RememberTool

    # Standard Tools (read-only agentic search)
    from fairlib.modules.action.tools.builtin_tools.read_file import (
        FileContent,
        ReadFileTool,
    )
    from fairlib.modules.action.tools.builtin_tools.list_dir import (
        DirListing,
        ListDirTool,
    )
    from fairlib.modules.action.tools.builtin_tools.glob_tool import (
        GlobMatches,
        GlobTool,
    )
    from fairlib.modules.action.tools.builtin_tools.grep_tool import (
        GrepResult,
        GrepTool,
    )

    # Standard Tools (mutating: write / edit / replace / shell)
    from fairlib.modules.action.tools.builtin_tools.write_file import (
        WriteFileTool,
        WriteResult,
    )
    from fairlib.modules.action.tools.builtin_tools.edit_file import (
        EditFileTool,
        EditResult,
    )
    from fairlib.modules.action.tools.builtin_tools.replace_file import (
        ReplaceFileTool,
        ReplaceResult,
    )
    from fairlib.modules.action.tools.builtin_tools.shell_tool import (
        DEFAULT_SHELL_EXECUTABLES,
        ShellResult,
        ShellTool,
    )

    # Security
    from fairlib.core.security_manager import SecurityManager, default_input_screen

    # MCP (Model Context Protocol) Components
    from fairlib.modules.mcp.client.mcp_tool_source import MCPToolSource
    from fairlib.modules.mcp.server.mcp_server import MCPServer
    from fairlib.core.mcp_specs import (
        MCPPromptArgument,
        MCPPromptSpec,
        MCPResourceSpec,
    )

    # MCP Configuration Schemas
    from fairlib.core.config_schemas import MCPServerConfig

    # Settings schemas
    from fairlib.core.config_schemas import AppSettings

    # Document ingestion
    from fairlib.utils.document_processor import DocumentProcessor

    # Conformance suites
    from fairlib.conformance import (
        ConcurrencyGate,
        ToolCase,
        ConformanceFinding,
        ConformanceReport,
        CheckStatus,
        ConformanceCase,
        VectorStoreCase,
        EmbedderCase,
        RetrieverCase,
        CrossEncoderScorerCase,
        ActionVerifierCase,
        ValidatorCase,
        InputScreenCase,
        PerceptionCase,
        PreModelHookCase,
        PostToolHookCase,
        CheckerCase,
        ChunkerCase,
        TextExtractorCase,
        AgentBuilderCase,
        AgentCase,
        AuthorizerCase,
        InputChannelCase,
        DurableExecutorCase,
        SourceLookupCase,
        GroundedContextBuilderCase,
        CommunicatorCase,
        CompactorCase,
        ContextProviderCase,
        LongTermMemoryCase,
        StreamFilterCase,
        PlannerCase,
        CostLedgerCase,
        SessionStoreCase,
        JobStoreCase,
        WorkspaceCase,
        PricingCase,
        ModelAdapterCase,
        ModelScenario,
        check_conformance,
        probe_live_adapter,
    )

    # Evaluation
    from fairlib.core.interfaces.evaluation import AgentBuilder, Checker
    from fairlib.core.types import CheckContext, CheckResult, TaskSpec
    from fairlib.evaluation.runner import arun_cell, CellResult, TaskResult
    from fairlib.evaluation.report import write_report

    # isort: on

# --- Runtime Lazy Loading Mechanism ---


def __getattr__(name: str):
    """Load a component from _LAZY_LOAD_MAP on first access and cache it in globals (PEP 562)."""
    if name in _LAZY_LOAD_MAP:
        module_path = _LAZY_LOAD_MAP[name]
        try:
            module = importlib.import_module(module_path)
            attribute = getattr(module, name)
            globals()[name] = attribute
            return attribute
        except MissingExtraError:
            # A missing optional extra reaches the caller as raised: typed,
            # naming the extra to install.
            raise
        except ImportError as e:
            raise ImportError(
                f"Could not import {name} from {module_path}. Please check the path in fairlib/__init__.py."
            ) from e
        except AttributeError:
            raise AttributeError(
                f"Could not find {name} in module {module_path}. Please check the class/function name."
            )

    raise AttributeError(f"module '{__name__!r}' has no attribute '{name!r}'")


def __dir__():
    """Return __all__ so lazily loaded names show up in dir() and autocompletion."""
    return __all__
