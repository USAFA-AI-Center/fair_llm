# <NOT_REVIEWED>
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
    Message,
    Usage,
    DoneReason,
    Thought,
    Action,
    Observation,
    FinalAnswer,
    ToolCallBatch,
    OBSERVATION_MARKER_KEY,
    CORRECTION_MARKER_KEY,
    RE_GROUND_MARKER_KEY,
    SUMMARY_MARKER_KEY,
    FRAMEWORK_MARKER_KEYS,
    coalesce_user_turns,
    has_marker,
    observation_text,
    tool_turn_violation,
)
from fairlib.core.generation_options import (
    current_generation_options,
    generation_options_scope,
)
from fairlib.core.interfaces.tools import SideEffect
from fairlib.core.errors import (
    FairlibError,
    PlannerParseError,
    NoJsonValueError,
    AdapterError,
    DegradedResponse,
    MCPError,
    ToolInvocationError,
    ToolInputValidationError,
    NetworkEgressDeniedError,
    EgressPolicyDeniedError,
    ResourceBoundExceededError,
    ResourceExhaustedError,
    SandboxUnavailableError,
    SandboxWorkerError,
    CapabilityDeniedError,
    CapabilityAttenuationError,
    PromptConfigurationUnsupportedError,
    MaxStepsExceeded,
    LoopGuardStoppedError,
    InvalidAgentInputError,
    ValidatorRejectedError,
    ValidatorError,
    ActionVerificationError,
    LifecycleHookError,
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
    DuplicateJobError,
    WorkQueueBusyError,
)
from fairlib.core.optional_deps import MissingExtraError
from fairlib.core.events import (
    ActionVerificationEvent,
    AgentStepEvent,
    CitationVerificationEvent,
    DegradedResponseEvent,
    FairlibEvent,
    GuardType,
    GroundingAppliedEvent,
    LifecycleHookAction,
    LifecycleHookEvent,
    LifecycleHookPoint,
    LoopGuardTrippedEvent,
    MemorySummarizedEvent,
    ModelInvocationEvent,
    ModelInvocationOutcome,
    ModelRequestEvent,
    ChatTemplateFallbackEvent,
    ChatTemplateFallbackReason,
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
    SummarizationReason,
    ToolBatchScheduledEvent,
    NetworkEgressDeniedEvent,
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
    ToolCallPostEvent,
    ToolCallPreEvent,
    ToolCallRetryEvent,
    TruncatedFinalAnswerEvent,
    UnverifiedCompletionEvent,
    BreakerStateChangeEvent,
    Validator,
    Verdict,
)
from fairlib.core.budget import BudgetScope, CostBudget, CostRates
from fairlib.core.event_bus import AgentEventBus
from fairlib.core.interfaces.event_bus import AbstractEventBus, SubscriptionHandle
from fairlib.core.interfaces.planner import ReplyFormat
# isort: on

# Component name -> module path, used by __getattr__ below.
_LAZY_LOAD_MAP = {
    # Action verification
    "ActionVerifier": "fairlib.core.interfaces.action_verifier",
    "VerificationContext": "fairlib.core.interfaces.action_verifier",
    "VerificationResult": "fairlib.core.interfaces.action_verifier",
    # Two-sided RAG grounding
    "AbstractGroundedContextBuilder": "fairlib.core.interfaces.grounding",
    "AbstractCitationVerifier": "fairlib.core.interfaces.grounding",
    "AbstractSourceLookup": "fairlib.core.interfaces.grounding",
    "CitationCheck": "fairlib.core.grounding",
    "CitationCheckStatus": "fairlib.core.grounding",
    "CitationKind": "fairlib.core.grounding",
    "CitationReport": "fairlib.core.grounding",
    "ExtractedCitation": "fairlib.core.grounding",
    "GroundedContext": "fairlib.core.grounding",
    "GroundedSource": "fairlib.core.grounding",
    "SourceLookupResult": "fairlib.core.grounding",
    "SourceLookupStatus": "fairlib.core.grounding",
    "extract_citations": "fairlib.core.grounding",
    "GroundedContextBuilder": "fairlib.modules.memory.grounding",
    "CitationVerifier": "fairlib.modules.memory.citation_verifier",
    # Lifecycle hooks
    "AbstractLifecycleHooks": "fairlib.core.interfaces.lifecycle_hooks",
    "CallableLifecycleHooks": "fairlib.core.interfaces.lifecycle_hooks",
    "HookResult": "fairlib.core.interfaces.lifecycle_hooks",
    "PreModelHookContext": "fairlib.core.interfaces.lifecycle_hooks",
    "PreToolHookContext": "fairlib.core.interfaces.lifecycle_hooks",
    "PostToolHookContext": "fairlib.core.interfaces.lifecycle_hooks",
    # Core Data Types (less common or more specialized)
    "FinalGrade": "fairlib.core.types",
    "GradingCriterion": "fairlib.core.types",
    "AgentCheckpoint": "fairlib.core.checkpoint",
    "AgentRunTrace": "fairlib.core.trace",
    "JsonSessionStore": "fairlib.core.session",
    "ResponsePool": "fairlib.utils.response_pool",
    "ResponsePoolState": "fairlib.core.interfaces.response_pool",
    "SessionRecord": "fairlib.core.session",
    "SessionRegistry": "fairlib.core.session",
    "SessionStatus": "fairlib.core.interfaces.session",
    "TraceEventRecord": "fairlib.core.trace",
    "TraceRecorder": "fairlib.core.trace",
    "TraceStepRecord": "fairlib.core.trace",
    # Prompt Engineering Infrastructure
    "PromptBuilder": "fairlib.core.prompts",
    "PromptItem": "fairlib.core.prompts",
    "RoleDefinition": "fairlib.core.prompts",
    "WorkerInstruction": "fairlib.core.prompts",
    "FormatInstruction": "fairlib.core.prompts",
    "Example": "fairlib.core.prompts",
    "PromptCapture": "fairlib.core.prompts.models",
    "PromptContent": "fairlib.core.prompts.models",
    "History": "fairlib.core.history",
    "AgentCapability": "fairlib.core.capabilities",
    # Core Interfaces (for type hinting and custom implementations)
    "AbstractChatModel": "fairlib.core.interfaces.llm",
    "ModelDescription": "fairlib.core.interfaces.llm",
    "ModelCapabilities": "fairlib.core.interfaces.llm",
    "AbstractModelManager": "fairlib.core.interfaces.model_manager",
    "AbstractPlanner": "fairlib.core.interfaces.planner",
    "AbstractStreamFilter": "fairlib.core.interfaces.streaming",
    "AbstractTool": "fairlib.core.interfaces.tools",
    "AbstractToolRegistry": "fairlib.core.interfaces.tools",
    "ToolRunContext": "fairlib.core.interfaces.tools",
    "AbstractMemory": "fairlib.core.interfaces.memory",
    "AbstractArtifactReGrounder": "fairlib.core.interfaces.memory",
    "AbstractVectorStore": "fairlib.core.interfaces.memory",
    "AbstractRetriever": "fairlib.core.interfaces.memory",
    "CrossEncoderScorer": "fairlib.core.interfaces.memory",
    "AbstractEmbedder": "fairlib.core.interfaces.embedder",
    "AbstractPerception": "fairlib.core.interfaces.perception",
    "AbstractSecurityManager": "fairlib.core.interfaces.security",
    "AbstractCommunicator": "fairlib.core.interfaces.communicator",
    "AbstractCheckpoint": "fairlib.core.interfaces.checkpoint",
    "AbstractSessionRecord": "fairlib.core.interfaces.session",
    "AbstractSessionRegistry": "fairlib.core.interfaces.session",
    "AbstractSessionStore": "fairlib.core.interfaces.session",
    "AbstractAgentRunTrace": "fairlib.core.interfaces.trace",
    "AbstractTraceEventRecord": "fairlib.core.interfaces.trace",
    "AbstractTraceRecorder": "fairlib.core.interfaces.trace",
    "AbstractTraceStepRecord": "fairlib.core.interfaces.trace",
    "AbstractResponsePool": "fairlib.core.interfaces.response_pool",
    # Agent Primitives & Orchestrators
    "BaseAgent": "fairlib.core.base_agent",
    "SimpleAgent": "fairlib.modules.agent.simple_agent",
    "WorkerAgentTool": "fairlib.modules.agent.worker_tool",
    "WorkerSubtaskInput": "fairlib.modules.agent.worker_tool",
    "WORKER_SUMMARY_MARKER_KEY": "fairlib.modules.agent.worker_tool",
    "build_worker_manager": "fairlib.modules.agent.worker_manager",
    "InMemoryCommunicator": "fairlib.modules.communication.in_memory_communicator",
    "AgentFactory": "fairlib.modules.agent.factory",
    "save_agent_config": "fairlib.modules.agent.factory",
    "load_agent": "fairlib.modules.agent.factory",
    "load_prompts_into_agent": "fairlib.modules.agent.factory",
    "save_multi_agent_config": "fairlib.modules.agent.factory",
    "load_multi_agent": "fairlib.modules.agent.factory",
    "extract_config": "fairlib.modules.agent.factory",
    "extract_multi_agent_config": "fairlib.modules.agent.factory",
    "deterministic_view": "fairlib.core.agent_config",
    "AgentConfigDocument": "fairlib.core.agent_config",
    "MultiAgentConfigDocument": "fairlib.core.agent_config",
    # Persistence
    "strict_json_data": "fairlib.core.persistence",
    "write_text_atomic": "fairlib.core.persistence",
    # Orchestration
    "AbstractWorkQueue": "fairlib.core.interfaces.orchestration",
    "JobRecord": "fairlib.core.interfaces.orchestration",
    "JobStatus": "fairlib.core.interfaces.orchestration",
    "FileWorkQueue": "fairlib.modules.orchestration",
    "CheckpointWorkRunner": "fairlib.modules.orchestration",
    # Planners
    "ReActPlanner": "fairlib.modules.planning.react_planner",
    "KVFinalAnswerStreamFilter": "fairlib.modules.planning.streaming",
    "JsonFinalAnswerStreamFilter": "fairlib.modules.planning.streaming",
    "final_answer_stream_filter": "fairlib.modules.planning.streaming",
    # Memory & RAG Components
    "WorkingMemory": "fairlib.modules.memory.base",
    "LongTermMemory": "fairlib.modules.memory.base",
    "SummarizingMemory": "fairlib.modules.memory.summarization",
    "PathArtifactReGrounder": "fairlib.modules.memory.artifact_re_grounding",
    "ChromaDBVectorStore": "fairlib.modules.memory.vector_chroma",
    "InMemoryVectorStore": "fairlib.modules.memory.vector_inmemory",
    "FaissVectorStore": "fairlib.modules.memory.vector_faiss",
    "SentenceTransformerEmbedder": "fairlib.modules.memory.embedder",
    "DummyEmbedder": "fairlib.modules.memory.embedder",
    "SimpleRetriever": "fairlib.modules.memory.retriever",
    "HybridRetrievalResult": "fairlib.modules.memory.retriever",
    "CrossEncoderRerankingRetriever": "fairlib.modules.memory.retriever_rerank",
    "FixedSizeChunker": "fairlib.utils.chunking",
    "SemanticChunker": "fairlib.utils.chunking",
    "SentenceChunker": "fairlib.utils.chunking",
    # Model Adapters (MAL)
    "OpenAIAdapter": "fairlib.modules.mal.openai_adapter",
    "AnthropicAdapter": "fairlib.modules.mal.anthropic_adapter",
    "GeminiAdapter": "fairlib.modules.mal.gemini_adapter",
    "OllamaAdapter": "fairlib.modules.mal.local_llama_adapter",
    "HuggingFaceAdapter": "fairlib.modules.mal.huggingface_adapter",
    "LoadBalancerAdapter": "fairlib.modules.mal.load_balancer_adapter",
    "ModelManager": "fairlib.modules.mal.model_manager",
    "BreakerState": "fairlib.modules.mal.circuit_breaker",
    "CircuitBreakerRegistry": "fairlib.modules.mal.circuit_breaker",
    # Tool Components
    "ToolRegistry": "fairlib.modules.action.tools.registry",
    "ToolExecutor": "fairlib.modules.action.executor",
    "ToolCallResult": "fairlib.core.interfaces.executor",
    "ToolOutput": "fairlib.core.interfaces.tools",
    "TextResult": "fairlib.core.interfaces.tools",
    "WorkerSummaryResult": "fairlib.core.interfaces.tools",
    "StringInput": "fairlib.core.interfaces.tools",
    "CapabilityBag": "fairlib.core.capability_bag",
    "attenuate": "fairlib.core.capability_bag",
    # Bounded subprocess seam
    "JsonValue": "fairlib.core.sandbox",
    "Bound": "fairlib.core.sandbox",
    "IsolationLevel": "fairlib.core.sandbox",
    "isolation_satisfies": "fairlib.core.sandbox",
    "ComputeBounds": "fairlib.core.sandbox",
    "BoundedDispatch": "fairlib.core.sandbox",
    "DeniedGrant": "fairlib.core.sandbox",
    "PathGrants": "fairlib.core.sandbox",
    "RaisedInChild": "fairlib.core.sandbox",
    "BoundedResult": "fairlib.core.sandbox",
    "bounded_entry_point": "fairlib.core.sandbox",
    "require_reached_level": "fairlib.core.interfaces.security",
    # Built-in Tools
    "SafeCalculatorTool": "fairlib.modules.action.tools.builtin_tools.safe_calculator",
    "CalculatorResult": "fairlib.modules.action.tools.builtin_tools.safe_calculator",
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
    "ShellResult": "fairlib.modules.action.tools.builtin_tools.shell_tool",
    # Autograder Tools
    "RAGQueryTool": "fairlib.modules.action.tools.rag_tool",
    "GradeEssayFromRubricTool": "fairlib.modules.action.tools.grading_tool",
    "GradeCodeFromRubricTool": "fairlib.modules.action.tools.grading_tool",
    "GradeResult": "fairlib.modules.action.tools.grading_tool",
    "CodeExecutionTool": "fairlib.modules.action.tools.code_execution_tool",
    "CodeTestReport": "fairlib.modules.action.tools.code_execution_tool",
    "RunPythonTool": "fairlib.modules.action.tools.run_python_tool",
    "PythonRunResult": "fairlib.modules.action.tools.run_python_tool",
    # Perception & Security
    "TextParser": "fairlib.modules.perception.text_parser",
    "EchoPreprocessor": "fairlib.modules.perception.echo_preprocessor",
    "BasicSecurityManager": "fairlib.modules.security.basic_security_manager",
    # MCP (Model Context Protocol) Components
    "MCPClient": "fairlib.modules.mcp.client.mcp_client",
    "MCPToolAdapter": "fairlib.modules.mcp.client.mcp_tool_adapter",
    "MCPToolRegistry": "fairlib.modules.mcp.client.mcp_tool_registry",
    "MCPServer": "fairlib.modules.mcp.server.mcp_server",
    "CompositeToolRegistry": "fairlib.modules.action.tools.composite_registry",
    # MCP Configuration Schemas
    "MCPServerConfig": "fairlib.core.config_schemas",
    # Document ingestion
    "DocumentProcessor": "fairlib.utils.document_processor",
    # Conformance suites
    "ChatModelConformanceCase": "fairlib.conformance",
    "ConcurrencyGate": "fairlib.conformance",
    "CHAT_MODEL_CHECKS": "fairlib.conformance",
    "check_chat_model_conformance": "fairlib.conformance",
    "acheck_chat_model_conformance": "fairlib.conformance",
    "ToolConformanceCase": "fairlib.conformance",
    "ConformanceFinding": "fairlib.conformance",
    "ConformanceReport": "fairlib.conformance",
    "CheckStatus": "fairlib.conformance",
    "TOOL_CHECKS": "fairlib.conformance",
    "CallDeadlineError": "fairlib.conformance",
    "ResetHookError": "fairlib.conformance",
    "check_tool_conformance": "fairlib.conformance",
    "acheck_tool_conformance": "fairlib.conformance",
    "VectorStoreConformanceCase": "fairlib.conformance",
    "VECTOR_STORE_CHECKS": "fairlib.conformance",
    "check_vector_store_conformance": "fairlib.conformance",
    "SecurityManagerConformanceCase": "fairlib.conformance",
    "SECURITY_MANAGER_CHECKS": "fairlib.conformance",
    "check_security_manager_conformance": "fairlib.conformance",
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
    "Usage",
    "DoneReason",
    "Thought",
    "Action",
    "Observation",
    "FinalAnswer",
    "ToolCallBatch",
    "OBSERVATION_MARKER_KEY",
    "CORRECTION_MARKER_KEY",
    "RE_GROUND_MARKER_KEY",
    "SUMMARY_MARKER_KEY",
    "WORKER_SUMMARY_MARKER_KEY",
    "FRAMEWORK_MARKER_KEYS",
    "coalesce_user_turns",
    "has_marker",
    "observation_text",
    "tool_turn_violation",
    "current_generation_options",
    "generation_options_scope",
    "SideEffect",
    "ToolOutput",
    "TextResult",
    "WorkerSummaryResult",
    "StringInput",
    "CapabilityBag",
    "BudgetScope",
    "CostBudget",
    "CostRates",
    "attenuate",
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
    "DuplicateJobError",
    "WorkQueueBusyError",
    "CapabilityAttenuationError",
    "PromptConfigurationUnsupportedError",
    "MaxStepsExceeded",
    "LoopGuardStoppedError",
    "InvalidAgentInputError",
    "ValidatorRejectedError",
    "ValidatorError",
    "ActionVerificationError",
    "LifecycleHookError",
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
    "AgentStepEvent",
    "CitationVerificationEvent",
    "FairlibEvent",
    "GuardType",
    "GroundingAppliedEvent",
    "LifecycleHookAction",
    "LifecycleHookEvent",
    "LifecycleHookPoint",
    "LoopGuardTrippedEvent",
    "MemorySummarizedEvent",
    "DegradedResponseEvent",
    "ModelInvocationEvent",
    "ModelInvocationOutcome",
    "ModelRequestEvent",
    "ChatTemplateFallbackEvent",
    "ChatTemplateFallbackReason",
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
    "SummarizationReason",
    "ToolBatchScheduledEvent",
    "ToolCallPostEvent",
    "NetworkEgressDeniedEvent",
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
    "ToolCallPreEvent",
    "ToolCallRetryEvent",
    "TruncatedFinalAnswerEvent",
    "UnverifiedCompletionEvent",
    "BreakerStateChangeEvent",
    "Validator",
    "Verdict",
    "ActionVerifier",
    "VerificationContext",
    "VerificationResult",
    "AbstractGroundedContextBuilder",
    "AbstractCitationVerifier",
    "AbstractSourceLookup",
    "CitationCheck",
    "CitationCheckStatus",
    "CitationKind",
    "CitationReport",
    "ExtractedCitation",
    "GroundedContext",
    "GroundedSource",
    "SourceLookupResult",
    "SourceLookupStatus",
    "extract_citations",
    "GroundedContextBuilder",
    "CitationVerifier",
    "AbstractLifecycleHooks",
    "CallableLifecycleHooks",
    "HookResult",
    "PreModelHookContext",
    "PreToolHookContext",
    "PostToolHookContext",
    "AbstractEventBus",
    "AgentEventBus",
    "SubscriptionHandle",
    # Core Data Types
    "FinalGrade",
    "GradingCriterion",
    "AgentCheckpoint",
    "AgentRunTrace",
    "JsonSessionStore",
    "ResponsePool",
    "ResponsePoolState",
    "SessionRecord",
    "SessionRegistry",
    "SessionStatus",
    "TraceEventRecord",
    "TraceRecorder",
    "TraceStepRecord",
    # Prompt Engineering Infrastructure
    "PromptBuilder",
    "PromptItem",
    "RoleDefinition",
    "WorkerInstruction",
    "FormatInstruction",
    "Example",
    "PromptCapture",
    "PromptContent",
    "History",
    "AgentCapability",
    # Core Interfaces
    "AbstractChatModel",
    "ModelDescription",
    "ModelCapabilities",
    "AbstractModelManager",
    "AbstractPlanner",
    "AbstractStreamFilter",
    "AbstractTool",
    "AbstractToolRegistry",
    "ToolRunContext",
    "AbstractMemory",
    "AbstractArtifactReGrounder",
    "AbstractVectorStore",
    "AbstractRetriever",
    "CrossEncoderScorer",
    "AbstractEmbedder",
    "AbstractPerception",
    "AbstractSecurityManager",
    "AbstractCommunicator",
    "AbstractCheckpoint",
    "AbstractSessionRecord",
    "AbstractSessionRegistry",
    "AbstractSessionStore",
    "AbstractAgentRunTrace",
    "AbstractTraceEventRecord",
    "AbstractTraceRecorder",
    "AbstractTraceStepRecord",
    "AbstractResponsePool",
    # Agent Primitives & Orchestrators
    "BaseAgent",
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
    "extract_config",
    "extract_multi_agent_config",
    "deterministic_view",
    "AgentConfigDocument",
    "MultiAgentConfigDocument",
    # Persistence
    "strict_json_data",
    "write_text_atomic",
    # Orchestration
    "AbstractWorkQueue",
    "JobRecord",
    "JobStatus",
    "FileWorkQueue",
    "CheckpointWorkRunner",
    # Planners
    "ReActPlanner",
    "KVFinalAnswerStreamFilter",
    "JsonFinalAnswerStreamFilter",
    "final_answer_stream_filter",
    # Memory & RAG Components
    "WorkingMemory",
    "LongTermMemory",
    "SummarizingMemory",
    "PathArtifactReGrounder",
    "ChromaDBVectorStore",
    "InMemoryVectorStore",
    "FaissVectorStore",
    "SentenceTransformerEmbedder",
    "DummyEmbedder",
    "SimpleRetriever",
    "HybridRetrievalResult",
    "CrossEncoderRerankingRetriever",
    "FixedSizeChunker",
    "SemanticChunker",
    "SentenceChunker",
    # Model Adapters (MAL)
    "OpenAIAdapter",
    "AnthropicAdapter",
    "GeminiAdapter",
    "OllamaAdapter",
    "HuggingFaceAdapter",
    "LoadBalancerAdapter",
    "ModelManager",
    "BreakerState",
    "CircuitBreakerRegistry",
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
    "DeniedGrant",
    "PathGrants",
    "RaisedInChild",
    "BoundedResult",
    "bounded_entry_point",
    "require_reached_level",
    # Built-in Tools
    "SafeCalculatorTool",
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
    "ShellResult",
    # Autograder Tools
    "RAGQueryTool",
    "GradeEssayFromRubricTool",
    "GradeCodeFromRubricTool",
    "GradeResult",
    "CodeExecutionTool",
    "CodeTestReport",
    "RunPythonTool",
    "PythonRunResult",
    # Perception & Security
    "TextParser",
    "EchoPreprocessor",
    "BasicSecurityManager",
    # MCP (Model Context Protocol) Components
    "MCPClient",
    "MCPToolAdapter",
    "MCPToolRegistry",
    "MCPServer",
    "CompositeToolRegistry",
    # MCP Configuration Schemas
    "MCPServerConfig",
    # Document ingestion
    "DocumentProcessor",
    # Conformance suites
    "ChatModelConformanceCase",
    "ConcurrencyGate",
    "CHAT_MODEL_CHECKS",
    "check_chat_model_conformance",
    "acheck_chat_model_conformance",
    "ToolConformanceCase",
    "ConformanceFinding",
    "ConformanceReport",
    "CheckStatus",
    "TOOL_CHECKS",
    "CallDeadlineError",
    "ResetHookError",
    "check_tool_conformance",
    "acheck_tool_conformance",
    "VectorStoreConformanceCase",
    "VECTOR_STORE_CHECKS",
    "check_vector_store_conformance",
    "SecurityManagerConformanceCase",
    "SECURITY_MANAGER_CHECKS",
    "check_security_manager_conformance",
]


# Static-analysis-only imports, kept in sync with _LAZY_LOAD_MAP.
if TYPE_CHECKING:
    # Hand-grouped by section so the comments stay with their imports.
    # isort: off
    # Core Data Types
    from fairlib.core.types import Document, FinalGrade, GradingCriterion
    from fairlib.core.checkpoint import AgentCheckpoint
    from fairlib.utils.response_pool import ResponsePool
    from fairlib.core.session import (
        JsonSessionStore,
        SessionRecord,
        SessionRegistry,
    )
    from fairlib.core.interfaces.session import SessionStatus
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
        WorkerInstruction,
        FormatInstruction,
        Example,
    )
    from fairlib.core.prompts.models import PromptCapture, PromptContent
    from fairlib.core.history import History
    from fairlib.core.capabilities import AgentCapability

    # Core Interfaces
    from fairlib.core.interfaces.llm import (
        AbstractChatModel,
        ModelCapabilities,
        ModelDescription,
    )
    from fairlib.core.interfaces.model_manager import AbstractModelManager
    from fairlib.core.interfaces.planner import AbstractPlanner
    from fairlib.core.interfaces.streaming import AbstractStreamFilter
    from fairlib.core.interfaces.tools import (
        AbstractTool,
        AbstractToolRegistry,
        ToolRunContext,
    )
    from fairlib.core.interfaces.tools import (
        StringInput,
        TextResult,
        ToolOutput,
        WorkerSummaryResult,
    )
    from fairlib.core.capability_bag import CapabilityBag, attenuate
    from fairlib.core.sandbox import (
        Bound,
        BoundedDispatch,
        BoundedResult,
        ComputeBounds,
        DeniedGrant,
        IsolationLevel,
        JsonValue,
        PathGrants,
        RaisedInChild,
        bounded_entry_point,
        isolation_satisfies,
    )
    from fairlib.core.budget import BudgetScope, CostBudget, CostRates
    from fairlib.core.errors import (
        CapabilityAttenuationError,
        CapabilityDeniedError,
        BudgetExceededError,
        DayLedgerBusyError,
        LeaseLostError,
        DuplicateJobError,
        WorkQueueBusyError,
    )
    from fairlib.core.interfaces.memory import (
        AbstractMemory,
        AbstractArtifactReGrounder,
        AbstractVectorStore,
        AbstractRetriever,
        CrossEncoderScorer,
    )
    from fairlib.core.interfaces.embedder import AbstractEmbedder
    from fairlib.core.interfaces.perception import AbstractPerception
    from fairlib.core.interfaces.security import (
        AbstractSecurityManager,
        require_reached_level,
    )
    from fairlib.core.interfaces.communicator import AbstractCommunicator
    from fairlib.core.interfaces.checkpoint import AbstractCheckpoint
    from fairlib.core.interfaces.session import (
        AbstractSessionRecord,
        AbstractSessionRegistry,
        AbstractSessionStore,
    )
    from fairlib.core.interfaces.trace import (
        AbstractAgentRunTrace,
        AbstractTraceEventRecord,
        AbstractTraceRecorder,
        AbstractTraceStepRecord,
    )
    from fairlib.core.interfaces.action_verifier import (
        ActionVerifier,
        VerificationContext,
        VerificationResult,
    )
    from fairlib.core.interfaces.grounding import (
        AbstractCitationVerifier,
        AbstractGroundedContextBuilder,
        AbstractSourceLookup,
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
        extract_citations,
    )
    from fairlib.core.interfaces.lifecycle_hooks import (
        AbstractLifecycleHooks,
        CallableLifecycleHooks,
        HookResult,
        PostToolHookContext,
        PreModelHookContext,
        PreToolHookContext,
    )
    from fairlib.core.interfaces.response_pool import (
        AbstractResponsePool,
        ResponsePoolState,
    )

    # Agent Primitives & Orchestrators
    from fairlib.core.base_agent import BaseAgent
    from fairlib.modules.agent.simple_agent import SimpleAgent
    from fairlib.modules.agent.worker_tool import (
        WORKER_SUMMARY_MARKER_KEY,
        WorkerAgentTool,
        WorkerSubtaskInput,
    )
    from fairlib.modules.agent.worker_manager import build_worker_manager
    from fairlib.modules.communication.in_memory_communicator import (
        InMemoryCommunicator,
    )
    from fairlib.modules.agent.factory import (
        AgentFactory,
        extract_config,
        extract_multi_agent_config,
        load_agent,
        load_multi_agent,
        load_prompts_into_agent,
        save_agent_config,
        save_multi_agent_config,
    )
    from fairlib.core.agent_config import (
        AgentConfigDocument,
        MultiAgentConfigDocument,
        deterministic_view,
    )

    # Persistence
    from fairlib.core.persistence import strict_json_data, write_text_atomic

    # Orchestration
    from fairlib.core.interfaces.orchestration import (
        AbstractWorkQueue,
        JobRecord,
        JobStatus,
    )
    from fairlib.modules.orchestration import CheckpointWorkRunner, FileWorkQueue

    # Planners
    from fairlib.modules.planning.react_planner import ReActPlanner
    from fairlib.modules.planning.streaming import (
        JsonFinalAnswerStreamFilter,
        KVFinalAnswerStreamFilter,
        final_answer_stream_filter,
    )

    # Memory & RAG Components
    from fairlib.modules.memory.base import LongTermMemory, WorkingMemory
    from fairlib.modules.memory.summarization import SummarizingMemory
    from fairlib.modules.memory.artifact_re_grounding import PathArtifactReGrounder
    from fairlib.modules.memory.embedder import (
        DummyEmbedder,
        SentenceTransformerEmbedder,
    )
    from fairlib.modules.memory.retriever import HybridRetrievalResult, SimpleRetriever
    from fairlib.modules.memory.retriever_rerank import CrossEncoderRerankingRetriever
    from fairlib.modules.memory.grounding import GroundedContextBuilder
    from fairlib.modules.memory.citation_verifier import CitationVerifier
    from fairlib.utils.chunking import (
        FixedSizeChunker,
        SemanticChunker,
        SentenceChunker,
    )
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
    from fairlib.modules.mal.circuit_breaker import BreakerState, CircuitBreakerRegistry

    # Tool Components
    from fairlib.core.interfaces.executor import ToolCallResult
    from fairlib.modules.action.executor import ToolExecutor
    from fairlib.modules.action.tools.registry import ToolRegistry

    # Built-in & Custom Tools
    from fairlib.modules.action.tools.builtin_tools.safe_calculator import (
        CalculatorResult,
        SafeCalculatorTool,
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
        ShellResult,
        ShellTool,
    )

    # Perception & Security
    from fairlib.modules.perception.text_parser import TextParser
    from fairlib.modules.perception.echo_preprocessor import EchoPreprocessor
    from fairlib.modules.security.basic_security_manager import BasicSecurityManager

    # MCP (Model Context Protocol) Components
    from fairlib.modules.mcp.client.mcp_client import MCPClient
    from fairlib.modules.mcp.client.mcp_tool_adapter import MCPToolAdapter
    from fairlib.modules.mcp.client.mcp_tool_registry import MCPToolRegistry
    from fairlib.modules.mcp.server.mcp_server import MCPServer
    from fairlib.modules.action.tools.composite_registry import CompositeToolRegistry

    # MCP Configuration Schemas
    from fairlib.core.config_schemas import MCPServerConfig

    # Document ingestion
    from fairlib.utils.document_processor import DocumentProcessor

    # Conformance suites
    from fairlib.conformance import (
        ChatModelConformanceCase,
        ConcurrencyGate,
        CHAT_MODEL_CHECKS,
        check_chat_model_conformance,
        acheck_chat_model_conformance,
        ToolConformanceCase,
        ConformanceFinding,
        ConformanceReport,
        CheckStatus,
        TOOL_CHECKS,
        CallDeadlineError,
        ResetHookError,
        check_tool_conformance,
        acheck_tool_conformance,
        VectorStoreConformanceCase,
        VECTOR_STORE_CHECKS,
        check_vector_store_conformance,
        SecurityManagerConformanceCase,
        SECURITY_MANAGER_CHECKS,
        check_security_manager_conformance,
    )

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
