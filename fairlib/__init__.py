# fairlib.py
"""
FAIR-LLM framework central API.

This module serves as the primary, user-facing API for the FAIR-LLM framework.
Its goal is to simplify development by providing a single, convenient location
to import all essential classes, tools, and components needed to build
sophisticated agentic applications.

Instead of navigating the entire module structure, developers can get started
quickly by importing directly from this fairlib module. For example:

    from fairlib import (
        settings,
        SimpleAgent,
        ReActPlanner,
        OpenAIAdapter,
        SafeCalculatorTool,
    )

Architecture: lazy loading with static typing support.

This module uses a two-layer design to provide both fast runtime startup and a
good developer experience in modern IDEs.

1. On-demand (lazy) loading. At runtime this module uses Python's __getattr__
   (PEP 562) to load components only when they are first requested. Startup is
   faster and memory usage is lower since only the parts of the framework that
   are actually used are imported.

2. Static analysis and IDE support. To keep linters, type checkers, and
   go-to-definition working, this module uses a typing.TYPE_CHECKING block.
   That block is only processed by static analysis tools and is ignored at
   runtime. It contains standard imports for every lazily loaded component so
   IDEs can see the full public API.
"""

import importlib
from typing import TYPE_CHECKING

# The installed distribution is named fair-llm; the import package is fairlib.
# Version metadata lives on the distribution, so an uninstalled source tree
# (no dist-info) reports a placeholder rather than raising at import time.
from fairlib.core.version import __version__

# These are the absolute fairlib.core. lightweight data structures that are fundamental
# to nearly every agentic process and have no heavy dependencies. They are
# imported directly at startup for immediate availability.
from fairlib.core.config import configure_settings, load_settings, settings
from fairlib.core.types import Document
from fairlib.core.message import (
    Message,
    Thought,
    Action,
    Observation,
    FinalAnswer,
    ToolCallBatch,
    OBSERVATION_MARKER_KEY,
    OBSERVATION_PREFIX,
)
from fairlib.core.interfaces.tools import SideEffect
from fairlib.core.errors import (
    FairlibError,
    PlannerParseError,
    AdapterError,
    DegradedResponse,
    MCPError,
    ToolInvocationError,
    ToolInputValidationError,
    NetworkEgressDeniedError,
    EgressPolicyDeniedError,
    MaxStepsExceeded,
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
)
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
    ModelStreamChunkEvent,
    ModelStreamEndEvent,
    ModelStreamStartEvent,
    PlannerParseErrorEvent,
    PromptsReloadedEvent,
    ResponseRepeatEvent,
    ScheduledGroup,
    StreamFinishReason,
    StreamSource,
    SummarizationReason,
    ToolBatchScheduledEvent,
    NetworkEgressDeniedEvent,
    ToolCallPostEvent,
    ToolCallPreEvent,
    ToolCallRetryEvent,
    UnverifiedCompletionEvent,
    Validator,
    Verdict,
)
from fairlib.core.event_bus import AgentEventBus
from fairlib.core.interfaces.event_bus import AbstractEventBus, SubscriptionHandle

# --- Lazy Loading Configuration ---
# This dictionary maps the string names of components to the module paths where
# they are defined. The '__getattr__' function below uses this map to import
# components on-demand the first time they are accessed.
_LAZY_LOAD_MAP = {
    # Action verification
    "AbstractActionVerifier": "fairlib.core.interfaces.action_verifier",
    "ActionVerifier": "fairlib.core.interfaces.action_verifier",
    "VerificationContext": "fairlib.core.interfaces.action_verifier",
    "VerificationResult": "fairlib.core.interfaces.action_verifier",
    "CallableActionVerifier": "fairlib.core.interfaces.action_verifier",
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
    "SessionStatus": "fairlib.core.session",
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
    "History": "fairlib.core.history",
    "AgentCapability": "fairlib.core.capabilities",
    # Core Interfaces (for type hinting and custom implementations)
    "AbstractChatModel": "fairlib.core.interfaces.llm",
    "ModelDescription": "fairlib.core.interfaces.llm",
    "AbstractPlanner": "fairlib.core.interfaces.planner",
    "AbstractStreamFilter": "fairlib.core.interfaces.streaming",
    "AbstractTool": "fairlib.core.interfaces.tools",
    "AbstractToolRegistry": "fairlib.core.interfaces.tools",
    "ToolOutput": "fairlib.core.interfaces.tools",
    "TextResult": "fairlib.core.interfaces.tools",
    "StringInput": "fairlib.core.interfaces.tools",
    "AbstractMemory": "fairlib.core.interfaces.memory",
    "AbstractArtifactReGrounder": "fairlib.core.interfaces.memory",
    "AbstractVectorStore": "fairlib.core.interfaces.memory",
    "AbstractRetriever": "fairlib.core.interfaces.memory",
    "AbstractEmbedder": "fairlib.core.interfaces.embedder",
    "AbstractPerception": "fairlib.core.interfaces.perception",
    "AbstractSecurityManager": "fairlib.core.interfaces.security",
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
    "build_worker_manager": "fairlib.modules.agent.worker_manager",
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
    "PromptCapture": "fairlib.core.prompts.models",
    "PromptContent": "fairlib.core.prompts.models",
    # Planners
    "ReActPlanner": "fairlib.modules.planning.react_planner",
    "SimpleReActPlanner": "fairlib.modules.planning.simple_react_planner",
    "MultiActionReActPlanner": "fairlib.modules.planning.multi_action_planner",
    "KVFinalAnswerStreamFilter": "fairlib.modules.planning.streaming",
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
    "FixedSizeChunker": "fairlib.utils.chunking",
    "SemanticChunker": "fairlib.utils.chunking",
    "SentenceChunker": "fairlib.utils.chunking",
    # Model Adapters (MAL)
    "OpenAIAdapter": "fairlib.modules.mal.openai_adapter",
    "AnthropicAdapter": "fairlib.modules.mal.anthropic_adapter",
    "OllamaAdapter": "fairlib.modules.mal.local_llama_adapter",
    "HuggingFaceAdapter": "fairlib.modules.mal.huggingface_adapter",
    "LoadBalancerAdapter": "fairlib.modules.mal.load_balancer_adapter",
    # Tool Components
    "ToolRegistry": "fairlib.modules.action.tools.registry",
    "ToolExecutor": "fairlib.modules.action.executor",
    "ToolCallResult": "fairlib.core.interfaces.executor",
    # Built-in Tools
    "SafeCalculatorTool": "fairlib.modules.action.tools.builtin_tools.safe_calculator",
    "AdvancedCalculusTool": "fairlib.modules.action.tools.advanced_calculus_tool",
    "WebSearcherTool": "fairlib.modules.action.tools.builtin_tools.web_searcher",
    "WeatherTool": "fairlib.modules.action.tools.builtin_tools.weather",
    "GraphingTool": "fairlib.modules.action.tools.graphing_tool",
    "WebDataExtractor": "fairlib.modules.action.tools.builtin_tools.data_extractor",
    # Standard Tools (read-only agentic search)
    "ReadFileTool": "fairlib.modules.action.tools.builtin_tools.read_file",
    "ListDirTool": "fairlib.modules.action.tools.builtin_tools.list_dir",
    "GlobTool": "fairlib.modules.action.tools.builtin_tools.glob_tool",
    "GrepTool": "fairlib.modules.action.tools.builtin_tools.grep_tool",
    # Standard Tools (mutating: write / edit / shell)
    "WriteFileTool": "fairlib.modules.action.tools.builtin_tools.write_file",
    "EditFileTool": "fairlib.modules.action.tools.builtin_tools.edit_file",
    "ShellTool": "fairlib.modules.action.tools.builtin_tools.shell_tool",
    # Autograder Tools
    "KnowledgeBaseQueryTool": "fairlib.modules.action.tools.knowledge_tool",
    "GradeEssayFromRubricTool": "fairlib.modules.action.tools.grading_tool",
    "GradeCodeFromRubricTool": "fairlib.modules.action.tools.grading_tool",
    "CodeExecutionTool": "fairlib.modules.action.tools.code_execution_tool",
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
    "MCPSettings": "fairlib.core.config_schemas",
}

# The public API exposed by this module. Used by tab-completion, IDE
# autocompletion, and "from fairlib import *". Written as a literal list
# (rather than computed from _LAZY_LOAD_MAP) because static analyzers
# resolve names from __all__ and cannot statically expand a dict-keys
# spread. Section ordering mirrors _LAZY_LOAD_MAP so drift is obvious.
__all__ = [
    # Eagerly loaded components
    "__version__",
    "settings",
    "configure_settings",
    "load_settings",
    "Document",
    "Message",
    "Thought",
    "Action",
    "Observation",
    "FinalAnswer",
    "ToolCallBatch",
    "OBSERVATION_MARKER_KEY",
    "OBSERVATION_PREFIX",
    "SideEffect",
    "ToolOutput",
    "TextResult",
    "StringInput",
    "FairlibError",
    "PlannerParseError",
    "AdapterError",
    "DegradedResponse",
    "MCPError",
    "ToolInvocationError",
    "ToolInputValidationError",
    "NetworkEgressDeniedError",
    "EgressPolicyDeniedError",
    "MaxStepsExceeded",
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
    "ModelStreamChunkEvent",
    "ModelStreamEndEvent",
    "ModelStreamStartEvent",
    "PlannerParseErrorEvent",
    "PromptsReloadedEvent",
    "ResponseRepeatEvent",
    "ScheduledGroup",
    "StreamFinishReason",
    "StreamSource",
    "SummarizationReason",
    "ToolBatchScheduledEvent",
    "ToolCallPostEvent",
    "NetworkEgressDeniedEvent",
    "ToolCallPreEvent",
    "ToolCallRetryEvent",
    "UnverifiedCompletionEvent",
    "Validator",
    "Verdict",
    "AbstractActionVerifier",
    "ActionVerifier",
    "VerificationContext",
    "VerificationResult",
    "CallableActionVerifier",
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
    "History",
    "AgentCapability",
    # Core Interfaces
    "AbstractChatModel",
    "ModelDescription",
    "AbstractPlanner",
    "AbstractStreamFilter",
    "AbstractTool",
    "AbstractToolRegistry",
    "AbstractMemory",
    "AbstractArtifactReGrounder",
    "AbstractVectorStore",
    "AbstractRetriever",
    "AbstractEmbedder",
    "AbstractPerception",
    "AbstractSecurityManager",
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
    "PromptCapture",
    "PromptContent",
    # Planners
    "ReActPlanner",
    "SimpleReActPlanner",
    "MultiActionReActPlanner",
    "KVFinalAnswerStreamFilter",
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
    "FixedSizeChunker",
    "SemanticChunker",
    "SentenceChunker",
    # Model Adapters (MAL)
    "OpenAIAdapter",
    "AnthropicAdapter",
    "OllamaAdapter",
    "HuggingFaceAdapter",
    "LoadBalancerAdapter",
    # Tool Components
    "ToolRegistry",
    "ToolExecutor",
    "ToolCallResult",
    # Built-in Tools
    "SafeCalculatorTool",
    "AdvancedCalculusTool",
    "WebSearcherTool",
    "WeatherTool",
    "GraphingTool",
    "WebDataExtractor",
    # Standard Tools (read-only agentic search)
    "ReadFileTool",
    "ListDirTool",
    "GlobTool",
    "GrepTool",
    # Standard Tools (mutating: write / edit / shell)
    "WriteFileTool",
    "EditFileTool",
    "ShellTool",
    # Autograder Tools
    "KnowledgeBaseQueryTool",
    "GradeEssayFromRubricTool",
    "GradeCodeFromRubricTool",
    "CodeExecutionTool",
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
    "MCPSettings",
]


# --- Static Typing and IDE Support Block ---
# This block is only processed by static analysis tools (like MyPy or the one
# in your IDE). It is completely ignored at runtime because 'typing.TYPE_CHECKING'
# is 'False' during normal execution. This allows us to have the performance
# benefits of lazy loading while keeping the developer experience benefits of
# static analysis and autocompletion.
if TYPE_CHECKING:
    # Eagerly re-import all components for the type checker.
    # This list should be kept in sync with the _LAZY_LOAD_MAP.

    # Core Data Types
    from fairlib.core.types import Document, FinalGrade, GradingCriterion
    from fairlib.core.checkpoint import AgentCheckpoint
    from fairlib.utils.response_pool import ResponsePool
    from fairlib.core.session import (
        JsonSessionStore,
        SessionRecord,
        SessionRegistry,
        SessionStatus,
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
        WorkerInstruction,
        FormatInstruction,
        Example,
    )
    from fairlib.core.history import History
    from fairlib.core.capabilities import AgentCapability

    # Core Interfaces
    from fairlib.core.interfaces.llm import AbstractChatModel, ModelDescription
    from fairlib.core.interfaces.planner import AbstractPlanner
    from fairlib.core.interfaces.streaming import AbstractStreamFilter
    from fairlib.core.interfaces.tools import AbstractTool, AbstractToolRegistry
    from fairlib.core.interfaces.tools import StringInput, TextResult, ToolOutput
    from fairlib.core.interfaces.memory import (
        AbstractMemory,
        AbstractArtifactReGrounder,
        AbstractVectorStore,
        AbstractRetriever,
    )
    from fairlib.core.interfaces.embedder import AbstractEmbedder
    from fairlib.core.interfaces.perception import AbstractPerception
    from fairlib.core.interfaces.security import AbstractSecurityManager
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
        AbstractActionVerifier,
        ActionVerifier,
        CallableActionVerifier,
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
    from fairlib.modules.agent.worker_tool import WorkerAgentTool, WorkerSubtaskInput
    from fairlib.modules.agent.worker_manager import build_worker_manager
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
    from fairlib.core.prompts.models import PromptCapture, PromptContent

    # Planners
    from fairlib.modules.planning.react_planner import ReActPlanner
    from fairlib.modules.planning.simple_react_planner import SimpleReActPlanner
    from fairlib.modules.planning.multi_action_planner import MultiActionReActPlanner
    from fairlib.modules.planning.streaming import KVFinalAnswerStreamFilter

    # Memory & RAG Components
    from fairlib.modules.memory.base import LongTermMemory, WorkingMemory
    from fairlib.modules.memory.summarization import SummarizingMemory
    from fairlib.modules.memory.artifact_re_grounding import PathArtifactReGrounder
    from fairlib.modules.memory.embedder import (
        DummyEmbedder,
        SentenceTransformerEmbedder,
    )
    from fairlib.modules.memory.retriever import HybridRetrievalResult, SimpleRetriever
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
    from fairlib.modules.mal.huggingface_adapter import HuggingFaceAdapter
    from fairlib.modules.mal.local_llama_adapter import OllamaAdapter
    from fairlib.modules.mal.openai_adapter import OpenAIAdapter
    from fairlib.modules.mal.load_balancer_adapter import LoadBalancerAdapter

    # Tool Components
    from fairlib.core.interfaces.executor import ToolCallResult
    from fairlib.modules.action.executor import ToolExecutor
    from fairlib.modules.action.tools.registry import ToolRegistry

    # Built-in & Custom Tools
    from fairlib.modules.action.tools.builtin_tools.safe_calculator import (
        SafeCalculatorTool,
    )
    from fairlib.modules.action.tools.advanced_calculus_tool import AdvancedCalculusTool
    from fairlib.modules.action.tools.builtin_tools.weather import WeatherTool
    from fairlib.modules.action.tools.builtin_tools.web_searcher import WebSearcherTool
    from fairlib.modules.action.tools.code_execution_tool import CodeExecutionTool
    from fairlib.modules.action.tools.grading_tool import (
        GradeCodeFromRubricTool,
        GradeEssayFromRubricTool,
    )
    from fairlib.modules.action.tools.knowledge_tool import KnowledgeBaseQueryTool
    from fairlib.modules.action.tools.graphing_tool import GraphingTool
    from fairlib.modules.action.tools.builtin_tools.data_extractor import (
        WebDataExtractor,
    )

    # Standard Tools (read-only agentic search)
    from fairlib.modules.action.tools.builtin_tools.read_file import ReadFileTool
    from fairlib.modules.action.tools.builtin_tools.list_dir import ListDirTool
    from fairlib.modules.action.tools.builtin_tools.glob_tool import GlobTool
    from fairlib.modules.action.tools.builtin_tools.grep_tool import GrepTool

    # Standard Tools (mutating: write / edit / shell)
    from fairlib.modules.action.tools.builtin_tools.write_file import WriteFileTool
    from fairlib.modules.action.tools.builtin_tools.edit_file import EditFileTool
    from fairlib.modules.action.tools.builtin_tools.shell_tool import ShellTool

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
    from fairlib.core.config_schemas import MCPServerConfig, MCPSettings

# --- Runtime Lazy Loading Mechanism ---


def __getattr__(name: str):
    """
    Module-level 'getattr' function (PEP 562).

    This function is called by the Python interpreter only when an attribute
    (e.g., a class or function name) is accessed from this module but is not
    found in the module's globals. It allows us to intercept the import and
    load the requested component on-demand from the _LAZY_LOAD_MAP.
    """
    if name in _LAZY_LOAD_MAP:
        module_path = _LAZY_LOAD_MAP[name]
        try:
            # Import the module where the requested component is defined.
            module = importlib.import_module(module_path)
            # Get the component (attribute) from the imported module.
            attribute = getattr(module, name)
            # Cache the loaded attribute in this module's globals. The next
            # time this attribute is accessed, it will be found directly, and
            # this function will not be called again for it.
            globals()[name] = attribute
            return attribute
        except ImportError as e:
            # Provide a helpful error message if the module path is incorrect.
            raise ImportError(
                f"Could not import {name} from {module_path}. Please check the path in fairlib/__init__.py."
            ) from e
        except AttributeError:
            # Provide a helpful error message if the component name is not in the module.
            raise AttributeError(
                f"Could not find {name} in module {module_path}. Please check the class/function name."
            )

    # If the name is not in our map, raise the standard AttributeError.
    raise AttributeError(f"module '{__name__!r}' has no attribute '{name!r}'")


def __dir__():
    """
    Module-level '__dir__' function.

    This is used by features like 'dir()' and IDE autocompletion to know what
    names are available in this module. We return the '__all__' list to ensure
    that all lazily-loaded components are discoverable by developer tools.
    """
    return __all__
