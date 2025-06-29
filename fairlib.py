# fairlib.py
"""
================================================================================
                    FAIR-LLM Framework Central API
================================================================================

Purpose:
This module serves as the primary, user-facing API for the FAIR-LLM framework.
Its goal is to simplify development by providing a single, convenient location
to import all essential classes, tools, and components needed to build
sophisticated agentic applications.

Instead of navigating the entire module structure, developers can get started
quickly by importing directly from this 'fairlib' module.

For example:
    from fairlib import (
        settings,
        SimpleAgent,
        ReActPlanner,
        OpenAIAdapter,
        SafeCalculatorTool
    )

--------------------------------------------------------------------------------

Architecture: Lazy Loading with Static Typing Support

This module uses an advanced design pattern to provide both high performance at
runtime and a great developer experience in modern IDEs.

1.  On-Demand (Lazy) Loading:
    At runtime, this module uses Python's '__getattr__' function to load
    components only when they are first requested. This results in faster
    application startup and lower memory usage, as only the necessary parts of
    the framework are loaded into memory.

2.  Static Analysis & IDE Support:
    To ensure that developer tools like linters, type checkers (e.g., MyPy),
    and IDE features (e.g., "Go to Definition", autocompletion) work correctly,
    this module uses a 'if typing.TYPE_CHECKING:' block. This block is ONLY
    processed by static analysis tools and is ignored at runtime. It contains
    standard imports for all components, allowing your IDE to understand the
    full structure of the 'fairlib' API.

This hybrid approach gives you the best of both worlds: a fast, efficient
framework at runtime and a fully-featured, discoverable API during development.
================================================================================
"""
import importlib
from typing import TYPE_CHECKING

# --- Eagerly Loaded Components ---
# These are the absolute core, lightweight data structures that are fundamental
# to nearly every agentic process and have no heavy dependencies. They are
# imported directly at startup for immediate availability.
from core.config import settings
from core.types import Document
from core.message import Message, Thought, Action, Observation, FinalAnswer

# --- Lazy Loading Configuration ---
# This dictionary maps the string names of components to the module paths where
# they are defined. The '__getattr__' function below uses this map to import
# components on-demand the first time they are accessed.
_LAZY_LOAD_MAP = {
    # Core Data Types (less common or more specialized)
    "FinalGrade": "core.types",
    "GradingCriterion": "core.types",

    # Prompt Engineering Infrastructure
    "PromptBuilder": "core.prompts",
    "PromptItem": "core.prompts",
    "RoleDefinition": "core.prompts",
    "ToolInstruction": "core.prompts",
    "WorkerInstruction": "core.prompts",
    "FormatInstruction": "core.prompts",
    "Example": "core.prompts",
    "History": "core.prompts",
    "UserRequest": "core.prompts",
    "AgentCapability": "core.prompts",

    # Core Interfaces (for type hinting and custom implementations)
    "AbstractChatModel": "core.interfaces.llm",
    "AbstractPlanner": "core.interfaces.planner",
    "AbstractTool": "core.interfaces.tools",
    "AbstractToolRegistry": "core.interfaces.tools",
    "AbstractMemory": "core.interfaces.memory",
    "AbstractVectorStore": "core.interfaces.memory",
    "AbstractRetriever": "core.interfaces.memory",
    "AbstractEmbedder": "core.interfaces.embedder",
    "AbstractPerception": "core.interfaces.perception",
    "AbstractSecurityManager": "core.interfaces.security",

    # Agent Primitives & Orchestrators
    "BaseAgent": "core.base_agent",
    "SimpleAgent": "modules.agent.simple_agent",
    "HierarchicalAgentRunner": "modules.agent.multi_agent_runner",

    # Planners
    "ReActPlanner": "modules.planning.react_planner",
    "SimpleReActPlanner": "modules.planning.react_planner",
    "ManagerPlanner": "modules.agent.multi_agent_runner",

    # Memory & RAG Components
    "WorkingMemory": "modules.memory.base",
    "LongTermMemory": "modules.memory.base",
    "SummarizingMemory": "modules.memory.summarization",
    "ChromaDBVectorStore": "modules.memory.vector_store",
    "InMemoryVectorStore": "modules.memory.vector_store",
    "SentenceTransformerEmbedder": "modules.memory.embedder",
    "DummyEmbedder": "modules.memory.embedder",
    "SimpleRetriever": "modules.memory.retriever",

    # Model Adapters (MAL)
    "OpenAIAdapter": "modules.mal.openai_adapter",
    "AnthropicAdapter": "modules.mal.anthropic_adapter",
    "OllamaAdapter": "modules.mal.local_llama_adapter",
    "HuggingFaceAdapter": "modules.mal.huggingface_adapter",

    # Tool Components
    "ToolRegistry": "modules.action.tools.registry",
    "ToolExecutor": "modules.action.executor",

    # Built-in Tools
    "SafeCalculatorTool": "modules.action.tools.builtin_tools.safe_calculator",
    "AdvancedCalculusTool": "modules.action.tools.advanced_calculus_tool",
    "WebSearcherTool": "modules.action.tools.builtin_tools.web_searcher",
    "WeatherTool": "modules.action.tools.builtin_tools.weather",
    "GraphingTool": "modules.action.tools.graphing_tool",
    "WebDataExtractor": "modules.action.tools.builtin_tools.data_extractor",
    "PlotSummarizer": "modules.action.tools.plot_summarizer",

    # Autograder Tools
    "KnowledgeBaseQueryTool": "modules.action.tools.knowledge_tool",
    "GradeEssayFromRubricTool": "modules.action.tools.grading_tool",
    "GradeCodeFromRubricTool": "modules.action.tools.grading_tool",
    "CodeExecutionTool": "modules.action.tools.code_execution_tool",

    # Perception & Security
    "TextParser": "modules.perception.text_parser",
    "EchoPreprocessor": "modules.perception.echo_preprocessor",
    "BasicSecurityManager": "modules.security.basic_security_manager",
}

# The public API exposed by this module. This list is used by features like
# tab-completion in IDEs and to define what `from fairlib import *` imports.
__all__ = [
    # Eagerly loaded components
    "settings",
    "Document",
    "Message",
    "Thought",
    "Action",
    "Observation",
    "FinalAnswer",
    # Lazily loaded components (all keys from the map)
    *_LAZY_LOAD_MAP.keys(),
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
    from core.types import Document, FinalGrade, GradingCriterion
    
    # Prompt Engineering
    from core.prompts import (
        PromptBuilder, PromptItem, RoleDefinition, ToolInstruction,
        WorkerInstruction, FormatInstruction, Example, History, UserRequest, AgentCapability
    )

    # Core Interfaces
    from core.interfaces.llm import AbstractChatModel
    from core.interfaces.planner import AbstractPlanner
    from core.interfaces.tools import AbstractTool, AbstractToolRegistry
    from core.interfaces.memory import (
        AbstractMemory, AbstractVectorStore, AbstractRetriever
    )
    from core.interfaces.embedder import AbstractEmbedder
    from core.interfaces.perception import AbstractPerception
    from core.interfaces.security import AbstractSecurityManager
    
    # Agent Primitives & Orchestrators
    from core.base_agent import BaseAgent
    from modules.agent.simple_agent import SimpleAgent
    from modules.agent.multi_agent_runner import HierarchicalAgentRunner
    
    # Planners
    from modules.agent.multi_agent_runner import ManagerPlanner
    from modules.planning.react_planner import ReActPlanner, SimpleReActPlanner
    
    # Memory & RAG Components
    from modules.memory.base import LongTermMemory, WorkingMemory
    from modules.memory.summarization import SummarizingMemory
    from modules.memory.embedder import DummyEmbedder, SentenceTransformerEmbedder
    from modules.memory.retriever import SimpleRetriever
    from modules.memory.vector_store import ChromaDBVectorStore, InMemoryVectorStore
    
    # Model Adapters (MAL)
    from modules.mal.anthropic_adapter import AnthropicAdapter
    from modules.mal.huggingface_adapter import HuggingFaceAdapter
    from modules.mal.local_llama_adapter import OllamaAdapter
    from modules.mal.openai_adapter import OpenAIAdapter
    
    # Tool Components
    from modules.action.executor import ToolExecutor
    from modules.action.tools.registry import ToolRegistry
    
    # Built-in & Custom Tools
    from modules.action.tools.builtin_tools.safe_calculator import SafeCalculatorTool
    from modules.action.tools.advanced_calculus_tool import AdvancedCalculusTool
    from modules.action.tools.builtin_tools.weather import WeatherTool
    from modules.action.tools.builtin_tools.web_searcher import WebSearcherTool
    from modules.action.tools.code_execution_tool import CodeExecutionTool
    from modules.action.tools.grading_tool import (GradeCodeFromRubricTool,
                                                    GradeEssayFromRubricTool)
    from modules.action.tools.knowledge_tool import KnowledgeBaseQueryTool
    from modules.action.tools.graphing_tool import GraphingTool
    from modules.action.tools.builtin_tools.data_extractor import WebDataExtractor
    from modules.action.tools.plot_summarizer import PlotSummarizer
    
    # Perception & Security
    from modules.perception.text_parser import TextParser
    from modules.perception.echo_preprocessor import EchoPreprocessor
    from modules.security.basic_security_manager import BasicSecurityManager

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
            raise ImportError(f"Could not import {name} from {module_path}. Please check the path in fairlib.py.") from e
        except AttributeError:
            # Provide a helpful error message if the component name is not in the module.
             raise AttributeError(f"Could not find {name} in module {module_path}. Please check the class/function name.")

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