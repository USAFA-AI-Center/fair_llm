# fairlib.py
"""
================================================================================
                    FAIR-LLM Framework Central API
================================================================================

**Purpose:**
This module serves as the primary, user-facing API for the FAIR-LLM framework.
Its goal is to simplify development by providing a single, convenient location
to import all essential classes, tools, and components needed to build
sophisticated agentic applications.

Instead of navigating the entire module structure, developers can get started
quickly by importing directly from `fairlib`.

**How to Use:**
Simply import the components you need from this file. For example, to build a
basic agent, you would write:

```python
from fairlib import (
    settings,
    OpenAIAdapter,
    SimpleAgent,
    ReActPlanner,
    ToolRegistry,
    ToolExecutor,
    SafeCalculatorTool,
    WorkingMemory
)
```

This file aggregates components from all major parts of the framework. The
`__all__` list at the bottom explicitly defines the public API, ensuring that
only the intended, stable components are exposed.
"""

# --- Core Configuration ---
# The validated Pydantic settings object, loaded from `config/settings.yml`.
# This is the single source of truth for API keys and model configurations.
from core.config import settings

# --- Core Data Structures ---
# These are the fundamental data classes used throughout the framework to
# represent messages, agent reasoning steps, and external knowledge.
from core.message import (
    Message,
    Thought,
    Action,
    Observation,
    FinalAnswer
)
from core.types import Document

# --- Core Interfaces (for advanced customization) ---
# These are the abstract base classes that define the "contract" for each
# major component. Advanced users can inherit from these to create their own
# custom implementations.
from core.interfaces.embedder import AbstractEmbedder
from core.interfaces.llm import AbstractChatModel
from core.interfaces.memory import AbstractMemory, AbstractVectorStore, AbstractRetriever
from core.interfaces.perception import AbstractPerception
from core.interfaces.security import AbstractSecurityManager
from core.interfaces.tools import AbstractTool


# --- Agent Primitives & Orchestrators ---
# These are the high-level classes for creating and running agents.
from modules.agent.simple_agent import SimpleAgent
from modules.agent.multi_agent_runner import HierarchicalAgentRunner


# --- Planning and Reasoning Engines ---
# These modules represent the "brain" of the agents, determining their
# behavior and decision-making processes.
from modules.planning.react_planner import ReActPlanner
from modules.agent.multi_agent_runner import ManagerPlanner


# --- Memory Systems & RAG Components ---
# Components for managing both short-term conversational context and
# long-term knowledge through Retrieval-Augmented Generation (RAG).
from modules.memory.base import WorkingMemory, LongTermMemory
from modules.memory.vector_store import ChromaDBVectorStore
from modules.memory.embedder import SentenceTransformerEmbedder, DummyEmbedder
from modules.memory.retriever import SimpleRetriever


# --- Model Abstraction Layer (MAL) ---
# The plug-and-play adapters that allow the framework to communicate with
# various external and local Large Language Models.
from modules.mal.openai_adapter import OpenAIAdapter
from modules.mal.anthropic_adapter import AnthropicAdapter
from modules.mal.local_llama_adapter import OllamaAdapter
from modules.mal.huggingface_adapter import HuggingFaceAdapter


# --- Action and Tool Components ---
# Core components for defining, managing, and executing agent actions.
from modules.action.tools.registry import ToolRegistry
from modules.action.executor import ToolExecutor


# --- Built-in General-Purpose Tools ---
# A selection of safe, ready-to-use tools for common tasks.
from modules.action.tools.builtin_tools.safe_calculator import SafeCalculatorTool
from modules.action.tools.builtin_tools.web_searcher import WebSearcherTool
from modules.action.tools.builtin_tools.weather import WeatherTool

# --- Built-in Autograder Tools ---
# Specialized tools designed for the autograder use case.
from modules.action.tools.knowledge_tool import KnowledgeBaseQueryTool
from modules.action.tools.grading_tool import GradeEssayFromRubricTool, GradeCodeFromRubricTool
from modules.action.tools.code_execution_tool import CodeExecutionTool


# --- Perception & Security Modules ---
# Components for processing raw input and ensuring safe operation.
from modules.perception.text_parser import TextParser
from modules.security.basic_security_manager import BasicSecurityManager


# The __all__ list defines the public API of this module. When a user does
# `from fairlib import *`, only these names will be imported. This is organized
# to match the import groups above for clarity.
__all__ = [
    # Core Configuration
    "settings",

    # Core Data Structures
    "Message", "Thought", "Action", "Observation", "FinalAnswer", "Document",

    # Core Interfaces
    "AbstractChatModel", "AbstractMemory", "AbstractTool", "AbstractEmbedder",
    "AbstractVectorStore", "AbstractRetriever", "AbstractPerception", "AbstractSecurityManager",

    # Agent Primitives & Orchestrators
    "SimpleAgent", "HierarchicalAgentRunner",

    # Planners
    "ReActPlanner", "ManagerPlanner",

    # Memory & RAG
    "WorkingMemory", "LongTermMemory", "ChromaDBVectorStore",
    "SentenceTransformerEmbedder", "DummyEmbedder", "SimpleRetriever",

    # Model Adapters
    "OpenAIAdapter", "AnthropicAdapter", "OllamaAdapter", "HuggingFaceAdapter",

    # Tool Components
    "ToolRegistry", "ToolExecutor",

    # Built-in Tools
    "SafeCalculatorTool", "WebSearcherTool", "WeatherTool",
    "KnowledgeBaseQueryTool", "GradeEssayFromRubricTool", "GradeCodeFromRubricTool",
    "CodeExecutionTool",

    # Perception & Security
    "TextParser", "BasicSecurityManager",
]
