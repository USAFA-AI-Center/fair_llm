# fairlib.py
"""
FAIR-LLM Framework API Aggregator
---------------------------------
This module serves as the primary, user-facing API for the framework. It
centralizes imports of the most commonly used classes, tools, and utilities.

The goal is to simplify development by allowing users to import all essential
components from a single, convenient location.
"""

# --- Core Configuration ---
# The validated Pydantic settings object, loaded from config/settings.yml
from core.config import settings

# --- Core Data Structures ---
# The fundamental building blocks for agent communication and reasoning
from core.message import (
    Message,
    Thought,
    Action,
    Observation,
    FinalAnswer
)
from core.types import Document

# --- Core Interfaces ---
# Abstract base classes for building custom components
from core.interfaces.embedder import AbstractEmbedder
from core.interfaces.llm import AbstractChatModel
from core.interfaces.memory import AbstractMemory, AbstractVectorStore, AbstractRetriever
from core.interfaces.perception import AbstractPerception
from core.interfaces.security import AbstractSecurityManager
from core.interfaces.tools import AbstractTool


# --- Agent Primitives ---
# The main agent class and the multi-agent orchestrator
from modules.agent.simple_agent import SimpleAgent
from modules.agent.multi_agent_runner import HierarchicalAgentRunner


# --- Planning and Reasoning Engines ---
# The "brains" of the agents
from modules.planning.react_planner import ReActPlanner
from modules.agent.multi_agent_runner import ManagerPlanner


# --- Memory Systems & RAG Components ---
# For managing both short-term context and long-term knowledge
from modules.memory.base import WorkingMemory, LongTermMemory
from modules.memory.summarization import SummarizingMemory
from modules.memory.vector_store import ChromaDBVectorStore
from modules.memory.embedder import SentenceTransformerEmbedder, DummyEmbedder
from modules.memory.retriever import SimpleRetriever


# --- Model Abstraction Layer (MAL) ---
# The plug-and-play adapters for different LLM providers
from modules.mal.openai_adapter import OpenAIAdapter
from modules.mal.anthropic_adapter import AnthropicAdapter
from modules.mal.local_llama_adapter import OllamaAdapter
from modules.mal.huggingface_adapter import HuggingFaceAdapter


# --- Action and Tool Components ---
# For defining and executing agent actions
from modules.action.tools.registry import ToolRegistry
from modules.action.executor import ToolExecutor


# --- Built-in, Production-Ready Tools ---
# A selection of safe, useful tools ready for agent use
from modules.action.tools.builtin_tools.safe_calculator import SafeCalculatorTool
from modules.action.tools.builtin_tools.web_searcher import WebSearcherTool
from modules.action.tools.builtin_tools.weather import WeatherTool


# --- Perception & Security ---
# For processing input and ensuring safe operation
from modules.perception.text_parser import TextParser
from modules.security.basic_security_manager import BasicSecurityManager


# The __all__ list defines the public API of this module.
# When a user does `from api import *`, only these names will be imported.
__all__ = [
    # Config
    "settings",

    # Core Data Structures
    "Message",
    "Thought",
    "Action",
    "Observation",
    "FinalAnswer",
    "Document",

    # Core Interfaces
    "AbstractChatModel",
    "AbstractMemory",
    "AbstractEmbedder",
    "AbstractVectorStore",
    "AbstractRetriever",
    "AbstractPerception",
    "AbstractSecurityManager",
    "AbstractTool",

    # Agents
    "SimpleAgent",
    "HierarchicalAgentRunner",

    # Planners
    "ReActPlanner",
    "ManagerPlanner",

    # Memory & RAG
    "WorkingMemory",
    "LongTermMemory",
    "SummarizingMemory",
    "ChromaDBVectorStore",
    "SentenceTransformerEmbedder",
    "DummyEmbedder",
    "SimpleRetriever",

    # Model Adapters
    "OpenAIAdapter",
    "AnthropicAdapter",
    "OllamaAdapter",
    "HuggingFaceAdapter",

    # Tools & Actions
    "ToolRegistry",
    "ToolExecutor",
    "SafeCalculatorTool",
    "WebSearcherTool",
    "WeatherTool",

    # Perception & Security
    "TextParser",
    "BasicSecurityManager",
]