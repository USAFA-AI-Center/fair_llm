# fairlib.py

"""
FAIR-LLM Framework API Aggregator
---------------------------------
This module serves as the primary, user-facing API for the framework. It
centralizes imports of the most commonly used classes, tools, and utilities.

The goal is to simplify development by allowing users to import all essential
components from a single, convenient location, like so:

from api import (
    SimpleAgent,
    ReActPlanner,
    WorkingMemory,
    OpenAIAdapter,
    settings
)

Or for quick scripting:

from api import *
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

# --- Agent Primitives ---
# The main agent class and the multi-agent orchestrator
from modules.agent.simple_agent import SimpleAgent
from modules.agent.multi_agent_runner import HierarchicalAgentRunner

# --- Planning and Reasoning Engines ---
# The "brains" of the agents
from modules.planning.react_planner import ReActPlanner
from modules.agent.multi_agent_runner import ManagerPlanner


# --- Memory Systems & RAG Components ---

# For managing both short-term memorycontext and long-term knowledge
from modules.memory.base import WorkingMemory, LongTermMemory
from modules.memory.vector_store import ChromaDBVectorStore # A concrete implementation

from core.interfaces.embedder import AbstractEmbedder
from modules.memory.embedder import SentenceTransformerEmbedder # Assuming the new location from part 2



# --- Model Abstraction Layer (MAL) ---
# The plug-and-play adapters for different LLM providers
from modules.mal.openai_adapter import OpenAIAdapter
from modules.mal.anthropic_adapter import AnthropicAdapter
# from .mal.local_llama_adapter import OllamaAdapter # Example for local models

# --- Action and Tool Components ---
# For defining and executing agent actions
from modules.action.tools.base import AbstractTool
from modules.action.tools.registry import ToolRegistry
from modules.action.executor import ToolExecutor

# --- Built-in, Production-Ready Tools ---
# A selection of safe, useful tools ready for agent use
from modules.action.tools.builtin_tools.safe_calculator import SafeCalculatorTool
from modules.action.tools.builtin_tools.web_searcher import WebSearcherTool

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
    
    # Agents
    "SimpleAgent",
    "HierarchicalAgentRunner",
    
    # Planners
    "ReActPlanner",
    "ManagerPlanner",
    
    # Memory
    "WorkingMemory",
    "LongTermMemory",
    "ChromaDBVectorStore",

    # Model Adapters
    "OpenAIAdapter",
    "AnthropicAdapter",
    
    # Tools & Actions
    "AbstractTool",
    "ToolRegistry",
    "ToolExecutor",
    "SafeCalculatorTool",
    "WebSearcherTool",
]
