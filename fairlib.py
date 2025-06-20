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

--------------------------------------------------------------------------------

**Architecture: Lazy Loading with Static Typing Support**

This module uses an advanced design pattern to provide both high performance at
runtime and a great developer experience in modern IDEs.

1.  **On-Demand (Lazy) Loading:**
    At runtime, this module uses Python's `__getattr__` function to load
    components only when they are first requested. This results in faster
    application startup and lower memory usage, as only the necessary parts of
    the framework are loaded.

2.  **Static Analysis & IDE Support:**
    To ensure that developer tools like linters, type checkers (e.g., MyPy),
    and IDE features (e.g., "Go to Definition", autocompletion) work correctly,
    this module uses a `if typing.TYPE_CHECKING:` block. This block is ONLY
    processed by static analysis tools and is ignored at runtime. It contains
    standard imports for all components, allowing your IDE to understand the
    full structure of the `fairlib` API.

This hybrid approach gives you the best of both worlds: a fast, efficient
framework at runtime and a fully-featured, discoverable API during development.
================================================================================
"""
import importlib
from typing import TYPE_CHECKING

# --- Eagerly Loaded Components ---
# These are the absolute core, lightweight data structures that are fundamental
# to nearly every agentic process and have no heavy dependencies.
from core.config import settings
from core.types import Document
from core.prompts import PromptBuilder, PromptComponent, RoleDefinition, ToolInstructions 
from core.prompts import UserRequest, FormatInstructions, Examples, History
from core.message import Message, Thought, Action, Observation, FinalAnswer

# --- Lazy Loading Configuration ---
# This dictionary maps the names of components to their source modules.
# Any component listed here will only be loaded into memory the first time
# it is imported from `fairlib`.
_LAZY_LOAD_MAP = {
    
    # Core Data Types (less common or more specialized)
    "FinalGrade": "core.types",
    "GradingCriterion": "core.types",
    
    # Prompt Engineering Infrastructure
    "PromptBuilder": "core.prompts",
    "PromptComponent": "core.prompts",
    "RoleDefinition": "core.prompts",
    "ToolInstructions": "core.prompts",
    "FormatInstructions": "core.prompts",
    "Examples": "core.prompts",
    "History": "core.prompts",
    "UserRequest": "core.prompts",

    # Core Interfaces
    "AbstractEmbedder": "core.interfaces.embedder",
    "AbstractChatModel": "core.interfaces.llm",
    "AbstractMemory": "core.interfaces.memory",
    "AbstractVectorStore": "core.interfaces.memory",
    "AbstractRetriever": "core.interfaces.memory",
    "AbstractPerception": "core.interfaces.perception",
    "AbstractSecurityManager": "core.interfaces.security",
    "AbstractTool": "core.interfaces.tools",
    
    # Agent Primitives & Orchestrators
    "SimpleAgent": "modules.agent.simple_agent",
    "HierarchicalAgentRunner": "modules.agent.multi_agent_runner",
    
    # Planners
    "ReActPlanner": "modules.planning.react_planner",
    "SimpleReActPlanner": "modules.planning.react_planner",
    "ManagerPlanner": "modules.agent.multi_agent_runner",
    
    # Prompt Templates
    "get_prompt_template": "modules.planning.prompt_templates",
    
    # Memory & RAG Components
    "WorkingMemory": "modules.memory.base",
    "LongTermMemory": "modules.memory.base",
    "ChromaDBVectorStore": "modules.memory.vector_store",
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
    "WebSearcherTool": "modules.action.tools.builtin_tools.web_searcher",
    "WeatherTool": "modules.action.tools.builtin_tools.weather",
    
    # Autograder Tools
    "KnowledgeBaseQueryTool": "modules.action.tools.knowledge_tool",
    "GradeEssayFromRubricTool": "modules.action.tools.grading_tool",
    "GradeCodeFromRubricTool": "modules.action.tools.grading_tool",
    "CodeExecutionTool": "modules.action.tools.code_execution_tool",
    
    # Perception & Security
    "TextParser": "modules.perception.text_parser",
    "BasicSecurityManager": "modules.security.basic_security_manager",
}

# The public API exposed by this module. This list is used for things like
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
    "PromptBuilder",
    "PromptComponent", 
    "RoleDefinition", 
    "ToolInstructions",
    "UserRequest", 
    "FormatInstructions", 
    "Examples", 
    "History",
    # Lazily loaded components (all keys from the map)
    *_LAZY_LOAD_MAP.keys(),
]


# --- Static Typing and IDE Support Block ---
# This block is only processed by static analysis tools (like MyPy or the one
# in your IDE). It is completely ignored at runtime because `typing.TYPE_CHECKING`
# is `False` during normal execution.
if TYPE_CHECKING:
    # Eagerly re-import the core types for the type checker
    from core.types import Document, FinalGrade, GradingCriterion
    
    #Prompt Engineering
    from core.prompts import (
        PromptBuilder, PromptComponent, RoleDefinition, ToolInstructions,
        FormatInstructions, Examples, History, UserRequest
    )


    # Core Interfaces
    from core.interfaces.embedder import AbstractEmbedder
    from core.interfaces.llm import AbstractChatModel
    from core.interfaces.memory import (AbstractMemory, AbstractRetriever,
                                        AbstractVectorStore)
    
    from core.interfaces.perception import AbstractPerception
    from core.interfaces.security import AbstractSecurityManager
    from core.interfaces.tools import AbstractTool
    
    # Agent Primitives & Orchestrators
    from modules.agent.multi_agent_runner import HierarchicalAgentRunner
    from modules.agent.simple_agent import SimpleAgent
    
    # Planners
    from modules.agent.multi_agent_runner import ManagerPlanner
    from modules.planning.react_planner import ReActPlanner, SimpleReActPlanner
    
    # Prompt Templates
    from modules.planning.prompt_templates import get_prompt_template
    
    # Memory & RAG Components
    from modules.memory.base import LongTermMemory, WorkingMemory
    from modules.memory.embedder import DummyEmbedder, SentenceTransformerEmbedder
    from modules.memory.retriever import SimpleRetriever
    from modules.memory.vector_store import ChromaDBVectorStore
    
    # Model Adapters (MAL)
    from modules.mal.anthropic_adapter import AnthropicAdapter
    from modules.mal.huggingface_adapter import HuggingFaceAdapter
    from modules.mal.local_llama_adapter import OllamaAdapter
    from modules.mal.openai_adapter import OpenAIAdapter
    
    # Tool Components
    from modules.action.executor import ToolExecutor
    from modules.action.tools.registry import ToolRegistry
    
    # Built-in Tools
    from modules.action.tools.builtin_tools.safe_calculator import SafeCalculatorTool
    from modules.action.tools.builtin_tools.weather import WeatherTool
    from modules.action.tools.builtin_tools.web_searcher import WebSearcherTool
    
    # Autograder Tools
    from modules.action.tools.code_execution_tool import CodeExecutionTool
    from modules.action.tools.grading_tool import (GradeCodeFromRubricTool,
                                                    GradeEssayFromRubricTool)
    from modules.action.tools.knowledge_tool import KnowledgeBaseQueryTool
    
    # Perception & Security
    from modules.perception.text_parser import TextParser
    from modules.security.basic_security_manager import BasicSecurityManager

# --- Runtime Lazy Loading Mechanism ---

def __getattr__(name: str):
    """
    Module-level __getattr__ function. This is called by the Python interpreter
    when an attribute (`name`) is accessed from this module but is not found
    in the module's globals. It allows us to intercept the import and load the
    requested component on-demand.
    """
    if name in _LAZY_LOAD_MAP:
        module_path = _LAZY_LOAD_MAP[name]
        try:
            module = importlib.import_module(module_path)
            attribute = getattr(module, name)
            # Cache the loaded attribute in this module's globals for future access.
            globals()[name] = attribute
            return attribute
        except ImportError as e:
            raise ImportError(f"Could not import {name} from {module_path}") from e
    
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    """
    Module-level __dir__ function. This is used by features like `dir()` and
    IDE autocompletion to know what names are available in this module.
    """
    return __all__