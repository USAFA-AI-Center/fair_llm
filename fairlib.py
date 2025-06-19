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

**New in this version: On-Demand (Lazy) Loading**

This module has been optimized for performance and efficiency using a technique
called lazy loading. Instead of loading every single component into memory when
the framework is imported, modules are now loaded **on-demand** the first time
they are requested by your code.

For example, when you write:
`from fairlib import OpenAIAdapter`

The `OpenAIAdapter` class and its underlying module (`modules.mal.openai_adapter`)
are only loaded into memory at that moment. This results in:
  - **Faster Startup Times:** Your application starts quicker because it's not
    pre-loading components it may not need.
  - **Lower Memory Usage:** Only the components you use consume memory.
  - **Cleaner Dependencies:** You don't need to have every optional library
    (like `anthropic` or `torch`) installed just to use a basic component.

This is achieved using Python's `__getattr__` and `__dir__` module-level
functions, which dynamically handle imports when they are called.

================================================================================
"""
import importlib

# --- Eagerly Loaded Components ---
# These are small, fundamental components that are loaded immediately because
# they are almost always needed and have no heavy dependencies.
from core.config import settings
from core.types import Document, FinalGrade, GradingCriterion
from core.message import Message, Thought, Action, Observation, FinalAnswer

# --- Lazy Loading Configuration ---
# This dictionary maps the names of the components that can be imported from
# `fairlib` to the full path of the module where they are defined. This is the

# heart of the lazy loading mechanism.
_LAZY_LOAD_MAP = {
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
    "ManagerPlanner": "modules.agent.multi_agent_runner",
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
    "FinalGrade",
    "GradingCriterion",
    "Message",
    "Thought",
    "Action",
    "Observation",
    "FinalAnswer",
    # Lazily loaded components (from the map keys)
    *_LAZY_LOAD_MAP.keys(),
]


def __getattr__(name: str):
    """
    Module-level __getattr__ function. This is called by the Python interpreter
    when an attribute (`name`) is accessed from this module but is not found
    in the module's globals. It allows us to intercept the import and load the
    requested component on-demand.
    """
    # Check if the requested name is in our lazy-load map.
    if name in _LAZY_LOAD_MAP:
        # If it is, get the full module path.
        module_path = _LAZY_LOAD_MAP[name]
        try:
            # Use `importlib` to dynamically import the module.
            module = importlib.import_module(module_path)
            # Get the desired class or function from the now-loaded module.
            attribute = getattr(module, name)
            # IMPORTANT: Cache the loaded attribute in this module's globals.
            # The next time this attribute is accessed, it will be found directly,
            # and __getattr__ will not be called again for it.
            globals()[name] = attribute
            # Return the loaded attribute to the caller.
            return attribute
        except ImportError as e:
            raise ImportError(f"Could not import {name} from {module_path}") from e
    
    # If the name is not in our map, raise the standard AttributeError.
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    """
    Module-level __dir__ function. This is used by features like `dir()` and
    IDE autocompletion to know what names are available in this module.
    We return the list of all public components.
    """
    return __all__
