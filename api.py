# FAIR-LLM API Aggregator
# -----------------------
# This module centralizes imports of commonly used classes, tools, and types
# so downstream users can simplify their code via `from fair_llm.api import *`

from fair_llm.modules.agent.simple_agent import SimpleAgent
from fair_llm.modules.action.tool_registry import InMemoryToolRegistry
from fair_llm.modules.action.calculator import calculator
from fair_llm.modules.memory.vector_store import InMemoryVectorStore
from fair_llm.modules.memory.embedder import DummyEmbedder
from fair_llm.modules.memory.retriever import SimpleRetriever
from fair_llm.modules.perception.echo_preprocessor import EchoPreprocessor
from fair_llm.modules.planning.react_planner import ReActPlanner
from fair_llm.modules.mal.dummy_model import DummyChatModel
from fair_llm.core.types import Message
from fair_llm.core.interfaces.executor import AbstractActionExecutor

__all__ = [
    "SimpleAgent",
    "InMemoryToolRegistry",
    "calculator",
    "InMemoryVectorStore",
    "DummyEmbedder",
    "SimpleRetriever",
    "EchoPreprocessor",
    "ReActPlanner",
    "DummyChatModel",
    "Message",
    "AbstractActionExecutor"
]