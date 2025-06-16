"""
Abstract interface for memory modules.
"""
from abc import ABC, abstractmethod
from typing import List

from core.message import Message


class AbstractMemory(ABC):
    @abstractmethod
    def add_message(self, message: Message):
        pass

    @abstractmethod
    def get_history(self) -> List[Message]:
        pass

# MODULE GOAL: manage both short-term and long-term memory for agents

# TODO::DESIGN::
#   Abstract Memory interfaces: shortTermMemoryStore and longTermMemoryStore
#   Pluggable Backends: different storage solutions to be used for long-term memory
#       eg. Chrome, Pinecone, Milvus, key-value stores [Redis], relational databases
#       implementation choice dependent upon type of memory and access patterns

# TODO::COMPONENTS::
#   Context window manager: manages information passed to the LLM within context window constraints
#   Conversation history manager: Stores and retrieves transcripts of interactions
#   Vector Store Interface: standardized way to interact with vector databases [embedding retrieval]
#   Summarization Capabilities: condense long conversation histories or large documents to fit context windows or for
#       efficient long term storage
#   Memory Decay/Forgetting Mechanisms: strategies to manage the relevance and volume of stored information over time

# EXAMPLES: LangChain, AutoGen, and CrewAI all incorporate these features
