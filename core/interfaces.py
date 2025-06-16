"""
Base interfaces for all pluggable modules in the system.
"""
from abc import ABC, abstractmethod
from typing import List, Dict, Any

from core.message import Message


class AbstractChatModel(ABC):
    @abstractmethod
    def invoke(self, messages: List[Message], **kwargs) -> Message:
        pass


class AbstractToolRegistry(ABC):
    @abstractmethod
    def get_tool_schemas(self) -> List[Dict]:
        pass


class AbstractActionExecutor(ABC):
    @abstractmethod
    def execute_tool(self, name: str, args: Dict[str, Any]) -> str:
        pass


class AbstractMemory(ABC):
    @abstractmethod
    def add_message(self, message: Message):
        pass

    @abstractmethod
    def get_history(self) -> List[Message]:
        pass
