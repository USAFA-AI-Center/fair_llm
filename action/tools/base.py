"""
Defines the base Tool class and abstract registry interface.
"""
from abc import ABC, abstractmethod
from typing import Any, Callable, Dict, List, Optional


class Tool:
    def __init__(self, name: str, description: str, func: Callable):
        self.name = name
        self.description = description
        self.func = func

    def execute(self, **kwargs: Any) -> str:
        return self.func(**kwargs)


class AbstractToolRegistry(ABC):
    @abstractmethod
    def get_tool_schemas(self) -> List[Dict]:
        pass

    @abstractmethod
    def get_tool(self, name: str) -> Optional[Tool]:
        pass
