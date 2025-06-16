import abc
from typing import Any, List, Optional
from fair_llm.core.interfaces.tools import Tool

class AbstractPlanner(abc.ABC):
    @abc.abstractmethod
    def plan(self, goal: str, available_tools: List[Tool], current_state: Optional[Any] = None) -> List[str]: ...
    @abc.abstractmethod
    async def aplan(self, goal: str, available_tools: List[Tool], current_state: Optional[Any] = None) -> List[str]: ...