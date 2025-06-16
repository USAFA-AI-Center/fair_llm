import abc
from typing import Any, Dict
from fair_llm.core.interfaces.tools import AbstractToolRegistry

class AbstractActionExecutor(abc.ABC):
    @abc.abstractmethod
    def execute_tool(self, tool_name: str, tool_args: Dict[str, Any], tool_registry: AbstractToolRegistry) -> Any: ...
    @abc.abstractmethod
    async def aexecute_tool(self, tool_name: str, tool_args: Dict[str, Any], tool_registry: AbstractToolRegistry) -> Any: ...