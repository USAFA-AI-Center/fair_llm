import abc
from typing import Any, Callable, Optional, Dict, List

class Tool:
    def __init__(self, name: str, description: str, func: Callable, input_schema: Optional[Dict] = None):
        self.name = name
        self.description = description
        self.func = func
        self.input_schema = input_schema

    def execute(self, **kwargs: Any) -> Any:
        return self.func(**kwargs)

    def get_schema(self) -> Dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.input_schema or {"type": "object", "properties": {}}
            }
        }

class AbstractToolRegistry(abc.ABC):
    @abc.abstractmethod
    def register_tool(self, tool: Tool): pass

    @abc.abstractmethod
    def get_tool(self, name: str) -> Optional[Tool]: pass

    @abc.abstractmethod
    def get_all_tools(self) -> List[Tool]: pass

    @abc.abstractmethod
    def get_tool_schemas(self) -> List[Dict]: pass
