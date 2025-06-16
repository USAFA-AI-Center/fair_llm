from fair_llm.core.interfaces.tools import Tool, AbstractToolRegistry

class InMemoryToolRegistry(AbstractToolRegistry):
    def __init__(self):
        self._tools = {}

    def register_tool(self, tool: Tool):
        self._tools[tool.name] = tool

    def get_tool(self, name: str):
        return self._tools.get(name)

    def get_all_tools(self):
        return list(self._tools.values())

    def get_tool_schemas(self):
        return [tool.get_schema() for tool in self._tools.values()]