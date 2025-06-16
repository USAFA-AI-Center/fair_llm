from fair_llm.core.interfaces.planner import AbstractPlanner
from fair_llm.core.interfaces.tools import Tool
from typing import List, Optional

class ReActPlanner(AbstractPlanner):
    def plan(self, goal: str, available_tools: List[Tool], current_state: Optional[str] = None) -> List[str]:
        # For simplicity, just call all tools sequentially with empty args
        return [tool.name for tool in available_tools]

    async def aplan(self, goal: str, available_tools: List[Tool], current_state: Optional[str] = None) -> List[str]:
        return self.plan(goal, available_tools, current_state)