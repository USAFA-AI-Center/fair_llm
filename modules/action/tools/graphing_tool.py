# modules/action/tools/knowledge_tool.py
import logging
from fairlib import AbstractTool, SimpleRetriever

# Configure a logger for this specific module
logger = logging.getLogger(__name__)

class GraphingTool(AbstractTool):
    # The name the agent will use to call this tool.
    name = "graphing_tool"
    # The description helps the agent's planner understand when to use this tool.
    description = "Injests data. Generates python graphing code. Saves the graph."
    
    def __init__(self,):
        return
    
    def use(self, tool_input: str) -> str:
        return ""