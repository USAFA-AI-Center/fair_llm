# action/executor.py

from typing import Optional
from core.interfaces.executor import AbstractToolExecutor
from core.interfaces.tools import AbstractToolRegistry, AbstractTool
from core.interfaces.security import AbstractSecurityManager

class ToolExecutor(AbstractToolExecutor):
    """
    Executes a tool from the registry.
    """
    def __init__(self, tool_registry: AbstractToolRegistry, security_manager: Optional[AbstractSecurityManager] = None):
        """
        Initializes the ToolExecutor.

        Args:
            tool_registry: The registry containing available tools.
            security_manager: An optional security manager to validate inputs/outputs.
        """
        self.tool_registry = tool_registry
        self.security_manager = security_manager

    def execute(self, tool_name: str, tool_input: str) -> str:
        """
        Executes the specified tool with the given input.

        Args:
            tool_name: The name of the tool to execute.
            tool_input: The input string for the tool.

        Returns:
            The result of the tool execution as a string.
        """
        tool = self.tool_registry.get_tool(tool_name)
        if not tool:
            return f"Error: Tool '{tool_name}' not found."

        # Security Validation Step
        if self.security_manager:
            if not self.security_manager.validate_input(tool_input):
                return f"Error: Input validation failed for tool '{tool_name}'. Execution halted."
            
            # Here you could add sandboxing logic
            # For example: result = self.security_manager.run_in_sandbox(tool.use, tool_input)
            # For now, we call the tool directly after validation.
            
        try:
            result = tool.use(tool_input)
            
            # Optional: validate output as well
            # if self.security_manager and not self.security_manager.validate_output(result):
            #     return "Error: Tool output validation failed."

        except Exception as e:
            return f"Error executing tool '{tool_name}': {e}"

        return str(result)