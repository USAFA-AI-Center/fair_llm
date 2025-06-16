from action.tools.base import Tool


class ActionExecutor:
    def __init__(self):
        pass  # add logging, sandboxing later

    def execute(self, tool: Tool, input: str) -> str:
        try:
            return tool.func(input)
        except Exception as e:
            return f"Tool execution failed: {str(e)}"

# MODULE GOAL: execute actions decided upon by reasoning module. eg. invoking registered tools/functions or
# interacting with external environments or APIs

# TODO::DESIGN::
#   tool dispatcher: receives an action request [look at tools/registry.py very simple example of this]
#   tool execution env: need to create, a secure env for executing tool code [security module connection here]
#   Output parser: parse tool outputs into standardized format to be consumed by reasoning module or others

# TODO::COMPONENTS::
#   tool registry: central repository for discovering and managing available tools
#       include -> definitions, schemas, access permissions
#   Function calling mechanisms: interfaces with the MAL if the LLM is responsible for generating tool calls,
#       or directly invokes tols if plan-driven
#   Standardized Tool in/out schemas: enforcing clear contracts for how tools receive data and return results
