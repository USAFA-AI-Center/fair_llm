from fair_llm.core.types import Message
from fair_llm.core.interfaces.llm import AbstractChatModel
from fair_llm.core.interfaces.tools import AbstractToolRegistry
from fair_llm.core.interfaces.executor import AbstractActionExecutor
from fair_llm.core.interfaces.memory import AbstractMemory
from fair_llm.core.interfaces.perception import AbstractPerception
from fair_llm.core.interfaces.planner import AbstractPlanner

import json

class SimpleAgent:
    def __init__(self, llm: AbstractChatModel, tool_registry: AbstractToolRegistry,
                 action_executor: AbstractActionExecutor, memory: AbstractMemory,
                 perception: AbstractPerception = None, planner: AbstractPlanner = None):
        self.llm = llm
        self.tool_registry = tool_registry
        self.action_executor = action_executor
        self.memory = memory
        self.perception = perception
        self.planner = planner
        self.history = []

    async def arun(self, user_input: str):
        # Process perception
        if self.perception:
            user_input = await self.perception.aprocess_input(user_input)

        user_msg = Message(role="user", content=user_input)
        self.history.append(user_msg)
        await self.memory.aadd_message(user_msg)

        # Add tool schemas if supported
        llm_kwargs = {}
        if self.llm.get_model_capabilities().get("function_calling"):
            tool_schemas = self.tool_registry.get_tool_schemas()
            if tool_schemas:
                llm_kwargs["tools"] = tool_schemas
                llm_kwargs["tool_choice"] = "auto"

        response = await self.llm.ainvoke(self.history, **llm_kwargs)
        self.history.append(response)
        await self.memory.aadd_message(response)

        # Handle tool calls
        if getattr(response, "tool_calls", None):
            for tool_call in response.tool_calls:
                tool_name = tool_call["function"]["name"]
                args = json.loads(tool_call["function"]["arguments"])
                result = await self.action_executor.aexecute_tool(tool_name, args, self.tool_registry)
                self.history.append(Message(role="tool", content=str(result), name=tool_name))
                await self.memory.aadd_message(self.history[-1])

        return response.content or "No content."