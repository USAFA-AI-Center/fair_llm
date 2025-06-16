from core.message import Message


class BaseAgent:
    def __init__(self, agent_id, llm, tool_registry, action_executor, memory, messenger=None):
        self.agent_id = agent_id
        self.llm = llm
        self.tool_registry = tool_registry
        self.action_executor = action_executor
        self.memory = memory
        self.messenger = messenger

    def run(self, user_input: str) -> str:
        messages = self.memory.get_context() + [Message(role="user", content=user_input)]

        print(f"[{self.agent_id} | Model: {self.llm.__class__.__name__}] Running query...")
        assistant_response = self.llm.invoke(messages)

        self.memory.append(Message(role="user", content=user_input))
        self.memory.append(assistant_response)

        if self.messenger:
            self.messenger.publish(
                sender=self.agent_id,
                content=assistant_response.content
            )

        for name, tool in self.tool_registry.tools.items():
            if name in assistant_response.content.lower():
                result = self.action_executor.execute(tool, input=user_input)
                return f"Tool used: {name}\nResult: {result}"

        return assistant_response.content
