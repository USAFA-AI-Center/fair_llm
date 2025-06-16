"""
FAIR-LLM Runtime Demo
---------------------
This script sets up and runs a simple interactive agent using the FAIR-LLM framework.
It includes basic preprocessing, tool use, planning, and a dummy memory and chat model.
"""

import asyncio
from fair_llm.api import *


# A minimal executor that looks up and runs tools from the registry
class DirectActionExecutor(AbstractActionExecutor):
    def execute_tool(self, tool_name, tool_args, tool_registry):
        tool = tool_registry.get_tool(tool_name)
        return tool.execute(**tool_args) if tool else f"Tool '{tool_name}' not found."

    async def aexecute_tool(self, tool_name, tool_args, tool_registry):
        return self.execute_tool(tool_name, tool_args, tool_registry)


async def run_demo():
    # Initialize supporting components
    embedder = DummyEmbedder()
    vector_store = InMemoryVectorStore()
    retriever = SimpleRetriever(embedder, vector_store)

    # Tool setup: register calculator
    tool_registry = InMemoryToolRegistry()
    tool_registry.register_tool(calculator)

    # Planner and perception setup
    planner = ReActPlanner()
    perception = EchoPreprocessor()
    executor = DirectActionExecutor()
    llm = DummyChatModel()  # Replace with HFChatModel for real LLM

    # In-memory message history
    class DummyMemory:
        history = []
        async def aadd_message(self, msg): self.history.append(msg)
        async def aget_messages(self, limit=None): return self.history[-limit:] if limit else self.history
        async def aclear(self): self.history = []

    memory = DummyMemory()

    # Initialize the agent
    agent = SimpleAgent(
        llm=llm,
        tool_registry=tool_registry,
        action_executor=executor,
        memory=memory,
        perception=perception,
        planner=planner
    )

    # Run the chat loop
    print("🔧 FAIR-LLM Runtime Demo")
    print("Type 'exit' to quit.")
    while True:
        user_input = input("You: ")
        if user_input.lower() in {"exit", "quit"}:
            break
        response = await agent.arun(user_input)
        print(f"🤖 Agent: {response}")

if __name__ == "__main__":
    asyncio.run(run_demo())