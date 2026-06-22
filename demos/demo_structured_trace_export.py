"""Demo: structured trace export.

Run with:
    PYTHONPATH=. python demos/demo_structured_trace_export.py
"""

import asyncio

from fairlib.core.message import Action, FinalAnswer, Message, Thought
from fairlib.modules.agent.simple_agent import SimpleAgent
from fairlib.modules.memory.base import WorkingMemory


class DemoPlanner:
    def __init__(self):
        self.calls = 0

    async def aplan(self, history, current_request):
        self.calls += 1
        if self.calls == 1:
            return Thought("Look up the fact."), Action("lookup", "FAIR")
        return FinalAnswer("FAIR trace export worked.")

    def format_turn_for_memory(self, item):
        return Message(role="assistant", content=getattr(item, "text", repr(item)))


class DemoExecutor:
    async def aexecute(self, tool_name, tool_input):
        return f"{tool_name}({tool_input}) -> observed"


class DemoLLM:
    pass


async def main():
    agent = SimpleAgent(
        llm=DemoLLM(),
        planner=DemoPlanner(),
        tool_executor=DemoExecutor(),
        memory=WorkingMemory(),
        max_steps=3,
    )
    trace = await agent.arun_with_trace("Show me the run trace.")
    print(trace.to_dict())


if __name__ == "__main__":
    asyncio.run(main())
