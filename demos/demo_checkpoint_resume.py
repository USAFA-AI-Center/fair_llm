"""Demo: checkpoint and resume by truncating message history."""

import tempfile
from pathlib import Path

from fairlib.core.message import Message
from fairlib.modules.agent.simple_agent import SimpleAgent
from fairlib.modules.memory.base import WorkingMemory


class DemoPlanner:
    async def aplan(self, history, current_request):
        return None

    def format_turn_for_memory(self, item):
        return Message(role="assistant", content=repr(item))


class DemoExecutor:
    pass


class DemoLLM:
    pass


agent = SimpleAgent(DemoLLM(), DemoPlanner(), DemoExecutor(), WorkingMemory())
agent.memory.add_message(Message(role="user", content="before checkpoint"))
with tempfile.TemporaryDirectory() as d:
    path = Path(d) / "checkpoint.json"
    checkpoint = agent.save_state(path, metadata={"demo": "checkpoint"})
    agent.memory.add_message(Message(role="assistant", content="after checkpoint"))
    print("Before rewind:", [m.content for m in agent.memory.history])
    agent.load_state(path)
    print("Checkpoint:", checkpoint.to_dict())
    print("After rewind:", [m.content for m in agent.memory.history])
