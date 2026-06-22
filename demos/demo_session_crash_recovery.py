"""Demo: per-session registry + JSON session store crash recovery."""

import tempfile

from fairlib.core.message import Message
from fairlib.core.session import JsonSessionStore, SessionRegistry, SessionStatus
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


def make_agent():
    return SimpleAgent(DemoLLM(), DemoPlanner(), DemoExecutor(), WorkingMemory())


with tempfile.TemporaryDirectory() as d:
    store = JsonSessionStore(d)
    registry = SessionRegistry(store)

    live = make_agent()
    live.memory.add_message(Message(role="user", content="state before crash"))
    registry.register("classroom-demo", live)
    registry.persist("classroom-demo", status=SessionStatus.RUNNING)

    interrupted = store.recover_interrupted_sessions()
    print("interrupted sessions:", [r.session_id for r in interrupted])

    recovered = make_agent()
    registry.recover("classroom-demo", recovered)
    print([m.content for m in recovered.memory.history])
