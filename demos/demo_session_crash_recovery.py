"""Demo: per-session registry + JSON session-store crash recovery.

Run with:
    PYTHONPATH=. python demos/demo_session_crash_recovery.py
"""

import asyncio
import tempfile

from demo_agentic_support import ScriptedChatModel, build_agent, react_json
from fairlib import JsonSessionStore, SafeCalculatorTool, SessionRegistry, SessionStatus


async def main() -> None:
    with tempfile.TemporaryDirectory() as directory:
        store = JsonSessionStore(directory)
        registry = SessionRegistry(store)

        live_llm = ScriptedChatModel(
            [
                react_json("safe_calculator", "7 * 6", "Use the calculator before persisting the active session."),
                react_json("final_answer", "7 * 6 = 42.", "The observation answers the first session turn."),
            ]
        )
        live_agent = build_agent(live_llm, [SafeCalculatorTool()])
        registry.register("classroom-demo", live_agent)
        print("Live result:", await live_agent.arun("Calculate 7 * 6."))

        # Simulate a process crash by persisting the agent while it is still marked running.
        registry.persist(
            "classroom-demo",
            metadata={"course": "math142", "stage": "pre-crash"},
            status=SessionStatus.RUNNING,
        )
        interrupted = store.recover_interrupted_sessions()
        print("Interrupted sessions after restart:", [record.session_id for record in interrupted])

        recovered_llm = ScriptedChatModel(
            [
                react_json("safe_calculator", "9 + 1", "Continue after recovery with a new calculation."),
                react_json("final_answer", "9 + 1 = 10.", "The recovered agent has the observation for the new turn."),
            ]
        )
        recovered_agent = build_agent(recovered_llm, [SafeCalculatorTool()])
        registry.recover("classroom-demo", recovered_agent)
        print("Recovered message count:", len(recovered_agent.memory.history))
        print("Recovered result:", await recovered_agent.arun("Continue with 9 + 1."))
        registry.unregister("classroom-demo")
        print("Final stored status:", store.load("classroom-demo").status.value)


if __name__ == "__main__":
    asyncio.run(main())
