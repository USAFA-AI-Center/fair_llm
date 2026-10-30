# <NOT_REVIEWED>
"""
An agent's session survives a simulated crash and is recovered from disk.

Overview:
    A calculator agent registered in a SessionRegistry answers one turn, and its
    session is saved still marked running, as a crash would leave it. A fresh
    agent is recovered from the store and answers a follow-up that needs the
    recovered turn.

Teaches:
    - JsonSessionStore: saves session messages and status to disk; its
        recover_interrupted_sessions finds sessions a crash left running
    - SessionRegistry: register, persist, recover and unregister agents by id
    - SessionStatus: the state a session is saved with

You will see:
    The live answer (42), the interrupted session id, the recovered message
    count, and the recovered agent's answer to "Add 9 + 1 to the previous
    result", which should be 52.

Prerequisites:
    - Packages: pip install "fair-llm[local]"
    - Hardware: a GPU with about 32 GB (the model is loaded twice)
    - Model: qwen25-7b; set FAIR_LLM_DEMO_MODEL to override

Run:
    python demos/persistence/demo_session_crash_recovery.py
"""

import asyncio
import os
import tempfile

from fairlib import (
    HuggingFaceAdapter,
    JsonSessionStore,
    ReActPlanner,
    RoleDefinition,
    SafeCalculatorTool,
    SessionRegistry,
    SessionStatus,
    SimpleAgent,
    ToolCallPostEvent,
    ToolExecutor,
    ToolRegistry,
    WorkingMemory,
)

MODEL_NAME = os.getenv("FAIR_LLM_DEMO_MODEL", "qwen25-7b")


def show_tool_call(event: ToolCallPostEvent) -> None:
    """Print each calculator call, so the arithmetic behind an answer is visible."""
    print(f"  [{event.tool_name}] {event.tool_input!r} -> {event.observation}")


def build_calculator_agent() -> SimpleAgent:
    """Assemble a small calculator agent used for both live and recovered runs."""
    llm = HuggingFaceAdapter(
        MODEL_NAME, options={"max_tokens": 256, "do_sample": False}
    )
    registry = ToolRegistry()
    registry.register_tool(SafeCalculatorTool())
    executor = ToolExecutor(registry)
    planner = ReActPlanner(llm, registry)
    planner.prompt_builder.role_definition = RoleDefinition(
        "You are a helpful calculator assistant. Use safe_calculator for math."
    )
    agent = SimpleAgent(
        llm=llm,
        planner=planner,
        tool_executor=executor,
        memory=WorkingMemory(),
        max_steps=6,
    )
    agent.events.subscribe(ToolCallPostEvent, show_tool_call)
    return agent


async def main() -> None:
    with tempfile.TemporaryDirectory() as directory:
        store = JsonSessionStore(directory)
        registry = SessionRegistry(store)

        # --- Live session: register agent and run one turn ---
        print(f"Loading {MODEL_NAME} for the live session...")
        live_agent = build_calculator_agent()
        registry.register("classroom-demo", live_agent)
        print("\n--- Live turn ---")
        live_result = await live_agent.arun("Calculate 7 * 6.")
        print("Live result:", live_result)

        # Persist while still marked running - simulates a crash mid-session.
        registry.persist(
            "classroom-demo",
            metadata={"course": "math142", "stage": "pre-crash"},
            status=SessionStatus.RUNNING,
        )
        interrupted = store.recover_interrupted_sessions()
        print(
            "\nInterrupted sessions after restart:", [r.session_id for r in interrupted]
        )

        # --- Recovery: hydrate a brand-new agent from disk ---
        print(f"\nLoading {MODEL_NAME} for the recovered session...")
        recovered_agent = build_calculator_agent()
        registry.recover("classroom-demo", recovered_agent)
        print("Recovered message count:", len(recovered_agent.memory.history))

        print("\n--- Continued turn on recovered agent ---")
        question = "Add 9 + 1 to the previous result."
        print("You:", question)
        recovered_result = await recovered_agent.arun(question)
        print("Recovered result:", recovered_result)
        print("Expected: 52 (the recovered 42, plus 9 + 1)")

        registry.unregister("classroom-demo")
        print("Final stored status:", store.load("classroom-demo").status.value)


if __name__ == "__main__":
    asyncio.run(main())
