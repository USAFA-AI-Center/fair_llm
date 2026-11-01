# <NOT_REVIEWED>
"""
An agent's session survives a simulated crash and is recovered from disk.

Overview:
    A calculator agent registered in a SessionRegistry answers one turn, and its
    session is saved still marked running, as a crash would leave it. The
    restarted process opens the store again with an empty registry, finds the
    session by searching the store, and recovers a fresh agent into the
    registry. That agent answers a follow-up that needs the recovered turn.

Teaches:
    - JsonSessionStore: saves session messages and status to disk; its
        recover_interrupted_sessions finds sessions a crash left running, and
        search finds the sessions whose messages or metadata hold a text
    - SessionRegistry: register, persist, recover and unregister agents by
        id; list_active names the agents the registry holds right now
    - SessionStatus: the state a session is saved with
    - stored_history: the memory's stored messages, read after recovery

You will see:
    The live answer (42), the active sessions of each registry, the
    interrupted session id, what a search of the store for the course finds,
    the recovered messages, and the recovered agent's answer to "Add 9 + 1 to
    the previous result", which should be 52.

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
    ChatModel,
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
    llm = ChatModel(
        HuggingFaceAdapter(MODEL_NAME, do_sample=False), options={"max_tokens": 256}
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

        # The live session: register the agent and run one turn.
        print(f"Loading {MODEL_NAME} for the live session...")
        live_agent = build_calculator_agent()
        registry.register("classroom-demo", live_agent)
        print("Active sessions in the live registry:", registry.list_active())
        print("\n--- Live turn ---")
        live_result = await live_agent.arun("Calculate 7 * 6.")
        print("Live result:", live_result)

        # Persist while still marked running - simulates a crash mid-session.
        registry.persist(
            "classroom-demo",
            metadata={"course": "math142", "stage": "pre-crash"},
            status=SessionStatus.RUNNING,
        )

        # A restarted process opens the same directory.
        # Its registry starts empty; only the store remembers the session.
        store = JsonSessionStore(directory)
        registry = SessionRegistry(store)
        print("\nActive sessions after restart:", registry.list_active())
        interrupted = store.recover_interrupted_sessions()
        print("Interrupted sessions:", [r.session_id for r in interrupted])

        # search matches message content and metadata, so the course finds it.
        print('\nSearch the store for "math142":')
        for record in store.search("math142"):
            print(
                f"  {record.session_id}: status={record.status.value} "
                f"metadata={record.metadata}"
            )

        # Recovery: hydrate a brand-new agent from disk.
        print(f"\nLoading {MODEL_NAME} for the recovered session...")
        recovered_agent = build_calculator_agent()
        registry.recover("classroom-demo", recovered_agent)
        print("Active sessions after recover:", registry.list_active())
        print("Recovered messages:")
        for message in recovered_agent.memory.stored_history():
            print(f"  [{message.role}] {message.text}")

        print("\n--- Continued turn on recovered agent ---")
        question = "Add 9 + 1 to the previous result."
        print("You:", question)
        recovered_result = await recovered_agent.arun(question)
        print("Recovered result:", recovered_result)
        print("Expected: 52 (the recovered 42, plus 9 + 1)")

        registry.unregister("classroom-demo")
        print("Active sessions after unregister:", registry.list_active())
        print("Final stored status:", store.load("classroom-demo").status.value)


if __name__ == "__main__":
    asyncio.run(main())
