# <NOT_REVIEWED>
"""
A session a crash interrupted is recovered from its store by a later process.

Overview:
    A calculator agent runs on a SessionLog opened over a SqliteSessionStore,
    so every record it appends is on disk before the run goes on. The run is
    cancelled once the store holds its first step, the way a host dies: the
    log ends with the session still marked running. A later process opens a
    new store object over the same file, finds the session through a
    SessionRegistry and marks it interrupted, tags it with its course, finds
    it by search, builds a new agent over the same log and asks a follow-up
    that needs the interrupted turn's result.

Teaches:
    - SqliteSessionStore and SessionLog.open: a log over a store writes the
        store first on every append, so a crash loses nothing appended
    - SimpleAgent(session_log=): the agent takes the opened log as its own
    - SessionRegistry: recover_interrupted marks each session a dead run
        left running and returns its id; status reads where a session
        stands; annotate tags a session with metadata, which search reads
    - AbstractSessionStore.search: the sessions whose turns or metadata hold
        a text
    - agent.transcript.messages: the view a new agent reads from the log

You will see:
    The calculator call the first run made before it died, the recovered
    session id, the status words interrupted and completed, the search hit,
    the messages the new agent reads, and its answer to "Add 9 + 1 to the
    previous result", which should be 52.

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
from pathlib import Path

from fairlib import (
    ChatModel,
    Commit,
    HuggingFaceAdapter,
    ReActPlanner,
    RoleDefinition,
    SafeCalculatorTool,
    SessionLog,
    SessionRegistry,
    SimpleAgent,
    SqliteSessionStore,
    ToolCallPostEvent,
    ToolExecutor,
    ToolRegistry,
    WorkingMemory,
)

MODEL_NAME = os.getenv("FAIR_LLM_DEMO_MODEL", "qwen25-7b")
SESSION_ID = "classroom-demo"


def show_tool_call(event: ToolCallPostEvent) -> None:
    """Print each calculator call, so the arithmetic behind an answer is visible."""
    print(f"  [{event.tool_name}] {event.tool_input!r} -> {event.observation}")


def build_calculator_agent(session_log: SessionLog) -> SimpleAgent:
    """Assemble a small calculator agent on the log it is given."""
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
        session_log=session_log,
    )
    agent.events.subscribe(ToolCallPostEvent, show_tool_call)
    return agent


async def main() -> None:
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "sessions.sqlite"

        # The first process: an agent on a log opened over the store.
        print(f"Loading {MODEL_NAME} for the first process...")
        store = SqliteSessionStore(path)
        agent = build_calculator_agent(await SessionLog.open(store, SESSION_ID))
        print("\n--- First process ---")
        run = asyncio.create_task(agent.arun("Calculate 7 * 6."))

        # Every append reaches the store before the run goes on. Stop the run
        # once the store holds its first step, the calculator call and its
        # result, the way a host dies mid-run: nothing marks the session's end.
        while not run.done():
            await asyncio.sleep(0.1)
            records = await store.read(SESSION_ID)
            if any(isinstance(r, Commit) and r.kind == "step" for r in records):
                run.cancel()
                break
        try:
            answer = await run
        except asyncio.CancelledError:
            print("The first process died mid-run.")
        else:
            print("The run ended before it could be interrupted:", answer)

        # A later process: a new store object over the same file, and no agent.
        store = SqliteSessionStore(path)
        registry = SessionRegistry(store)
        print("\n--- Later process ---")
        recovered = await registry.recover_interrupted()
        print("Sessions a dead run left running:", recovered)
        print("Status:", (await registry.status(SESSION_ID)).value)
        await registry.annotate(SESSION_ID, {"course": "math142"})
        found = await store.search("math142")
        print('Sessions whose turns or metadata hold "math142":', found)

        # A new agent over the same log reads what the dead run left.
        print(f"\nLoading {MODEL_NAME} for the later process...")
        agent = build_calculator_agent(await SessionLog.open(store, SESSION_ID))
        print("Messages the new agent reads from the log:")
        for message in agent.transcript.messages:
            print(f"  [{message.role}] {message.text}")

        print("\n--- Continued turn ---")
        question = "Add 9 + 1 to the previous result."
        print("You:", question)
        answer = await agent.arun(question)
        print("Agent:", answer)
        print("Expected: 52 (the interrupted turn's 42, plus 9 + 1)")
        print("Final status:", (await registry.status(SESSION_ID)).value)


if __name__ == "__main__":
    asyncio.run(main())
