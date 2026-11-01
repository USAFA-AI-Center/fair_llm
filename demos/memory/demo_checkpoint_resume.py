# <NOT_REVIEWED>
"""
Bookmark an agent's history with save_state and rewind it with load_state.

Overview:
    A calculator agent answers one question and saves a checkpoint to
    disk, answers a second, rewinds to the checkpoint, then answers a third
    from the rewound history.

Teaches:
    - SimpleAgent.save_state: writes an AgentCheckpoint that records the
        history length, not copies of the messages
    - SimpleAgent.checkpoints: the checkpoints save_state recorded, oldest
        first
    - SimpleAgent.load_state: rewinds the memory to that length; it reads
        the memory's stored_history and writes the kept messages back with
        replace_history
    - AbstractMemory.stored_history: every stored message, in order

You will see:
    The history after each of the three calculator turns, and the
    checkpoint the agent recorded. After the rewind, turn 2's messages
    (7 * 6) are gone and turn 3 continues from turn 1.

Prerequisites:
    - Packages: pip install "fair-llm[local]"
    - Hardware: a GPU with about 16 GB
    - Model: qwen25-7b; set FAIR_LLM_DEMO_MODEL to override

Run:
    python demos/memory/demo_checkpoint_resume.py
"""

import asyncio
import os
import tempfile
from pathlib import Path

from fairlib import (
    ChatModel,
    HuggingFaceAdapter,
    ReActPlanner,
    RoleDefinition,
    SafeCalculatorTool,
    SimpleAgent,
    ToolExecutor,
    ToolRegistry,
    WorkingMemory,
)

MODEL_NAME = os.getenv("FAIR_LLM_DEMO_MODEL", "qwen25-7b")


def print_history(agent: SimpleAgent) -> None:
    history = agent.memory.stored_history()
    print("Message count:", len(history))
    for message in history:
        preview = message.text.replace("\n", " ")[:80]
        print(f"  [{message.role}] {preview}")


async def main() -> None:
    print(f"Loading {MODEL_NAME} via HuggingFaceAdapter...")
    llm = ChatModel(
        HuggingFaceAdapter(MODEL_NAME, do_sample=False), options={"max_tokens": 256}
    )

    registry = ToolRegistry()
    registry.register_tool(SafeCalculatorTool())
    executor = ToolExecutor(registry)
    planner = ReActPlanner(llm, registry)
    planner.prompt_builder.role_definition = RoleDefinition(
        "You are a helpful assistant with a calculator. "
        "Use it for each calculation, then answer concisely."
    )
    agent = SimpleAgent(
        llm=llm,
        planner=planner,
        tool_executor=executor,
        memory=WorkingMemory(),
        max_steps=8,
    )

    # --- Turn 1: establish a baseline conversation ---
    print("\n--- Turn 1: calculator ---")
    first = await agent.arun("Calculate 10 + 5.")
    print("Agent:", first)
    print_history(agent)

    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "agent-checkpoint.json"

        # --- Bookmark history position after turn 1 ---
        checkpoint = agent.save_state(path, metadata={"after": "first-turn"})
        print("\nSaved checkpoint history_length:", checkpoint.history_length)

        # The agent keeps every checkpoint save_state recorded, oldest first.
        print("The agent's checkpoints:")
        for recorded in agent.checkpoints:
            print(
                f"  id={recorded.checkpoint_id} history_length="
                f"{recorded.history_length} metadata={recorded.metadata}"
            )

        # --- Turn 2: history grows beyond the bookmark ---
        print("\n--- Turn 2: calculator (history grows) ---")
        second = await agent.arun("Calculate 7 * 6.")
        print("Agent:", second)
        print_history(agent)

        # --- Rewind: truncate history back to the bookmark ---
        print("\n--- Rewind via load_state() ---")
        restored = agent.load_state(path)
        print("Restored checkpoint:", restored.to_dict())
        print_history(agent)

        # --- Turn 3: continue from rewound position ---
        print("\n--- Turn 3: new question after rewind ---")
        third = await agent.arun("Now calculate 20 / 4.")
        print("Agent:", third)
        print_history(agent)


if __name__ == "__main__":
    asyncio.run(main())
