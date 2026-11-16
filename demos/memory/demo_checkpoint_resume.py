# <REVIEWED_APPROVED>
# demos/memory/demo_checkpoint_resume.py
"""
Bookmark an agent's session with position and return to it with rewind.

Overview:
    A calculator agent answers one question. The log's position after that
    turn is the bookmark. The agent answers a second question, the log is
    rewound to the bookmark, and a third question is answered from the
    rewound view, as if the second turn had never happened.

Teaches:
    - SessionLog.position: the position the next record takes, held by the
        caller as the bookmark; reading it writes nothing
    - SessionLog.rewind(position): appends a Rewound record that returns the
        view to where it stood at that position; the records of the turns it
        leaves behind stay in the log
    - agent.transcript.messages: the view the model reads, after each turn
        and after the rewind
    - agent.session_log.records: every record, the Rewound among them

You will see:
    The messages after each of the three calculator turns and after the
    rewind. After the rewind, turn 2's messages (7 * 6) are out of the view
    and turn 3 continues from turn 1: four messages, then eight. Turn 3's last
    result is turn 1's 15, so it answers 30.

Prerequisites:
    - Packages: pip install "fair-llm[local]"
    - Hardware: a GPU with about 16 GB
    - Model: qwen25-7b; set FAIR_LLM_DEMO_MODEL to override

Run:
    python demos/memory/demo_checkpoint_resume.py
"""

import asyncio
import os

from fairlib import (
    ChatModel,
    HuggingFaceAdapter,
    ReActPlanner,
    RoleDefinition,
    SimpleAgent,
    SimpleCalculatorTool,
    ToolExecutor,
    ToolRegistry,
)

MODEL_NAME = os.getenv("FAIR_LLM_DEMO_MODEL", "qwen25-7b")


def show_messages(agent: SimpleAgent) -> None:
    messages = agent.transcript.messages
    print("Message count:", len(messages))
    for message in messages:
        text = message.text.replace("\n", " ")
        print(f"  [{message.role}] {text}")


async def main() -> None:
    print(f"Loading {MODEL_NAME} via HuggingFaceAdapter...")
    llm = ChatModel(
        HuggingFaceAdapter(MODEL_NAME, do_sample=False), options={"max_tokens": 256}
    )

    registry = ToolRegistry()
    registry.register_tool(SimpleCalculatorTool())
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
        max_steps=8,
    )

    # Turn 1: establish a baseline conversation
    print("\n--- Turn 1: Calculate 10 + 5. ---")
    first = await agent.arun("Calculate 10 + 5.")
    print("Agent:", first)
    show_messages(agent)

    # The bookmark: the position the next record takes
    position = agent.session_log.position
    print("\nBookmark: position", position)

    # Turn 2: the view grows past the bookmark
    print("\n--- Turn 2: Calculate 7 * 6. (the view grows) ---")
    second = await agent.arun("Calculate 7 * 6.")
    print("Agent:", second)
    show_messages(agent)

    # Rewind: return the view to the bookmark
    print("\n--- Rewind to the bookmark ---")
    await agent.session_log.rewind(position)
    show_messages(agent)
    print(f"The log keeps all {len(agent.session_log.records)} records; the last:")
    print(" ", agent.session_log.records[-1])

    # Turn 3: continue from the rewound view
    print("\n--- Turn 3: Now multiply the last result by 2. ---")
    third = await agent.arun("Now multiply the last result by 2.")
    print("Agent:", third)
    show_messages(agent)


if __name__ == "__main__":
    asyncio.run(main())
