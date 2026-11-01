# <NOT_REVIEWED>
"""
Write your own memory by implementing AbstractMemory, then hand it to an agent.

Overview:
    The demo writes FileMemory, which keeps a conversation in a JSON Lines
    file, one message per line, and shows the model only the newest three
    messages. A first agent answers a calculator question and saves a
    checkpoint. A second agent, built later over the same file, answers a
    follow-up from what the file holds, then rewinds to the first agent's
    checkpoint.

Teaches:
    - AbstractMemory: add_message, get_history and clear, the three methods
        every memory implements
    - current_request_index: the request of the turn in progress, which a
        memory that bounds its history keeps at its place
    - stored_history and replace_history: the whole stored list, which
        save_state and load_state read and rewrite; get_history is only the
        model's view of it
    - SimpleAgent(memory=): the seam a memory is passed to

You will see:
    The file after the first turn, then the second agent's answer to a
    follow-up that only makes sense with the first turn in hand. The file
    then holds both turns while the model's view holds three messages, and
    the second turn's request still heads that view after newer messages
    pushed it out of the window. The rewind leaves the file at the first
    turn, and clear empties it.

Prerequisites:
    - Packages: pip install "fair-llm[local]"
    - Hardware: a GPU with about 16 GB
    - Model: qwen25-7b; set FAIR_LLM_DEMO_MODEL to override

Run:
    python demos/memory/demo_custom_memory.py
"""

import asyncio
import json
import os
import tempfile
from pathlib import Path
from typing import List, Sequence

from fairlib import (
    AbstractChatModel,
    AbstractMemory,
    ChatModel,
    ConfigurationError,
    HuggingFaceAdapter,
    Message,
    ReActPlanner,
    RoleDefinition,
    SafeCalculatorTool,
    SimpleAgent,
    ToolExecutor,
    ToolRegistry,
    current_request_index,
)

MODEL_NAME = os.getenv("FAIR_LLM_DEMO_MODEL", "qwen25-7b")

FIRST_QUESTION = "What is 12 * 15?"
FOLLOW_UP = "Add 100 to that result."


class FileMemory(AbstractMemory):
    """A conversation kept in a JSON Lines file, so any agent built over it reads it back.

    The file stores every message. The model reads only the newest window
    messages, so this memory bounds its history and keeps the current
    request, as AbstractMemory states for every memory that does.
    """

    def __init__(self, path: Path, window: int = 3) -> None:
        self.path = path
        self.window = window
        self.path.touch()

    def add_message(self, message: Message) -> None:
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(message.to_dict()) + "\n")

    def get_history(self) -> List[Message]:
        # The newest messages, but never without the request of the turn in
        # progress: the planner reads the history to find what it is
        # answering. current_request_index names that message the same way
        # for every memory, skipping the user-role messages fairlib writes
        # itself, such as a tool observation.
        stored = self.stored_history()
        start = max(len(stored) - self.window, 0)
        request_at = current_request_index(stored)
        if request_at is None or request_at >= start:
            return stored[start:]
        return [stored[request_at]] + stored[start + 1 :]

    def clear(self) -> None:
        self.path.write_text("", encoding="utf-8")

    def stored_history(self) -> List[Message]:
        lines = self.path.read_text(encoding="utf-8").splitlines()
        return [Message.from_dict(json.loads(line)) for line in lines]

    def replace_history(self, messages: Sequence[Message]) -> None:
        for index, message in enumerate(messages):
            if not isinstance(message, Message):
                raise ConfigurationError(
                    f"replace_history entry {index} is not a Message."
                )
        text = "".join(json.dumps(message.to_dict()) + "\n" for message in messages)
        self.path.write_text(text, encoding="utf-8")


def build_agent(llm: AbstractChatModel, memory: AbstractMemory) -> SimpleAgent:
    registry = ToolRegistry()
    registry.register_tool(SafeCalculatorTool())
    planner = ReActPlanner(llm, registry)
    planner.prompt_builder.role_definition = RoleDefinition(
        "You are a helpful assistant with a calculator. "
        "Use it for each calculation, then answer concisely."
    )
    return SimpleAgent(
        llm=llm,
        planner=planner,
        tool_executor=ToolExecutor(registry),
        memory=memory,
        max_steps=6,
    )


def show(title: str, messages: List[Message]) -> None:
    print(f"{title} ({len(messages)} messages):")
    for message in messages:
        text = " ".join(message.text.split())
        print(f"  [{message.role}] {text[:100]}")


async def main() -> None:
    print(f"Loading {MODEL_NAME} via the HuggingFaceAdapter...")
    llm = ChatModel(
        HuggingFaceAdapter(MODEL_NAME, do_sample=False), options={"max_tokens": 256}
    )

    with tempfile.TemporaryDirectory() as directory:
        conversation = Path(directory) / "conversation.jsonl"
        checkpoint = Path(directory) / "after-first-turn.json"

        print("\nFirst agent")
        first_agent = build_agent(llm, FileMemory(conversation))
        print(f"You: {FIRST_QUESTION}")
        print(f"Agent: {await first_agent.arun(FIRST_QUESTION)}")
        saved = first_agent.save_state(checkpoint)
        print(f"Checkpoint saved at {saved.history_length} messages")

        # A second agent over the same file, as a later process would build it.
        print("\nSecond agent, built over the same file")
        memory = FileMemory(conversation)
        second_agent = build_agent(llm, memory)
        show("The file holds", memory.stored_history())
        print(f"You: {FOLLOW_UP}")
        print(f"Agent: {await second_agent.arun(FOLLOW_UP)}")
        show("The file holds", memory.stored_history())
        show("The model's next view", memory.get_history())

        print("\nRewind to the first agent's checkpoint")
        second_agent.load_state(checkpoint)
        show("The file holds", memory.stored_history())

        memory.clear()
        show("After clear, the file holds", memory.stored_history())


if __name__ == "__main__":
    asyncio.run(main())
