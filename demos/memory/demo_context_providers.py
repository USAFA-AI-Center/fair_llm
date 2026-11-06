# <NOT_REVIEWED>
"""
Add text the application holds to every model request with a ContextProvider.

Overview:
    ProjectInstructions is a context provider the demo writes: it adds the
    project's instructions, which live in the application and on no disk,
    to every model request. FileContextProvider, which fairlib ships, reads
    config.py afresh for every request. The context provider conformance
    suite checks ProjectInstructions against the ContextProvider contract,
    then a SimpleAgent answers two questions with both providers. Between
    the questions the demo edits config.py, and the second answer reads the
    edited value. The agent stores none of what the providers add, so the
    view after the run holds the questions and the model's replies only.

Teaches:
    - ContextProvider: implement id and the async provide(view, request),
        which returns user messages for the request about to be sent
    - SimpleAgent(context_providers=[...]): the agent asks each provider
        once per model request, places what it answers just before the
        turn's request and keeps none of it in the session log
    - FileContextProvider(paths, max_chars_per_file=, root=): files read
        as they stand at each request, each framed as untrusted file content
    - ContextContributedEvent: one event per provider per model request,
        with the messages the model read
    - ContextProviderCase(make=...) and check_conformance: the context
        provider conformance suite reports each row of the contract

You will see:
    The conformance report, one line per row, each passed. Then each
    question, the two events of its model request with the text the model
    read (the project instructions, then config.py inside its banners), and
    the answer: MAX_RETRIES is 5 and releases ship from release/2.4, then
    MAX_RETRIES is 8 after the edit. Then the view, which holds no
    contribution.

Prerequisites:
    - Packages: pip install "fair-llm[local]"
    - Hardware: a GPU with about 16 GB
    - Model: qwen25-7b; set FAIR_LLM_DEMO_MODEL to override

Run:
    python demos/memory/demo_context_providers.py
"""

from __future__ import annotations

import asyncio
import os
import tempfile
from pathlib import Path
from typing import Optional, Sequence

from fairlib import (
    AgentEventBus,
    ChatModel,
    ContextContributedEvent,
    ContextProvider,
    ContextProviderCase,
    FileContextProvider,
    HuggingFaceAdapter,
    Message,
    ReActPlanner,
    RoleDefinition,
    SimpleAgent,
    ToolRegistry,
    TranscriptView,
    WorkingMemory,
    check_conformance,
)

MODEL_NAME = os.getenv("FAIR_LLM_DEMO_MODEL", "qwen25-7b")

# The application holds these; no file the agent can read states them.
PROJECT_INSTRUCTIONS = (
    "Project instructions: releases ship from the release/2.4 branch, and "
    "Dana Reyes owns the release."
)

CONFIG_TEXT = "MAX_RETRIES = 5\nTIMEOUT_SECONDS = 30\n"
EDITED_CONFIG_TEXT = "MAX_RETRIES = 8\nTIMEOUT_SECONDS = 30\n"


class ProjectInstructions(ContextProvider):
    """Adds the project's instructions to every model request."""

    def __init__(self, text: str) -> None:
        self._text = text

    @property
    def id(self) -> str:
        return "project-instructions"

    async def provide(
        self, view: TranscriptView, request: Optional[Message]
    ) -> Sequence[Message]:
        # A user message: the agent joins it to the turn's request and marks
        # it as context, so the planner never reads it as the request.
        return [Message.user(self._text)]


def on_context(event: ContextContributedEvent) -> None:
    """Print what one provider added to a model request, as the model read it."""
    print(
        f"  [context] {event.provider_id} added {len(event.messages)} message(s) "
        f"to step {event.step}, attempt {event.attempt}:"
    )
    for message in event.messages:
        print(message.text)


async def main() -> None:
    print("Running the context provider conformance suite on ProjectInstructions...")
    report = await check_conformance(
        ContextProviderCase(make=lambda: ProjectInstructions(PROJECT_INSTRUCTIONS))
    )
    print(report.render())

    print(f"\nLoading {MODEL_NAME} via HuggingFaceAdapter...")
    llm = ChatModel(
        HuggingFaceAdapter(MODEL_NAME, do_sample=False), options={"max_tokens": 256}
    )

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        config = root / "config.py"
        config.write_text(CONFIG_TEXT, encoding="utf-8")

        planner = ReActPlanner(llm, ToolRegistry())
        planner.prompt_builder.role_definition = RoleDefinition(
            "You are a release assistant. Answer in one short plain sentence."
        )
        bus = AgentEventBus()
        bus.subscribe(ContextContributedEvent, on_context)
        agent = SimpleAgent(
            llm=llm,
            planner=planner,
            memory=WorkingMemory(),
            max_steps=3,
            events=bus,
            context_providers=[
                ProjectInstructions(PROJECT_INSTRUCTIONS),
                FileContextProvider([config], max_chars_per_file=400, root=root),
            ],
        )

        question = "What is MAX_RETRIES set to, and which branch do releases ship from?"
        print(f"\nYou: {question}")
        print(f"Agent: {await agent.arun(question)}")

        # The file provider reads config.py at each request, so the next
        # request reads the edit with no step of the agent's.
        config.write_text(EDITED_CONFIG_TEXT, encoding="utf-8")
        print("\n(config.py now sets MAX_RETRIES = 8)")

        question = "What is MAX_RETRIES set to now?"
        print(f"\nYou: {question}")
        print(f"Agent: {await agent.arun(question)}")

        print("\nThe view after the run:")
        for message in agent.transcript.messages:
            print(f"  [{message.role}] {message.text}")


if __name__ == "__main__":
    asyncio.run(main())
