# <REVIEWED_APPROVED>
# demos/memory/demo_long_term_memory.py
"""
Keep a fact past the end of a session with a long-term memory.

Overview:
    A VectorLongTermMemory keeps facts as documents in a vector store. The
    agent holds RememberTool, which keeps a fact the model chooses, and a
    RecallContextProvider, which recalls by each request's text and adds what
    it finds to the model request. In the first run the user states a fact
    and the model keeps it. The session is then reset, so the second run's
    view holds nothing of the first, yet the provider puts the fact in front
    of the model and the answer names it. Last, the demo forgets the fact
    the first run kept, by the run id RememberTool stamped on it.

Teaches:
    - AbstractLongTermMemory: remember(message), recall(query, top_k) and
        forget(metadata_filter); VectorLongTermMemory(store) implements it
        over any AbstractVectorStore
    - RememberTool(memory): the model keeps a fact, stamped with the call's
        run_id and taint
    - RecallContextProvider(memory): what the memory recalls for the
        request reaches the model with no tool call, marked untrusted
    - memory.forget({"run_id": ...}): undo what one run kept

You will see:
    The first question and the agent's reply, then what the memory holds:
    the fact with the run_id and taint it was stamped with. Then the reset
    view, empty, the second question, the recalled fact as the model read
    it, and an answer that names ci-7. Last, forget removes the fact the
    first run kept and a recall finds nothing.

Prerequisites:
    - Packages: pip install "fair-llm[local]"
    - Hardware: a GPU with about 16 GB
    - Model: qwen25-7b; set FAIR_LLM_DEMO_MODEL to override

Run:
    python demos/memory/demo_long_term_memory.py
"""

from __future__ import annotations

import asyncio
import os

from fairlib import (
    AgentEventBus,
    ChatModel,
    ContextContributedEvent,
    HuggingFaceAdapter,
    InMemoryVectorStore,
    ReActPlanner,
    RecallContextProvider,
    RememberTool,
    RoleDefinition,
    SentenceTransformerEmbedder,
    SimpleAgent,
    ToolExecutor,
    ToolRegistry,
    VectorLongTermMemory,
)

MODEL_NAME = os.getenv("FAIR_LLM_DEMO_MODEL", "qwen25-7b")


def on_context(event: ContextContributedEvent) -> None:
    """Print what the provider added to a model request, as the model read it."""
    print(f"  [context] {event.provider_id} added to step {event.step}:")
    for message in event.messages:
        print(message.text)


async def main() -> None:
    print(f"Loading {MODEL_NAME} via HuggingFaceAdapter...")
    llm = ChatModel(
        HuggingFaceAdapter(MODEL_NAME, do_sample=False), options={"max_tokens": 256}
    )
    memory = VectorLongTermMemory(InMemoryVectorStore(SentenceTransformerEmbedder()))

    registry = ToolRegistry()
    registry.register_tool(RememberTool(memory))
    planner = ReActPlanner(llm, registry)
    planner.prompt_builder.role_definition = RoleDefinition(
        "You are a personal assistant with a long-term memory. "
        "Answer in one short plain sentence."
    )
    bus = AgentEventBus()
    bus.subscribe(ContextContributedEvent, on_context)
    agent = SimpleAgent(
        llm=llm,
        planner=planner,
        tool_executor=ToolExecutor(registry),
        max_steps=4,
        events=bus,
        context_providers=[RecallContextProvider(memory)],
    )

    question = "My build server is ci-7. Please remember that."
    print(f"\nYou: {question}")
    print(f"Agent: {await agent.arun(question)}")

    print("\nWhat the memory holds:")
    kept = await memory.recall("build server")
    for message in kept:
        print(f"  {message.text}  {dict(message.metadata)}")

    await agent.session_log.reset()
    print(
        f"\nThe session is reset; the view holds {len(agent.transcript.messages)} messages."
    )

    question = "Which build server do I use?"
    print(f"\nYou: {question}")
    print(f"Agent: {await agent.arun(question)}")

    for run_id in {message.metadata["run_id"] for message in kept}:
        removed = await memory.forget({"run_id": run_id})
        print(f"\nforget(run_id={run_id}) removed {removed} fact(s).")
    print(f"A recall now finds {len(await memory.recall('build server'))} fact(s).")


if __name__ == "__main__":
    asyncio.run(main())
