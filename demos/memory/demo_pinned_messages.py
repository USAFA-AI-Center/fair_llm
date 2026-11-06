# <NOT_REVIEWED>
"""
Pinned messages survive memory compaction verbatim, and each compaction is an event.

Overview:
    A budget-planning calculator agent with a SummarizingCompactor runs five
    scripted turns, the first a pinned budget. The compactor's history limit
    is small, so it compacts every few turns; a subscriber prints each
    MemorySummarizedEvent, and the view at the end still holds the budget
    word for word.

Teaches:
    - Message(importance="pinned"): never folded into the summary;
        agent.arun accepts it as a turn
    - SimpleAgent(compactor=SummarizingCompactor(llm)): the agent asks the
        compactor once per step, and the session log records its change
    - MemorySummarizedEvent: the compactor's id, the cause, the messages
        dropped, and the messages read in their place
    - CompactionFailedEvent: a compaction that recorded nothing, such as a
        cut-off summary, and why; the view stays verbatim

You will see:
    A [memory] notice at each compaction with its cause, any pinned message
    it carried and the summary exchange; the calculator calls; the totals the
    prices imply beside the agent's answers; and the view with the budget
    still marked [pinned].

Prerequisites:
    - Packages: pip install "fair-llm[local]"
    - Hardware: a GPU with about 30 GB
    - Model: qwen25-14b; set FAIR_LLM_DEMO_MODEL to override

Run:
    python demos/memory/demo_pinned_messages.py
"""

import asyncio
import os

from fairlib import (
    AgentEventBus,
    ChatModel,
    CompactionFailedEvent,
    HuggingFaceAdapter,
    MemorySummarizedEvent,
    Message,
    Provenance,
    ReActPlanner,
    RoleDefinition,
    SafeCalculatorTool,
    SimpleAgent,
    SummarizingCompactor,
    ToolCallPostEvent,
    ToolExecutor,
    ToolRegistry,
    WorkingMemory,
)


def announce_compaction(event: MemorySummarizedEvent) -> None:
    """Print what one compaction did, read from the event alone."""
    print(f"\n  [memory] {event.compactor_id} compaction, cause {event.cause}")
    print(
        f"  [memory] {len(event.dropped)} older messages dropped, "
        f"{len(event.messages)} read in their place"
    )
    for message in event.messages:
        if message.importance == "pinned":
            print(f"  [memory] carried [pinned]: {message.text}")
        elif message.provenance is Provenance.SUMMARY:
            # The summary goes in as an exchange, so roles keep alternating:
            # one message holds the summary, the other frames it.
            text = message.text.replace("\n", " ")
            print(f"  [memory] summary exchange ({message.role}): {text}")
    print()


def announce_failure(event: CompactionFailedEvent) -> None:
    """Print a compaction that recorded nothing, so the view stays verbatim."""
    print(f"\n  [memory] {event.compactor_id} recorded nothing: {event.error_type}")
    print(f"  [memory] {event.reason}\n")


def show_tool_call(event: ToolCallPostEvent) -> None:
    """Print each calculator call, so the arithmetic behind an answer is visible."""
    print(f"  [{event.tool_name}] {event.tool_input} -> {event.observation}")


def build_agent(
    llm, compactor: SummarizingCompactor, bus: AgentEventBus
) -> SimpleAgent:
    """A calculator agent whose compactor summarizes every few turns."""
    registry = ToolRegistry()
    registry.register_tool(SafeCalculatorTool())
    planner = ReActPlanner(llm, registry)
    planner.prompt_builder.role_definition = RoleDefinition(
        "You are a budget-aware trip planner. The only costs on this trip are "
        "the prices the user states: never add a cost the user did not "
        "price. A message that gives no new cost needs no arithmetic: "
        "acknowledge it in one sentence as your final answer. Use the "
        "calculator for any arithmetic. For each new cost, make one "
        "calculator call that adds it to the running total from your "
        "previous answer, then compute the remaining budget from the budget "
        "constraint. End each answer with the line 'Running total: <spent> "
        "USD spent, <remaining> USD remaining.' Respect every HARD "
        "CONSTRAINT you have been given and keep answers short."
    )
    return SimpleAgent(
        llm=llm,
        planner=planner,
        tool_executor=ToolExecutor(registry, events=bus),
        memory=WorkingMemory(),
        compactor=compactor,
        # Room for two calculator calls per turn even when a compaction
        # lands mid-turn.
        max_steps=8,
        events=bus,
    )


def show_view(agent: SimpleAgent) -> None:
    """Print the messages the agent's view reads, pinned messages marked."""
    history = agent.transcript.messages
    print(f"\nThe view holds {len(history)} messages:")
    for index, message in enumerate(history):
        marker = "[pinned]" if message.importance == "pinned" else "        "
        preview = message.text[:80].replace("\n", " ")
        print(f"  {index:2d}. {marker} {message.role:>9}: {preview}")


async def main() -> None:
    # The 14B model carries a running total across turns where the 7B one
    # drifts, and greedy decoding (do_sample=False) gives the same arithmetic
    # on every run instead of a sampled one. The same budget bounds each
    # summary the compactor asks the model for.
    model = os.environ.get("FAIR_LLM_DEMO_MODEL", "qwen25-14b")
    print(f"Loading {model}...\n")
    llm = ChatModel(
        HuggingFaceAdapter(model, do_sample=False), options={"max_tokens": 512}
    )

    bus = AgentEventBus()
    bus.subscribe(MemorySummarizedEvent, announce_compaction)
    bus.subscribe(CompactionFailedEvent, announce_failure)
    bus.subscribe(ToolCallPostEvent, show_tool_call)

    # max_history_length is small so a compaction comes every few turns, and
    # the four kept messages cover a calculator call, its result and the
    # answer, so a compaction that lands mid-turn does not summarize away
    # the work of the turn in progress.
    compactor = SummarizingCompactor(
        llm, max_history_length=10, messages_to_keep_at_end=4
    )
    agent = build_agent(llm, compactor, bus)

    # The budget is a pinned Message; every other turn is a plain string,
    # free to be summarized away.
    budget = 900
    costs = {"museum": 2 * 25, "dinner": 80, "boat tour": 2 * 45}
    turns: list[Message | str] = [
        Message.user(
            f"HARD CONSTRAINT: my total budget is {budget} USD for two people.",
            importance="pinned",
        ),
        "A museum costs 25 USD per person. What do two tickets cost?",
        "Dinner is 80 USD in total. What have we spent so far?",
        "A boat tour is 45 USD per person for both of us. Add it to the total.",
        "How much of the budget remains?",
    ]
    for turn in turns:
        if isinstance(turn, Message):
            print(f"You (pinned): {turn.text}")
        else:
            print(f"You: {turn}")
        try:
            answer = await agent.arun(turn)
            print(f"Agent: {answer}\n")
        except Exception as exc:
            print(f"Agent could not finish: {type(exc).__name__}: {exc}\n")

    spent = sum(costs.values())
    print(
        f"The stated prices imply: spent {spent} USD "
        f"({' + '.join(str(c) for c in costs.values())}), remaining "
        f"{budget - spent} USD. Compare with the agent's last answers."
    )

    show_view(agent)


if __name__ == "__main__":
    asyncio.run(main())
