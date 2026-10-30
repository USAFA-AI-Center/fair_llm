# <NOT_REVIEWED>
"""
Pinned messages survive memory compaction verbatim, and each compaction is an event.

Overview:
    A budget-planning calculator agent with SummarizingMemory runs five
    scripted turns, the first a pinned budget. The history limit is small,
    so compaction fires; a subscriber prints each MemorySummarizedEvent,
    and the stored history at the end still holds the budget word for word.

Teaches:
    - Message(importance="pinned"): never folded into the summary;
        agent.arun accepts it as a turn
    - SummarizingMemory(events=bus): summarizes old turns and emits a
        MemorySummarizedEvent each time
    - MemorySummarizedEvent: the messages dropped and kept, the summary, and
        the reason
    - SummarizationReason: why a pass ran; SUMMARY_TRUNCATED and
        SUMMARY_EMPTY mark a pass that kept the history verbatim

You will see:
    A [memory] notice at each compaction with its reason, the pinned
    message it kept and the summary; the calculator calls; the totals the
    prices imply beside the agent's answers; and the stored history with
    the budget still marked [pinned].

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
    HuggingFaceAdapter,
    MemorySummarizedEvent,
    Message,
    ReActPlanner,
    RoleDefinition,
    SafeCalculatorTool,
    SimpleAgent,
    SummarizationReason,
    SummarizingMemory,
    ToolCallPostEvent,
    ToolExecutor,
    ToolRegistry,
)


def announce_compaction(event: MemorySummarizedEvent) -> None:
    """Print what one compaction did, read from the event alone."""
    print(f"\n  [memory] compaction, reason {event.reason.name}")
    if event.reason in (
        SummarizationReason.SUMMARY_TRUNCATED,
        SummarizationReason.SUMMARY_EMPTY,
    ):
        print("  [memory] no usable summary, so the history stays verbatim\n")
        return
    print(
        f"  [memory] {len(event.dropped)} older messages folded into the "
        f"summary, {len(event.kept)} kept verbatim"
    )
    for message in event.kept:
        if message.importance == "pinned":
            print(f"  [memory] kept [pinned]: {message.content}")
    summary = event.summary.content.replace("\n", " ")
    print(f"  [memory] summary: {summary}\n")


def show_tool_call(event: ToolCallPostEvent) -> None:
    """Print each calculator call, so the arithmetic behind an answer is visible."""
    print(f"  [{event.tool_name}] {event.tool_input} -> {event.observation}")


def build_agent(llm, memory: SummarizingMemory, bus: AgentEventBus) -> SimpleAgent:
    """A calculator agent whose memory compacts every few turns."""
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
        memory=memory,
        # Room for two calculator calls per turn even when a compaction
        # lands mid-turn.
        max_steps=8,
        events=bus,
    )


def show_memory(memory: SummarizingMemory) -> None:
    """Print the stored history with pinned messages marked."""
    history = memory.stored_history()
    print(f"\nMemory holds {len(history)} messages:")
    for index, message in enumerate(history):
        marker = "[pinned]" if message.importance == "pinned" else "        "
        preview = message.content[:80].replace("\n", " ")
        print(f"  {index:2d}. {marker} {message.role:>9}: {preview}")


async def main() -> None:
    # The 14B model carries a running total across turns where the 7B one
    # drifts, and greedy decoding (do_sample=False) gives the same arithmetic
    # on every run instead of a sampled one. The same budget bounds each
    # summary the memory asks the model for.
    model = os.environ.get("FAIR_LLM_DEMO_MODEL", "qwen25-14b")
    print(f"Loading {model}...\n")
    llm = HuggingFaceAdapter(model, options={"max_tokens": 512, "do_sample": False})

    bus = AgentEventBus()
    bus.subscribe(MemorySummarizedEvent, announce_compaction)
    bus.subscribe(ToolCallPostEvent, show_tool_call)

    # max_history_length is small so compaction fires every few turns, and
    # the four kept messages cover a calculator call, its result and the
    # answer, so a compaction that lands mid-turn does not summarize away
    # the work of the turn in progress.
    memory = SummarizingMemory(
        llm=llm, max_history_length=10, messages_to_keep_at_end=4, events=bus
    )
    agent = build_agent(llm, memory, bus)

    # The budget is a pinned Message; every other turn is a plain string,
    # free to be summarized away.
    budget = 900
    costs = {"museum": 2 * 25, "dinner": 80, "boat tour": 2 * 45}
    turns: list[Message | str] = [
        Message(
            role="user",
            content=f"HARD CONSTRAINT: my total budget is {budget} USD for two people.",
            importance="pinned",
        ),
        "A museum costs 25 USD per person. What do two tickets cost?",
        "Dinner is 80 USD in total. What have we spent so far?",
        "A boat tour is 45 USD per person for both of us. Add it to the total.",
        "How much of the budget remains?",
    ]
    for turn in turns:
        if isinstance(turn, Message):
            print(f"You (pinned): {turn.content}")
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

    show_memory(memory)


if __name__ == "__main__":
    asyncio.run(main())
