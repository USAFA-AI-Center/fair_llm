# <REVIEWED_APPROVED>
# demos/reliability/demo_loop_guard.py
"""
A call the model repeats with the same input and the same result trips the loop guard.

Overview:
    An order-status tool looks up an order that has not shipped. It answers
    the same way every time it is asked, because the status has not changed:
    the order is processing, with no ship date yet. The user's question,
    when the order will arrive, stays open, and the user adds that the order
    should have shipped by now. After each observation the agent asks the
    model to fix anything still wrong with another tool call, so a model can
    read the open question as something to fix and check the same order
    again.

    SimpleAgent's loop guard watches every dispatched call. Once one call,
    the same tool with the same input giving the same result, has been made
    repeated_call_threshold times in a run, the guard trips: it emits
    LoopGuardTrippedEvent, and while the run goes on it adds a note after
    the turn's observations, so the model reads that the call and its result
    are not new. With agent.loop_guard.stop_on_trip on, the first trip ends
    the run in LoopGuardStoppedError instead, and no note is added.

    Run 1 keeps stop_on_trip off, the default. It prints the guard's event,
    the note the model read, and the answer the model gave after it. Run 2
    turns stop_on_trip on through settings_overlay and prints the
    LoopGuardStoppedError the run ends in.

    The demo uses a small model on purpose. The guard is the safety net for a
    model that re-checks a value that does not change, and a small model
    shows that habit.

Teaches:
    - SimpleAgent(repeated_call_threshold=2): the times one call is made in
        a run before the guard trips, the keyword twin of
        agent.loop_guard.repeated_call_threshold (2 in settings.yml)
    - LoopGuardTrippedEvent: one per repeated call that reaches the
        threshold, with count, threshold and step
    - the note: a user turn after the observations, naming the repeated
        call, with Provenance.CORRECTION as its provenance, kept in the
        session log
    - agent.loop_guard.stop_on_trip, set with settings_overlay: the agent
        reads it once, when it is built, and on it the first trip raises
    - LoopGuardStoppedError out of arun, caught by its type

You will see:
    For each run, every order_status call with its result, and the guard's
    event on the repeat. Run 1 then prints the note the model read and the
    model's final answer. Run 2 prints the LoopGuardStoppedError that arun
    raised.

Prerequisites:
    - Packages: pip install "fair-llm[local]"
    - Hardware: a GPU with about 4 GB
    - Model: Qwen/Qwen2.5-1.5B-Instruct (set FAIR_LLM_DEMO_MODEL to override),
        small enough to check an unchanged
        status again

Run:
    python demos/reliability/demo_loop_guard.py
"""

import asyncio
import os

from pydantic import BaseModel, Field

from fairlib import (
    AbstractTool,
    ChatModel,
    HuggingFaceAdapter,
    LoopGuardStoppedError,
    LoopGuardTrippedEvent,
    Provenance,
    ReActPlanner,
    SideEffect,
    SimpleAgent,
    TextResult,
    ToolCallContext,
    ToolCallPostEvent,
    ToolExecutor,
    ToolOutput,
    ToolRegistry,
    settings_overlay,
)

MODEL_NAME = os.getenv("FAIR_LLM_DEMO_MODEL", "Qwen/Qwen2.5-1.5B-Instruct")
QUESTION = "When will order 1042 arrive? It should have shipped by now."


class OrderStatusInput(BaseModel):
    order_id: str = Field(..., description="The order number, such as 1042.")


class OrderStatusTool(AbstractTool):
    """Reads the status of an order that is still processing."""

    name = "order_status"
    description = "Look up the shipping status of one order by its order number."
    input_schema = OrderStatusInput
    output_schema = TextResult
    side_effect = SideEffect.READ_ONLY

    async def acall(
        self, tool_input: OrderStatusInput, context: ToolCallContext
    ) -> ToolOutput:
        return TextResult(
            result=f"Order {tool_input.order_id}: processing, no ship date yet."
        )


def build_agent(llm: ChatModel) -> SimpleAgent:
    """An agent with the order-status tool and a loop guard at two calls."""
    registry = ToolRegistry()
    registry.register_tool(OrderStatusTool())
    agent = SimpleAgent(
        llm=llm,
        planner=ReActPlanner(llm, registry),
        tool_executor=ToolExecutor(registry),
        max_steps=5,
        repeated_call_threshold=2,
    )
    agent.events.subscribe(ToolCallPostEvent, show_call)
    agent.events.subscribe(LoopGuardTrippedEvent, show_trip)
    return agent


def show_call(event: ToolCallPostEvent) -> None:
    """Print one dispatched call and the result the model reads."""
    print(f"  [call] {event.tool_name} {event.tool_input} -> {event.observation}")


def show_trip(event: LoopGuardTrippedEvent) -> None:
    """Print the loop guard's event for a repeated call."""
    print(
        f"  [loop guard] tripped at step {event.step}: count {event.count}, "
        f"threshold {event.threshold}"
    )


async def main() -> None:
    print(f"Loading {MODEL_NAME}...")
    llm = ChatModel(
        HuggingFaceAdapter(MODEL_NAME, do_sample=False), options={"max_tokens": 256}
    )

    print("\nRun 1, with stop_on_trip off (the default)")
    print(f"You: {QUESTION}")
    agent = build_agent(llm)
    answer = await agent.arun(QUESTION)
    for message in agent.transcript.messages:
        if message.provenance is Provenance.CORRECTION:
            print("\n  [note] the turn the model read after the repeated call:")
            for line in str(message.text).splitlines():
                print(f"    | {line}")
    print(f"\nAgent: {answer}")

    print("\nRun 2, with agent.loop_guard.stop_on_trip on")
    print(f"You: {QUESTION}")
    with settings_overlay({"agent.loop_guard.stop_on_trip": True}):
        # SimpleAgent reads stop_on_trip once, when it is built, so the agent
        # is built inside the block and keeps the setting for its runs.
        agent = build_agent(llm)
    try:
        answer = await agent.arun(QUESTION)
        print(f"\nAgent: {answer}")
    except LoopGuardStoppedError as exc:
        print("\narun raised LoopGuardStoppedError:")
        print(f"    | {exc}")


if __name__ == "__main__":
    asyncio.run(main())
