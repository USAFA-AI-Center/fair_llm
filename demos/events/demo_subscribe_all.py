# <REVIEWED_APPROVED>
# demos/events/demo_subscribe_all.py
"""
Keep a timeline of every event an agent run carries, with one subscription.

Overview:
    AgentEventBus delivers each event to the subscribers of its exact type, and
    subscribe_all adds a callback that receives every event. The demo first
    shows that subscribing to the FairlibEvent base class is refused, since
    exact-type dispatch would never deliver anything to it, and the refusal
    names subscribe_all. The Timeline then subscribes to everything and notes
    each event with the time it arrived. The application declares its own
    event, QuestionAskedEvent, a frozen dataclass subclass of FairlibEvent, and
    emits it from main() before the run. SimpleAgent takes the bus as events=,
    so every event of the run, the model's and the tools' included, travels on
    it.

Teaches:
    - AgentEventBus.subscribe_all: one callback for every event, the
        application's own included
    - AgentEventBus.subscribe: a callback for one event type, running beside
        subscribe_all with each subscription delivered once
    - EventBusError: what subscribing to the FairlibEvent base class raises
    - SubscriptionHandle: the token both calls return and unsubscribe takes
    - FairlibEvent: the base of your own event, a frozen dataclass that
        subclasses it directly
    - SimpleAgent(events=...): the bus the agent and every collaborator emit
        on
    - ToolCallPostEvent: one event per tool call, received by the
        subscriber the demo registers

You will see:
    The refusal of the base class, the application's own event reaching its
    subscriber, the calculator call with its observation, the agent's answer,
    then the timeline: every event of the run in order, with its time.

Prerequisites:
    - Packages: pip install "fair-llm[local]"
    - Hardware: a GPU with about 16 GB
    - Model: qwen25-7b; set FAIR_LLM_DEMO_MODEL to override

Run:
    python demos/events/demo_subscribe_all.py
"""

import asyncio
import os
import time
from dataclasses import dataclass
from typing import List, Tuple

from fairlib import (
    AgentEventBus,
    ChatModel,
    EventBusError,
    FairlibEvent,
    HuggingFaceAdapter,
    ReActPlanner,
    SimpleAgent,
    SimpleCalculatorTool,
    ToolCallPostEvent,
    ToolRegistry,
)

MODEL_NAME = os.environ.get("FAIR_LLM_DEMO_MODEL", "qwen25-7b")
QUESTION = "What is 4821 * 37?"


@dataclass(frozen=True)
class QuestionAskedEvent(FairlibEvent):
    """The application's own event: a question is about to reach the agent."""

    question: str


class Timeline:
    """Notes every event it is given, with the seconds since it was built."""

    def __init__(self) -> None:
        self.started = time.monotonic()
        self.entries: List[Tuple[float, str]] = []

    def record(self, event: FairlibEvent) -> None:
        seconds = time.monotonic() - self.started
        self.entries.append((seconds, type(event).__name__))


def on_question(event: QuestionAskedEvent) -> None:
    """Print the application's own event."""
    print(f"  [QuestionAskedEvent] {event.question}")


def on_tool_call(event: ToolCallPostEvent) -> None:
    """Print one tool call and the observation the model read for it."""
    print(f"  [{event.tool_name}] {event.tool_input} -> {event.observation}")


def build_agent(llm: ChatModel, bus: AgentEventBus) -> SimpleAgent:
    """Build a calculator agent that emits on the given bus."""
    registry = ToolRegistry()
    registry.register_tool(SimpleCalculatorTool())
    planner = ReActPlanner(llm, registry)
    return SimpleAgent(llm, planner, max_steps=4, events=bus)


async def main() -> None:
    print(f"Loading {MODEL_NAME}...")
    llm = ChatModel(
        HuggingFaceAdapter(MODEL_NAME, do_sample=False), options={"max_tokens": 256}
    )
    bus = AgentEventBus()
    agent = build_agent(llm, bus)
    timeline = Timeline()

    print("\nSubscribing to the FairlibEvent base class:")
    try:
        bus.subscribe(FairlibEvent, timeline.record)
    except EventBusError as refusal:
        print(f"  Refused: {refusal}")

    handles = [
        bus.subscribe_all(timeline.record),
        bus.subscribe(QuestionAskedEvent, on_question),
        bus.subscribe(ToolCallPostEvent, on_tool_call),
    ]

    print("\nRunning the agent:")
    try:
        bus.emit(QuestionAskedEvent(question=QUESTION))
        answer = await agent.arun(QUESTION)
    finally:
        for handle in handles:
            bus.unsubscribe(handle)
    print(f"Answer: {answer}")

    print("\nThe timeline subscribe_all kept:")
    for seconds, name in timeline.entries:
        print(f"  {seconds:7.2f}s  {name}")


if __name__ == "__main__":
    asyncio.run(main())
