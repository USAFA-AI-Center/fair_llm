# <NOT_REVIEWED>
"""
Run an agent on an event bus of your own that keeps a timeline of every event it carries.

Overview:
    TimelineEventBus implements AbstractEventBus: subscribe returns a
    SubscriptionHandle, unsubscribe removes one, and emit calls the
    subscribers of the event's exact type in the order they subscribed,
    catching a subscriber's exception so the others still run. On top of
    that contract it notes every event it carries, with the time since the
    bus was built and how many subscribers it reached. The application
    declares its own event, QuestionAskedEvent, a frozen dataclass subclass
    of FairlibEvent, and emits it from main() before the run. SimpleAgent
    takes the bus as events=, so every event of the run, the model's and the
    tools' included, travels on it.

Teaches:
    - AbstractEventBus: implement subscribe, unsubscribe and emit, with
        exact-type dispatch in registration order and isolated subscriber
        exceptions
    - SubscriptionHandle: the token subscribe returns and unsubscribe takes
    - FairlibEvent: the base of your own event, declared as a frozen
        dataclass leaf class
    - EventBusError: what emit raises for a value that is not a FairlibEvent
    - SimpleAgent(events=...): the bus the agent and every collaborator emit
        on, read back as agent.events
    - ToolCallPostEvent: one event per tool call, received by the
        subscriber the demo registers

You will see:
    The application's own event reaching its subscriber, the calculator call
    with its observation, the agent's answer, then the timeline the bus kept:
    every event of the run in order, with its time and the number of
    subscribers it reached.

Prerequisites:
    - Packages: pip install "fair-llm[local]"
    - Hardware: a GPU with about 16 GB
    - Model: qwen25-7b; set FAIR_LLM_DEMO_MODEL to override

Run:
    python demos/events/demo_custom_event_bus.py
"""

import asyncio
import os
import time
from dataclasses import dataclass
from typing import Callable, Dict, List, Tuple, TypeVar

from fairlib import (
    AbstractEventBus,
    EventBusError,
    FairlibEvent,
    HuggingFaceAdapter,
    ReActPlanner,
    SafeCalculatorTool,
    SimpleAgent,
    SubscriptionHandle,
    ToolCallPostEvent,
    ToolRegistry,
    WorkingMemory,
)

MODEL_NAME = os.environ.get("FAIR_LLM_DEMO_MODEL", "qwen25-7b")
QUESTION = "What is 4821 * 37?"

E = TypeVar("E", bound=FairlibEvent)


@dataclass(frozen=True)
class QuestionAskedEvent(FairlibEvent):
    """The application's own event: a question is about to reach the agent."""

    question: str


class TimelineEventBus(AbstractEventBus):
    """An event bus that also keeps a timeline of every event it carries."""

    def __init__(self) -> None:
        # The callbacks of each event type, in the order they subscribed.
        self.subscribers: Dict[type, List[Tuple[SubscriptionHandle, Callable]]] = {}
        self.next_id = 1
        self.started = time.monotonic()
        # One entry per emitted event: seconds since the bus was built, the
        # event's type name, and how many subscribers it reached.
        self.timeline: List[Tuple[float, str, int]] = []

    def subscribe(
        self, event_type: type[E], callback: Callable[[E], None]
    ) -> SubscriptionHandle:
        handle = SubscriptionHandle(self.next_id)
        self.next_id += 1
        self.subscribers.setdefault(event_type, []).append((handle, callback))
        return handle

    def unsubscribe(self, handle: SubscriptionHandle) -> None:
        # An unknown or already removed handle is a no-op.
        for pairs in self.subscribers.values():
            for pair in pairs:
                if pair[0] == handle:
                    pairs.remove(pair)
                    return

    def emit(self, event: FairlibEvent) -> None:
        if not isinstance(event, FairlibEvent):
            raise EventBusError(
                f"emit() takes a FairlibEvent; got {type(event).__name__}."
            )
        # Dispatch is by exact type: a subscriber to a parent class does not
        # receive a subclass's events. A copy of the list lets a callback
        # subscribe or unsubscribe while the event is dispatched.
        pairs = list(self.subscribers.get(type(event), []))
        seconds = time.monotonic() - self.started
        self.timeline.append((seconds, type(event).__name__, len(pairs)))
        for _, callback in pairs:
            try:
                callback(event)
            except Exception as exc:
                # A failing subscriber must not break the agent loop or the
                # subscribers after it.
                print(f"  [bus] a subscriber raised {type(exc).__name__}: {exc}")


def on_question(event: QuestionAskedEvent) -> None:
    """Print the application's own event."""
    print(f"  [QuestionAskedEvent] {event.question}")


def on_tool_call(event: ToolCallPostEvent) -> None:
    """Print one tool call and the observation the model read for it."""
    print(f"  [{event.tool_name}] {event.tool_input} -> {event.observation}")


def build_agent(llm: HuggingFaceAdapter, bus: AbstractEventBus) -> SimpleAgent:
    """Build a calculator agent that emits on the given bus."""
    registry = ToolRegistry()
    registry.register_tool(SafeCalculatorTool())
    planner = ReActPlanner(llm, registry)
    return SimpleAgent(llm, planner, WorkingMemory(), max_steps=4, events=bus)


async def main() -> None:
    print(f"Loading {MODEL_NAME}...")
    llm = HuggingFaceAdapter(
        MODEL_NAME, options={"max_tokens": 256, "do_sample": False}
    )
    bus = TimelineEventBus()
    agent = build_agent(llm, bus)

    handles: List[SubscriptionHandle] = []
    handles.append(bus.subscribe(QuestionAskedEvent, on_question))
    handles.append(bus.subscribe(ToolCallPostEvent, on_tool_call))

    print("\nRunning the agent on your bus:")
    try:
        bus.emit(QuestionAskedEvent(question=QUESTION))
        answer = await agent.arun(QUESTION)
    finally:
        for handle in handles:
            bus.unsubscribe(handle)
    print(f"Answer: {answer}")

    # agent.events is the bus passed in, so the timeline holds every event
    # the run emitted.
    print(f"\nagent.events is the {type(agent.events).__name__}; its timeline:")
    for seconds, name, reached in bus.timeline:
        print(f"  {seconds:7.2f}s  {name}, subscribers reached: {reached}")


if __name__ == "__main__":
    asyncio.run(main())
