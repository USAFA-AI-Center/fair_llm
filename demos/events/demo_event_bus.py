# <NOT_REVIEWED>
"""
Build a live activity monitor for an agent from event-bus subscriptions alone.

Overview:
    A calculator agent with a SummarizingCompactor publishes on one
    AgentEventBus. A ticker prints a line per step, tool call, parse error,
    loop-guard trip and compaction; a flight recorder keeps each turn's
    events.
    Before the agent runs, the bus refuses a subscription to something that
    is not an event class. Three scripted questions and a trace command run
    first, then the prompt is yours.

Teaches:
    - AgentEventBus: subscribe returns a handle that unsubscribe detaches
    - EventBusError: raised by subscribe when the event type is not a
        FairlibEvent class, such as the class's name as text
    - AgentStepEvent, ToolCallPreEvent, ToolCallPostEvent,
        PlannerParseErrorEvent, LoopGuardTrippedEvent: the agent loop's events
    - MemorySummarizedEvent: emitted when the agent's compactor changes the
        view, naming the compactor and the cause

You will see:
    The refusal's message, then ticker lines under each question, then the
    flight record of the third turn. At the prompt, trace, mute, unmute and
    exit are commands.

Prerequisites:
    - Packages: pip install "fair-llm[local]"
    - Hardware: a GPU with about 16 GB
    - Model: qwen25-7b

Run:
    python demos/events/demo_event_bus.py
"""

import asyncio
import time

from fairlib import (
    AgentEventBus,
    AgentStepEvent,
    ChatModel,
    EventBusError,
    HuggingFaceAdapter,
    LoopGuardTrippedEvent,
    MemorySummarizedEvent,
    PlannerParseErrorEvent,
    ReActPlanner,
    RoleDefinition,
    SafeCalculatorTool,
    SimpleAgent,
    SummarizingCompactor,
    ToolCallPostEvent,
    ToolCallPreEvent,
    ToolExecutor,
    ToolRegistry,
    WorkingMemory,
)

# The opening every run plays before handing the prompt to you.
SCRIPTED_OPENING = (
    "What is 12.5 * 8?",
    "Take 144 divided by 12, then multiply that result by 7.",
    "What is 7 * 13 - 4?",
    "trace",
)


class AgentMonitor:
    """A live activity ticker built purely from bus subscriptions.

    Subscribes one small callback per event type and prints a compact
    line as each event arrives. Keeps the handles it gets back from
    subscribe() so the ticker can be muted (unsubscribed) and unmuted
    (resubscribed) while the agent keeps running - the monitor is a
    bolt-on, never a dependency.
    """

    def __init__(self, bus: AgentEventBus) -> None:
        self.bus = bus
        self._handles = []
        self._tool_started_at = {}
        self.attach()

    def attach(self) -> None:
        if self._handles:
            return
        self._handles = [
            self.bus.subscribe(AgentStepEvent, self._on_step),
            self.bus.subscribe(ToolCallPreEvent, self._on_tool_pre),
            self.bus.subscribe(ToolCallPostEvent, self._on_tool_post),
            self.bus.subscribe(PlannerParseErrorEvent, self._on_parse_error),
            self.bus.subscribe(LoopGuardTrippedEvent, self._on_loop_guard),
            self.bus.subscribe(MemorySummarizedEvent, self._on_summarized),
        ]

    def detach(self) -> None:
        for handle in self._handles:
            self.bus.unsubscribe(handle)
        self._handles = []

    def _on_step(self, event: AgentStepEvent) -> None:
        print(
            f"    | step {event.step + 1}/{event.max_steps} "
            f"(history: {event.history_length} messages)"
        )

    def _on_tool_pre(self, event: ToolCallPreEvent) -> None:
        self._tool_started_at[(event.step, event.call_index)] = time.monotonic()
        print(f"    |   -> {event.tool_name}({str(event.tool_input)[:50]})")

    def _on_tool_post(self, event: ToolCallPostEvent) -> None:
        started = self._tool_started_at.pop((event.step, event.call_index), None)
        elapsed = f" in {time.monotonic() - started:.2f}s" if started else ""
        outcome = "ok" if event.succeeded else f"FAILED: {event.error}"
        print(f"    |   <- {event.tool_name} {outcome}{elapsed}")

    def _on_parse_error(self, event: PlannerParseErrorEvent) -> None:
        retrying = "retrying with guidance" if event.will_retry else "giving up"
        print(f"    |   model output was unparseable; {retrying}")

    def _on_loop_guard(self, event: LoopGuardTrippedEvent) -> None:
        print(
            f"    |   loop guard: a repeated call at step {event.step} "
            f"(count {event.count}, threshold {event.threshold})"
        )

    def _on_summarized(self, event: MemorySummarizedEvent) -> None:
        print(
            f"    |   {event.compactor_id} compacted ({event.cause}): "
            f"{len(event.dropped)} messages dropped, "
            f"{len(event.messages)} read in their place"
        )


class FlightRecorder:
    """A per-turn structured record built from the same bus.

    Where AgentMonitor prints and forgets, the recorder keeps every event
    object. After the turn you can render the timeline - which is exactly
    how a production consumer would persist a trace for later audit. The
    events are frozen dataclasses, so what you store is what happened.
    """

    def __init__(self, bus: AgentEventBus) -> None:
        self.turn_events = []
        for event_type in (
            AgentStepEvent,
            ToolCallPreEvent,
            ToolCallPostEvent,
            PlannerParseErrorEvent,
            LoopGuardTrippedEvent,
            MemorySummarizedEvent,
        ):
            bus.subscribe(event_type, self.turn_events.append)

    def new_turn(self) -> None:
        self.turn_events.clear()

    def render(self) -> None:
        if not self.turn_events:
            print("No events recorded yet - ask the agent something first.")
            return
        print(f"\nFlight record of the last turn ({len(self.turn_events)} events):")
        for i, event in enumerate(self.turn_events, start=1):
            print(f"  {i:2d}. {type(event).__name__:24s} {self._describe(event)}")

    @staticmethod
    def _describe(event) -> str:
        """The fields of one stored event worth reading in a timeline."""
        if isinstance(event, AgentStepEvent):
            return f"step={event.step} history_length={event.history_length}"
        if isinstance(event, ToolCallPreEvent):
            return f"step={event.step} {event.tool_name} input={event.tool_input}"
        if isinstance(event, ToolCallPostEvent):
            observation = event.observation.replace("\n", " ")
            return (
                f"step={event.step} {event.tool_name} succeeded={event.succeeded} "
                f'observation="{observation}"'
            )
        if isinstance(event, MemorySummarizedEvent):
            texts: list[str] = []
            for message in event.messages:
                texts.append(message.text.replace("\n", " "))
            joined = " | ".join(texts)
            return (
                f"compactor={event.compactor_id} cause={event.cause} "
                f'dropped={len(event.dropped)} messages="{joined}"'
            )
        if isinstance(event, PlannerParseErrorEvent):
            raw_output = (event.raw_output or "").replace("\n", " ")
            return (
                f"step={event.step} attempt={event.attempt} "
                f'will_retry={event.will_retry} raw_output="{raw_output}"'
            )
        if isinstance(event, LoopGuardTrippedEvent):
            return f"step={event.step} count={event.count} threshold={event.threshold}"
        return repr(event)


async def main() -> None:
    print("Assembling a calculator agent with a live event monitor...\n")

    # One bus, the agent's: its loop, its tool executor's calls and its
    # session log's compactions all arrive on a single subscription surface.
    bus = AgentEventBus()
    monitor = AgentMonitor(bus)
    recorder = FlightRecorder(bus)

    # subscribe takes the event class itself. The class's name as text is
    # not one, and the bus refuses it with EventBusError when it is
    # subscribed, before any event is emitted. A type checker flags the
    # call too, so the line silences it to show the run-time refusal.
    try:
        bus.subscribe("ToolCallPostEvent", print)  # pyright: ignore[reportArgumentType]
    except EventBusError as exc:
        print(f"The bus refused a subscription: {exc}\n")

    llm = ChatModel(
        HuggingFaceAdapter("qwen25-7b", do_sample=False), options={"max_tokens": 512}
    )

    tool_registry = ToolRegistry()
    tool_registry.register_tool(SafeCalculatorTool())
    planner = ReActPlanner(llm, tool_registry)
    planner.prompt_builder.role_definition = RoleDefinition(
        "You are a precise assistant. Use the calculator for any arithmetic."
    )

    # A small max_history_length means a normal conversation compacts
    # within a few turns, so you can watch the MemorySummarizedEvent arrive
    # on the same ticker as the loop events. The agent asks the compactor
    # before each step; the question being answered is kept verbatim, so the
    # agent still answers the right one.
    compactor = SummarizingCompactor(
        llm, max_history_length=8, messages_to_keep_at_end=3
    )

    agent = SimpleAgent(
        llm=llm,
        planner=planner,
        tool_executor=ToolExecutor(tool_registry),
        memory=WorkingMemory(),
        compactor=compactor,
        max_steps=6,
        events=bus,
    )

    async def handle(user_input: str) -> bool:
        """Run one line of input; return False when the session should end."""
        command = user_input.lower()
        if command in ("exit", "quit"):
            print("Goodbye!")
            return False
        if command == "trace":
            recorder.render()
            return True
        if command == "mute":
            monitor.detach()
            print("(ticker muted - the agent still emits, nobody is listening)")
            return True
        if command == "unmute":
            monitor.attach()
            print("(ticker reattached)")
            return True

        recorder.new_turn()
        try:
            response = await agent.arun(user_input)
            print(f"Agent: {response}\n")
        except Exception as exc:
            # Framework errors are typed; a real application would branch
            # on the specific FairlibError subclass here.
            print(f"Agent could not finish: {type(exc).__name__}: {exc}\n")
        return True

    print("Agent ready. Ask it math questions and watch the ticker.")
    print("Commands:  trace  - replay the last turn as a timeline")
    print("           mute   - detach the ticker (agent runs silently)")
    print("           unmute - reattach the ticker")
    print("           exit   - quit\n")

    # The scripted opening: three turns the ticker narrates live, then the
    # flight record of the third turn.
    for scripted in SCRIPTED_OPENING:
        print(f"You (scripted): {scripted}")
        await handle(scripted)

    print("\nYour turn.")
    while True:
        try:
            user_input = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break
        if not user_input:
            continue
        if not await handle(user_input):
            break


if __name__ == "__main__":
    asyncio.run(main())
