# <NOT_REVIEWED>
"""
One Pydantic schema writes a tool's catalog entry and validates its input.

Overview:
    A schedule_event tool declares a nested input schema (an object, an enum, a
    list of literals). The demo prints the system prompt with the catalog
    generated from it, sends two malformed calls the executor rejects before the
    tool runs, then lets an agent call the tool. The tool's output schema is a
    ToolOutput of its own, whose render() writes the observation the model reads.

Teaches:
    - AbstractTool: input_schema and output_schema declared as Pydantic models
    - ToolOutput.render: a ToolOutput subclass decides the observation text
    - ToolCallPostEvent.output: the typed value, next to the rendered observation
    - ReActPlanner.render_system_prompt: the prompt the model reads, with catalog
    - ToolInputValidationError: the typed rejection; schema_hint shows the
        expected input
    - UnverifiedCompletionEvent: the agent claimed success with no tool success

You will see:
    The rendered system prompt, the two rejections with their schema_hint, each
    tool call with its typed value and the observation render() made of it, the
    agent's answer and the loop transcript; a malformed first call shows the
    "Expected input for ..." correction there.

Prerequisites:
    - Packages: pip install "fair-llm[local]"
    - Hardware: a GPU with about 16 GB
    - Model: qwen25-7b

Run:
    python demos/custom_tools/demo_tool_catalog_and_validation.py
"""

import asyncio
import enum
from typing import List, Literal

from pydantic import BaseModel, Field

from fairlib import (
    AbstractTool,
    ChatModel,
    HuggingFaceAdapter,
    ReActPlanner,
    SideEffect,
    SimpleAgent,
    ToolCallContext,
    ToolCallPostEvent,
    ToolExecutor,
    ToolInputValidationError,
    ToolOutput,
    ToolRegistry,
    UnverifiedCompletionEvent,
    WorkingMemory,
)

MODEL_NAME = "qwen25-7b"


# --- A deliberately non-trivial schema: nested model + enum + list of literals ---
# This is what exercises the catalog renderer's hard cases. Each piece below
# shows up in the generated catalog without a line of hand-written prompt.


class Location(BaseModel):
    """Where an event happens - a nested object inside the tool input."""

    city: str = Field(description="City name, e.g. Denver.")
    country: str = Field(description="Two-letter country code, e.g. US.")


class Priority(enum.Enum):
    LOW = "low"
    NORMAL = "normal"
    HIGH = "high"


class ScheduleEventInput(BaseModel):
    """The catalog the model reads is generated from this one declaration."""

    title: str = Field(description="Short event title.")
    location: Location = Field(description="Where the event happens.")
    priority: Priority = Field(
        default=Priority.NORMAL, description="How important the event is."
    )
    tags: List[Literal["work", "personal", "urgent"]] = Field(
        default_factory=list, description="Zero or more labels for the event."
    )


class ScheduledEvent(ToolOutput):
    """What schedule_event returns: the booked event as typed fields.

    The executor calls render() to make the observation the model reads. The
    default render() is the JSON form of the fields; this one writes a sentence.
    """

    title: str
    city: str
    country: str
    priority: Priority
    tags: List[str]

    def render(self) -> str:
        tags = ", ".join(self.tags) if self.tags else "none"
        return (
            f"Scheduled '{self.title}' in {self.city}, {self.country} "
            f"at {self.priority.value} priority (tags: {tags})."
        )


class ScheduleEventTool(AbstractTool):
    name = "schedule_event"
    description = "Schedule a calendar event at a location with a priority and tags."
    input_schema = ScheduleEventInput
    output_schema = ScheduledEvent
    side_effect = SideEffect.READ_ONLY

    # context holds this call's run id, call id and workspace; most tools read none of it.
    async def acall(
        self, tool_input: ScheduleEventInput, context: ToolCallContext
    ) -> ToolOutput:
        return ScheduledEvent(
            title=tool_input.title,
            city=tool_input.location.city,
            country=tool_input.location.country,
            priority=tool_input.priority,
            tags=list(tool_input.tags),
        )


QUESTION = (
    "Schedule a high-priority event titled 'Sprint Review' in Denver, US, "
    "tagged work and urgent. Use the schedule_event tool, then confirm what you booked."
)


def show_generated_catalog(planner: ReActPlanner) -> None:
    """Feature 1: print the system prompt the planner sends, its catalog generated from the schema."""
    print(
        "=== Feature 1: Auto-generated catalog (nested model, enum, list of literals) ==="
    )
    print(planner.render_system_prompt())
    print()


async def show_validation_rejection(registry: ToolRegistry) -> None:
    """Feature 2: a malformed call rejected before the tool runs, with the hint it carries."""
    executor = ToolExecutor(registry)
    # 'location' must be an object; passing a bare string is a hard schema mismatch.
    bad_input = {"title": "Sprint Review", "location": "Denver", "priority": "high"}
    print(
        "=== Feature 2: Validation before dispatch (typed error carries the schema) ==="
    )
    print(f"Calling schedule_event with a bad location: {bad_input}")
    try:
        async with executor.run():
            await executor.aexecute("schedule_event", bad_input)
    except ToolInputValidationError as exc:
        print(f"Rejected before the tool ran -> {type(exc).__name__}: {exc}")
        print("schema_hint carried on the error (what the loop echoes back):")
        print(exc.schema_hint)
    print()

    # A key the schema does not declare is refused at every level, not only
    # at the top: the nested Location has no 'zip', so the refusal names the
    # dotted path to the key, and the hint ends with the example input.
    extra_input = {
        "title": "Sprint Review",
        "location": {"city": "Denver", "country": "US", "zip": "80202"},
    }
    print(f"Calling schedule_event with an undeclared nested key: {extra_input}")
    try:
        async with executor.run():
            await executor.aexecute("schedule_event", extra_input)
    except ToolInputValidationError as exc:
        print(f"Rejected before the tool ran -> {type(exc).__name__}: {exc}")
        print(exc.schema_hint)
    print()


def on_tool_call(event: ToolCallPostEvent) -> None:
    """Print one tool call: its typed value and the observation rendered from it."""
    if event.output is None:
        print(f"\n[{event.tool_name}] failed:\n{event.observation}")
        return
    print(f"\n[{event.tool_name}] succeeded")
    print(f"  typed value on event.output ({type(event.output).__name__}):")
    print(f"    {event.output.model_dump_json()}")
    print("  observation the model reads (from render()):")
    print(f"    {event.observation}")


def print_history(agent: SimpleAgent) -> None:
    """Surface the loop transcript, whole, so any in-loop self-correction is visible."""
    print("\n=== Loop transcript (Feature 3 fires here if the model fumbles first) ===")
    for message in agent.memory.stored_history():
        print(f"  [{message.role}]\n{message.text}")


async def main() -> None:
    registry = ToolRegistry()
    registry.register_tool(ScheduleEventTool())

    print(
        f"Loading {MODEL_NAME} via the HuggingFaceAdapter (first run downloads weights)..."
    )
    llm = ChatModel(
        HuggingFaceAdapter(MODEL_NAME, do_sample=False), options={"max_tokens": 512}
    )
    planner = ReActPlanner(llm, registry)

    show_generated_catalog(planner)
    await show_validation_rejection(registry)

    executor = ToolExecutor(registry)
    agent = SimpleAgent(
        llm=llm,
        planner=planner,
        tool_executor=executor,
        memory=WorkingMemory(),
        max_steps=8,
    )

    # Robustness signal: if the model declares success after every tool attempt
    # failed (a weak model that cannot satisfy the schema), the loop emits this
    # so the caller can flag the answer rather than trust it. A capable model
    # never trips it.
    def _on_unverified(event: UnverifiedCompletionEvent) -> None:
        print(
            f"\n[!] UnverifiedCompletionEvent: the agent declared completion after "
            f"{event.tool_attempts} tool attempt(s), 0 succeeded - treat the answer "
            f"as unverified."
        )

    agent.events.subscribe(UnverifiedCompletionEvent, _on_unverified)
    agent.events.subscribe(ToolCallPostEvent, on_tool_call)

    print("=" * 70)
    print(f"Question:\n  {QUESTION}\n")
    print(
        "Running the agent (it learns the tool's fields from the generated catalog)...\n"
    )
    answer = await agent.arun(QUESTION)
    print("\nAgent answer:")
    print(answer)
    print_history(agent)
    print("=" * 70)


if __name__ == "__main__":
    asyncio.run(main())
