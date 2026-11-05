# <NOT_REVIEWED>
"""
A SummarizingCompactor keeps a live agent's view inside a token budget.

Overview:
    A file-reading agent answers four questions under a tight budget. The
    agent asks its compactor once before each step: a huge build.log
    observation is snipped without the model, the conversation is later
    summarized by the model, and after each compaction a re-grounder of the
    demo's own re-reads config.py and the release ticket into the view. The
    last question about both is answerable though the agent never read
    either. A last compaction, forced with a summarizer allowed 8 tokens,
    records nothing.

Teaches:
    - SimpleAgent(compactor=SummarizingCompactor(...)): one compaction at
        most per step, by token budget and message count, snipping long
        observations before it summarizes
    - SummarizingCompactor(max_summary_chars=, generation_options=): the cap
        on the summary kept, and the options of the summarizer's own calls
    - PathArtifactReGrounder(max_chars_per_file=): re-reads files after each
        compaction, keeping at most that many characters of each
    - AbstractArtifactReGrounder: implement refresh to return the messages to
        re-inject; the compactor marks them
    - MemorySummarizedEvent: one event per compaction, with its cause, the
        messages dropped and the messages read in their place
    - session_log.compact(compactor, view): a compaction asked for directly;
        a cut-off summary records nothing and publishes CompactionFailedEvent
    - compactor.bind_event_bus(bus): routes a compactor's own model calls to
        a bus when it runs outside an agent's run

You will see:
    Each step and the compaction before it, and the view after each turn; the
    point is the last answer, which gives MAX_RETRIES from the re-grounded
    config.py and the status from the re-grounded release ticket. Then the
    forced compaction's request, its reply cut off at 8 tokens, its
    CompactionFailedEvent, and a view that reads as it did.

Prerequisites:
    - Packages: pip install "fair-llm[local]"
    - Hardware: a GPU with about 30 GB
    - Model: qwen25-14b; set FAIR_LLM_DEMO_MODEL to override

Run:
    python demos/memory/demo_smarter_compaction.py
"""

from __future__ import annotations

import asyncio
import os
import tempfile
from pathlib import Path
from typing import Sequence

from fairlib import (
    AbstractArtifactReGrounder,
    AgentEventBus,
    AgentStepEvent,
    ChatModel,
    CompactionFailedEvent,
    HuggingFaceAdapter,
    MaxStepsExceeded,
    MemorySummarizedEvent,
    Message,
    ModelInvocationEvent,
    ModelRequestEvent,
    PathArtifactReGrounder,
    PlannerParseError,
    Provenance,
    ReActPlanner,
    ReadFileTool,
    RoleDefinition,
    SimpleAgent,
    SummarizingCompactor,
    ToolCallPostEvent,
    ToolExecutor,
    ToolRegistry,
    WorkingMemory,
)

# qwen25-14b by default: after compaction the 7B model sometimes answers the
# summarized earlier question instead of the one just asked.
MODEL_NAME = os.environ.get("FAIR_LLM_DEMO_MODEL", "qwen25-14b")

# The build log is long on purpose: one read of it is far over the token
# budget. The line the user asks about is the last one, so the snip, which
# keeps the head and the tail of an observation, keeps it.
LOG_LINES = (
    ["BUILD 2026-09-28 started on runner ci-07"]
    + [f"INFO step {i:03d}: compiled module_{i:03d}.py ok" for i in range(1, 301)]
    + ["FINAL STATUS: FAILED - 3 tests failed in test_checkout.py"]
)

# config.py is longer than the re-grounder keeps of it. MAX_RETRIES is on the
# first line, so the head the re-grounder keeps holds it.
CONFIG_LINES = ["MAX_RETRIES = 5", "TIMEOUT_SECONDS = 30"] + [
    f"FEATURE_FLAG_{i:02d} = False" for i in range(1, 41)
]

FIXTURE_FILES = {
    "build.log": "\n".join(LOG_LINES) + "\n",
    "config.py": "\n".join(CONFIG_LINES) + "\n",
    "notes.txt": "Release owner: Dana Reyes. Freeze starts Friday.\n",
    "team.txt": "On call this week: Priya Shah.\n",
}

TURNS = (
    "Read build.log and tell me whether the build passed or failed, and why.",
    "Read notes.txt and tell me who owns the release.",
    "Read team.txt and tell me who is on call this week.",
    "Without reading any file, answer from what is already in this "
    "conversation: what is MAX_RETRIES in config.py, what is the status of "
    "the release ticket, and did the build pass?",
)

# The release ticket lives in the application, not on disk, so no file
# re-grounder can read it.
RELEASE_TICKET = {"id": "REL-42", "status": "blocked on test_checkout.py"}


class ReleaseReGrounder(AbstractArtifactReGrounder):
    """Re-grounds the files the path re-grounder reads, then the release ticket."""

    def __init__(self, files: PathArtifactReGrounder, ticket: dict[str, str]) -> None:
        self.files = files
        self.ticket = ticket

    def refresh(self) -> Sequence[Message]:
        messages = list(self.files.refresh())
        # A user message: the compactor adds it after the conversation
        # began, where the message-role contract accepts no system message.
        # The compactor marks it as re-grounded.
        messages.append(
            Message.user(
                f"Release ticket {self.ticket['id']} from the tracker: "
                f"status {self.ticket['status']}."
            )
        )
        return messages


def on_compaction(event: MemorySummarizedEvent) -> None:
    """Print one compaction: its cause, what it dropped, and what reads in its place."""
    print(
        f"  [memory] {event.compactor_id} compacted, cause={event.cause} "
        f"dropped={len(event.dropped)} in their place={len(event.messages)}"
    )
    verb = "snipped" if event.cause == "snip" else "dropped"
    for message in event.dropped[:1]:
        print(
            f"           {verb} message was {len(message.text)} chars ({message.role})"
        )
    for message in event.messages:
        if event.cause == "snip" and "[snipped" in message.text:
            print(f"           snipped observation now:\n{message.text}")
        elif message.provenance is Provenance.SUMMARY:
            print(f"           summary exchange ({message.role}):\n{message.text}")
        elif message.provenance is Provenance.RE_GROUND:
            print(f"           re-grounded ({message.role}):\n{message.text}")


def on_compaction_failed(event: CompactionFailedEvent) -> None:
    """Print a compaction that recorded nothing; the view reads as it did."""
    print(f"  [memory] {event.compactor_id} recorded nothing: {event.error_type}")
    print(f"           {event.reason}")


def on_model_request(event: ModelRequestEvent) -> None:
    """Print the roles of one request the summarizer sent."""
    print(f"  [model] request to {event.model_name}, roles {', '.join(event.roles)}")


def on_model_call(event: ModelInvocationEvent) -> None:
    """Print how one summarizer call ended and why the model stopped."""
    if event.usage is None:
        print(f"  [model] {event.outcome.name}, no usage reported")
        return
    print(
        f"  [model] {event.outcome.name}, {event.usage.completion_tokens} tokens "
        f"out, done_reason={event.usage.done_reason}"
    )


def on_step(event: AgentStepEvent) -> None:
    """Print each step; a compaction before it is printed just above."""
    print(f"  [step {event.step}] the planner reads {event.history_length} messages")


def on_tool_call(event: ToolCallPostEvent) -> None:
    """Print one tool call and how long its observation is."""
    status = "ok" if event.succeeded else "failed"
    print(
        f"  [{event.tool_name}] {event.tool_input} -> {status}, "
        f"{len(event.observation)} chars"
    )


def show_layout(agent: SimpleAgent, llm: ChatModel, overhead: int, budget: int) -> None:
    """Print the view the next planner step would see, one line per message."""
    history = agent.transcript.messages
    tokens = overhead + sum(llm.estimate_token_count(m.text) for m in history)
    print(
        f"  view: {len(history)} messages, about {tokens} tokens with overhead "
        f"(budget {budget})"
    )
    for message in history:
        tags = []
        if message.importance == "pinned":
            tags.append("pinned")
        if message.provenance is Provenance.RE_GROUND:
            tags.append("re-ground")
        if message.provenance is Provenance.SUMMARY:
            tags.append("summary")
        label = f" [{', '.join(tags)}]" if tags else ""
        print(f"    {message.role:9s}{label}:\n{message.text}")


async def main() -> None:
    print("=== Smarter compaction on a live agent ===\n")
    print(f"Loading {MODEL_NAME} via HuggingFaceAdapter...")
    llm = ChatModel(
        HuggingFaceAdapter(MODEL_NAME, do_sample=False), options={"max_tokens": 256}
    )

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        for name, content in FIXTURE_FILES.items():
            (root / name).write_text(content, encoding="utf-8")

        registry = ToolRegistry()
        registry.register_tool(ReadFileTool(root))
        planner = ReActPlanner(llm, registry)
        planner.prompt_builder.role_definition = RoleDefinition(
            "You are a build assistant. Use read_file to read the files the user "
            "names. Then answer in one short plain sentence. "
            "When the user asks you to answer from memory, do not call any tool."
        )

        # The system prompt and the tool catalog are sent on every step but
        # live outside memory, so the budget counts them as overhead.
        overhead = llm.estimate_token_count(planner.render_system_prompt())
        budget = overhead + 1200
        bus = AgentEventBus()
        compactor = SummarizingCompactor(
            llm,
            max_history_length=10,
            messages_to_keep_at_end=3,
            max_context_tokens=budget,
            overhead_token_count=overhead,
            observation_snip_chars=600,
            # The summary body is cut to 100 characters, so a long summary
            # loses its end: the cap trades recall for budget.
            max_summary_chars=100,
            generation_options={"max_tokens": 160},
            artifact_re_grounder=ReleaseReGrounder(
                PathArtifactReGrounder(
                    [root / "config.py"], max_chars_per_file=200, root=root
                ),
                RELEASE_TICKET,
            ),
        )
        print(
            f"Compactor: max_history_length=10, max_context_tokens={budget} "
            f"(overhead {overhead} measured from the system prompt), "
            "observation_snip_chars=600, max_summary_chars=100, summarizer "
            "max_tokens=160, re-grounding config.py (200 chars) and the "
            "release ticket\n"
        )

        # The agent's session log publishes each compaction on the agent's
        # bus, the same subscription surface as the steps and tool calls.
        agent = SimpleAgent(
            llm=llm,
            planner=planner,
            tool_executor=ToolExecutor(registry),
            memory=WorkingMemory(),
            compactor=compactor,
            max_steps=6,
            events=bus,
        )
        bus.subscribe(MemorySummarizedEvent, on_compaction)
        bus.subscribe(CompactionFailedEvent, on_compaction_failed)
        bus.subscribe(AgentStepEvent, on_step)
        bus.subscribe(ToolCallPostEvent, on_tool_call)

        for turn in TURNS:
            print(f"You: {turn}")
            try:
                print(f"Agent: {await agent.arun(turn)}")
            except (PlannerParseError, MaxStepsExceeded) as exc:
                print(f"Agent: (typed signal from the loop: {type(exc).__name__})")
            show_layout(agent, llm, overhead, budget)
            print()

        # A compaction asked for directly, by a summarizer allowed 8 tokens:
        # its summary is cut off, so the log records nothing and the view
        # reads as it did. The call runs outside a run, so the agent has not
        # bound its bus; binding the compactor to it shows the summarizer's
        # request and its cut-off reply, and binding None detaches it again.
        print("Forcing one compaction with a summarizer allowed 8 tokens:")
        cramped = SummarizingCompactor(
            llm,
            max_history_length=2,
            messages_to_keep_at_end=1,
            generation_options={"max_tokens": 8},
        )
        bus.subscribe(ModelRequestEvent, on_model_request)
        bus.subscribe(ModelInvocationEvent, on_model_call)
        cramped.bind_event_bus(bus)
        before = len(agent.transcript.messages)
        await agent.session_log.compact(cramped, agent.transcript)
        cramped.bind_event_bus(None)
        print(
            f"  view: {before} messages before, {len(agent.transcript.messages)} after"
        )


if __name__ == "__main__":
    asyncio.run(main())
