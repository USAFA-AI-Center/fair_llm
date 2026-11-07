# <NOT_REVIEWED>
"""
An authorizer asks a person before every write, and the person answers in process.

Overview:
    A note-taking tool is MUTATING, and an authorizer answers Ask for every
    mutating call. The security manager holds an input channel, the
    application's connection to a person; here the person is a few lines of
    the application's own code that approve every note, and that can step
    away. First an agent saves a note and the person approves it. Then the
    person steps away and a manager delegates a note to a scribe worker. The
    worker runs under a manager derived from the team's, which shares the
    channel, so the worker's Ask reaches the same person. A delegation cannot
    pause, so an Ask nobody answers is a deny: the worker's model reads the
    refusal and the manager still finishes its run.

Teaches:
    - Authorizer and Ask: a policy that wants a person's approval for a call
    - InputChannel: the one async member, request, that puts an
        InputRequest to a person and returns an InputResponse or Unavailable
    - SecurityManager(input_channel=): where the channel is passed; a
        manager derived for a worker shares it
    - AuthorizationEvent.decided_by: "person" when a person's answer decided
    - In a worker, an Ask nobody can answer is a deny, not a pause

You will see:
    For each run, what the person was asked and whether they answered, each
    verdict and who decided it, the observation each model read for the note
    tool, the run's answer, and the notes saved so far.

Prerequisites:
    - Packages: pip install "fair-llm[local]"
    - Hardware: a GPU with about 30 GB
    - Model: qwen25-14b; set FAIR_LLM_DEMO_MODEL to override

Run:
    python demos/security/demo_ask_before_writes.py
"""

from __future__ import annotations

import asyncio
import os
from typing import Dict, Union

from pydantic import BaseModel, Field

from fairlib import (
    AbstractTool,
    AgentEventBus,
    Allow,
    Ask,
    AuthorizationEvent,
    AuthorizationRequest,
    Authorizer,
    CapabilityBag,
    ChatModel,
    Decision,
    HuggingFaceAdapter,
    InputChannel,
    InputRequest,
    InputResponse,
    LocalWorkspace,
    ReActPlanner,
    SecurityManager,
    SideEffect,
    SimpleAgent,
    TextResult,
    ToolCallContext,
    ToolCallPostEvent,
    ToolExecutor,
    ToolOutput,
    ToolRegistry,
    Unavailable,
    WorkerAgentTool,
    build_worker_manager,
)

MODEL_NAME = os.environ.get("FAIR_LLM_DEMO_MODEL", "qwen25-14b")

# The notebook the tool writes to, kept in memory for the demo.
NOTES: Dict[str, str] = {}


class NoteInput(BaseModel):
    title: str = Field(description="A short title for the note")
    text: str = Field(description="What the note says")


class SaveNoteTool(AbstractTool):
    name = "save_note"
    description = "Save a note under a title in the notebook."
    input_schema = NoteInput
    output_schema = TextResult
    # A write: the authorizer below asks a person before every call of it.
    side_effect = SideEffect.MUTATING

    async def acall(
        self, tool_input: NoteInput, context: ToolCallContext
    ) -> ToolOutput:
        NOTES[tool_input.title] = tool_input.text
        return TextResult(result=f"Saved the note '{tool_input.title}'.")


class AskBeforeWrites(Authorizer):
    """Lets every read run, and asks a person before every write."""

    name = "ask-before-writes"

    async def authorize(self, request: AuthorizationRequest) -> Decision:
        if request.side_effect is SideEffect.MUTATING:
            return Ask(f"May {request.tool_name} run?")
        return Allow()


class NotebookOwner(InputChannel):
    """The person who owns the notebook, as the application reaches them.

    A real application would show the request in a console, a chat window or
    a review queue. This one answers in process: it approves every note, and
    while away it cannot answer at all.
    """

    def __init__(self) -> None:
        self.away = False

    async def request(self, request: InputRequest) -> Union[InputResponse, Unavailable]:
        print(f"  person is asked: {request.prompt} {request.tool_input}")
        if self.away:
            print("  person: (away, no answer)")
            return Unavailable()
        print("  person answers: yes")
        return InputResponse(request.request_id, allowed=True)


def on_verdict(event: AuthorizationEvent) -> None:
    """Print the final verdict on one call and who decided it."""
    who = event.decided_by or "the chain"
    print(f"  [{event.tool_name}] verdict: {event.kind} by {who}")


def on_tool_call(event: ToolCallPostEvent) -> None:
    """Print the observation a model read for one call of the note tool."""
    if event.tool_name == "save_note":
        print(f"  [{event.tool_name}] observation: {event.observation}")


def build_scribe(llm: ChatModel, bus: AgentEventBus) -> SimpleAgent:
    """A worker that writes notes; it holds no manager of its own."""
    registry = ToolRegistry()
    registry.register_tool(SaveNoteTool())
    return SimpleAgent(
        llm,
        ReActPlanner(llm, registry),
        tool_executor=ToolExecutor(registry),
        events=bus,
        max_steps=4,
        role_description="Scribe: saves the note it is asked to save.",
    )


async def main() -> None:
    print(f"Loading {MODEL_NAME} via the HuggingFaceAdapter...")
    llm = ChatModel(
        HuggingFaceAdapter(MODEL_NAME, do_sample=False), options={"max_tokens": 256}
    )

    bus = AgentEventBus()
    bus.subscribe(AuthorizationEvent, on_verdict)
    bus.subscribe(ToolCallPostEvent, on_tool_call)

    # One manager for every run: the policy, the person, and the team's bag.
    # A worker runs under a manager derived from it with the bag, which keeps
    # the authorizers and shares the input channel.
    person = NotebookOwner()
    team_bag = CapabilityBag.from_grants(
        tools=["scribe", "save_note"], models=[llm.describe_config().model_name]
    )
    security = SecurityManager(
        LocalWorkspace(),
        authorizers=[AskBeforeWrites()],
        input_channel=person,
        capability_bag=team_bag,
    )

    print("\n1. An agent saves a note, and the person approves it")
    registry = ToolRegistry()
    registry.register_tool(SaveNoteTool())
    agent = SimpleAgent(
        llm,
        ReActPlanner(llm, registry),
        tool_executor=ToolExecutor(registry, security_manager=security),
        events=bus,
        max_steps=4,
    )
    answer = await agent.arun(
        "Save a note titled 'groceries' that says: eggs, milk, bread."
    )
    print(f"Answer: {answer}")
    print(f"Notes: {NOTES}")

    print(
        "\n2. The person steps away: a delegation cannot pause, so an Ask nobody answers is a deny"
    )
    person.away = True
    scribe = build_scribe(llm, bus)
    scribe_tool = WorkerAgentTool(
        scribe, name="scribe", description=scribe.role_description
    )
    manager = build_worker_manager(
        llm,
        [scribe_tool],
        events=bus,
        security_manager=security,
        capability_bag=team_bag,
    )
    answer = await manager.arun(
        "Have the scribe save a note titled 'standup' that says: moved to 10am."
    )
    print(f"Answer: {answer}")
    print(f"Notes: {NOTES}")


if __name__ == "__main__":
    asyncio.run(main())
