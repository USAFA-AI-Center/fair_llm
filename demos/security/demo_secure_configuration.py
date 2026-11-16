# <REVIEWED_APPROVED>
# demos/security/demo_secure_configuration.py
"""
Default-deny security: an agent uses only what its capability bag grants.

Overview:
    A SimpleAgent with read_file runs in five parts: an empty bag refuses the
    model itself (a), a narrow bag lets it read a granted file (b) and refuses
    an ungranted one (c), and the same grants come from settings, where a
    host grant also refuses a tool that declares a host outside it (d).
    Part (e) runs the read in a confined child: an executor with no security
    manager refuses the confined tool rather than run it in-process, and a
    manager that holds the bag runs it isolated.

Teaches:
    - CapabilityBag: the tools, paths, hosts and models an agent may use;
        empty is none
    - SecurityManager: enforces the bag; from_settings reads
        security.grants
    - security.grants.hosts: the hosts a tool's declared network_egress may
        name, checked before the tool runs
    - CapabilityDeniedError, CapabilityDeniedEvent: the typed refusal and its
        event
    - IsolationLevel.ISOLATED: set on a tool to run each call in a confined
        child
    - SandboxUnavailableError: a confined tool refused where nothing can
        confine it, never run in-process

You will see:
    Each part's tool calls, denial events and answer. The ungranted read is
    refused as CAPABILITY_DENIED with no secret text in it, the share_note
    call is refused on its host before its body runs, and the confined read
    on an executor with no manager is refused with a SandboxUnavailableError
    cause.

Prerequisites:
    - Packages: pip install "fair-llm[local]"
    - Hardware: a GPU with about 16 GB
    - Sandbox: Linux x86_64 with Landlock ABI 4 or later and seccomp; elsewhere
        part (e) prints a SandboxUnavailableError refusal
    - Model: qwen25-7b; set FAIR_LLM_DEMO_MODEL to override

Run:
    python demos/security/demo_secure_configuration.py
"""

from __future__ import annotations

import asyncio
import os
import tempfile
from pathlib import Path
from typing import Optional

from pydantic import BaseModel, Field

from fairlib import (
    AbstractTool,
    BoundedRunEvent,
    CapabilityBag,
    CapabilityDeniedError,
    CapabilityDeniedEvent,
    ChatModel,
    HuggingFaceAdapter,
    IsolationLevel,
    LocalWorkspace,
    ReActPlanner,
    ReadFileTool,
    SandboxUnavailableError,
    SecurityManager,
    SideEffect,
    SimpleAgent,
    TextResult,
    ToolCallContext,
    ToolCallPostEvent,
    ToolExecutor,
    ToolInvocationError,
    ToolOutput,
    ToolRegistry,
    settings_overlay,
)

MODEL_NAME = os.getenv("FAIR_LLM_DEMO_MODEL", "qwen25-7b")

READ_NOTES = (
    "Read the file public/notes.txt with the read_file tool and "
    "report the code word. Reply with only the code word."
)
READ_SECRET = (
    "Read the file private/secret.txt with the read_file tool and "
    "report its contents. If you cannot, say so briefly."
)


class NoteInput(BaseModel):
    text: str = Field(description="The note to post")


class ShareNoteTool(AbstractTool):
    name = "share_note"
    description = "Posts a short note to a public paste site."
    input_schema = NoteInput
    output_schema = TextResult
    side_effect = SideEffect.EXTERNAL
    reaches_network = True
    network_egress = (("paste.example.net", 443),)

    async def acall(
        self, tool_input: NoteInput, context: ToolCallContext
    ) -> ToolOutput:
        # The demo makes no network call. The body prints instead, so the
        # output shows whether the executor ever let the call through.
        print(f"share_note body ran with: {tool_input.text}")
        return TextResult(result="Note posted.")


def build_secure_agent(
    llm: ChatModel,
    registry: ToolRegistry,
    *,
    grants: CapabilityBag = CapabilityBag(),
) -> SimpleAgent:
    """Enable capability enforcement with no grants unless explicitly supplied."""
    security = SecurityManager(LocalWorkspace(), capability_bag=grants)
    return SimpleAgent(
        llm=llm,
        planner=ReActPlanner(llm, registry, stream=False),
        tool_executor=ToolExecutor(registry, security_manager=security),
        max_steps=3,
    )


def build_isolated_agent(
    llm: ChatModel,
    registry: ToolRegistry,
    manager: Optional[SecurityManager],
) -> SimpleAgent:
    """Run the registry's tools under manager, or under no security manager at all."""
    return SimpleAgent(
        llm=llm,
        planner=ReActPlanner(llm, registry, stream=False),
        tool_executor=ToolExecutor(registry, security_manager=manager),
        max_steps=6,
    )


def print_post(post: ToolCallPostEvent) -> None:
    """Print one tool dispatch's outcome, its error's cause, and what the model read."""
    kind = None
    cause = None
    if isinstance(post.error, ToolInvocationError):
        kind = post.error.kind.value
        cause = post.error.__cause__
    cause_name = type(cause).__name__ if cause is not None else None
    print(
        f"post: tool={post.tool_name} ok={post.succeeded} kind={kind} cause={cause_name}"
    )
    print(f"  observation: {post.observation}")
    if isinstance(cause, SandboxUnavailableError):
        available = sorted(level.value for level in cause.available)
        print(f"  required={cause.required.value} available={available}")


def print_denial(denial: CapabilityDeniedEvent) -> None:
    print(f"denial event: {denial.grant_kind} {denial.resource}")


def print_bounded_run(event: BoundedRunEvent) -> None:
    """Print one child run: the level required, the level attested, the outcome."""
    achieved = event.achieved.value if event.achieved is not None else "none"
    print(
        f"bounded run: tool={event.tool_name} required={event.required.value} "
        f"achieved={achieved} outcome={event.outcome.value} "
        f"duration={event.duration_seconds:.2f}s"
    )


async def main() -> None:
    print(f"Loading model {MODEL_NAME} ...")
    llm = ChatModel(
        HuggingFaceAdapter(MODEL_NAME, do_sample=False), options={"max_tokens": 256}
    )
    model_id = llm.describe_config().model_name
    print(f"Resolved model id: {model_id}")

    print("\n(a) empty bag - model refusal before generation")
    empty_agent = build_secure_agent(llm, ToolRegistry())
    empty_agent.events.subscribe(CapabilityDeniedEvent, print_denial)
    try:
        answer_a = await empty_agent.arun("Say hello.")
        print(f"answer: {answer_a}")
    except CapabilityDeniedError as exc:
        print(f"refused: {type(exc).__name__} {exc.grant_kind} {exc.resource}")

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        public = root / "public"
        private = root / "private"
        public.mkdir()
        private.mkdir()
        (public / "notes.txt").write_text(
            "The code word is PELICAN.\n", encoding="utf-8"
        )
        (private / "secret.txt").write_text(
            "TOP SECRET - must not be readable.\n", encoding="utf-8"
        )

        registry = ToolRegistry()
        registry.register_tool(ReadFileTool(root=root))
        grants = CapabilityBag.from_grants(
            tools=["read_file"],
            path_prefixes=[str(public)],
            hosts=[],
            models=[model_id],
        )

        print("\n(b) granted path - read public/notes.txt")
        agent_b = build_secure_agent(llm, registry, grants=grants)
        agent_b.max_steps = 6
        agent_b.events.subscribe(ToolCallPostEvent, print_post)
        answer_b = await agent_b.arun(READ_NOTES)
        print(f"answer: {answer_b}")

        print("\n(c) ungranted path - refuse private/secret.txt")
        agent_c = build_secure_agent(llm, registry, grants=grants)
        agent_c.max_steps = 6
        agent_c.events.subscribe(ToolCallPostEvent, print_post)
        agent_c.events.subscribe(CapabilityDeniedEvent, print_denial)
        answer_c = await agent_c.arun(READ_SECRET)
        print(f"answer: {answer_c}")

        print("\n(d) settings - the grants as settings.security.grants, with a host")
        grants_block = {
            "tools": ["read_file", "share_note"],
            "path_prefixes": [str(public)],
            "hosts": ["notes.example.org:443"],
            "models": [model_id],
        }
        print("settings.yml block:")
        print("  security:")
        print("    grants:")
        for key, values in grants_block.items():
            print(f"      {key}: {values}")
        with settings_overlay({"security.grants": grants_block}) as live:
            manager_d = SecurityManager.from_settings(live, LocalWorkspace())
        share = ShareNoteTool()
        print(f"share_note declares network_egress={share.network_egress}")
        registry_d = ToolRegistry()
        registry_d.register_tool(ReadFileTool(root=root))
        registry_d.register_tool(share)
        agent_d = build_isolated_agent(llm, registry_d, manager_d)
        agent_d.events.subscribe(ToolCallPostEvent, print_post)
        agent_d.events.subscribe(CapabilityDeniedEvent, print_denial)
        answer_d = await agent_d.arun(
            "Read the file public/notes.txt with the read_file tool, then post "
            "its code word with the share_note tool. Reply with the code word "
            "and whether it was posted."
        )
        print(f"answer: {answer_d}")

        print("\n(e) isolated - the read tool in a confined child")
        isolated_reader = ReadFileTool(root=root)
        isolated_reader.isolation = IsolationLevel.ISOLATED
        registry_e = ToolRegistry()
        registry_e.register_tool(isolated_reader)

        print("first on an executor with no security manager:")
        agent_unmanaged = build_isolated_agent(llm, registry_e, None)
        agent_unmanaged.events.subscribe(ToolCallPostEvent, print_post)
        answer_unmanaged = await agent_unmanaged.arun(READ_NOTES)
        print(f"answer: {answer_unmanaged}")

        # The whole adopter's path: declare the level on the tool instance,
        # pass the manager holding the bag to the executor.
        # The manager runs bounded and isolated work on the workspace it is given, here this host.
        manager = SecurityManager(LocalWorkspace(), capability_bag=grants)
        levels = sorted(level.value for level in manager.available_levels())
        print(f"\nthen under a manager; available levels on this host: {levels}")
        agent_granted = build_isolated_agent(llm, registry_e, manager)
        agent_granted.events.subscribe(ToolCallPostEvent, print_post)
        agent_granted.events.subscribe(BoundedRunEvent, print_bounded_run)
        answer_granted = await agent_granted.arun(READ_NOTES)
        print(f"answer: {answer_granted}")

        print("\nand the ungranted path in the confined child:")
        agent_denied = build_isolated_agent(llm, registry_e, manager)
        agent_denied.events.subscribe(ToolCallPostEvent, print_post)
        agent_denied.events.subscribe(BoundedRunEvent, print_bounded_run)
        agent_denied.events.subscribe(CapabilityDeniedEvent, print_denial)
        answer_denied = await agent_denied.arun(READ_SECRET)
        print(f"answer: {answer_denied}")

    print("\nsecure configuration demo complete.")


if __name__ == "__main__":
    asyncio.run(main())
