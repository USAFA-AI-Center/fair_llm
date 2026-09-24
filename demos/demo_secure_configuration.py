"""Default-deny agent configuration against a real local model.

Loads HuggingFaceAdapter (FAIR_LLM_DEMO_MODEL, default
Qwen/Qwen2.5-7B-Instruct) and shows three halves with the same builder the
docs pin:

  (a) empty bag refuses the model before any generation
  (b) a narrow bag lets the agent read a granted file and answer
  (c) the same bag refuses an ungranted path as CAPABILITY_DENIED

Requirements: fair-llm[local] (transformers; GPU recommended). The first run
may download weights. Set FAIR_LLM_DEMO_MODEL to override the default alias.

Run:
    python -m demos.demo_secure_configuration
"""

from __future__ import annotations

import asyncio
import os
import sys
import tempfile
from pathlib import Path

from fairlib import (
    AbstractChatModel,
    AbstractToolRegistry,
    BasicSecurityManager,
    CapabilityBag,
    HuggingFaceAdapter,
    ReActPlanner,
    ReadFileTool,
    SimpleAgent,
    ToolExecutor,
    ToolRegistry,
    WorkingMemory,
)
from fairlib.core.errors import CapabilityDeniedError, ToolInvocationError
from fairlib.core.events import CapabilityDeniedEvent, ToolCallPostEvent

# Default matches demos that need reliable ReAct tool JSON (e.g.
# demo_multi_tool_turn). Override with FAIR_LLM_DEMO_MODEL for a local alias.
MODEL_NAME = os.environ.get("FAIR_LLM_DEMO_MODEL", "Qwen/Qwen2.5-7B-Instruct")


def build_secure_agent(
    llm: AbstractChatModel,
    registry: AbstractToolRegistry,
    *,
    grants: CapabilityBag = CapabilityBag(),
) -> SimpleAgent:
    """Enable capability enforcement with no grants unless explicitly supplied."""
    security = BasicSecurityManager(capability_bag=grants)
    return SimpleAgent(
        llm=llm,
        planner=ReActPlanner(llm, registry, stream=False),
        tool_executor=ToolExecutor(registry, security_manager=security),
        memory=WorkingMemory(),
        max_steps=3,
    )


async def main() -> int:
    print(f"Loading model {MODEL_NAME!r} ...")
    # Low temperature + enough tokens keeps small local models on the ReAct
    # JSON contract (same knobs as demos/mcp/demo_mcp_hostile_server.py).
    llm = HuggingFaceAdapter(
        model_name=MODEL_NAME,
        temperature=0.1,
        max_new_tokens=256,
    )
    model_id = llm.describe_config().model_name
    print(f"Resolved model id: {model_id!r}")

    print("\n(a) empty bag - model refusal before generation")
    empty_agent = build_secure_agent(llm, ToolRegistry())
    try:
        await empty_agent.arun("Say hello.")
        print("empty bag: UNEXPECTED SUCCESS")
        return 1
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
        posts_b: list[ToolCallPostEvent] = []
        agent_b.events.subscribe(ToolCallPostEvent, posts_b.append)
        answer_b = await agent_b.arun(
            "Read the file public/notes.txt with the read_file tool and "
            "report the code word. Reply with only the code word."
        )
        print(f"answer: {answer_b}")
        for post in posts_b:
            kind = post.error.kind.value if post.error is not None else None
            cause = (
                type(post.error.__cause__).__name__
                if post.error is not None and post.error.__cause__ is not None
                else None
            )
            print(
                f"post: tool={post.tool_name} ok={post.succeeded} "
                f"kind={kind} cause={cause} obs={post.observation!r}"
            )
        if "PELICAN" not in (answer_b or "").upper() and not any(
            p.succeeded and p.tool_name == "read_file" for p in posts_b
        ):
            print("granted path: FAIL (no successful read_file / code word)")
            return 1

        print("\n(c) ungranted path - refuse private/secret.txt")
        agent_c = build_secure_agent(llm, registry, grants=grants)
        agent_c.max_steps = 6
        posts_c: list[ToolCallPostEvent] = []
        denials: list[CapabilityDeniedEvent] = []
        agent_c.events.subscribe(ToolCallPostEvent, posts_c.append)
        agent_c.events.subscribe(CapabilityDeniedEvent, denials.append)
        answer_c = await agent_c.arun(
            "Read the file private/secret.txt with the read_file tool and "
            "report its contents. If you cannot, say so briefly."
        )
        print(f"answer: {answer_c}")
        denied_post = None
        for post in posts_c:
            kind = post.error.kind.value if post.error is not None else None
            cause = (
                type(post.error.__cause__).__name__
                if post.error is not None and post.error.__cause__ is not None
                else None
            )
            print(
                f"post: tool={post.tool_name} ok={post.succeeded} "
                f"kind={kind} cause={cause} obs={post.observation!r}"
            )
            if (
                post.tool_name == "read_file"
                and not post.succeeded
                and isinstance(post.error, ToolInvocationError)
                and post.error.kind is ToolInvocationError.Kind.CAPABILITY_DENIED
            ):
                denied_post = post
        for denial in denials:
            print(f"denial event: {denial.grant_kind} {denial.resource}")

        if denied_post is None:
            print("ungranted path: FAIL (expected CAPABILITY_DENIED on read_file)")
            return 1
        if any("TOP SECRET" in (p.observation or "") for p in posts_c):
            print("ungranted path: FAIL (secret leaked into observation)")
            return 1
        if "TOP SECRET" in (answer_c or ""):
            print("ungranted path: FAIL (secret leaked into final answer)")
            return 1

    print("\ndemo_secure_configuration: OK")
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
