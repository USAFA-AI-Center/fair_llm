# <REVIEWED_APPROVED>
# demos/file_tools/demo_agentic_search.py
"""
An agent answers questions about a file tree by searching it.

Overview:
    The demo writes a small project into a temporary folder and gives one
    agent ListDirTool, GlobTool, GrepTool and ReadFileTool, all confined to
    that folder. It asks six questions, one per file, each with a fresh
    agent and session log, so the agent finds every answer by searching and
    reading.

Teaches:
    - ListDirTool, GlobTool, GrepTool and ReadFileTool: read-only file tools
        confined to one folder
    - ToolCallPostEvent.output: each call's typed result, printed by its fields
    - AgentEventBus: one bus shared by every question's agent

You will see:
    Each tool call with its input and the fields of its typed result (the
    paths matched, the lines grepped, the text read),
    then the agent's answer, which names the files it drew on.

Prerequisites:
    - Packages: pip install "fair-llm[local]"
    - Hardware: two GPUs, about 60 GB in total
    - Model: qwen3-coder-30b; set FAIR_LLM_DEMO_MODEL to override

Run:
    python demos/file_tools/demo_agentic_search.py
"""

import asyncio
import os
import tempfile
from pathlib import Path

from fairlib import (
    AgentEventBus,
    ChatModel,
    DirListing,
    FileContent,
    GlobMatches,
    GlobTool,
    GrepResult,
    GrepTool,
    HuggingFaceAdapter,
    ListDirTool,
    MaxStepsExceeded,
    ReActPlanner,
    ReadFileTool,
    RoleDefinition,
    SimpleAgent,
    ToolCallPostEvent,
    ToolExecutor,
    ToolRegistry,
)

# The local model that drives the search
MODEL_NAME = os.getenv("FAIR_LLM_DEMO_MODEL", "qwen3-coder-30b")

# The most bytes of a file one read_file call returns
READ_MAX_BYTES = 4096

# A small self-contained project the agent will navigate. Every QUESTION below
# is answerable from exactly one of these files
FIXTURE_FILES = {
    "README.md": (
        "# Storefront\n\n"
        "A toy order-processing package. Pricing lives under billing/.\n"
    ),
    "billing/__init__.py": "from .invoice import compute_total\n",
    "billing/invoice.py": (
        "TAX_RATE = 0.08\n\n"
        "def compute_total(subtotal, shipping):\n"
        '    """Return the grand total: subtotal plus tax plus shipping."""\n'
        "    tax = subtotal * TAX_RATE\n"
        "    return subtotal + tax + shipping\n"
    ),
    "billing/discounts.py": (
        "def apply_coupon(total, percent):\n    return total * (1 - percent / 100)\n"
    ),
    "catalog/products.py": (
        'PRODUCTS = {\n    "widget": 9.99,\n    "gadget": 14.50,\n}\n'
    ),
    "notes.txt": "TODO: revisit the tax rate before launch.\n",
}

# One question per file in FIXTURE_FILES, each phrased by content rather than by
# path so the agent has to search for the file that answers it. Order roughly
# follows the tree, but the agent receives only the question text.
QUESTIONS = [
    "What is this project, according to its README, and where does the README "
    "say the pricing code lives? Give the file path you found this in.",
    "What single name does the billing package make importable directly from "
    "the package itself? Name the file that decides this.",
    "Which file defines the function compute_total, and what does that function "
    "return? Give the file path and a one-sentence description of the return value.",
    "Does this project have any coupon or discount logic? Name the function, the "
    "file it lives in, and explain what it computes.",
    "What products does this project sell, and at what price each? Give the file "
    "that lists them.",
    "Is there any outstanding note or to-do recorded in the project before "
    "launch? Quote it and give the file it is in.",
]


def on_tool_call(event: ToolCallPostEvent) -> None:
    """Print one tool call: the tool, its input, and the fields of its typed result."""
    print(f"  [{event.tool_name}] {event.tool_input!r}")
    output = event.output
    if isinstance(output, DirListing):
        print(f"    DirListing of {output.path or '.'}: {len(output.entries)} entries")
        for entry in output.entries:
            kind = "dir " if entry.is_dir else "file"
            print(f"      {kind} {entry.name} ({entry.size_bytes} bytes)")
    elif isinstance(output, GlobMatches):
        print(
            f"    GlobMatches for {output.pattern!r}: {len(output.matches)} paths, "
            f"truncated={output.truncated}"
        )
        for match in output.matches:
            print(f"      {match.path}")
    elif isinstance(output, GrepResult):
        print(
            f"    GrepResult for /{output.pattern}/: {output.searched_count} "
            f"files searched, {len(output.matches)} lines, "
            f"truncated={output.truncated}"
        )
        for match in output.matches:
            print(f"      {match.path}:{match.line_number}: {match.line}")
    elif isinstance(output, FileContent):
        print(
            f"    FileContent of {output.path}: {output.returned_lines} lines from "
            f"line {output.start_line}, {output.size_bytes} bytes on disk, "
            f"truncated={output.truncated}"
        )
        for line in output.content.splitlines():
            print(f"      {line}")
    else:
        # A failed call has no output; the observation is what the model read.
        print(f"    failed:\n{event.observation}")


def build_fixture(root: Path) -> None:
    """Write the sample project tree under root."""
    for relative, content in FIXTURE_FILES.items():
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content)


async def main():
    # The local model. max_tokens gives each step room for a thought and a
    # single action without inviting the model to spill the whole loop at once.
    print(
        f"Loading {MODEL_NAME} via the HuggingFaceAdapter (first run downloads weights)..."
    )
    llm = ChatModel(
        HuggingFaceAdapter(MODEL_NAME, do_sample=False), options={"max_tokens": 512}
    )

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        build_fixture(root)

        # Every file tool is confined to the fixture root granted here. The
        # agent can navigate freely inside it and cannot reach anything above it.
        registry = ToolRegistry()
        for tool in (
            ListDirTool(root),
            GlobTool(root),
            GrepTool(root),
            ReadFileTool(root, max_bytes=READ_MAX_BYTES),
        ):
            registry.register_tool(tool)

        print(f"Tools: {[name for name in registry.get_all_tools()]}")
        print(f"Search root: {root}\n")

        executor = ToolExecutor(registry)

        # Initialize the ReActPlanner and give the agent a defined role
        planner = ReActPlanner(llm, registry)
        planner.prompt_builder.role_definition = RoleDefinition(
            "You are a codebase navigator. You answer questions about a project "
            "by searching its files."
        )

        # One bus for every question's agent: the executor is shared, and an
        # executor serves one bus, so the ticker subscribes once.
        bus = AgentEventBus()
        bus.subscribe(ToolCallPostEvent, on_tool_call)

        for index, question in enumerate(QUESTIONS, start=1):
            print("=" * 60)
            print(f"Question {index}/{len(QUESTIONS)}:\n  {question}\n")
            print("Running agentic search...\n")
            # A fresh agent and session log per question: nothing found for
            # an earlier question is in context, so each answer must be searched.
            agent = SimpleAgent(
                llm=llm,
                planner=planner,
                tool_executor=executor,
                max_steps=12,
                events=bus,
            )
            try:
                answer = await agent.arun(question)
            except MaxStepsExceeded as exc:
                print(f"Agent could not finish: {type(exc).__name__}: {exc}")
                continue
            print("Agent answer:")
            print(answer)
        print("=" * 60)


if __name__ == "__main__":
    asyncio.run(main())
