# demo_agentic_search.py

"""
Agentic search over a file tree with the read-only standard tools (task 6b).

This demo gives a single agent the four standard file tools - list_dir, glob,
grep, and read_file - all confined to one directory, and asks it a question it
can only answer by navigating: find where something is defined, open it, and
report what it found. The agent is not told where the answer lives; it has to
scan, narrow, and read, which is exactly the agentic-search loop these tools
exist to support (Anthropic's recommended default before reaching for
embeddings).

This is a local-model demo. It runs Qwen2.5-14B-Instruct through the
HuggingFaceAdapter, with the SimpleReActPlanner the framework recommends for
local models (a text key-value action format rather than JSON). Agentic search
is multi-step reasoning over tool results, so the model must emit one action at
a time and read each observation before deciding the next move. A model that is
too small tends to hallucinate the whole Thought / Action / Observation
transcript in one generation (the over-generation finding, workplan task 58)
and will not actually drive the tools; a 14B instruct model is the floor where
the loop holds.

Run (downloads the model weights on first use; needs the local compute the lab
machines provide):
    python demos/demo_agentic_search.py
"""

import asyncio
import tempfile
from pathlib import Path

from fairlib import (
    HuggingFaceAdapter,
    ToolRegistry,
    ToolExecutor,
    WorkingMemory,
    SimpleAgent,
    SimpleReActPlanner,
    RoleDefinition,
    GlobTool,
    GrepTool,
    ListDirTool,
    ReadFileTool,
)

# The local model that drives the search. A 14B instruct model is capable
# enough to take one action at a time over the tool results; smaller models
# tend to over-generate the whole loop (workplan task 58).
MODEL_NAME = "Qwen/Qwen2.5-14B-Instruct"


# A small self-contained project the agent will navigate. The answer to the
# question below (the return value of compute_total) lives in billing/invoice.py
# and nowhere is the agent told that - it has to find it.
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
        "def apply_coupon(total, percent):\n"
        "    return total * (1 - percent / 100)\n"
    ),
    "catalog/products.py": (
        "PRODUCTS = {\n"
        '    "widget": 9.99,\n'
        '    "gadget": 14.50,\n'
        "}\n"
    ),
    "notes.txt": "Remember to revisit the tax rate before launch.\n",
}

QUESTION = (
    "In this project, which file defines the function compute_total, and what "
    "does that function return? Use the file tools to find out, then give the "
    "file path and a one-sentence description of the return value."
)


def build_fixture(root: Path) -> None:
    """Write the sample project tree under root."""
    for relative, content in FIXTURE_FILES.items():
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content)


async def main():
    # The local model. max_new_tokens gives each step room for a thought and a
    # single action without inviting the model to spill the whole loop at once.
    print(f"Loading {MODEL_NAME} via the HuggingFaceAdapter (first run downloads weights)...")
    llm = HuggingFaceAdapter(MODEL_NAME, max_new_tokens=512)

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        build_fixture(root)

        # Every file tool is confined to the fixture root granted here. The
        # agent can navigate freely inside it and cannot reach anything above
        # it; a path that tries resolves to a typed tool failure.
        registry = ToolRegistry()
        for tool in (ListDirTool(root), GlobTool(root), GrepTool(root), ReadFileTool(root)):
            registry.register_tool(tool)
        print(f"Tools: {[name for name in registry.get_all_tools()]}")
        print(f"Search root: {root}\n")

        executor = ToolExecutor(registry)
        memory = WorkingMemory()

        # SimpleReActPlanner uses a text key-value action format, which the
        # framework recommends for local models over the JSON ReActPlanner. Its
        # tool_input is a single value, so the role prompt coaches the model to
        # pass a bare value rather than a "field: value" pair or a sentence - a
        # local model otherwise tends to write "pattern: compute_total", which
        # grep then searches for verbatim and misses. The permanent fix is the
        # schema-aware tool catalog in the planner prompt (workplan task 8); this
        # coaching is demo-local and does not touch the framework planner prompt.
        planner = SimpleReActPlanner(llm, registry)
        planner.prompt_builder.role_definition = RoleDefinition(
            "You are a codebase navigator. You answer questions about a project "
            "by searching its files. Work one step at a time: list or glob to "
            "find candidates, grep to locate a symbol, and read the few files "
            "that matter before answering. Do not guess paths you have not seen. "
            "Pass each tool a single bare value as tool_input, never a 'field: "
            "value' pair: to grep for compute_total, write 'tool_input: "
            "compute_total', not 'tool_input: pattern: compute_total'."
        )

        agent = SimpleAgent(
            llm=llm,
            planner=planner,
            tool_executor=executor,
            memory=memory,
            max_steps=12,
        )

        print(f"Question:\n  {QUESTION}\n")
        print("Running agentic search...\n")
        answer = await agent.arun(QUESTION)
        print("=" * 60)
        print("Agent answer:")
        print(answer)
        print("=" * 60)


if __name__ == "__main__":
    asyncio.run(main())
