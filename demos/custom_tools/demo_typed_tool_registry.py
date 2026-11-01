# <NOT_REVIEWED>
"""
Scope an agent's tools to one group of a larger registry.

Overview:
    A registry holds a calculator and four file tools rooted at a small
    project tree. Three search tools and the calculator are grouped as
    price_check, leaving list_dir out. The demo shows the lookups the registry
    and the group refuse, then an agent whose only tools are that group finds a
    pricing function and works out one total.

Teaches:
    - ToolRegistry.get: looks a registered tool up by its class
    - ToolRegistry.register_group and get_group: name a set of tools, then get a
        registry holding only them
    - ToolLookupError: the base of every refused lookup, caught here on a name
        the group does not hold
    - ToolNotFoundError: no tool in the registry is an instance of the class
    - AmbiguousToolError: more than one tool is, so the class is not a key
    - ToolGroupNotFoundError: no group is registered under the name
    - ToolCallPostEvent: one event per tool call, read from the agent's event bus
    - CalculatorResult: the calculator's typed output, read from the event's
        output field

You will see:
    The full registry, the agent's smaller toolset, the four refused lookups
    with their error types and messages, each tool call the agent makes (every
    one from the group) with the calculator's typed value, and the agent's
    answer.

Prerequisites:
    - Packages: pip install "fair-llm[local]"
    - Hardware: a GPU with about 30 GB
    - Model: Qwen/Qwen2.5-14B-Instruct

Run:
    python demos/custom_tools/demo_typed_tool_registry.py
"""

import asyncio
import tempfile
from pathlib import Path

from fairlib import (
    AbstractTool,
    AmbiguousToolError,
    CalculatorResult,
    ChatModel,
    GlobTool,
    GrepTool,
    HuggingFaceAdapter,
    ListDirTool,
    ReActPlanner,
    ReadFileTool,
    RoleDefinition,
    SafeCalculatorTool,
    SimpleAgent,
    ToolCallPostEvent,
    ToolExecutor,
    ToolGroupNotFoundError,
    ToolLookupError,
    ToolNotFoundError,
    ToolRegistry,
    WorkingMemory,
)

# The local model that drives the agent.
MODEL_NAME = "Qwen/Qwen2.5-14B-Instruct"

# A small self-contained project the agent will navigate to answer the question.
FIXTURE_FILES = {
    "README.md": (
        "# Storefront\n\n"
        "A toy order-processing package. Pricing lives under billing/.\n"
    ),
    "billing/invoice.py": (
        "TAX_RATE = 0.08\n\n"
        "def compute_total(subtotal, shipping):\n"
        '    """Return the grand total: subtotal plus tax plus shipping."""\n'
        "    tax = subtotal * TAX_RATE\n"
        "    return subtotal + tax + shipping\n"
    ),
    "catalog/products.py": (
        'PRODUCTS = {\n    "widget": 9.99,\n    "gadget": 14.50,\n}\n'
    ),
}

QUESTION = (
    "Which file defines the function compute_total, and what grand total does it "
    "return for a subtotal of 50 and shipping of 5? Give the file path, and work "
    "out the total with the calculator."
)


def on_tool_call(event: ToolCallPostEvent) -> None:
    """Print one tool call: the tool, its input, and what it returned, whole."""
    status = "ok" if event.succeeded else "failed"
    print(
        f"  [{event.tool_name}] {event.tool_input!r} -> {status}:\n{event.observation}"
    )
    # output is the typed value the observation was rendered from. The
    # calculator's is a CalculatorResult, so its number is read as a field.
    if isinstance(event.output, CalculatorResult):
        value = event.output.value
        print(
            f"  CalculatorResult: expression={event.output.expression}, "
            f"value={value} ({type(value).__name__})"
        )


def show_refused_lookups(registry: ToolRegistry, toolset: ToolRegistry) -> None:
    """Make four lookups the registry or the group cannot satisfy, each caught by type."""
    print("Lookups that are refused:")
    try:
        toolset.get(ListDirTool)
    except ToolNotFoundError as exc:
        print(f"  toolset.get(ListDirTool) -> {type(exc).__name__}: {exc}")
    try:
        registry.get(AbstractTool)
    except AmbiguousToolError as exc:
        print(f"  registry.get(AbstractTool) -> {type(exc).__name__}: {exc}")
    try:
        registry.get_group("file_edit")
    except ToolGroupNotFoundError as exc:
        print(f'  registry.get_group("file_edit") -> {type(exc).__name__}: {exc}')
    # Every refused lookup is a ToolLookupError, so one except clause covers
    # them all when the caller does not need to tell them apart.
    try:
        toolset.get_by_name("list_dir")
    except ToolLookupError as exc:
        print(f'  toolset.get_by_name("list_dir") -> {type(exc).__name__}: {exc}')
    print()


def build_fixture(root: Path) -> None:
    """Write the sample project tree under root."""
    for relative, content in FIXTURE_FILES.items():
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content)


async def main() -> None:
    print(
        f"Loading {MODEL_NAME} via the HuggingFaceAdapter (first run downloads weights)..."
    )
    llm = ChatModel(
        HuggingFaceAdapter(MODEL_NAME, do_sample=False), options={"max_tokens": 512}
    )

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        build_fixture(root)

        # The full registry an application might own: a calculator and the four
        # file tools, every file tool confined to the fixture root.
        registry = ToolRegistry()
        registry.register_tool(SafeCalculatorTool())
        for tool in (
            ListDirTool(root),
            GlobTool(root),
            GrepTool(root),
            ReadFileTool(root),
        ):
            registry.register_tool(tool)
        print(f"Full registry: {list(registry.get_all_tools())}")

        # Bundle the search tools and the calculator into a group. get(ToolType)
        # does the lookup type-safely - the result is the concrete tool class, so
        # a rename is caught here rather than as a runtime miss on a string key.
        registry.register_group(
            "price_check",
            [
                registry.get(GlobTool),
                registry.get(GrepTool),
                registry.get(ReadFileTool),
                registry.get(SafeCalculatorTool),
            ],
        )

        # The agent's toolset is the group view and nothing else. It is a
        # ToolRegistry, so it powers the executor and planner like any registry,
        # but it cannot reach list_dir outside the group.
        toolset = registry.get_group("price_check")
        print(f"Agent toolset (price_check group): {list(toolset.get_all_tools())}")
        print(f"Search root: {root}\n")

        show_refused_lookups(registry, toolset)

        executor = ToolExecutor(toolset)
        planner = ReActPlanner(llm, toolset)
        planner.prompt_builder.role_definition = RoleDefinition(
            "You are a codebase navigator. You answer questions about a project "
            "by searching its files. Work one step at a time: glob to find "
            "candidates, grep to locate a symbol, and read the few files that "
            "matter before answering. Do not guess paths you have not seen."
        )

        agent = SimpleAgent(
            llm=llm,
            planner=planner,
            tool_executor=executor,
            memory=WorkingMemory(),
            max_steps=12,
        )
        agent.events.subscribe(ToolCallPostEvent, on_tool_call)

        print("=" * 60)
        print(f"Question:\n  {QUESTION}\n")
        print("Running the scoped agent...\n")
        answer = await agent.arun(QUESTION)
        print("Agent answer:")
        print(answer)
        print("=" * 60)


if __name__ == "__main__":
    asyncio.run(main())
