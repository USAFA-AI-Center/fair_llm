# demo_typed_tool_registry.py

"""
Type-safe tool registry and tool groups (task 7).

The registry used to be a bag of tools keyed by string name: looking one up
meant get_tool("grep") and hoping the name still matched, with a silent None
when it did not. This demo shows the typed surface that replaces that for
wiring code:

- get(ToolType) returns a correctly-typed tool, and fails loudly
  (ToolNotFoundError) instead of returning None - a rename is now caught.
- get(BaseType) when several tools share that type raises AmbiguousToolError
  rather than guessing which one you meant.
- get_by_name(name) stays as the dispatch path the planner uses (the model
  still emits a tool name).
- register_group / get_group bundle related tools and hand them back as a
  registry view you can pass straight to an agent.

This demo is offline and deterministic - it exercises the registry API with no
model and no network. Run:
    python demos/demo_typed_tool_registry.py
"""

import tempfile
from pathlib import Path

from fairlib import (
    ToolRegistry,
    SafeCalculatorTool,
    ReadFileTool,
    ListDirTool,
    GlobTool,
    GrepTool,
    AmbiguousToolError,
    ToolNotFoundError,
)
from fairlib.modules.action.tools.builtin_tools._rooted_file_tool import RootedFileTool


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        registry = ToolRegistry()
        registry.register_tool(SafeCalculatorTool())
        for tool in (ReadFileTool(root), ListDirTool(root), GlobTool(root), GrepTool(root)):
            registry.register_tool(tool)
        print(f"Registered: {list(registry.get_all_tools())}\n")

        # 1. Type-safe lookup: the result is typed as SafeCalculatorTool, so a
        #    rename of the tool is a type error here, not a runtime surprise.
        calc = registry.get(SafeCalculatorTool)
        print(f"get(SafeCalculatorTool) -> {calc.name!r} (typed as {type(calc).__name__})")

        # 2. Optional lookup: try_get returns None instead of raising.
        print(f"try_get(SafeCalculatorTool) present -> {registry.try_get(SafeCalculatorTool) is not None}")

        # 3. Name lookup: the dispatch path the planner uses (LLM emits a name).
        print(f"get_by_name('grep') -> {registry.get_by_name('grep').name!r}\n")

        # 4. Loud failures replace the old silent None: a miss raises.
        try:
            ToolRegistry().get(SafeCalculatorTool)
        except ToolNotFoundError as exc:
            print(f"get(...) on an empty registry -> ToolNotFoundError: {exc}")

        # 5. Ambiguity: read_file, list_dir, glob, grep are all RootedFileTool
        #    subclasses, so a base-class lookup is ambiguous and refuses to guess.
        try:
            registry.get(RootedFileTool)
        except AmbiguousToolError as exc:
            print(f"get(RootedFileTool) -> AmbiguousToolError: {exc}\n")

        # 6. Groups: bundle related tools, fetch them as a registry view that is
        #    itself type-safe and can be handed to an agent as its toolset.
        registry.register_group("file_search", [
            registry.get(ReadFileTool),
            registry.get(GlobTool),
            registry.get(GrepTool),
        ])
        group = registry.get_group("file_search")
        print(f"get_group('file_search') -> {list(group.get_all_tools())}")
        print(f"  group.get(GrepTool) -> {group.get(GrepTool).name!r} (same type-safe API on the view)")


if __name__ == "__main__":
    main()
