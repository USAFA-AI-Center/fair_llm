# demo_prompt_config_export.py

"""
Prompt configuration export demonstration.

A run's trace records what happened; the prompt snapshot records the
configuration that shaped the prompt surface - role and system content,
mandatory planner rules, rendered tool catalog, model overlay, and the
resolved settings slice that influenced assembly.

You will see a minimal calculator agent, a call to
BaseAgent.arun_with_prompt_snapshot (same arun behavior, plus a
PromptRunSnapshot), JSON and YAML export, and a deterministic diff between
two identical snapshots.

Run: PYTHONPATH=. python demos/demo_prompt_config_export.py
Requires a GPU and local HuggingFace weights. Set FAIR_LLM_DEMO_MODEL to
override the default model.
"""

import asyncio
import os
from pathlib import Path

from fairlib import (
    HuggingFaceAdapter,
    RoleDefinition,
    SafeCalculatorTool,
    SimpleAgent,
    SimpleReActPlanner,
    ToolExecutor,
    ToolRegistry,
    WorkingMemory,
)

MODEL_NAME = os.getenv("FAIR_LLM_DEMO_MODEL", "qwen25-7b")
OUTPUT_DIR = Path(
    os.getenv("FAIR_LLM_DEMO_OUTPUT", "demos/outputs/prompt_config_export")
)


async def main() -> None:
    print(f"Loading {MODEL_NAME} via HuggingFaceAdapter...")
    llm = HuggingFaceAdapter(MODEL_NAME, max_new_tokens=128)

    registry = ToolRegistry()
    registry.register_tool(SafeCalculatorTool())
    executor = ToolExecutor(registry)
    planner = SimpleReActPlanner(llm, registry)
    planner.prompt_builder.role_definition = RoleDefinition(
        "You are a helpful calculator assistant. Use safe_calculator for arithmetic."
    )
    agent = SimpleAgent(
        llm=llm,
        planner=planner,
        tool_executor=executor,
        memory=WorkingMemory(),
        max_steps=4,
    )

    question = "What is 12 + 30?"
    print(f"\nUser: {question}")
    snapshot = await agent.arun_with_prompt_snapshot(
        question,
        snapshot_metadata={"demo": "prompt-config-export"},
    )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    json_path = OUTPUT_DIR / "prompt_snapshot.json"
    yaml_path = OUTPUT_DIR / "prompt_snapshot.yaml"
    # Persist the run-scoped snapshot returned above (includes snapshot_metadata),
    # not a fresh live export which would mint new ids and drop run metadata.
    snapshot.save(json_path)
    snapshot.save(yaml_path, format="yaml")

    print("\n--- Prompt snapshot summary ---")
    print("Planner:", snapshot.planner)
    print("Mandatory instruction count:", len(snapshot.mandatory_instructions))
    print("Rendered catalog preview:", snapshot.rendered_tool_catalog[:120], "...")
    print("Model overlay:", snapshot.model_overlay)
    print("Saved JSON:", json_path)
    print("Saved YAML:", yaml_path)

    duplicate = await agent.arun_with_prompt_snapshot(question)
    if snapshot.deterministic_dict() == duplicate.deterministic_dict():
        print("\nDeterministic diff: identical prompt surfaces match.")


if __name__ == "__main__":
    asyncio.run(main())
