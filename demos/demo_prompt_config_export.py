# demo_prompt_config_export.py

"""
Prompt configuration export demonstration.

A run's trace records what happened; the agent config export records the
configuration that shaped the prompt surface - role and system content,
mandatory planner rules, rendered tool catalog, model overlay, and the
resolved settings slice that influenced assembly.

You will see a minimal calculator agent, a call to arun, JSON and YAML
export via save_agent_config, and a deterministic diff between two identical
captures.

Run: PYTHONPATH=. python demos/demo_prompt_config_export.py
Requires a GPU and local HuggingFace weights. Set FAIR_LLM_DEMO_MODEL to
override the default model.

Trust boundary: treat saved agent configs as operator-controlled artifacts.
Loading a config from an untrusted path applies its prompt content to the
agent; set multi_agent.max_config_nesting_depth and max_workers_per_level
in settings.yml when hardening against adversarial config files.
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
from fairlib.core.prompts.store import deterministic_view
from fairlib.modules.agent.factory import extract_config, save_agent_config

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
    pre_run_config = extract_config(agent)
    answer = await agent.arun(question)
    print(f"Agent: {answer}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    json_path = OUTPUT_DIR / "agent_config.json"
    yaml_path = OUTPUT_DIR / "agent_config.yaml"
    save_agent_config(agent, str(json_path))
    save_agent_config(agent, str(yaml_path), output_format="yaml")

    prompts = pre_run_config["prompts"]
    print("\n--- Prompt export summary ---")
    print(
        "Mandatory instruction count:", len(prompts.get("mandatory_instructions", []))
    )
    catalog = prompts.get("rendered_tool_catalog", "")
    print("Rendered catalog preview:", catalog[:120], "...")
    print("Model section:", pre_run_config.get("model"))
    print("Saved JSON:", json_path)
    print("Saved YAML:", yaml_path)

    duplicate = extract_config(agent)
    if deterministic_view(pre_run_config) == deterministic_view(duplicate):
        print("\nDeterministic diff: identical prompt surfaces match.")


if __name__ == "__main__":
    asyncio.run(main())
