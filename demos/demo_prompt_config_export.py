# demo_prompt_config_export.py

"""
Prompt configuration export demonstration.

Covers: extract_config, save_agent_config (JSON + YAML), deterministic_view,
YAML reload, and proof that rendered audit fields do not round-trip on load.

Run: PYTHONPATH=. python demos/demo_prompt_config_export.py
Requires a GPU and local HuggingFace weights. Set FAIR_LLM_DEMO_MODEL to
override the default model.

Trust boundary: treat saved agent configs as operator-controlled artifacts.
Loading a config from an untrusted path applies its prompt content to the agent.
"""

import asyncio
import json
import os
from pathlib import Path

from fairlib import (
    Example,
    FormatInstruction,
    HuggingFaceAdapter,
    RoleDefinition,
    SafeCalculatorTool,
    SimpleAgent,
    SimpleReActPlanner,
    ToolExecutor,
    ToolInstruction,
    ToolRegistry,
    WorkingMemory,
)
from fairlib.core.prompts.store import (
    PROMPTS_CONTENT_KEY,
    PROMPTS_RENDERED_KEY,
    deterministic_view,
)
from fairlib.modules.agent.factory import (
    extract_config,
    load_agent_config,
    save_agent_config,
)

MODEL_NAME = os.getenv("FAIR_LLM_DEMO_MODEL", "qwen25-7b")
OUTPUT_DIR = Path(__file__).resolve().parent / "outputs" / "prompt_config_export"


async def main() -> None:
    print(f"Loading {MODEL_NAME} via HuggingFaceAdapter...")
    llm = HuggingFaceAdapter(MODEL_NAME, max_new_tokens=128)

    registry = ToolRegistry()
    registry.register_tool(SafeCalculatorTool())
    executor = ToolExecutor(registry)
    planner = SimpleReActPlanner(llm, registry)
    builder = planner.prompt_builder
    builder.role_definition = RoleDefinition(
        "You are a helpful calculator assistant. Use safe_calculator for arithmetic."
    )
    builder.tool_instructions.append(
        ToolInstruction("safe_calculator", "Evaluate arithmetic expressions safely.")
    )
    builder.format_instructions.append(
        FormatInstruction("Always show the calculator result before answering.")
    )
    builder.examples.append(
        Example("User: What is 2 + 2?\nAssistant: 4")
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
    content = prompts[PROMPTS_CONTENT_KEY]
    rendered = prompts[PROMPTS_RENDERED_KEY]
    print("\n--- Prompt export summary ---")
    print("Content keys:", sorted(content.keys()))
    print("Hand-written tool_instructions:", len(content.get("tool_instructions", [])))
    print(
        "Mandatory instruction count:",
        len(rendered.get("mandatory_instructions", [])),
    )
    catalog = rendered.get("rendered_tool_catalog", "")
    print("Rendered catalog preview:", catalog[:120], "...")
    print("Model section:", pre_run_config.get("model"))
    print("Saved JSON:", json_path)
    print("Saved YAML:", yaml_path)

    reloaded_yaml = load_agent_config(str(yaml_path))
    assert PROMPTS_CONTENT_KEY in reloaded_yaml["prompts"]
    print("\nYAML reload: prompts.content present.")

    tampered = json.loads(json_path.read_text(encoding="utf-8"))
    tampered["prompts"][PROMPTS_RENDERED_KEY]["rendered_tool_catalog"] = "TAMPERED"
    json_path.write_text(json.dumps(tampered, indent=2), encoding="utf-8")
    after_tamper = load_agent_config(str(json_path))
    live_catalog = extract_config(agent)["prompts"][PROMPTS_RENDERED_KEY][
        "rendered_tool_catalog"
    ]
    assert (
        after_tamper["prompts"][PROMPTS_RENDERED_KEY]["rendered_tool_catalog"]
        == "TAMPERED"
    )
    assert live_catalog != "TAMPERED"
    print("Rendered-keys-ignored proof: tampered catalog in file did not change agent.")

    duplicate = extract_config(agent)
    if deterministic_view(pre_run_config) == deterministic_view(duplicate):
        print("\nDeterministic diff: identical prompt surfaces match.")


if __name__ == "__main__":
    asyncio.run(main())
