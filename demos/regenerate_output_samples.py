"""Regenerate tracked demo output files without loading a real LLM."""

import json
from pathlib import Path
from unittest.mock import MagicMock

from fairlib import (
    Example,
    FormatInstruction,
    PromptBuilder,
    RoleDefinition,
    ReActPlanner,
    SafeCalculatorTool,
    SimpleAgent,
    ToolExecutor,
    ToolRegistry,
    WorkingMemory,
    deterministic_view,
    save_agent_config,
)
from fairlib.core.interfaces.llm import AbstractChatModel

OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"


def _mock_llm() -> MagicMock:
    llm = MagicMock(spec=AbstractChatModel)
    llm.describe_config.return_value = {
        "model_name": "cognitivecomputations/Dolphin3.0-Qwen2.5-3b",
        "adapter": "HuggingFaceAdapter",
        "adapter_kwargs": {},
    }
    return llm


def build_calculator_prompts() -> PromptBuilder:
    builder = PromptBuilder()
    builder.role_definition = RoleDefinition(
        "You are a helpful calculator assistant. Your job is to solve "
        "mathematical problems accurately using the calculator tool. "
        "Always use the tool for calculations - never compute mentally. "
        "Provide clear, concise answers."
    )
    builder.format_instructions.append(
        FormatInstruction(
            "When solving math problems:\n"
            "1. Identify the mathematical operation needed\n"
            "2. Use the safe_calculator tool with the expression\n"
            "3. Report the exact numerical result"
        )
    )
    builder.examples.append(
        Example(
            "User: What is 15 plus 27?\n"
            '{"thought": "I need to add 15 and 27 with the calculator.", '
            '"action": {"tool_name": "safe_calculator", "tool_input": "15 + 27"}}\n'
            "Observation: 42\n"
            '{"thought": "The calculator returned 42, so I can answer.", '
            '"action": {"tool_name": "final_answer", "tool_input": "42"}}'
        )
    )
    builder.examples.append(
        Example(
            "User: Calculate 8 times 9\n"
            '{"thought": "I need to multiply 8 by 9.", '
            '"action": {"tool_name": "safe_calculator", "tool_input": "8 * 9"}}\n'
            "Observation: 72\n"
            '{"thought": "The result is 72, so I can answer.", '
            '"action": {"tool_name": "final_answer", "tool_input": "72"}}'
        )
    )
    return builder


def build_agent(llm) -> SimpleAgent:
    registry = ToolRegistry()
    registry.register_tool(SafeCalculatorTool())
    planner = ReActPlanner(llm, registry, prompt_builder=build_calculator_prompts())
    return SimpleAgent(
        llm=llm,
        planner=planner,
        tool_executor=ToolExecutor(registry),
        memory=WorkingMemory(),
        max_steps=5,
    )


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    agent = build_agent(_mock_llm())
    json_path = OUTPUT_DIR / "calculator_agent.json"
    yaml_path = OUTPUT_DIR / "calculator_agent.yaml"
    save_agent_config(agent, str(json_path))
    save_agent_config(agent, str(yaml_path), output_format="yaml")
    doc = deterministic_view(json.loads(json_path.read_text(encoding="utf-8")))
    assert "tool_instructions" not in doc.get("prompts", {}).get("content", {})
    rendered = doc["prompts"]["rendered"]
    assert rendered["tool_instructions"]
    assert "safe_calculator" in rendered["tool_instructions"]
    print(f"Wrote {json_path}")
    print(f"Wrote {yaml_path}")


if __name__ == "__main__":
    main()
