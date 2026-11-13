# <NOT_REVIEWED>
# demos/planner/demo_named_prompt_instructions.py
"""
Named prompt instructions and examples so one can be replaced or removed.

Overview:
    A calculator agent answers a question, then one named instruction is
    edited in its saved config file and loaded back, changing the answer
    style. An example written in another reply format is then added and
    refused before any model call. Removing it, and the edited instruction,
    by name leaves the method instruction and the add example, and the
    agent answers with no answer_style instruction.

Teaches:
    - PromptBuilder: set_format_instruction, set_example,
        remove_format_instruction and remove_example address an entry by
        name, and the planner's next call reads the edited builder
    - PromptCapture: what capture_prompt_configuration hands
        save_agent_config, the named content apart from the planner's own
        mandatory_instructions
    - save_agent_config and load_prompts_into_agent: the names travel through
        the config file
    - PromptsReloadedEvent: fired on the agent's bus by
        load_prompts_into_agent, carrying the PromptContent it applied
    - ReActPlanner.validate_examples: raises ConfigurationError for an
        example its parser would reject, before any model call

You will see:
    The named instructions and an answer in digits; the planner's mandatory
    instructions the capture keeps apart; the reload event with the edited
    instruction and an answer spelled out in words; the refusal naming the
    bad example; and, with both entries removed, an answer in digits again.

Prerequisites:
    - Packages: pip install "fair-llm[local]"
    - Hardware: a GPU with about 16 GB
    - Model: qwen25-7b; set FAIR_LLM_DEMO_MODEL to override

Run:
    python demos/planner/demo_named_prompt_instructions.py
"""

import asyncio
import atexit
import json
import os
import shutil
import tempfile
from pathlib import Path

from fairlib import (
    ChatModel,
    ConfigurationError,
    HuggingFaceAdapter,
    PromptBuilder,
    PromptCapture,
    PromptContent,
    PromptsReloadedEvent,
    ReActPlanner,
    RoleDefinition,
    SimpleAgent,
    SimpleCalculatorTool,
    ToolExecutor,
    ToolRegistry,
    load_prompts_into_agent,
    observation_text,
    save_agent_config,
)

MODEL_NAME = os.environ.get("FAIR_LLM_DEMO_MODEL", "qwen25-7b")
# Every file the demo writes lands in a scratch directory removed at exit.
SCRATCH_DIR = Path(tempfile.mkdtemp(prefix="fair_named_prompts_demo_"))
atexit.register(shutil.rmtree, SCRATCH_DIR, ignore_errors=True)

# A worked example in the JSON reply format this planner reads: two model
# turns, with the observation between them.
ADD_EXAMPLE = (
    "User: What is 15 plus 27?\n"
    '{"thought": "I need to add 15 and 27 with the calculator.", '
    '"action": {"tool_name": "simple_calculator", '
    '"tool_input": {"expression": "15 + 27"}}}\n'
    + observation_text("simple_calculator", "42")
    + '\n{"thought": "The calculator returned 42, so I can answer.", '
    '"action": {"tool_name": "final_answer", '
    '"tool_input": {"text": "15 plus 27 is 42."}}}'
)

# The same idea in the key-value reply format, its input as bare text: a
# reply this planner's parser refuses.
WRONG_FORMAT_EXAMPLE = (
    "User: What is 2 plus 2?\n"
    "Thought: I should add them.\n"
    "Action:\n"
    "tool_name: simple_calculator\n"
    "tool_input: 2 + 2"
)


def build_prompt() -> PromptBuilder:
    """The calculator prompt, with every instruction and example named."""
    builder = PromptBuilder()
    builder.role_definition = RoleDefinition(
        "You are a calculator assistant. Use the simple_calculator tool for "
        "every computation - never compute mentally."
    )
    builder.set_format_instruction(
        "method", "Call simple_calculator once per computation, then answer."
    )
    builder.set_format_instruction(
        "answer_style",
        "State the result in one short sentence that restates the question, "
        "such as: 15 plus 27 is 42.",
    )
    builder.set_example("add", ADD_EXAMPLE)
    return builder


def build_planner(llm: ChatModel) -> ReActPlanner:
    """A calculator planner that starts from build_prompt()."""
    registry = ToolRegistry()
    registry.register_tool(SimpleCalculatorTool())
    return ReActPlanner(llm, registry, prompt_builder=build_prompt())


def build_agent(llm: ChatModel, planner: ReActPlanner) -> SimpleAgent:
    """A calculator agent around planner, running the planner's tools."""
    return SimpleAgent(
        llm=llm,
        planner=planner,
        tool_executor=ToolExecutor(planner.tool_registry),
        max_steps=5,
    )


def show_instructions(planner: ReActPlanner) -> None:
    """Print the builder's format instructions with their names."""
    for instruction in planner.prompt_builder.format_instructions:
        print(f"  [{instruction.name}] {instruction.text}")


def on_prompts_reloaded(event: PromptsReloadedEvent) -> None:
    """Print what load_prompts_into_agent applied, read from its event."""
    content: PromptContent = event.content
    print(f"  [event] PromptsReloadedEvent from {Path(event.source_path).name}")
    print(f"    agent_type: {event.agent_type}")
    print(f"    agent_role: {event.agent_role}")
    for entry in content.model_dump()["format_instructions"]:
        print(f"    format instruction: {entry}")


async def ask(agent: SimpleAgent, question: str) -> None:
    """Ask one question on a fresh conversation and print the answer."""
    await agent.session_log.reset()
    answer = await agent.arun(question)
    print(f"  Q: {question}\n  A: {answer}")


async def main() -> None:
    print("=" * 70)
    print("FAIR-LLM: Named prompt instructions and example validation")
    print("=" * 70)
    llm = ChatModel(
        HuggingFaceAdapter(MODEL_NAME, do_sample=False), options={"max_tokens": 512}
    )
    planner = build_planner(llm)
    agent = build_agent(llm, planner)
    agent.events.subscribe(PromptsReloadedEvent, on_prompts_reloaded)

    print("\n1. The prompt's named instructions")
    show_instructions(planner)
    await ask(agent, "What is 12 times 7?")

    print("\n2. Override one instruction by name, through the config file")
    capture: PromptCapture = planner.capture_prompt_configuration()
    print("  the planner's own format rules, kept apart from the named content:")
    for text in capture.mandatory_instructions:
        print(f"    {text.splitlines()[0]}")
    path = SCRATCH_DIR / "calculator.json"
    await save_agent_config(agent, str(path))
    config = json.loads(path.read_text(encoding="utf-8"))
    print(f"  config version: {config['version']}")
    for entry in config["prompts"]["content"]["format_instructions"]:
        if isinstance(entry, dict) and entry["name"] == "answer_style":
            entry["text"] = (
                "State the result in one short sentence that restates the "
                "question, the result spelled out in English words, such as: "
                "15 plus 27 is forty-two."
            )
    path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    print("  edited only 'answer_style' in the file and loaded it back:")
    await load_prompts_into_agent(str(path), agent)
    await ask(agent, "What is 12 times 7?")

    print("\n3. An example written in another reply format")
    planner.prompt_builder.set_example("wrong_format", WRONG_FORMAT_EXAMPLE)
    try:
        planner.validate_examples()
    except ConfigurationError as exc:
        print(f"  refused before any model call: {exc}")

    print("\n4. Remove the example and the edited instruction by name")
    planner.prompt_builder.remove_example("wrong_format")
    planner.prompt_builder.remove_format_instruction("answer_style")
    show_instructions(planner)
    await ask(agent, "What is 9 plus 10?")


if __name__ == "__main__":
    asyncio.run(main())
