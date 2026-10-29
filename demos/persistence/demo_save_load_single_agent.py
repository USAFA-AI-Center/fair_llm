# <REVIEWED_APPROVED>
"""
Save an agent to a file, edit the file, and load it back as a changed agent.

Overview:
    A calculator agent answers a question, then is saved to a YAML file. The
    demo edits the role in that file the way a person would in an editor,
    loads the file as a new agent, and asks the same question: the answer
    comes back in words instead of digits, because the file is the agent.

Teaches:
    - save_agent_config: an agent to a YAML or JSON file
    - load_agent: a file back to a working agent, on the model you pass
    - The saved file: the agent and prompts.content sections a person edits,
        and the prompts.rendered and model sections kept as a record

You will see:
    The first answer, the file's path and the sections a person edits, the
    edited role line, and the loaded agent's answer to the same question.
    The file stays in demos/persistence/outputs/ to open after the run.

Prerequisites:
    - Packages: pip install "fair-llm[local]"
    - Hardware: a GPU with about 16 GB
    - Model: qwen25-7b

Run:
    python demos/persistence/demo_save_load_single_agent.py
"""

import asyncio
from pathlib import Path

import yaml

from fairlib import (
    HuggingFaceAdapter,
    ReActPlanner,
    RoleDefinition,
    SafeCalculatorTool,
    SimpleAgent,
    ToolExecutor,
    ToolRegistry,
    WorkingMemory,
    load_agent,
    save_agent_config,
)

QUESTION = "What is 25 times 4?"
WORDS_ROLE = (
    "You are a calculator assistant who writes every final answer in English "
    "words, never digits."
)

OUTPUTS = Path(__file__).parent / "outputs"


def build_agent(llm: HuggingFaceAdapter) -> SimpleAgent:
    """A calculator agent with a one-sentence role."""
    registry = ToolRegistry()
    registry.register_tool(SafeCalculatorTool())
    planner = ReActPlanner(llm, registry)
    planner.prompt_builder.role_definition = RoleDefinition(
        "You are a calculator assistant."
    )
    return SimpleAgent(
        llm=llm,
        planner=planner,
        tool_executor=ToolExecutor(registry),
        memory=WorkingMemory(),
        max_steps=5,
    )


async def main() -> None:
    OUTPUTS.mkdir(exist_ok=True)
    path = OUTPUTS / "calculator_agent.yaml"
    llm = HuggingFaceAdapter("qwen25-7b")

    agent = build_agent(llm)
    print(f"Question: {QUESTION}")
    print(f"Answer: {await agent.arun(QUESTION)}")

    # The suffix picks the format: a .json path writes JSON.
    save_agent_config(agent, str(path))
    print(f"\nSaved to {path}")
    with path.open(encoding="utf-8") as file:
        document = yaml.safe_load(file)
    print("\nThe sections a person edits, as they appear in the file:\n")
    print(yaml.safe_dump({"agent": document["agent"]}, sort_keys=True))
    content = {"prompts": {"content": document["prompts"]["content"]}}
    print(yaml.safe_dump(content, sort_keys=True))
    print(
        "prompts.rendered holds the full prompt as the model saw it, kept for\n"
        "reading and diffing; load does not use it. model: is a record of the\n"
        "model the agent ran on; load uses the llm you pass."
    )

    # Edit the role in the file, as a person would in an editor.
    document["prompts"]["content"]["role_definition"] = WORDS_ROLE
    with path.open("w", encoding="utf-8") as file:
        yaml.safe_dump(document, file, sort_keys=True)
    print("\nEdited in the file:")
    print(f"  role_definition: {WORDS_ROLE}")

    loaded = load_agent(str(path), llm)
    print(f"\nLoaded {path.name} as a new agent.")
    print(f"Question: {QUESTION}")
    print(f"Answer: {await loaded.arun(QUESTION)}")


if __name__ == "__main__":
    asyncio.run(main())
