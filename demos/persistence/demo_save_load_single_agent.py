# <REVIEWED_APPROVED>
# demos/persistence/demo_save_load_single_agent.py
"""
Save an agent to a file, edit the file, and load it back as a changed agent.

Overview:
    A calculator agent with a multiply tool of the demo's own answers a
    question, then is saved to a YAML file. The demo edits the role in that
    file the way a person would in an editor, loads the file as a new agent
    through an AgentFactory given the tool's class, and asks the same
    question: the answer comes back in words instead of digits, because the
    file is the agent.

Teaches:
    - save_agent_config: an agent to a YAML or JSON file
    - The saved file: the agent and prompts.content sections a person edits,
        and the prompts.rendered and model sections kept as a record
    - load_agent: a file back to a working agent, on the model you pass; it
        builds only the shipped tools, so it refuses a file that names a
        tool of your own
    - AgentFactory(llm, tool_classes=): load a file whose tools include your
        own, given each class under the name the file records
    - AgentFactory.export: the loaded agent read back as an
        AgentConfigDocument, its agent.tools and prompts.content by type

You will see:
    The multiply tool's call and the first answer, the file's path and the
    sections a person edits, the edited role line, load_agent's refusal
    naming the unknown tool, the loaded agent's tools and role read from its
    AgentConfigDocument, and its tool call and answer to the same question.
    The file stays in demos/persistence/outputs/ to open after the run.

Prerequisites:
    - Packages: pip install "fair-llm[local]"
    - Hardware: a GPU with about 16 GB
    - Model: qwen25-7b; set FAIR_LLM_DEMO_MODEL to override

Run:
    python demos/persistence/demo_save_load_single_agent.py
"""

import asyncio
import os
from pathlib import Path

import yaml
from pydantic import BaseModel, Field

from fairlib import (
    AbstractTool,
    AgentFactory,
    ChatModel,
    ConfigurationError,
    HuggingFaceAdapter,
    ReActPlanner,
    RoleDefinition,
    SideEffect,
    SimpleAgent,
    TextResult,
    ToolCallContext,
    ToolCallPostEvent,
    ToolExecutor,
    ToolOutput,
    ToolRegistry,
    load_agent,
    save_agent_config,
)

MODEL_NAME = os.getenv("FAIR_LLM_DEMO_MODEL", "qwen25-7b")

QUESTION = "What is 25 times 4?"
WORDS_ROLE = (
    "You are a calculator assistant who writes every final answer in English "
    "words, never digits."
)

OUTPUTS = Path(__file__).parent / "outputs"


class MultiplyInput(BaseModel):
    a: float = Field(description="The first number.")
    b: float = Field(description="The second number.")


class MultiplyTool(AbstractTool):
    """A tool of the demo's own: the product of two numbers."""

    name = "multiply"
    description = "Multiplies two numbers and returns the product."
    input_schema = MultiplyInput
    output_schema = TextResult
    side_effect = SideEffect.READ_ONLY

    async def acall(
        self, tool_input: MultiplyInput, context: ToolCallContext
    ) -> ToolOutput:
        return TextResult(result=f"{tool_input.a * tool_input.b:g}")


def on_tool_call(event: ToolCallPostEvent) -> None:
    """Print one tool call: the tool, its input, and what it returned."""
    print(f"  [{event.tool_name}] {event.tool_input} -> {event.observation}")


def build_agent(llm: ChatModel) -> SimpleAgent:
    """A calculator agent with a one-sentence role."""
    registry = ToolRegistry()
    registry.register_tool(MultiplyTool())
    planner = ReActPlanner(llm, registry)
    planner.prompt_builder.role_definition = RoleDefinition(
        "You are a calculator assistant."
    )
    return SimpleAgent(
        llm=llm,
        planner=planner,
        tool_executor=ToolExecutor(registry),
        max_steps=5,
    )


async def main() -> None:
    OUTPUTS.mkdir(exist_ok=True)
    path = OUTPUTS / "calculator_agent.yaml"
    llm = ChatModel(
        HuggingFaceAdapter(MODEL_NAME, do_sample=False), options={"max_tokens": 512}
    )

    agent = build_agent(llm)
    agent.events.subscribe(ToolCallPostEvent, on_tool_call)
    print(f"Question: {QUESTION}")
    print(f"Answer: {await agent.arun(QUESTION)}")

    # The suffix picks the format: a .json path writes JSON.
    await save_agent_config(agent, str(path))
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

    # when loading from a custom tool, you must load through the factory.
    try:
        await load_agent(str(path), llm)
    except ConfigurationError as exc:
        print(f"\nload_agent refused the file: {exc}")

    # The file records each tool by its class name. The factory builds each
    # one from tool_classes, a map that replaces the shipped default.
    factory = AgentFactory(llm, tool_classes={"MultiplyTool": MultiplyTool})
    loaded = await factory.load(str(path))
    loaded.events.subscribe(ToolCallPostEvent, on_tool_call)
    print(f"\nLoaded {path.name} as a new agent through AgentFactory.")
    exported = factory.export(loaded)
    print(f"Its {type(exported).__name__}:")
    print(f"  agent.tools: {exported.agent.tools}")
    role = exported.prompts.content.role_definition
    print(f"  prompts.content.role_definition: {role}")
    print(f"Question: {QUESTION}")
    print(f"Answer: {await loaded.arun(QUESTION)}")


if __name__ == "__main__":
    asyncio.run(main())
