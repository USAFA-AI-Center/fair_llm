# <REVIEWED_APPROVED>
# demos/planner/demo_named_prompt_instructions.py
"""
Named prompt instructions and a worked example written once as data.

Overview:
    A calculator agent answers a question, then one named instruction is
    edited in its saved config file and loaded back, changing the answer
    style. The prompt's one worked example is written as data, from the
    steps a run commits, and the demo prints it as this JSON planner renders
    it and as a key-value planner over the same builder renders it (on the
    text path, since a constrained call always asks for JSON). An example
    whose call names a tool the registry does not hold, and then one whose
    input the tool's schema refuses, are refused by the prompt builder as
    render_system_prompt renders them, before any model call.
    Removing that example, and the edited instruction, by name leaves the
    method instruction and the add example, and the agent answers with no
    answer_style instruction.

Teaches:
    - PromptBuilder: set_format_instruction, set_example,
        remove_format_instruction and remove_example address an entry by
        name, and the planner's next call reads the edited builder
    - Example steps: a ToolCallBatch, the Observation that answers it and a
        FinalAnswer, which the planner writes in the reply format of the
        path a call takes
    - ReActPlanner constrained_decoding=False: the text path, where
        reply_format applies
    - PromptCapture: what capture_prompt_configuration hands
        save_agent_config, the named content apart from the planner's own
        mandatory_instructions
    - save_agent_config and load_prompts_into_agent: the names travel through
        the config file
    - PromptsReloadedEvent: fired on the agent's bus by
        load_prompts_into_agent, carrying the PromptContent it applied
    - ReActPlanner.render_system_prompt: the PromptBuilder it renders
        raises ConfigurationError for an example that calls a tool its
        catalog does not hold or carries an input the tool's schema refuses,
        before any model call

You will see:
    The named instructions and an answer in digits; the planner's mandatory
    instructions the capture keeps apart; the reload event with the edited
    instruction and an answer spelled out in words; the add example twice,
    as one JSON object per turn and as Thought: and Action: lines, with the
    same observation between its turns; two refusals naming the stale
    example and what is wrong with its call; and, with that example and the
    edited instruction removed, an answer in digits again.

Prerequisites:
    - Packages: pip install "fair-llm[local]"
    - Hardware: a GPU with about 16 GB
    - Model: qwen25-7b; set FAIR_LLM_DEMO_MODEL to override

Run:
    python demos/planner/demo_named_prompt_instructions.py
"""

import asyncio
import json
import os
import tempfile
from pathlib import Path

from fairlib import (
    Action,
    ChatModel,
    ConfigurationError,
    FinalAnswer,
    HuggingFaceAdapter,
    Observation,
    PromptBuilder,
    PromptCapture,
    PromptContent,
    PromptsReloadedEvent,
    ReActPlanner,
    ReplyFormat,
    RoleDefinition,
    SimpleAgent,
    SimpleCalculatorTool,
    Thought,
    ToolCallBatch,
    ToolExecutor,
    ToolRegistry,
    load_prompts_into_agent,
    save_agent_config,
)

MODEL_NAME = os.environ.get("FAIR_LLM_DEMO_MODEL", "qwen25-7b")

# A worked example as data: the call, the result that answers it and the
# final answer. The planner writes each turn in its own reply format.
ADD_STEPS = (
    ToolCallBatch(
        Thought("I need to add 15 and 27 with the calculator."),
        (Action("simple_calculator", {"expression": "15 + 27"}),),
    ),
    Observation("simple_calculator", "42"),
    FinalAnswer(
        "15 plus 27 is 42.",
        thought=Thought("The calculator returned 42, so I can answer."),
    ),
)

# Two stale examples, a request and its one call each: a tool the registry
# does not hold, and an input key the calculator's schema does not declare.
STALE_EXAMPLES = (
    (
        "Convert 3 miles to kilometers.",
        Action("unit_converter", {"value": 3, "from": "mi", "to": "km"}),
    ),
    ("What is 2 plus 2?", Action("simple_calculator", {"expr": "2 + 2"})),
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
    builder.set_example("add", "What is 15 plus 27?", ADD_STEPS)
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


def show_examples(planner: ReActPlanner) -> None:
    """Print the Example Workflows section of the system prompt planner sends."""
    prompt = planner.render_system_prompt()
    section = prompt.split("# --- Example Workflows ---\n")[1]
    print(section.split("\n\n# --- Output Format ---")[0])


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
    print("FAIR-LLM: Named prompt instructions and structured examples")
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
    # The config file lives in a scratch directory removed when the block ends.
    with tempfile.TemporaryDirectory() as scratch:
        path = Path(scratch) / "calculator.json"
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

    print("\n3. One example, rendered in two reply formats")
    print("  this agent's planner, ReplyFormat.JSON_ACTION:")
    show_examples(planner)
    # A constrained call always asks for the JSON object, so the key-value
    # planner takes the text path, where its reply format applies.
    key_value_planner = ReActPlanner(
        llm,
        planner.tool_registry,
        prompt_builder=planner.prompt_builder,
        reply_format=ReplyFormat.KEY_VALUE,
        constrained_decoding=False,
    )
    print("\n  a planner over the same builder, ReplyFormat.KEY_VALUE:")
    show_examples(key_value_planner)

    print("\n4. A stale example, refused before any model call")
    for user, call in STALE_EXAMPLES:
        # The same name, so the second example replaces the first.
        step = ToolCallBatch(Thought("I call the tool."), (call,))
        planner.prompt_builder.set_example("stale", user, (step,))
        print(f"  example 'stale' calls {call.tool_name} with {call.tool_input}")
        try:
            planner.render_system_prompt()
        except ConfigurationError as exc:
            print(f"  refused: {exc}")

    print("\n5. Remove the stale example and the edited instruction by name")
    planner.prompt_builder.remove_example("stale")
    planner.prompt_builder.remove_format_instruction("answer_style")
    show_instructions(planner)
    await ask(agent, "What is 9 plus 10?")


if __name__ == "__main__":
    asyncio.run(main())
