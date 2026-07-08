# demo_agent_config_export_load.py
"""
This demo shows how to save a FAIR-LLM agent's complete configuration
to JSON and load it back as a fully functional agent. This enables:

- Saving agent setups for reuse
- Sharing configurations with teammates
- Preparing agents for prompt optimization with fair_prompt_optimizer
- Version controlling agent configurations

It opens with the two equivalent ways to create prompt content, proven
identical at runtime:

- Programmatically: construct a PromptBuilder in Python and set its fields.
- From a file: load a prompt-store JSON file committed next to your
  application (prompts/calculator_prompts.json here) with load_builder.

Either way, the builder is handed to the planner at construction
(SimpleReActPlanner(llm, registry, prompt_builder=...)) - the recommended
shape for applications, with the file form preferred once prompts stop
being throwaway: prompt text becomes data your team can read, diff, and
optimize without touching Python.

It ends with the two live-swap surfaces, both mid-session with no agent
reconstruction:

- Prompt swap: save the running planner's prompts to a prompt-store file,
  edit the file, and hot-swap it back through the planner.prompt_builder
  setter. The same mechanism behind every load-new-prompts flow (optimized
  configs from fair_prompt_optimizer, A/B prompt variants, per-model
  overlays), and the same file format the shipped planner defaults use
  under fairlib/modules/planning/prompts/.
- Toolset swap: replace the whole registry through the planner.tool_registry
  setter, paired with a matching executor. The same move an application
  makes to gate toolsets per user or session phase, and the one an MCP
  re-discovery makes when it rebuilds the registry.
"""
import asyncio
import json
import logging
from pathlib import Path

from fairlib import (
    HuggingFaceAdapter,
    ToolRegistry,
    SafeCalculatorTool,
    ToolExecutor,
    WeatherTool,
    WorkingMemory,
    SimpleReActPlanner,
    SimpleAgent,
    RoleDefinition,
    FormatInstruction,
    Example,
)

# Import utility functions from the config_manager
from fairlib.utils.config_manager import (
    save_agent_config,
    load_agent,
    load_agent_config,
)

# The prompt store: PromptBuilder content as a JSON file (see
# fairlib/modules/planning/prompts/README.md for the format).
from fairlib.core.prompts import PromptBuilder, extract_prompts, load_builder, save_builder

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# --- Configuration ---
MODEL_NAME = "dolphin3-qwen25-3b"
OUTPUT_DIR = Path("outputs")
# The file-form of the calculator prompts, committed next to the demo the
# way an application commits its prompt files next to its code.
PROMPTS_FILE = Path(__file__).parent / "prompts" / "calculator_prompts.json"


def build_calculator_prompts() -> PromptBuilder:
    """Create the calculator prompt content programmatically.

    Path one of two: a fresh PromptBuilder with every field set in Python.
    PROMPTS_FILE is the identical content in its file form (generated from
    this builder with save_builder); main() proves the two are equivalent.
    """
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
            "Thought: I need to add 15 and 27. I'll use the calculator.\n"
            "Action: {\"tool_name\": \"safe_calculator\", \"tool_input\": \"15 + 27\"}\n"
            "Observation: 42\n"
            "Thought: The calculator returned 42.\n"
            "Action: {\"tool_name\": \"final_answer\", \"tool_input\": \"42\"}"
        )
    )

    builder.examples.append(
        Example(
            "User: Calculate 8 times 9\n"
            "Thought: I need to multiply 8 by 9.\n"
            "Action: {\"tool_name\": \"safe_calculator\", \"tool_input\": \"8 * 9\"}\n"
            "Observation: 72\n"
            "Thought: The result is 72.\n"
            "Action: {\"tool_name\": \"final_answer\", \"tool_input\": \"72\"}"
        )
    )

    return builder


def build_calculator_agent(llm, prompt_builder: PromptBuilder) -> SimpleAgent:
    """
    Build a calculator agent from prompt content created either way.

    The builder is injected at planner construction - the recommended shape
    for applications. The planner merges its mandatory format rules on top
    at build time, so the parser contract holds whatever the builder says.
    """
    print("\n" + "=" * 60)
    print("BUILDING AGENT")
    print("=" * 60)

    tool_registry = ToolRegistry()
    tool_registry.register_tool(SafeCalculatorTool())

    planner = SimpleReActPlanner(llm, tool_registry, prompt_builder=prompt_builder)

    agent = SimpleAgent(
        llm=llm,
        planner=planner,
        tool_executor=ToolExecutor(tool_registry),
        memory=WorkingMemory(),
        max_steps=5
    )

    return agent


async def test_agent(agent: SimpleAgent, label: str):
    """Run a quick test on the agent."""
    
    print(f"\n{'─' * 60}")
    print(f"Testing: {label}")
    print('─' * 60)
    
    test_queries = [
        "What is 25 times 4?",
        "Calculate 150 divided by 6",
    ]
    
    for query in test_queries:
        print(f"\nQuery: {query}")
        try:
            agent.memory.clear()
            response = await agent.arun(query)
            print(f"Response: {response}")
        except Exception as e:
            print(f"Error: {e}")


async def main():
    print("=" * 70)
    print("FAIR-LLM: Agent Configuration Save/Load Demo")
    print("=" * 70)
    
    # Create output directory
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    config_path = OUTPUT_DIR / "calculator_agent.json"
    
    print("\n" + "=" * 60)
    print("INITIALIZING LLM")
    print("=" * 60)
    
    llm = HuggingFaceAdapter(MODEL_NAME)

    print("\n" + "=" * 60)
    print("TWO WAYS TO CREATE PROMPT CONTENT")
    print("=" * 60)

    # Path 1: programmatically - a fresh PromptBuilder, fields set in Python.
    builder_from_code = build_calculator_prompts()
    print("\nPath 1: PromptBuilder constructed in Python.")

    # Path 2: from a prompt-store file committed next to the application.
    builder_from_file = load_builder(PROMPTS_FILE)
    print(f"Path 2: load_builder({PROMPTS_FILE.name})")

    # Same content either way - extract_prompts is the canonical
    # serialization, so equality here is equality of everything the
    # builder contributes to the prompt.
    assert extract_prompts(builder_from_code) == extract_prompts(builder_from_file)
    print("Equivalent: extract_prompts() matches field for field.")

    # Build with the file-loaded builder: prompts stay data your team can
    # read, diff, and optimize without touching Python.
    original_agent = build_calculator_agent(llm, builder_from_file)
    await test_agent(original_agent, "Original Agent")
    
    print("\n" + "=" * 60)
    print("SAVING AGENT CONFIGURATION")
    print("=" * 60)
    
    config = save_agent_config(original_agent, str(config_path))
    
    print(f"\nSaved to: {config_path}")
    print("\nConfiguration contents:")
    print(f"• Role: {config['role_definition'][:50]}...")
    print(f"• Tools: {config['agent']['tools']}")
    print(f"• Examples: {len(config['examples'])}")
    print(f"• Max steps: {config['agent']['max_steps']}")
    print(f"• Model: {config['model']['model_name']}")
    
    print("\n" + "=" * 60)
    print("LOADING AGENT FROM CONFIGURATION")
    print("=" * 60)
    
    loaded_agent = load_agent(str(config_path), llm)
    await test_agent(loaded_agent, "Loaded Agent")
    
    print("\n" + "=" * 60)
    print("INSPECTING CONFIGURATION")
    print("=" * 60)
    
    config_dict = load_agent_config(str(config_path))

    print("\nMetadata:")
    print(f"Optimized: {config_dict['metadata']['optimized']}")
    print(f"Exported at: {config_dict['metadata']['exported_at']}")
    print(f"Source: {config_dict['metadata']['source']}")

    await demonstrate_live_prompt_swap(loaded_agent)
    await demonstrate_live_registry_swap(loaded_agent)


async def demonstrate_live_prompt_swap(agent: SimpleAgent):
    """Save the live prompts to a file, edit the file, hot-swap it back.

    The planner.prompt_builder SETTER is the supported surface for runtime
    prompt changes: assignment replaces the content and invalidates the
    planner's prepared-prompt cache, so the very next plan call renders from
    the new prompts. The parser keeps working regardless - the mandatory
    format rules are merged on every build and cannot be customized away.
    """
    print("\n" + "=" * 60)
    print("LIVE PROMPT SWAP (prompt store)")
    print("=" * 60)

    prompts_path = OUTPUT_DIR / "calculator_prompts.json"

    # 1. Save the running planner's prompt content to a prompt-store file.
    save_builder(agent.planner.prompt_builder, prompts_path)
    print(f"\nPrompts saved to: {prompts_path}")

    # 2. Edit the file - the same edit a user makes by hand in an editor.
    prompts = json.loads(prompts_path.read_text(encoding="utf-8"))
    prompts["role_definition"] = (
        "You are a terse calculator assistant. Use the calculator tool for "
        "every computation and answer with the bare number only - no "
        "sentences, no punctuation, just the numeric result."
    )
    prompts_path.write_text(
        json.dumps(prompts, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print("Edited role_definition in the file (terse persona).")

    # 3. Hot-swap: assignment through the setter picks the file back up and
    #    invalidates the prepared-prompt cache. Same agent, same memory, new
    #    prompt on the next call.
    agent.planner.prompt_builder = load_builder(prompts_path)
    print("Swapped into the running agent via planner.prompt_builder = ...")

    await test_agent(agent, "After live prompt swap (terse persona)")


async def demonstrate_live_registry_swap(agent: SimpleAgent):
    """Swap the agent's whole toolset at runtime through tool_registry.

    The planner.tool_registry SETTER is the surface for changing what the
    agent can DO, mirroring the prompt_builder setter for what it SAYS:
    assignment invalidates the prepared-prompt cache, so the very next plan
    call renders the new tool catalog. An application uses this to gate
    toolsets per user, per environment, or per session phase; an MCP
    re-discovery makes the same move when it rebuilds the registry.

    The catalog and dispatch must agree: the planner renders what the model
    may call, the executor dispatches what actually runs. Swapping a
    registry therefore pairs the planner assignment with an executor built
    on the same registry object.
    """
    print("\n" + "=" * 60)
    print("LIVE TOOLSET SWAP (tool_registry setter)")
    print("=" * 60)

    catalog_before = agent.planner.render_system_prompt()
    print(f"\n'weather' in catalog before swap: {'weather' in catalog_before}")

    registry_v2 = ToolRegistry()
    registry_v2.register_tool(SafeCalculatorTool())
    registry_v2.register_tool(WeatherTool())

    agent.planner.tool_registry = registry_v2
    agent.tool_executor = ToolExecutor(registry_v2)
    print("Swapped in a calculator+weather registry via planner.tool_registry = ...")

    catalog_after = agent.planner.render_system_prompt()
    print(f"'weather' in catalog after swap:  {'weather' in catalog_after}")

    agent.memory.clear()
    response = await agent.arun("What is the weather in Denver?")
    print("\nQuery: What is the weather in Denver?")
    print(f"Response: {response}")


if __name__ == "__main__":
    asyncio.run(main())