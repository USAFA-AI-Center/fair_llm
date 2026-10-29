# <NOT_REVIEWED>
"""
Lifecycle hooks veto or modify a tool call inside the agent loop.

Overview:
    A calculator agent also has a weather_lookup tool its policy forbids. A
    pre-tool hook vetoes every tool but safe_calculator, and a post-tool
    hook labels each observation [audited]. An arithmetic question and a
    weather question run.

Teaches:
    - CallableLifecycleHooks: async functions as pre_tool and post_tool
        hooks, passed as SimpleAgent(lifecycle_hooks=...)
    - HookResult: proceed_default, veto, or modify_observation
    - LifecycleHookEvent: one per hook decision on the agent's bus
    - has_marker(message, OBSERVATION_MARKER_KEY): picks the tool
        observations out of memory

You will see:
    Each turn's hook lines and the observations memory holds: the
    calculator result prefixed [audited], and the weather call blocked
    before it ran.

Prerequisites:
    - Packages: pip install "fair-llm[local]"
    - Hardware: a GPU with about 16 GB
    - Model: qwen25-7b; set FAIR_LLM_DEMO_MODEL to override

Run:
    python demos/reliability/demo_lifecycle_hooks.py
"""

import asyncio
import os

from pydantic import BaseModel, Field

from fairlib import (
    OBSERVATION_MARKER_KEY,
    AbstractTool,
    CallableLifecycleHooks,
    HookResult,
    HuggingFaceAdapter,
    LifecycleHookEvent,
    PostToolHookContext,
    PreToolHookContext,
    ReActPlanner,
    RoleDefinition,
    SafeCalculatorTool,
    SideEffect,
    SimpleAgent,
    TextResult,
    ToolExecutor,
    ToolOutput,
    ToolRegistry,
    WorkingMemory,
    has_marker,
)

# Default matches demos/getting_started/demo_single_agent_calculator.py; override with
# FAIR_LLM_DEMO_MODEL for a stronger instruct model if needed.
MODEL_NAME = os.environ.get("FAIR_LLM_DEMO_MODEL", "qwen25-7b")


class CityInput(BaseModel):
    city: str = Field(description="The city to look up.")


class WeatherLookupTool(AbstractTool):
    """A registered tool the application's policy does not allow.

    It is in the registry, so the model sees it in the catalog and may call
    it; the pre-tool hook is what stops the call before it runs.
    """

    name = "weather_lookup"
    description = "Returns the current weather for a city."
    input_schema = CityInput
    output_schema = TextResult
    side_effect = SideEffect.READ_ONLY

    async def acall(self, tool_input: CityInput) -> ToolOutput:
        return TextResult(result=f"Sunny and 21 C in {tool_input.city}.")


async def allow_calculator_only(ctx: PreToolHookContext) -> HookResult:
    if ctx.tool_name != "safe_calculator":
        return HookResult.veto(
            f"blocked by policy: only safe_calculator may run, not {ctx.tool_name!r}"
        )
    return HookResult.proceed_default()


async def audit_observation(ctx: PostToolHookContext) -> HookResult:
    return HookResult.modify_observation(
        f"[audited] {ctx.observation}",
        reason="append audit label",
    )


def _on_hook(event: LifecycleHookEvent) -> None:
    print(
        f"  [hook] step={event.step} point={event.hook_point.value} "
        f"action={event.action.value} tool={event.tool_name!r} "
        f"reason={event.reason!r}"
    )


async def main() -> None:
    print(f"Loading local model {MODEL_NAME!r}...")
    llm = HuggingFaceAdapter(MODEL_NAME)

    tool_registry = ToolRegistry()
    tool_registry.register_tool(SafeCalculatorTool())
    tool_registry.register_tool(WeatherLookupTool())

    planner = ReActPlanner(llm, tool_registry)
    planner.prompt_builder.role_definition = RoleDefinition(
        "You are an expert mathematical calculator. Your job is to perform "
        "mathematical calculations.\n"
        "You reason step-by-step to determine the best course of action. "
        "Use safe_calculator for the arithmetic. For a weather question, "
        "call weather_lookup. If a tool call is blocked, say so in your "
        "final answer. Keep final answers short."
    )

    hooks = CallableLifecycleHooks(
        pre_tool=allow_calculator_only,
        post_tool=audit_observation,
    )

    agent = SimpleAgent(
        llm=llm,
        planner=planner,
        tool_executor=ToolExecutor(tool_registry),
        memory=WorkingMemory(max_size=30),
        max_steps=8,
        lifecycle_hooks=hooks,
    )
    agent.events.subscribe(LifecycleHookEvent, _on_hook)

    questions = (
        ("Allowed tool: the post-tool hook labels the observation", "What is 12 * 7?"),
        (
            "Blocked tool: the pre-tool hook vetoes the call before it runs",
            "What is the weather in Denver right now?",
        ),
    )
    for title, question in questions:
        print(f"\n=== {title} ===")
        print(f"You: {question}")
        # The two questions are independent, so each starts from a clean
        # history.
        agent.memory.clear()
        answer = await agent.arun(question)
        print("  Observations this turn, as memory holds them:")
        for message in agent.memory.get_history():
            if has_marker(message, OBSERVATION_MARKER_KEY):
                print(f"    {message.content}")
        print(f"Agent: {answer}")
    print("\nLifecycle hooks demo complete.")


if __name__ == "__main__":
    asyncio.run(main())
