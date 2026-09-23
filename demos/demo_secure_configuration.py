"""Build a default-deny agent; the offline demo refuses its first model call."""

import asyncio

from fairlib import (
    AbstractChatModel,
    AbstractToolRegistry,
    BasicSecurityManager,
    CapabilityBag,
    ReActPlanner,
    SimpleAgent,
    ToolExecutor,
    WorkingMemory,
)


def build_secure_agent(
    llm: AbstractChatModel,
    registry: AbstractToolRegistry,
    *,
    grants: CapabilityBag = CapabilityBag(),
) -> SimpleAgent:
    """Enable capability enforcement with no grants unless explicitly supplied."""
    security = BasicSecurityManager(capability_bag=grants)
    return SimpleAgent(
        llm=llm,
        planner=ReActPlanner(llm, registry, stream=False),
        tool_executor=ToolExecutor(registry, security_manager=security),
        memory=WorkingMemory(),
        max_steps=3,
    )


async def main() -> None:
    """Demonstrate an empty bag refusing the model before any provider request."""
    from fairlib import OpenAIAdapter, ToolRegistry
    from fairlib.core.errors import CapabilityDeniedError

    llm = OpenAIAdapter(api_key="unused-demo-placeholder", model_name="ungranted-model")
    agent = build_secure_agent(llm, ToolRegistry())
    try:
        await agent.arun("Say hello.")
    except CapabilityDeniedError as exc:
        print(f"{type(exc).__name__}: {exc.grant_kind} {exc.resource}")


if __name__ == "__main__":
    asyncio.run(main())
