# <NOT_REVIEWED>
"""
Build AnthropicAdapter and chat with it through ainvoke and astream.

Overview:
    The demo builds an adapter for an Anthropic Claude model, asks it one
    question with ainvoke, then streams its answer to a follow-up with
    astream. Both calls belong to AbstractChatModel, the interface every
    fairlib adapter implements, so they read the same on every model.

Teaches:
    - AnthropicAdapter(model_name=...): with no api_key passed, it reads the
        key from the ANTHROPIC_API_KEY environment variable; fairlib does not
        read .env files
    - ainvoke(messages): one call, one assistant Message; a conversation is
        the list of Messages you send
    - astream(messages): the reply as Message chunks, printed as they arrive

You will see:
    The model's one-sentence answer, then its answer to the follow-up,
    printed piece by piece as it streams.

Prerequisites:
    - Packages: pip install "fair-llm[anthropic]"
    - Services: the Anthropic API over the network
    - Keys: ANTHROPIC_API_KEY in the environment (export
        ANTHROPIC_API_KEY=...)
    - Model: claude-opus-4-8; set FAIR_LLM_DEMO_MODEL to override

Run:
    python demos/models/demo_anthropic_adapter.py
"""

import asyncio
import os

from fairlib import AnthropicAdapter, Message


async def main() -> None:
    llm = AnthropicAdapter(
        model_name=os.environ.get("FAIR_LLM_DEMO_MODEL", "claude-opus-4-8")
    )

    messages = [
        Message(role="system", content="You are a concise assistant."),
        Message(
            role="user", content="What is a large language model, in one sentence?"
        ),
    ]
    print("--- ainvoke ---")
    reply = await llm.ainvoke(messages)
    print(reply.content)

    messages = [
        *messages,
        reply,
        Message(role="user", content="Give one example of a task it does well."),
    ]
    print("\n--- astream ---")
    async for chunk in llm.astream(messages):
        print(chunk.content, end="", flush=True)
    print()


if __name__ == "__main__":
    asyncio.run(main())
