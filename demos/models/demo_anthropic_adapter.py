# <NOT_REVIEWED>
# demos/models/demo_anthropic_adapter.py
"""
Wrap AnthropicAdapter in a ChatModel and chat with it through ainvoke and astream.

Overview:
    The demo wraps an adapter for an Anthropic Claude model in a ChatModel,
    asks it one question with ainvoke, then streams its answer to a follow-up
    with astream. Both calls belong to ChatModel, which drives any adapter,
    so they read the same on every model.

Teaches:
    - ChatModel(AnthropicAdapter(model_name=...)): the first line of an agent.
        With no api_key passed, the adapter reads the key from the
        ANTHROPIC_API_KEY environment variable; fairlib does not read .env files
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

from fairlib import AnthropicAdapter, ChatModel, Message


async def main() -> None:
    llm = ChatModel(
        AnthropicAdapter(
            model_name=os.environ.get("FAIR_LLM_DEMO_MODEL", "claude-opus-4-8")
        )
    )

    messages = [
        Message.system("You are a concise assistant."),
        Message.user("What is a large language model, in one sentence?"),
    ]
    print("--- ainvoke ---")
    reply = await llm.ainvoke(messages)
    print(reply.text)

    messages = [
        *messages,
        reply,
        Message.user("Name one task it does well, in a short phrase."),
    ]
    print("\n--- astream ---")
    async for chunk in llm.astream(messages):
        print(chunk.text, end="", flush=True)
    print()


if __name__ == "__main__":
    asyncio.run(main())
