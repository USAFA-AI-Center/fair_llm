# <NOT_REVIEWED>
"""
Build OllamaAdapter and chat with it through ainvoke and astream.

Overview:
    The demo connects to a running Ollama server, asks its model one
    question with ainvoke, then streams its answer to a follow-up with
    astream. Both calls belong to AbstractChatModel, the interface every
    fairlib adapter implements, so they read the same on every model.

Teaches:
    - OllamaAdapter(model_name=..., host=...): a model the Ollama server at
        host serves; nothing loads in this process
    - ainvoke(messages): one call, one assistant Message; a conversation is
        the list of Messages you send
    - astream(messages): the reply as Message chunks, printed as they arrive

You will see:
    The model's one-sentence answer, then its answer to the follow-up,
    printed piece by piece as it streams.

Prerequisites:
    - Packages: pip install fair-llm
    - Services: Ollama on localhost:11434
    - Model: qwen3-vl-instruct-16k; set FAIR_LLM_DEMO_MODEL to override

Run:
    python demos/models/demo_ollama_adapter.py
"""

import asyncio
import os

from fairlib import Message, OllamaAdapter


async def main() -> None:
    llm = OllamaAdapter(
        model_name=os.environ.get("FAIR_LLM_DEMO_MODEL", "qwen3-vl-instruct-16k"),
        host="http://localhost:11434",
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
