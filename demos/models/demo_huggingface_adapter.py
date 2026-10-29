# <NOT_REVIEWED>
"""
Build HuggingFaceAdapter and chat with it through ainvoke and astream.

Overview:
    The demo loads a local Hugging Face model, asks it one question with
    ainvoke, then streams its answer to a follow-up with astream. Both calls
    belong to AbstractChatModel, the interface every fairlib adapter
    implements, so they read the same on every model.

Teaches:
    - HuggingFaceAdapter(model_name=..., stream=True): loads the model onto
        the local GPU, and stream=True lets it stream; a gated model reads
        its Hugging Face token from HF_TOKEN
    - ainvoke(messages): one call, one assistant Message; a conversation is
        the list of Messages you send
    - astream(messages): the reply as Message chunks, printed as they arrive

You will see:
    The model's one-sentence answer, then its answer to the follow-up,
    printed piece by piece as it streams.

Prerequisites:
    - Packages: pip install "fair-llm[local]"
    - Hardware: a GPU with about 16 GB
    - Model: qwen25-7b; set FAIR_LLM_DEMO_MODEL to override

Run:
    python demos/models/demo_huggingface_adapter.py
"""

import asyncio
import os

from fairlib import HuggingFaceAdapter, Message


async def main() -> None:
    llm = HuggingFaceAdapter(
        model_name=os.environ.get("FAIR_LLM_DEMO_MODEL", "qwen25-7b"),
        stream=True,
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
