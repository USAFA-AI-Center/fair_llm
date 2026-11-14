# <REVIEWED_APPROVED>
# demos/models/demo_huggingface_adapter.py
"""
Wrap HuggingFaceAdapter in a ChatModel and chat with it through ainvoke and astream.

Overview:
    The demo wraps an adapter for a local Hugging Face model in a ChatModel,
    asks it one question with ainvoke, then streams its answer to a follow-up
    with astream. Both calls belong to ChatModel, which drives any adapter,
    so they read the same on every model.

Teaches:
    - ChatModel(HuggingFaceAdapter(model_name=...)): the first line of an agent.
        The adapter loads the model onto the local GPU; a gated model reads its
        Hugging Face token from HF_TOKEN
    - ainvoke(messages): one call, one assistant Message; a conversation is
        the list of Messages you send
    - astream(messages): the reply as Message chunks, printed as they arrive

You will see:
    The model's one-sentence answer, then its answer to the follow-up,
    printed piece by piece as it streams. Afterwards you may chat with
    the base language model, type 'quit' or 'exit' to stop.

Prerequisites:
    - Packages: pip install "fair-llm[local]"
    - Hardware: a GPU with about 16 GB
    - Model: qwen25-7b; set FAIR_LLM_DEMO_MODEL to override

Run:
    python demos/models/demo_huggingface_adapter.py
"""

import asyncio
import os
import sys

from fairlib import ChatModel, HuggingFaceAdapter, Message


async def main() -> None:
    model_name = os.environ.get("FAIR_LLM_DEMO_MODEL", "qwen25-7b")
    print(f"Loading {model_name} onto the GPU...")
    llm = ChatModel(HuggingFaceAdapter(model_name=model_name, do_sample=False))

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
        Message.user("Name one task it does well, in less than 200 words."),
    ]
    print("\n--- astream ---")
    async for chunk in llm.astream(messages):
        print(chunk.text, end="", flush=True)
    print()

    while True:
        try:
            user_input = input("\nYou: ")
            if not sys.stdin.isatty():
                print(user_input)
            if user_input.lower() in ["exit", "quit"]:
                print("LLM: Goodbye!")
                break
            messages = [
                *messages,
                Message.user(user_input),
            ]
            llm_response = await llm.ainvoke(messages)
            print(f"LLM: {llm_response.text}")

            # The reply joins the conversation, so the next turn sees it.
            messages.append(llm_response)

        except (EOFError, KeyboardInterrupt):
            # End of piped input or Ctrl-C: the session is over.
            print("\nExiting...")
            break


if __name__ == "__main__":
    asyncio.run(main())
