# demos/models/demo_ollama_adapter.py
"""
Wrap OllamaAdapter in a ChatModel and chat with it through ainvoke and astream.

Overview:
    The demo wraps an adapter for a running Ollama server in a ChatModel, asks
    its model one question with ainvoke, then streams its answer to a follow-up
    with astream. Both calls belong to ChatModel, which drives any adapter, so
    they read the same on every model. It asks the first question a second
    time with think=False, an option of Ollama's own.

Teaches:
    - ChatModel(OllamaAdapter(model_name=..., host=...)): a model the Ollama
        server at host serves; nothing loads in this process, and the first
        call reads what the model declares from the server
    - ainvoke(messages): one call, one assistant Message; a conversation is
        the list of Messages you send
    - ainvoke(messages, think=False): Ollama's own option for a thinking
        model; False asks for no thinking, and a level name such as "low"
        asks for less
    - astream(messages): the reply as Message chunks, printed as they arrive

You will see:
    The model's one-sentence answer and its completion tokens, twice: as the
    model is served, then with think=False. A thinking model such as
    qwen3:14b spends far fewer tokens the second time. On a model that does
    not think, the two counts match. Then its answer
    to the follow-up, printed piece by piece as it streams. Afterwards you
    may chat with the base language model, type 'quit' or 'exit' to stop.

Prerequisites:
    - Packages: pip install fair-llm
    - Services: Ollama on localhost:11434
    - Model: qwen3-vl-instruct-16k; set FAIR_LLM_DEMO_MODEL to override; run
        the think=False step with a thinking model such as qwen3:14b

Run:
    python demos/models/demo_ollama_adapter.py
"""

import asyncio
import os
import sys

from fairlib import ChatModel, Message, OllamaAdapter

MODEL_NAME = os.getenv("FAIR_LLM_DEMO_MODEL", "qwen3-vl-instruct-16k")


async def main() -> None:
    llm = ChatModel(
        OllamaAdapter(
            model_name=MODEL_NAME,
            host="http://localhost:11434",
        ),
        options={"temperature": 0.0},
    )

    messages = [
        Message.system("You are a concise assistant."),
        Message.user("What is a large language model, in one sentence?"),
    ]
    print("--- ainvoke ---")
    reply = await llm.ainvoke(messages)
    print(reply.text)
    if reply.usage is not None:
        print(f"completion tokens: {reply.usage.completion_tokens}")

    # think is an option of Ollama's own: ChatModel passes it because
    # OllamaAdapter declares it. A thinking model reasons before it answers, and
    # the reasoning counts in its completion tokens. False turns thinking off on
    # a model that can turn it off, such as qwen3:14b. A thinking model that
    # cannot, such as gpt-oss, takes a level name such as "low" instead.
    print("\n--- ainvoke, think=False ---")
    direct = await llm.ainvoke(messages, think=False)
    print(direct.text)
    if direct.usage is not None:
        print(f"completion tokens: {direct.usage.completion_tokens}")

    messages = [
        *messages,
        reply,
        Message.user("Name one task it does well, in a short phrase."),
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
