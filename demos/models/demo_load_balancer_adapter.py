# <REVIEWED_APPROVED>
# demos/models/demo_load_balancer_adapter.py
"""
Wrap LoadBalancerAdapter in a ChatModel and chat with it through ainvoke and astream.

Overview:
    The demo wraps an adapter for a vllm_load_manager in a ChatModel, asks the
    model it serves one question with ainvoke, then asks a follow-up with
    astream. Both calls belong to ChatModel, which drives any adapter, so they
    read the same on every model. The
    manager returns each reply whole, so astream yields its text as one chunk.

Teaches:
    - ChatModel(LoadBalancerAdapter(manager_ip, model_name, port=...)): a model
        the load manager at manager_ip and port spreads over its GPU nodes;
        the adapter checks the model with the manager on the first call
    - ainvoke(messages): one call, one assistant Message; a conversation is
        the list of Messages you send
    - astream(messages): the reply as Message chunks; this manager sends each
        reply whole, as one chunk

You will see:
    The model's one-sentence answer, then its answer to the follow-up,
    printed as the one chunk the manager returns.

Prerequisites:
    - Packages: pip install fair-llm
    - Services: a vllm_load_manager on localhost:8123 with at least one
        vllm_load_node serving the model; set FAIR_LLM_LB_HOST and
        FAIR_LLM_LB_PORT to use another; scripts/lb_load_rig.sh up stands
        one up locally on Ollama (port 18123, llama3.1:8b: set
        FAIR_LLM_LB_PORT=18123 and FAIR_LLM_LB_MODEL=llama3.1:8b)
    - Model: mistralai/Mistral-7B-Instruct-v0.3; set FAIR_LLM_LB_MODEL to
        override

Run:
    python demos/models/demo_load_balancer_adapter.py
"""

import asyncio
import os

from fairlib import ChatModel, LoadBalancerAdapter, Message

MANAGER_IP = os.getenv("FAIR_LLM_LB_HOST", "localhost")
MANAGER_PORT = int(os.getenv("FAIR_LLM_LB_PORT", "8123"))
MODEL_NAME = os.getenv("FAIR_LLM_LB_MODEL", "mistralai/Mistral-7B-Instruct-v0.3")


async def main() -> None:
    llm = ChatModel(
        LoadBalancerAdapter(MANAGER_IP, MODEL_NAME, port=MANAGER_PORT),
        options={"temperature": 0.0},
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
    chunks = 0
    async for chunk in llm.astream(messages):
        if chunk.text:
            chunks += 1
        print(chunk.text, end="", flush=True)
    print(f"\n({chunks} chunk{'' if chunks == 1 else 's'})")


if __name__ == "__main__":
    asyncio.run(main())
