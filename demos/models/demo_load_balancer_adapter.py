# <NOT_REVIEWED>
"""
Build LoadBalancerAdapter and chat with it through ainvoke and astream.

Overview:
    The demo connects to a vllm_load_manager, asks the model it serves one
    question with ainvoke, then asks a follow-up with astream. Both calls
    belong to AbstractChatModel, the interface every fairlib adapter
    implements, so they read the same on every model. The manager returns
    each reply whole, so astream yields it as one chunk.

Teaches:
    - LoadBalancerAdapter(manager_ip=..., port=..., model=...): a model the
        load manager at manager_ip and port spreads over its GPU nodes;
        the adapter checks the model with the manager when it is built
    - ainvoke(messages): one call, one assistant Message; a conversation is
        the list of Messages you send
    - astream(messages): the reply as Message chunks, printed as they arrive

You will see:
    The model's one-sentence answer, then its answer to the follow-up,
    printed as the one chunk the manager returns.

Prerequisites:
    - Packages: pip install fair-llm
    - Services: a vllm_load_manager on localhost:8123 with at least one
        vllm_load_node serving the model; set FAIR_LLM_LB_HOST and
        FAIR_LLM_LB_PORT to use another; scripts/lb_load_rig.sh up stands
        one up locally on Ollama
    - Model: mistralai/Mistral-7B-Instruct-v0.3; set FAIR_LLM_LB_MODEL to
        override

Run:
    python demos/models/demo_load_balancer_adapter.py
"""

import asyncio
import os

from fairlib import LoadBalancerAdapter, Message


async def main() -> None:
    llm = LoadBalancerAdapter(
        manager_ip=os.environ.get("FAIR_LLM_LB_HOST", "localhost"),
        port=int(os.environ.get("FAIR_LLM_LB_PORT", "8123")),
        model=os.environ.get("FAIR_LLM_LB_MODEL", "mistralai/Mistral-7B-Instruct-v0.3"),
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
