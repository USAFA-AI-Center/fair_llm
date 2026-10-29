# <NOT_REVIEWED>
"""
Use a local Hugging Face model through HuggingFaceAdapter, then as an agent's model.

Overview:
    The demo loads one model and calls each adapter method in turn, then
    builds a calculator agent on the same adapter, asks it one question,
    and opens an interactive chat when run in a terminal.

Teaches:
    - HuggingFaceAdapter: invoke, ainvoke, stream, astream and chat, with
        generation options per call
    - get_model_capabilities: what the adapter reports the model can do
    - DegradedResponse: what a stream raises on a provider failure

You will see:
    The transformers version, the capability fields, one reply per method,
    and the agent's answer to 123 * 45. Type exit to leave the chat.

Prerequisites:
    - Packages: pip install "fair-llm[local]"
    - Hardware: a GPU with about 16 GB
    - Model: qwen25-7b; set FAIR_LLM_DEMO_MODEL to override

Run:
    python demos/models/demo_huggingface.py
"""

# --- Step 1: Import the necessary components ---
import asyncio
import os
import sys
from dataclasses import fields
from importlib.metadata import version

from fairlib import (
    DegradedResponse,
    FairlibError,
    HuggingFaceAdapter,
    Message,
    ReActPlanner,
    RoleDefinition,
    SafeCalculatorTool,
    SimpleAgent,
    ToolExecutor,
    ToolRegistry,
    WorkingMemory,
)

MODEL_NAME = os.environ.get("FAIR_LLM_DEMO_MODEL", "qwen25-7b")


async def main():
    """
    The main function to demonstrate the HuggingFace adapter.
    """

    # Step 2: show the installed transformers version.
    print("=== HuggingFace Adapter Demo ===\n")
    # Read from the installed package's metadata: the provider SDK itself is
    # imported only inside fairlib's model abstraction layer.
    print(f"  transformers version: {version('transformers')}\n")

    # Step 3: load the model.
    # The adapter picks its attention implementation itself. You can name
    # one with attn_implementation, for example "flash_attention_2" (needs
    # the flash-attn package) or "eager" (no optimized attention).
    print(f"Loading model: {MODEL_NAME}")
    llm = HuggingFaceAdapter(
        model_name=MODEL_NAME,
        quantized=False,
        stream=True,
        auth_token=None,
        verbose=True,
        max_new_tokens=256,
        temperature=0.3,
        top_p=0.9,
        # attn_implementation="flash_attention_2",
    )
    print("Model loaded successfully.\n")

    # --- Step 4: _prepare_messages() - clean dict output ---
    # This helper strips metadata and None fields so a chat template does
    # not choke on unexpected keys.
    print("=== _prepare_messages() - Clean Message Dicts ===")
    raw_messages = [
        Message(role="system", content="Be concise.", metadata={"source": "demo"}),
        Message(role="user", content="Hello!", name=None, tool_calls=None),
    ]
    prepared = llm._prepare_messages(raw_messages)
    for i, d in enumerate(prepared):
        print(f"  Message {i}: {d}")
    print("  -> No 'metadata', 'tool_calls=None', or 'name=None' in output\n")

    # --- Step 5: get_model_capabilities() ---
    # What the adapter reports about this model is the one place a caller
    # learns what it can do; the demo never inspects the adapter's internals.
    print("=== get_model_capabilities() ===")
    caps = llm.get_model_capabilities()
    for field in fields(caps):
        print(f"  {field.name}: {getattr(caps, field.name)}")
    print()

    # --- Step 6: invoke() - synchronous generation ---
    print("=== invoke() ===")
    response = llm.invoke(
        [
            Message(role="system", content="You are a helpful assistant. Be concise."),
            Message(role="user", content="What are three planets in our solar system?"),
        ],
        max_new_tokens=128,
        temperature=0.5,
        top_p=0.9,
        do_sample=True,
    )
    print(f"  Assistant: {response.content}\n")

    # --- Step 7: ainvoke() - async generation ---
    print("=== ainvoke() ===")
    async_response = await llm.ainvoke(
        [Message(role="user", content="Name three programming languages.")],
        max_new_tokens=64,
    )
    print(f"  Assistant: {async_response.content}\n")

    # --- Step 8: stream() - synchronous streaming ---
    # Streams raise DegradedResponse on provider failure instead of
    # yielding an error-text chunk, so wrap iteration when rendering.
    print("=== stream() - Synchronous Streaming ===")
    print("  Assistant: ", end="", flush=True)
    try:
        for chunk in llm.stream(
            [Message(role="user", content="Count from 1 to 5.")],
            max_new_tokens=64,
        ):
            print(chunk.content, end="", flush=True)
    except DegradedResponse as exc:
        print(f"\n  [stream degraded: {exc.kind.value}]")
    print("\n")

    # --- Step 9: astream() - async streaming ---
    print("=== astream() - Async Streaming ===")
    print("  Assistant: ", end="", flush=True)
    try:
        async for chunk in llm.astream(
            [Message(role="user", content="Write a short greeting.")],
            max_new_tokens=64,
        ):
            print(chunk.content, end="", flush=True)
    except DegradedResponse as exc:
        print(f"\n  [stream degraded: {exc.kind.value}]")
    print("\n")

    # --- Step 10: chat() - convenience method ---
    print("=== chat() - Convenience Method ===")
    chat_response = llm.chat(
        [Message(role="user", content="What is 2 + 2?")],
        temperature=0.3,
    )
    print(f"  Assistant: {chat_response}\n")

    # --- Step 11: The same adapter as the brain of an agent ---
    # Everything above talked to the model directly. An agent wraps the
    # adapter with a planner, tools, and memory, so the model can reason
    # about when to call a tool instead of guessing at arithmetic.
    print("=" * 60)
    print("Interactive agent - type 'exit' or 'quit' to stop.")
    print("=" * 60)

    tool_registry = ToolRegistry()
    tool_registry.register_tool(SafeCalculatorTool())
    planner = ReActPlanner(llm, tool_registry)
    planner.prompt_builder.role_definition = RoleDefinition(
        "You are a friendly assistant. Use the calculator for any arithmetic "
        "and keep answers short."
    )
    agent = SimpleAgent(
        llm=llm,
        planner=planner,
        tool_executor=ToolExecutor(tool_registry),
        memory=WorkingMemory(),
        max_steps=6,
    )

    print("\nYou: What is 123 * 45?")
    try:
        print(f"Agent: {await agent.arun('What is 123 * 45?')}")
    except FairlibError as exc:
        # A small sampled model can wander; the framework reports that as a
        # typed error rather than a made-up answer.
        print(f"Agent run ended with {type(exc).__name__}: {exc}")

    if not sys.stdin.isatty():
        return
    while True:
        try:
            user_input = input("\nYou: ")
            if user_input.lower() in ["exit", "quit"]:
                print("Agent: Goodbye!")
                break
            print(f"Agent: {await agent.arun(user_input)}")
        except KeyboardInterrupt:
            print("\nExiting...")
            break


if __name__ == "__main__":
    asyncio.run(main())
