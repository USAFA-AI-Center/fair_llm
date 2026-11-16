# <REVIEWED_APPROVED>
# demos/usage_telemetry/demo_usage_telemetry.py
"""
Read the token counts, duration and stop reason an adapter attaches to a reply.

Overview:
    The demo makes one ordinary call through a ChatModel over OllamaAdapter,
    which the model ends on its own, then repeats it with a two-token output
    budget so the model is cut off mid-answer. It then routes each reply on its
    DoneReason member.

Teaches:
    - Message.usage: the Usage record on every reply (tokens, duration, model,
        stop reason)
    - DoneReason: the normalized stop reason, compared by member; STOP means
        the model ended its answer, LENGTH means the output budget ran out

You will see:
    Each reply with its usage fields, then what a caller does with each one.
    The first reply's done_reason is DoneReason.STOP and the second's is
    DoneReason.LENGTH.

Prerequisites:
    - Packages: pip install fair-llm
    - Services: Ollama on localhost:11434
    - Model: qwen3-vl-instruct-16k; set FAIR_LLM_DEMO_MODEL to override

Run:
    python demos/usage_telemetry/demo_usage_telemetry.py
"""

import asyncio
import os
from typing import Optional

from fairlib import ChatModel, DoneReason, Message, OllamaAdapter, Usage

MODEL_NAME = os.getenv("FAIR_LLM_DEMO_MODEL", "qwen3-vl-instruct-16k")
QUESTION = "Reply with only the three primary colors of paint, separated by commas."


def show(usage: Optional[Usage]) -> None:
    if usage is None:
        print("  (this backend reported no usage)")
        return
    print(f"  prompt tokens:     {usage.prompt_tokens}")
    print(f"  completion tokens: {usage.completion_tokens}")
    print(f"  total duration:    {usage.total_duration_ms:.0f} ms")
    print(f"  model:             {usage.model}")
    print(f"  done_reason:       {usage.done_reason} (raw: {usage.raw_done_reason})")


async def main() -> None:
    print(f"Model: {MODEL_NAME} via Ollama\n")

    model = ChatModel(
        OllamaAdapter(model_name=MODEL_NAME), options={"temperature": 0.0}
    )

    print("A normal call - the reply carries what it cost and why it stopped:")
    reply = await model.ainvoke([Message.user(QUESTION)])
    print(f'  reply: "{reply.text}"')
    show(reply.usage)

    print(
        "\nThe same question with a two-token output budget - the model is cut"
        "\noff mid-answer, and the truncation is not silent:"
    )
    truncated = await model.ainvoke([Message.user(QUESTION)], max_tokens=2)
    print(f'  reply: "{truncated.text}"')
    show(truncated.usage)

    # A caller branches on the DoneReason member, never on the provider's own
    # word, so the same code reads every adapter's stop reason.
    print("\nRouting each reply on its stop reason:")
    for message in (reply, truncated):
        done_reason = None
        if message.usage is not None:
            done_reason = message.usage.done_reason
        if done_reason is DoneReason.STOP:
            print("  STOP:   the model ended its answer itself; use it as is")
        elif done_reason is DoneReason.LENGTH:
            print(
                f'  LENGTH: the answer is cut off at "{message.text}"; raise the'
                " output budget or shorten the request"
            )
        else:
            print(f"  {done_reason}: no rule for this stop reason; log it")


if __name__ == "__main__":
    asyncio.run(main())
