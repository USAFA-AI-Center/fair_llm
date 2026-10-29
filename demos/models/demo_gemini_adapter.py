# <NOT_REVIEWED>
"""
Talk to Google Gemini through GeminiAdapter, an AbstractChatModel like any other.

Overview:
    The demo asks one question, asks it again under an 8-token output
    budget, streams an answer, sends a small generated JPEG, prints the
    events the bus saw, and runs the conformance suite against the live API.

Teaches:
    - GeminiAdapter: invoke, stream and image input with plain Messages
    - Message.usage: token counts and the typed stop reason on every reply
    - ModelInvocationEvent: one per call on a bound AgentEventBus
    - check_chat_model_conformance: the shared contract checks, live

You will see:
    Each reply with its usage line (the budgeted call stops on LENGTH), the
    stream's chunks, one event line per call, and the conformance report.

Prerequisites:
    - Packages: pip install "fair-llm[documents,gemini]" (documents brings
        pillow, which draws the test image)
    - Services: the Gemini API over the network
    - Keys: GEMINI_API_KEY (or GOOGLE_API_KEY), on a paid tier; the
        conformance section sends about twenty requests in a minute, more
        than a free-tier key allows
    - Model: gemini-3.6-flash; set FAIR_LLM_DEMO_GEMINI to override

Run:
    python demos/models/demo_gemini_adapter.py
"""

import io
import os

from PIL import Image, ImageDraw

from fairlib import (
    AgentEventBus,
    ChatModelConformanceCase,
    GeminiAdapter,
    Message,
    ModelInvocationEvent,
    check_chat_model_conformance,
)

MODEL_NAME = os.environ.get("FAIR_LLM_DEMO_GEMINI", "gemini-3.6-flash")


def sample_jpeg() -> bytes:
    """A 96x96 JPEG: a red square with a blue circle, on white."""
    image = Image.new("RGB", (96, 96), "white")
    draw = ImageDraw.Draw(image)
    draw.rectangle((12, 12, 84, 84), fill="red")
    draw.ellipse((30, 30, 66, 66), fill="blue")
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG")
    return buffer.getvalue()


def show_usage(label: str, reply: Message) -> None:
    usage = reply.usage
    if usage is None:
        print(f"[{label}] no usage record on the reply")
        return
    print(
        f"[{label}] prompt {usage.prompt_tokens} / completion "
        f"{usage.completion_tokens} tokens; stop reason "
        f"{usage.done_reason.value if usage.done_reason else None} "
        f"(provider said {usage.raw_done_reason!r}); model {usage.model}"
    )


def main() -> None:
    # Construction-time generation defaults ride with every call; a call's
    # own options override them key by key (the picture question below
    # sets temperature to 0.0 over this default).
    llm = GeminiAdapter(model_name=MODEL_NAME, timeout=60, options={"temperature": 0.2})
    bus = AgentEventBus()
    events = []
    bus.subscribe(ModelInvocationEvent, events.append)
    llm.bind_event_bus(bus)

    question = [
        Message(role="system", content="Answer in one short sentence."),
        Message(role="user", content="Why does the sky look blue in daytime?"),
    ]

    print("=== 1. One question, one reply ===")
    reply = llm.invoke(question)
    print(reply.content)
    show_usage("invoke", reply)

    print("\n=== 2. The same question under a budget of 8 output tokens ===")
    short = llm.invoke(question, max_tokens=8)
    print(
        f"content: {short.content!r} (a thinking model may spend the whole budget on thoughts)"
    )
    show_usage("budgeted", short)

    print("\n=== 3. Streaming ===")
    # A chunk with no content carries the usage the provider has counted so
    # far, so a stream that breaks off is still charged what it used.
    pieces = []
    usage_only = 0
    for chunk in llm.stream(
        [Message(role="user", content="Count from one to five in words.")]
    ):
        if chunk.content:
            pieces.append(chunk.content)
            print(chunk.content, end="", flush=True)
        elif chunk.usage is not None:
            usage_only += 1
    print()
    print(f"[stream] {len(pieces)} content chunk(s), {usage_only} carrying usage only")

    print("\n=== 4. A picture, typed from its own bytes ===")
    picture = Message(
        role="user",
        content="Describe the shapes and colors in this image in one sentence.",
        images=(sample_jpeg(),),
    )
    seen = llm.invoke([picture], temperature=0.0)
    print(seen.content)
    show_usage("vision", seen)

    print("\n=== 5. What the bus saw ===")
    for event in events:
        print(
            f"{event.provider}/{event.model_name}: {event.outcome.value} in "
            f"{event.duration_ms:.0f} ms, {event.message_count} message(s), "
            f"usage {event.usage.prompt_tokens if event.usage else None}/"
            f"{event.usage.completion_tokens if event.usage else None}"
        )

    print("\n=== 6. The conformance suite, on the live wire ===")
    report = check_chat_model_conformance(
        ChatModelConformanceCase(
            model=GeminiAdapter(model_name=MODEL_NAME, timeout=60),
            vision_sample=picture,
            deterministic=False,
            timeout_seconds=90,
        )
    )
    print(report.render())


if __name__ == "__main__":
    main()
