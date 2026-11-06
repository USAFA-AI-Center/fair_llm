# <NOT_REVIEWED>
"""
Stream an agent's model calls as typed events and show the final answer as it streams.

Overview:
    A calculator agent answers one question with streaming on, twice: with
    constrained decoding (the reply is a JSON action) and without (key-value
    text lines). One consumer prints every chunk; another, the chat surface,
    prints only the final-answer text the planner's filter recovers.

Teaches:
    - ModelStreamStartEvent, ModelStreamChunkEvent, ModelStreamEndEvent: a
        stream's start, text deltas and end
    - ModelStreamAnswerEvent: the final-answer text of a stream, recovered by
        the filter the planner supplies (planner.stream_filter()); the chat
        surface builds no filter and reads no format
    - StreamFinishReason: how a stream ended; the chat surface keeps a
        stream's answer text only when it ended COMPLETED
    - SimpleAgent(stream=True), ReActPlanner(stream=True): turn streaming on

You will see:
    For each run, the filter the planner supplies, each stream's raw feed
    and how it ended, then the streamed final-answer text of the completed
    streams beside the returned answer; the point is that the two match.

Prerequisites:
    - Packages: pip install "fair-llm[grammar]"
    - Hardware: a GPU with about 16 GB
    - Model: Qwen/Qwen2.5-7B-Instruct; set FAIR_LLM_DEMO_MODEL to override

Run:
    python demos/events/demo_streaming_agent.py
"""

import asyncio
import os
from typing import Dict, List

from fairlib import (
    AgentEventBus,
    ChatModel,
    HuggingFaceAdapter,
    ModelStreamAnswerEvent,
    ModelStreamChunkEvent,
    ModelStreamEndEvent,
    ModelStreamStartEvent,
    ReActPlanner,
    ReplyFormat,
    RoleDefinition,
    SafeCalculatorTool,
    SimpleAgent,
    StreamFinishReason,
    ToolExecutor,
    ToolRegistry,
    WorkingMemory,
)

MODEL_NAME = os.environ.get("FAIR_LLM_DEMO_MODEL", "Qwen/Qwen2.5-7B-Instruct")

QUESTION = "What is 6 times 7? Use the calculator tool, then answer in one sentence."


def build_agent(llm, bus: AgentEventBus, constrained: bool) -> SimpleAgent:
    tools = ToolRegistry()
    tools.register_tool(SafeCalculatorTool())
    # reply_format decides the text path the constrained_decoding=False run takes.
    planner = ReActPlanner(
        llm,
        tools,
        reply_format=ReplyFormat.KEY_VALUE,
        stream=True,
        constrained_decoding=constrained,
    )
    planner.prompt_builder.role_definition = RoleDefinition(
        "You are a concise assistant. Use your tools when a request needs "
        "them and follow the strict formatting rules that follow."
    )
    return SimpleAgent(
        llm=llm,
        planner=planner,
        tool_executor=ToolExecutor(tools),
        memory=WorkingMemory(),
        events=bus,
        stream=True,
    )


def watch_streams(bus: AgentEventBus) -> Dict[int, List[str]]:
    """Subscribe the raw feed and the chat surface; return the answer text kept per stream."""

    # Consumer 1: the raw feed. Every delta of every stream, tagged by
    # stream so overlapping streams (a retry, the validator rewrite)
    # stay distinguishable.
    def on_start(event: ModelStreamStartEvent) -> None:
        print(
            f"\n--- stream {event.stream_id} started "
            f"({event.source.value}, step={event.step}) ---"
        )
        print("raw feed: ", end="", flush=True)

    def on_chunk(event: ModelStreamChunkEvent) -> None:
        print(event.text, end="", flush=True)

    def on_end(event: ModelStreamEndEvent) -> None:
        print(
            f"\n--- stream {event.stream_id} ended: {event.finish_reason.value}, "
            f"{event.chunk_count} chunks, {event.total_chars} chars ---"
        )

    bus.subscribe(ModelStreamStartEvent, on_start)
    bus.subscribe(ModelStreamChunkEvent, on_chunk)
    bus.subscribe(ModelStreamEndEvent, on_end)

    # Consumer 2: the chat surface. The planner's filter has already picked
    # the final-answer text out of each of its streams, so the surface only
    # collects it. A stream with no answer (a tool call, or a validator
    # rewrite, which is plain text the run returns) publishes none.
    answers: Dict[int, List[str]] = {}

    def chat_on_answer(event: ModelStreamAnswerEvent) -> None:
        answers.setdefault(event.stream_id, []).append(event.text)

    # A stream that did not complete (degraded, cancelled, or an error)
    # produced no answer, so the surface drops the text it collected from it.
    def chat_on_end(event: ModelStreamEndEvent) -> None:
        if event.finish_reason is StreamFinishReason.COMPLETED:
            return
        dropped = "".join(answers.pop(event.stream_id, []))
        print(
            f"\n[chat] dropped stream {event.stream_id} "
            f"({event.finish_reason.name}): {dropped!r}"
        )

    bus.subscribe(ModelStreamAnswerEvent, chat_on_answer)
    bus.subscribe(ModelStreamEndEvent, chat_on_end)
    return answers


async def main() -> None:
    print(
        f"Loading {MODEL_NAME} via the HuggingFaceAdapter (first run downloads weights)..."
    )
    llm = ChatModel(
        HuggingFaceAdapter(MODEL_NAME, do_sample=False), options={"max_tokens": 512}
    )
    declared = "response_schema" in llm.get_model_capabilities().generation_options
    print(f"The model declares response_schema: {declared}")

    for label, constrained in [
        ("constrained JSON action", True),
        ("key-value text path", False),
    ]:
        print(f"\n=== Run: {label} (constrained_decoding={constrained}) ===")
        bus = AgentEventBus()
        agent = build_agent(llm, bus, constrained)
        # The planner supplies the filter for its own reply format; the chat
        # surface in watch_streams never builds one, it reads the answer events.
        stream_filter = agent.planner.stream_filter()
        print(
            f"The planner streams through {type(stream_filter).__name__}; "
            "the chat surface does not need it"
        )
        answers = watch_streams(bus)

        print(f"Question: {QUESTION}")
        answer = await agent.arun(QUESTION)

        print()
        for stream_id, parts in answers.items():
            print(f"answer text of stream {stream_id}: {''.join(parts)!r}")
        streamed = "".join("".join(parts) for parts in answers.values())
        print(f"Streamed final answer: {streamed!r}")
        print(f"Returned final answer: {answer!r}")

    print(
        "\nIn each run the returned answer and the streamed turn came from the "
        "SAME model call - streaming is a consumption mode, not a second run."
    )


if __name__ == "__main__":
    asyncio.run(main())
