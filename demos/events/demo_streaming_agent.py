# <NOT_REVIEWED>
"""
Stream an agent's model calls as typed events and pick out the final answer.

Overview:
    A calculator agent answers one question with streaming on, twice: with
    constrained decoding (the reply is a JSON action) and without (key-value
    text lines). One consumer prints every chunk; another prints only the
    final-answer text.

Teaches:
    - ModelStreamStartEvent, ModelStreamChunkEvent, ModelStreamEndEvent: a
        stream's start (with its reply_format), text deltas and end
    - final_answer_stream_filter: a filter for a reply_format that passes only
        the final-answer text
    - StreamFinishReason: how a stream ended; the chat surface keeps a
        stream's filtered text only when it ended COMPLETED
    - SimpleAgent(stream=True), ReActPlanner(stream=True): turn streaming on

You will see:
    Each stream's raw feed and how it ended, then the filtered final-answer
    text of the completed streams beside the returned answer; the point is
    that the two match.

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
    AbstractStreamFilter,
    AgentEventBus,
    HuggingFaceAdapter,
    ModelStreamChunkEvent,
    ModelStreamEndEvent,
    ModelStreamStartEvent,
    ReActPlanner,
    ReplyFormat,
    RoleDefinition,
    SafeCalculatorTool,
    SimpleAgent,
    StreamFinishReason,
    StreamSource,
    ToolExecutor,
    ToolRegistry,
    WorkingMemory,
    final_answer_stream_filter,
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


async def run_once(llm, label: str, constrained: bool) -> None:
    print(f"\n=== Run: {label} (constrained_decoding={constrained}) ===")
    bus = AgentEventBus()
    agent = build_agent(llm, bus, constrained)

    # Consumer 1: the raw feed. Every delta of every stream, tagged by
    # stream so overlapping streams (a retry, the validator rewrite)
    # stay distinguishable.
    def on_start(event: ModelStreamStartEvent) -> None:
        mode = "simulated" if event.simulated else "live"
        stated = event.reply_format.value if event.reply_format else "none"
        print(
            f"\n--- stream {event.stream_id} started "
            f"({event.source.value}, step={event.step}, {mode}) ---"
        )
        print(f"reply_format: {stated}")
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

    # Consumer 2: the chat surface. One filter per PLANNER stream, chosen
    # from the format the planner states for that stream. A stream that
    # states no format (a VALIDATOR_REWRITE stream is plain answer text)
    # gets no filter; a surface prints the returned answer for it.
    filters: Dict[int, AbstractStreamFilter] = {}
    segments: Dict[int, List[str]] = {}

    def chat_on_start(event: ModelStreamStartEvent) -> None:
        if event.source is not StreamSource.PLANNER:
            return
        stream_filter = final_answer_stream_filter(event.reply_format)
        if stream_filter is not None:
            filters[event.stream_id] = stream_filter
            segments[event.stream_id] = []

    def chat_on_chunk(event: ModelStreamChunkEvent) -> None:
        if event.stream_id in filters:
            text = filters[event.stream_id].feed(event.text)
            if text:
                segments[event.stream_id].append(text)

    # A stream that did not complete (degraded, cancelled, or an error)
    # produced no answer, so the surface drops the text it collected from it.
    def chat_on_end(event: ModelStreamEndEvent) -> None:
        if event.stream_id not in filters:
            return
        tail = filters.pop(event.stream_id).finish()
        if event.finish_reason is StreamFinishReason.COMPLETED:
            if tail:
                segments[event.stream_id].append(tail)
        else:
            dropped = "".join(segments.pop(event.stream_id))
            print(
                f"\n[chat] dropped stream {event.stream_id} "
                f"({event.finish_reason.name}): {dropped!r}"
            )

    bus.subscribe(ModelStreamStartEvent, chat_on_start)
    bus.subscribe(ModelStreamChunkEvent, chat_on_chunk)
    bus.subscribe(ModelStreamEndEvent, chat_on_end)

    print(f"Question: {QUESTION}")
    answer = await agent.arun(QUESTION)

    print()
    for stream_id, parts in segments.items():
        print(f"streamed segment of stream {stream_id}: {''.join(parts)!r}")
    streamed = "".join("".join(parts) for parts in segments.values())
    print(f"Filtered final-answer feed: {streamed!r}")
    print(f"Returned final answer:      {answer!r}")


async def main() -> None:
    print(
        f"Loading {MODEL_NAME} via the HuggingFaceAdapter (first run downloads weights)..."
    )
    llm = HuggingFaceAdapter(
        MODEL_NAME, options={"max_tokens": 512, "do_sample": False}
    )
    declared = "response_schema" in llm.get_model_capabilities().generation_options
    print(f"The model declares response_schema: {declared}")

    await run_once(llm, "constrained JSON action", constrained=True)
    await run_once(llm, "key-value text path", constrained=False)
    print(
        "\nIn each run the returned answer and the streamed turn came from the "
        "SAME model call - streaming is a consumption mode, not a second run."
    )


if __name__ == "__main__":
    asyncio.run(main())
