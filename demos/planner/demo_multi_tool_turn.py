# <NOT_REVIEWED>
"""
Let a model issue several tool calls in one turn and run them in parallel.

Overview:
    A model asked for the capital and the population of France may emit both
    lookups in one reply. The agent runs that batch through the executor,
    which runs read-only calls in parallel up to its max_parallel_tools
    ceiling. A closing pass sends two executors the same read, read, read,
    write, read batch directly: one with a ceiling of two, one with
    parallel_read_only=False.

Teaches:
    - ReActPlanner(max_actions_per_turn=4): one reply may hold up to four
        actions
    - SideEffect: read-only calls in a batch run in parallel; a mutating call
        runs alone, after the reads before it finish
    - ToolExecutor(parallel_read_only=, max_parallel_tools=): whether
        adjacent read-only calls run at the same time, and how many at once
    - ToolBatchScheduledEvent and its ScheduledGroup entries: the executor's
        scheduling decision, on the AgentEventBus
    - aexecute_batch: a batch driven directly, results in call order

You will see:
    The tool catalog the model reads, the scheduler's groups, the final answer
    and the peak number of concurrent calls (2 when the model batched the
    lookups). The closing pass prints each executor's groups, the results in
    call order, its peak concurrent reads (2 under the ceiling, 1 with
    parallel_read_only=False) and 0 reads in flight at the write.

Prerequisites:
    - Packages: pip install "fair-llm[local]"
    - Hardware: a GPU with about 30 GB
    - Model: qwen25-14b; set FAIR_LLM_DEMO_MODEL to override

Run:
    python demos/planner/demo_multi_tool_turn.py
"""

import asyncio
import os
import re
import time

from fairlib import (
    AbstractTool,
    Action,
    AgentEventBus,
    ChatModel,
    HuggingFaceAdapter,
    ReActPlanner,
    ScheduledGroup,
    SideEffect,
    SimpleAgent,
    StringInput,
    TextResult,
    ToolBatchScheduledEvent,
    ToolCallContext,
    ToolCallPostEvent,
    ToolExecutor,
    ToolInvocationError,
    ToolOutput,
    ToolRegistry,
    WorkingMemory,
)

# qwen25-14b by default: under greedy decoding the 7B model asks for one
# lookup per turn, so its run never shows a parallel batch.
MODEL_NAME = os.environ.get("FAIR_LLM_DEMO_MODEL", "qwen25-14b")

# Tiny canned knowledge bases so the demo is self-contained and deterministic.
_CAPITALS = {"france": "Paris", "japan": "Tokyo", "brazil": "Brasilia"}
_POPULATIONS = {"france": "68 million", "japan": "125 million", "brazil": "203 million"}

# A shared concurrency tracker so we can show how many calls overlapped.
_in_flight = {"now": 0, "max": 0, "reads_during_write": 0}


class _SlowLookupTool(AbstractTool):
    """A read-only lookup that sleeps to simulate I/O, so parallelism is visible."""

    input_schema = StringInput
    output_schema = TextResult
    side_effect = SideEffect.READ_ONLY

    def __init__(self, name: str, description: str, table: dict) -> None:
        self.name = name
        self.description = description
        self._table = table

    def _lookup(self, text: str) -> str:
        """Find the one known country the input names, tolerating extra words.

        A model may send "France", "france.", or "the population of France";
        each names France. Input that names no known country is a typed tool
        failure listing the countries the table holds, so the model can correct
        itself instead of reading a silent placeholder as an answer.
        """
        words = set(re.findall(r"[a-z]+", text.lower()))
        named = [country for country in self._table if country in words]
        if len(named) != 1:
            known = ", ".join(country.title() for country in self._table)
            raise ToolInvocationError(
                f"{self.name} needs exactly one country name; got {text!r}. "
                f"Known countries: {known}.",
                tool_name=self.name,
                kind=ToolInvocationError.Kind.VALIDATION,
            )
        return self._table[named[0]]

    async def acall(
        self, tool_input: StringInput, context: ToolCallContext
    ) -> ToolOutput:
        _in_flight["now"] += 1
        _in_flight["max"] = max(_in_flight["max"], _in_flight["now"])
        try:
            await asyncio.sleep(0.5)
            return TextResult(result=self._lookup(tool_input.input))
        finally:
            _in_flight["now"] -= 1


class _ReportWriterTool(AbstractTool):
    """A mutating write that appends to a shared log, so barrier ordering is
    visible: every read that entered before the write has finished before the
    write starts."""

    input_schema = StringInput
    output_schema = TextResult
    side_effect = SideEffect.MUTATING

    name = "save_report"
    description = "Persist a report line to the shared log."

    def __init__(self, log: list) -> None:
        self._log = log

    async def acall(
        self, tool_input: StringInput, context: ToolCallContext
    ) -> ToolOutput:
        # A mutating barrier never overlaps a read; record how many were in
        # flight when the write started so the closing pass can show it.
        _in_flight["reads_during_write"] = _in_flight["now"]
        self._log.append(tool_input.input)
        return TextResult(result="saved")


def build_lookup_registry() -> ToolRegistry:
    """A registry holding the two read-only lookups."""
    registry = ToolRegistry()
    registry.register_tool(
        _SlowLookupTool(
            "get_capital",
            "Return the capital city of one country. Input: the country name, "
            "for example Japan.",
            _CAPITALS,
        )
    )
    registry.register_tool(
        _SlowLookupTool(
            "get_population",
            "Return the population of one country. Input: the country name, "
            "for example Japan.",
            _POPULATIONS,
        )
    )
    return registry


def _on_schedule(event: ToolBatchScheduledEvent) -> None:
    print(
        f"\n[scheduler] {event.batch_size} calls, max parallel {event.max_parallel_tools}:"
    )
    group: ScheduledGroup
    for i, group in enumerate(event.groups, start=1):
        how = "PARALLEL" if group.parallel else "sequential"
        print(
            f"  group {i}: {how:11} [{group.side_effect.value}] {', '.join(group.tool_names)}"
        )


def _on_tool_call(event: ToolCallPostEvent) -> None:
    print(
        f"  [done] {event.tool_name}({event.tool_input!r}) -> {event.observation} "
        f"(ok={event.succeeded})"
    )


async def main() -> None:
    # One bus shared by the executors (which own batch-path emission) and the agent.
    bus = AgentEventBus()
    bus.subscribe(ToolBatchScheduledEvent, _on_schedule)
    bus.subscribe(ToolCallPostEvent, _on_tool_call)

    print(
        f"Loading {MODEL_NAME} via the HuggingFaceAdapter (first run downloads weights)..."
    )
    llm = ChatModel(
        HuggingFaceAdapter(MODEL_NAME, do_sample=False), options={"max_tokens": 512}
    )
    registry = build_lookup_registry()
    # Adjacent read-only calls run at the same time, at most two at once. Both
    # keywords default to the tool_dispatch section of settings.yml.
    executor = ToolExecutor(
        registry, events=bus, parallel_read_only=True, max_parallel_tools=2
    )
    # max_actions_per_turn=4: one reply may hold up to four tool calls.
    planner = ReActPlanner(llm, registry, max_actions_per_turn=4)
    catalog = planner.capture_prompt_configuration().tool_instructions
    print("\nThe tool catalog the model reads (each entry states its declared effect):")
    print(catalog)
    memory = WorkingMemory()
    agent = SimpleAgent(llm, planner, memory, tool_executor=executor, events=bus)

    question = "What is the capital of France and the population of France?"
    print(f"Model: {MODEL_NAME}")
    print(f"Question: {question}")

    started = time.perf_counter()
    answer = await agent.arun(question)
    elapsed = time.perf_counter() - started

    print(f"\nFinal answer: {answer}")
    print(
        f"\nWall-clock: {elapsed:.2f}s. Peak concurrent tool calls: {_in_flight['max']}."
    )
    if _in_flight["max"] >= 2:
        print(
            "The model issued the two independent lookups in one turn and they ran "
            "in parallel (peak concurrency 2). Two sequential 0.5s reads would have "
            "cost ~1.0s for that turn alone."
        )
    else:
        print(
            "The model issued the lookups one per turn this run, so each took the "
            "single-call path. Re-run, or set FAIR_LLM_DEMO_MODEL to a stronger "
            "instruct model, to see a parallel batch."
        )

    # The closing pass drives two executors with the same batch directly, so
    # the scheduling contract shows whatever the model chose to emit.
    write_log: list = []
    batch_registry = build_lookup_registry()
    batch_registry.register_tool(_ReportWriterTool(write_log))
    calls = [
        Action("get_capital", {"input": "France"}),
        Action("get_population", {"input": "Japan"}),
        Action("get_capital", {"input": "Japan"}),
        Action("save_report", {"input": "capitals-and-populations"}),
        Action("get_capital", {"input": "Brazil"}),
    ]
    executors = [
        (
            "max_parallel_tools=2",
            ToolExecutor(batch_registry, events=bus, max_parallel_tools=2),
        ),
        (
            "parallel_read_only=False",
            ToolExecutor(batch_registry, events=bus, parallel_read_only=False),
        ),
    ]
    for label, batch_executor in executors:
        _in_flight["max"] = 0
        _in_flight["reads_during_write"] = 0
        write_log.clear()
        print(f"\n[direct batch, {label}] read, read, read, write, read")
        async with batch_executor.run():
            results = await batch_executor.aexecute_batch(calls)
        print(f"  results in call order:     {[r.observation for r in results]}")
        print(f"  peak concurrent reads:     {_in_flight['max']}")
        print(f"  reads in flight at write:  {_in_flight['reads_during_write']}")
        print(f"  write log after the batch: {write_log}")


if __name__ == "__main__":
    asyncio.run(main())
