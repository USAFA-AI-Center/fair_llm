<!-- guide: ch09 "The Agent's Mind - Architecting Advanced Memory Systems", sections "Short-Term Memory: The Conversational Context", "Dynamic Memory: Remember and Recall" -->

# How to manage memory

Manage memory when a session grows past what the model should read, or when a fact must outlive the session.
This recipe keeps a long session inside a token budget, returns a session to an earlier point, and keeps one fact for later sessions.
The [Memory](../concepts/memory.md) page explains the three ideas behind it.

## 1. Pin what the whole session depends on

Pin a constraint the user states once:

```python
from fairlib import Message

budget = Message.user("My total budget is 900 USD.", importance="pinned")
await agent.arun(budget)
```

[Compaction](../concepts/memory.md#compaction) says what a pin keeps.

## 2. Give the agent a summarizing compactor

`SummarizingCompactor` has a model summarize the older turns.
Give it a token budget so a long view compacts before it fills the context window:

```python
from fairlib import SimpleAgent, SummarizingCompactor

compactor = SummarizingCompactor(
    llm,
    max_history_length=10,  # (1)!
    messages_to_keep_at_end=4,
    max_context_tokens=6000,  # (2)!
    overhead_token_count=1500,  # (3)!
    observation_snip_chars=2000,  # (4)!
)
agent = SimpleAgent(llm, planner, tool_executor=executor, compactor=compactor)
```

1.  A view of more than 10 messages compacts.
2.  A token estimate over this budget compacts too.
3.  The tokens outside the view, such as the system prompt and the tool catalog, count against the budget.
4.  An observation longer than 2000 characters outside the request group and the pinned groups keeps its first and last 1000.
    The shipped setting is 0, which never snips.

## 3. Watch each compaction

Subscribe to `MemorySummarizedEvent`:

```python
from fairlib import MemorySummarizedEvent


def on_compaction(event: MemorySummarizedEvent) -> None:
    print(f"{event.compactor_id} {event.cause}: {len(event.dropped)} messages out")


agent.events.subscribe(MemorySummarizedEvent, on_compaction)
```

[Memory](../concepts/memory.md#compaction) explains its fields and the `CompactionFailedEvent` of a failed compaction.

## 4. Return the session to an earlier point

`session_log.position` is a bookmark.
`rewind` returns the view to it:

```python
await agent.arun("What is 7 + 8?")
mark = agent.session_log.position  # (1)!

await agent.arun("What is 7 * 6?")
await agent.session_log.rewind(mark)  # (2)!
await agent.arun("Double the last result.")
```

1.  Reading the position writes nothing.
2.  The view reads as it did at the mark.
    The records of the turn it leaves behind stay in `agent.session_log.records`.

The third turn continues from the first, so the last result it sees is 15.

## 5. Keep a fact for later sessions

A long-term memory keeps facts across sessions.
`RememberTool` lets the model keep a fact.
`RecallContextProvider` puts what the memory recalls in front of the model on every request:

```python
from fairlib import (
    InMemoryVectorStore,
    RecallContextProvider,
    RememberTool,
    SentenceTransformerEmbedder,
    ToolExecutor,
    VectorLongTermMemory,
)

memory = VectorLongTermMemory(InMemoryVectorStore(SentenceTransformerEmbedder()))
registry.register_tool(RememberTool(memory))
agent = SimpleAgent(
    llm,
    planner,
    tool_executor=ToolExecutor(registry),
    context_providers=[RecallContextProvider(memory)],
)

await agent.arun("My build server is ci-7. Please remember that.")
await agent.session_log.reset()  # (1)!
print(await agent.arun("Which build server do I use?"))
```

1.  The view is empty, but the memory still holds the fact.

## The result

With a small history limit, the subscriber prints a line such as `summarizing compaction: 4 messages out`.
The view then starts with the pinned budget, then the summary, then the newest turns.
After the reset, the model reads the recalled fact under a header:

```text
Facts kept from earlier (they may be out of date; if this conversation says otherwise, it wins):
- The user's build server is ci-7.
```

The agent answers that the build server is ci-7.

## See also

- Concept: [Memory](../concepts/memory.md), with the compactors, pinning, long-term memory and forgetting, and [Prompts](../concepts/prompts.md#context-providers) for context providers.
- How-to: [Persist sessions](persist-sessions.md), to keep the session log on disk.
- Demos in `demos/memory/`:
    - [`demo_pinned_messages.py`](https://github.com/USAFA-AI-Center/fair_llm/blob/main/demos/memory/demo_pinned_messages.py): a pinned budget through several compactions;
    - [`demo_smarter_compaction.py`](https://github.com/USAFA-AI-Center/fair_llm/blob/main/demos/memory/demo_smarter_compaction.py): a token budget, a snipped log file and a compaction that fails;
    - [`demo_checkpoint_resume.py`](https://github.com/USAFA-AI-Center/fair_llm/blob/main/demos/memory/demo_checkpoint_resume.py): a bookmark and a rewind;
    - [`demo_long_term_memory.py`](https://github.com/USAFA-AI-Center/fair_llm/blob/main/demos/memory/demo_long_term_memory.py): a fact kept, recalled after a reset and forgotten.
- Guide: chapter "The Agent's Mind - Architecting Advanced Memory Systems", sections "Short-Term Memory: The Conversational Context" and "Dynamic Memory: Remember and Recall".
