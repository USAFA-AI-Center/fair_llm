<!-- guide: ch09 "The Agent's Mind - Architecting Advanced Memory Systems", sections "A Common Confusion to Resolve Up Front", "Short-Term Memory: The Conversational Context", "Dynamic Memory: Remember and Recall"; ch12 "Installing fairlib and Running the Demos", section "What Each Demo Family Needs"; code from demos/memory/demo_pinned_messages.py, demos/memory/demo_long_term_memory.py -->

# Memory

Memory in fairlib is three ideas, each with its own component.
The session log keeps the conversation of the current session.
A retriever searches knowledge stored outside the context window.
A long-term memory keeps facts across sessions.
This tutorial reads two demos, one for the first idea and one for the third.
The first keeps a long session inside a small view, and a pinned fact survives every compaction.
The second keeps a fact past the end of a session.
The [Retrieval (RAG)](rag.md) tutorial covers the second idea.
In the [learning path](index.md) memory comes after the team demos, before retrieval.
The [Memory](../concepts/memory.md) page explains all three ideas, and [Manage memory](../how-to/manage-memory.md) is the short recipe.

## Before you start

| Demo | Extras | Needs | Default model |
|---|---|---|---|
| `demo_pinned_messages.py` | `local` | a GPU with about 30 GB | `qwen25-14b` |
| `demo_long_term_memory.py` | `local`, `rag` | a GPU with about 16 GB | `qwen25-7b` |
| `demo_checkpoint_resume.py` | `local` | a GPU with about 16 GB | `qwen25-7b` |
| `demo_context_providers.py` | `local` | a GPU with about 16 GB | `qwen25-7b` |
| `demo_custom_session_store.py` | `local` | a GPU with about 16 GB | `qwen25-7b` |
| `demo_smarter_compaction.py` | `local` | a GPU with about 30 GB | `qwen25-14b` |

Install the extras as [Install](../get-started/install.md#choose-extras) shows.
To run a demo on another model, set `FAIR_LLM_DEMO_MODEL`, as [Provider keys](../get-started/provider-keys.md#models-for-the-demos) shows.

## Pinned messages survive compaction

Every agent keeps its session in a session log, and the model reads a view of it.
A compactor decides what the view reads in place of older turns.
This demo gives a budget-planning calculator agent a `SummarizingCompactor` with a small history limit.
The agent runs five turns, and the first one is a pinned budget.

<!-- fmt: off -->

```python title="demos/memory/demo_pinned_messages.py"
--8<-- "demos/memory/demo_pinned_messages.py"
```

<!-- fmt: on -->

Run it from the repository root:

```bash
python demos/memory/demo_pinned_messages.py
```

### What to look for

- **The pinned turn.** The first turn is `Message.user(..., importance="pinned")`, and `agent.arun` takes it as a turn. Every other turn is a plain string, free to be summarized away.
- **The compactor.** `SummarizingCompactor(llm, max_history_length=10, messages_to_keep_at_end=4)` compacts when the view holds more than 10 messages. The model writes the summary. The view then reads the summary, the request group, every pinned group and the newest messages, at least 4 here. The agent asks the compactor once per step, and the session log records its change.
- **Each compaction.** `announce_compaction` reads each `MemorySummarizedEvent` and prints a `[compaction]` notice. It names the compactor, the cause, the number of messages dropped and the number read in their place. The summary goes in as an exchange of two messages, so roles keep alternating. One message holds the summary, and the other frames it.
- **The calculator calls.** `show_tool_call` prints each call and its result.
- **The totals.** After the last turn, the demo prints what the stated prices imply: 220 USD spent and 680 USD remaining. Compare them with the agent's last answers.
- **The view at the end.** `show_view` prints every message the view reads. The budget is still there word for word, marked `[pinned]`.

## A fact that outlives the session

A `VectorLongTermMemory` keeps facts as documents in a vector store.
The agent holds `RememberTool`, which keeps a fact the model chooses.
It also holds a `RecallContextProvider`, which recalls by each request's text and adds what it finds to the model request.
The demo resets the session between two runs, yet the second answer names the fact from the first.

<!-- fmt: off -->

```python title="demos/memory/demo_long_term_memory.py"
--8<-- "demos/memory/demo_long_term_memory.py"
```

<!-- fmt: on -->

Run it from the repository root:

```bash
python demos/memory/demo_long_term_memory.py
```

### What to look for

- **Keeping the fact.** In the first run the user states the build server, and the model calls the `remember` tool. The model learns the tool from the catalog that fairlib generates from its schema.
- **What the memory holds.** `await memory.recall("build server")` returns the kept fact. `RememberTool` stamped it with the call's `run_id` and `taint`, and the demo prints both.
- **The reset.** `await agent.session_log.reset()` empties the view, and the demo prints that it holds 0 messages.
- **The recalled fact.** `on_context` prints each `ContextContributedEvent`: the text the provider added to the model request. A header says the facts were kept earlier, may be out of date, and give way to the conversation. The session log never stores it. The answer to "Which build server do I use?" should name ci-7. The agent counts the recalled text as untrusted, so the second run is tainted from its first step.
- **Forgetting.** `await memory.forget({"run_id": run_id})` removes what one run kept. The demo prints the count removed, and a recall then finds 0 facts.

## The other demos in this folder

| Demo | What it teaches |
|---|---|
| [`demo_checkpoint_resume.py`](https://github.com/USAFA-AI-Center/fair_llm/blob/main/demos/memory/demo_checkpoint_resume.py) | `SessionLog.position` is a bookmark the caller holds, and reading it writes nothing. `SessionLog.rewind(position)` appends a `Rewound` record that returns the view to that position. The records of the turns it leaves behind stay in the log. |
| [`demo_context_providers.py`](https://github.com/USAFA-AI-Center/fair_llm/blob/main/demos/memory/demo_context_providers.py) | Write a `ContextProvider` by implementing `id` and the async `provide(view, request)`. `SimpleAgent(context_providers=[...])` asks each provider once per model request and keeps none of it in the session log. `FileContextProvider` reads files as they stand at each request. `ContextContributedEvent` reports what the model read, and `ContextProviderCase` with `check_conformance` proves a provider. |
| [`demo_custom_session_store.py`](https://github.com/USAFA-AI-Center/fair_llm/blob/main/demos/memory/demo_custom_session_store.py) | Write a session store by implementing the eight async members of `AbstractSessionStore`. The `checked_*` helpers refuse what the contract refuses, in fairlib's own words. `SessionStoreCase` and `check_conformance` prove the store, a crash in the middle of an append included. `position`, `rewind` and `reset` keep every record in the file. |
| [`demo_smarter_compaction.py`](https://github.com/USAFA-AI-Center/fair_llm/blob/main/demos/memory/demo_smarter_compaction.py) | `SummarizingCompactor` keeps a live agent's view inside a token budget. It snips a long observation without the model before it summarizes. `max_summary_chars=` caps the summary kept. `session_log.compact(compactor, view)` asks for a compaction directly, and a cut-off summary records nothing and publishes `CompactionFailedEvent`. |

## Try this next

1. In the pinned demo, pass `WindowCompactor(max_size=6)` in place of the `SummarizingCompactor`. It drops the oldest groups and writes no summary, so whatever it drops, the model stops reading. The pinned budget still stays.
2. Make the budget a plain string instead of a pinned `Message`. Watch whether the budget leaves the view at a compaction.
3. In the long-term memory demo, add `RecallTool(memory)` to the registry. The model can then look facts up when it decides to.
